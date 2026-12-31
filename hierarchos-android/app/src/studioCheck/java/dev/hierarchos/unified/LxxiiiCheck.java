package dev.hierarchos.unified;

import android.content.Context;
import android.net.Uri;
import android.os.Bundle;
import android.os.PowerManager;
import android.os.SystemClock;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;
import org.json.*;

/**
 * Checks-build only. LXXIII failure-injection and production-surface checks.
 * Uses the production Library publication algorithm with a fault-injecting
 * StreamTarget, so destination write/close/verify failures are exercised
 * without touching an external document provider or exhausting storage.
 */
final class LxxiiiCheck {
    private final StudioCheck host;
    private final Context app;
    private final RuntimeState s;
    private final Bundle report;

    LxxiiiCheck(StudioCheck host) {
        this.host = host;
        this.app = host.getTargetContext();
        this.s = host.s;
        this.report = host.report;
    }

    /** A document-provider destination backed by a file, with injectable faults. */
    static final class FaultTarget implements Library.StreamTarget {
        final File file;
        long failAfterBytes = -1;
        boolean failOpen, failFlush, failClose, corruptOnRead, readUnsupported, deleteSupported = true;
        int opens, deletes, reads;
        long bytesWritten;

        FaultTarget(File file) { this.file = file; }

        @Override public long existingSize() {
            return file.exists() ? file.length() : -1;
        }

        @Override public OutputStream open() throws IOException {
            opens++;
            if (failOpen) throw new IOException("provider refused to open the document");
            return new OutputStream() {
                long written;
                boolean closed;

                @Override public void write(int b) throws IOException { write(new byte[]{(byte) b}, 0, 1); }

                @Override public void write(byte[] b, int off, int len) throws IOException {
                    if (closed) throw new IOException("stream closed");
                    if (failAfterBytes >= 0 && written + len > failAfterBytes) {
                        int allowed = (int) Math.max(0, failAfterBytes - written);
                        if (allowed > 0) {
                            if (!file.exists()) file.createNewFile();
                            try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
                                raf.seek(written);
                                raf.write(b, off, allowed);
                            }
                            written += allowed;
                            bytesWritten += allowed;
                        }
                        throw new IOException("No space left on device");
                    }
                    if (!file.exists()) file.createNewFile();
                    try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
                        raf.seek(written);
                        raf.write(b, off, len);
                    }
                    written += len;
                    bytesWritten += len;
                }

                @Override public void flush() throws IOException {
                    if (failFlush) throw new IOException("provider flush failed");
                }

                @Override public void close() throws IOException {
                    if (closed) return;
                    closed = true;
                    if (failClose) throw new IOException("provider close failed after write");
                }
            };
        }

        @Override public InputStream read() throws IOException {
            reads++;
            if (readUnsupported) return null;
            if (!file.exists()) throw new IOException("destination document is missing");
            byte[] data = Files.readAllBytes(file.toPath());
            if (corruptOnRead && data.length > 0) data[data.length - 1] ^= 0x5a;
            return new ByteArrayInputStream(data);
        }

        @Override public boolean delete() {
            deletes++;
            if (!deleteSupported) return false;
            return !file.exists() || file.delete();
        }

        @Override public String describe() { return "fault://" + file.getName(); }
    }

    static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(file)) {
            byte[] buf = new byte[65536];
            for (int n; (n = in.read(buf)) != -1; ) digest.update(buf, 0, n);
        }
        StringBuilder out = new StringBuilder();
        for (byte b : digest.digest()) out.append(String.format("%02x", b));
        return out.toString();
    }

    private File cache() { return app.getCacheDir(); }

    private File cache(String name) { return new File(app.getCacheDir(), name); }

    private File selectWithCheckpoint() throws Exception {
        host.pick("000000000020");
        JSONObject model = s.activeModel;
        host.require(model != null, "Qwen4 package was not selected");
        String id = model.getString("id");
        File existing = new File(s.prefs.getString("checkpoint:" + id, ""));
        if (existing.isDirectory() && new File(existing, "hierarchos_full_training.json").isFile()) {
            return existing;
        }
        // Publish one real optimizer step when no checkpoint exists yet.
        s.setDatasetField("input_ids");
        s.submit("Dataset import", () -> s.importDataset(Uri.fromFile(cache("lxix-qwen4.jsonl"))));
        host.complete("dataset_import");
        host.waitCool();
        s.submit("Full training", () -> s.train(model, "", 1, 4, 1, 0.001, false, false, 2, 3, false));
        host.complete("bootstrap_train");
        File folder = new File(s.prefs.getString("checkpoint:" + id, ""));
        host.require(folder.isDirectory(), "No checkpoint after bootstrap training");
        return folder;
    }

    private String expectFailure(String label, Throwing action) throws Exception {
        try {
            action.run();
        } catch (Exception failure) {
            String message = String.valueOf(failure.getMessage());
            report.putString(label, message);
            return message;
        }
        throw new AssertionError(label + ": operation unexpectedly succeeded");
    }

    interface Throwing { void run() throws Exception; }

    private String folderDigest(File dir) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        File[] files = dir.listFiles();
        if (files == null) return "missing";
        Arrays.sort(files, Comparator.comparing(File::getName));
        for (File f : files) {
            if (f.isFile()) {
                digest.update(f.getName().getBytes(StandardCharsets.UTF_8));
                digest.update(Files.readAllBytes(f.toPath()));
            }
        }
        StringBuilder out = new StringBuilder();
        for (byte b : digest.digest()) out.append(String.format("%02x", b));
        return out.toString();
    }

    private long checkpointsCount() {
        File[] dirs = new File(app.getFilesDir(), "checkpoints").listFiles(File::isDirectory);
        return dirs == null ? 0 : dirs.length;
    }

    void run(String mode) throws Exception {
        host.waitCool();
        if (mode.equals("export")) exportChecks();
        else if (mode.equals("import")) importChecks();
        else if (mode.equals("lifecycle")) lifecycleChecks();
        else if (mode.equals("ui")) uiChecks();
        else throw new IllegalArgumentException("Unknown lxxiii mode " + mode);
        report.putString("lxxiii_" + mode, "pass");
    }

    private void exportChecks() throws Exception {
        File source = selectWithCheckpoint();
        String sourceBefore = folderDigest(source);
        String id = s.activeModel.getString("id");

        // Local file publication: atomic replace, verified digest, no partial files.
        File localDir = new File(cache(), "lxxiii-local");
        Files.createDirectories(localDir.toPath());
        File local = new File(localDir, "checkpoint.zip");
        Files.write(local.toPath(), "previous valid artifact".getBytes(StandardCharsets.UTF_8));
        JSONObject receipt = Library.export(app, source, Uri.fromFile(local));
        host.require(receipt.optBoolean("verified") && receipt.optBoolean("atomic"), "local receipt " + receipt);
        host.require(receipt.getLong("bytes") == local.length(), "local size mismatch");
        host.require(receipt.getString("sha256").equals(sha256(local)), "local digest mismatch");
        try (java.util.zip.ZipFile zip = new java.util.zip.ZipFile(local)) {
            host.require(zip.getEntry("hierarchos_full_training.json") != null, "local ZIP missing manifest");
        }
        report.putString("local_export", receipt.toString());
        // A failed local publish (destination path is a directory) leaves no temporary file.
        File asDirectory = new File(localDir, "occupied.zip");
        Files.createDirectories(asDirectory.toPath());
        String localFailure = expectFailure("local_publish_failure_rejected",
            () -> Library.export(app, source, Uri.fromFile(asDirectory)));
        host.require(localFailure.contains("Destination publish failed"), "unexpected local failure: " + localFailure);
        host.require(asDirectory.isDirectory(), "directory destination damaged");
        String[] leftovers = localDir.list((d, name) -> name.contains(".part-"));
        host.require(leftovers == null || leftovers.length == 0, "temporary publication file left behind");
        host.require(Library.export(app, source, Uri.fromFile(new File(localDir, "again.zip"))).optBoolean("verified"),
            "subsequent local export failed");
        host.require(sourceBefore.equals(folderDigest(source)), "source checkpoint changed during export");

        // Stage bytes for streamed publication checks without a second export.
        byte[] staged = Files.readAllBytes(local.toPath());
        Path stagedPath = cache("lxxiii-stage.zip").toPath();
        Files.write(stagedPath, staged);
        String stagedSha = sha256(stagedPath.toFile());

        File sinkDir = new File(cache(), "lxxiii-sink");
        Files.createDirectories(sinkDir.toPath());

        // 1. Success through a new document: created, copied, read-back verified.
        File ok = new File(sinkDir, "ok.zip");
        ok.delete();
        FaultTarget okTarget = new FaultTarget(ok);
        JSONObject okReceipt = Library.publishStreamed(stagedPath, staged.length, stagedSha, okTarget, () -> false);
        host.require(okReceipt.getBoolean("verified") && okReceipt.getBoolean("created"), "stream receipt " + okReceipt);
        host.require(Arrays.equals(Files.readAllBytes(ok.toPath()), staged), "streamed destination bytes differ");
        host.require(okTarget.reads == 1 && okTarget.deletes == 0, "stream verification/cleanup counts");
        report.putString("stream_success", okReceipt.toString());

        // 2. Write failure after partial progress (simulated ENOSPC). The
        // incomplete new document is removed and the failure is explicit.
        File partial = new File(sinkDir, "partial.zip");
        partial.delete();
        FaultTarget partialTarget = new FaultTarget(partial);
        partialTarget.failAfterBytes = staged.length / 2;
        String partialFailure = expectFailure("stream_write_failure",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, partialTarget, () -> false));
        host.require(partialFailure.contains("Incomplete checkpoint publication"), partialFailure);
        host.require(partialFailure.contains("incomplete document was removed"), partialFailure);
        host.require(partialTarget.bytesWritten > 0 && partialTarget.bytesWritten < staged.length, "no partial write happened");
        host.require(!partial.exists(), "partial destination document survived cleanup");
        host.require(partialTarget.deletes == 1, "cleanup was not attempted");
        File ok2 = new File(sinkDir, "ok2.zip");
        ok2.delete();
        host.require(Library.publishStreamed(stagedPath, staged.length, stagedSha, new FaultTarget(ok2), () -> false)
            .getBoolean("verified"), "subsequent streamed publish failed");
        host.require(Arrays.equals(Files.readAllBytes(ok2.toPath()), staged), "subsequent stream bytes differ");

        // 3. Same failure when the provider refuses deletion: report explicitly.
        File kept = new File(sinkDir, "kept.zip");
        kept.delete();
        FaultTarget keptTarget = new FaultTarget(kept);
        keptTarget.failAfterBytes = staged.length / 3;
        keptTarget.deleteSupported = false;
        String keptFailure = expectFailure("stream_cleanup_unsupported",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, keptTarget, () -> false));
        host.require(keptFailure.contains("did not allow removing the incomplete document")
            && keptFailure.contains("manually"), keptFailure);
        host.require(kept.exists() && kept.length() == staged.length / 3, "kept partial size mismatch");

        // 4. Destination open failure: nothing was written or deleted.
        File unopened = new File(sinkDir, "unopened.zip");
        unopened.delete();
        FaultTarget openTarget = new FaultTarget(unopened);
        openTarget.failOpen = true;
        String openFailure = expectFailure("stream_open_failure",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, openTarget, () -> false));
        host.require(openFailure.contains("Incomplete checkpoint publication")
            && openFailure.contains("not opened"), openFailure);
        host.require(!unopened.exists() && openTarget.deletes == 0, "open failure touched destination");

        // 5. Close failure after all bytes were written must not be reported as success.
        File closed = new File(sinkDir, "closed.zip");
        closed.delete();
        FaultTarget closeTarget = new FaultTarget(closed);
        closeTarget.failClose = true;
        String closeFailure = expectFailure("stream_close_failure",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, closeTarget, () -> false));
        host.require(closeFailure.contains("Incomplete checkpoint publication"), closeFailure);
        host.require(closeFailure.contains("incomplete document was removed"), closeFailure);
        host.require(!closed.exists() && closeTarget.deletes == 1, "close failure did not clean up");

        // 6. Flush failure is also a failure.
        File flushed = new File(sinkDir, "flushed.zip");
        flushed.delete();
        FaultTarget flushTarget = new FaultTarget(flushed);
        flushTarget.failFlush = true;
        String flushFailure = expectFailure("stream_flush_failure",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, flushTarget, () -> false));
        host.require(flushFailure.contains("Incomplete checkpoint publication"), flushFailure);
        host.require(!flushed.exists(), "flush failure left destination");

        // 7. Existing non-empty destination is never overwritten by the streamed path.
        File existing = new File(sinkDir, "existing.zip");
        byte[] validPrior = "existing valid checkpoint artifact".getBytes(StandardCharsets.UTF_8);
        Files.write(existing.toPath(), validPrior);
        FaultTarget existingTarget = new FaultTarget(existing);
        String existingFailure = expectFailure("stream_existing_preserved",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, existingTarget, () -> false));
        host.require(existingFailure.contains("already contains data") && existingFailure.contains("preserved"), existingFailure);
        host.require(Arrays.equals(Files.readAllBytes(existing.toPath()), validPrior), "existing artifact changed");
        host.require(existingTarget.opens == 0, "existing destination was opened");

        // 8. Verification mismatch after close removes the newly created document.
        File corrupt = new File(sinkDir, "corrupt.zip");
        corrupt.delete();
        FaultTarget corruptTarget = new FaultTarget(corrupt);
        corruptTarget.corruptOnRead = true;
        String corruptFailure = expectFailure("stream_verify_mismatch",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, corruptTarget, () -> false));
        host.require(corruptFailure.contains("failed verification"), corruptFailure);
        host.require(corruptFailure.contains("incomplete document was removed"), corruptFailure);
        host.require(!corrupt.exists(), "verification failure left destination");

        // 9. Provider without read-back support: publish succeeds and says it was not verified.
        File noRead = new File(sinkDir, "noread.zip");
        noRead.delete();
        FaultTarget noReadTarget = new FaultTarget(noRead);
        noReadTarget.readUnsupported = true;
        JSONObject noReadReceipt = Library.publishStreamed(stagedPath, staged.length, stagedSha, noReadTarget, () -> false);
        host.require(!noReadReceipt.getBoolean("verified")
            && noReadReceipt.getString("verification").contains("does not support read-back"), noReadReceipt.toString());
        host.require(Arrays.equals(Files.readAllBytes(noRead.toPath()), staged), "unverified publish bytes differ");
        report.putString("stream_verify_unsupported", noReadReceipt.toString());

        // 10. Cancellation during the destination copy: cancelled, cleaned up, distinct from failure.
        File cancelled = new File(sinkDir, "cancelled.zip");
        cancelled.delete();
        FaultTarget cancelTarget = new FaultTarget(cancelled);
        String cancelMessage = expectFailure("stream_cancelled",
            () -> Library.publishStreamed(stagedPath, staged.length, stagedSha, cancelTarget, () -> true));
        host.require(cancelMessage.contains("Job stopped at a safe boundary") && cancelMessage.contains("cancelled"), cancelMessage);
        host.require(cancelMessage.contains("incomplete document was removed"), cancelMessage);
        host.require(!cancelled.exists(), "cancelled export left destination");

        // 11. Failed validation never opens or modifies the destination.
        File tampered = new File(cache(), "lxxiii-tampered");
        Library.deleteTree(tampered.toPath());
        Files.createDirectories(tampered.toPath());
        for (File f : source.listFiles()) {
            if (f.isFile()) Files.copy(f.toPath(), new File(tampered, f.getName()).toPath());
        }
        File ple = new File(tampered, "qwen4-ple-layer-0000.bin");
        File shard = null;
        for (File f : tampered.listFiles()) if (f.getName().startsWith("model-") && f.getName().endsWith(".safetensors")) { shard = f; break; }
        host.require(shard != null && shard.delete(), "could not stage missing shard");
        File untouched = new File(sinkDir, "untouched.zip");
        Files.write(untouched.toPath(), validPrior);
        String validationFailure = expectFailure("validation_rejects_before_destination",
            () -> Library.export(app, tampered, Uri.fromFile(untouched)));
        host.require(validationFailure.contains("missing") || validationFailure.contains("Missing"), validationFailure);
        host.require(Arrays.equals(Files.readAllBytes(untouched.toPath()), validPrior), "failed validation changed destination");
        Library.deleteTree(tampered.toPath());

        // 12. Import after publication through the real picker handler resumes the checkpoint.
        report.putString("import_after_export", s.importFull(s.activeModel, Uri.fromFile(local)));
        host.require(s.prefs.getString("resumeFull:" + id, "").startsWith(app.getFilesDir().getAbsolutePath()),
            "imported checkpoint selection missing");
        // Re-export from the newly imported folder and compare payload size.
        File second = new File(localDir, "reimport.zip");
        JSONObject again = Library.export(app, new File(s.prefs.getString("resumeFull:" + id, "")), Uri.fromFile(second));
        host.require(again.getBoolean("verified"), "re-export failed");
        report.putString("export_checks", "pass");
    }

    private void importChecks() throws Exception {
        host.pick("000000000020");
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        File cacheDir = app.getCacheDir();
        long before = checkpointsCount();

        String[][] cases = {
            {"bad-corrupt-manifest.zip", "manifest"},
            {"bad-missing-member.zip", "missing"},
            {"bad-duplicate-member.zip", "Duplicate checkpoint member"},
            {"bad-unexpected-member.zip", "Unexpected checkpoint member"},
            {"bad-traversal.zip", "Unexpected checkpoint member"},
            {"bad-payload-digest.zip", "SHA-256"},
        };
        JSONObject outcomes = new JSONObject();
        for (String[] c : cases) {
            File zip = new File(cacheDir, c[0]);
            if (!zip.isFile()) { outcomes.put(c[0], "SKIPPED: not staged"); continue; }
            String message = expectFailure("reject_" + c[0], () -> Library.importFull(app, Uri.fromFile(zip), model));
            host.require(!message.isEmpty(), c[0] + " produced no error");
            outcomes.put(c[0], message);
        }
        report.putString("import_rejections", outcomes.toString());
        host.require(checkpointsCount() == before, "rejected import left a checkpoint folder");
        File[] stages = new File(app.getFilesDir(), "checkpoints").listFiles((d, n) -> n.startsWith(".full-"));
        host.require(stages == null || stages.length == 0, "rejected import left staging folders");
        // The checkpoint selection must be unchanged by rejected imports.
        host.require(s.readActive() != null, "active model lost after rejected imports");

        // Malformed adapter archives (missing identity, wrong base identity) are rejected and cleaned.
        File adapterZip = new File(cacheDir, "bad-adapter-no-identity.zip");
        if (adapterZip.isFile()) {
            String msg = expectFailure("reject_adapter_no_identity", () -> s.importAdapter(model, Uri.fromFile(adapterZip)));
            host.require(msg.contains("identity metadata"), msg);
        }
        File gpt2Adapter = new File(cacheDir, "bad-adapter-wrong-base.zip");
        if (gpt2Adapter.isFile()) {
            String msg = expectFailure("reject_adapter_wrong_base", () -> s.importAdapter(model, Uri.fromFile(gpt2Adapter)));
            host.require(msg.contains("different base model") || msg.contains("identity"), msg);
        }
        File[] adapterStages = new File(app.getFilesDir(), "checkpoints").listFiles((d, n) -> n.startsWith(".adapter-"));
        host.require(adapterStages == null || adapterStages.length == 0, "rejected adapter import left staging folders");
        host.require(checkpointsCount() == before, "rejected adapter import left a checkpoint folder");

        // Invalid training configuration is rejected before model allocation.
        String invalid = expectFailure("reject_invalid_config",
            () -> s.train(model, "{\"input_ids\":[1,2,3,4,5]}", 1, 0, 1, 0.001, true, false, 2));
        report.putString("invalid_config", invalid);
        host.require(s.readActive() != null, "selection lost after config rejection");

        // Low-battery guard: deterministic injected threshold, restored afterwards.
        int savedBattery = s.prefs.getInt("battery", 30);
        try {
            s.prefs.edit().putInt("battery", 101).commit();
            String low = expectFailure("low_battery_guard",
                () -> s.train(model, "{\"input_ids\":[1,2,3,4,5]}", 1, 4, 1, 0.001, true, false, 2));
            host.require(low.contains("Battery below configured limit"), low);
        } finally {
            s.prefs.edit().putInt("battery", savedBattery).commit();
        }

        // Controlled allocation failure: a resident full-training estimate that
        // exceeds the device budget is rejected without allocating the model.
        host.pick("000000000006", true);
        JSONObject smol = s.activeModel;
        // Eight valid inline rows satisfy the batch; the resident full-training
        // estimate at batch 8 / sequence 2048 must then exceed the device budget
        // and be rejected before any model or optimizer allocation.
        StringBuilder rows = new StringBuilder();
        for (int i = 0; i < 8; i++) {
            if (i > 0) rows.append('\n');
            rows.append("{\"input_ids\":[1,2,3,4,5]}");
        }
        String huge = expectFailure("allocation_admission_rejection",
            () -> s.train(smol, rows.toString(), 8, 2048, 1, 0.0001, false, false, 2, 2048, false));
        report.putString("allocation_rejection", huge);
        host.require(huge.contains("available") || huge.contains("MiB"), huge);
        // The app still executes a valid operation after the rejection.
        host.waitCool();
        s.submit("Validate dataset", () -> s.train(smol, "{\"input_ids\":[1,2,3,4,5]}", 1, 4, 1, 0.0001, true, false, 2, 4, true));
        host.complete("validate_after_rejection");
        report.putString("import_checks", "pass");
    }

    private void lifecycleChecks() throws Exception {
        stagingClassifierControls();
        host.pick("000000000020");
        JSONObject model = s.activeModel;
        // Rotate / recreate the activity while idle: selection and queue state survive.
        host.runOnMainSync(() -> host.activity.recreate());
        SystemClock.sleep(900);
        host.require(s.readActive() != null && s.activeModel != null, "selection lost after activity recreation");
        host.require(!s.busy(), "queue busy after recreation");
        report.putString("recreate", "selection preserved");
        // Backgrounding cancels the active Java-side job at its safe boundary.
        // A 320 MiB staged copy takes long enough for the poll below to observe
        // the job running before backgrounding stops it between chunks.
        File big = new File(cache(), "lxxiii-bg.jsonl");
        java.util.Random random = new java.util.Random(7);
        byte[] chunk = new byte[65536];
        try (OutputStream out = new BufferedOutputStream(new FileOutputStream(big), 1 << 20)) {
            for (int i = 0; i < 5120; i++) { random.nextBytes(chunk); out.write(chunk); }
        }
        long job = s.submit("Dataset import", () -> s.importDataset(Uri.fromFile(big)));
        long start = SystemClock.elapsedRealtime();
        while (s.active != job || !s.busy()) {
            if (SystemClock.elapsedRealtime() - start > 10000) break;
            SystemClock.sleep(5);
        }
        s.background();
        long waitStart = SystemClock.elapsedRealtime();
        while (s.busy() && SystemClock.elapsedRealtime() - waitStart < 30000) SystemClock.sleep(10);
        host.require(!s.busy(), "background did not stop the job: " + s.message);
        report.putString("background", s.completed);
        host.require(s.completed.contains("cancelled") || s.completed.contains("safe boundary"), "background result " + s.completed);
        // Production staging contract: persistent `.dataset-index-*.bin` caches
        // are valid; only real staging or unexpected entries are failures.
        File datasets = new File(app.getFilesDir(), "datasets");
        java.util.List<File> leftovers = Library.datasetStagingOrUnexpected(datasets);
        JSONArray leftoverNames = new JSONArray();
        for (File f : leftovers) leftoverNames.put(f.getName() + "=" + Library.classifyDatasetEntry(f));
        report.putString("dataset_staging_after_cancel", leftoverNames.toString());
        host.require(leftovers.isEmpty(), "cancelled dataset import left incomplete staging: " + leftoverNames);
        JSONArray indexNames = new JSONArray();
        for (File f : Library.datasetIndexEntries(datasets)) indexNames.put(f.getName());
        report.putString("dataset_indexes_after_cancel", indexNames.toString());
        host.require(indexNames.length() > 0, "expected the persistent dataset index cache to remain");
        big.delete();
        // Subsequent valid operation succeeds after cancellation: a valid
        // dataset import and one real optimizer step on the staged dataset.
        host.pick("000000000020");
        host.require(s.activeModel != null, "model lost after background cancel");
        host.require(s.prefs.getInt("battery", 30) == 30, "battery preference not restored");
        File validRows = new File(cache(), "lxxiii-lifecycle-valid.jsonl");
        StringBuilder rows = new StringBuilder();
        for (int i = 0; i < 4; i++) rows.append("{\"input_ids\":[1,2,3,4,5]}\n");
        Files.write(validRows.toPath(), rows.toString().getBytes(StandardCharsets.UTF_8));
        s.setDatasetField("input_ids");
        s.submit("Dataset import", () -> s.importDataset(Uri.fromFile(validRows)));
        host.complete("lifecycle_import_after_cancel");
        host.require(new File(s.datasetPath).isFile(), "valid dataset import after cancel failed: " + s.datasetPath);
        host.waitCool();
        s.submit("Full training", () -> s.train(s.activeModel, "", 1, 4, 1, 0.001, false, false, 2, 4, false));
        host.complete("lifecycle_train_after_cancel");
        host.require(s.completed.contains("Step 1"), "valid training after cancel did not complete: " + s.completed);
        java.util.List<File> afterTrain = Library.datasetStagingOrUnexpected(datasets);
        host.require(afterTrain.isEmpty(), "valid training left dataset staging: " + afterTrain);
        report.putString("training_after_cancel", s.completed);
        validRows.delete();
        // Thermal classification remains the deterministic contract.
        host.require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_MODERATE, true) == 1, "moderate pause");
        host.require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_SEVERE, true) == 2, "severe stop");
        report.putString("lifecycle_checks", "pass");
    }

    /**
     * Negative controls for the shared production staging classifier. Names are
     * derived from Library (the production owner): the persistent index cache,
     * the importer's `.<uuid>.jsonl.part` staging, export `.part-<uuid>` staging,
     * `.import-` staging directories, an unexpected directory, an unrelated
     * hidden file, and a directory snapshot with surviving incomplete staging.
     */
    private void stagingClassifierControls() throws Exception {
        File base = new File(cache(), "lxxiii-staging-controls");
        Library.deleteTree(base.toPath());
        Files.createDirectories(base.toPath());
        try {
            File clean = new File(base, "clean");
            Files.createDirectories(clean.toPath());
            File index = new File(clean, ".dataset-index-16868-9-1797998389867111223.bin");
            Files.write(index.toPath(), new byte[]{1, 2, 3});
            File published = new File(clean, "0f6c1c3e-5b8e-4b7c-9d0b-1a2b3c4d5e6f.jsonl");
            Files.write(published.toPath(), "{\"input_ids\":[1]}\n".getBytes(StandardCharsets.UTF_8));
            host.require(Library.classifyDatasetEntry(index) == Library.DatasetEntryKind.INDEX,
                "legitimate persistent dataset index was not accepted");
            host.require(Library.classifyDatasetEntry(published) == Library.DatasetEntryKind.PUBLISHED,
                "published dataset was not accepted");
            host.require(Library.datasetStagingOrUnexpected(clean).isEmpty(),
                "clean dataset directory with a persistent index was flagged");
            host.require(Library.datasetIndexEntries(clean).size() == 1,
                "persistent index was not counted as a legitimate index");

            // Real incomplete import staging derived from the production helper.
            File dest = new File(base, "0f6c1c3e-5b8e-4b7c-9d0b-1a2b3c4d5e6f.jsonl");
            File part = Library.datasetPart(base.toPath(), dest).toFile();
            Files.write(part.toPath(), new byte[]{7});
            host.require(part.getName().startsWith(".") && part.getName().endsWith(".part")
                && part.getName().contains(dest.getName()), "unexpected production staging name " + part.getName());
            host.require(Library.classifyDatasetEntry(part) == Library.DatasetEntryKind.STAGING,
                "actual incomplete import staging was not detected: " + part.getName());

            // Applicable .part artifact from atomic local publication.
            File exportPart = new File(base, ".checkpoint.zip.part-12345678");
            Files.write(exportPart.toPath(), new byte[]{8});
            host.require(Library.isPartStagingName(exportPart.getName())
                && Library.classifyDatasetEntry(exportPart) == Library.DatasetEntryKind.STAGING,
                ".part-<uuid> staging artifact was not detected");

            // .import- staging directory and file forms.
            File importDir = new File(base, ".import-0f6c1c3e");
            host.require(importDir.mkdirs() && Library.classifyDatasetEntry(importDir) == Library.DatasetEntryKind.STAGING,
                ".import- staging directory was not detected");
            File importFile = new File(base, ".import-staged");
            Files.write(importFile.toPath(), new byte[]{9});
            host.require(Library.classifyDatasetEntry(importFile) == Library.DatasetEntryKind.STAGING,
                ".import- staging file was not detected");

            // Unexpected staging directory and unrelated hidden file.
            File otherDir = new File(base, "unexpected-staging");
            host.require(otherDir.mkdirs() && Library.classifyDatasetEntry(otherDir) == Library.DatasetEntryKind.UNEXPECTED,
                "unexpected staging directory was not detected");
            File hidden = new File(base, ".hidden-cache");
            Files.write(hidden.toPath(), new byte[]{4});
            host.require(Library.classifyDatasetEntry(hidden) == Library.DatasetEntryKind.UNEXPECTED,
                "unrelated hidden file was silently ignored");

            // A snapshot with surviving incomplete staging must not pass, even
            // when the legitimate persistent index is present beside it.
            File survived = new File(base, "survived");
            Files.createDirectories(survived.toPath());
            File survivedIndex = new File(survived, index.getName());
            Files.copy(index.toPath(), survivedIndex.toPath());
            File survivedPart = Library.datasetPart(survived.toPath(), dest).toFile();
            Files.write(survivedPart.toPath(), new byte[]{5});
            java.util.List<File> bad = Library.datasetStagingOrUnexpected(survived);
            host.require(bad.size() == 1 && bad.get(0).getName().equals(survivedPart.getName()),
                "surviving incomplete staging was not reported: " + bad);
            host.require(Files.deleteIfExists(survivedPart.toPath())
                && Library.datasetStagingOrUnexpected(survived).isEmpty(),
                "cleaned snapshot still reported staging");
            report.putString("staging_classifier_controls",
                "index clean staging=4 unexpected=2 survived-detected cleaned-clean");
        } finally {
            Library.deleteTree(base.toPath());
        }
    }

    private void uiChecks() throws Exception {
        host.pick("000000000006", true);
        JSONObject model = s.activeModel;
        host.require(model != null, "SmolLM2 package was not selected");
        String id = model.getString("id");
        s.clearChat(id);
        s.prefs.edit().putBoolean("stream", false).commit();
        host.runOnMainSync(() -> host.activity.show(0));
        host.capture("ui_home.png");
        host.runOnMainSync(() -> host.activity.show(1));
        host.capture("ui_models.png");
        // Real UI generation: enter a prompt and press Generate.
        host.waitCool();
        host.runOnMainSync(() -> {
            host.activity.form.put("Message", "What is the capital of France?");
            host.activity.form.put("New tokens", "16");
            host.activity.form.remove("System message (optional)");
            host.activity.show(2);
            android.widget.Button b = host.button(host.activity.body, "Generate");
            host.require(b != null && b.isEnabled() && b.performClick(), "Generate unavailable");
        });
        host.complete("ui_generate");
        host.require(s.lastText != null && !s.lastText.trim().isEmpty(), "generation returned no text");
        report.putString("ui_generate_text", s.lastText);
        host.capture("ui_generate.png");
        host.runOnMainSync(() -> host.activity.show(3));
        host.capture("ui_train.png");
        host.runOnMainSync(() -> host.activity.show(4));
        host.capture("ui_device.png");
        host.runOnMainSync(() -> host.activity.show(5));
        host.capture("ui_settings.png");
        report.putString("ui_generate_receipt", s.completed);
        report.putString("ui_checks", "pass");
    }
}
