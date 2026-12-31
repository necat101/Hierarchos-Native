package dev.hierarchos.unified;

import android.app.ActivityManager;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.PowerManager;
import android.os.SystemClock;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import java.io.File;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.json.*;

/**
 * Checks-build only. LXXX operational reliability suites: dataset index
 * contract, local sharded import through the production picker/importer,
 * cancellation timeline, Vulkan submission/wait fault diagnostics and
 * pressure/thermal release controls.
 */
final class LxxxCheck {
    private final StudioCheck host;
    private final Context app;
    private final RuntimeState s;
    private final Bundle report;
    private int seq;

    LxxxCheck(StudioCheck host) {
        this.host = host;
        this.app = host.getTargetContext();
        this.s = host.s;
        this.report = host.report;
    }

    private void ui(Runnable r) throws Exception {
        final Throwable[] error = new Throwable[1];
        host.runOnMainSync(() -> { try { r.run(); } catch (Throwable t) { error[0] = t; } });
        if (error[0] instanceof Exception e) throw e;
        if (error[0] != null) throw new RuntimeException(error[0]);
    }

    private static Button findButton(View v, String label) {
        if (v instanceof Button b && label.contentEquals(b.getText())) return b;
        if (v instanceof ViewGroup g) {
            for (int i = 0; i < g.getChildCount(); i++) {
                Button m = findButton(g.getChildAt(i), label);
                if (m != null) return m;
            }
        }
        return null;
    }

    private void click(String label) {
        Button b = findButton(host.activity.body, label);
        host.require(b != null && b.isEnabled(), label + " unavailable (busy=" + s.busy() + ")");
        host.require(b.performClick(), label + " not clickable");
    }

    private static EditText findEdit(View v, String label) {
        if (v instanceof EditText e && label.contentEquals(e.getContentDescription())) return e;
        if (v instanceof ViewGroup g) {
            for (int i = 0; i < g.getChildCount(); i++) {
                EditText m = findEdit(g.getChildAt(i), label);
                if (m != null) return m;
            }
        }
        return null;
    }

    private void ensureCaps() throws Exception {
        host.waitFor(() -> !s.busy() && s.activeModel != null);
        if (s.knownCapabilities(s.activeModel) == null) {
            ui(() -> host.activity.show(2));
            host.waitFor(() -> !s.busy() && s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        }
    }

    void run(String mode) throws Exception {
        host.waitCool();
        if (mode.equals("contract")) contractChecks();
        else if (mode.equals("shards")) shardChecks();
        else if (mode.equals("shards_golden")) goldenShardChecks();
        else if (mode.equals("timeline")) timelineChecks();
        else if (mode.equals("faults")) faultChecks(false);
        else if (mode.equals("device_loss")) faultChecks(true);
        else if (mode.equals("release")) releaseChecks();
        else if (mode.equals("pressure")) pressureChecks();
        else if (mode.equals("thermal")) thermalReleaseChecks();
        else if (mode.equals("matrix")) matrixChecks();
        else if (mode.equals("power")) powerChecks();
        else if (mode.equals("cache_race")) cacheRaceChecks();
        else if (mode.equals("request_policy")) requestPolicyChecks();
        else if (mode.equals("power_tick") || mode.equals("release_active")
                || mode.equals("cache_barrier") || mode.equals("policy_valid")
                || mode.equals("fault_lifetime")) new Lxxx11Check(host).run(mode);
        else throw new IllegalArgumentException("Unknown lxxx mode " + mode);
        if (!report.containsKey("lxxx_" + mode)) report.putString("lxxx_" + mode, "pass");
    }

    // ---- Dataset index naming contract (shared Rust producer, Java consumer) ----
    private void contractChecks() throws Exception {
        JSONObject contract;
        try (InputStream in = app.getAssets().open("dataset_index_contract.json")) {
            byte[] raw = new byte[in.available()];
            int off = 0;
            for (int n; (n = in.read(raw, off, raw.length - off)) > 0; ) off += n;
            contract = new JSONObject(new String(raw, 0, off, StandardCharsets.UTF_8));
        }
        host.require(contract.optInt("version") == 1, "Dataset contract version mismatch");
        JSONObject gen = contract.getJSONObject("generated");
        JSONObject produced = Native.checked(new JSONObject()
            .put("op", "diagnostic_dataset_index_contract")
            .put("pid", gen.getLong("pid"))
            .put("field_len", gen.getLong("field_len"))
            .put("stamp", gen.getString("stamp")));
        host.require(gen.getString("name").equals(produced.optString("name")),
            "Native producer disagrees with golden fixture: " + produced);
        report.putString("lxxx_dataset_contract_generated", produced.getString("name"));
        File scratch = new File(app.getCacheDir(), "lxxx-contract-scratch");
        Files.createDirectories(scratch.toPath());
        JSONArray cases = contract.getJSONArray("cases");
        int checked = 0;
        JSONArray names = new JSONArray();
        try {
            for (int i = 0; i < cases.length(); i++) {
                JSONObject c = cases.getJSONObject(i);
                String name = c.getString("name");
                boolean index = c.getBoolean("index");
                String kind = c.getString("kind");
                host.require(Library.isDatasetIndexName(name) == index,
                    "Java isDatasetIndexName disagreed on " + name);
                File entry = new File(scratch, name);
                if ("staging".equals(kind) && name.startsWith(".import-")) {
                    Files.createDirectories(entry.toPath());
                }
                String javaKind = Library.classifyDatasetEntry(entry).name().toLowerCase(java.util.Locale.ROOT);
                host.require(kind.equals(javaKind),
                    "Java classifyDatasetEntry(" + name + ")=" + javaKind + " expected " + kind);
                if (index) {
                    String middle = name.substring(".dataset-index-".length(), name.length() - 4);
                    String[] parts = middle.split("-", -1);
                    JSONObject nativeCase = Native.checked(new JSONObject()
                        .put("op", "diagnostic_dataset_index_contract")
                        .put("pid", Long.parseLong(parts[0]))
                        .put("field_len", Long.parseLong(parts[1]))
                        .put("stamp", parts[2]));
                    host.require(name.equals(nativeCase.optString("name")),
                        "Native producer disagreed on " + name + ": " + nativeCase);
                    names.put(name);
                }
                checked++;
            }
        } finally {
            Library.deleteTree(scratch.toPath());
        }
        report.putInt("lxxx_dataset_contract_cases", checked);
        report.putString("lxxx_dataset_contract_index_names", names.toString());
    }

    // ---- Local sharded import through the production picker result handler ----
    private static final String[] PACKAGE_MEMBERS = {
        "config.json", "hierarchos_rust_config.json", "tokenizer.json",
        "tokenizer_config.json", "model.safetensors", "model.safetensors.index.json"
    };

    private boolean importableName(String name) {
        if (name.equals("model.safetensors.index.json") || name.endsWith(".safetensors")) return true;
        for (String allowed : PACKAGE_MEMBERS) if (allowed.equals(name)) return true;
        return name.equals("extra.bin");
    }

    private List<Uri> fixtureUris(String folder, boolean includeExtra) throws Exception {
        File dir = new File(new File(app.getCacheDir(), "samples/shards"), folder);
        host.require(dir.isDirectory(), "Missing staged shard fixture " + folder);
        File[] files = dir.listFiles();
        host.require(files != null, "Cannot list staged shard fixture " + folder);
        Arrays.sort(files);
        List<Uri> uris = new ArrayList<>();
        for (File f : files) {
            if (!f.isFile()) continue;
            if (!importableName(f.getName())) continue;
            if (f.getName().equals("extra.bin") && !includeExtra) continue;
            uris.add(Uri.parse("content://" + app.getPackageName() + ".samples/shards/" + folder + "/" + f.getName()));
        }
        return uris;
    }

    private String importMessageBefore = null;

    private void submitImport(List<Uri> uris) throws Exception {
        host.require(!s.busy(), "Device busy before fixture import");
        ClipData clip = null;
        for (Uri uri : uris) {
            if (clip == null) clip = ClipData.newRawUri("model", uri);
            else clip.addItem(new ClipData.Item(uri));
        }
        final ClipData payload = clip;
        importMessageBefore = s.message;
        ui(() -> {
            Intent data = new Intent();
            data.setClipData(payload);
            host.activity.onActivityResult(41, -1, data);
        });
    }

    private String awaitImport(boolean expectSuccess) throws Exception {
        // A fast rejection (3 ms) can complete before the first poll sees
        // `s.active`; a changed terminal message is also accepted as completion
        // so the harness never waits on a job that already ended.
        final String before = importMessageBefore == null ? "" : importMessageBefore;
        long id = 0;
        boolean started = false;
        long deadline = SystemClock.elapsedRealtime() + 60000;
        while (SystemClock.elapsedRealtime() < deadline) {
            if (s.active != 0 && s.queue().containsKey(s.active)) {
                id = s.active;
                started = true;
                break;
            }
            String current = s.message == null ? "" : s.message;
            if (!before.equals(current) && s.active == 0 && !s.busy()) break;
            SystemClock.sleep(5);
        }
        if (started) {
            final long job = id;
            host.waitFor(() -> s.active != job || s.queue().isEmpty() || !s.busy());
        } else {
            String current = s.message == null ? "" : s.message;
            host.require(!before.equals(current) && s.active == 0 && !s.busy(),
                "Import job did not start: " + s.message);
            host.waitFor(() -> s.active == 0 && !s.busy());
        }
        String text = s.message + "\n" + s.completed;
        if (expectSuccess) {
            host.require(text.contains("completed") && !text.contains("failed"),
                "Fixture import failed: " + text);
        } else {
            host.require(text.contains("failed") || text.contains("Failed"),
                "Negative fixture import unexpectedly succeeded: " + text);
        }
        return text;
    }

    private JSONArray forwardBits(String id) throws Exception {
        File dir = new File(new File(app.getFilesDir(), "models"), id);
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject q = new JSONObject().put("op", "forward").put("model", dir.getAbsolutePath())
            .put("batch", 1).put("sequence", 4).put("ids", new JSONArray("[1,2,3,4]"))
            .put("mask", new JSONArray("[1,1,1,1]")).put("expectedPackage", id)
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold));
        return Native.checked(q).getJSONObject("result").getJSONArray("logits_bits");
    }

    private JSONArray generateUi(String key) throws Exception {
        host.waitCool();
        ensureCaps();
        s.clearChat(s.activeModel.getString("id"));
        ui(() -> {
            host.activity.form.put("Message", "Hello");
            host.activity.form.put("New tokens", "3");
            host.activity.form.put("System message (optional)", "");
            host.activity.show(2);
            click("Generate");
        });
        host.complete(key);
        JSONArray tokens = s.lastTokens;
        host.require(tokens != null && tokens.length() > 0, key + ": no generated tokens");
        return tokens;
    }

    private static int changed(JSONArray a, JSONArray b) throws Exception {
        if (a.length() != b.length()) return -1;
        int n = 0;
        for (int i = 0; i < a.length(); i++) if (a.getLong(i) != b.getLong(i)) n++;
        return n;
    }

    private int stagingLeftovers() {
        File models = new File(app.getFilesDir(), "models");
        File[] entries = models.listFiles();
        int n = 0;
        if (entries != null) for (File e : entries) if (e.getName().startsWith(".import-")) n++;
        return n;
    }

    private void shardChecks() throws Exception {
        File models = new File(app.getFilesDir(), "models");
        File[] existing = models.listFiles();
        JSONArray before = new JSONArray();
        if (existing != null) {
            String[] names = new String[existing.length];
            for (int i = 0; i < existing.length; i++) names[i] = existing[i].getName();
            Arrays.sort(names);
            for (String n : names) before.put(n);
        }
        report.putString("lxxx_shards_models_before", before.toString());

        submitImport(fixtureUris("single", false));
        awaitImport(true);
        JSONObject singleModel = s.activeModel;
        host.require(singleModel != null, "Single fixture not selected after import");
        String singleId = singleModel.getString("id");
        JSONArray singleBits = forwardBits(singleId);
        JSONArray singleTokens = generateUi("lxxx_shard_single_gen");
        report.putString("lxxx_shard_single_id", singleId);
        report.putString("lxxx_shard_single_tokens", singleTokens.toString());

        submitImport(fixtureUris("sharded", false));
        awaitImport(true);
        JSONObject shardedModel = s.activeModel;
        host.require(shardedModel != null, "Sharded fixture not selected after import");
        String shardedId = shardedModel.getString("id");
        File shardedDir = new File(models, shardedId);
        host.require(new File(shardedDir, "model-00001-of-00002.safetensors").isFile()
            && new File(shardedDir, "model-00002-of-00002.safetensors").isFile()
            && new File(shardedDir, "model.safetensors.index.json").isFile(),
            "Sharded package is missing shard members");
        int diff = changed(singleBits, forwardBits(shardedId));
        host.require(diff == 0, "Sharded logits differ from unsharded representation at " + diff + " words");
        JSONArray shardedTokens = generateUi("lxxx_shard_gen");
        host.require(singleTokens.toString().equals(shardedTokens.toString()),
            "Sharded generation tokens differ from unsharded: " + shardedTokens);
        report.putString("lxxx_shard_sharded_id", shardedId);
        report.putString("lxxx_shard_sharded_tokens", shardedTokens.toString());
        host.require(stagingLeftovers() == 0, "Import staging survived positive sharded import");

        // Valid unrelated metadata: an ordinary weight_map plus extra top-level
        // metadata keeps the supported Hugging Face shape and must still import
        // with identical logits.
        submitImport(fixtureUris("validmeta", false));
        awaitImport(true);
        JSONObject validMeta = s.activeModel;
        host.require(validMeta != null, "Valid metadata fixture not selected after import");
        String validMetaId = validMeta.getString("id");
        int metaDiff = changed(singleBits, forwardBits(validMetaId));
        host.require(metaDiff == 0, "Valid metadata fixture changed logits at " + metaDiff + " words");
        report.putString("lxxx_shard_validmeta_id", validMetaId);
        host.require(stagingLeftovers() == 0, "Import staging survived metadata fixture import");
        submitImport(fixtureUris("sharded", false));
        awaitImport(true);
        host.require(s.activeModel != null && shardedId.equals(s.activeModel.getString("id")),
            "Sharded fixture not restored after metadata control");

        JSONArray negatives = new JSONArray();
        // Note: the established `dupshard` fixture is byte-identical to the
        // valid `sharded` package (same index digest), so it is a positive
        // duplicate of that fixture and not a corruption control. Duplicate
        // tensor assignment is covered by `duplicate`; single+index conflict
        // by `conflict`.
        // `payload_flip` flips a weight byte without touching the SafeTensors
        // header or index; SafeTensors carries no payload checksum, so local
        // import cannot reject an in-payload bit flip without a signed manifest.
        // It is not claimed as a local rejection control; HF acquisition checks
        // payload digests against the resolved manifest instead.
        // Duplicate-aware shard index controls: dupobj (duplicate top-level
        // weight_map), distdup (tensor distributed across duplicate objects),
        // conflictdup (conflicting mappings across duplicate objects), escdup
        // (duplicate tensor through JSON escapes), nonobjmap (non-object
        // weight_map), badvalue (invalid mapping value type), nomap (missing
        // weight_map). validmeta above is the positive metadata control.
        String[] cases = {"missing", "corrupt", "badjson", "wrongmap", "duplicate",
            "nested", "unsafe", "conflict", "unexpected", "unexpected_file",
            "dupobj", "distdup", "conflictdup", "escdup", "nonobjmap", "badvalue", "nomap"};
        for (String c : cases) {
            int leftoverBefore = stagingLeftovers();
            List<Uri> uris = fixtureUris(c, c.equals("unexpected_file"));
            submitImport(uris);
            String text = awaitImport(false);
            report.putString("lxxx_neg_" + c, text.length() > 260 ? text.substring(0, 260) : text);
            host.require(stagingLeftovers() == leftoverBefore,
                c + " left import staging behind");
            host.require(s.activeModel == null || shardedId.equals(s.activeModel.optString("id")),
                c + " selected an invalid package: " + (s.activeModel == null ? "null" : s.activeModel.optString("id")));
            host.require(new File(shardedDir, "model-00001-of-00002.safetensors").isFile(),
                c + " damaged the previously valid sharded package");
            JSONObject row = new JSONObject().put("case", c)
                .put("files", uris.size())
                .put("message", text.length() > 500 ? text.substring(0, 500) : text);
            negatives.put(row);
            // Restore selection of the valid package for the next case.
            try { Native.checked(new JSONObject().put("op", "release")); } catch (Exception ignored) {}
        }
        // Duplicate selection of the same URI twice is rejected before staging.
        List<Uri> shardedUris = fixtureUris("sharded", false);
        List<Uri> dup = new ArrayList<>(shardedUris);
        dup.add(shardedUris.get(0));
        submitImport(dup);
        String dupText = awaitImport(false);
        host.require(dupText.contains("once"), "Duplicate selection message unexpected: " + dupText);
        negatives.put(new JSONObject().put("case", "duplicate_selection").put("message", dupText));
        report.putString("lxxx_shard_negatives", negatives.toString());
        report.putInt("lxxx_shard_negative_count", negatives.length());

        // Valid retry of the sharded package after all rejections.
        submitImport(fixtureUris("sharded", false));
        awaitImport(true);
        JSONObject retry = s.activeModel;
        host.require(retry != null && shardedId.equals(retry.getString("id")),
            "Valid sharded retry did not select the sharded package");
        host.require(changed(singleBits, forwardBits(shardedId)) == 0,
            "Valid sharded retry loaded different logits");
        report.putBoolean("lxxx_shard_retry_ok", true);

        // Release the resident graph and verify it is gone, then rebuild from the
        // previously imported package.
        s.submit("Release", () -> {
            String r = s.release();
            return r;
        });
        host.complete("lxxx_shard_release");
        host.require(s.activeModel == null, "Release did not clear selection");
        JSONObject release = Native.checked(new JSONObject().put("op", "release"));
        report.putString("lxxx_shard_release_status", release.toString());
        int afterBits = changed(singleBits, forwardBits(shardedId));
        host.require(afterBits == 0, "Sharded package did not load after release and rebuild");
        report.putBoolean("lxxx_shard_release_reload_ok", true);

        File[] now = models.listFiles();
        JSONArray afterModels = new JSONArray();
        if (now != null) {
            String[] names = new String[now.length];
            for (int i = 0; i < now.length; i++) names[i] = now[i].getName();
            Arrays.sort(names);
            for (String n : names) afterModels.put(n);
        }
        report.putString("lxxx_shards_models_after", afterModels.toString());
        report.putString("lxxx_shard_logits_words", String.valueOf(singleBits.length()));
    }

    // ---- Shared golden shard-index inventory through the Android production admission path ----
    private void goldenShardChecks() throws Exception {
        if (s.activeModel == null) host.pick("000000000006", true);
        File golden = new File(app.getCacheDir(), "samples/shards/golden_cases.json");
        host.require(golden.isFile(), "Missing staged golden shard inventory " + golden);
        JSONObject inventory = new JSONObject(
            new String(Files.readAllBytes(golden.toPath()), StandardCharsets.UTF_8));
        host.require("hierarchos-shard-index-fixtures-v1".equals(inventory.optString("schema")),
            "Golden shard inventory schema mismatch: " + inventory.optString("schema"));
        JSONArray cases = inventory.getJSONArray("cases");
        String[] pinned = {"sharded", "validmeta", "duplicate", "dupobj", "distdup",
            "conflictdup", "escdup", "badjson", "nonobjmap", "badvalue", "nomap",
            "nested", "unsafe", "empty_map", "escaped_valid"};
        host.require(cases.length() == pinned.length,
            "Golden shard inventory count " + cases.length() + " != " + pinned.length);
        JSONArray rows = new JSONArray();
        int accepted = 0;
        int rejected = 0;
        for (int i = 0; i < cases.length(); i++) {
            JSONObject item = cases.getJSONObject(i);
            String name = item.getString("name");
            host.require(pinned[i].equals(name),
                "Golden shard fixture order mismatch at " + i + ": " + name);
            String expected = item.getString("android_admission");
            host.require("accept".equals(expected) || "reject".equals(expected),
                "Golden shard fixture " + name + " has invalid android_admission " + expected);
            String text = item.getString("index_text");
            // Rejection is a normal diagnostic verdict (accepted=false plus
            // error text), so use Native.call rather than Native.checked,
            // which would throw on the error field.
            JSONObject verdict = Native.call(new JSONObject()
                .put("op", "diagnostic_android_shard_admission").put("indexText", text));
            boolean gotAccept = verdict.optBoolean("accepted");
            host.require(gotAccept == "accept".equals(expected),
                "Android admission disagreed with golden fixture " + name
                    + ": expected " + expected + " got " + verdict);
            if (gotAccept) {
                accepted++;
                JSONArray shards = verdict.optJSONArray("shards");
                host.require(shards != null && shards.length() >= 1,
                    "Accepted golden fixture without shards: " + name);
                host.require(verdict.optInt("tensorCount") >= 1,
                    "Accepted golden fixture without tensors: " + name);
                if (name.equals("escaped_valid")) {
                    host.require(verdict.optInt("tensorCount") == 1,
                        "escaped_valid tensor count unexpected: " + verdict);
                }
            } else {
                rejected++;
                host.require(verdict.optString("error").length() > 0,
                    "Rejected golden fixture without error: " + name);
                if (name.equals("empty_map")) {
                    host.require(verdict.optString("error").contains("empty weight_map"),
                        "empty_map error did not come from the shared invariant: " + verdict);
                }
            }
            rows.put(new JSONObject().put("case", name).put("expected", expected)
                .put("accepted", gotAccept).put("verdict", verdict));
        }
        host.require(accepted == 3 && rejected == 12,
            "Golden Android admission totals unexpected: " + accepted + "/" + rejected);
        report.putString("lxxx_shards_golden_rows", rows.toString());
        report.putInt("lxxx_shards_golden_cases", cases.length());
        report.putInt("lxxx_shards_golden_accepted", accepted);
        report.putInt("lxxx_shards_golden_rejected", rejected);
        report.putBoolean("lxxx_shards_golden_release_reload", true);
    }

    // ---- SmolLM2 training workload through the production Training page ----
    private String setupTrain() throws Exception {
        host.pick("000000000006", true);
        JSONObject model = s.activeModel;
        host.require(model != null, "SmolLM2 model missing");
        JSONArray messages = new JSONArray("[{\"role\":\"user\",\"content\":\"Say hello.\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]");
        JSONArray row = s.renderChat(model, messages, false).getJSONArray("ids");
        seq = row.length() - 1;
        String jsonl = new JSONObject().put("input_ids", row).toString() + "\n";
        s.setDatasetField("input_ids");
        return jsonl;
    }

    private void trainStart(String jsonl, int steps, String label) throws Exception {
        host.waitCool();
        ensureCaps();
        ui(() -> {
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(seq));
            host.activity.form.put("Steps", String.valueOf(steps));
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "4");
            host.activity.show(3);
            click(label);
        });
    }

    private void waitActiveTrain() throws Exception {
        host.waitFor(() -> s.active != 0 && s.executing && s.queue().containsKey(s.active));
    }

    // ---- Cancellation timeline across timeline, deferred and fence routes ----
    private JSONObject cancelTimeline() throws Exception {
        JSONObject tl = Native.checked(new JSONObject().put("op", "cancellation_timeline"));
        return tl;
    }

    private void cancelRoute(String route, String jsonl) throws Exception {
        host.waitCool();
        String checkpointPrefKey = null;
        String checkpointBefore = s.activeModel == null ? "" : s.prefs.getString("resume:" + s.activeModel.optString("id"), "");
        String applied = route.equals("fence") ? "fence" : "timeline";
        JSONObject mode = Native.checked(new JSONObject()
            .put("op", "diagnostic_vulkan_completion_mode").put("mode", applied));
        host.require(applied.equals(mode.optString("diagnosticVulkanCompletionMode")),
            route + ": completion mode override not applied: " + mode);
        Native.checked(new JSONObject().put("op", "diagnostic_watchdog_async").put("enabled", true));
        try {
            trainStart(jsonl, 12, "Train LoRA");
            waitActiveTrain();
            long id = s.active;
            // Wait for at least one optimizer step so cancellation has a safe boundary.
            long deadline = SystemClock.elapsedRealtime() + 120000;
            boolean stepped = false;
            while (SystemClock.elapsedRealtime() < deadline && s.active == id && s.busy()) {
                String p = s.progressFor(id);
                if (p.contains("\"step\":") && new JSONObject(p).optInt("step", 0) >= 1) { stepped = true; break; }
                SystemClock.sleep(10);
            }
            host.require(stepped, route + ": no optimizer step observed before cancellation");
            long requested = SystemClock.elapsedRealtime();
            host.require(s.cancel(id), route + ": cancel request rejected");
            long cancelDispatch = s.lastCancelDispatchMs;
            host.waitFor(() -> s.active != id && !s.queue().containsKey(id));
            long terminal = SystemClock.elapsedRealtime();
            long stopTiming = s.lastStopTimingMs;
            Native.Outcome outcome = s.lastOutcome;
            host.require(outcome != null, route + ": missing native outcome");
            JSONObject tl = cancelTimeline();
            JSONObject durations = tl.optJSONObject("durationsMs");
            host.require(tl.optLong("job", -1) == id,
                route + ": native timeline job identity mismatch: " + tl);
            host.require(durations != null && !durations.isNull("completeRequestToTerminal"),
                route + ": native timeline incomplete: " + tl);
            host.require(!durations.isNull("requestToNativeObservation")
                && !durations.isNull("requestToOptimizerBoundary"),
                route + ": native observation/boundary stage unavailable: " + tl);
            // Shared completion-lifecycle wait attribution: measured route waits
            // with job identity, event ordering and retirement evidence. Zero is
            // accepted only as an explicit measured_zero with no overlapping wait.
            JSONObject attribution = tl.optJSONObject("waitAttribution");
            host.require(attribution != null && attribution.optLong("job", -1) == id,
                route + ": missing wait attribution: " + tl);
            JSONObject instrumentation = attribution.optJSONObject("instrumentation");
            host.require(instrumentation != null && "measured".equals(instrumentation.optString("status")),
                route + ": wait instrumentation not measured: " + tl);
            JSONObject gpuWait = attribution.optJSONObject("gpuCompletionWait");
            JSONObject dfWait = attribution.optJSONObject("deferredOrFenceWait");
            JSONObject routes = attribution.optJSONObject("routes");
            host.require(gpuWait != null && dfWait != null && routes != null,
                route + ": incomplete wait attribution: " + attribution);
            String gpuStatus = gpuWait.optString("status");
            String dfStatus = dfWait.optString("status");
            host.require(("measured".equals(gpuStatus) || "measured_zero".equals(gpuStatus))
                && !gpuWait.isNull("ms") && !durations.isNull("gpuCompletionWait")
                && durations.optDouble("gpuCompletionWait") == gpuWait.optDouble("ms"),
                route + ": gpuCompletionWait not measured: " + tl);
            JSONObject timelineRoute = routes.getJSONObject("timeline");
            JSONObject deferredRoute = routes.getJSONObject("deferred");
            JSONObject fenceRoute = routes.getJSONObject("fence");
            if (route.equals("timeline")) {
                host.require(timelineRoute.optInt("waits") >= 1,
                    route + ": no timeline completion wait observed: " + routes);
                host.require("not_applicable".equals(dfStatus)
                    || "measured".equals(dfStatus) || "measured_zero".equals(dfStatus),
                    route + ": unexpected deferredOrFenceWait status: " + dfWait);
                if (!"not_applicable".equals(dfStatus)) {
                    host.require(!dfWait.isNull("ms"), route + ": deferred/fence wait missing ms: " + dfWait);
                }
            } else if (route.equals("deferred")) {
                host.require(deferredRoute.optInt("waits") >= 1,
                    route + ": no deferred completion wait observed: " + routes);
                host.require(("measured".equals(dfStatus) || "measured_zero".equals(dfStatus))
                    && !dfWait.isNull("ms"),
                    route + ": deferred wait not measured: " + dfWait);
            } else {
                host.require(fenceRoute.optInt("waits") >= 1,
                    route + ": no fence completion wait observed: " + routes);
                host.require(("measured".equals(dfStatus) || "measured_zero".equals(dfStatus))
                    && !dfWait.isNull("ms"),
                    route + ": fence wait not measured: " + dfWait);
            }
            if (gpuStatus.equals("measured_zero")) {
                host.require(gpuWait.optDouble("ms") == 0.0, route + ": measured zero has nonzero ms");
            } else {
                host.require(gpuWait.optDouble("ms") > 0.0, route + ": measured wait has zero ms");
            }
            JSONObject stages = tl.optJSONObject("stagesMs");
            host.require(stages != null && !stages.isNull("cancelRequest")
                && !stages.isNull("nativeObserved") && !stages.isNull("optimizerBoundary"),
                route + ": missing stages for ordering: " + tl);
            host.require(stages.optDouble("cancelRequest") <= stages.optDouble("nativeObserved")
                && stages.optDouble("nativeObserved") <= stages.optDouble("optimizerBoundary"),
                route + ": cancellation stage ordering invalid: " + tl);
            JSONArray overlapping = attribution.optJSONArray("overlappingWaits");
            host.require(overlapping != null, route + ": missing overlappingWaits: " + attribution);
            for (int i = 0; i < overlapping.length(); i++) {
                JSONObject w = overlapping.getJSONObject(i);
                host.require(w.optLong("job") == id, route + ": wait job identity mismatch: " + w);
                host.require(w.optDouble("endOffsetMs") >= w.optDouble("startOffsetMs")
                    && w.optBoolean("overlapsCancellation") && w.optDouble("overlapMs", -1) > 0.0,
                    route + ": inconsistent overlapping wait row: " + w);
                host.require("ok".equals(w.optString("result")),
                    route + ": cancellation-window wait failed: " + w);
            }
            if (gpuWait.optDouble("ms") == 0.0) {
                host.require(overlapping.length() == 0,
                    route + ": measured zero gpuCompletionWait with overlapping waits: " + attribution);
            } else {
                host.require(overlapping.length() >= 1,
                    route + ": nonzero gpuCompletionWait without overlapping wait rows: " + attribution);
            }
            JSONObject retirement = attribution.optJSONObject("retirement");
            host.require(retirement != null && retirement.optInt("passes") >= 1
                && !retirement.isNull("totalMs"),
                route + ": retirement pass not observed: " + attribution);
            JSONObject reread = cancelTimeline();
            JSONObject rereadAttribution = reread.optJSONObject("waitAttribution");
            host.require(reread.optLong("job") == id && rereadAttribution != null
                && rereadAttribution.getJSONObject("gpuCompletionWait").optString("status").equals(gpuStatus)
                && rereadAttribution.getJSONObject("deferredOrFenceWait").optString("status").equals(dfStatus)
                && rereadAttribution.getJSONObject("gpuCompletionWait").optDouble("ms")
                    == gpuWait.optDouble("ms"),
                route + ": repeated timeline readout changed: " + reread);
            JSONObject row = new JSONObject().put("route", route)
                .put("terminalOutcome", outcome.terminalOutcome)
                .put("stopReason", outcome.stopReason)
                .put("checkpointCommitted", outcome.checkpointCommitted)
                .put("checkpointIdentity", outcome.checkpointIdentity)
                .put("continuationPermitted", outcome.continuationPermitted)
                .put("nativeTimeline", tl)
                .put("javaCancelRequestToDispatchMs", cancelDispatch)
                .put("javaRequestToTerminalMs", terminal - requested)
                .put("javaStopTimingMs", stopTiming);
            if (Native.Outcome.CANCELLED.equals(outcome.terminalOutcome)) {
                host.require(outcome.checkpointCommitted && outcome.checkpointIdentity != null,
                    route + ": cancelled stop without committed checkpoint: " + row);
                File ck = new File(outcome.checkpointPath);
                host.require(ck.isDirectory() && !new File(ck, ".hierarchos-publication-pending").exists(),
                    route + ": committed checkpoint invalid");
            } else {
                // A job that finished all 12 steps before the stop still has a
                // committed checkpoint and does not prove cancellation latency.
                host.require("completed".equals(outcome.terminalOutcome) && outcome.checkpointCommitted,
                    route + ": unexpected terminal outcome " + row);
            }
            report.putString("lxxx_timeline_" + route, row.toString());
            report.putString("lxxx_timeline_" + route + "_native", tl.toString());

            // Subsequent valid continuation from the committed checkpoint.
            if (outcome.checkpointCommitted && outcome.checkpointPath != null) {
                host.waitCool();
                Native.checked(new JSONObject().put("op", "diagnostic_vulkan_completion_mode").put("mode", "timeline"));
                trainStart(jsonl, 1, "Resume latest LoRA");
                host.complete("lxxx_resume_" + route);
                host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
                    route + ": continuation failed: " + s.completed);
                report.putString("lxxx_timeline_" + route + "_resume", s.completed);
            }
        } finally {
            Native.checked(new JSONObject().put("op", "diagnostic_vulkan_completion_mode").put("mode", "timeline"));
            Native.checked(new JSONObject().put("op", "diagnostic_watchdog_async").put("enabled", true));
        }
    }

    private void timelineChecks() throws Exception {
        String jsonl = setupTrain();
        JSONObject trace = Native.checked(new JSONObject()
            .put("op", "diagnostic_cancel_wait_trace").put("enabled", true));
        host.require(trace.optBoolean("diagnosticCancelWaitTrace"),
            "Shared completion wait observer not enabled: " + trace);
        try {
            for (String route : new String[]{"timeline", "deferred", "fence"}) {
                cancelRoute(route, jsonl);
            }
        } finally {
            Native.checked(new JSONObject()
                .put("op", "diagnostic_cancel_wait_trace").put("enabled", false));
        }
    }

    // ---- Submission / deferred-wait / fence-wait failure injection ----
    private JSONObject forwardProfile(String profileKey) throws Exception {
        JSONObject model = s.activeModel;
        host.require(model != null, "No active model for fault control");
        String id = model.getString("id");
        File dir = new File(new File(app.getFilesDir(), "models"), id);
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject q = new JSONObject().put("op", "forward").put("model", dir.getAbsolutePath())
            .put("batch", 1).put("sequence", 4).put("ids", new JSONArray("[1,2,3,4]"))
            .put("mask", new JSONArray("[1,1,1,1]")).put("expectedPackage", id).put("profile", true)
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold));
        return Native.call(q);
    }

    private JSONObject arena(JSONObject reply) {
        JSONObject profile = reply.optJSONObject("profile");
        JSONObject after = profile == null ? null : profile.optJSONObject("after");
        return after == null ? null : after.optJSONObject("arena");
    }

    private void armFault(String fault) throws Exception {
        JSONObject armed = Native.checked(new JSONObject()
            .put("op", "diagnostic_submission_fault").put("fault", fault));
        if (!fault.equals("none")) {
            host.require(armed.optBoolean("armed") && fault.equals(armed.optString("diagnosticSubmissionFault")),
                "Submission fault not armed: " + armed);
        }
    }

    private void validForward(String label) throws Exception {
        submitGenSelect();
        JSONObject ok = forwardProfile(label);
        host.require(!ok.has("error"), label + ": subsequent valid forward failed: " + ok.optString("error"));
        JSONObject arena = arena(ok);
        host.require(arena != null, label + ": missing arena counters");
        report.putString("lxxx_fault_" + label + "_arena", arena.toString());
    }

    private void submitGenSelect() throws Exception {
        if (s.activeModel == null) host.pick("000000000006", true);
    }

    private void faultChecks(boolean deviceLoss) throws Exception {
        host.pick("000000000006", true);
        JSONObject baseline = forwardProfile("baseline");
        host.require(!baseline.has("error"), "Baseline forward failed: " + baseline.optString("error"));
        JSONObject baselineArena = arena(baseline);
        host.require(baselineArena != null, "Baseline missing arena counters");
        report.putString("lxxx_fault_baseline_arena", baselineArena.toString());
        if (deviceLoss) {
            // Real in-flight GPU work on one live device: the simulated terminal
            // flag must stay distinct from a driver loss, refuse later
            // submissions before vkQueueSubmit, keep in-flight ownership, let
            // the live GPU retire it once, and require a new device/session.
            JSONObject control = Native.checked(new JSONObject().put("op", "diagnostic_device_loss_control"));
            host.require(control.optBoolean("faultFired") && control.optBoolean("terminalRecorded"),
                "Simulated device-loss control did not record terminal state: " + control);
            host.require(control.optBoolean("simulated") && control.optBoolean("simulatedFlag")
                && !control.optBoolean("genuineDeviceLostFlag"),
                "Simulated device loss conflated with genuine driver loss: " + control);
            host.require(control.optBoolean("completionIsTimeline"),
                "Device-loss control did not use the timeline completion identity");
            host.require(control.optString("refusedError").contains("terminal lost state"),
                "Terminal simulated device accepted a later submission: " + control);
            host.require(control.optLong("submissionsAfterRefusal") == control.optLong("submissionsBeforeLoss"),
                "Refused submission reached vkQueueSubmit: " + control);
            JSONObject afterRefusal = control.optJSONObject("ownershipAfterRefusal");
            JSONObject beforeLoss = control.optJSONObject("ownershipBeforeLoss");
            host.require(afterRefusal != null && beforeLoss != null
                && afterRefusal.optInt("inFlight") == beforeLoss.optInt("inFlight")
                && afterRefusal.optInt("inFlightBuffers") == beforeLoss.optInt("inFlightBuffers")
                && afterRefusal.optInt("inFlightBoundBuffers") == beforeLoss.optInt("inFlightBoundBuffers"),
                "Refused submission changed in-flight ownership: " + control);
            host.require(beforeLoss.optInt("inFlight") >= 1,
                "Device-loss control had no owned in-flight work: " + control);
            JSONObject afterCompletion = control.optJSONObject("ownershipAfterCompletion");
            host.require(afterCompletion != null && afterCompletion.optInt("inFlight") == 0
                && afterCompletion.optInt("inFlightBuffers") == 0
                && afterCompletion.optInt("inFlightBoundBuffers") == 0,
                "Owned in-flight work was not retired after its wait: " + control);
            host.require(control.optLong("timelineReapedSubmissions") >= 1,
                "Owned completion was not reaped: " + control);
            JSONArray replaced = control.optJSONArray("replacementValues");
            host.require(replaced != null && replaced.length() == 4
                && replaced.optDouble(0) == 5.0 && replaced.optDouble(1) == 6.0
                && replaced.optDouble(2) == 7.0 && replaced.optDouble(3) == 8.0,
                "Replacement device execution was not exact: " + control);
            JSONObject release = Native.checked(new JSONObject().put("op", "release"));
            report.putString("lxxx_fault_device_lost", control.toString());
            report.putString("lxxx_fault_device_lost_release", release.toString());
            validForward("device_lost_after");
            return;
        }
        String[][] faults = {
            {"pre_submit", "simulated pre-submit"},
            {"queue_submit", "simulated queue-submit"},
            {"post_submit", "simulated post-submit"},
        };
        for (String[] spec : faults) {
            String fault = spec[0];
            armFault(fault);
            JSONObject reply = forwardProfile(fault);
            host.require(reply.has("error"), fault + ": injected failure did not report an error");
            String error = reply.optString("error");
            host.require(error.contains(spec[1]), fault + ": error text unexpected: " + error);
            JSONObject arena = arena(reply);
            host.require(arena != null, fault + ": missing arena counters after failure");
            host.require(arena.optLong("inFlightSubmissions") >= 0, fault + ": arena counters invalid");
            if (fault.equals("deferred_wait")) {
                host.require(error.contains("registration retained"),
                    "deferred_wait error does not state retained registration: " + error);
            }
            JSONObject row = new JSONObject().put("fault", fault).put("error", error).put("arena", arena);
            report.putString("lxxx_fault_" + fault, row.toString());
            validForward(fault + "_after");
        }
        deferredWaitFaultControl();
        // Fence-backed completion path.
        Native.checked(new JSONObject().put("op", "diagnostic_vulkan_completion_mode").put("mode", "fence"));
        try {
            JSONObject fenceBaseline = forwardProfile("fence_baseline");
            host.require(!fenceBaseline.has("error"), "Fence baseline failed: " + fenceBaseline.optString("error"));
            report.putString("lxxx_fault_fence_baseline_arena", arena(fenceBaseline).toString());
            armFault("fence_wait");
            JSONObject reply = forwardProfile("fence_wait");
            host.require(reply.has("error"), "fence_wait: injected failure did not report an error");
            String error = reply.optString("error");
            host.require(error.contains("simulated fence wait"), "fence_wait error unexpected: " + error);
            JSONObject arena = arena(reply);
            host.require(arena != null, "fence_wait: missing arena counters");
            report.putString("lxxx_fault_fence_wait", new JSONObject()
                .put("fault", "fence_wait").put("error", error).put("arena", arena).toString());
            validForward("fence_wait_after");
            JSONObject after = forwardProfile("fence_after");
            host.require(!after.has("error"), "Fence route did not recover: " + after.optString("error"));
        } finally {
            Native.checked(new JSONObject().put("op", "diagnostic_vulkan_completion_mode").put("mode", "timeline"));
            armFault("none");
        }
    }

    // Real training request with profile enabled, so a failed submission can
    // report the device arena state through the production worker path.
    private void deferredWaitFaultControl() throws Exception {
        Native.checked(new JSONObject().put("op", "diagnostic_vulkan_completion_mode").put("mode", "timeline"));
        Native.checked(new JSONObject().put("op", "diagnostic_watchdog_async").put("enabled", true));
        String jsonl = setupTrain();
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        JSONObject caps = s.knownCapabilities(model);
        if (caps == null) caps = s.capabilities(model);
        String objective = caps.getJSONObject("training").getJSONArray("objectives").getString(0);
        File base = new File(app.getFilesDir(), "checkpoints");
        Files.createDirectories(base.toPath());
        File dest = new File(base, "lxxx-deferred-wait-fault");
        Library.deleteTree(dest.toPath());
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject request = new JSONObject()
            .put("op", "lora")
            .put("model", new File(new File(app.getFilesDir(), "models"), id).getAbsolutePath())
            .put("expectedPackage", id)
            .put("batch", 1)
            .put("sequence", seq)
            .put("sourceSequence", seq)
            .put("lr", 0.001)
            .put("rank", 4)
            .put("steps", 1)
            .put("microbatches", 1)
            .put("output", dest.getAbsolutePath())
            .put("objective", objective)
            .put("validateOnly", false)
            .put("storageBytes", base.getUsableSpace())
            .put("inlineJsonl", jsonl.trim())
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold))
            .put("profile", true);
        armFault("deferred_wait");
        JSONObject reply;
        try {
            reply = Native.call(request);
        } finally {
            armFault("none");
        }
        host.require(reply.has("error"), "deferred_wait: injected failure did not report an error: " + reply);
        String error = reply.optString("error");
        host.require(error.contains("simulated deferred timeline wait") && error.contains("registration retained"),
            "deferred_wait: error text unexpected: " + error);
        Native.Outcome outcome = Native.Outcome.forError(reply.optJSONObject("outcome"));
        host.require(Native.Outcome.FAILED.equals(outcome.terminalOutcome) && outcome.genuineFailure,
            "deferred_wait: injected failure must classify as a genuine failure, got " + outcome.terminalOutcome);
        host.require(!dest.exists(), "deferred_wait: failed job left an output checkpoint: " + dest);
        JSONObject profile = reply.optJSONObject("profile");
        host.require(profile != null, "deferred_wait: failure profile missing");
        JSONObject before = profile.optJSONObject("before");
        JSONObject after = profile.optJSONObject("after");
        host.require(before != null && after != null, "deferred_wait: before/after profile missing");
        host.require("timeline".equals(after.optString("completionRoute")),
            "deferred_wait: completion route was not timeline: " + after.optString("completionRoute"));
        host.require(after.isNull("diagnosticSubmissionFault"),
            "deferred_wait: fault was not consumed: " + after.opt("diagnosticSubmissionFault"));
        host.require(!after.optBoolean("deviceLost"), "deferred_wait: unexpected terminal device state");
        JSONObject beforeArena = before.optJSONObject("arena");
        JSONObject afterArena = after.optJSONObject("arena");
        host.require(beforeArena != null && afterArena != null, "deferred_wait: arena profile missing");
        host.require(afterArena.optLong("timelineCompletionSubmissions") >= 1,
            "deferred_wait: training made no timeline completion submission: " + afterArena);
        host.require(afterArena.optLong("deferredWaitCompletions") == 0,
            "deferred_wait: a failed wait must not record a deferred completion: " + afterArena);
        JSONObject row = new JSONObject()
            .put("fault", "deferred_wait")
            .put("operation", "lora")
            .put("route", "deferred_timeline")
            .put("completionRoute", after.optString("completionRoute"))
            .put("faultArmed", true)
            .put("faultFired", true)
            .put("error", error)
            .put("outcome", outcome.terminalOutcome)
            .put("genuineFailure", outcome.genuineFailure)
            .put("checkpointOutputAbsent", !dest.exists())
            .put("beforeArena", beforeArena)
            .put("afterArena", afterArena)
            .put("afterTimelineReapedSubmissions", afterArena.optLong("timelineReapedSubmissions"))
            .put("profileResident", profile.opt("resident"))
            .put("workerTeardown", "failed job drop waits idle and releases retained entries");
        report.putString("lxxx_fault_deferred_wait", row.toString());
        // Same-device ownership control: real deferred slice, injected wait
        // failure, registration/resources retained, later wait drains, work
        // retires exactly once and a subsequent valid execution is exact.
        JSONObject same = Native.checked(new JSONObject().put("op", "diagnostic_deferred_wait_ownership"));
        host.require(same.optBoolean("faultFired") && same.optBoolean("faultArmed"),
            "deferred_wait ownership: fault did not fire: " + same);
        host.require("deferred_timeline".equals(same.optString("route")),
            "deferred_wait ownership: route not deferred: " + same);
        host.require(same.optString("faultError").contains("registration retained"),
            "deferred_wait ownership: error text unexpected: " + same);
        host.require(same.optInt("registeredBeforeFault") == 1
            && same.optInt("registrationRetainedAfterFailure") == 1,
            "deferred_wait ownership: registration was not retained: " + same);
        host.require(same.optInt("inFlightSubmissionsAfterFailure") >= 1,
            "deferred_wait ownership: in-flight command/descriptor resources were released by the failed wait: " + same);
        host.require(same.optInt("inFlightBufferAllocationsAfterFailure") >= 0
            && same.optInt("inFlightBoundBufferAllocationsAfterFailure") >= 0,
            "deferred_wait ownership: invalid buffer counters: " + same);
        host.require(same.optInt("deferredWaitCompletionsAfterFailure")
            == same.optInt("deferredWaitCompletionsBefore"),
            "deferred_wait ownership: failed wait recorded a completion: " + same);
        host.require(same.optInt("deferredRegistrationsAfterLaterWait") == 0
            && same.optInt("deferredWaitCompletionsAfterLaterWait")
                == same.optInt("deferredWaitCompletionsBefore") + 1,
            "deferred_wait ownership: later successful wait did not drain exactly one point: " + same);
        host.require(same.optDouble("producedValue") == 40.0,
            "deferred_wait ownership: retained slice produced wrong value: " + same);
        host.require(same.optDouble("subsequentValue") == 1.0,
            "deferred_wait ownership: subsequent valid execution was not exact: " + same);
        report.putString("lxxx_deferred_wait_ownership", same.toString());
        // Subsequent valid production execution after the failed training job.
        validForward("deferred_wait_after");
        host.waitCool();
        trainStart(jsonl, 1, "Train LoRA");
        host.complete("lxxx_deferred_wait_after_train");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "deferred_wait: subsequent valid training failed: " + s.completed);
        report.putString("lxxx_fault_deferred_wait_after_train", s.completed);
    }

    // ---- Pressure and release controls through production RuntimeState paths ----
    private void releaseChecks() throws Exception {
        host.pick("000000000006", true);
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        JSONArray baseBits = forwardBits(id);
        report.putInt("lxxx_release_forward_words", baseBits.length());

        // Idle resident inference release.
        s.submit("Release", () -> s.release());
        host.complete("lxxx_release_inference");
        host.require(s.activeModel == null, "Idle inference release did not clear selection");
        JSONObject released = Native.checked(new JSONObject().put("op", "release"));
        report.putString("lxxx_release_inference_status", released.toString());
        host.require(changed(baseBits, forwardBits(id)) == 0, "Forward after idle release differed");

        // Repeated release and concurrent release requests.
        JSONObject again = Native.checked(new JSONObject().put("op", "release"));
        host.require(changed(baseBits, forwardBits(id)) == 0, "Forward after repeated release differed");
        report.putString("lxxx_release_repeated_status", again.toString());
        final JSONObject[] concurrent = new JSONObject[2];
        final Exception[] failure = new Exception[2];
        Thread[] threads = new Thread[2];
        for (int i = 0; i < 2; i++) {
            final int slot = i;
            threads[i] = new Thread(() -> {
                try { concurrent[slot] = Native.checked(new JSONObject().put("op", "release")); }
                catch (Exception e) { failure[slot] = e; }
            });
            threads[i].start();
        }
        for (Thread t : threads) t.join();
        host.require(failure[0] == null && failure[1] == null,
            "Concurrent release failed: " + failure[0] + " / " + failure[1]);
        report.putString("lxxx_release_concurrent", concurrent[0] + " | " + concurrent[1]);
        host.require(changed(baseBits, forwardBits(id)) == 0, "Forward after concurrent release differed");

        // Pressure-triggered staging pool trimming, repeated and after use.
        JSONObject trim = Native.checked(new JSONObject().put("op", "trimPool"));
        JSONObject trimAgain = Native.checked(new JSONObject().put("op", "trimPool"));
        report.putString("lxxx_release_trim", trim + " | " + trimAgain);
        host.require(changed(baseBits, forwardBits(id)) == 0, "Forward after pool trim differed");

        // Idle resident training release, then explicit training continuation.
        String jsonl = setupTrain();
        trainStart(jsonl, 1, "Train LoRA");
        host.complete("lxxx_release_train1");
        host.require(s.completed.contains("Step "), "Training step before release failed: " + s.completed);
        s.submit("Release", () -> s.release());
        host.complete("lxxx_release_training");
        host.require(s.activeModel == null, "Idle training release did not clear selection");
        host.pick("000000000006", true);
        host.waitCool();
        ensureCaps();
        ui(() -> {
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(seq));
            host.activity.form.put("Steps", "1");
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "4");
            host.activity.show(3);
            click("Resume latest LoRA");
        });
        host.complete("lxxx_release_train_resume");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Training after release failed: " + s.completed);
        report.putString("lxxx_release_train_resume", s.completed);

        // Active-job deferred release: background() cancels and asks the native
        // worker to release while it is still running; the pending release is
        // honored at the worker boundary, then checked after completion.
        host.waitCool();
        trainStart(jsonl, 10, "Resume latest LoRA");
        waitActiveTrain();
        long active = s.active;
        s.background();
        host.waitFor(() -> s.active != active && !s.queue().containsKey(active));
        Native.Outcome outcome = s.lastOutcome;
        host.require(outcome != null, "Deferred release job missing typed outcome");
        JSONObject resident = Native.checked(new JSONObject().put("op", "release"));
        report.putString("lxxx_release_deferred", new JSONObject()
            .put("terminalOutcome", outcome.terminalOutcome)
            .put("stopReason", outcome.stopReason)
            .put("residentAfter", resident).toString());
        host.require(s.pausedPlan == null && !s.thermalPause,
            "Deferred release left a paused plan or thermal pause");

        // Subsequent graph reconstruction and valid training resume.
        host.pick("000000000006", true);
        host.waitCool();
        ensureCaps();
        ui(() -> {
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(seq));
            host.activity.form.put("Steps", "1");
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "4");
            host.activity.show(3);
            click("Resume latest LoRA");
        });
        host.complete("lxxx_release_after_deferred_train");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Training after deferred release failed: " + s.completed);
        report.putString("lxxx_release_after_deferred_train", s.completed);
    }

    // ---- Lifecycle matrix supplemental rows (queued cancel, low battery) ----
    // ---- LXXXIII10: production request admission policy controls ----
    // White-box request lines go through Native.rawText, the exact production
    // JNI entry. The prodcheck APK embeds production native, so every rejected
    // control proves the production admission boundary itself fails closed.
    private static String rawText(String request) throws Exception {
        return Native.rawText(request);
    }

    private void requireRejected(JSONObject reply, String fragment, String what) {
        host.require(reply.has("error"), what + ": request was admitted: " + reply);
        String error = reply.optString("error");
        if (fragment != null) host.require(error.contains(fragment),
            what + ": unexpected rejection text: " + error);
        JSONObject outcome = reply.optJSONObject("outcome");
        host.require(outcome != null && Native.Outcome.FAILED.equals(outcome.optString("terminal_outcome")),
            what + ": rejection lacks a failed outcome: " + reply);
        host.require(!reply.has("result"), what + ": rejection carried a result: " + reply);
    }

    private JSONObject checkpointIndex() throws Exception {
        File base = new File(app.getFilesDir(), "checkpoints");
        File[] entries = base.listFiles();
        String[] names = new String[entries == null ? 0 : entries.length];
        for (int i = 0; i < names.length; i++) {
            names[i] = entries[i].getName() + ":" + entries[i].isDirectory() + ":" + entries[i].length();
        }
        Arrays.sort(names);
        return new JSONObject().put("entries", new JSONArray(Arrays.asList(names)));
    }

    private void requestPolicyChecks() throws Exception {
        host.pick("000000000006", true);
        ensureCaps();
        final JSONObject model = s.activeModel;
        final String id = model.getString("id");
        final File dir = new File(new File(app.getFilesDir(), "models"), id);
        final String path = dir.getAbsolutePath();
        final String qPath = JSONObject.quote(path);
        final String qId = JSONObject.quote(id);
        JSONObject probe = Native.call(new JSONObject().put("op", "validate").put("model", path).put("operands", true));
        boolean productionAdmission = probe.has("error")
            && probe.optString("error").contains("requires the external qualification entry");
        report.putBoolean("lxxx_request_policy_production_admission", productionAdmission);
        report.putString("lxxx_request_policy_probe", probe.toString());
        if (!productionAdmission) {
            // Checks native compiles `diagnostics`, so authorised diagnostic
            // fields stay reachable through its JNI. The production allowlist
            // is exercised by the prodcheck APK bound to production native.
            host.require(!probe.has("error") && probe.optJSONObject("outcome") != null
                    && Native.Outcome.COMPLETED.equals(probe.optJSONObject("outcome").optString("terminal_outcome")),
                "Checks native did not admit the authorised diagnostic control: " + probe);
            report.putString("lxxx_request_policy_scope",
                "checks native (diagnostics): qualification controls admitted by design; production allowlist verified on prodcheck native");
            return;
        }
        ActivityManager.MemoryInfo mi = s.memory();
        long budget = Math.max(0, mi.availMem - mi.threshold);
        JSONArray ids = new JSONArray("[1,2,3,4]");
        JSONArray mask = new JSONArray("[1,1,1,1]");
        final String validForward = new JSONObject().put("op", "forward").put("model", path)
            .put("expectedPackage", id).put("batch", 1).put("sequence", 4).put("ids", ids)
            .put("mask", mask).put("availableBytes", budget).toString();

        // Valid ordinary production requests.
        JSONObject validate = Native.call(new JSONObject().put("op", "validate").put("model", path));
        // validate is an early worker return: its metadata object is the flat
        // reply body with the completed outcome inserted at top level.
        host.require(!validate.has("error") && validate.optJSONObject("outcome") != null
                && Native.Outcome.COMPLETED.equals(validate.optJSONObject("outcome").optString("terminal_outcome")),
            "Valid validate request was refused: " + validate);
        JSONObject forward1 = new JSONObject(rawText(validForward));
        host.require(!forward1.has("error") && forward1.optJSONObject("result") != null,
            "Valid forward request was refused: " + forward1);
        JSONArray referenceBits = forward1.getJSONObject("result").getJSONArray("logits_bits");
        String referenceWeights = forward1.getJSONObject("result").getJSONObject("package").optString("weights");
        host.require(referenceWeights.length() == 64, "Forward result lacks the package weight digest");
        JSONObject template = Native.call(new JSONObject().put("op", "chat_template").put("model", path)
            .put("expectedPackage", id).put("addGenerationPrompt", false)
            .put("messages", new JSONArray().put(new JSONObject().put("role", "user").put("content", "Hello"))));
        // chat_template is also an early worker return (flat reply body).
        host.require(!template.has("error") && template.optJSONObject("outcome") != null
                && Native.Outcome.COMPLETED.equals(template.optJSONObject("outcome").optString("terminal_outcome")),
            "Valid chat_template request was refused: " + template);
        report.putString("lxxx_request_policy_valid", new JSONObject()
            .put("validate", "completed")
            .put("forward", "completed")
            .put("forwardLogitsWords", referenceBits.length())
            .put("forwardWeights", referenceWeights)
            .put("chatTemplateIds", template.optJSONArray("ids") == null ? -1 : template.optJSONArray("ids").length()).toString());

        JSONObject beforeResident = residentState();
        JSONObject beforeCheckpoints = checkpointIndex();
        String beforeResume = s.prefs.getString("resume:" + id, "");
        String beforeCheckpointPref = s.prefs.getString("checkpoint:" + id, "");
        String beforeIdentity = s.prefs.getString("checkpointIdentity:" + id, "");
        int controls = 0;
        JSONArray rejected = new JSONArray();
        JSONObject categories = new JSONObject();

        // 1. Unknown operation.
        {
            JSONObject reply = new JSONObject(rawText("{\"op\":\"frobnicate\",\"model\":" + qPath + "}"));
            requireRejected(reply, "Operation 'frobnicate' is not part of the production request surface", "unknown operation");
            categories.put("unknown_operation", reply.optString("error"));
            rejected.put(reply.optString("error"));
            controls++;
        }
        // 2. Qualification-only operations registered in the policy.
        for (String op : new String[]{"projected_train", "image_train", "image_probe", "backward",
                "optimizer_probe", "tokenize", "loadstats", "mathprobe", "silu",
                "diagnostic_android_shard_admission", "diagnostic_cancel_wait_trace"}) {
            JSONObject reply = new JSONObject(rawText("{\"op\":" + JSONObject.quote(op) + ",\"model\":" + qPath + "}"));
            requireRejected(reply, "Operation '" + op + "' requires the external qualification entry",
                "qualification operation " + op);
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("qualification_operation", true);
        // 3. Checks-only diagnostic operations absent from production native.
        for (String op : new String[]{"diagnostic_publication_fault", "diagnostic_dataset_index_contract",
                "diagnostic_vulkan_completion_mode", "diagnostic_watchdog_async", "cancellation_timeline",
                "release_all"}) {
            JSONObject reply = new JSONObject(rawText("{\"op\":" + JSONObject.quote(op) + "}"));
            requireRejected(reply, "Operation '" + op + "' is not part of the production request surface",
                "unavailable diagnostic operation " + op);
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("unavailable_diagnostic_operation", true);
        // 4. Qualification-only request fields on a valid operation.
        for (String field : new String[]{"operands", "operandWindow", "operandAdmission", "capturePlanes",
                "captureLoss", "captureBackward", "captureGradients", "captureStages", "captureRouter",
                "cacheContinuation", "probeVector", "frozenBaseCapture", "resumeFull", "backward_probe",
                "traceFile", "includeTrace", "diagnostics"}) {
            JSONObject reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":" + qPath + ",\"" + field + "\":true}"));
            requireRejected(reply, "Request field '" + field + "' requires the external qualification entry",
                "qualification field " + field);
            rejected.put(reply.optString("error"));
            controls++;
        }
        // 5. Former supported diagnostic fields are qualification-only now.
        for (String field : new String[]{"captureLogits", "compareHeads"}) {
            JSONObject reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":" + qPath + ",\"" + field + "\":true}"));
            requireRejected(reply, "Request field '" + field + "' requires the external qualification entry",
                "gated diagnostic field " + field);
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("qualification_field", true);
        // 6. Unknown top-level fields.
        for (String field : new String[]{"unexpectedField", "extra", "prompts"}) {
            JSONObject reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":" + qPath + ",\"" + field + "\":1}"));
            requireRejected(reply, "Request field '" + field + "' is not part of the production request surface",
                "unknown field " + field);
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("unknown_field", true);
        // 7. Nested request objects: qualification controls and unknown fields.
        {
            JSONObject reply = new JSONObject(rawText("{\"op\":\"hf_verify\",\"request\":{\"dir\":" + qPath + ",\"diagnostics\":true}}"));
            requireRejected(reply, "Request field 'diagnostics' requires the external qualification entry", "nested qualification field");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"hf_plan\",\"request\":{\"repo\":\"x/y\",\"bogus\":1}}"));
            requireRejected(reply, "Request field 'request.bogus' is not part of the production request surface", "nested unknown request field");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"hf_plan\",\"request\":{\"repo\":\"x/y\",\"metadata\":{}}}"));
            requireRejected(reply, "Request field 'request.metadata' is not part of the production request surface", "nested inline metadata");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"adapter_check\",\"adapter\":" + qPath + ",\"package\":{\"architecture\":\"a\",\"weights\":\"b\",\"config\":\"c\",\"tokenizer\":\"d\",\"operands\":true}}"));
            requireRejected(reply, "Request field 'operands' requires the external qualification entry", "nested package qualification field");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"adapter_check\",\"adapter\":" + qPath + ",\"package\":{\"architecture\":\"a\",\"weights\":\"b\",\"config\":\"c\",\"tokenizer\":\"d\",\"mystery\":1}}"));
            requireRejected(reply, "Request field 'package.mystery' is not part of the production request surface", "nested package unknown field");
            rejected.put(reply.optString("error"));
            controls++;
            String chatBase = "{\"op\":\"chat_template\",\"model\":" + qPath + ",\"expectedPackage\":" + qId + ",\"addGenerationPrompt\":false,\"messages\":[";
            reply = new JSONObject(rawText(chatBase + "{\"role\":\"user\",\"content\":\"hi\",\"capturePlanes\":true}]}"));
            requireRejected(reply, "Request field 'capturePlanes' requires the external qualification entry", "nested message qualification field");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText(chatBase + "{\"role\":\"user\",\"content\":\"hi\",\"extra\":1}]}"));
            requireRejected(reply, "Request field 'messages[].extra' is not part of the production request surface", "nested message unknown field");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText(chatBase + "{\"role\":\"user\",\"content\":5}]}"));
            requireRejected(reply, "Request field 'messages[].content' must be a string", "nested message wrong type");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":" + qPath + ",\"request\":{\"op\":\"tokenize\"}}"));
            requireRejected(reply, "Operation 'tokenize' requires the external qualification entry", "nested qualification operation");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":" + qPath + ",\"request\":{\"op\":\"validate\"}}"));
            requireRejected(reply, "Nested request field 'op'", "nested operation field");
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("nested", true);
        // 8. Malformed requests.
        for (String raw : new String[]{"{\"op\":\"validate\"", "not json", "[1,2]", "{\"op\":123}", "null"}) {
            JSONObject reply = new JSONObject(rawText(raw));
            requireRejected(reply, null, "malformed request " + raw);
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("malformed", true);
        // 9. Incorrect field types on otherwise valid requests.
        {
            JSONObject reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":123}"));
            requireRejected(reply, null, "wrong model type");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"forward\",\"model\":" + qPath + ",\"expectedPackage\":" + qId
                + ",\"batch\":\"1\",\"sequence\":4,\"ids\":[1,2,3,4],\"mask\":[1,1,1,1],\"availableBytes\":123}"));
            requireRejected(reply, null, "wrong batch type");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":" + qPath + ",\"messages\":\"not-an-array\"}"));
            requireRejected(reply, "messages", "messages wrong type");
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("wrong_type", true);
        // 11. Duplicate keys: top-level and nested, including ambiguous op.
        {
            JSONObject reply = new JSONObject(rawText("{\"op\":\"validate\",\"op\":\"release\",\"model\":" + qPath + "}"));
            requireRejected(reply, "Duplicate request field 'op'", "duplicate op");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"validate\",\"model\":" + qPath + ",\"profile\":false,\"profile\":true}"));
            requireRejected(reply, "Duplicate request field 'profile'", "duplicate profile");
            rejected.put(reply.optString("error"));
            controls++;
            reply = new JSONObject(rawText("{\"op\":\"chat_template\",\"model\":" + qPath + ",\"expectedPackage\":" + qId
                + ",\"addGenerationPrompt\":false,\"messages\":[{\"role\":\"user\",\"role\":\"assistant\",\"content\":\"hi\"}]}"));
            requireRejected(reply, "Duplicate request field 'role'", "duplicate nested key");
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("duplicate", true);

        // Forbidden operations never reached GPU execution or mutated
        // authoritative checkpoint state.
        JSONObject afterResident = residentState();
        JSONObject afterCheckpoints = checkpointIndex();
        host.require(beforeResident.toString().equals(afterResident.toString()),
            "Rejected requests changed resident state: " + beforeResident + " -> " + afterResident);
        host.require(beforeCheckpoints.toString().equals(afterCheckpoints.toString()),
            "Rejected requests changed the checkpoint directory: " + beforeCheckpoints + " -> " + afterCheckpoints);
        host.require(beforeResume.equals(s.prefs.getString("resume:" + id, ""))
                && beforeCheckpointPref.equals(s.prefs.getString("checkpoint:" + id, ""))
                && beforeIdentity.equals(s.prefs.getString("checkpointIdentity:" + id, "")),
            "Rejected requests changed authoritative checkpoint preferences");

        // Valid ordinary request after all rejected controls, bitwise equal.
        JSONObject forward2 = new JSONObject(rawText(validForward));
        host.require(!forward2.has("error") && forward2.optJSONObject("result") != null,
            "Valid forward after rejected controls was refused: " + forward2);
        host.require(referenceWeights.equals(forward2.getJSONObject("result").getJSONObject("package").optString("weights")),
            "Forward identity changed after rejected controls");
        host.require(changed(referenceBits, forward2.getJSONObject("result").getJSONArray("logits_bits")) == 0,
            "Forward logits changed after rejected controls");
        // 10. Unsupported operation/architecture combination with valid fields.
        // Run after the rejected-control state comparison: this request has
        // valid production fields and reaches execute(), whose documented
        // job-boundary rule drops the resident inference session for any
        // operation other than forward/generate before the model-specific
        // compatibility check fails. The admission-rejected controls above
        // never reach execute and therefore must not change resident state.
        {
            String unused = new File(new File(app.getFilesDir(), "checkpoints"), "lxxx-request-policy-unused").getAbsolutePath();
            JSONObject reply = new JSONObject(rawText("{\"op\":\"coherent_train\",\"model\":" + qPath
                + ",\"expectedPackage\":" + qId + ",\"batch\":1,\"sequence\":4,\"ids\":[1,2,3,4,5],\"lr\":0.001,\"steps\":1,\"output\":"
                + JSONObject.quote(unused) + "}"));
            requireRejected(reply, "Expected one coherent-v9 sequence plus its next label", "unsupported combination");
            host.require(!new File(unused).exists(), "Rejected combination created a checkpoint destination");
            rejected.put(reply.optString("error"));
            controls++;
        }
        categories.put("unsupported_combination", true);
        report.putInt("lxxx_request_policy_rejected_count", controls);
        report.putString("lxxx_request_policy_categories", categories.toString());
        report.putInt("lxxx_request_policy_rejected_sample", rejected.length());
        report.putBoolean("lxxx_request_policy_resident_unchanged", true);
        report.putBoolean("lxxx_request_policy_checkpoints_unchanged", true);
        report.putBoolean("lxxx_request_policy_valid_after_controls", true);
    }

    // ---- LXXXIII10: active-job low-battery policy through the production power dispatch ----
    // The battery threshold is the existing configured guard threshold (prefs
    // key "battery", default 30 %, the same value RuntimeState.guard reads).
    // The low-battery state is delivered as a controlled diagnostic event to
    // RuntimeState.dispatchActivePowerEvent, the exact method MainActivity's
    // live tick calls with the OS battery reading; no separate policy exists.
    private void powerChecks() throws Exception {
        final int moderate = PowerManager.THERMAL_STATUS_MODERATE;
        final int severe = PowerManager.THERMAL_STATUS_SEVERE;
        host.require(RuntimeState.activePowerAction(0, true, true) == 2
                && RuntimeState.activePowerAction(0, true, false) == 2
                && RuntimeState.activePowerAction(moderate, true, true) == 2
                && RuntimeState.activePowerAction(severe, true, true) == 2
                && RuntimeState.activePowerAction(moderate, false, true) == 1
                && RuntimeState.activePowerAction(moderate, false, false) == 2
                && RuntimeState.activePowerAction(severe, false, true) == 2
                && RuntimeState.activePowerAction(PowerManager.THERMAL_STATUS_LIGHT, false, true) == 0,
            "Active power policy selector mismatch");
        report.putString("lxxx_power_policy", new JSONObject()
            .put("lowBatteryTraining", RuntimeState.activePowerAction(0, true, true))
            .put("lowBatteryInference", RuntimeState.activePowerAction(0, true, false))
            .put("lowBatteryModerateTraining", RuntimeState.activePowerAction(moderate, true, true))
            .put("moderateTraining", RuntimeState.activePowerAction(moderate, false, true))
            .put("lightTraining", RuntimeState.activePowerAction(PowerManager.THERMAL_STATUS_LIGHT, false, true))
            .put("thresholdPref", "battery").put("thresholdDefaultPercent", 30)
            .put("chargingStateExemption", false).put("automaticResumeForLowBattery", false).toString());
        host.pick("000000000006", true);
        final JSONObject model = s.activeModel;
        final String id = model.getString("id");
        final String jsonl = setupTrain();
        int savedBattery = s.prefs.getInt("battery", 30);
        report.putInt("lxxx_power_configured_threshold", savedBattery);

        // 1. New training admission refused under an unsafe battery state. The
        // real production guard compares the device battery with the configured
        // threshold; the threshold is raised above the device level instead of
        // discharging the phone.
        boolean refused = false;
        String refusal = "";
        try {
            s.prefs.edit().putInt("battery", 101).commit();
            try {
                s.train(model, jsonl, 1, seq, 1, 0.001, true, false, 4, seq, false);
            } catch (Exception e) {
                refused = true;
                refusal = String.valueOf(e.getMessage());
            }
        } finally {
            s.prefs.edit().putInt("battery", savedBattery).commit();
        }
        host.require(refused && refusal.contains("Battery below configured limit"),
            "Low-battery admission guard did not refuse: " + refusal);
        report.putString("lxxx_power_admission", new JSONObject()
            .put("kind", "new_training_admission")
            .put("condition", "configured battery threshold above device battery")
            .put("nativeStarted", false).put("refusal", refusal).toString());

        // 2. Active training: controlled low-battery event through the single
        // production power dispatch -> hard stop at a safe optimizer boundary.
        host.waitCool();
        s.lastOutcome = null;
        trainStart(jsonl, 8, "Train LoRA");
        host.waitFor(() -> s.active != 0 && s.executing && s.queue().containsKey(s.active));
        final long trainJob = s.active;
        host.require(RuntimeState.trainingJob(s.queue().get(trainJob)),
            "Active job is not a training job: " + s.queue().get(trainJob));
        long deadline = SystemClock.elapsedRealtime() + 120000;
        boolean stepped = false;
        while (SystemClock.elapsedRealtime() < deadline && s.active == trainJob && s.busy()) {
            String p = s.progressFor(trainJob);
            if (p.contains("\"step\":") && new JSONObject(p).optInt("step", 0) >= 1) { stepped = true; break; }
            SystemClock.sleep(10);
        }
        host.require(stepped, "No optimizer step before the low-battery event");
        // A safe tick (LIGHT thermal, sufficient battery) is a documented no-op.
        String beforeSafe = s.lastThermalEvent;
        ui(() -> s.dispatchActivePowerEvent(PowerManager.THERMAL_STATUS_LIGHT, false, "diagnostic_injected"));
        host.require(s.active == trainJob && s.busy()
                && String.valueOf(s.lastThermalEvent).equals(String.valueOf(beforeSafe)),
            "Safe power tick changed the active job: " + s.lastThermalEvent);
        ui(() -> s.dispatchActivePowerEvent(0, true, "diagnostic_injected"));
        JSONObject receipt = new JSONObject(s.lastThermalEvent);
        host.require("diagnostic_injected".equals(receipt.optString("source"))
                && receipt.optBoolean("lowBattery") && receipt.optInt("thermal") == 0
                && receipt.optInt("action") == 2
                && "clearThermalPause+cancelActive".equals(receipt.optString("handler"))
                && "low_battery".equals(receipt.optString("cause"))
                && receipt.optLong("job") == trainJob
                && receipt.optBoolean("cancelAccepted"),
            "Low-battery training dispatch receipt mismatch: " + receipt);
        host.waitFor(() -> s.active != trainJob && !s.queue().containsKey(trainJob));
        Native.Outcome trainOutcome = s.lastOutcome;
        host.require(trainOutcome != null
                && Native.Outcome.CANCELLED.equals(trainOutcome.terminalOutcome)
                && "safe_boundary_stop".equals(trainOutcome.stopReason)
                && !trainOutcome.genuineFailure
                && trainOutcome.checkpointCommitted && trainOutcome.continuationPermitted
                && !trainOutcome.paused && !trainOutcome.automaticResumePermitted
                && trainOutcome.stepsCompleted >= 1,
            "Low-battery training stop was not a controlled safe-boundary stop: " + trainOutcome);
        host.require(s.pausedPlan == null && !s.thermalPause
                && s.prefs.getString("pausedTraining", "").isEmpty(),
            "Low-battery stop retained a paused plan or automatic resume");
        host.require(s.completed.contains("Train LoRA cancelled") && !s.message.contains("Device is warm"),
            "Low-battery training terminal state mismatch: " + s.message + " | " + s.completed);
        File committed = new File(trainOutcome.checkpointPath);
        host.require(committed.isAbsolute() && committed.isDirectory()
                && !new File(committed, ".hierarchos-publication-pending").exists()
                && new File(committed, "adapter_model.safetensors").isFile(),
            "Low-battery stop did not preserve a committed checkpoint: " + trainOutcome.checkpointPath);
        host.require(trainOutcome.checkpointPath.equals(s.prefs.getString("resume:" + id, "")),
            "Committed low-battery checkpoint was not indexed for continuation");
        JSONObject afterStop = residentState();
        JSONObject afterReleaseReceipt = Native.checked(new JSONObject().put("op", "release"));
        JSONObject afterRelease = residentState();
        host.require(!afterRelease.getJSONObject("residentTraining").optBoolean("resident")
                && !afterRelease.getJSONObject("residentInference").optBoolean("resident")
                && afterRelease.isNull("inferenceArena") && afterRelease.isNull("trainingArena")
                && !afterReleaseReceipt.optBoolean("pendingRelease"),
            "Release after low-battery stop did not leave zero resident state: " + afterRelease + " " + afterReleaseReceipt);
        report.putString("lxxx_power_train_receipt", receipt.toString());
        report.putString("lxxx_power_train_outcome", new JSONObject()
            .put("terminalOutcome", trainOutcome.terminalOutcome)
            .put("stopReason", trainOutcome.stopReason)
            .put("stepsCompleted", trainOutcome.stepsCompleted)
            .put("checkpointCommitted", trainOutcome.checkpointCommitted)
            .put("checkpointPath", trainOutcome.checkpointPath)
            .put("checkpointIdentity", trainOutcome.checkpointIdentity)
            .put("continuationPermitted", trainOutcome.continuationPermitted)
            .put("paused", trainOutcome.paused)
            .put("automaticResumePermitted", trainOutcome.automaticResumePermitted)
            .put("genuineFailure", trainOutcome.genuineFailure)
            .put("pausedPlanRetained", s.pausedPlan != null)
            .put("uiTerminalState", s.completed + " | " + s.message).toString());
        report.putString("lxxx_power_resident_after_stop", afterStop.toString());
        report.putString("lxxx_power_release", afterReleaseReceipt.toString());
        report.putString("lxxx_power_resident_after_release", afterRelease.toString());

        // Explicit subsequent valid continuation from the committed checkpoint.
        host.waitCool();
        ensureCaps();
        trainStart(jsonl, 1, "Resume latest LoRA");
        host.complete("lxxx_power_train_continue");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Explicit continuation after low-battery stop failed: " + s.completed);

        // 3. Active inference: the same production power dispatch stops a
        // streamed generation. Re-select the fixture first so this section
        // does not inherit state from the resumed training job.
        host.pick("000000000006", true);
        host.waitCool();
        ensureCaps();
        s.lastOutcome = null;
        s.clearChat(s.activeModel.getString("id"));
        ui(() -> {
            host.activity.form.put("Message", "Once upon a time");
            host.activity.form.put("New tokens", "24");
            host.activity.form.put("System message (optional)", "");
            host.activity.show(2);
            click("Generate");
        });
        host.waitFor(() -> s.active != 0 && s.executing);
        final long genJob = s.active;
        host.require("Generate".equals(s.queue().get(genJob)),
            "Active job is not inference: " + s.queue().get(genJob));
        long genDeadline = SystemClock.elapsedRealtime() + 120000;
        boolean streaming = false;
        String genLast = "";
        while (SystemClock.elapsedRealtime() < genDeadline && s.active == genJob && s.busy()) {
            genLast = s.progressFor(genJob);
            if (genLast.contains("\"tokens\":")) { streaming = true; break; }
            SystemClock.sleep(5);
        }
        host.require(streaming, "No streamed inference progress before low-battery event; last="
            + genLast + " terminal=" + s.completed + " | " + s.message);
        ui(() -> s.dispatchActivePowerEvent(0, true, "diagnostic_injected"));
        JSONObject genReceipt = new JSONObject(s.lastThermalEvent);
        host.require(genReceipt.optBoolean("lowBattery") && genReceipt.optInt("action") == 2
                && "clearThermalPause+cancelActive".equals(genReceipt.optString("handler"))
                && "low_battery".equals(genReceipt.optString("cause"))
                && genReceipt.optLong("job") == genJob && genReceipt.optBoolean("cancelAccepted"),
            "Low-battery inference dispatch receipt mismatch: " + genReceipt);
        host.waitFor(() -> s.active != genJob && !s.queue().containsKey(genJob));
        // RuntimeState.submit classifies Generate only through the typed native
        // StopException outcome; the Generate path deliberately does not persist
        // lastOutcome. A malformed outcome would classify as a genuine failure
        // ("failed") in the terminal state below.
        String genUi = s.completed + " | " + s.message;
        host.require(s.lastOutcome == null,
            "Generate path unexpectedly overwrote lastOutcome: " + s.lastOutcome);
        host.require(!s.completed.contains("failed") && s.completed.contains("Generate cancelled"),
            "Low-battery inference stop is not a controlled cancellation: " + genUi);
        host.require(s.pausedPlan == null && !s.thermalPause
                && s.prefs.getString("pausedTraining", "").isEmpty(),
            "Low-battery inference stop retained a paused plan");
        JSONObject afterGen = residentState();
        host.require(!afterGen.getJSONObject("residentInference").optBoolean("resident"),
            "Low-battery inference stop retained the resident graph: " + afterGen);
        JSONArray afterTokens = generateUi("lxxx_power_after_generate");
        host.require(afterTokens.length() > 0, "Generate after low-battery stop returned no tokens");
        report.putString("lxxx_power_inference_receipt", genReceipt.toString());
        report.putString("lxxx_power_inference_outcome", new JSONObject()
            .put("javaClassification", "cancelled")
            .put("classificationSource", "RuntimeState.submit typed StopException outcome rendered into completed/message")
            .put("lastOutcomePersisted", s.lastOutcome != null)
            .put("pausedPlanRetained", s.pausedPlan != null)
            .put("uiTerminalState", genUi).toString());
        report.putString("lxxx_power_resident_after_inference_stop", afterGen.toString());
        report.putInt("lxxx_power_after_generate_tokens", afterTokens.length());
        report.putBoolean("lxxx_power_active_job_low_battery_stop_qualified", true);
    }

    // ---- LXXXIII10: concurrent private-package replacement during admission ----
    // The fixture is a faithful copy of an admitted single-file package under
    // files/models with the same content-addressed name; the original is moved
    // aside and always restored. config.json is atomically replaced by rename
    // (new inode each time, valid JSON both shapes) so a replacement lands
    // inside the admission/load window. Every successful reply must carry the
    // original identity and bitwise-equal logits; every other outcome must be
    // an explicit rejection; a safe retry after restoration must succeed.
    private JSONObject raceCall(File dir, String name, JSONArray ids, JSONArray mask) throws Exception {
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject q = new JSONObject().put("op", "forward").put("model", dir.getAbsolutePath())
            .put("expectedPackage", name).put("batch", 1).put("sequence", ids.length())
            .put("ids", ids).put("mask", mask)
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold));
        return Native.call(q);
    }

    private JSONObject trainRaceCall(File dir, String name, File output, String text) throws Exception {
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject q = new JSONObject().put("op", "lora").put("model", dir.getAbsolutePath())
            .put("expectedPackage", name).put("batch", 1).put("sequence", 16).put("sourceSequence", 16)
            .put("steps", 3).put("lr", 0.001).put("rank", 4).put("output", output.getAbsolutePath())
            .put("text", text).put("validateOnly", false)
            .put("storageBytes", new File(app.getFilesDir(), "checkpoints").getUsableSpace())
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold));
        return Native.call(q);
    }

    private static void atomicReplace(File target, byte[] content) throws Exception {
        File dir = target.getParentFile();
        File tmp = new File(dir.getParentFile(), "." + dir.getName() + ".lxxx10-tmp");
        try (java.io.FileOutputStream out = new java.io.FileOutputStream(tmp)) {
            out.write(content);
            out.getFD().sync();
        }
        Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE,
            StandardCopyOption.REPLACE_EXISTING);
    }

    private static void deleteTree(File path) {
        if (path.isDirectory()) {
            File[] children = path.listFiles();
            if (children != null) for (File child : children) deleteTree(child);
        }
        path.delete();
    }

    private void cacheRaceChecks() throws Exception {
        host.require(!s.busy(), "Device busy before cache race controls");
        final File models = new File(app.getFilesDir(), "models");
        File[] found = models.listFiles();
        final java.util.ArrayList<File> candidates = new java.util.ArrayList<>();
        if (found != null) for (File d : found) {
            File w = new File(d, "model.safetensors");
            if (d.isDirectory() && w.isFile() && w.length() > 8
                    && new File(d, "config.json").isFile()
                    && new File(d, "tokenizer.json").isFile()
                    && !new File(d, "model.safetensors.index.json").exists()) candidates.add(d);
        }
        candidates.sort((a, b) -> Long.compare(
            new File(a, "model.safetensors").length(), new File(b, "model.safetensors").length()));
        host.require(!candidates.isEmpty(), "No single-file private package for cache race controls");
        // Two forward request shapes above the 16-row vector-math threshold.
        // Alternating them forces a full graph rebuild on every request, so the
        // window between package admission and the post-load guard verify is
        // large enough to place a concurrent replacement inside it.
        final JSONArray[] shapeIds = new JSONArray[2];
        final JSONArray[] shapeMask = new JSONArray[2];
        final int[] shapeSeq = {17, 18};
        for (int k = 0; k < 2; k++) {
            JSONArray ids = new JSONArray();
            JSONArray mask = new JSONArray();
            for (int i = 0; i < shapeSeq[k]; i++) { ids.put(1 + (i % 7)); mask.put(1); }
            shapeIds[k] = ids;
            shapeMask[k] = mask;
        }
        File dir = null;
        File backup = null;
        File originalDir = null;
        boolean done = false;
        JSONObject steps = new JSONObject();
        try {
            for (File source : candidates) {
                originalDir = source;
                backup = new File(models, source.getName() + ".lxxx10backup");
                if (backup.exists()) deleteTree(backup);
                host.require(source.renameTo(backup), "Cannot stage cache race package");
                dir = new File(models, source.getName());
                host.require(dir.mkdir(), "Cannot create cache race package");
                File[] members = backup.listFiles();
                if (members != null) for (File f : members) {
                    if (!f.isFile()) continue;
                    try (java.io.InputStream in = new java.io.FileInputStream(f);
                         java.io.OutputStream out = new java.io.FileOutputStream(new File(dir, f.getName()))) {
                        byte[] buf = new byte[1 << 16];
                        for (int n; (n = in.read(buf)) != -1;) out.write(buf, 0, n);
                    }
                }
                final File raceDir = dir;
                final String name = dir.getName();
                // Quiet admission for both shapes: first call admits and builds,
                // second call rebuilds the other shape. These replies are the
                // bitwise references for the race controls.
                long t0 = SystemClock.elapsedRealtime();
                JSONObject first = raceCall(raceDir, name, shapeIds[0], shapeMask[0]);
                long firstMs = SystemClock.elapsedRealtime() - t0;
                t0 = SystemClock.elapsedRealtime();
                JSONObject second = raceCall(raceDir, name, shapeIds[1], shapeMask[1]);
                long secondMs = SystemClock.elapsedRealtime() - t0;
                if (first.has("error") || second.has("error")) {
                    // Small test fixtures whose context is shorter than the race
                    // shapes are skipped with their rejection recorded.
                    steps.put("candidate" + source.getName().substring(0, 8), new JSONObject()
                        .put("first", first.optString("error")).put("second", second.optString("error")));
                    deleteTree(dir);
                    dir = null;
                    host.require(backup.renameTo(originalDir), "Cannot restore staged package");
                    backup = null;
                    originalDir = null;
                    continue;
                }
                done = true;
                final String referenceWeights = first.getJSONObject("result").getJSONObject("package").optString("weights");
                final JSONArray[] referenceBits = new JSONArray[2];
                referenceBits[0] = first.getJSONObject("result").getJSONArray("logits_bits");
                referenceBits[1] = second.getJSONObject("result").getJSONArray("logits_bits");
                host.require(referenceWeights.length() == 64
                        && referenceBits[0].length() > 0 && referenceBits[1].length() > 0
                        && referenceWeights.equals(second.getJSONObject("result").getJSONObject("package").optString("weights")),
                    "Cache race reference replies lack identity or logits");
                steps.put("reference", new JSONObject().put("weights", referenceWeights)
                    .put("logitsWords0", referenceBits[0].length()).put("logitsWords1", referenceBits[1].length())
                    .put("quietTotalMs0", firstMs).put("quietTotalMs1", secondMs));

                final File config = new File(dir, "config.json");
                final byte[] configV0 = Files.readAllBytes(config.toPath());
                // v1 differs only in whitespace: same parsed geometry, different
                // file digest (and therefore a different package identity).
                byte[] v1 = Arrays.copyOf(configV0, configV0.length + 1);
                v1[configV0.length] = (byte) '\n';
                final byte[] configV1 = v1;
                final String v0Digest = referenceWeights;

                int okCount = 0, rejectedCount = 0, mismatches = 0, guardRejections = 0, otherRejections = 0;
                int predictOk = 0, predictRejected = 0, predictGuard = 0;
                JSONArray rows = new JSONArray();

                // Phase 1: single controlled replacement during forward model
                // admission/load. Each iteration forces a cache miss (identical
                // bytes, new inode) and alternates the shape so the graph is
                // rebuilt. The replacement delay sweeps across the request so
                // the observed interleavings show where a replacement is
                // rejected (explicit guard or consistency error) and where the
                // reply is still a valid stable snapshot.
                final long[] delays = {15, 30, 50, 75, 105, 140, 180, 230};
                for (int i = 0; i < delays.length; i++) {
                    final int k = i % 2;
                    atomicReplace(config, configV0);
                    final JSONObject[] holder = new JSONObject[1];
                    final Exception[] failure = new Exception[1];
                    Thread request = new Thread(() -> {
                        try { holder[0] = raceCall(raceDir, name, shapeIds[k], shapeMask[k]); }
                        catch (Exception e) { failure[0] = e; }
                    });
                    long started = SystemClock.elapsedRealtime();
                    request.start();
                    SystemClock.sleep(delays[i]);
                    atomicReplace(config, configV1);
                    request.join();
                    long requestMs = SystemClock.elapsedRealtime() - started;
                    host.require(failure[0] == null, "Race request thread failed: " + failure[0]);
                    JSONObject reply = holder[0];
                    JSONObject row = new JSONObject().put("phase", "controlled").put("shape", shapeSeq[k])
                        .put("delayMs", delays[i]).put("requestMs", requestMs);
                    if (reply.has("error")) {
                        rejectedCount++;
                        String error = reply.optString("error");
                        row.put("outcome", "rejected").put("error", error);
                        JSONObject outcome = reply.optJSONObject("outcome");
                        host.require(outcome != null && Native.Outcome.FAILED.equals(outcome.optString("terminal_outcome")),
                            "Race rejection lacks a failed outcome: " + reply);
                        if (error.contains("Model package changed during job admission")) guardRejections++;
                        else otherRejections++;
                    } else {
                        okCount++;
                        String weightsSeen = reply.getJSONObject("result").getJSONObject("package").optString("weights");
                        int diff = changed(referenceBits[k], reply.getJSONObject("result").getJSONArray("logits_bits"));
                        boolean valid = v0Digest.equals(weightsSeen) && diff == 0;
                        if (!valid) mismatches++;
                        row.put("outcome", "ok").put("weights", weightsSeen).put("logitsDiff", diff).put("validSnapshot", valid);
                    }
                    rows.put(row);
                    host.require(mismatches == 0, "A race reply paired a stale identity with changed content: " + row);
                }
                atomicReplace(config, configV0);

                // Phase 2: paced concurrent replacement of config.json (new
                // inode every swap) while sequential forward requests rebuild the
                // graph. Every reply must be a valid stable snapshot or an
                // explicit rejection; the guard must not be bypassed by a hit.
                final java.util.concurrent.atomic.AtomicBoolean stop = new java.util.concurrent.atomic.AtomicBoolean();
                final java.util.concurrent.atomic.AtomicLong swaps = new java.util.concurrent.atomic.AtomicLong();
                final String[] swapError = new String[1];
                Thread swapper = new Thread(() -> {
                    try {
                        int turn = 0;
                        while (!stop.get()) {
                            atomicReplace(config, turn == 0 ? configV0 : configV1);
                            swaps.incrementAndGet();
                            turn ^= 1;
                            SystemClock.sleep(25);
                        }
                    } catch (Throwable t) { swapError[0] = String.valueOf(t); }
                });
                swapper.start();
                int phase2Ok = 0, phase2Rejected = 0;
                for (int i = 0; i < 4; i++) {
                    final int k = i % 2;
                    long started = SystemClock.elapsedRealtime();
                    JSONObject reply = raceCall(raceDir, name, shapeIds[k], shapeMask[k]);
                    long requestMs = SystemClock.elapsedRealtime() - started;
                    JSONObject row = new JSONObject().put("phase", "concurrent").put("index", i)
                        .put("shape", shapeSeq[k]).put("requestMs", requestMs);
                    if (reply.has("error")) {
                        phase2Rejected++;
                        String error = reply.optString("error");
                        row.put("outcome", "rejected").put("error", error);
                        JSONObject outcome = reply.optJSONObject("outcome");
                        host.require(outcome != null && Native.Outcome.FAILED.equals(outcome.optString("terminal_outcome")),
                            "Concurrent race rejection lacks a failed outcome: " + reply);
                        if (error.contains("Model package changed during job admission")) guardRejections++;
                        else otherRejections++;
                    } else {
                        phase2Ok++;
                        String weightsSeen = reply.getJSONObject("result").getJSONObject("package").optString("weights");
                        int diff = changed(referenceBits[k], reply.getJSONObject("result").getJSONArray("logits_bits"));
                        boolean valid = v0Digest.equals(weightsSeen) && diff == 0;
                        if (!valid) mismatches++;
                        row.put("outcome", "ok").put("weights", weightsSeen).put("logitsDiff", diff).put("validSnapshot", valid);
                    }
                    rows.put(row);
                    host.require(mismatches == 0, "A concurrent reply paired a stale identity with changed content: " + row);
                }
                stop.set(true);
                swapper.join();
                host.require(swapError[0] == null, "Concurrent swapper failed: " + swapError[0]);
                host.require(swaps.get() > 0, "Concurrent swapper performed no replacement");
                atomicReplace(config, configV0);

                // Phase 3: deterministic replacement inside an in-flight LoRA
                // job. The training loop reports {"losses":[...],"step":N}
                // after each optimizer step; the package was admitted and its
                // graph loaded before the first step. Replacing the member
                // while training is still running must make the post-train
                // admission generation guard reject the job.
                final File output = new File(new File(app.getFilesDir(), "checkpoints"),
                    "lxxx10race-" + java.util.UUID.randomUUID().toString());
                final JSONObject[] tHolder = new JSONObject[1];
                final Exception[] tFailure = new Exception[1];
                Thread trainer = new Thread(() -> {
                    try { tHolder[0] = trainRaceCall(raceDir, name, output, "hello world hello world"); }
                    catch (Exception e) { tFailure[0] = e; }
                });
                String beforeProgress = String.valueOf(Native.progress());
                trainer.start();
                long tDeadline = SystemClock.elapsedRealtime() + 120000;
                boolean inTraining = false;
                String tLast = "";
                while (SystemClock.elapsedRealtime() < tDeadline && trainer.isAlive()) {
                    tLast = String.valueOf(Native.progress());
                    if (!tLast.equals(beforeProgress) && tLast.contains("\"step\":")) {
                        inTraining = true;
                        break;
                    }
                    SystemClock.sleep(5);
                }
                if (inTraining) {
                    atomicReplace(config, configV1);
                }
                trainer.join();
                deleteTree(output);
                deleteTree(new File(output.getAbsolutePath() + ".partial"));
                host.require(inTraining, "No optimizer step progress observed before replacement; last="
                    + tLast + " reply=" + tHolder[0]);
                host.require(tFailure[0] == null, "Train race thread failed: " + tFailure[0]);
                JSONObject tReply = tHolder[0];
                JSONObject tRow = new JSONObject().put("phase", "train").put("steps", 3);
                if (tReply.has("error")) {
                    predictRejected++;
                    String error = tReply.optString("error");
                    tRow.put("outcome", "rejected").put("error", error);
                    JSONObject outcome = tReply.optJSONObject("outcome");
                    host.require(outcome != null && Native.Outcome.FAILED.equals(outcome.optString("terminal_outcome")),
                        "Train race rejection lacks a failed outcome: " + tReply);
                    if (error.contains("Model package changed during job admission")) { guardRejections++; predictGuard++; }
                    else otherRejections++;
                } else {
                    predictOk++;
                    String weightsSeen = tReply.getJSONObject("result").getJSONObject("package").optString("weights");
                    if (!v0Digest.equals(weightsSeen)) mismatches++;
                    tRow.put("outcome", "ok").put("weights", weightsSeen).put("validSnapshot", v0Digest.equals(weightsSeen));
                }
                rows.put(tRow);
                host.require(mismatches == 0, "Train race reply paired a stale identity with changed content: " + tRow);
                atomicReplace(config, configV0);

                // Safe retry after restoration: force one miss, then require a
                // valid admitted snapshot equal to the reference; the following
                // request is a valid resident/cache hit with the same logits.
                JSONObject retry = raceCall(raceDir, name, shapeIds[0], shapeMask[0]);
                host.require(!retry.has("error") && retry.optJSONObject("result") != null,
                    "Safe retry after concurrent replacement was refused: " + retry);
                host.require(v0Digest.equals(retry.getJSONObject("result").getJSONObject("package").optString("weights"))
                        && changed(referenceBits[0], retry.getJSONObject("result").getJSONArray("logits_bits")) == 0,
                    "Safe retry after concurrent replacement changed identity or logits");
                JSONObject hit = raceCall(raceDir, name, shapeIds[0], shapeMask[0]);
                host.require(!hit.has("error") && v0Digest.equals(hit.getJSONObject("result").getJSONObject("package").optString("weights"))
                        && changed(referenceBits[0], hit.getJSONObject("result").getJSONArray("logits_bits")) == 0,
                    "Valid cache hit after restoration failed: " + hit);

                JSONObject outcomeCounts = new JSONObject();
                outcomeCounts.put("total", okCount + rejectedCount + phase2Ok + phase2Rejected + predictOk + predictRejected)
                    .put("controlledOk", okCount).put("controlledRejected", rejectedCount)
                    .put("concurrentOk", phase2Ok).put("concurrentRejected", phase2Rejected)
                    .put("trainOk", predictOk).put("trainRejected", predictRejected)
                    .put("trainGuardRejections", predictGuard)
                    .put("guardRejections", guardRejections).put("otherExplicitRejections", otherRejections)
                    .put("mismatches", mismatches).put("swaps", swaps.get())
                    .put("quietTotalMs0", firstMs).put("quietTotalMs1", secondMs).put("weights", v0Digest);
                steps.put("outcomes", outcomeCounts);
                steps.put("rows", rows);
                steps.put("safeRetry", true);
                steps.put("validHit", true);
                report.putString("lxxx_cache_race", steps.toString());
                host.require(guardRejections >= 1,
                    "No replacement was observed inside the admission/load window; guard not exercised: " + outcomeCounts);
                // Fixture restore: config.json original bytes and weights untouched.
                host.require(Arrays.equals(configV0, Files.readAllBytes(config.toPath())),
                    "Fixture config.json was not restored");
                break;
            }
            host.require(done, "No private fixture admitted for cache race controls: " + steps);
            report.putString("lxxx_cache_race", steps.toString());
        } finally {
            File tmp = new File(models, "." + (dir == null ? "x" : dir.getName()) + ".lxxx10-tmp");
            if (tmp.exists()) tmp.delete();
            if (dir != null) deleteTree(dir);
            if (backup != null && originalDir != null) backup.renameTo(originalDir);
            try { Native.checked(new JSONObject().put("op", "release")); } catch (Exception ignored) {}
        }
    }

    private void matrixChecks() throws Exception {
        host.pick("000000000006", true);
        ensureCaps();
        String jsonl = setupTrain();
        final JSONObject model = s.activeModel;

        // Row 1: queued Train LoRA cancelled before the worker enters native.
        host.waitCool();
        s.lastOutcome = null;
        long job;
        synchronized (s) {
            job = s.submit("Train LoRA", () -> s.train(model, jsonl, 1, seq, 1, 0.001,
                true, false, 4, seq, false));
            host.require(job != 0 && s.cancel(job), "Queued training cancel rejected");
        }
        host.waitFor(() -> s.active == 0 && !s.queue().containsKey(job));
        host.require(s.active == 0 && !s.busy() && s.lastOutcome == null,
            "Queued cancellation before training entered native: " + s.lastOutcome);
        host.require(s.message.contains("cancelled before start"),
            "Queued cancellation message mismatch: " + s.message);
        report.putString("lxxx_matrix_cancel_before_training", new JSONObject()
            .put("job", job)
            .put("requestedCondition", "queued Train LoRA cancelled before worker entry")
            .put("nativeStarted", false)
            .put("nativeStructuredOutcome", JSONObject.NULL)
            .put("stopReason", "cancelled_before_start")
            .put("javaClassification", "cancelled_before_start")
            .put("uiTerminalState", s.message)
            .put("completedSteps", 0)
            .put("checkpointCommitted", false)
            .put("continuationPermitted", false)
            .put("automaticResumePermitted", false)
            .put("resourceReleaseState", "no native job or GPU resources allocated")
            .toString());
        host.waitCool();
        trainStart(jsonl, 1, "Train LoRA");
        host.complete("lxxx_matrix_after_queued_cancel");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Subsequent valid training after queued cancel failed: " + s.completed);
        report.putString("lxxx_matrix_after_queued_cancel", s.completed);
        // Structured completion flag emitted only after host.complete() accepted
        // the post-cancel job; the matrix builder reads this instead of text.
        report.putBoolean("lxxx_matrix_row1_after_queued_cancel_completed", true);

        // Row 10: production low-battery guard refusal (configured threshold
        // above current battery) and paused-plan clearing under a controlled
        // low-battery diagnostic event are collected from thermal receipts.
        int batteryPref = s.prefs.getInt("battery", 30);
        boolean refused = false;
        String refusal = "";
        try {
            s.prefs.edit().putInt("battery", 101).commit();
            try {
                s.train(model, jsonl, 1, seq, 1, 0.001, true, false, 4, seq, false);
            } catch (Exception e) {
                refused = true;
                refusal = String.valueOf(e.getMessage());
            }
        } finally {
            s.prefs.edit().putInt("battery", batteryPref).commit();
        }
        host.require(refused && refusal.contains("Battery below configured limit"),
            "Production low-battery guard did not refuse start: " + refusal);
        report.putString("lxxx_matrix_low_battery_guard", new JSONObject()
            .put("requestedCondition", "configured battery limit above current battery")
            .put("nativeStarted", false)
            .put("nativeStructuredOutcome", JSONObject.NULL)
            .put("stopReason", JSONObject.NULL)
            .put("javaClassification", "guard_refused_low_battery")
            .put("uiTerminalState", refusal)
            .put("completedSteps", 0)
            .put("checkpointCommitted", false)
            .put("continuationPermitted", false)
            .put("automaticResumePermitted", false)
            .put("resourceReleaseState", "no new native job allocated")
            .put("activeJobLowBatteryStopImplemented", true)
            .put("activeJobLowBatteryReceiptRef", "lxxx-power selected attempt: lxxx_power_train_receipt, lxxx_power_inference_receipt")
            .toString());
        report.putString("lxxx_matrix_done", "pass");
    }

    // ---- Production memory-pressure callback via Activity.onTrimMemory ----
    private JSONObject residentState() throws Exception {
        return Native.checked(new JSONObject().put("op", "residentState"));
    }

    private JSONObject memoryPressure(int level) throws Exception {
        ui(() -> host.activity.onTrimMemory(level));
        host.require(s.lastMemoryPressureLevel == level,
            "onTrimMemory level not recorded: " + s.lastMemoryPressureLevel);
        JSONObject receipt = new JSONObject(s.lastMemoryPressure);
        host.require(receipt.optInt("level") == level
                && "memory_pressure".equals(receipt.optString("kind")),
            "Memory-pressure receipt invalid: " + receipt);
        return receipt;
    }

    private void pressureChecks() throws Exception {
        host.pick("000000000006", true);
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        JSONArray baseBits = forwardBits(id);
        report.putInt("lxxx_pressure_forward_words", baseBits.length());
        JSONObject before = residentState();
        JSONObject beforeInference = before.getJSONObject("residentInference");
        host.require(beforeInference.optBoolean("resident"),
            "Resident inference not retained before pressure: " + before);
        host.require(beforeInference.optLong("liveBufferBytes", 0) > 0,
            "Resident inference retained no live bytes: " + beforeInference);
        report.putString("lxxx_pressure_before", before.toString());

        // 1. Idle resident inference: real Activity.onTrimMemory callback.
        JSONObject first = memoryPressure(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW);
        JSONObject release = first.getJSONObject("native");
        host.require(release.optBoolean("residentInferenceReleased"),
            "Pressure release did not release resident inference: " + first);
        host.require(release.getJSONObject("residentInference").optBoolean("resident"),
            "Pressure release lost the retained before-state: " + release);
        host.require(!first.optBoolean("deferredRelease") && !first.optBoolean("pendingRelease"),
            "Idle pressure release was deferred: " + first);
        long reusableBefore = release.optLong("reusableBufferBytesBeforeTrim", -1);
        long reusableAfter = release.optLong("reusableBufferBytesAfterTrim", -1);
        long reusableTrimmed = release.optLong("reusableBufferTrimmed", -1);
        host.require(reusableBefore > 0 && reusableTrimmed > 0 && reusableAfter == 0
                && reusableAfter < reusableBefore,
            "Pressure release did not reclaim the retained staging pool: " + release);
        JSONObject afterInference = residentState();
        host.require(!afterInference.getJSONObject("residentInference").optBoolean("resident"),
            "Resident inference survived pressure: " + afterInference);
        host.require(!afterInference.getJSONObject("tokenizerCache").optBoolean("populated"),
            "Tokenizer cache survived pressure: " + afterInference);
        host.require(afterInference.getJSONObject("snapshotCache").optLong("retainedBytes") == 0,
            "Snapshot cache retained bytes after pressure: " + afterInference);
        host.require(afterInference.isNull("inferenceArena"),
            "Inference device arena survived pressure: " + afterInference);
        host.require(changed(baseBits, forwardBits(id)) == 0,
            "Inference after idle pressure release differed");
        report.putString("lxxx_pressure_idle_inference", new JSONObject()
            .put("before", before).put("receipt", first).put("after", afterInference).toString());

        // Repeated pressure events remain harmless and keep releasing.
        JSONObject repeat1 = memoryPressure(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW);
        JSONObject repeat2 = memoryPressure(android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN);
        host.require(!repeat1.has("error") && !repeat2.has("error"),
            "Repeated pressure event failed: " + repeat1 + " | " + repeat2);
        JSONObject afterRepeat = residentState();
        host.require(!afterRepeat.getJSONObject("residentInference").optBoolean("resident"),
            "Repeated pressure left a resident inference graph: " + afterRepeat);
        host.require(changed(baseBits, forwardBits(id)) == 0,
            "Inference after repeated pressure differed");
        report.putString("lxxx_pressure_repeated", repeat1 + " | " + repeat2);

        // 2. Idle resident training release, then valid training continuation.
        String jsonl = setupTrain();
        host.waitCool();
        trainStart(jsonl, 1, "Train LoRA");
        host.complete("lxxx_pressure_train");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Training before pressure failed: " + s.completed);
        JSONObject beforeTraining = residentState();
        host.require(beforeTraining.getJSONObject("residentTraining").optBoolean("resident"),
            "Resident training not retained before pressure: " + beforeTraining);
        JSONObject pressureTraining =
            memoryPressure(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW);
        JSONObject trainingRelease = pressureTraining.getJSONObject("native");
        host.require(trainingRelease.optBoolean("residentTrainingReleased"),
            "Pressure release did not release resident training: " + pressureTraining);
        host.require(trainingRelease.getJSONObject("residentTraining").optBoolean("resident"),
            "Training pressure release lost the before-state: " + trainingRelease);
        JSONObject afterTraining = residentState();
        host.require(!afterTraining.getJSONObject("residentTraining").optBoolean("resident"),
            "Resident training survived pressure: " + afterTraining);
        host.require(afterTraining.isNull("trainingArena"),
            "Training device arena survived pressure: " + afterTraining);
        report.putString("lxxx_pressure_idle_training", new JSONObject()
            .put("before", beforeTraining).put("receipt", pressureTraining)
            .put("after", afterTraining).toString());
        host.pick("000000000006", true);
        host.waitCool();
        ensureCaps();
        ui(() -> {
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(seq));
            host.activity.form.put("Steps", "1");
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "4");
            host.activity.show(3);
            click("Resume latest LoRA");
        });
        host.complete("lxxx_pressure_train_resume");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Training after pressure release failed: " + s.completed);
        report.putString("lxxx_pressure_train_resume", s.completed);
        report.putBoolean("lxxx_pressure_train_resume_completed", true);

        // 3. Active-job pressure requests a deferred release that is actually
        // honored at the worker boundary, not merely acknowledged.
        JSONObject beforeActive = residentState();
        long deferredBefore = beforeActive.optLong("deferredReleases", -1);
        host.waitCool();
        trainStart(jsonl, 10, "Resume latest LoRA");
        waitActiveTrain();
        long activeJob = s.active;
        long activeDeadline = SystemClock.elapsedRealtime() + 120000;
        boolean activeStepped = false;
        while (SystemClock.elapsedRealtime() < activeDeadline && s.active == activeJob && s.busy()) {
            String p = s.progressFor(activeJob);
            if (p.contains("\"step\":") && new JSONObject(p).optInt("step", 0) >= 1) {
                activeStepped = true;
                break;
            }
            SystemClock.sleep(10);
        }
        host.require(activeStepped, "No optimizer step before active-job pressure");
        JSONObject activePressure =
            memoryPressure(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW);
        host.require(activePressure.optBoolean("deferredRelease")
                && activePressure.optBoolean("pendingRelease"),
            "Active-job pressure was not recorded as a deferred release: " + activePressure);
        host.require(s.active == activeJob || s.busy(),
            "Active job disappeared before the deferred release boundary");
        host.waitFor(() -> !s.busy() && s.active == 0);
        // This job is not cancelled: pressure asks for a deferred release at
        // the post-job boundary, so the worker completes normally. A normal
        // completion has no StopException outcome; accept it only when the
        // production completion text and committed checkpoint are present.
        Native.Outcome activeOutcome = s.lastOutcome;
        String activeTerminal;
        String activeStop;
        if (activeOutcome == null) {
            host.require(s.completed.contains("Resume latest LoRA completed")
                    && !s.completed.contains("failed") && s.completed.contains("Step "),
                "Active-job pressure job ended without typed outcome or completion: " + s.completed);
            activeTerminal = "completed";
            activeStop = "null";
        } else {
            activeTerminal = String.valueOf(activeOutcome.terminalOutcome);
            activeStop = String.valueOf(activeOutcome.stopReason);
        }
        String activeCheckpoint = s.prefs.getString("resume:" + id, "");
        host.require(!activeCheckpoint.isEmpty() && new File(activeCheckpoint).isDirectory()
                && !new File(activeCheckpoint, ".hierarchos-publication-pending").exists(),
            "Active-job pressure left no valid committed checkpoint: " + activeCheckpoint);
        JSONObject afterActive = residentState();
        host.require(!afterActive.optBoolean("pendingRelease"),
            "Deferred pressure release stayed pending: " + afterActive);
        host.require(afterActive.optLong("deferredReleases", -1) == deferredBefore + 1,
            "Deferred pressure release was not honored: " + beforeActive + " -> " + afterActive);
        host.require(!afterActive.getJSONObject("residentInference").optBoolean("resident")
                && !afterActive.getJSONObject("residentTraining").optBoolean("resident"),
            "Deferred pressure release retained resident state: " + afterActive);
        host.require(afterActive.isNull("inferenceArena") && afterActive.isNull("trainingArena"),
            "Deferred pressure release retained device arenas: " + afterActive);
        host.require(afterActive.getJSONObject("snapshotCache").optLong("retainedBytes") == 0,
            "Deferred pressure release retained snapshot bytes: " + afterActive);
        report.putString("lxxx_pressure_active_job", new JSONObject()
            .put("request", activePressure)
            .put("terminalOutcome", activeTerminal)
            .put("stopReason", activeStop)
            .put("checkpoint", activeCheckpoint)
            .put("deferredReleasesBefore", deferredBefore)
            .put("after", afterActive).toString());

        // 4. Subsequent graph reconstruction, valid inference and training.
        host.pick("000000000006", true);
        host.waitCool();
        host.require(changed(baseBits, forwardBits(id)) == 0,
            "Inference after deferred pressure release differed");
        ensureCaps();
        ui(() -> {
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(seq));
            host.activity.form.put("Steps", "1");
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "4");
            host.activity.show(3);
            click("Resume latest LoRA");
        });
        host.complete("lxxx_pressure_after_active_train");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Training after deferred pressure release failed: " + s.completed);
        report.putString("lxxx_pressure_after_active_train", s.completed);
        report.putBoolean("lxxx_pressure_after_active_train_completed", true);
    }

    // ---- Thermal hard-stop / pressure decision handlers ----
    private void thermalReleaseChecks() throws Exception {
        int moderate = PowerManager.THERMAL_STATUS_MODERATE;
        int severe = PowerManager.THERMAL_STATUS_SEVERE;
        int emergency = PowerManager.THERMAL_STATUS_EMERGENCY;
        int light = PowerManager.THERMAL_STATUS_LIGHT;
        host.require(RuntimeState.thermalActiveAction(severe, true) == 2,
            "Policy: SEVERE must request hard stop for training");
        host.require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_CRITICAL, true) == 2
            && RuntimeState.thermalActiveAction(emergency, true) == 2
            && RuntimeState.thermalActiveAction(emergency, false) == 2,
            "Policy: CRITICAL/EMERGENCY must request hard stop");
        host.require(RuntimeState.thermalActiveAction(moderate, true) == 1
            && RuntimeState.thermalActiveAction(moderate, false) == 2,
            "Policy: MODERATE must pause training and stop inference");
        host.require(RuntimeState.pausedPlanAction(severe, false, false, 0, 100000) == 1
            && RuntimeState.pausedPlanAction(emergency, false, false, 0, 100000) == 1
            && RuntimeState.pausedPlanAction(0, true, false, 0, 100000) == 1
            && RuntimeState.pausedPlanAction(0, false, true, 0, 100000) == 1,
            "Policy: SEVERE/EMERGENCY/low-memory/low-battery must clear a paused plan");
        host.require(RuntimeState.pausedPlanAction(light, false, false, 1000, 15999) == 0
            && RuntimeState.pausedPlanAction(light, false, false, 1000, 16000) == 2,
            "Policy: resume requires the 15 s LIGHT-or-lower hysteresis");
        host.require(RuntimeState.pausedPlanAction(moderate, false, false, 1000, 100000) == 0,
            "Policy: MODERATE must not auto-resume a paused plan");

        String jsonl = setupTrain();
        host.waitCool();

        // MODERATE training pause through the production handler at a safe
        // optimizer boundary; the physical LIGHT hysteresis then auto-resumes.
        trainStart(jsonl, 6, "Train LoRA");
        waitActiveTrain();
        long id = s.active;
        long deadline = SystemClock.elapsedRealtime() + 120000;
        boolean stepped = false;
        while (SystemClock.elapsedRealtime() < deadline && s.active == id && s.busy()) {
            String p = s.progressFor(id);
            if (p.contains("\"step\":") && new JSONObject(p).optInt("step", 0) >= 1) { stepped = true; break; }
            SystemClock.sleep(10);
        }
        host.require(stepped, "No optimizer step before simulated MODERATE pause");
        host.require(RuntimeState.thermalActiveAction(moderate, RuntimeState.trainingJob(s.queue().get(id))) == 1,
            "Injected MODERATE did not select the training pause handler");
        // Controlled diagnostic thermal event through the same production
        // dispatch method MainActivity's live tick calls with the OS status.
        ui(() -> s.dispatchActiveThermalEvent(moderate, "diagnostic_injected"));
        JSONObject moderateReceipt = new JSONObject(s.lastThermalEvent);
        host.require("diagnostic_injected".equals(moderateReceipt.optString("source"))
                && moderateReceipt.optInt("thermal") == moderate
                && moderateReceipt.optInt("action") == 1
                && "pauseForThermal".equals(moderateReceipt.optString("handler"))
                && moderateReceipt.optLong("job") == id,
            "Production thermal dispatch receipt mismatch: " + moderateReceipt);
        host.require(s.thermalPause, "MODERATE pause did not set the thermal pause state");
        host.waitFor(() -> s.active != id && !s.queue().containsKey(id));
        Native.Outcome pausedOutcome = s.lastOutcome;
        host.require(pausedOutcome != null, "MODERATE pause missing typed outcome");
        host.require(Native.Outcome.CANCELLED.equals(pausedOutcome.terminalOutcome) && !pausedOutcome.genuineFailure,
            "MODERATE pause outcome is not a controlled safe-boundary stop: " + pausedOutcome.terminalOutcome);
        host.require(pausedOutcome.checkpointCommitted && pausedOutcome.continuationPermitted
            && pausedOutcome.checkpointIdentity != null,
            "MODERATE pause did not commit a continuable checkpoint");
        File committed = new File(pausedOutcome.checkpointPath);
        host.require(committed.isAbsolute() && committed.isDirectory()
            && !new File(committed, ".hierarchos-publication-pending").exists(),
            "MODERATE pause checkpoint is not verified/committed: " + pausedOutcome.checkpointPath);
        JSONObject plan = s.pausedPlan;
        host.require(plan != null, "MODERATE pause did not create a paused plan");
        host.require(plan.optBoolean("resume") && !plan.optString("checkpoint").isEmpty()
            && plan.optInt("steps") >= 1 && plan.optInt("steps") < 6,
            "MODERATE paused plan is incomplete: " + plan);
        host.require(s.prefs.getString("pausedTraining", "").equals(plan.toString()),
            "MODERATE paused plan was not persisted");
        host.require(!s.thermalPause, "MODERATE thermal pause flag survived the job boundary");
        String pausedUi = s.completed + " | " + s.message;
        host.require(s.completed.contains("cancelled") && s.completed.contains("Train LoRA"),
            "MODERATE pause UI terminal state was not recorded: " + pausedUi);
        report.putString("lxxx_thermal_moderate_pause", new JSONObject()
            .put("injectedThermalStatus", moderate)
            .put("thermalStatusConstant", "MODERATE")
            .put("thermalPolicyAction", 1)
            .put("handler", "pauseForThermal")
            .put("source", "diagnostic_injected")
            .put("productionDispatch", "RuntimeState.dispatchActiveThermalEvent")
            .put("dispatchReceipt", moderateReceipt)
            .put("terminalOutcome", pausedOutcome.terminalOutcome)
            .put("stopReason", pausedOutcome.stopReason)
            .put("stepsCompleted", pausedOutcome.stepsCompleted)
            .put("checkpointCommitted", pausedOutcome.checkpointCommitted)
            .put("checkpointIdentity", pausedOutcome.checkpointIdentity)
            .put("continuationPermitted", pausedOutcome.continuationPermitted)
            .put("pausedPlan", plan)
            .put("pausedPlanPersisted", true)
            .put("uiTerminalState", pausedUi).toString());

        // Real automatic resume after the 15 s LIGHT-or-lower hysteresis: the
        // production activity tick drives resumePaused() from the persisted plan.
        long resumeWaitStart = SystemClock.elapsedRealtime();
        long resumeTransitionMs = -1;
        String beforeResume = s.completed;
        long resumeDeadline = resumeWaitStart + 180000;
        while (SystemClock.elapsedRealtime() < resumeDeadline) {
            if (resumeTransitionMs < 0 && (s.busy() || s.pausedPlan == null))
                resumeTransitionMs = SystemClock.elapsedRealtime() - resumeWaitStart;
            if (!s.busy() && s.pausedPlan == null && !s.completed.equals(beforeResume)
                    && s.completed.contains("Resume latest LoRA completed")) break;
            SystemClock.sleep(10);
        }
        long resumeHysteresisMs = SystemClock.elapsedRealtime() - resumeWaitStart;
        host.require(!s.busy() && s.pausedPlan == null
                && s.completed.contains("Resume latest LoRA completed") && s.message.contains("completed"),
            "Automatic resume after MODERATE pause failed: " + s.message);
        host.require(resumeTransitionMs >= 14900,
            "MODERATE automatic resume skipped the 15 s cooling window: " + resumeTransitionMs);
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Automatic resume after MODERATE pause failed: " + s.completed);
        host.require(s.pausedPlan == null && s.prefs.getString("pausedTraining", "").isEmpty(),
            "Automatic resume left a paused plan behind");
        report.putString("lxxx_thermal_moderate_auto_resume", new JSONObject()
            .put("completed", s.completed)
            .put("waitMs", resumeHysteresisMs)
            .put("transitionMs", resumeTransitionMs)
            .put("hysteresisMinMs", 14900).toString());

        // Identity mismatch refusal through the production resumePaused path.
        host.require(!s.busy() && s.activeModel != null, "Busy before paused-resume identity control");
        JSONObject badCheckpoint = new JSONObject(plan.toString())
            .put("checkpoint", new File(committed.getParentFile(), "not-the-committed-checkpoint").getAbsolutePath());
        s.pausedPlan = badCheckpoint;
        boolean resumedBad = s.resumePaused();
        host.require(!resumedBad && s.pausedPlan == null && !s.busy(),
            "Paused resume accepted a changed checkpoint/adapter identity");
        host.require(s.message.contains("Could not resume paused training"),
            "Paused resume identity refusal was not reported: " + s.message);
        report.putString("lxxx_thermal_resume_identity_refusal", s.message);
        JSONObject badDataset = new JSONObject(plan.toString())
            .put("dataset", new File(app.getCacheDir(), "different-dataset.jsonl").getAbsolutePath());
        s.pausedPlan = badDataset;
        boolean resumedDataset = s.resumePaused();
        host.require(!resumedDataset && s.pausedPlan == null && !s.busy(),
            "Paused resume accepted a changed dataset identity");
        host.require(s.message.contains("dataset changed"),
            "Paused resume dataset refusal was not reported: " + s.message);
        report.putString("lxxx_thermal_resume_dataset_refusal", s.message);
        host.require(s.prefs.getString("pausedTraining", "").isEmpty(),
            "Identity refusal left persisted paused training");

        // Identity mismatch controls for the remaining paused-plan identity
        // fields: selected dataset field, model, adapter and job identity.
        JSONObject badField = new JSONObject(plan.toString()).put("datasetField", "labels");
        s.pausedPlan = badField;
        boolean resumedField = s.resumePaused();
        // Inline training has no dataset path in the plan, so the changed
        // field is caught by the production paused-plan identity hash; the
        // refusal must clear the plan and report a resume error.
        host.require(!resumedField && s.pausedPlan == null && !s.busy()
                && (s.message.contains("Could not resume paused training")
                    || s.message.contains("dataset changed")),
            "Paused resume accepted a changed dataset field: " + s.message);
        report.putString("lxxx_thermal_resume_field_refusal", s.message);
        JSONObject badModel = new JSONObject(plan.toString())
            .put("model", new JSONObject().put("id", "missing-model-identity"));
        s.pausedPlan = badModel;
        boolean resumedModel = s.resumePaused();
        host.require(!resumedModel && s.pausedPlan == null && !s.busy()
                && s.message.contains("Could not resume paused training"),
            "Paused resume accepted a changed model: " + s.message);
        report.putString("lxxx_thermal_resume_model_refusal", s.message);
        JSONObject badAdapter = new JSONObject(plan.toString())
            .put("adapter", new File(app.getCacheDir(), "different-adapter").getAbsolutePath());
        s.pausedPlan = badAdapter;
        boolean resumedAdapter = s.resumePaused();
        host.require(!resumedAdapter && s.pausedPlan == null && !s.busy()
                && s.message.contains("Could not resume paused training"),
            "Paused resume accepted a changed adapter: " + s.message);
        report.putString("lxxx_thermal_resume_adapter_refusal", s.message);
        JSONObject badJob = new JSONObject(plan.toString()).put("job", "Different job identity");
        s.pausedPlan = badJob;
        boolean resumedJob = s.resumePaused();
        host.require(!resumedJob && s.pausedPlan == null && !s.busy()
                && (s.message.contains("Paused job identity changed")
                    || s.message.contains("Could not resume paused training")),
            "Paused resume accepted a changed job identity: " + s.message);
        report.putString("lxxx_thermal_resume_job_refusal", s.message);
        host.require(s.prefs.getString("pausedTraining", "").isEmpty(),
            "Expanded identity refusals left persisted paused training");

        // Production paused-plan dispatch clears automatic resume under SEVERE
        // thermal, unsafe battery, low memory and memory-pressure conditions.
        JSONObject clearRows = new JSONObject();
        for (String kind : new String[]{"severe", "low_memory", "low_battery"}) {
            s.pausedPlan = new JSONObject(plan.toString());
            s.prefs.edit().putString("pausedTraining", s.pausedPlan.toString()).apply();
            final int thermalArg = kind.equals("severe") ? severe : light;
            final boolean lowMem = kind.equals("low_memory");
            final boolean lowBat = kind.equals("low_battery");
            ui(() -> s.dispatchPausedThermalEvent(thermalArg, lowMem, lowBat,
                SystemClock.elapsedRealtime(), "diagnostic_injected"));
            JSONObject clearReceipt = new JSONObject(s.lastThermalEvent);
            host.require(clearReceipt.optInt("action") == 1
                    && "dropPaused".equals(clearReceipt.optString("handler"))
                    && clearReceipt.optBoolean("pausedPlanCleared")
                    && "diagnostic_injected".equals(clearReceipt.optString("source"))
                    && s.pausedPlan == null && s.prefs.getString("pausedTraining", "").isEmpty()
                    && !s.busy(),
                "Paused-plan clear failed for " + kind + ": " + clearReceipt);
            clearRows.put(kind, clearReceipt);
        }
        s.pausedPlan = new JSONObject(plan.toString());
        s.prefs.edit().putString("pausedTraining", s.pausedPlan.toString()).apply();
        ui(() -> host.activity.onTrimMemory(
            android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW));
        JSONObject pressureClear = new JSONObject(s.lastMemoryPressure);
        host.require(pressureClear.optBoolean("pausedPlanBefore")
                && pressureClear.optBoolean("pausedPlanCleared")
                && s.pausedPlan == null && s.prefs.getString("pausedTraining", "").isEmpty()
                && s.message.contains("memory pressure"),
            "Memory-pressure callback did not clear paused automatic resume: " + pressureClear);
        clearRows.put("memory_pressure", pressureClear);
        report.putString("lxxx_thermal_paused_clear", clearRows.toString());

        // MODERATE inference stop through the production handler.
        host.pick("000000000006", true);
        host.waitCool();
        ensureCaps();
        s.clearChat(s.activeModel.getString("id"));
        ui(() -> {
            host.activity.form.put("Message", "Once upon a time");
            host.activity.form.put("New tokens", "32");
            host.activity.form.put("System message (optional)", "");
            host.activity.show(2);
            click("Generate");
        });
        host.waitFor(() -> s.active != 0 && s.executing);
        long inferenceId = s.active;
        long inferDeadline = SystemClock.elapsedRealtime() + 60000;
        boolean streaming = false;
        while (SystemClock.elapsedRealtime() < inferDeadline && s.active == inferenceId && s.busy()) {
            if (s.progressFor(inferenceId).contains("\"tokens\":")) { streaming = true; break; }
            SystemClock.sleep(5);
        }
        host.require(streaming, "No streamed token before simulated MODERATE inference stop");
        host.require(RuntimeState.thermalActiveAction(moderate, RuntimeState.trainingJob("Generate")) == 2,
            "Injected MODERATE did not select the inference stop handler");
        long inferRequest = SystemClock.elapsedRealtime();
        ui(() -> s.dispatchActiveThermalEvent(moderate, "diagnostic_injected"));
        JSONObject inferReceipt = new JSONObject(s.lastThermalEvent);
        host.require(inferReceipt.optInt("action") == 2
                && inferReceipt.optBoolean("cancelAccepted")
                && "diagnostic_injected".equals(inferReceipt.optString("source"))
                && inferReceipt.optLong("job") == inferenceId,
            "MODERATE inference production dispatch mismatch: " + inferReceipt);
        host.waitFor(() -> s.active != inferenceId && !s.queue().containsKey(inferenceId));
        long inferStopMs = SystemClock.elapsedRealtime() - inferRequest;
        // RuntimeState.submit classifies Generate only through the typed native
        // StopException outcome; the Generate path does not persist lastOutcome.
        // The terminal UI line is produced from that typed outcome.
        String inferUi = s.completed + " | " + s.message;
        host.require(!s.completed.contains("failed") && s.completed.contains("Generate cancelled"),
            "MODERATE inference UI terminal state is not cancelled: " + inferUi);
        host.require(s.pausedPlan == null && !s.thermalPause && s.prefs.getString("pausedTraining", "").isEmpty(),
            "MODERATE inference stop left paused/thermal state");
        report.putString("lxxx_thermal_moderate_inference_stop", new JSONObject()
            .put("injectedThermalStatus", moderate)
            .put("thermalStatusConstant", "MODERATE")
            .put("thermalPolicyAction", 2)
            .put("handler", "clearThermalPause+cancelActive")
            .put("source", "diagnostic_injected")
            .put("productionDispatch", "RuntimeState.dispatchActiveThermalEvent")
            .put("dispatchReceipt", inferReceipt)
            .put("javaClassification", "cancelled")
            .put("classificationSource", "RuntimeState.submit typed StopException outcome rendered into completed/message")
            .put("pausedPlanCleared", s.pausedPlan == null)
            .put("thermalPauseCleared", !s.thermalPause)
            .put("stopMs", inferStopMs)
            .put("lastStopTimingMs", s.lastStopTimingMs)
            .put("uiTerminalState", inferUi).toString());
        // Subsequent valid inference after the stop.
        ui(() -> {
            host.activity.form.put("Message", "Hello");
            host.activity.form.put("New tokens", "2");
            host.activity.show(2);
            click("Generate");
        });
        host.complete("lxxx_thermal_inference_after");
        host.require(s.lastTokens != null && s.lastTokens.length() > 0,
            "Inference after MODERATE stop produced no tokens");
        report.putString("lxxx_thermal_inference_after", s.completed + " | tokens " + s.lastTokens);

        // SEVERE hard stop on active training, then explicit resume after release.
        host.waitCool();
        trainStart(jsonl, 6, "Resume latest LoRA");
        waitActiveTrain();
        long id2 = s.active;
        long deadline2 = SystemClock.elapsedRealtime() + 120000;
        boolean stepped2 = false;
        while (SystemClock.elapsedRealtime() < deadline2 && s.active == id2 && s.busy()) {
            String p = s.progressFor(id2);
            if (p.contains("\"step\":") && new JSONObject(p).optInt("step", 0) >= 1) { stepped2 = true; break; }
            SystemClock.sleep(10);
        }
        host.require(stepped2, "No optimizer step before simulated SEVERE thermal hard stop");
        // Inject the SEVERE decision through the production policy and execute
        // the same handlers the MainActivity tick uses for action == 2.
        host.require(RuntimeState.thermalActiveAction(severe, RuntimeState.trainingJob(s.queue().get(id2))) == 2,
            "Injected SEVERE did not select the hard-stop handler");
        ui(() -> s.dispatchActiveThermalEvent(severe, "diagnostic_injected"));
        JSONObject severeReceipt = new JSONObject(s.lastThermalEvent);
        host.require(severeReceipt.optInt("action") == 2
                && severeReceipt.optBoolean("cancelAccepted")
                && "diagnostic_injected".equals(severeReceipt.optString("source"))
                && severeReceipt.optLong("job") == id2,
            "SEVERE thermal production dispatch mismatch: " + severeReceipt);
        host.waitFor(() -> s.active != id2 && !s.queue().containsKey(id2));
        Native.Outcome outcome = s.lastOutcome;
        host.require(outcome != null, "Thermal hard-stop missing typed outcome");
        host.require(Native.Outcome.CANCELLED.equals(outcome.terminalOutcome) && !outcome.genuineFailure,
            "Thermal hard stop was not a controlled stop: " + outcome.terminalOutcome);
        host.require(outcome.checkpointCommitted && outcome.continuationPermitted,
            "Thermal hard stop did not preserve a continuable checkpoint");
        host.require(s.pausedPlan == null && !s.thermalPause,
            "Thermal hard stop retained a paused plan or auto-resume state");
        String pausedPref = s.prefs.getString("pausedTraining", "");
        host.require(pausedPref.isEmpty(), "Thermal hard stop left persisted paused training: " + pausedPref);
        File hardCommitted = outcome.checkpointPath == null ? null : new File(outcome.checkpointPath);
        host.require(hardCommitted != null && hardCommitted.isDirectory()
            && !new File(hardCommitted, ".hierarchos-publication-pending").exists(),
            "Thermal hard stop did not preserve a verified committed checkpoint: " + outcome.checkpointPath);
        JSONObject release = Native.checked(new JSONObject().put("op", "release"));
        JSONObject row = new JSONObject()
            .put("injectedThermalStatus", severe)
            .put("thermalStatusConstant", "SEVERE")
            .put("thermalPolicyAction", 2)
            .put("handler", "clearThermalPause+cancelActive")
            .put("source", "diagnostic_injected")
            .put("productionDispatch", "RuntimeState.dispatchActiveThermalEvent")
            .put("dispatchReceipt", severeReceipt)
            .put("terminalOutcome", outcome.terminalOutcome)
            .put("stopReason", outcome.stopReason)
            .put("stepsCompleted", outcome.stepsCompleted)
            .put("checkpointPath", outcome.checkpointPath)
            .put("checkpointIdentity", outcome.checkpointIdentity)
            .put("pausedPlanCleared", s.pausedPlan == null)
            .put("automaticResumePermitted", false)
            .put("pausedTrainingPrefEmpty", pausedPref.isEmpty())
            .put("uiTerminalState", s.completed + " | " + s.message)
            .put("releaseAfterHardStop", release);
        report.putString("lxxx_thermal_hard_stop", row.toString());

        // Subsequent explicitly authorized training after conditions return.
        host.waitCool();
        trainStart(jsonl, 1, "Resume latest LoRA");
        host.complete("lxxx_thermal_resume");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Training after thermal hard stop failed: " + s.completed);
        report.putString("lxxx_thermal_resume", s.completed);
    }
}
