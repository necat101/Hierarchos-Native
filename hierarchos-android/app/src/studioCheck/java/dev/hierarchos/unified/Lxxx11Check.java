package dev.hierarchos.unified;

import android.app.ActivityManager;
import android.content.Context;
import android.os.Bundle;
import android.os.PowerManager;
import android.os.SystemClock;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import java.io.File;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.UUID;
import org.json.*;

/**
 * Checks-build only. LXXXIII window-11 reliability controls:
 *  - power_tick: active-job low battery through the real MainActivity tick on
 *    a non-editor page (production Java + production native, prodcheck APK);
 *  - release_active: valid/invalid release during a genuinely active native
 *    job through the production JNI admission boundary (prodcheck APK);
 *  - cache_barrier: deterministic private-package replacement at fixed
 *    admission phases through the diagnostics-only barrier (checks native);
 *  - policy_valid: valid production request families and the release request
 *    surface on the production allowlist (prodcheck APK);
 *  - fault_lifetime: release during failed completion and healthy-device
 *    reconstruction (checks native diagnostics).
 */
final class Lxxx11Check {
    private final StudioCheck host;
    private final Context app;
    private final RuntimeState s;
    private final Bundle report;
    private int seq;

    Lxxx11Check(StudioCheck host) {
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

    private void ensureCaps() throws Exception {
        host.waitFor(() -> !s.busy() && s.activeModel != null);
        if (s.knownCapabilities(s.activeModel) == null) {
            ui(() -> host.activity.show(2));
            host.waitFor(() -> !s.busy() && s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        }
    }

    private String setupTrain() throws Exception {
        host.pick("000000000006", true);
        JSONObject model = s.activeModel;
        host.require(model != null, "Fixture model missing");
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

    private void waitActiveTrain() {
        host.waitFor(() -> s.active != 0 && s.executing && s.queue().containsKey(s.active));
    }

    private void waitJobStep(long jobId, int step, String what) {
        long deadline = SystemClock.elapsedRealtime() + 120000;
        String last = "";
        while (SystemClock.elapsedRealtime() < deadline && s.active == jobId && s.busy()) {
            last = s.progressFor(jobId);
            try {
                if (last.contains("\"step\":") && new JSONObject(last).optInt("step", 0) >= step) return;
            } catch (Exception ignored) {}
            SystemClock.sleep(5);
        }
        host.require(false, what + ": no optimizer step " + step + " observed; last=" + last
            + " terminal=" + s.completed + " | " + s.message);
    }

    private JSONObject residentState() throws Exception {
        return Native.checked(new JSONObject().put("op", "residentState"));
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

    private static int changed(JSONArray a, JSONArray b) throws Exception {
        if (a.length() != b.length()) return -1;
        int n = 0;
        for (int i = 0; i < a.length(); i++) if (a.getLong(i) != b.getLong(i)) n++;
        return n;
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

    private static String rawReq(String request) throws Exception {
        return Native.rawText(request);
    }

    void run(String mode) throws Exception {
        host.waitCool();
        if (mode.equals("power_tick")) powerTickChecks();
        else if (mode.equals("release_active")) releaseActiveChecks();
        else if (mode.equals("cache_barrier")) cacheBarrierChecks();
        else if (mode.equals("policy_valid")) policyValidChecks();
        else if (mode.equals("fault_lifetime")) faultLifetimeChecks();
        else throw new IllegalArgumentException("Unknown lxxx11 mode " + mode);
        if (!report.containsKey("lxxx_" + mode)) report.putString("lxxx_" + mode, "pass");
    }

    // ---- 4.1 Active-job low battery through the real MainActivity tick on a
    // non-editor page. The threshold is the production guard preference; the OS
    // battery reading is real. No phone discharge and no OS safety bypass. ----
    private void powerTickChecks() throws Exception {
        host.pick("000000000006", true);
        final JSONObject model = s.activeModel;
        final String id = model.getString("id");
        final String jsonl = setupTrain();
        final int savedThreshold = s.prefs.getInt("battery", 30);
        report.putInt("lxxx_power_tick_saved_threshold", savedThreshold);
        int capacity = app.getSystemService(android.os.BatteryManager.class)
            .getIntProperty(android.os.BatteryManager.BATTERY_PROPERTY_CAPACITY);
        report.putInt("lxxx_power_tick_device_capacity", capacity);

        // Phase 1: low-battery transition through the real tick on Home while
        // a real LoRA training job is active.
        host.waitCool();
        ensureCaps();
        s.lastOutcome = null;
        trainStart(jsonl, 8, "Train LoRA");
        host.waitFor(() -> s.active != 0 && s.executing && s.queue().containsKey(s.active));
        final long trainJob = s.active;
        host.require(RuntimeState.trainingJob(s.queue().get(trainJob)),
            "Active job is not a training job: " + s.queue().get(trainJob));
        waitJobStep(trainJob, 1, "power_tick");
        // Leave the editor: Models page, then Home. show() clears `live`, so the
        // only remaining active-job power path is the tick's production dispatch.
        ui(() -> host.activity.show(1));
        host.require(host.activity.tab == 1 && host.activity.live == null,
            "Models page still attached an editor live view: tab=" + host.activity.tab);
        SystemClock.sleep(400);
        host.require(s.active == trainJob && s.busy() && host.activity.live == null,
            "Job did not stay active on the Models page");
        ui(() -> host.activity.show(0));
        host.require(host.activity.tab == 0 && host.activity.live == null && s.active == trainJob,
            "Home page is not a non-editor active-job page: tab=" + host.activity.tab);
        String beforeTick = s.lastThermalEvent;
        JSONObject receipt = null;
        try {
            // Controlled low-battery policy input: raise the production guard
            // threshold above the real OS capacity reading while the job runs.
            s.prefs.edit().putInt("battery", 101).commit();
            long deadline = SystemClock.elapsedRealtime() + 15000;
            while (SystemClock.elapsedRealtime() < deadline) {
                if (!String.valueOf(s.lastThermalEvent).equals(String.valueOf(beforeTick))) {
                    receipt = new JSONObject(s.lastThermalEvent);
                    break;
                }
                SystemClock.sleep(20);
            }
        } finally {
            s.prefs.edit().putInt("battery", savedThreshold).commit();
        }
        host.require(receipt != null, "MainActivity tick did not dispatch a power event on the non-editor page; last="
            + s.lastThermalEvent);
        host.require("os_power_manager".equals(receipt.optString("source"))
                && receipt.optBoolean("lowBattery")
                && receipt.optInt("thermal") < PowerManager.THERMAL_STATUS_MODERATE
                && receipt.optInt("action") == 2
                && "clearThermalPause+cancelActive".equals(receipt.optString("handler"))
                && "low_battery".equals(receipt.optString("cause"))
                && receipt.optLong("job") == trainJob
                && receipt.optBoolean("cancelAccepted")
                && RuntimeState.trainingJob(receipt.optString("jobName")),
            "Tick low-battery dispatch receipt mismatch: " + receipt);
        report.putString("lxxx_power_tick_receipt", receipt.toString());
        report.putString("lxxx_power_tick_dispatch", new JSONObject()
            .put("route", "MainActivity.tick -> RuntimeState.dispatchActivePowerEvent")
            .put("source", "os_power_manager").put("pagesVisited", new JSONArray(Arrays.asList("Models", "Home")))
            .put("editorVisible", false).put("liveViewAttached", false)
            .put("injection", "production battery threshold preference raised above the real OS capacity")
            .put("deviceCapacity", capacity).put("injectedThreshold", 101)
            .put("observedThermalStatus", receipt.optInt("thermal"))
            .put("thermalGuard", "observed thermal status below MODERATE; cause must be low_battery")
            .put("physicalDischarge", false).toString());

        host.waitFor(() -> s.active != trainJob && !s.queue().containsKey(trainJob));
        Native.Outcome outcome = s.lastOutcome;
        host.require(outcome != null && Native.Outcome.CANCELLED.equals(outcome.terminalOutcome)
                && "safe_boundary_stop".equals(outcome.stopReason) && !outcome.genuineFailure
                && outcome.checkpointCommitted && outcome.continuationPermitted
                && !outcome.paused && !outcome.automaticResumePermitted && outcome.stepsCompleted >= 1,
            "Tick low-battery stop was not a controlled safe-boundary stop: " + outcome);
        host.require(s.completed.contains("Train LoRA cancelled") && !s.completed.contains("failed"),
            "Low-battery terminal UI state mismatch: " + s.completed + " | " + s.message);
        host.require(s.pausedPlan == null && !s.thermalPause
                && s.prefs.getString("pausedTraining", "").isEmpty(),
            "Low-battery stop retained a paused plan or automatic resume");

        // Last committed checkpoint is authoritative; no unverified checkpoint
        // is discoverable through the persisted checkpoint index.
        File committed = new File(outcome.checkpointPath);
        host.require(committed.isAbsolute() && committed.isDirectory()
                && !new File(committed, ".hierarchos-publication-pending").exists()
                && new File(committed, "adapter_model.safetensors").isFile()
                && new File(committed, "android.json").isFile(),
            "Low-battery stop did not preserve a committed checkpoint: " + outcome.checkpointPath);
        host.require(outcome.checkpointPath.equals(s.prefs.getString("resume:" + id, "")),
            "Committed checkpoint is not the indexed continuation source");
        host.require(outcome.checkpointPath.equals(s.prefs.getString("latestAdapter:" + id, "")),
            "Latest adapter index differs from the committed checkpoint");
        File base = new File(app.getFilesDir(), "checkpoints");
        File[] dirs = base.listFiles();
        int pendingDirs = 0, incompleteDirs = 0;
        JSONArray indexed = new JSONArray();
        JSONArray bad = new JSONArray();
        for (String key : s.prefs.getAll().keySet()) {
            String value = String.valueOf(s.prefs.getAll().get(key));
            if (key.startsWith("resume:") || key.startsWith("latestAdapter:")
                    || key.startsWith("checkpoint:") || key.startsWith("resumeFull:")) {
                if (value.isEmpty()) continue;
                File ref = new File(value);
                boolean complete = ref.isDirectory()
                    && !new File(ref, ".hierarchos-publication-pending").exists()
                    && (new File(ref, "adapter_model.safetensors").isFile()
                        || new File(ref, "hierarchos_full_training.json").isFile());
                indexed.put(key + "=" + ref.getName() + ":" + complete);
                if (!complete) bad.put(key + "->" + value);
            }
        }
        for (File d : dirs == null ? new File[0] : dirs) {
            if (!d.isDirectory()) continue;
            if (new File(d, ".hierarchos-publication-pending").exists()) pendingDirs++;
            if (!new File(d, "adapter_model.safetensors").isFile()
                    && !new File(d, "hierarchos_full_training.json").isFile()) incompleteDirs++;
        }
        host.require(bad.length() == 0, "An unverified checkpoint is discoverable: " + bad);
        report.putString("lxxx_power_tick_checkpoint", new JSONObject()
            .put("committedPath", outcome.checkpointPath)
            .put("checkpointIdentity", outcome.checkpointIdentity)
            .put("stepsCompleted", outcome.stepsCompleted)
            .put("checkpointCommitted", outcome.checkpointCommitted)
            .put("continuationPermitted", outcome.continuationPermitted)
            .put("indexedReferences", indexed)
            .put("unverifiedDiscoverable", bad)
            .put("publicationPendingDirs", pendingDirs)
            .put("incompleteDirs", incompleteDirs).toString());
        report.putString("lxxx_power_tick_outcome", new JSONObject()
            .put("terminalOutcome", outcome.terminalOutcome).put("stopReason", outcome.stopReason)
            .put("genuineFailure", outcome.genuineFailure).put("paused", outcome.paused)
            .put("automaticResumePermitted", outcome.automaticResumePermitted)
            .put("uiTerminalState", s.completed + " | " + s.message).toString());

        // Follow-up continuation from the committed checkpoint.
        host.waitCool();
        ensureCaps();
        trainStart(jsonl, 1, "Resume latest LoRA");
        host.complete("lxxx_power_tick_continue");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Explicit continuation after the tick low-battery stop failed: " + s.completed);
        report.putString("lxxx_power_tick_continue", s.completed);

        // Phase 2: normal-power control continues correctly on a non-editor page.
        int normalThreshold = Math.max(1, Math.min(savedThreshold, Math.max(1, capacity - 1)));
        host.waitCool();
        ensureCaps();
        final long[] normalJob = new long[1];
        try {
            s.prefs.edit().putInt("battery", normalThreshold).commit();
            String beforeNormal = s.lastThermalEvent;
            ui(() -> {
                host.activity.form.put("Sample text (optional)", jsonl);
                host.activity.form.put("Batch size", "1");
                host.activity.form.put("Sequence length", String.valueOf(seq));
                host.activity.form.put("Steps", "4");
                host.activity.form.put("Learning rate", "0.001");
                host.activity.form.put("LoRA rank", "4");
                host.activity.show(3);
                click("Train LoRA");
            });
            host.waitFor(() -> s.active != 0 && s.executing);
            normalJob[0] = s.active;
            ui(() -> host.activity.show(0));
            host.require(host.activity.tab == 0 && host.activity.live == null,
                "Normal-power control left the non-editor page");
            host.waitFor(() -> s.active != normalJob[0] && !s.queue().containsKey(normalJob[0]));
            host.require(s.completed.contains("Train LoRA completed") && !s.completed.contains("cancelled")
                    && !s.completed.contains("failed"),
                "Normal-power control job did not complete normally: " + s.completed);
            host.require(String.valueOf(s.lastThermalEvent).equals(beforeNormal),
                "Normal-power ticks changed the active power receipt: " + s.lastThermalEvent);
            host.require(s.pausedPlan == null && !s.thermalPause,
                "Normal-power control left a paused plan");
            report.putString("lxxx_power_tick_normal_control", new JSONObject()
                .put("threshold", normalThreshold).put("deviceCapacity", capacity)
                .put("page", "Home").put("editorVisible", false)
                .put("job", normalJob[0]).put("outcome", s.completed)
                .put("receiptUnchanged", true).toString());
        } finally {
            s.prefs.edit().putInt("battery", savedThreshold).commit();
        }
        report.putBoolean("lxxx_power_tick_off_editor_qualified", true);
    }

    // ---- 4.2 Valid and invalid release during a genuinely active native job
    // through the production JNI admission path (prodcheck APK, production
    // native 272517d8 lineage). ----
    private void releaseActiveChecks() throws Exception {
        host.pick("000000000006", true);
        final JSONObject model = s.activeModel;
        final String id = model.getString("id");
        final String jsonl = setupTrain();
        final JSONArray referenceBits = forwardBits(id);
        final int referenceWords = referenceBits.length();
        JSONObject before = residentState();
        final long deferredBefore = before.optLong("deferredReleases", -1);
        host.require(deferredBefore >= 0 && !before.optBoolean("pendingRelease"),
            "Baseline release state invalid: " + before);
        report.putString("lxxx_release_active_before", before.toString());
        ensureCaps();

        // Phase 1: every rejected release is refused before the active-job
        // deferred-release path. The job must run to completion with no
        // pending flag, no coordinator, and unchanged deferred counters.
        host.waitCool();
        s.lastOutcome = null;
        trainStart(jsonl, 6, "Train LoRA");
        waitActiveTrain();
        final long jobA = s.active;
        host.require(RuntimeState.trainingJob(s.queue().get(jobA)),
            "Phase-1 active job is not training: " + s.queue().get(jobA));
        waitJobStep(jobA, 1, "release_active phase1");
        String[] invalid = {
            "{\"op\":\"release\",\"unexpectedField\":1}",
            "{\"op\":\"release\",\"operands\":true}",
            "{\"op\":\"release\",\"captureLogits\":true}",
            "{\"op\":\"release\",\"reason\":123}",
            "{\"op\":\"release\",\"reason\":true}",
            "{\"op\":\"release\",\"jobId\":\"7\"}",
            "{\"op\":\"release\",\"batch\":1}"
        };
        String[] expected = {
            "not part of the production request surface",
            "requires the external qualification entry",
            "requires the external qualification entry",
            "Request field 'reason' must be a string",
            "Request field 'reason' must be a string",
            "Request field 'jobId' must be a non-negative integer",
            "not part of the release request surface"
        };
        JSONArray rejectedRows = new JSONArray();
        for (int i = 0; i < invalid.length; i++) {
            JSONObject reply = new JSONObject(rawReq(invalid[i]));
            requireRejected(reply, expected[i], "active invalid release " + invalid[i]);
            host.require(!reply.has("deferredRelease") && !reply.has("pendingRelease"),
                "Rejected active release carried deferred state: " + reply);
            host.require(s.active == jobA && s.busy(),
                "Rejected active release interrupted the running job: " + invalid[i]);
            rejectedRows.put(new JSONObject().put("request", invalid[i])
                .put("error", reply.optString("error")));
        }
        host.waitFor(() -> s.active != jobA && !s.queue().containsKey(jobA));
        host.require(s.lastOutcome == null && s.completed.contains("Train LoRA completed")
                && !s.completed.contains("cancelled") && !s.completed.contains("failed")
                && s.completed.contains("Step "),
            "Phase-1 active job was interrupted or failed: " + s.lastOutcome + " | " + s.completed);
        host.require(s.pausedPlan == null && !s.thermalPause,
            "Rejected active release left a paused plan");
        JSONObject afterRejected = residentState();
        host.require(afterRejected.optLong("deferredReleases") == deferredBefore
                && !afterRejected.optBoolean("pendingRelease"),
            "Rejected active release changed release state: " + afterRejected);
        JSONObject idleRelease = Native.checked(new JSONObject().put("op", "release"));
        host.require(!idleRelease.optBoolean("deferredReleaseHonored")
                && idleRelease.optLong("deferredReleases") == deferredBefore,
            "Rejected active release started a release coordinator: " + idleRelease);
        report.putString("lxxx_release_active_rejected", new JSONObject()
            .put("count", rejectedRows.length()).put("rows", rejectedRows)
            .put("jobOutcome", s.completed)
            .put("deferredReleasesBefore", deferredBefore)
            .put("deferredReleasesAfter", afterRejected.optLong("deferredReleases"))
            .put("pendingReleaseAfter", afterRejected.optBoolean("pendingRelease"))
            .put("idleRelease", idleRelease).toString());

        // Phase 2: a valid release is deferred and honored exactly once at the
        // active job boundary; a repeated valid release and concurrent invalid
        // releases change neither the job nor the release counters.
        host.waitCool();
        ensureCaps();
        s.lastOutcome = null;
        trainStart(jsonl, 10, "Train LoRA");
        waitActiveTrain();
        final long jobB = s.active;
        host.require(RuntimeState.trainingJob(s.queue().get(jobB)),
            "Phase-2 active job is not training: " + s.queue().get(jobB));
        waitJobStep(jobB, 1, "release_active phase2");
        JSONObject valid = new JSONObject(rawReq("{\"op\":\"release\",\"reason\":\"lxxx11 valid deferred release\"}"));
        host.require(!valid.has("error") && valid.optBoolean("deferredRelease")
                && valid.optBoolean("pendingRelease")
                && "lxxx11 valid deferred release".equals(valid.optString("reason"))
                && valid.optJSONObject("outcome") != null
                && Native.Outcome.COMPLETED.equals(valid.getJSONObject("outcome").optString("terminal_outcome"))
                && valid.optJSONObject("residentInference") != null,
            "Valid active release was not deferred: " + valid);
        host.require(s.active == jobB && s.busy(),
            "Valid deferred release interrupted the active job");
        final JSONObject[] concurrent = new JSONObject[4];
        final Exception[] failure = new Exception[4];
        final String[] concurrentReq = {
            "{\"op\":\"release\",\"reason\":\"lxxx11 concurrent valid release\"}",
            "{\"op\":\"release\",\"unexpectedField\":2}",
            "{\"op\":\"release\",\"reason\":7}",
            "{\"op\":\"release\",\"operands\":true}"
        };
        Thread[] threads = new Thread[4];
        for (int i = 0; i < 4; i++) {
            final int slot = i;
            threads[i] = new Thread(() -> {
                try { concurrent[slot] = new JSONObject(rawReq(concurrentReq[slot])); }
                catch (Exception e) { failure[slot] = e; }
            });
            threads[i].start();
        }
        for (Thread t : threads) t.join();
        host.require(failure[0] == null && failure[1] == null && failure[2] == null && failure[3] == null,
            "Concurrent release thread failed: " + failure[0] + " / " + failure[1] + " / " + failure[2] + " / " + failure[3]);
        host.require(!concurrent[0].has("error") && concurrent[0].optBoolean("deferredRelease")
                && concurrent[0].optBoolean("pendingRelease"),
            "Concurrent valid release was not deferred: " + concurrent[0]);
        requireRejected(concurrent[1], "not part of the production request surface", "concurrent unknown-field release");
        requireRejected(concurrent[2], "Request field 'reason' must be a string", "concurrent typed release");
        requireRejected(concurrent[3], "requires the external qualification entry", "concurrent qualification release");
        host.require(s.active == jobB && s.busy(),
            "Concurrent releases interrupted the active job");
        host.waitFor(() -> s.active != jobB && !s.queue().containsKey(jobB));
        host.require(s.lastOutcome == null && s.completed.contains("Train LoRA completed")
                && !s.completed.contains("cancelled") && !s.completed.contains("failed") && s.completed.contains("Step "),
            "Deferred-release job did not finish normally: " + s.lastOutcome + " | " + s.completed);
        JSONObject afterHonored = residentState();
        host.require(afterHonored.optLong("deferredReleases") == deferredBefore + 1
                && !afterHonored.optBoolean("pendingRelease"),
            "Deferred release was not honored exactly once: before=" + deferredBefore + " after=" + afterHonored);
        host.require(!afterHonored.getJSONObject("residentInference").optBoolean("resident")
                && !afterHonored.getJSONObject("residentTraining").optBoolean("resident")
                && afterHonored.isNull("inferenceArena") && afterHonored.isNull("trainingArena"),
            "Deferred release left retained GPU resources: " + afterHonored);
        JSONObject releaseAfter = Native.checked(new JSONObject().put("op", "release"));
        host.require(!releaseAfter.optBoolean("deferredReleaseHonored")
                && releaseAfter.optLong("deferredReleases") == deferredBefore + 1,
            "Deferred release counter changed on the later release: " + releaseAfter);
        report.putString("lxxx_release_active_deferred", new JSONObject()
            .put("valid", valid)
            .put("concurrentValid", concurrent[0])
            .put("concurrentInvalid", new JSONArray().put(concurrent[1]).put(concurrent[2]).put(concurrent[3]))
            .put("jobOutcome", s.completed)
            .put("deferredReleasesBefore", deferredBefore)
            .put("deferredReleasesAfter", afterHonored.optLong("deferredReleases"))
            .put("residentAfter", afterHonored).put("releaseAfter", releaseAfter).toString());

        // Subsequent valid reconstruction and continuation on fresh sessions.
        host.waitCool();
        ensureCaps();
        JSONArray reconstructed = forwardBits(id);
        host.require(changed(referenceBits, reconstructed) == 0,
            "Forward reconstruction after the deferred release differed");
        trainStart(jsonl, 1, "Resume latest LoRA");
        host.complete("lxxx_release_active_resume");
        host.require(s.completed.contains("Step ") && !s.completed.contains("failed"),
            "Training continuation after the deferred release failed: " + s.completed);
        report.putString("lxxx_release_active_reconstruction", new JSONObject()
            .put("forwardWords", reconstructed.length()).put("forwardDiff", 0)
            .put("referenceWords", referenceWords).put("resume", s.completed).toString());
        report.putBoolean("lxxx_release_active_qualified", true);
    }

    // ---- 5 Deterministic private-package replacement at fixed admission phases ----
    private interface BarrierAction { void run() throws Exception; }

    private static void atomicReplace(File target, byte[] content) throws Exception {
        File dir = target.getParentFile();
        File tmp = new File(dir.getParentFile(), "." + dir.getName() + ".lxxx11-tmp");
        try (java.io.FileOutputStream out = new java.io.FileOutputStream(tmp)) {
            out.write(content);
            out.getFD().sync();
        }
        Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE,
            StandardCopyOption.REPLACE_EXISTING);
    }

    private static void overwriteInPlace(File target, int offset, byte value) throws Exception {
        try (RandomAccessFile f = new RandomAccessFile(target, "rw")) {
            f.seek(offset);
            f.write(value);
            f.getFD().sync();
        }
    }

    private static void deleteTree(File path) {
        if (path.isDirectory()) {
            File[] children = path.listFiles();
            if (children != null) for (File child : children) deleteTree(child);
        }
        path.delete();
    }

    private JSONObject barrierCall(File dir, String name, JSONArray ids, JSONArray mask, boolean profile) throws Exception {
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject q = new JSONObject().put("op", "forward").put("model", dir.getAbsolutePath())
            .put("expectedPackage", name).put("batch", 1).put("sequence", ids.length())
            .put("ids", ids).put("mask", mask)
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold));
        if (profile) q.put("profile", true);
        return Native.call(q);
    }

    private File barrierTemp(String tag) {
        return new File(app.getCacheDir(), "lxxx11-" + tag + "-" + UUID.randomUUID());
    }

    private JSONObject barrierRequest(File dir, String name, JSONArray ids, JSONArray mask,
            String phase, File base, BarrierAction action) throws Exception {
        base.mkdirs();
        JSONObject armed = Native.checked(new JSONObject().put("op", "diagnostic_admission_barrier")
            .put("phase", phase).put("readyFile", new File(base, "ready").getAbsolutePath())
            .put("releaseFile", new File(base, "release").getAbsolutePath()).put("timeoutMs", 10000));
        host.require(armed.optBoolean("armed") && phase.equals(armed.optString("admissionBarrier")),
            "Admission barrier not armed: " + armed);
        final JSONObject[] holder = new JSONObject[1];
        final Exception[] failure = new Exception[1];
        Thread request = new Thread(() -> {
            try { holder[0] = barrierCall(dir, name, ids, mask, false); }
            catch (Exception e) { failure[0] = e; }
        });
        request.start();
        File ready = new File(base, "ready");
        long deadline = SystemClock.elapsedRealtime() + 15000;
        boolean reached = false;
        while (SystemClock.elapsedRealtime() < deadline) {
            if (ready.isFile()) { reached = true; break; }
            if (!request.isAlive()) break;
            SystemClock.sleep(2);
        }
        host.require(reached, "Admission barrier " + phase + " was not reached; threadAlive="
            + request.isAlive() + " reply=" + holder[0] + " failure=" + failure[0]);
        action.run();
        try (java.io.FileOutputStream out = new java.io.FileOutputStream(new File(base, "release"))) {
            out.write('x');
        }
        request.join();
        deleteTree(base);
        host.require(failure[0] == null, "Barrier request thread failed: " + failure[0]);
        return holder[0];
    }

    private JSONObject barrierRow(JSONObject reply, String phase, String replacement,
            String refWeights, JSONArray refBits, boolean expectRejected) throws Exception {
        JSONObject row = new JSONObject().put("phase", phase).put("replacement", replacement);
        JSONObject outcome = reply.optJSONObject("outcome");
        if (reply.has("error")) {
            String error = reply.optString("error");
            row.put("outcome", "rejected").put("error", error);
            host.require(outcome != null && Native.Outcome.FAILED.equals(outcome.optString("terminal_outcome")),
                phase + ": rejection lacks a failed outcome: " + reply);
            boolean integrity = error.contains("Selected package integrity failure")
                || error.contains("Model package changed during job admission")
                || error.contains("Model config changed") || error.contains("tokenizer")
                || error.contains("Tokenizer");
            host.require(integrity, phase + ": rejection is not an integrity failure: " + error);
        } else {
            row.put("outcome", "ok");
            JSONObject result = reply.optJSONObject("result");
            host.require(result != null, phase + ": success reply lacks result");
            String weightsSeen = result.getJSONObject("package").optString("weights");
            int diff = changed(refBits, result.getJSONArray("logits_bits"));
            boolean valid = refWeights.equals(weightsSeen) && diff == 0;
            row.put("weights", weightsSeen).put("logitsDiff", diff).put("validSnapshot", valid);
            host.require(!expectRejected, phase + ": changed package was admitted after "
                + replacement + ": " + row);
            host.require(valid, phase + ": success paired a stale identity with changed content: " + row);
        }
        return row;
    }

    private void cacheBarrierChecks() throws Exception {
        host.require(!s.busy(), "Device busy before cache barrier controls");
        File models = new File(app.getFilesDir(), "models");
        ArrayList<File> candidates = new ArrayList<>();
        File[] found = models.listFiles();
        if (found != null) for (File d : found) {
            File w = new File(d, "model.safetensors");
            if (d.isDirectory() && w.isFile() && w.length() > 4096
                    && new File(d, "config.json").isFile()
                    && new File(d, "tokenizer.json").isFile()
                    && !new File(d, "model.safetensors.index.json").exists()) candidates.add(d);
        }
        candidates.sort((a, b) -> Long.compare(new File(a, "model.safetensors").length(),
            new File(b, "model.safetensors").length()));
        host.require(!candidates.isEmpty(), "No single-file package for cache barrier controls");
        JSONArray ids = new JSONArray();
        JSONArray mask = new JSONArray();
        for (int i = 0; i < 17; i++) { ids.put(1 + (i % 7)); mask.put(1); }
        File source = null, backup = null, dir = null;
        JSONArray controls = new JSONArray();
        boolean done = false;
        try {
            for (File candidate : candidates) {
                source = candidate;
                backup = new File(models, source.getName() + ".lxxx11backup");
                if (backup.exists()) deleteTree(backup);
                host.require(source.renameTo(backup), "Cannot stage barrier package");
                dir = new File(models, source.getName());
                host.require(dir.mkdir(), "Cannot create barrier package");
                File[] members = backup.listFiles();
                if (members != null) for (File f : members) {
                    if (f.isFile()) Files.copy(f.toPath(), new File(dir, f.getName()).toPath(),
                        StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.COPY_ATTRIBUTES);
                }
                final File raceDir = dir;
                final String name = dir.getName();
                JSONObject warm = barrierCall(raceDir, name, ids, mask, true);
                if (warm.has("error")) {
                    controls.put(new JSONObject().put("skipped", name).put("error", warm.optString("error")));
                    deleteTree(raceDir);
                    dir = null;
                    host.require(backup.renameTo(source), "Cannot restore staged package");
                    backup = null; source = null;
                    continue;
                }
                final String refWeights = warm.getJSONObject("result").getJSONObject("package").optString("weights");
                final JSONArray refBits = warm.getJSONObject("result").getJSONArray("logits_bits");
                host.require(refWeights.length() == 64 && refBits.length() > 0,
                    "Reference reply lacks identity or logits");
                File config = new File(raceDir, "config.json");
                File weights = new File(raceDir, "model.safetensors");
                File tokenizer = new File(raceDir, "tokenizer.json");
                final byte[] configOrig = Files.readAllBytes(config.toPath());
                final byte[] weightsOrig = Files.readAllBytes(weights.toPath());
                final byte[] tokenizerOrig = Files.readAllBytes(tokenizer.toPath());
                byte[] configVariant = Arrays.copyOf(configOrig, configOrig.length);
                int swapped = -1;
                for (int i = 0; i < configVariant.length; i++) {
                    if (configVariant[i] == '\n') { configVariant[i] = ' '; swapped = i; break; }
                    if (configVariant[i] == ' ') { configVariant[i] = '\n'; swapped = i; break; }
                }
                host.require(swapped >= 0, "Config fixture has no swappable whitespace");
                new JSONObject(new String(configVariant, StandardCharsets.UTF_8));
                final byte[] configSameSize = configVariant;
                byte[] tokenizerVariant = Arrays.copyOf(tokenizerOrig, tokenizerOrig.length + 1);
                tokenizerVariant[tokenizerOrig.length] = '\n';
                new JSONObject(new String(tokenizerVariant, StandardCharsets.UTF_8));
                final byte[] tokenizerReplaced = tokenizerVariant;
                final int flipAt = Math.max(1024, weightsOrig.length / 2);
                host.require(flipAt < weightsOrig.length - 1, "Weight fixture too small for a same-size flip");
                final byte[] weightsMutated = Arrays.copyOf(weightsOrig, weightsOrig.length);
                weightsMutated[flipAt] ^= 0x01;

                // A. pre_hash: weight replaced in place with same size and restored mtime.
                atomicReplace(config, configOrig);
                File b1 = barrierTemp("prehash");
                final BasicFileAttributes beforeAttr = Files.readAttributes(weights.toPath(), BasicFileAttributes.class);
                final long beforeMtime = weights.lastModified();
                final long beforeLen = weights.length();
                JSONObject reply1 = barrierRequest(raceDir, name, ids, mask, "pre_hash", b1, () -> {
                    overwriteInPlace(weights, flipAt, weightsMutated[flipAt]);
                    weights.setLastModified(beforeMtime);
                });
                BasicFileAttributes afterAttr = Files.readAttributes(weights.toPath(), BasicFileAttributes.class);
                host.require(weights.length() == beforeLen && weights.lastModified() == beforeMtime
                        && afterAttr.fileKey().equals(beforeAttr.fileKey()),
                    "Pre-hash mutation did not preserve size, time and inode");
                JSONObject row1 = barrierRow(reply1, "pre_hash", "weight_same_size_preserved_time_in_place",
                    refWeights, refBits, true);
                row1.put("preserved", new JSONObject().put("sizeEqual", true).put("mtimeEqual", true)
                    .put("sameInode", true).put("size", beforeLen).put("mtime", beforeMtime));
                controls.put(row1);
                atomicReplace(weights, weightsOrig);

                // B. inspection: config replaced atomically with a same-size valid variant.
                atomicReplace(tokenizer, tokenizerOrig);
                File b2 = barrierTemp("inspection");
                JSONObject reply2 = barrierRequest(raceDir, name, ids, mask, "inspection", b2,
                    () -> atomicReplace(config, configSameSize));
                JSONObject row2 = barrierRow(reply2, "inspection", "config_same_size_atomic_replace",
                    refWeights, refBits, true);
                row2.put("variant", new JSONObject().put("sameSize", true)
                    .put("size", configSameSize.length).put("swappedOffset", swapped));
                controls.put(row2);
                atomicReplace(config, configOrig);

                // C. post_inspection: tokenizer replaced atomically after validation.
                atomicReplace(config, configOrig);
                File b3 = barrierTemp("postinspection");
                JSONObject reply3 = barrierRequest(raceDir, name, ids, mask, "post_inspection", b3,
                    () -> atomicReplace(tokenizer, tokenizerReplaced));
                JSONObject row3 = barrierRow(reply3, "post_inspection", "tokenizer_atomic_replace",
                    refWeights, refBits, true);
                row3.put("variant", new JSONObject().put("bytes", tokenizerReplaced.length)
                    .put("originalBytes", tokenizerOrig.length));
                controls.put(row3);
                atomicReplace(tokenizer, tokenizerOrig);

                // D. pre_cache_hit: a populated verified cache, then weight
                // replaced in place immediately before the cache-hit lookup.
                JSONObject repopulate = barrierCall(raceDir, name, ids, mask, true);
                host.require(!repopulate.has("error"), "Cannot repopulate verified cache: " + repopulate);
                JSONObject hitWarm = barrierCall(raceDir, name, ids, mask, true);
                JSONObject hitCache = hitWarm.optJSONObject("profile").getJSONObject("admission")
                    .getJSONObject("privatePackageCache");
                host.require(hitCache.optLong("hits") >= 1 && hitCache.optLong("misses") == 0,
                    "Expected a verified cache hit before the pre_cache_hit control: " + hitCache);
                File b4 = barrierTemp("prehit");
                final long hitMtime = weights.lastModified();
                JSONObject reply4 = barrierRequest(raceDir, name, ids, mask, "pre_cache_hit", b4, () -> {
                    overwriteInPlace(weights, flipAt, weightsMutated[flipAt]);
                    weights.setLastModified(hitMtime);
                });
                JSONObject row4 = barrierRow(reply4, "pre_cache_hit",
                    "weight_same_size_preserved_time_in_place", refWeights, refBits, true);
                JSONObject mutatedReply = barrierCall(raceDir, name, ids, mask, false);
                row4.put("cacheHitBefore", hitCache);
                row4.put("mutatedStillRejected", barrierRow(mutatedReply, "after_pre_cache_hit",
                    "mutated_package_retained", refWeights, refBits, true));
                controls.put(row4);
                atomicReplace(weights, weightsOrig);

                // E. Release clears the verified cache; reacquisition is a full
                // validated miss with the reference identity, then a valid hit.
                JSONObject release = Native.checked(new JSONObject().put("op", "release"));
                host.require(release.optBoolean("privatePackageCacheReleased"),
                    "Release did not clear the verified package cache: " + release);
                JSONObject reacquire = barrierCall(raceDir, name, ids, mask, true);
                host.require(!reacquire.has("error") && reacquire.optJSONObject("result") != null,
                    "Reacquisition after release failed: " + reacquire);
                JSONObject reacquireCache = reacquire.optJSONObject("profile").getJSONObject("admission")
                    .getJSONObject("privatePackageCache");
                host.require(reacquireCache.optLong("misses") == 1 && reacquireCache.optLong("hits") == 0,
                    "Reacquisition after release was not a full validated miss: " + reacquireCache);
                int reacquireDiff = changed(refBits, reacquire.getJSONObject("result").getJSONArray("logits_bits"));
                host.require(reacquireDiff == 0 && refWeights.equals(
                        reacquire.getJSONObject("result").getJSONObject("package").optString("weights")),
                    "Reacquired package identity or logits differ");
                JSONObject rehit = barrierCall(raceDir, name, ids, mask, true);
                JSONObject rehitCache = rehit.optJSONObject("profile").getJSONObject("admission")
                    .getJSONObject("privatePackageCache");
                host.require(!rehit.has("error") && rehitCache.optLong("hits") == 1
                        && rehitCache.optLong("misses") == 0,
                    "Reacquired package did not serve a valid cache hit: " + rehitCache);
                controls.put(new JSONObject().put("phase", "release_reacquire")
                    .put("replacement", "release_then_reacquire").put("released", true)
                    .put("reacquireCache", reacquireCache).put("reacquireLogitsDiff", reacquireDiff)
                    .put("rehitCache", rehitCache).put("validSnapshot", true));

                host.require(Arrays.equals(configOrig, Files.readAllBytes(config.toPath()))
                        && Arrays.equals(weightsOrig, Files.readAllBytes(weights.toPath()))
                        && Arrays.equals(tokenizerOrig, Files.readAllBytes(tokenizer.toPath())),
                    "Cache barrier fixture was not restored byte-for-byte");
                report.putString("lxxx_cache_barrier", new JSONObject()
                    .put("fixture", name).put("referenceWeights", refWeights)
                    .put("referenceLogitsWords", refBits.length())
                    .put("controlsExecuted", 5).put("controls", controls)
                    .put("mismatches", 0).put("identityReusePrevented", true)
                    .put("safeRetry", true).put("releaseReacquisition", true)
                    .put("barrier", "diagnostics-only file-gated admission barrier").toString());
                done = true;
                break;
            }
            host.require(done, "No private fixture admitted for cache barrier controls: " + controls);
        } finally {
            if (dir != null) deleteTree(dir);
            if (backup != null && source != null) backup.renameTo(source);
            try { Native.checked(new JSONObject().put("op", "release")); } catch (Exception ignored) {}
        }
    }

    // ---- 6 Valid production request families and the release request surface ----
    private JSONObject flatCall(JSONObject request, String what) throws Exception {
        JSONObject reply = Native.call(request);
        host.require(!reply.has("error"), what + " was refused: " + reply);
        JSONObject outcome = reply.optJSONObject("outcome");
        host.require(outcome != null && Native.Outcome.COMPLETED.equals(outcome.optString("terminal_outcome")),
            what + " lacks a completed outcome: " + reply);
        return reply;
    }

    private void policyValidChecks() throws Exception {
        host.pick("000000000006", true);
        ensureCaps();
        final JSONObject model = s.activeModel;
        final String id = model.getString("id");
        final String path = new File(new File(app.getFilesDir(), "models"), id).getAbsolutePath();
        final String qPath = JSONObject.quote(path);
        final String qId = JSONObject.quote(id);
        ActivityManager.MemoryInfo mi = s.memory();
        final long budget = Math.max(0, mi.availMem - mi.threshold);
        JSONObject beforeResident = residentState();
        JSONArray beforeCheckpoints = checkpointIndex();
        String beforeResume = s.prefs.getString("resume:" + id, "");
        String beforeCheckpoint = s.prefs.getString("checkpoint:" + id, "");
        String beforeIdentity = s.prefs.getString("checkpointIdentity:" + id, "");

        // Invalid release requests and unsupported operations must fail closed
        // before mutating session, checkpoint, cache or release state.
        String[][] rejectedSpecs = {
            {"{\"op\":\"release\",\"reason\":123}", "Request field 'reason' must be a string"},
            {"{\"op\":\"release\",\"jobId\":\"7\"}", "Request field 'jobId' must be a non-negative integer"},
            {"{\"op\":\"release\",\"batch\":1}", "not part of the release request surface"},
            {"{\"op\":\"frobnicate\"}", "not part of the production request surface"},
            {"{\"op\":\"validate\",\"model\":" + qPath + ",\"operands\":true}", "requires the external qualification entry"},
            {"{\"op\":\"validate\",\"model\":" + qPath + ",\"bogus\":1}", "not part of the production request surface"}
        };
        JSONArray rejected = new JSONArray();
        for (String[] spec : rejectedSpecs) {
            JSONObject reply = new JSONObject(rawReq(spec[0]));
            requireRejected(reply, spec[1], "policy invalid request " + spec[0]);
            rejected.put(new JSONObject().put("request", spec[0]).put("error", reply.optString("error")));
        }
        JSONObject afterRejectedResident = residentState();
        host.require(beforeResident.toString().equals(afterRejectedResident.toString()),
            "Rejected policy requests changed session or release state: " + beforeResident + " -> " + afterRejectedResident);
        host.require(beforeCheckpoints.toString().equals(checkpointIndex().toString()),
            "Rejected policy requests changed the checkpoint index");
        host.require(beforeResume.equals(s.prefs.getString("resume:" + id, ""))
                && beforeCheckpoint.equals(s.prefs.getString("checkpoint:" + id, ""))
                && beforeIdentity.equals(s.prefs.getString("checkpointIdentity:" + id, "")),
            "Rejected policy requests changed checkpoint preferences");

        JSONObject families = new JSONObject();
        flatCall(new JSONObject().put("op", "validate").put("model", path), "validate");
        families.put("validate", "completed");
        JSONObject capsReply = flatCall(new JSONObject().put("op", "capabilities").put("model", path), "capabilities");
        JSONObject training = capsReply.optJSONObject("training");
        host.require(training != null && training.optJSONArray("objectives") != null,
            "capabilities reply lacks training objectives: " + capsReply);
        families.put("capabilities", capsReply.optString("architecture"));
        JSONObject inspectReply = flatCall(new JSONObject().put("op", "inspect"), "inspect");
        host.require(inspectReply.optBoolean("ready"), "inspect did not report a ready device: " + inspectReply);
        families.put("inspect", true);
        flatCall(new JSONObject().put("op", "residentState"), "residentState");
        families.put("residentState", true);
        flatCall(new JSONObject().put("op", "trimPool"), "trimPool");
        families.put("trimPool", true);
        JSONObject template = flatCall(new JSONObject().put("op", "chat_template").put("model", path)
            .put("expectedPackage", id).put("addGenerationPrompt", false)
            .put("messages", new JSONArray().put(new JSONObject().put("role", "user").put("content", "Hello"))),
            "chat_template");
        families.put("chatTemplateIds", template.optJSONArray("ids") == null ? -1 : template.optJSONArray("ids").length());
        JSONObject forward = flatCall(new JSONObject().put("op", "forward").put("model", path)
            .put("expectedPackage", id).put("batch", 1).put("sequence", 4)
            .put("ids", new JSONArray("[1,2,3,4]")).put("mask", new JSONArray("[1,1,1,1]"))
            .put("availableBytes", budget), "forward");
        families.put("forwardWeights", forward.getJSONObject("result").getJSONObject("package").optString("weights"));
        JSONObject generate = flatCall(new JSONObject().put("op", "generate").put("model", path)
            .put("expectedPackage", id).put("batch", 1).put("newTokens", 2).put("backend", "vulkan")
            .put("streamedParameters", false).put("addGenerationPrompt", true)
            .put("messages", new JSONArray().put(new JSONObject().put("role", "user").put("content", "Hello")))
            .put("availableBytes", budget), "generate");
        JSONArray genTokens = generate.getJSONObject("result").optJSONArray("tokens");
        host.require(genTokens != null && genTokens.length() > 0, "generate returned no tokens: " + generate);
        families.put("generateTokens", genTokens.length());
        File out = new File(new File(app.getFilesDir(), "checkpoints"), "lxxx11-policy-" + UUID.randomUUID());
        try {
            String objective = training.getJSONArray("objectives").getString(0);
            JSONObject lora = flatCall(new JSONObject().put("op", "lora").put("model", path)
                .put("expectedPackage", id).put("batch", 1).put("sequence", 16).put("sourceSequence", 16)
                .put("steps", 1).put("lr", 0.001).put("rank", 4).put("microbatches", 1)
                .put("objective", objective).put("validateOnly", false)
                .put("output", out.getAbsolutePath()).put("text", "hello world hello world")
                .put("storageBytes", new File(app.getFilesDir(), "checkpoints").getUsableSpace())
                .put("availableBytes", budget), "lora");
            families.put("loraStep", lora.getJSONObject("result").optInt("optimizerStep", -1));
            JSONObject pkg = new JSONObject().put("architecture", model.optString("architecture"))
                .put("weights", model.optString("weights")).put("config", model.optString("config"))
                .put("tokenizer", model.optString("tokenizer"));
            if (model.has("tokenizerConfig")) pkg.put("tokenizerConfig", model.optString("tokenizerConfig"));
            JSONObject adapter = flatCall(new JSONObject().put("op", "adapter_check")
                .put("adapter", out.getAbsolutePath()).put("package", pkg), "adapter_check");
            host.require(adapter.optBoolean("ok"), "adapter_check did not confirm the exported adapter: " + adapter);
            families.put("adapterCheck", true);
        } finally {
            deleteTree(out);
            deleteTree(new File(out.getAbsolutePath() + ".partial"));
        }
        JSONObject hf = flatCall(new JSONObject().put("op", "hf_plan").put("request", new JSONObject()
            .put("repo", "hf-internal-testing/tiny-random-LlamaForCausalLM")
            .put("requested_revision", "main")), "hf_plan");
        JSONObject hfContract = hf.optJSONObject("contract");
        host.require(hfContract != null && "hierarchos-hf-resolve-v1".equals(hfContract.optString("format")),
            "hf_plan resolve contract missing: " + hf);
        families.put("hfPlan", hfContract.optString("format"));
        JSONObject release = flatCall(new JSONObject().put("op", "release")
            .put("reason", "policy valid family control"), "release");
        host.require(release.optBoolean("released") && !release.getJSONObject("residentInference").optBoolean("resident"),
            "Valid release did not release the session: " + release);
        families.put("release", true);
        // predict applies to masked-LM / seq2seq packages: run it on the T5
        // sample (000000000014) through the same production admission path.
        host.waitCool();
        host.pick("000000000014", true);
        final JSONObject t5 = s.activeModel;
        final String t5id = t5.getString("id");
        final String t5path = new File(new File(app.getFilesDir(), "models"), t5id).getAbsolutePath();
        ActivityManager.MemoryInfo t5mem = s.memory();
        JSONObject predict = flatCall(new JSONObject().put("op", "predict").put("model", t5path)
            .put("expectedPackage", t5id).put("text", "Hello").put("newTokens", 2)
            .put("availableBytes", Math.max(0, t5mem.availMem - t5mem.threshold)), "predict");
        JSONArray predicted = predict.optJSONObject("result").optJSONArray("tokens");
        host.require(predicted != null && predicted.length() > 0, "predict returned no tokens: " + predict);
        families.put("predictTokens", predicted.length());
        families.put("predictPackage", t5.optString("architecture"));
        JSONObject t5release = flatCall(new JSONObject().put("op", "release")
            .put("reason", "policy valid family control end"), "release after predict");
        host.require(t5release.optBoolean("released"), "Release after predict failed: " + t5release);
        report.putString("lxxx_policy_valid", new JSONObject()
            .put("rejectedCount", rejected.length()).put("rejected", rejected)
            .put("families", families).put("stateUnchanged", true)
            .put("residentBefore", beforeResident).put("residentAfterRejected", afterRejectedResident).toString());
        report.putBoolean("lxxx_policy_valid_qualified", true);
    }

    private JSONArray checkpointIndex() throws Exception {
        File base = new File(app.getFilesDir(), "checkpoints");
        File[] entries = base.listFiles();
        String[] names = new String[entries == null ? 0 : entries.length];
        for (int i = 0; i < names.length; i++) {
            names[i] = entries[i].getName() + ":" + entries[i].isDirectory() + ":" + entries[i].length();
        }
        Arrays.sort(names);
        return new JSONArray(Arrays.asList(names));
    }

    private JSONObject forwardProfile() throws Exception {
        JSONObject model = s.activeModel;
        host.require(model != null, "No active model for fault control");
        String id = model.getString("id");
        File dir = new File(new File(app.getFilesDir(), "models"), id);
        ActivityManager.MemoryInfo mi = s.memory();
        return Native.call(new JSONObject().put("op", "forward").put("model", dir.getAbsolutePath())
            .put("batch", 1).put("sequence", 4).put("ids", new JSONArray("[1,2,3,4]"))
            .put("mask", new JSONArray("[1,1,1,1]")).put("expectedPackage", id).put("profile", true)
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold)));
    }

    // ---- 7 Release during failed completion and healthy-device reconstruction ----
    private void faultLifetimeChecks() throws Exception {
        host.pick("000000000006", true);
        ensureCaps();
        final String id = s.activeModel.getString("id");
        final JSONArray reference = forwardBits(id);
        // A. Submission fault holds a failed completion; release drops every
        // retained resource; the next request reconstructs a healthy device.
        JSONObject armed = Native.checked(new JSONObject().put("op", "diagnostic_submission_fault")
            .put("fault", "post_submit"));
        host.require(armed.optBoolean("armed") && armed.optBoolean("simulated"),
            "post_submit fault not armed: " + armed);
        JSONObject failed = forwardProfile();
        host.require(failed.has("error") && failed.optString("error").contains("simulated post-submit"),
            "post_submit fault did not fail as injected: " + failed);
        JSONObject failedOutcome = failed.optJSONObject("outcome");
        host.require(failedOutcome != null && Native.Outcome.FAILED.equals(failedOutcome.optString("terminal_outcome"))
                && failedOutcome.optBoolean("genuine_failure"),
            "Injected failure did not classify as a genuine failure: " + failedOutcome);
        JSONObject failedArena = failed.optJSONObject("profile").optJSONObject("after").optJSONObject("arena");
        JSONObject release = Native.checked(new JSONObject().put("op", "release"));
        host.require(release.optBoolean("released") && !release.optBoolean("deferredReleaseHonored")
                && !release.optBoolean("pendingRelease")
                && !release.getJSONObject("residentInference").optBoolean("resident")
                && !release.getJSONObject("residentTraining").optBoolean("resident"),
            "Release during failed completion did not drop retained resources: " + release);
        JSONArray after = forwardBits(id);
        int diff = changed(reference, after);
        host.require(diff == 0, "Forward after release-during-failure differed at " + diff + " words");
        JSONObject healthy = forwardProfile();
        host.require(!healthy.has("error"), "Reconstructed device forward failed: " + healthy);
        JSONObject healthyArena = healthy.optJSONObject("profile").optJSONObject("after").optJSONObject("arena");
        host.require(healthyArena != null && healthyArena.optLong("inFlightSubmissions") == 0,
            "Reconstructed device retained in-flight submissions: " + healthyArena);
        report.putString("lxxx_fault_release_during_failure", new JSONObject()
            .put("fault", "post_submit").put("error", failed.optString("error"))
            .put("outcome", failedOutcome.optString("terminal_outcome"))
            .put("genuineFailure", failedOutcome.optBoolean("genuine_failure"))
            .put("failedArena", failedArena).put("release", release)
            .put("forwardWords", after.length()).put("forwardDiff", diff)
            .put("reconstructedArena", healthyArena).toString());

        // B. Simulated terminal device loss: the terminal simulated device
        // refuses further work and owns its in-flight resources; release drops
        // it and a newly created healthy device reconstructs exact logits.
        JSONObject loss = Native.checked(new JSONObject().put("op", "diagnostic_device_loss_control"));
        host.require(loss.optBoolean("faultFired") && loss.optBoolean("simulated")
                && loss.optBoolean("simulatedFlag") && !loss.optBoolean("genuineDeviceLostFlag")
                && loss.optString("refusedError").contains("terminal lost state"),
            "Simulated device-loss control mismatch: " + loss);
        JSONArray replaced = loss.optJSONArray("replacementValues");
        host.require(replaced != null && replaced.length() == 4 && replaced.optDouble(0) == 5.0
                && replaced.optDouble(1) == 6.0 && replaced.optDouble(2) == 7.0 && replaced.optDouble(3) == 8.0,
            "Replacement device execution was not exact: " + loss);
        JSONObject lossRelease = Native.checked(new JSONObject().put("op", "release"));
        host.require(lossRelease.optBoolean("released"), "Release after simulated loss failed: " + lossRelease);
        JSONArray rebuilt = forwardBits(id);
        int rebuiltDiff = changed(reference, rebuilt);
        host.require(rebuiltDiff == 0, "Healthy-device reconstruction after loss differed at " + rebuiltDiff + " words");
        report.putString("lxxx_fault_healthy_reconstruction", new JSONObject()
            .put("simulated", true).put("genuineDeviceLostFlag", loss.optBoolean("genuineDeviceLostFlag"))
            .put("refusedError", loss.optString("refusedError"))
            .put("submissionsBeforeLoss", loss.optLong("submissionsBeforeLoss"))
            .put("submissionsAfterRefusal", loss.optLong("submissionsAfterRefusal"))
            .put("replacementValues", replaced).put("release", lossRelease)
            .put("reconstructedWords", rebuilt.length()).put("reconstructedDiff", rebuiltDiff).toString());
        report.putBoolean("lxxx_fault_lifetime_qualified", true);
    }
}
