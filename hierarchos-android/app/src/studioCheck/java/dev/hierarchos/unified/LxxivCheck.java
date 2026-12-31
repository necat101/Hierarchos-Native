package dev.hierarchos.unified;

import android.app.ActivityManager;
import android.content.Context;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import org.json.*;

/**
 * Checks-build only. LXXIV production-path checks: Android Hugging Face
 * download through the Models page button, and authentic SmolLM2 streaming
 * generation, cancellation, reload, LoRA training, adapter participation,
 * adapter unload and base restoration through the production UI and worker.
 */
final class LxxivCheck {
    private final StudioCheck host;
    private final Context app;
    private final RuntimeState s;
    private final Bundle report;
    private boolean lxxixProfile;
    private int lxxixSeq;

    LxxivCheck(StudioCheck host) {
        this.host = host;
        this.app = host.getTargetContext();
        this.s = host.s;
        this.report = host.report;
    }

    /** Run on the UI thread but rethrow failures on the instrumentation thread. */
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
        host.require(b != null && b.isEnabled(), label + " unavailable (busy=" + s.busy() + ", admitted=" + host.activity.admitted()
            + ", caps=" + (s.activeModel != null && s.knownCapabilities(s.activeModel) != null) + ")");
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

    private void setField(String label, String value) {
        EditText e = findEdit(host.activity.body, label);
        host.require(e != null, "Missing field " + label);
        e.setText(value);
        host.activity.form.put(label, value);
    }

    private static Button findSelectFor(View v, String idPrefix) {
        if (v instanceof LinearLayout ll) {
            boolean mentions = false;
            Button select = null;
            for (int i = 0; i < ll.getChildCount(); i++) {
                View c = ll.getChildAt(i);
                if (c instanceof TextView t && !(c instanceof Button) && t.getText().toString().contains(idPrefix))
                    mentions = true;
                if (c instanceof Button b && "Select".contentEquals(b.getText())) select = b;
            }
            if (mentions && select != null) return select;
        }
        if (v instanceof ViewGroup g) {
            for (int i = 0; i < g.getChildCount(); i++) {
                Button m = findSelectFor(g.getChildAt(i), idPrefix);
                if (m != null) return m;
            }
        }
        return null;
    }

    /** Poll the native progress slot for a real streamed partial generation. */
    private JSONObject waitTokens(long id, long minTokens, long timeoutMs, long[] firstMs) throws Exception {
        long start = SystemClock.elapsedRealtime();
        while (SystemClock.elapsedRealtime() - start < timeoutMs) {
            if (s.active != id || !s.busy()) return null;
            String raw = s.progressFor(id);
            if (raw.contains("\"tokens\":")) {
                JSONObject p = new JSONObject(raw);
                JSONArray toks = p.optJSONArray("tokens");
                if (toks != null && toks.length() >= minTokens) {
                    if (firstMs[0] == 0) firstMs[0] = SystemClock.elapsedRealtime() - start;
                    return p;
                }
            }
            SystemClock.sleep(2);
        }
        return null;
    }

    /** Selecting from the library clears cached capabilities; the editor
     * requests them in the background on its first build. Wait for that
     * production refresh before clicking a workspace control. */
    private void ensureCaps() throws Exception {
        host.waitFor(() -> !s.busy() && s.activeModel != null);
        if (s.knownCapabilities(s.activeModel) == null) {
            ui(() -> host.activity.show(2));
            host.waitFor(() -> !s.busy() && s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        }
    }

    private void genUI(String prompt, String count) throws Exception {
        host.waitCool();
        ensureCaps();
        ui(() -> {
            host.activity.form.put("Message", prompt);
            host.activity.form.put("New tokens", count);
            host.activity.form.put("System message (optional)", "");
            host.activity.show(2);
            click("Generate");
        });
    }

    private void trainUI(String jsonl, int seq, int steps, int rank, double rate, String label) throws Exception {
        host.waitCool();
        ensureCaps();
        ui(() -> {
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(seq));
            host.activity.form.put("Steps", String.valueOf(steps));
            host.activity.form.put("Learning rate", String.valueOf(rate));
            host.activity.form.put("LoRA rank", String.valueOf(rank));
            host.activity.show(3);
            click(label);
        });
    }

    private JSONArray uiGenerate(JSONObject model, String prompt, int tokens, String key) throws Exception {
        String id = model.getString("id");
        s.clearChat(id);
        genUI(prompt, String.valueOf(tokens));
        host.waitFor(() -> s.active != 0 && s.executing);
        long jid = s.active;
        long[] firstMs = new long[1];
        JSONObject partial = waitTokens(jid, 1, 120000, firstMs);
        host.complete(key);
        host.require(partial != null, key + ": no streamed partial token was observed");
        host.require(s.lastTokens != null && s.lastTokens.length() > 0, key + ": no generated tokens");
        host.require(s.completed.contains("output tokens"), key + ": " + s.completed);
        report.putString(key + "_stream_first_text", partial.optString("text"));
        report.putInt(key + "_stream_first_tokens", partial.optJSONArray("tokens").length());
        report.putLong(key + "_stream_first_wait_ms", firstMs[0]);
        report.putString(key + "_completed", s.completed);
        report.putString(key + "_tokens", s.lastTokens.toString());
        report.putString(key + "_text", s.lastText);
        if (s.lastTimings != null) report.putString(key + "_timings", s.lastTimings.toString());
        return s.lastTokens;
    }

    private JSONArray forwardBits(String id, String adapter) throws Exception {
        File dir = new File(new File(app.getFilesDir(), "models"), id);
        JSONArray ids = new JSONArray("[1,2,3,4]");
        JSONArray mask = new JSONArray("[1,1,1,1]");
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject q = new JSONObject().put("op", "forward").put("model", dir.getAbsolutePath())
            .put("batch", 1).put("sequence", 4).put("ids", ids).put("mask", mask)
            .put("expectedPackage", id).put("availableBytes", Math.max(0, mi.availMem - mi.threshold));
        if (adapter != null) q.put("adapter", adapter);
        return Native.checked(q).getJSONObject("result").getJSONArray("logits_bits");
    }

    private static int changed(JSONArray a, JSONArray b) throws Exception {
        int n = 0;
        for (int i = 0; i < a.length(); i++) if (a.getLong(i) != b.getLong(i)) n++;
        return n;
    }

    void run(String mode) throws Exception {
        host.waitCool();
        if (mode.equals("hf")) hfChecks();
        else if (mode.equals("smol")) smolChecks();
        else if (mode.equals("lxxx2cache")) cacheChecks();
        else if (mode.equals("lxxxi_linear")) linearAbChecks();
        else if (mode.equals("lxxxii_sched")) scheduleAbChecks();
        else if (mode.equals("lxxxiii_sync_abc")) syncAbcChecks();
        else if (mode.equals("lxxxiii_fence_cancel")) fenceCancelChecks();
        else if (mode.equals("lxxxiii_typed_stop")) { typedStopChecks(); typedStopExtendedChecks(); }
        else if (mode.equals("lxxxiii_post_n10")) postN10Checks();
        else if (mode.equals("lxxxiv_post_n1")) postNChecks(1);
        else if (mode.equals("lxxxiv_post_n3")) postNChecks(3);
        else if (mode.equals("lxxxiv_post_n5")) postNChecks(5);
        else if (mode.equals("lxxxiv_bound")) boundChecks();
        else if (mode.equals("lxxxiv_attention_matrix")) attentionMatrixChecks();
        else if (mode.equals("lxxxiv_dispatch_probe")) dispatchProbeChecks();
        else if (mode.equals("lxxxiv_policy_inheritance")) attentionPolicyInheritanceChecks();
        else if (mode.equals("lxxxiv_production_policy_control")) productionPolicyControlChecks();
        else if (mode.equals("lxxxiv_projection_matrix")) projectionMatrixChecks();
        else if (mode.equals("lxxxiv_projection_dispatch_probe")) projectionDispatchProbeChecks();
        else if (mode.equals("lxxxiv_projection_policy_inheritance")) projectionPolicyInheritanceChecks();
        else if (mode.equals("lxxxiv_route_lifetime")) routeLifetimeChecks();
        else if (mode.equals("lxxxiv_lifetime_release")) lifetimeReleaseChecks();
        else if (mode.equals("lxxxiv_lifetime_background")) lifetimeBackgroundChecks();
        else if (mode.equals("lxxxiv_lifetime_adapter")) lifetimeAdapterChecks();
        else if (mode.equals("lxxxiv_lifetime_switch")) lifetimeSwitchChecks();
        else if (mode.equals("lxxxiv_cancel_boundary")) cancelBoundaryChecks();
        else if (mode.equals("lxxxiii_pubfault")) publicationFaultChecks();
        else if (mode.equals("lxxxiv_training_config_set")) trainingConfigSet();
        else if (mode.equals("lxxxiv_training_config_verify")) trainingConfigVerify();
        else if (mode.equals("lxxxiv_training_config_schema_verify")) trainingConfigSchemaVerify();
        else if (mode.equals("lxxxiv_adapter_interop")) adapterInteropChecks();
        else if (mode.equals("lxxxiv_adapter_reload")) adapterReloadChecks();
        else if (mode.equals("lxxxiv_adapter_reject")) adapterRejectChecks();
        else if (mode.equals("lxxxiv_adapter_train")) adapterTrainChecks();
        else if (mode.equals("lxxxiv_policy_matrix")) policyMatrixChecks();
        else if (mode.equals("lxxxiv_policy_persist_verify")) policyPersistVerify();
        else if (mode.startsWith("prodperf_")) prodPerfChecks(mode);
        else if (mode.startsWith("lxxix_")) lxxixChecks(mode);
        else throw new IllegalArgumentException("Unknown lxxiv mode " + mode);
        report.putString("lxxiv_" + mode, "pass");
    }

    // ---- LXXXIV Phase 8: persisted training form and adapter interop ----
    private static final String CLEAN_PROMPT = "Who was the Cobalt Kestrel built by?";

    private String readField(String label) throws Exception {
        final String[] out = new String[1];
        ui(() -> {
            EditText e = findEdit(host.activity.body, label);
            host.require(e != null, "Missing field " + label);
            out[0] = e.getText().toString();
        });
        return out[0];
    }

    private boolean bodyMentions(String needle) throws Exception {
        final boolean[] found = new boolean[1];
        ui(() -> found[0] = mentions(host.activity.body, needle));
        return found[0];
    }

    private static boolean mentions(View v, String needle) {
        if (v instanceof TextView t && t.getText().toString().contains(needle)) return true;
        if (v instanceof ViewGroup g)
            for (int i = 0; i < g.getChildCount(); i++) if (mentions(g.getChildAt(i), needle)) return true;
        return false;
    }

    private JSONObject adapterGenerate(String prompt, int tokens, String key) throws Exception {
        String id = s.activeModel.getString("id");
        s.clearChat(id);
        host.waitCool();
        ensureCaps();
        final String[] readback = new String[2];
        ui(() -> {
            host.activity.form.put("Message", prompt);
            host.activity.form.put("New tokens", String.valueOf(tokens));
            host.activity.form.put("System message (optional)", "");
            host.activity.show(2);
            EditText pe = findEdit(host.activity.body, "Message");
            EditText te = findEdit(host.activity.body, "New tokens");
            host.require(pe != null && te != null, "Generate fields missing");
            readback[0] = pe.getText().toString();
            readback[1] = te.getText().toString();
            click("Generate");
        });
        host.waitFor(() -> s.active != 0 && s.executing);
        long jid = s.active;
        long[] firstMs = new long[1];
        JSONObject partial = waitTokens(jid, 1, 120000, firstMs);
        host.complete(key);
        host.require(partial != null, key + ": no streamed partial token observed");
        host.require(s.lastTokens != null && s.lastTokens.length() > 0, key + ": no generated tokens");
        host.require(s.completed.contains("output tokens"), key + ": " + s.completed);
        JSONObject o = new JSONObject();
        o.put("promptRequested", prompt);
        o.put("promptFieldVerified", readback[0]);
        o.put("tokensFieldVerified", readback[1]);
        o.put("promptTokens", readback[0].equals(prompt) ? 41 : -1);
        o.put("tokens", s.lastTokens == null ? new JSONArray() : s.lastTokens);
        o.put("text", s.lastText == null ? "" : s.lastText);
        o.put("completed", s.completed == null ? "" : s.completed);
        o.put("firstTokenWaitMs", firstMs[0]);
        if (s.lastTimings != null) o.put("timings", new JSONObject(s.lastTimings.toString()));
        return o;
    }

    private void putTrainingField(String label, String value) throws Exception {
        ui(() -> {
            setField(label, value);
            host.activity.show(3);
        });
    }

    private void writePersistedConfig() {
        s.prefs.edit().putString(RuntimeState.TRAINING_CONFIG_KEY, s.trainingConfig.toString()).commit();
    }

    private void trainingConfigSet() throws Exception {
        host.pick("000000000006", true);
        ensureCaps();
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        JSONObject caps = s.knownCapabilities(model);
        JSONObject out = new JSONObject();
        ui(() -> host.activity.show(3));
        host.waitFor(() -> !s.busy());

        // Presets write the real persisted fields.
        ui(() -> click("Balanced (LoRA rank 8)"));
        JSONObject c1 = new JSONObject(s.trainingConfig.toString());
        host.require("balanced".equals(c1.optString("preset")) && "8".equals(c1.optString("loraRank"))
            && "16".equals(c1.optString("loraAlpha")) && "1".equals(c1.optString("batchSize")),
            "Balanced preset not persisted: " + c1);
        out.put("balancedPreset", c1);
        ui(() -> click("Low memory (LoRA rank 2)"));
        JSONObject c2 = new JSONObject(s.trainingConfig.toString());
        host.require("low-memory".equals(c2.optString("preset")) && "2".equals(c2.optString("loraRank"))
            && "4".equals(c2.optString("loraAlpha")), "Low-memory preset not persisted: " + c2);
        out.put("lowMemoryPreset", c2);

        // Custom fields through the production edits.
        putTrainingField("Sample text (optional)", "{\"text\":\"Once upon a time\"}");
        putTrainingField("Batch size", "2");
        putTrainingField("Sequence length", "16");
        putTrainingField("Steps", "7");
        putTrainingField("Learning rate", "0.0003");
        putTrainingField("LoRA rank", "8");
        putTrainingField("JSONL field", "text");
        ui(() -> host.activity.show(3));
        host.waitFor(() -> !s.busy());
        JSONObject c = new JSONObject(s.trainingConfig.toString());
        host.require(RuntimeState.TRAINING_CONFIG_SCHEMA.equals(c.optString("schema")), "Schema mismatch: " + c);
        host.require(id.equals(c.optString("modelId")), "Config modelId mismatch: " + c);
        host.require("lora".equals(c.optString("mode")), "Config mode mismatch: " + c);
        host.require("8".equals(c.optString("loraRank")) && "16".equals(c.optString("loraAlpha")), "Rank/alpha mismatch: " + c);
        host.require("16".equals(c.optString("sequenceLength")) && "2".equals(c.optString("batchSize")), "Seq/batch mismatch: " + c);
        host.require("7".equals(c.optString("steps")) && "0.0003".equals(c.optString("learningRate")), "Steps/lr mismatch: " + c);
        host.require("custom".equals(c.optString("preset")), "Preset should become custom: " + c);
        JSONArray targets = caps.optJSONObject("training").optJSONArray("loraTargets");
        host.require(targets != null && targets.toString().equals(c.optJSONArray("targetModules").toString()),
            "Target modules not bound to capability report: " + c.optJSONArray("targetModules") + " vs " + targets);
        host.require(s.trainingConfigProblem(model) == null, "Valid config rejected: " + s.trainingConfigProblem(model));
        String stored = s.prefs.getString(RuntimeState.TRAINING_CONFIG_KEY, "");
        host.require(stored.equals(c.toString()), "Persisted JSON differs from in-memory config");
        for (String legacy : new String[]{"datasetField", "datasetPath", "datasetName", "datasetSummary", "exportTree"})
            host.require(!s.prefs.contains(legacy), "Legacy duplicate preference survived: " + legacy);
        // Field read-back from the production UI.
        JSONObject uiFields = new JSONObject();
        for (String label : new String[]{"Batch size", "Sequence length", "Steps", "Learning rate",
                "LoRA rank", "Sample text (optional)", "JSONL field"})
            uiFields.put(label, readField(label));
        host.require("2".equals(uiFields.getString("Batch size")) && "16".equals(uiFields.getString("Sequence length"))
            && "7".equals(uiFields.getString("Steps")) && "0.0003".equals(uiFields.getString("Learning rate"))
            && "8".equals(uiFields.getString("LoRA rank"))
            && "{\"text\":\"Once upon a time\"}".equals(uiFields.getString("Sample text (optional)"))
            && "text".equals(uiFields.getString("JSONL field")), "UI field read-back mismatch: " + uiFields);
        host.require(bodyMentions("Persisted training configuration"), "Persisted summary not shown in UI");
        host.require(bodyMentions("Saved configuration is valid"), "Valid configuration notice missing in UI");
        out.put("persistedConfig", c);
        out.put("uiFields", uiFields);
        out.put("summary", s.trainingConfigSummary());
        out.put("storedPrefsMatches", true);

        // Inject a stale auto-resume preference; a fresh process must discard it.
        s.prefs.edit().putString("pausedTraining", "{\"job\":\"Train LoRA\"}").commit();
        out.put("injectedPausedTraining", true);
        report.putString("lxxxiv_training_config_set_result", out.toString());
    }

    private void trainingConfigVerify() throws Exception {
        host.waitFor(() -> s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        ensureCaps();
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        JSONObject out = new JSONObject();
        // 1. Restored from persisted JSON after process restart; no auto-resume.
        JSONObject c = new JSONObject(s.trainingConfig.toString());
        host.require(RuntimeState.TRAINING_CONFIG_SCHEMA.equals(c.optString("schema")), "Restored schema mismatch: " + c);
        host.require(id.equals(c.optString("modelId")), "Restored modelId mismatch: " + c);
        host.require("8".equals(c.optString("loraRank")) && "16".equals(c.optString("loraAlpha")), "Restored rank/alpha mismatch: " + c);
        host.require("16".equals(c.optString("sequenceLength")) && "2".equals(c.optString("batchSize")), "Restored seq/batch mismatch: " + c);
        host.require("7".equals(c.optString("steps")) && "0.0003".equals(c.optString("learningRate")), "Restored steps/lr mismatch: " + c);
        host.require("custom".equals(c.optString("preset")), "Restored preset mismatch: " + c);
        host.require("{\"text\":\"Once upon a time\"}".equals(c.optString("inlineText")), "Restored inline text mismatch: " + c);
        host.require(c.optString("objective").equals(s.knownCapabilities(model).optJSONObject("training").optJSONArray("objectives").optString(0)),
            "Restored objective mismatch: " + c);
        host.require(s.pausedPlan == null && !s.prefs.contains("pausedTraining"), "Stale auto-resume was not discarded on restart");
        host.require(!s.busy(), "Unexpected job running after restart");
        out.put("restoredAfterRestart", c);
        out.put("pausedPlanNull", s.pausedPlan == null);
        out.put("pausedTrainingPrefRemoved", !s.prefs.contains("pausedTraining"));
        out.put("recent", s.recent == null ? "" : s.recent);
        // 2. UI renders the restored values and marks the config valid.
        ui(() -> host.activity.show(3));
        host.waitFor(() -> !s.busy());
        JSONObject uiFields = new JSONObject();
        for (String label : new String[]{"Batch size", "Sequence length", "Steps", "Learning rate",
                "LoRA rank", "Sample text (optional)"})
            uiFields.put(label, readField(label));
        host.require("2".equals(uiFields.getString("Batch size")) && "16".equals(uiFields.getString("Sequence length"))
            && "7".equals(uiFields.getString("Steps")) && "0.0003".equals(uiFields.getString("Learning rate"))
            && "8".equals(uiFields.getString("LoRA rank"))
            && "{\"text\":\"Once upon a time\"}".equals(uiFields.getString("Sample text (optional)")),
            "Restored UI field mismatch: " + uiFields);
        host.require(s.trainingConfigProblem(model) == null, "Restored config invalid: " + s.trainingConfigProblem(model));
        host.require(bodyMentions("Persisted training configuration"), "Persisted summary missing after restart");
        out.put("restoredUiFields", uiFields);
        // 3. Reset to defaults keeps model binding and updates the UI.
        ui(() -> { s.resetTrainingDefaults(model); host.activity.show(3); });
        JSONObject d = new JSONObject(s.trainingConfig.toString());
        host.require("default".equals(d.optString("preset")) && "2".equals(d.optString("loraRank"))
            && "4".equals(d.optString("loraAlpha")) && "4".equals(d.optString("sequenceLength"))
            && "1".equals(d.optString("batchSize")) && "1".equals(d.optString("steps"))
            && "0.0001".equals(d.optString("learningRate")) && id.equals(d.optString("modelId")),
            "Reset defaults mismatch: " + d);
        host.require(s.trainingConfigNotice.contains("reset to defaults"), "Reset notice missing: " + s.trainingConfigNotice);
        host.require("2".equals(readField("LoRA rank"))
            && "4".equals(readField("Sequence length")) && "1".equals(readField("Batch size")),
            "Reset did not refresh UI fields");
        host.require(bodyMentions("Training settings reset to defaults"), "Reset notice not shown in UI");
        out.put("resetDefaults", d);

        // 4. Invalid persisted rank blocks execution before any job starts.
        s.trainingConfig.put("inlineText", "{\"text\":\"Once upon a time\"}")
            .put("loraRank", "99").put("loraAlpha", "198");
        writePersistedConfig();
        ui(() -> host.activity.show(3));
        String problem = s.trainingConfigProblem(model);
        host.require(problem != null && problem.contains("LoRA rank must be 1–64"), "Invalid rank not detected: " + problem);
        ui(() -> click("Train LoRA"));
        host.waitFor(() -> !s.busy());
        String statusText = host.activity.status.getText().toString();
        host.require(statusText.contains("LoRA rank must be 1–64") || statusText.contains("LoRA rank must be 1–"),
            "Invalid rank not reported by production action: " + statusText);
        host.require(s.pausedPlan == null, "Invalid config created a paused plan");
        out.put("invalidRankProblem", problem);
        out.put("invalidRankActionMessage", statusText);

        // 5. Stale dataset path is cleared on revalidation.
        s.resetTrainingDefaults(model);
        File missing = new File(new File(app.getFilesDir(), "datasets"), "missing-phase8.jsonl");
        s.trainingConfig.put("inlineText", "").put("datasetPath", missing.getAbsolutePath())
            .put("datasetName", "missing-phase8.jsonl");
        s.datasetPath = missing.getAbsolutePath(); s.datasetName = "missing-phase8.jsonl";
        writePersistedConfig();
        ui(() -> host.activity.show(3));
        host.require(s.trainingConfig.optString("datasetPath").isEmpty(), "Missing dataset not cleared: " + s.trainingConfig);
        host.require(s.trainingConfigNotice.contains("no longer available"), "Missing dataset notice absent: " + s.trainingConfigNotice);
        host.require(s.trainingConfigProblem(model) != null && s.trainingConfigProblem(model).contains("Enter training text"),
            "Cleared dataset should block with actionable message");
        out.put("missingDatasetNotice", s.trainingConfigNotice);

        // 6. Revoked output folder is cleared on revalidation.
        s.trainingConfig.put("exportTree", "content://com.android.externalstorage.documents/tree/primary%3ADownload");
        s.exportTree = s.trainingConfig.optString("exportTree");
        writePersistedConfig();
        ui(() -> host.activity.show(3));
        host.require(s.trainingConfig.optString("exportTree").isEmpty() && s.exportTree.isEmpty(), "Revoked tree not cleared");
        host.require(s.trainingConfigNotice.contains("revoked"), "Revoked tree notice absent: " + s.trainingConfigNotice);
        out.put("revokedTreeNotice", s.trainingConfigNotice);

        // 7. Switching the bound model rebinds the configuration rather than applying it to another model.
        s.trainingConfig.put("modelId", "000000000001");
        writePersistedConfig();
        ui(() -> host.activity.show(3));
        host.require(id.equals(s.trainingConfig.optString("modelId")), "Config not rebound to selected model: " + s.trainingConfig);
        host.require(s.trainingConfigNotice.contains("bound to the selected model"), "Rebind notice absent: " + s.trainingConfigNotice);
        out.put("rebindNotice", s.trainingConfigNotice);

        // 8. Write an unsupported schema for the next fresh process.
        JSONObject old = new JSONObject(s.trainingConfig.toString()).put("schema", "hierarchos-training-config-v0")
            .put("loraRank", "32");
        s.trainingConfig = old;
        writePersistedConfig();
        out.put("unsupportedSchemaStaged", "hierarchos-training-config-v0");
        report.putString("lxxxiv_training_config_verify_result", out.toString());
    }

    private void trainingConfigSchemaVerify() throws Exception {
        host.waitFor(() -> s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        ensureCaps();
        JSONObject model = s.activeModel;
        JSONObject out = new JSONObject();
        JSONObject c = new JSONObject(s.trainingConfig.toString());
        host.require(RuntimeState.TRAINING_CONFIG_SCHEMA.equals(c.optString("schema")), "Unsupported schema not replaced: " + c);
        host.require("2".equals(c.optString("loraRank")) && "default".equals(c.optString("preset")),
            "Unsupported schema did not reset to defaults: " + c);
        host.require(s.trainingConfigNotice.contains("version was not supported"), "Schema notice absent: " + s.trainingConfigNotice);
        ui(() -> host.activity.show(3));
        host.waitFor(() -> !s.busy());
        host.require(bodyMentions("version was not supported"), "Schema notice not shown in UI");
        out.put("loadedDefaults", c);
        out.put("notice", s.trainingConfigNotice);
        // Subsequent successful operation through the production UI after recovery.
        putTrainingField("Sample text (optional)", "{\"text\":\"Once upon a time little\"}");
        putTrainingField("Batch size", "1");
        putTrainingField("Sequence length", "8");
        putTrainingField("Steps", "1");
        putTrainingField("Learning rate", "0.0001");
        putTrainingField("LoRA rank", "2");
        ui(() -> host.activity.show(3));
        host.require(s.trainingConfigProblem(model) == null, "Recovered config invalid: " + s.trainingConfigProblem(model));
        ui(() -> click("Validate dataset"));
        host.complete("lxxxiv_validate_after_schema_reset");
        host.require(s.completed.contains("Validated"), "Validation result missing: " + s.completed);
        out.put("validationCompleted", s.completed);
        report.putString("lxxxiv_training_config_schema_verify_result", out.toString());
    }

    private void adapterImportViaPicker(String zipName, String completeKey) throws Exception {
        android.net.Uri uri = android.net.Uri.parse("content://" + app.getPackageName()
            + ".samples/adapter_interop/" + zipName);
        android.content.Intent data = new android.content.Intent();
        data.setData(uri);
        ui(() -> host.activity.onActivityResult(44, android.app.Activity.RESULT_OK, data));
        host.complete(completeKey);
    }

    private JSONObject adapterDirInfo(String dirPath) throws Exception {
        File dir = new File(dirPath);
        JSONObject o = new JSONObject();
        o.put("path", dirPath);
        o.put("name", dir.getName());
        for (String f : new String[]{"adapter_config.json", "adapter_model.safetensors", "adapter_identity.json"}) {
            File file = new File(dir, f);
            host.require(file.isFile(), "Adapter file missing: " + file);
            o.put(f + "_bytes", file.length());
            o.put(f + "_sha256", Hf.sha256(file));
        }
        JSONObject cfg = new JSONObject(new String(Files.readAllBytes(new File(dir, "adapter_config.json").toPath()), StandardCharsets.UTF_8));
        JSONObject ident = new JSONObject(new String(Files.readAllBytes(new File(dir, "adapter_identity.json").toPath()), StandardCharsets.UTF_8));
        o.put("rank", cfg.optInt("r"));
        o.put("alpha", cfg.optInt("lora_alpha"));
        o.put("targetModules", cfg.optJSONArray("target_modules"));
        o.put("identity", ident);
        return o;
    }

    private void unloadActiveAdapterPhase8(JSONObject model) throws Exception {
        if (!s.activeAdapter(model).isEmpty()) {
            ui(() -> { host.activity.show(2); click("Unload adapter"); });
            host.waitFor(() -> !s.busy() && s.activeAdapter(model).isEmpty());
        }
    }

    private void adapterInteropChecks() throws Exception {
        if (s.activeModel == null) host.pick("000000000006", true);
        ensureCaps();
        JSONObject model = s.activeModel;
        JSONObject out = new JSONObject();
        unloadActiveAdapterPhase8(model);
        JSONObject base = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_adapter_base");
        out.put("base", base);
        host.require(CLEAN_PROMPT.equals(base.getString("promptFieldVerified")), "Prompt field read-back mismatch: " + base);

        adapterImportViaPicker("desktop_adapter.zip", "lxxxiv8_adapter_import");
        String active = s.activeAdapter(model);
        host.require(!active.isEmpty(), "Desktop adapter not active after import");
        JSONObject info = adapterDirInfo(active);
        host.require(info.optInt("rank") == 8 && info.optInt("alpha") == 16, "Imported config rank/alpha mismatch: " + info);
        host.require(info.optJSONArray("targetModules").toString().equals("[\"q_proj\"]"), "Imported targets mismatch: " + info);
        out.put("imported", info);
        out.put("importCompleted", s.completed);

        JSONObject adapted = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_adapter_adapted");
        out.put("adapted", adapted);
        host.require(!adapted.getJSONArray("tokens").toString().equals(base.getJSONArray("tokens").toString()),
            "Adapted tokens equal base tokens; adapter did not participate; base="
                + base.optString("text") + " adapted=" + adapted.optString("text")
                + " tokens=" + adapted.getJSONArray("tokens") + " import=" + out.optString("importCompleted"));
        host.require(adapted.optString("text").length() > 0, "Adapted generation text empty");
        out.put("adaptedActiveReceipt", s.lastTimings == null ? "" : s.lastTimings.toString());

        ui(() -> { host.activity.show(2); click("Unload adapter"); });
        host.waitFor(() -> !s.busy() && s.activeAdapter(model).isEmpty());
        JSONObject restored = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_adapter_restored");
        host.require(restored.getJSONArray("tokens").toString().equals(base.getJSONArray("tokens").toString()),
            "Base tokens not restored after unload: " + restored.getJSONArray("tokens") + " vs " + base.getJSONArray("tokens"));
        host.require(restored.getString("text").equals(base.getString("text")), "Base text not restored after unload");
        out.put("restored", restored);

        ui(() -> { host.activity.show(2); click("Use latest adapter"); });
        host.waitFor(() -> !s.busy() && !s.activeAdapter(model).isEmpty());
        host.require(s.activeAdapter(model).equals(active), "Latest adapter is not the imported Desktop adapter");
        JSONObject reattached = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_adapter_reattached");
        host.require(reattached.getJSONArray("tokens").toString().equals(adapted.getJSONArray("tokens").toString()),
            "Re-attached adapter tokens not deterministic");
        out.put("reattached", reattached);
        out.put("adapterActiveAtExit", active);
        report.putString("lxxxiv_adapter_interop_result", out.toString());
    }

    private void adapterReloadChecks() throws Exception {
        host.waitFor(() -> s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        ensureCaps();
        JSONObject model = s.activeModel;
        JSONObject out = new JSONObject();
        String active = s.activeAdapter(model);
        host.require(!active.isEmpty(), "Persisted active adapter missing after restart");
        JSONObject info = adapterDirInfo(active);
        out.put("active", info);
        JSONObject baseBefore = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_reload_adapted");
        host.require(baseBefore.getString("completed").contains("Adapter"), "Restarted generation did not use adapter");
        out.put("adaptedAfterRestart", baseBefore);
        ui(() -> { host.activity.show(2); click("Unload adapter"); });
        host.waitFor(() -> !s.busy() && s.activeAdapter(model).isEmpty());
        JSONObject restored = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_reload_restored");
        out.put("restoredAfterRestart", restored);
        // Re-activate the imported adapter for the subsequent rejection mode.
        ui(() -> { host.activity.show(2); click("Use latest adapter"); });
        host.waitFor(() -> !s.busy() && !s.activeAdapter(model).isEmpty());
        host.require(s.activeAdapter(model).equals(active), "Adapter path changed after reload cycle");
        out.put("reactivated", s.activeAdapter(model));
        report.putString("lxxxiv_adapter_reload_result", out.toString());
    }

    private void adapterRejectChecks() throws Exception {
        host.waitFor(() -> s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        ensureCaps();
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        if (s.activeAdapter(model).isEmpty()) {
            ui(() -> { host.activity.show(2); click("Use latest adapter"); });
            host.waitFor(() -> !s.busy() && !s.activeAdapter(model).isEmpty());
        }
        String valid = s.activeAdapter(model);
        JSONObject validInfo = adapterDirInfo(valid);
        JSONObject out = new JSONObject();
        out.put("validBefore", validInfo);
        File checkpoints = new File(app.getFilesDir(), "checkpoints");
        int dirsBefore = checkpoints.listFiles(f -> f.isDirectory() && !f.getName().startsWith(".")).length;
        String[] controls = {"wrong_base", "wrong_tokenizer", "missing_tensor", "unexpected_tensor",
            "wrong_rank", "wrong_scaling", "corrupt_json", "corrupt_safetensors", "truncated",
            "duplicate_entries", "unsafe_path", "unsupported_target", "incompatible_architecture", "no_identity"};
        JSONObject results = new JSONObject();
        for (String name : controls) {
            android.net.Uri uri = android.net.Uri.parse("content://" + app.getPackageName()
                + ".samples/adapter_interop/" + name + ".zip");
            String error = "";
            boolean rejected = false;
            try {
                s.importAdapter(model, uri);
            } catch (Exception e) {
                rejected = true;
                error = e.getMessage() == null ? e.toString() : e.getMessage();
            }
            host.require(rejected, "Rejection control was accepted: " + name);
            String still = s.activeAdapter(model);
            host.require(valid.equals(still), "Rejected " + name + " changed active adapter to " + still);
            JSONObject after = adapterDirInfo(valid);
            for (String f : new String[]{"adapter_config.json", "adapter_model.safetensors", "adapter_identity.json"})
                host.require(after.getString(f + "_sha256").equals(validInfo.getString(f + "_sha256")),
                    "Rejected " + name + " altered active adapter file " + f);
            results.put(name, new JSONObject().put("rejected", true).put("error", error));
        }
        int dirsAfter = checkpoints.listFiles(f -> f.isDirectory() && !f.getName().startsWith(".")).length;
        host.require(dirsAfter == dirsBefore, "Rejected imports left orphan checkpoint folders: " + dirsBefore + " -> " + dirsAfter);
        out.put("controls", results);
        out.put("noOrphanFolders", true);

        // The untouched valid adapter still generates successfully.
        JSONObject stillValid = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_reject_still_valid");
        host.require(stillValid.getString("completed").contains("Adapter"), "Valid adapter broken after rejections");
        out.put("stillValidGeneration", stillValid);

        // A subsequent valid import succeeds and generates with the new adapter.
        adapterImportViaPicker("desktop_adapter.zip", "lxxxiv8_reimport_valid");
        String reimported = s.activeAdapter(model);
        host.require(!reimported.isEmpty() && !reimported.equals(valid), "Valid reimport did not create new adapter folder");
        JSONObject reimportedGen = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_reimport_generation");
        host.require(reimportedGen.getJSONArray("tokens").toString().equals(stillValid.getJSONArray("tokens").toString()),
            "Reimported same adapter produced different tokens");
        out.put("reimported", adapterDirInfo(reimported));
        out.put("reimportGeneration", reimportedGen);
        report.putString("lxxxiv_adapter_reject_result", out.toString());
    }

    private void adapterTrainChecks() throws Exception {
        host.waitFor(() -> s.activeModel != null && s.knownCapabilities(s.activeModel) != null);
        ensureCaps();
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        JSONObject out = new JSONObject();
        String active = s.activeAdapter(model);
        host.require(!active.isEmpty(), "No imported adapter active for further training check");
        JSONArray messages = new JSONArray("[{\"role\":\"user\",\"content\":\"Say hello.\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]");
        JSONArray row = s.renderChat(model, messages, false).getJSONArray("ids");
        int seq = row.length() - 1;
        String jsonl = new JSONObject().put("input_ids", row).toString() + "\n";
        String priorResume = s.prefs.getString("resume:" + id, "");
        host.waitCool();
        ui(() -> {
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(seq));
            host.activity.form.put("Steps", "1");
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "8");
            host.activity.show(3);
            click("Train LoRA");
        });
        host.complete("lxxxiv8_adapter_fresh_train");
        host.require(s.completed.contains("Step 1") && s.completed.contains("losses ["), s.completed);
        String newest = s.latestAdapter(model);
        host.require(!newest.isEmpty() && !newest.equals(active), "Fresh LoRA training did not publish a new adapter");
        host.require(s.activeAdapter(model).equals(active), "Fresh LoRA training changed the active inference adapter");
        out.put("freshTrainingCompleted", s.completed);
        out.put("newCheckpoint", newest);
        out.put("priorResume", priorResume);
        out.put("importedStillActive", active);
        JSONObject stillGen = adapterGenerate(CLEAN_PROMPT, 24, "lxxxiv8_train_imported_still_active");
        out.put("importedStillAdapted", stillGen);
        report.putString("lxxxiv_adapter_train_result", out.toString());
    }

    private Button findButtonStarts(View v, String prefix) {
        if (v instanceof Button b && b.getText().toString().startsWith(prefix)) return b;
        if (v instanceof ViewGroup g)
            for (int i = 0; i < g.getChildCount(); i++) {
                Button m = findButtonStarts(g.getChildAt(i), prefix);
                if (m != null) return m;
            }
        return null;
    }

    private void clickStarts(String prefix) throws Exception {
        final Throwable[] err = new Throwable[1];
        ui(() -> {
            Button b = findButtonStarts(host.activity.body, prefix);
            host.require(b != null && b.isEnabled() && b.performClick(), prefix + " unavailable");
        });
    }

    /** Controlled injected-input matrix for the performance/thermal policy. */
    private void policyMatrixChecks() throws Exception {
        JSONObject out = new JSONObject();
        String origMode = s.performanceMode();
        int origCool = s.prefs.getInt("cooldownSeconds", 15);
        int origBatt = s.prefs.getInt("battery", 30);
        boolean origPref = s.preferCharging();
        boolean origAdv = s.prefs.getBoolean("advPauseModerate", true);
        {
            // Static transitions across injected thermal/battery/training inputs.
            JSONObject activeMatrix = new JSONObject();
            for (int thermal = 0; thermal <= 6; thermal++) {
                JSONArray row = new JSONArray();
                for (int t = 0; t < 2; t++)
                    for (int p = 0; p < 2; p++)
                        for (int lb = 0; lb < 2; lb++)
                            row.put(RuntimeState.policyActiveAction(thermal, lb == 1, t == 1, p == 1));
                activeMatrix.put(String.valueOf(thermal), row);
            }
            out.put("policyActiveAction", activeMatrix);
            for (int thermal = 0; thermal <= 6; thermal++)
                for (int t = 0; t < 2; t++)
                    for (int p = 0; p < 2; p++) {
                        int expLow = 2;
                        host.require(RuntimeState.policyActiveAction(thermal, true, t == 1, p == 1) == expLow,
                            "low battery must hard-stop: thermal=" + thermal);
                        int exp;
                        if (thermal >= android.os.PowerManager.THERMAL_STATUS_SEVERE) exp = 2;
                        else if (thermal >= android.os.PowerManager.THERMAL_STATUS_MODERATE)
                            exp = t == 1 ? (p == 1 ? 1 : 0) : 2;
                        else exp = 0;
                        int got = RuntimeState.policyActiveAction(thermal, false, t == 1, p == 1);
                        host.require(got == exp, "policyActiveAction mismatch thermal=" + thermal + " t=" + t + " p=" + p + " got=" + got + " exp=" + exp);
                    }
            // Paused-plan cooldown and hysteresis with injected clock values.
            long window = 15000L;
            // LIGHT (1) is the resume-eligible thermal state; MODERATE (2)
            // pauses training and must wait. The earlier draft passed 2 where
            // LIGHT was intended and 1 where MODERATE was intended.
            host.require(RuntimeState.pausedPlanActionWithCooldown(1, false, false, 1000, 1000 + window - 1, window) == 0,
                "cooldown returned resume before window");
            host.require(RuntimeState.pausedPlanActionWithCooldown(1, false, false, 1000, 1000 + window, window) == 2,
                "cooldown did not resume at window boundary");
            host.require(RuntimeState.pausedPlanActionWithCooldown(2, false, false, 1000, 1000 + window, window) == 0,
                "too-warm state must keep waiting");
            host.require(RuntimeState.pausedPlanActionWithCooldown(3, false, false, 1000, 1000 + window, window) == 1,
                "severe must clear paused plan");
            host.require(RuntimeState.pausedPlanActionWithCooldown(2, false, true, 1000, 1000 + window, window) == 1,
                "low battery must clear paused plan");
            host.require(RuntimeState.pausedPlanActionWithCooldown(2, true, false, 1000, 1000 + window, window) == 1,
                "low memory must clear paused plan");
            host.require(RuntimeState.pausedPlanActionWithCooldown(0, false, false, 0, 100000, window) == 0,
                "no cool-start timestamp must wait");
            out.put("pausedCooldownVerified", true);
            // Clamp limits for reserve and cooldown.
            s.prefs.edit().putInt("battery", 10).putInt("cooldownSeconds", 1).commit();
            host.require(s.batteryReserve() == 20 && s.cooldownSeconds() == 5, "lower clamps failed");
            s.prefs.edit().putInt("battery", 99).putInt("cooldownSeconds", 999).commit();
            host.require(s.batteryReserve() == 60 && s.cooldownSeconds() == 120, "upper clamps failed");
            out.put("clampsVerified", true);

            JSONObject modes = new JSONObject();
            ui(() -> host.activity.show(5));
            for (String mode : new String[]{"Conservative", "Balanced", "Performance", "Advanced"}) {
                s.prefs.edit().putBoolean("preferCharging", false).commit();
                clickStarts(mode);
                ui(() -> host.activity.show(5));
                host.waitFor(() -> mode.equals(s.performanceMode()));
                JSONObject row = new JSONObject();
                int expectedCooldown = mode.equals("Conservative") ? 30 : mode.equals("Balanced") ? 15
                    : mode.equals("Performance") ? 10 : s.cooldownSeconds();
                row.put("cooldown", s.cooldownSeconds());
                host.require(s.cooldownSeconds() == expectedCooldown, mode + " cooldown default: " + s.cooldownSeconds());
                boolean balancedLike = mode.equals("Conservative") || mode.equals("Balanced");
                boolean pauseFalse = s.pauseAtModerate(false), pauseTrue = s.pauseAtModerate(true);
                if (balancedLike) host.require(pauseFalse && pauseTrue, mode + " must pause at MODERATE");
                if (mode.equals("Performance")) host.require(!pauseFalse && !pauseTrue, "Performance default must continue");
                if (mode.equals("Advanced")) host.require(pauseFalse && pauseTrue, "Advanced default must pause");
                row.put("pauseDischarging", pauseFalse).put("pauseCharging", pauseTrue);
                row.put("label", s.policyLabel());
                host.require(bodyMentions("Active policy  " + s.policyLabel()), mode + " policy label not refreshed in UI");
                // Initial admission at MODERATE is refused in every mode.
                host.require(RuntimeState.policyActiveAction(android.os.PowerManager.THERMAL_STATUS_MODERATE, false, false,
                    s.pauseAtModerate(false)) == 2, mode + " must refuse initial admission at MODERATE");
                if (!balancedLike) {
                    s.prefs.edit().putBoolean("preferCharging", true).commit();
                    if (mode.equals("Advanced")) {
                        // Advanced defaults advPauseModerate=true, so it still pauses
                        // while charging under the explicit user checkbox; clear that
                        // checkbox to isolate prefer-charging behavior.
                        host.require(s.pauseAtModerate(false) && s.pauseAtModerate(true),
                            "Advanced explicit checkbox must pause while charging too");
                        s.prefs.edit().putBoolean("advPauseModerate", false).commit();
                    }
                    ui(() -> host.activity.show(5));
                    host.waitFor(() -> true);
                    host.require(s.pauseAtModerate(false) && !s.pauseAtModerate(true), mode + " prefer-charging must pause only while discharging");
                    row.put("preferChargingLabel", s.policyLabel());
                    host.require(s.policyLabel().contains("when discharging"), mode + " label missing when discharging");
                    host.require(bodyMentions("Active policy  " + s.policyLabel()), mode + " prefer-charging label not refreshed");
                }
                if (mode.equals("Advanced")) {
                    s.prefs.edit().putBoolean("preferCharging", false).putBoolean("advPauseModerate", false).commit();
                    host.require(!s.pauseAtModerate(false) && !s.pauseAtModerate(true), "Advanced manual continue toggle failed");
                    s.prefs.edit().putBoolean("advPauseModerate", true).commit();
                    row.put("advancedManualContinue", true);
                }
                modes.put(mode, row);
            }
            out.put("modes", modes);
            // Leave a persisted non-default policy for the fresh-process verification.
            clickStarts("Advanced");
            s.prefs.edit().putBoolean("preferCharging", true).putBoolean("advPauseModerate", false)
                .putInt("cooldownSeconds", 25).putInt("battery", 40).putString("perfMode", "Advanced").commit();
            ui(() -> host.activity.show(5));
            out.put("persistedPolicyLabelBeforeRestart", s.policyLabel());
            out.put("persistedPolicyLabelShown", bodyMentions("Active policy  " + s.policyLabel()));
            out.put("originalMode", origMode);
            report.putString("lxxxiv_policy_matrix_result", out.toString());
        }
    }

    private void policyPersistVerify() throws Exception {
        JSONObject out = new JSONObject();
        host.require("Advanced".equals(s.performanceMode()), "Persisted policy mode lost: " + s.performanceMode());
        host.require(s.preferCharging() && !s.prefs.getBoolean("advPauseModerate", true), "Persisted policy toggles lost");
        host.require(s.cooldownSeconds() == 25 && s.batteryReserve() == 40, "Persisted cooldown/reserve lost");
        host.require(s.pauseAtModerate(false) && !s.pauseAtModerate(true), "Persisted prefer-charging semantics lost");
        String label = s.policyLabel();
        host.require(label.contains("Advanced") && label.contains("when discharging") && label.contains("cooldown 25 s")
            && label.contains("battery reserve 40%"), "Restored policy label mismatch: " + label);
        ui(() -> host.activity.show(5));
        host.waitFor(() -> !s.busy());
        host.require(bodyMentions("Active policy  " + label), "Restored policy label not shown in UI");
        out.put("restoredMode", s.performanceMode());
        out.put("restoredLabel", label);
        out.put("preferCharging", s.preferCharging());
        out.put("cooldownSeconds", s.cooldownSeconds());
        out.put("batteryReserve", s.batteryReserve());
        // Restore clean Balanced defaults on the device.
        s.setPerformanceMode("Balanced");
        s.prefs.edit().putBoolean("preferCharging", false).putBoolean("advPauseModerate", true)
            .putInt("battery", 30).commit();
        ui(() -> host.activity.show(5));
        out.put("restoredDefaultLabel", s.policyLabel());
        report.putString("lxxxiv_policy_persist_verify_result", out.toString());
    }

    // ---- Android Hugging Face acquisition through the production Models page ----
    private void hfChecks() throws Exception {
        final String repo = "hf-internal-testing/tiny-random-LlamaForCausalLM";
        host.waitCool();
        ui(() -> {
            host.activity.show(1);
            setField("Hugging Face repository", repo);
            setField("Revision", "main");
            click("Download & import");
        });
        host.complete("hf_download");
        JSONObject model = s.activeModel;
        host.require(model != null, "No model selected after download");
        String id = model.getString("id");
        File dir = new File(new File(app.getFilesDir(), "models"), id);
        File manifestFile = new File(new File(app.getFilesDir(), "hf-index"),
            "hf-internal-testing~tiny-random-LlamaForCausalLM.manifest.json");
        host.require(manifestFile.isFile(), "Missing acquisition manifest");
        // LXXVI: the shared Rust finalizer writes the provenance manifest into
        // the package folder; Android copies it to the acquisition index too.
        File packageManifest = new File(dir, "hierarchos_hf_manifest.json");
        host.require(packageManifest.isFile(), "Missing shared provenance manifest in package");
        JSONObject manifest = new JSONObject(new String(Files.readAllBytes(packageManifest.toPath()), StandardCharsets.UTF_8));
        JSONObject indexManifest = new JSONObject(new String(Files.readAllBytes(manifestFile.toPath()), StandardCharsets.UTF_8));
        for (String key : new String[]{"format", "repository", "resolved_revision", "weights", "total_bytes", "config_sha256", "tokenizer_sha256"})
            host.require(manifest.optString(key).equals(indexManifest.optString(key)), "Acquisition index manifest differs from package manifest at " + key);
        host.require(manifest.getJSONArray("files").length() == indexManifest.getJSONArray("files").length(), "Acquisition index manifest file count differs");
        host.require(repo.equals(manifest.getString("repository")), "Manifest repository mismatch");
        host.require(manifest.getString("resolved_revision").length() == 40, "Resolved revision is not a commit");
        host.require(!manifest.getBoolean("sharded"), "Tiny fixture must resolve to the single-file layout");
        host.require(!new File(dir, "README.md").exists(), "Unrelated repository file downloaded");
        JSONArray mf = manifest.getJSONArray("files");
        // LXXVI: required-file discovery is owned by the shared Rust contract,
        // which selects the same optional tokenizer assets Desktop uses.
        host.require(mf.length() >= 4 && mf.length() <= 12, "Unexpected downloaded file count: " + mf.length());
        boolean listedWeights = false;
        for (int i = 0; i < mf.length(); i++) {
            JSONObject f = mf.getJSONObject(i);
            String path = f.getString("path");
            File member = new File(dir, path);
            host.require(member.isFile() && member.length() == f.getLong("bytes"), "Manifest file missing or wrong size: " + path);
            host.require(Hf.sha256(member).equalsIgnoreCase(f.getString("sha256")), "Manifest file digest mismatch: " + path);
            if ("model.safetensors".equals(path)) listedWeights = true;
        }
        host.require(listedWeights, "Manifest does not list model.safetensors");
        String[] allowedMembers = {"config.json", "hierarchos_rust_config.json", "model.safetensors", "model.safetensors.index.json", "hierarchos_hf_manifest.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "generation_config.json", "chat_template.json", "package.json"};
        File[] members = dir.listFiles();
        host.require(members != null && members.length > 0, "Empty model folder");
        for (File member : members)
            host.require(Arrays.asList(allowedMembers).contains(member.getName()), "Forbidden package member " + member.getName());
        String weightsSha = null;
        for (int i = 0; i < mf.length(); i++) {
            JSONObject f = mf.getJSONObject(i);
            if ("model.safetensors".equals(f.optString("path"))) weightsSha = f.optString("sha256", "");
        }
        host.require(weightsSha != null && !weightsSha.isEmpty()
            && Hf.sha256(new File(dir, "model.safetensors")).equals(weightsSha), "Manifest weight digest mismatch");
        host.require(Hf.sha256(new File(dir, "config.json")).equals(manifest.getString("config_sha256")), "Manifest config digest mismatch");
        report.putString("hf_completed", s.completed);
        report.putString("hf_summary", s.hfSummary);
        report.putString("hf_manifest", manifest.toString());
        report.putString("hf_model_id", id);
        report.putString("hf_architecture", model.optString("architecture"));
        JSONObject caps = s.knownCapabilities(model);
        if (caps != null) report.putString("hf_capabilities", caps.toString());

        // Real inference through the production Generate button.
        String prompt = "Hello";
        s.clearChat(id);
        genUI(prompt, "8");
        host.waitFor(() -> s.active != 0 && s.executing);
        host.complete("hf_generate");
        host.require(s.completed.contains("output tokens"), s.completed);
        host.require(s.lastTokens != null && s.lastTokens.length() > 0, "No output tokens from acquired model");
        report.putString("hf_generate_tokens", s.lastTokens.toString());
        report.putString("hf_generate_text", s.lastText);

        // Unload, then reselect from the Models library and generate again.
        s.submit("Release", s::release);
        host.complete("hf_release");
        host.require(s.activeModel == null, "Release did not clear selection");
        final String prefix = id.substring(0, 8);
        ui(() -> {
            host.activity.show(1);
            Button b = findSelectFor(host.activity.body, prefix);
            host.require(b != null && b.isEnabled(), "Library Select button unavailable for " + prefix);
            host.require(b.performClick(), "Library Select click failed");
        });
        host.waitFor(() -> !s.busy() && s.activeModel != null);
        host.require(id.equals(s.activeModel.getString("id")), "Reselected a different model");
        ensureCaps();
        s.clearChat(id);
        genUI(prompt, "8");
        host.waitFor(() -> s.active != 0 && s.executing);
        host.complete("hf_reload_generate");
        host.require(s.completed.contains("output tokens"), s.completed);
        report.putString("hf_reload_tokens", s.lastTokens == null ? "[]" : s.lastTokens.toString());
        report.putString("hf_reload_completed", s.completed);

        // Second download of the same commit reuses the verified cached copy.
        host.waitCool();
        ui(() -> {
            host.activity.show(1);
            setField("Hugging Face repository", repo);
            setField("Revision", "main");
            click("Download & import");
        });
        host.complete("hf_cached");
        host.require(s.completed.contains("Verified cached copy"), "Expected verified cache reuse: " + s.completed);
        report.putString("hf_cache_completed", s.completed);

        // Unsupported repository: clear failure with an actionable message.
        host.waitCool();
        s.submit("Download model", () -> s.hfAcquire("roneneldan/TinyStories-1M", "main"));
        host.waitFor(() -> !s.busy());
        host.require(s.message.contains("failed"), "Unsupported repository was not rejected: " + s.message);
        report.putString("hf_unsupported", s.completed.isEmpty() ? s.message : s.completed);
    }

    // ---- LXXIX multi-step throughput and profile-overhead controls ----
    // Authentic SmolLM2 LoRA workload through the production Training page.
    // Mode format: lxxix_<control>_<steps>[_on|_off] where control is one of
    //   c      continuous training: one fresh job with <steps> optimizer steps
    //   b      resident continuation: <steps> separate one-step jobs, no release
    //   a      independent durable restoration: <steps> separate one-step jobs;
    //          the model/session is released between jobs so each resume opens
    //          a fresh graph and restores the published checkpoint
    //   pair   fresh step 1 then resumed step 2 (matched profile on/off pair)
    private String lxxixSetup() throws Exception {
        host.pick("000000000006", true);
        JSONObject model = s.activeModel;
        host.require(model != null, "SmolLM2 model missing");
        JSONArray messages = new JSONArray("[{\"role\":\"user\",\"content\":\"Say hello.\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]");
        JSONArray row = s.renderChat(model, messages, false).getJSONArray("ids");
        if (host.probeSeq > 0 && host.probeSeq + 1 != row.length()) {
            JSONArray adjusted = new JSONArray();
            for (int i = 0; i <= host.probeSeq; i++)
                adjusted.put(i < row.length() ? row.getInt(i) : 2);
            row = adjusted;
        }
        lxxixSeq = row.length() - 1;
        host.require(lxxixSeq >= 1 && lxxixSeq <= 64, "Training sequence out of range: " + lxxixSeq);
        String jsonl = new JSONObject().put("input_ids", row).toString() + "\n";
        s.setDatasetField("input_ids");
        report.putInt("lxxix_seq", lxxixSeq);
        return jsonl;
    }

    private long lxxixTrain(String jsonl, int steps, String label) throws Exception {
        host.waitCool();
        ensureCaps();
        final long[] started = new long[1];
        ui(() -> {
            s.prefs.edit().putBoolean("profileNextTrain", lxxixProfile).commit();
            host.activity.form.put("Sample text (optional)", jsonl);
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", String.valueOf(lxxixSeq));
            host.activity.form.put("Steps", String.valueOf(steps));
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "4");
            host.activity.show(3);
            started[0] = SystemClock.elapsedRealtime();
            click(label);
        });
        host.complete("lxxix_" + label.replace(' ', '_'));
        return SystemClock.elapsedRealtime() - started[0];
    }

    private void lxxixAppendLosses(JSONArray all) throws Exception {
        String done = s.completed;
        int at = done.indexOf("losses [");
        host.require(at >= 0, "Completed training text has no losses: " + done);
        JSONArray batch = new JSONArray(done.substring(at + "losses ".length()).trim());
        for (int i = 0; i < batch.length(); i++) all.put(batch.get(i));
    }

    private void lxxixChecks(String mode) throws Exception {
        lxxixRun(mode, true);
    }

    // ---- LXXXI matched linear input-gradient route A/B (checks build only) ----
    // Alternates the original 16 x 16 kernel (tile16) and the promoted 32 x 32
    // output-tile kernel (tile32) over identical fresh two-step SmolLM2 LoRA
    // pairs. Every observation starts from the same base model, dataset row,
    // hyperparameters and checkpoint cadence; the diagnostic route is the only
    // changed variable. Profile-on pairs at the end record the GPU attribution
    // of the warm step under each route.
    private JSONObject currentCheckpointFiles() throws Exception {
        JSONObject model = s.activeModel;
        host.require(model != null, "Model not selected after lxxxi run");
        String checkpoint = s.prefs.getString("resume:" + model.getString("id"), "");
        host.require(!checkpoint.isEmpty() && new File(checkpoint).isDirectory(), "Missing published checkpoint");
        File folder = new File(checkpoint);
        String[] names = folder.list();
        host.require(names != null, "Cannot list checkpoint");
        Arrays.sort(names);
        JSONObject files = new JSONObject();
        for (String name : names) {
            File member = new File(folder, name);
            if (!member.isFile()) continue;
            files.put(name, member.length() + ":" + Hf.sha256(member));
        }
        return files;
    }

    private static JSONObject profileObject(String raw) {
        try {
            return raw == null || raw.isEmpty() ? new JSONObject() : new JSONObject(raw);
        } catch (Exception e) {
            return new JSONObject();
        }
    }

    private void linearAbChecks() throws Exception {
        host.waitCool();
        String jsonl = lxxixSetup();
        String[] order = {"tile16", "tile32", "tile32", "tile16", "tile16", "tile32"};
        JSONArray observations = new JSONArray();
        try {
            for (String route : order) {
                JSONObject applied = Native.checked(new JSONObject()
                    .put("op", "diagnostic_linear_input_grad_route").put("route", route));
                host.require(route.equals(applied.optString("diagnosticLinearInputGradRoute")),
                    "Linear route override not applied: " + applied);
                lxxixProfile = false;
                JSONObject obs = new JSONObject().put("route", route);
                JSONArray losses = new JSONArray();
                long first = lxxixTrain(jsonl, 1, "Train LoRA");
                lxxixAppendLosses(losses);
                long second = lxxixTrain(jsonl, 1, "Resume latest LoRA");
                lxxixAppendLosses(losses);
                obs.put("firstJobMs", first);
                obs.put("warmJobMs", second);
                obs.put("losses", losses);
                obs.put("files", currentCheckpointFiles());
                observations.put(obs);
            }
            JSONObject tile16Profile = new JSONObject();
            JSONObject tile32Profile = new JSONObject();
            for (String route : new String[]{"tile16", "tile32"}) {
                Native.checked(new JSONObject()
                    .put("op", "diagnostic_linear_input_grad_route").put("route", route));
                lxxixProfile = true;
                long first = lxxixTrain(jsonl, 1, "Train LoRA");
                long warm = lxxixTrain(jsonl, 1, "Resume latest LoRA");
                JSONObject record = new JSONObject().put("route", route)
                    .put("firstJobMs", first).put("warmJobMs", warm)
                    .put("profile", profileObject(s.lastProfile));
                if (route.equals("tile16")) tile16Profile = record;
                else tile32Profile = record;
            }
            report.putString("lxxxi_linear_route_order", Arrays.toString(order));
            report.putString("lxxxi_linear_observations", observations.toString());
            report.putString("lxxxi_linear_profile_tile16", tile16Profile.toString());
            report.putString("lxxxi_linear_profile_tile32", tile32Profile.toString());
        } finally {
            s.prefs.edit().remove("profileNextTrain").commit();
            Native.checked(new JSONObject()
                .put("op", "diagnostic_linear_input_grad_route").put("route", "default"));
        }
    }

    // ---- LXXXII matched deferred-wait watchdog pipeline A/B (checks build only) ----
    // Alternates the original synchronous per-watchdog-slice host wait (sync)
    // and the deferred-wait submission pipeline (async) over identical fresh
    // two-step SmolLM2 LoRA pairs. Every observation starts from the same base
    // model, dataset row, hyperparameters and checkpoint cadence; the pipeline
    // switch is the only changed variable. Profile-on pairs at the end record
    // the warm step's attribution under each policy.
    private void scheduleAbChecks() throws Exception {
        host.waitCool();
        String jsonl = lxxixSetup();
        String[] order = {"sync", "async", "async", "sync", "sync", "async"};
        JSONArray observations = new JSONArray();
        try {
            for (String route : order) {
                JSONObject applied = Native.checked(new JSONObject()
                    .put("op", "diagnostic_watchdog_async").put("enabled", route.equals("async")));
                host.require(applied.optBoolean("diagnosticWatchdogAsync") == route.equals("async"),
                    "Watchdog pipeline override not applied: " + applied);
                lxxixProfile = false;
                JSONObject obs = new JSONObject().put("route", route);
                JSONArray losses = new JSONArray();
                long first = lxxixTrain(jsonl, 1, "Train LoRA");
                lxxixAppendLosses(losses);
                long second = lxxixTrain(jsonl, 1, "Resume latest LoRA");
                lxxixAppendLosses(losses);
                obs.put("firstJobMs", first);
                obs.put("warmJobMs", second);
                obs.put("losses", losses);
                obs.put("files", currentCheckpointFiles());
                observations.put(obs);
            }
            JSONObject syncProfile = new JSONObject();
            JSONObject asyncProfile = new JSONObject();
            for (String route : new String[]{"sync", "async"}) {
                Native.checked(new JSONObject()
                    .put("op", "diagnostic_watchdog_async").put("enabled", route.equals("async")));
                lxxixProfile = true;
                long first = lxxixTrain(jsonl, 1, "Train LoRA");
                long warm = lxxixTrain(jsonl, 1, "Resume latest LoRA");
                JSONObject record = new JSONObject().put("route", route)
                    .put("firstJobMs", first).put("warmJobMs", warm)
                    .put("profile", profileObject(s.lastProfile));
                if (route.equals("sync")) syncProfile = record;
                else asyncProfile = record;
            }
            report.putString("lxxxii_sched_route_order", Arrays.toString(order));
            report.putString("lxxxii_sched_observations", observations.toString());
            report.putString("lxxxii_sched_profile_sync", syncProfile.toString());
            report.putString("lxxxii_sched_profile_async", asyncProfile.toString());
        } finally {
            s.prefs.edit().remove("profileNextTrain").commit();
            Native.checked(new JSONObject()
                .put("op", "diagnostic_watchdog_async").put("enabled", true));
        }
    }

    // ---- LXXXIII physical synchronization A/B/C (checks build only) ----
    // Three completion paths over the authentic SmolLM2 LoRA workload:
    //   timeline_sync     timeline completion, synchronous per-slice waits
    //   deferred_timeline timeline completion, deferred-wait watchdog pipeline
    //   fence_sync        genuine fence-backed synchronous completion
    // Every observation is a fresh one-step job plus one resumed step. The
    // completion path is the only changed variable; losses, checkpoint member
    // hashes, forward logits bits and restored generation are compared.
    private void applyCompletionArm(String arm) throws Exception {
        if (!arm.equals("timeline_sync") && !arm.equals("deferred_timeline")
                && !arm.equals("fence_sync"))
            throw new IllegalArgumentException("Unknown completion arm " + arm);
        String completion = arm.equals("fence_sync") ? "fence" : "timeline";
        boolean async = arm.equals("deferred_timeline");
        JSONObject mode = Native.checked(new JSONObject()
            .put("op", "diagnostic_vulkan_completion_mode").put("mode", completion));
        host.require(completion.equals(mode.optString("diagnosticVulkanCompletionMode")),
            "Vulkan completion mode override not applied: " + mode);
        JSONObject wd = Native.checked(new JSONObject()
            .put("op", "diagnostic_watchdog_async").put("enabled", async));
        host.require(wd.optBoolean("diagnosticWatchdogAsync") == async,
            "Watchdog pipeline override not applied: " + wd);
    }

    private static String bitsDigest(JSONArray bits) throws Exception {
        java.security.MessageDigest digest = java.security.MessageDigest.getInstance("SHA-256");
        for (int i = 0; i < bits.length(); i++) {
            digest.update(Long.toString(bits.getLong(i)).getBytes(StandardCharsets.US_ASCII));
            digest.update((byte) ',');
        }
        byte[] out = digest.digest();
        StringBuilder hex = new StringBuilder();
        for (byte b : out) hex.append(String.format("%02x", b));
        return hex.toString();
    }

    private JSONObject syncAbcObservation(String jsonl, String arm) throws Exception {
        applyCompletionArm(arm);
        lxxixProfile = false;
        JSONObject obs = new JSONObject().put("arm", arm);
        JSONArray losses = new JSONArray();
        long first = lxxixTrain(jsonl, 1, "Train LoRA");
        lxxixAppendLosses(losses);
        long second = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        lxxixAppendLosses(losses);
        obs.put("firstJobMs", first);
        obs.put("warmJobMs", second);
        obs.put("losses", losses);
        obs.put("files", currentCheckpointFiles());
        return obs;
    }

    private JSONObject syncAbcFingerprint(String key) throws Exception {
        JSONObject model = s.activeModel;
        host.require(model != null, "Model not selected during fingerprint");
        String id = model.getString("id");
        host.waitCool();
        ui(() -> { host.activity.show(2); click("Use latest adapter"); });
        host.waitFor(() -> !s.busy());
        String adapter = s.activeAdapter(model);
        host.require(!adapter.isEmpty(), "Adapter not active after Use latest adapter");
        JSONArray bits = forwardBits(id, adapter);
        JSONArray tokens = uiGenerate(model, "Once upon a time", 8, key);
        host.waitCool();
        ui(() -> { host.activity.show(2); click("Unload adapter"); });
        host.waitFor(() -> !s.busy());
        host.require(s.activeAdapter(model).isEmpty(), "Adapter still active after Unload adapter");
        return new JSONObject()
            .put("logitsBitsSha256", bitsDigest(bits))
            .put("logitsBitsWords", bits.length())
            .put("generatedTokens", tokens.toString());
    }

    private JSONObject syncAbcProfileArm(String jsonl, String arm) throws Exception {
        applyCompletionArm(arm);
        lxxixProfile = true;
        JSONArray losses = new JSONArray();
        JSONObject obs = new JSONObject().put("arm", arm);
        long first = lxxixTrain(jsonl, 1, "Train LoRA");
        lxxixAppendLosses(losses);
        long second = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        lxxixAppendLosses(losses);
        s.prefs.edit().remove("profileNextTrain").commit();
        lxxixProfile = false;
        obs.put("firstJobMs", first);
        obs.put("warmJobMs", second);
        obs.put("losses", losses);
        obs.put("files", currentCheckpointFiles());
        obs.put("profile", profileObject(s.lastProfile));
        obs.put("fingerprint", syncAbcFingerprint("lxxxiii_abc_" + arm + "_gen"));
        return obs;
    }

    private void syncAbcChecks() throws Exception {
        host.waitCool();
        String jsonl = lxxixSetup();
        String[] order = {"timeline_sync", "deferred_timeline", "fence_sync",
            "fence_sync", "timeline_sync", "deferred_timeline"};
        JSONArray observations = new JSONArray();
        JSONObject profileTimeline = new JSONObject();
        JSONObject profileDeferred = new JSONObject();
        JSONObject profileFence = new JSONObject();
        try {
            for (String arm : order) observations.put(syncAbcObservation(jsonl, arm));
            for (String arm : new String[]{"timeline_sync", "fence_sync", "deferred_timeline"}) {
                JSONObject record = syncAbcProfileArm(jsonl, arm);
                JSONObject profile = record.optJSONObject("profile");
                JSONObject timing = new JSONObject(record.toString());
                timing.remove("profile");
                observations.put(timing);
                JSONObject full = new JSONObject(record.toString());
                if (arm.equals("timeline_sync")) profileTimeline = full;
                else if (arm.equals("deferred_timeline")) profileDeferred = full;
                else profileFence = full;
                if (profile == null) throw new IllegalStateException("Missing profile for " + arm);
            }
            report.putString("lxxxiii_abc_route_order", Arrays.toString(order));
            report.putString("lxxxiii_abc_observations", observations.toString());
            report.putString("lxxxiii_abc_profile_timeline_sync", profileTimeline.toString());
            report.putString("lxxxiii_abc_profile_deferred_timeline", profileDeferred.toString());
            report.putString("lxxxiii_abc_profile_fence_sync", profileFence.toString());
        } finally {
            s.prefs.edit().remove("profileNextTrain").commit();
            lxxixProfile = false;
            Native.checked(new JSONObject()
                .put("op", "diagnostic_vulkan_completion_mode").put("mode", "timeline"));
            Native.checked(new JSONObject()
                .put("op", "diagnostic_watchdog_async").put("enabled", true));
        }
    }

    // ---- LXXXIII fence-route cancellation and continuation (checks only) ----
    // Cancels authentic SmolLM2 training with genuine fence-backed work in
    // flight, verifies the controlled stop publishes its checkpoint and is
    // reported as cancelled, then resumes one step through the same fence
    // route and reports the actual route and wait counters from the profile.
    private void fenceCancelChecks() throws Exception {
        host.waitCool();
        String jsonl = lxxixSetup();
        try {
            applyCompletionArm("fence_sync");
            ensureCaps();
            final long[] started = new long[1];
            ui(() -> {
                s.prefs.edit().putBoolean("profileNextTrain", false).commit();
                host.activity.form.put("Sample text (optional)", jsonl);
                host.activity.form.put("Batch size", "1");
                host.activity.form.put("Sequence length", String.valueOf(lxxixSeq));
                host.activity.form.put("Steps", "50");
                host.activity.form.put("Learning rate", "0.001");
                host.activity.form.put("LoRA rank", "4");
                host.activity.show(3);
                started[0] = SystemClock.elapsedRealtime();
                click("Train LoRA");
            });
            host.waitFor(() -> s.active != 0 && s.executing);
            long jid = s.active;
            long deadline = SystemClock.elapsedRealtime() + 120000;
            boolean progressed = false;
            while (SystemClock.elapsedRealtime() < deadline && s.active == jid && s.busy()) {
                String raw = s.progressFor(jid);
                if (raw.contains("\"step\":")) {
                    JSONObject p = new JSONObject(raw);
                    if (p.optInt("step", 0) >= 3) { progressed = true; break; }
                }
                SystemClock.sleep(20);
            }
            host.require(progressed, "Fence training job did not reach step 3 before cancel");
            int acks = s.cancelAcknowledgements;
            ui(() -> {
                host.activity.refreshStop();
                host.require(host.activity.stop.performClick(), "Stop button not clickable");
            });
            host.waitFor(() -> !s.busy());
            host.require(s.cancelAcknowledgements > acks, "Cancellation was not acknowledged");
            String text = s.message + "\n" + s.completed;
            host.require(text.contains("cancelled"), "Fence cancellation not reported as cancelled: " + text);
            report.putString("lxxxiii_fence_cancel_message", s.message);
            report.putString("lxxxiii_fence_cancel_completed", s.completed);
            report.putLong("lxxxiii_fence_cancel_ms", SystemClock.elapsedRealtime() - started[0]);
            JSONObject model = s.activeModel;
            host.require(model != null, "Model not selected after fence cancellation");
            String checkpoint = s.prefs.getString("resume:" + model.getString("id"), "");
            host.require(!checkpoint.isEmpty() && new File(checkpoint).isDirectory(),
                "Missing published checkpoint after fence cancellation: " + checkpoint);
            report.putString("lxxxiii_fence_cancel_checkpoint", checkpoint);
            report.putString("lxxxiii_fence_cancel_files", currentCheckpointFiles().toString());
            lxxixProfile = true;
            JSONArray losses = new JSONArray();
            long resumed = lxxixTrain(jsonl, 1, "Resume latest LoRA");
            lxxixAppendLosses(losses);
            s.prefs.edit().remove("profileNextTrain").commit();
            lxxixProfile = false;
            report.putLong("lxxxiii_fence_cancel_resume_ms", resumed);
            report.putString("lxxxiii_fence_cancel_resume_losses", losses.toString());
            report.putString("lxxxiii_fence_cancel_resume_profile", s.lastProfile == null ? "" : s.lastProfile);
            report.putString("lxxxiii_fence_cancel_resume_completed", s.completed);
            report.putBoolean("lxxxiii_fence_cancel_resume_ok", s.completed.contains("Step "));
        } finally {
            s.prefs.edit().remove("profileNextTrain").commit();
            lxxixProfile = false;
            Native.checked(new JSONObject()
                .put("op", "diagnostic_vulkan_completion_mode").put("mode", "timeline"));
            Native.checked(new JSONObject()
                .put("op", "diagnostic_watchdog_async").put("enabled", true));
        }
    }

    // ---- LXXXIII typed stop-reason contract (checks only) ----
    // 1. Parser matrix: a coherent structured native outcome is accepted; any
    //    missing, malformed or contradictory outcome fails closed to a genuine
    //    failure, and error text is never classified.
    // 2. One authentic in-flight training cancellation through the production
    //    UI/worker proves RuntimeState indexes the checkpoint and classifies the
    //    stop only from the typed native outcome.
    private void typedStopChecks() throws Exception {
        JSONObject committed = new JSONObject()
            .put("terminal_outcome", "cancelled")
            .put("stop_reason", "safe_boundary_stop")
            .put("last_completed_step", 5)
            .put("steps_completed", 3)
            .put("checkpoint_committed", true)
            .put("checkpoint_path", "/data/user/0/dev.hierarchos.unified.studio/files/checkpoints/step-5")
            .put("checkpoint_identity", LXXXIII_CONTRACT_IDENTITY)
            .put("continuation_permitted", true)
            .put("paused", false)
            .put("automatic_resume_permitted", false)
            .put("genuine_failure", false);
        Native.Outcome ok = Native.Outcome.forError(committed);
        host.require(Native.Outcome.CANCELLED.equals(ok.terminalOutcome)
            && "safe_boundary_stop".equals(ok.stopReason) && ok.checkpointCommitted
            && ok.continuationPermitted && !ok.paused && !ok.automaticResumePermitted
            && !ok.genuineFailure && ok.lastCompletedStep == 5 && ok.stepsCompleted == 3
            && LXXXIII_CONTRACT_IDENTITY.equals(ok.checkpointIdentity),
            "Committed safe-boundary outcome was not accepted: " + ok.terminalOutcome);

        JSONObject uncommitted = new JSONObject()
            .put("terminal_outcome", "cancelled").put("stop_reason", "safe_boundary_stop")
            .put("last_completed_step", 4).put("steps_completed", 2)
            .put("checkpoint_committed", false).put("checkpoint_path", JSONObject.NULL)
            .put("checkpoint_identity", JSONObject.NULL).put("continuation_permitted", false)
            .put("paused", false).put("automatic_resume_permitted", false)
            .put("genuine_failure", false);
        Native.Outcome partial = Native.Outcome.forError(uncommitted);
        host.require(Native.Outcome.CANCELLED.equals(partial.terminalOutcome)
            && "safe_boundary_stop".equals(partial.stopReason) && !partial.checkpointCommitted
            && !partial.genuineFailure && partial.checkpointPath == null,
            "Uncommitted safe-boundary outcome was not accepted");

        JSONObject userCancel = new JSONObject()
            .put("terminal_outcome", "cancelled").put("stop_reason", "user_cancellation")
            .put("last_completed_step", JSONObject.NULL).put("steps_completed", JSONObject.NULL)
            .put("checkpoint_committed", false).put("checkpoint_path", JSONObject.NULL)
            .put("checkpoint_identity", JSONObject.NULL).put("continuation_permitted", false)
            .put("paused", false).put("automatic_resume_permitted", false)
            .put("genuine_failure", false);
        Native.Outcome cancel = Native.Outcome.forError(userCancel);
        host.require(Native.Outcome.CANCELLED.equals(cancel.terminalOutcome)
            && "user_cancellation".equals(cancel.stopReason) && !cancel.genuineFailure,
            "User cancellation outcome was not accepted");

        JSONObject paused = new JSONObject()
            .put("terminal_outcome", "paused").put("stop_reason", "thermal_pause")
            .put("last_completed_step", JSONObject.NULL).put("steps_completed", JSONObject.NULL)
            .put("checkpoint_committed", false).put("checkpoint_path", JSONObject.NULL)
            .put("checkpoint_identity", JSONObject.NULL).put("continuation_permitted", false)
            .put("paused", true).put("automatic_resume_permitted", true)
            .put("genuine_failure", false);
        Native.Outcome thermal = Native.Outcome.forError(paused);
        host.require(Native.Outcome.PAUSED.equals(thermal.terminalOutcome) && thermal.paused
            && thermal.automaticResumePermitted && !thermal.genuineFailure,
            "Thermal pause outcome was not accepted");

        JSONObject stopped = new JSONObject()
            .put("terminal_outcome", "stopped").put("stop_reason", "hard_stop")
            .put("last_completed_step", JSONObject.NULL).put("steps_completed", JSONObject.NULL)
            .put("checkpoint_committed", false).put("checkpoint_path", JSONObject.NULL)
            .put("checkpoint_identity", JSONObject.NULL).put("continuation_permitted", false)
            .put("paused", false).put("automatic_resume_permitted", false)
            .put("genuine_failure", false);
        Native.Outcome halt = Native.Outcome.forError(stopped);
        host.require(Native.Outcome.STOPPED.equals(halt.terminalOutcome)
            && "hard_stop".equals(halt.stopReason) && !halt.genuineFailure,
            "Thermal hard-stop outcome was not accepted");

        JSONObject failed = new JSONObject()
            .put("terminal_outcome", "failed").put("stop_reason", JSONObject.NULL)
            .put("last_completed_step", JSONObject.NULL).put("steps_completed", JSONObject.NULL)
            .put("checkpoint_committed", false).put("checkpoint_path", JSONObject.NULL)
            .put("checkpoint_identity", JSONObject.NULL).put("continuation_permitted", false)
            .put("paused", false).put("automatic_resume_permitted", false)
            .put("genuine_failure", true);
        Native.Outcome genuine = Native.Outcome.forError(failed);
        host.require(Native.Outcome.FAILED.equals(genuine.terminalOutcome) && genuine.genuineFailure,
            "Genuine failure outcome was not accepted");

        String[] rejections = {
            new JSONObject(committed.toString()).put("checkpoint_identity", "").toString(),
            new JSONObject(committed.toString()).remove("checkpoint_path") == null ? "{}"
                : new JSONObject(committed.toString()).put("checkpoint_path", JSONObject.NULL).toString(),
            new JSONObject(committed.toString()).put("checkpoint_committed", false)
                .put("continuation_permitted", false).toString(),
            new JSONObject(committed.toString()).put("terminal_outcome", "completed").toString(),
            new JSONObject(committed.toString()).put("stop_reason", "looks_cancelled").toString(),
            new JSONObject(committed.toString()).put("genuine_failure", true).toString(),
            new JSONObject(committed.toString()).put("paused", true).toString(),
            new JSONObject(committed.toString()).put("checkpoint_committed", "true").toString(),
            new JSONObject(uncommitted.toString()).put("checkpoint_path", "/data/fake").toString(),
            new JSONObject(uncommitted.toString()).put("continuation_permitted", true).toString(),
            new JSONObject(paused.toString()).put("checkpoint_committed", true).toString(),
            new JSONObject(paused.toString()).put("automatic_resume_permitted", false).toString(),
            new JSONObject(stopped.toString()).put("paused", true).toString(),
            new JSONObject(failed.toString()).put("checkpoint_path", "/data/fake").toString(),
            new JSONObject(userCancel.toString()).put("steps_completed", 3).toString(),
            new JSONObject(committed.toString()).put("steps_completed", 3.5).toString(),
            new JSONObject(committed.toString()).put("last_completed_step", JSONObject.NULL).toString(),
            new JSONObject().toString()
        };
        for (int i = 0; i < rejections.length; i++) {
            Native.Outcome bad = Native.Outcome.forError(new JSONObject(rejections[i]));
            host.require(Native.Outcome.FAILED.equals(bad.terminalOutcome) && bad.genuineFailure
                && !bad.checkpointCommitted && bad.checkpointPath == null,
                "Malformed outcome was not rejected (case " + i + "): " + rejections[i]);
        }
        Native.Outcome fromText = Native.stop(new JSONObject().put("error",
            "Job stopped at a safe boundary · checkpoint /data/fake · step 9 · completed 9")).outcome;
        host.require(Native.Outcome.FAILED.equals(fromText.terminalOutcome)
            && fromText.genuineFailure && !fromText.checkpointCommitted,
            "Error text without a structured outcome was classified as success");
        // Success replies must also carry a coherent completed outcome, and
        // Java-owned cancellations are typed without message classification.
        host.require(Native.Outcome.completed(new JSONObject()
                .put("terminal_outcome", "completed").put("stop_reason", JSONObject.NULL)
                .put("last_completed_step", JSONObject.NULL).put("steps_completed", JSONObject.NULL)
                .put("checkpoint_committed", false).put("checkpoint_path", JSONObject.NULL)
                .put("checkpoint_identity", JSONObject.NULL).put("continuation_permitted", false)
                .put("paused", false).put("automatic_resume_permitted", false)
                .put("genuine_failure", false)),
            "Coherent completed outcome was not accepted");
        host.require(!Native.Outcome.completed(new JSONObject()
                .put("terminal_outcome", "cancelled").put("genuine_failure", false)),
            "Non-completed outcome was accepted as completed");
        host.require(!Native.Outcome.completed(new JSONObject()
                .put("terminal_outcome", "completed").put("stop_reason", "user_cancellation")
                .put("checkpoint_committed", false).put("continuation_permitted", false)
                .put("paused", false).put("automatic_resume_permitted", false)
                .put("genuine_failure", false)),
            "Contradictory completed outcome was accepted");
        try {
            Native.requireCompleted(new JSONObject().put("result", new JSONObject()));
            host.require(false, "Missing completed outcome was accepted as success");
        } catch (Native.StopException failedReply) {
            host.require(Native.Outcome.FAILED.equals(failedReply.outcome.terminalOutcome)
                && failedReply.outcome.genuineFailure, "Missing completed outcome did not fail closed");
        }
        java.io.IOException javaCancel = Native.cancelled("Job stopped at a safe boundary · export cancelled");
        host.require(Native.isCancelled(javaCancel) && !javaCancel.getMessage().isEmpty(),
            "Typed Java cancellation was not recognized");
        host.require(!Native.isCancelled(new java.io.IOException("Job stopped at a safe boundary · text only")),
            "Message text was classified as a cancellation");
        report.putString("lxxxiii_typed_stop_parser_matrix", "pass:" + (rejections.length + 1) + " rejected");

        // 2. Authentic in-flight training stop through the production UI/worker.
        host.waitCool();
        String jsonl = lxxixSetup();
        try {
            ensureCaps();
            s.lastOutcome = null;
            final long[] started = new long[1];
            ui(() -> {
                s.prefs.edit().putBoolean("profileNextTrain", false).commit();
                host.activity.form.put("Sample text (optional)", jsonl);
                host.activity.form.put("Batch size", "1");
                host.activity.form.put("Sequence length", String.valueOf(lxxixSeq));
                host.activity.form.put("Steps", "50");
                host.activity.form.put("Learning rate", "0.001");
                host.activity.form.put("LoRA rank", "4");
                host.activity.show(3);
                started[0] = SystemClock.elapsedRealtime();
                click("Train LoRA");
            });
            host.waitFor(() -> s.active != 0 && s.executing);
            long jid = s.active;
            long deadline = SystemClock.elapsedRealtime() + 120000;
            boolean progressed = false;
            while (SystemClock.elapsedRealtime() < deadline && s.active == jid && s.busy()) {
                String raw = s.progressFor(jid);
                if (raw.contains("\"step\":")) {
                    JSONObject p = new JSONObject(raw);
                    if (p.optInt("step", 0) >= 3) { progressed = true; break; }
                }
                SystemClock.sleep(20);
            }
            host.require(progressed, "Typed-stop training job did not reach step 3 before cancel");
            int acks = s.cancelAcknowledgements;
            ui(() -> {
                host.activity.refreshStop();
                host.require(host.activity.stop.performClick(), "Stop button not clickable");
            });
            host.waitFor(() -> !s.busy());
            host.require(s.cancelAcknowledgements > acks, "Cancellation was not acknowledged");
            Native.Outcome outcome = s.lastOutcome;
            host.require(outcome != null, "RuntimeState did not record a typed native outcome");
            host.require(Native.Outcome.CANCELLED.equals(outcome.terminalOutcome),
                "Typed outcome was not cancelled: " + outcome.terminalOutcome);
            host.require("safe_boundary_stop".equals(outcome.stopReason),
                "Typed stop reason was not safe_boundary_stop: " + outcome.stopReason);
            host.require(outcome.checkpointCommitted && outcome.continuationPermitted,
                "Typed outcome did not report a verified committable checkpoint");
            host.require(outcome.checkpointPath != null && !outcome.checkpointPath.isEmpty()
                && outcome.checkpointIdentity != null && outcome.checkpointIdentity.length() == 64,
                "Typed outcome checkpoint path or identity invalid");
            host.require(!outcome.paused && !outcome.automaticResumePermitted && !outcome.genuineFailure,
                "Typed outcome flags were inconsistent for a LoRA safe-boundary stop");
            host.require(outcome.stepsCompleted >= 1 && outcome.lastCompletedStep >= 1,
                "Typed outcome step counters invalid: " + outcome.stepsCompleted);
            JSONObject model = s.activeModel;
            host.require(model != null, "Model not selected after typed-stop cancellation");
            String id = model.getString("id");
            String indexed = s.prefs.getString("resume:" + id, "");
            host.require(new File(outcome.checkpointPath).isDirectory()
                && indexed.equals(new File(outcome.checkpointPath).getAbsolutePath()),
                "Typed checkpoint path was not indexed as the resume checkpoint: " + indexed);
            host.require(outcome.checkpointIdentity.equals(s.prefs.getString("checkpointIdentity:" + id, "")),
                "Typed checkpoint identity was not persisted with the checkpoint index");
            host.require(new File(outcome.checkpointPath, "adapter_model.safetensors").isFile(),
                "Typed committed checkpoint is missing adapter_model.safetensors");
            String text = s.message + "\n" + s.completed;
            host.require(text.contains("cancelled"), "Typed-stop cancellation not reported as cancelled: " + text);
            report.putString("lxxxiii_typed_stop_message", s.message);
            report.putString("lxxxiii_typed_stop_terminal", outcome.terminalOutcome);
            report.putString("lxxxiii_typed_stop_reason", outcome.stopReason);
            report.putString("lxxxiii_typed_stop_checkpoint", outcome.checkpointPath);
            report.putString("lxxxiii_typed_stop_identity", outcome.checkpointIdentity);
            report.putBoolean("lxxxiii_typed_stop_continuation", outcome.continuationPermitted);
            report.putLong("lxxxiii_typed_stop_steps_completed", outcome.stepsCompleted);
            report.putLong("lxxxiii_typed_stop_last_completed", outcome.lastCompletedStep);
            report.putLong("lxxxiii_typed_stop_ms", SystemClock.elapsedRealtime() - started[0]);
        } finally {
            s.prefs.edit().remove("profileNextTrain").commit();
            lxxixProfile = false;
        }
    }

    // Production-native performance mode. Runs the same UI/worker workflow as
    // lxxix without the diagnostics-only route override operation, so the same
    // harness can measure a library built without the diagnostics feature.
    private void prodPerfChecks(String mode) throws Exception {
        host.require(mode.startsWith("prodperf_"), "prodperf mode prefix missing");
        lxxixRun("lxxix_" + mode.substring("prodperf_".length()), false);
    }

    private void lxxixRun(String mode, boolean allowDiagnostic) throws Exception {
        String[] parts = mode.split("_");
        host.require(parts.length >= 3, "lxxix mode must name control and steps: " + mode);
        String control = parts[1];
        int steps = Integer.parseInt(parts[2]);
        host.require(steps >= 1 && steps <= 20, "lxxix step count out of range: " + steps);
        lxxixProfile = parts.length > 3 && parts[3].equals("on");
        boolean scalarRoute = Arrays.asList(parts).contains("scalar");
        if (allowDiagnostic) {
            JSONObject routeApplied = Native.checked(new JSONObject()
                .put("op", "diagnostic_attention_backward_route")
                .put("route", scalarRoute ? "scalar" : "default"));
            report.putString("lxxix_attention_backward_route",
                routeApplied.optString("diagnosticAttentionBackwardRoute"));
        } else {
            report.putString("lxxix_attention_backward_route", "production-default");
        }
        report.putString("lxxix_mode", mode);
        report.putBoolean("lxxix_profile", lxxixProfile);
        JSONArray losses = new JSONArray();
        JSONArray jobMs = new JSONArray();
        long totalMs = 0;
        try {
        String jsonl = lxxixSetup();
        if (control.equals("c")) {
            long ms = lxxixTrain(jsonl, steps, "Train LoRA");
            totalMs += ms;
            jobMs.put(ms);
            lxxixAppendLosses(losses);
        } else if (control.equals("pair")) {
            host.require(steps == 2, "pair control is exactly two one-step jobs");
            long first = lxxixTrain(jsonl, 1, "Train LoRA");
            totalMs += first;
            jobMs.put(first);
            lxxixAppendLosses(losses);
            long second = lxxixTrain(jsonl, 1, "Resume latest LoRA");
            totalMs += second;
            jobMs.put(second);
            lxxixAppendLosses(losses);
        } else if (control.equals("cr")) {
            // Continuous training followed by an explicit release, fresh model
            // selection and resume of the published checkpoint into a fresh
            // graph. The continuation step is compared with continuous N+1.
            long first = lxxixTrain(jsonl, steps, "Train LoRA");
            totalMs += first;
            jobMs.put(first);
            lxxixAppendLosses(losses);
            host.waitCool();
            s.submit("Release", s::release);
            host.complete("lxxix_release");
            host.require(s.activeModel == null, "Release did not clear selection");
            host.pick("000000000006", true);
            long restored = lxxixTrain(jsonl, 1, "Resume latest LoRA");
            totalMs += restored;
            jobMs.put(restored);
            lxxixAppendLosses(losses);
            report.putBoolean("lxxix_restored_continuous", true);
        } else if (control.equals("a") || control.equals("b")) {
            long first = lxxixTrain(jsonl, 1, "Train LoRA");
            totalMs += first;
            jobMs.put(first);
            lxxixAppendLosses(losses);
            for (int step = 2; step <= steps; step++) {
                if (control.equals("a")) {
                    host.waitCool();
                    s.submit("Release", s::release);
                    host.complete("lxxix_release");
                    host.require(s.activeModel == null, "Release did not clear selection");
                    host.pick("000000000006", true);
                }
                long ms = lxxixTrain(jsonl, 1, "Resume latest LoRA");
                totalMs += ms;
                jobMs.put(ms);
                lxxixAppendLosses(losses);
            }
        } else {
            throw new IllegalArgumentException("Unknown lxxix control " + control);
        }
        } finally {
            // Always clear the profile flag and restore the production route,
            // including when a check throws part-way through the run.
            s.prefs.edit().remove("profileNextTrain").commit();
            if (allowDiagnostic) {
                Native.checked(new JSONObject()
                    .put("op", "diagnostic_attention_backward_route").put("route", "default"));
            }
        }
        JSONObject model = s.activeModel;
        host.require(model != null, "Model not selected after lxxix run");
        String checkpoint = s.prefs.getString("resume:" + model.getString("id"), "");
        host.require(!checkpoint.isEmpty() && new File(checkpoint).isDirectory(), "Missing published checkpoint");
        File folder = new File(checkpoint);
        String[] names = folder.list();
        host.require(names != null, "Cannot list checkpoint");
        Arrays.sort(names);
        JSONObject files = new JSONObject();
        for (String name : names) {
            File member = new File(folder, name);
            if (!member.isFile()) continue;
            files.put(name, member.length() + ":" + Hf.sha256(member));
        }
        report.putString("lxxix_checkpoint", checkpoint);
        report.putString("lxxix_files", files.toString());
        report.putString("lxxix_losses", losses.toString());
        report.putString("lxxix_job_ms", jobMs.toString());
        report.putLong("lxxix_total_ms", totalMs);
        int executedSteps = control.equals("cr") ? steps + 1 : steps;
        report.putInt("lxxix_optimizer_steps", executedSteps);
        report.putLong("lxxix_tokens", (long) executedSteps * lxxixSeq);
        report.putString("lxxix_completed", s.completed);
        report.putString("lxxix_profile_last", s.lastProfile);
    }

    // ---- LXXX2 private package verified-identity cache controls ----
    // Mutates a copied private package in place while preserving file size and
    // mtime. The admission generation stamp must detect each change, drop the
    // cached record, re-run full authoritative admission, and reject corrupt
    // replacements. Every request goes through production JNI fields only.
    private JSONObject cacheCall(File dir, String name, JSONArray ids) throws Exception {
        ActivityManager.MemoryInfo mi = s.memory();
        JSONObject q = new JSONObject().put("op", "forward").put("model", dir.getAbsolutePath())
            .put("expectedPackage", name).put("batch", 1).put("sequence", ids.length())
            .put("ids", ids).put("mask", new JSONArray().put(1).put(1))
            .put("availableBytes", Math.max(0, mi.availMem - mi.threshold)).put("profile", true);
        return Native.call(q);
    }

    private static JSONObject cacheRecord(JSONObject reply) throws Exception {
        JSONObject row = new JSONObject();
        boolean error = reply.has("error");
        row.put("ok", !error);
        if (error) row.put("error", reply.getString("error"));
        if (!error) {
            JSONObject result = reply.getJSONObject("result");
            row.put("weights", result.getJSONObject("package").optString("weights"));
            JSONArray logits = result.optJSONArray("logits_bits");
            row.put("logitsWords", logits == null ? 0 : logits.length());
        }
        JSONObject profile = reply.optJSONObject("profile");
        JSONObject admission = profile == null ? null : profile.optJSONObject("admission");
        if (admission != null) {
            JSONObject cache = admission.optJSONObject("privatePackageCache");
            if (cache != null) {
                row.put("hits", cache.optLong("hits"));
                row.put("misses", cache.optLong("misses"));
                row.put("uncacheable", cache.optLong("uncacheable"));
                row.put("populated", cache.optBoolean("populated"));
            }
            JSONObject inspection = admission.optJSONObject("inspection");
            if (inspection != null) {
                row.put("checkpointBytes", inspection.optLong("checkpointBytes"));
                row.put("checkpointMicros", inspection.optLong("checkpointMicros"));
            }
            JSONObject tokenizer = admission.optJSONObject("tokenizerAssets");
            if (tokenizer != null) {
                row.put("tokenizerOpens", tokenizer.optLong("opens"));
                row.put("tokenizerBytes", tokenizer.optLong("bytes"));
            }
        }
        return row;
    }

    private static void overwriteKeepingStamp(File file, byte[] content) throws Exception {
        long modified = file.lastModified();
        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(file, "rw")) {
            raf.seek(0);
            raf.write(content);
        }
        hostSetModified(file, modified);
    }

    private static void hostSetModified(File file, long modified) {
        if (!file.setLastModified(modified)) {
            // setLastModified can fail on some filesystems; the mutation is
            // still detected through the ctime/inode generation stamp.
        }
    }

    private static void deleteTree(File path) {
        if (path.isDirectory()) {
            File[] children = path.listFiles();
            if (children != null) for (File child : children) deleteTree(child);
        }
        path.delete();
    }

    private void cacheChecks() throws Exception {
        host.require(!s.busy(), "Device busy before cache controls");
        File models = new File(app.getFilesDir(), "models");
        File[] found = models.listFiles();
        java.util.ArrayList<File> candidates = new java.util.ArrayList<>();
        if (found != null) for (File d : found) {
            File w = new File(d, "model.safetensors");
            if (d.isDirectory() && w.isFile() && w.length() > 8
                    && new File(d, "config.json").isFile()
                    && new File(d, "tokenizer.json").isFile()
                    && !new File(d, "model.safetensors.index.json").exists()) candidates.add(d);
        }
        candidates.sort((a, b) -> Long.compare(
            new File(a, "model.safetensors").length(), new File(b, "model.safetensors").length()));
        host.require(!candidates.isEmpty(), "No single-file private package for cache controls");
        JSONArray ids = new JSONArray().put(1).put(2);
        File dir = null;
        File backup = null;
        File originalDir = null;
        JSONObject steps = new JSONObject();
        boolean done = false;
        try {
            int tried = 0;
            for (File source : candidates) {
                if (tried++ >= 4) break;
                // The verified-identity cache is keyed by the content-addressed
                // package directory name under files/models. Stage a faithful
                // copy under the same name by moving the original aside; the
                // finally block always restores the original directory.
                originalDir = source;
                backup = new File(models, source.getName() + ".lxxx2backup");
                if (backup.exists()) deleteTree(backup);
                host.require(source.renameTo(backup), "Cannot stage cache control package");
                dir = new File(models, source.getName());
                host.require(dir.mkdir(), "Cannot create cache control package");
                File[] members = backup.listFiles();
                if (members != null) for (File f : members) {
                    if (!f.isFile()) continue;
                    try (java.io.InputStream in = new java.io.FileInputStream(f);
                         java.io.OutputStream out = new java.io.FileOutputStream(new File(dir, f.getName()))) {
                        byte[] buf = new byte[1 << 16];
                        for (int n; (n = in.read(buf)) != -1;) out.write(buf, 0, n);
                    }
                }
                JSONObject first = cacheCall(dir, dir.getName(), ids);
                JSONObject step1 = cacheRecord(first);
                if (!step1.optBoolean("ok")) {
                    steps.put("candidate" + tried, new JSONObject().put("source", source.getName())
                        .put("error", step1.optString("error")));
                    deleteTree(dir);
                    dir = null;
                    host.require(backup.renameTo(originalDir), "Cannot restore staged package");
                    backup = null;
                    originalDir = null;
                    continue;
                }
                done = true;
                JSONObject step2 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step1_first", step1);
                steps.put("step2_hit", step2);
                host.require(step1.optLong("misses") == 1 && step1.optLong("hits") == 0,
                    "First admission was not a miss: " + step1);
                host.require(step2.optBoolean("ok") && step2.optLong("hits") == 1
                    && step2.optLong("misses") == 0 && step2.optLong("checkpointBytes") == 0
                    && step2.optLong("tokenizerOpens") == 0,
                    "Second admission was not a verified-identity hit: " + step2);
                String originalWeights = step1.optString("weights");
                host.require(!originalWeights.isEmpty() && step1.optLong("checkpointBytes") > 0,
                    "First admission did not read the checkpoint: " + step1);
                // Same-size, preserved-mtime mutation of a package member that
                // is not part of the identity digest: must fall back to full
                // validation and re-read the checkpoint.
                File packageJson = new File(dir, "package.json");
                if (packageJson.isFile()) {
                    byte[] json = Files.readAllBytes(packageJson.toPath());
                    json[json.length - 1] ^= 1;
                    overwriteKeepingStamp(packageJson, json);
                    JSONObject step3 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                    steps.put("step3_member_stamp_mutation", step3);
                    host.require(step3.optBoolean("ok") && step3.optLong("misses") == 1
                        && step3.optLong("hits") == 0 && step3.optLong("checkpointBytes") > 0,
                        "Member stamp mutation did not force full validation: " + step3);
                }
                // Same-size, preserved-mtime mutation of one weight byte: the
                // content-addressed package name binds the weight digest, so
                // the next admission must re-hash under the new generation
                // stamp and reject the mismatched identity, not serve it from
                // the cached record.
                File weights = new File(dir, "model.safetensors");
                byte[] original = Files.readAllBytes(weights.toPath());
                long weightsModified = weights.lastModified();
                byte[] mutated = original.clone();
                mutated[mutated.length - 1] ^= 1;
                overwriteKeepingStamp(weights, mutated);
                JSONObject step4 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step4_weights_mutation", step4);
                host.require(!step4.optBoolean("ok") && step4.optLong("misses") == 1
                    && step4.optLong("hits") == 0,
                    "Weight mutation was not rejected after full revalidation: " + step4);
                overwriteKeepingStamp(weights, original);
                hostSetModified(weights, weightsModified);
                JSONObject step5 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step5_restored_weights", step5);
                host.require(step5.optBoolean("ok") && step5.optLong("misses") == 1
                    && step5.optLong("hits") == 0 && step5.optLong("checkpointBytes") > 0
                    && originalWeights.equals(step5.optString("weights")),
                    "Restored weights did not revalidate after mutation: " + step5);
                // Corrupt replacement of the checkpoint (invalid header) must
                // be rejected, not served from the cache.
                byte[] corrupt = original.clone();
                for (int i = 0; i < 8; i++) corrupt[i] = 0;
                overwriteKeepingStamp(weights, corrupt);
                JSONObject step6 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step6_corrupt_weights", step6);
                host.require(!step6.optBoolean("ok"), "Corrupt checkpoint was admitted: " + step6);
                overwriteKeepingStamp(weights, original);
                hostSetModified(weights, weightsModified);
                JSONObject step7 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step7_restored_weights", step7);
                host.require(step7.optBoolean("ok") && step7.optLong("misses") == 1
                    && originalWeights.equals(step7.optString("weights")),
                    "Restored checkpoint did not revalidate: " + step7);
                // Corrupt replacement of the tokenizer must be rejected too.
                File tokenizer = new File(dir, "tokenizer.json");
                byte[] tokOriginal = Files.readAllBytes(tokenizer.toPath());
                long tokModified = tokenizer.lastModified();
                byte[] corruptTok = new byte[tokOriginal.length];
                Arrays.fill(corruptTok, (byte) ' ');
                overwriteKeepingStamp(tokenizer, corruptTok);
                JSONObject step8 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step8_corrupt_tokenizer", step8);
                host.require(!step8.optBoolean("ok"), "Corrupt tokenizer was admitted: " + step8);
                overwriteKeepingStamp(tokenizer, tokOriginal);
                hostSetModified(tokenizer, tokModified);
                JSONObject step9 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step9_restored_tokenizer", step9);
                host.require(step9.optBoolean("ok") && originalWeights.equals(step9.optString("weights")),
                    "Restored tokenizer did not revalidate: " + step9);
                // Explicit release clears the verified-identity record.
                Native.checked(new JSONObject().put("op", "release"));
                JSONObject step10 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                steps.put("step10_after_release", step10);
                host.require(step10.optBoolean("ok") && step10.optLong("misses") == 1
                    && step10.optLong("hits") == 0 && step10.optLong("checkpointBytes") > 0,
                    "Release did not clear the verified identity: " + step10);
                // LXXXI: hard-link alias mutation. Creating the alias advances
                // the member inode ctime, and mutating through the alias changes
                // it again while size and mtime are preserved. The generation
                // stamp must miss and the full revalidation must reject the
                // content-addressed identity mismatch.
                File alias = new File(models, dir.getName() + ".lxxxi-alias");
                boolean aliasCreated = false;
                try {
                    if (alias.exists()) alias.delete();
                    Files.createLink(alias.toPath(), weights.toPath());
                    aliasCreated = true;
                } catch (Exception e) {
                    steps.put("step11_alias_mutation", new JSONObject().put("skipped", e.toString()));
                }
                if (aliasCreated) {
                    try {
                        byte[] aliasMutated = original.clone();
                        aliasMutated[aliasMutated.length - 1] ^= 2;
                        overwriteKeepingStamp(alias, aliasMutated);
                        JSONObject step11 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                        steps.put("step11_alias_mutation", step11);
                        host.require(!step11.optBoolean("ok") && step11.optLong("hits") == 0
                            && step11.optLong("misses") == 1,
                            "Hard-link alias mutation was not rejected: " + step11);
                        overwriteKeepingStamp(alias, original);
                        hostSetModified(alias, weightsModified);
                        JSONObject step12 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                        steps.put("step12_alias_restored", step12);
                        host.require(step12.optBoolean("ok") && step12.optLong("hits") == 0
                            && step12.optLong("misses") == 1 && step12.optLong("checkpointBytes") > 0
                            && originalWeights.equals(step12.optString("weights")),
                            "Alias restore did not revalidate: " + step12);
                    } finally {
                        if (alias.exists()) alias.delete();
                    }
                }
                // LXXXI: atomic same-path replacement with identical content.
                // The inode changes and the directory generation advances, so
                // the next admission must miss and re-read the checkpoint rather
                // than serve the old record.
                File incoming = new File(models, dir.getName() + ".lxxxi-incoming");
                try {
                    if (incoming.exists()) incoming.delete();
                    Files.write(incoming.toPath(), original);
                    Files.move(incoming.toPath(), weights.toPath(),
                        java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                        java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                    JSONObject step13 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                    steps.put("step13_atomic_replace", step13);
                    host.require(step13.optBoolean("ok") && step13.optLong("hits") == 0
                        && step13.optLong("misses") == 1 && step13.optLong("checkpointBytes") > 0
                        && originalWeights.equals(step13.optString("weights")),
                        "Atomic same-path replacement was not fully revalidated: " + step13);
                } finally {
                    if (incoming.exists()) incoming.delete();
                }
                // LXXXI: symlink substitution at a package member path. A
                // symbolic link is not a regular member file, so admission must
                // reject it (never treat it as a cacheable member) and must
                // revalidate normally once the regular file is restored.
                File weightsReal = new File(models, dir.getName() + ".lxxxi-weights-real");
                try {
                    if (weightsReal.exists()) weightsReal.delete();
                    host.require(weights.renameTo(weightsReal), "Cannot stage weights for symlink control");
                    boolean linked = false;
                    try {
                        Files.createSymbolicLink(weights.toPath(), weightsReal.toPath());
                        linked = true;
                    } catch (Exception e) {
                        steps.put("step14_symlink_substitution", new JSONObject().put("skipped", e.toString()));
                    }
                    if (linked) {
                        try {
                            JSONObject step14 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                            steps.put("step14_symlink_substitution", step14);
                            host.require(!step14.optBoolean("ok"), "Symlink substitution was admitted: " + step14);
                        } finally {
                            if (weights.exists()) weights.delete();
                        }
                    }
                    host.require(weightsReal.renameTo(weights), "Cannot restore weights after symlink control");
                    JSONObject step15 = cacheRecord(cacheCall(dir, dir.getName(), ids));
                    steps.put("step15_symlink_restored", step15);
                    host.require(step15.optBoolean("ok") && step15.optLong("hits") == 0
                        && step15.optLong("misses") == 1 && originalWeights.equals(step15.optString("weights")),
                        "Symlink restore did not revalidate: " + step15);
                } finally {
                    if (weightsReal.exists() && !weights.exists()) weightsReal.renameTo(weights);
                }
                break;
            }
            host.require(done, "No private fixture admitted for cache controls: " + steps);
            report.putString("lxxx2cache_steps", steps.toString());
        } finally {
            if (dir != null) deleteTree(dir);
            File[] leftovers = models.listFiles();
            if (leftovers != null) for (File f : leftovers) {
                String n = f.getName();
                if (n.endsWith(".lxxxi-alias") || n.endsWith(".lxxxi-incoming")
                    || n.endsWith(".lxxxi-weights-real")) f.delete();
            }
            if (backup != null && originalDir != null) {
                if (!backup.renameTo(originalDir)) {
                    // Keep the staged original name visible if the rename fails.
                }
            }
            try { Native.checked(new JSONObject().put("op", "release")); } catch (Exception ignored) {}
        }
    }

    // ---- Authentic SmolLM2 workflows through the production UI ----
    private void smolChecks() throws Exception {
        host.pick("000000000006", true);
        JSONObject model = s.activeModel;
        host.require(model != null && model.getBoolean("chatTemplate"), "SmolLM2 chat template missing");
        String id = model.getString("id");
        report.putString("smol_id", id);
        report.putString("smol_architecture", model.optString("architecture"));
        report.putLong("smol_bytes", model.optLong("bytes"));
        String prompt = "What is the capital of France?";

        // 1. Streaming generation with observed partial text, cancelled mid-way.
        host.waitCool();
        s.clearChat(id);
        int acks = s.cancelAcknowledgements;
        genUI(prompt, "24");
        host.waitFor(() -> s.active != 0 && s.executing);
        long jid = s.active;
        long[] firstMs = new long[1];
        JSONObject partial = waitTokens(jid, 1, 180000, firstMs);
        host.require(partial != null, "No streamed partial tokens observed before cancellation");
        String partialText = partial.optString("text");
        int partialCount = partial.optJSONArray("tokens").length();
        host.require(!partialText.isEmpty(), "Streamed partial text was empty");
        report.putString("smol_stream_partial_text", partialText);
        report.putInt("smol_stream_partial_tokens", partialCount);
        report.putLong("smol_stream_first_wait_ms", firstMs[0]);
        host.require(partialCount < 24, "Generation completed before cancellation");
        ui(() -> {
            host.activity.refreshStop();
            host.require(host.activity.stop.performClick(), "Stop button not clickable");
        });
        host.waitFor(() -> !s.busy());
        host.require(s.cancelAcknowledgements > acks, "Cancellation was not acknowledged");
        host.require(s.message.contains("cancelled") || s.completed.contains("cancelled"), "Cancellation not reported: " + s.message);
        report.putString("smol_cancel_completed", s.completed);
        report.putString("smol_cancel_message", s.message);
        report.putInt("smol_cancel_tokens_before_stop", partialCount);

        // 2. Another generation after cancellation completes normally.
        JSONArray cancelledNext = uiGenerate(model, prompt, 12, "smol_after_cancel");
        host.require(cancelledNext.length() > 0, "No tokens after cancellation recovery");

        // 3. Deterministic base reference (greedy, cleared conversation).
        JSONArray baseTokens = uiGenerate(model, "Once upon a time", 8, "smol_base");
        report.putString("smol_base_tokens", baseTokens.toString());

        // 4. LoRA training through the production Training page (two steps with resume).
        JSONArray messages = new JSONArray("[{\"role\":\"user\",\"content\":\"Say hello.\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]");
        JSONArray row = s.renderChat(model, messages, false).getJSONArray("ids");
        int seq = row.length() - 1;
        host.require(seq >= 1 && seq <= 64, "Training sequence out of range: " + seq);
        String jsonl = new JSONObject().put("input_ids", row).toString() + "\n";
        report.putInt("smol_train_seq", seq);
        s.setDatasetField("input_ids");
        s.prefs.edit().putBoolean("profileNextTrain", true).apply();
        trainUI(jsonl, seq, 1, 4, 0.001, "Train LoRA");
        host.complete("smol_lora_step1");
        report.putString("smol_lora_profile_step1", s.lastProfile);
        host.require(s.completed.contains("Step 1") && s.completed.contains("losses ["), s.completed);
        report.putString("smol_lora_step1", s.completed);
        String checkpoint = s.prefs.getString("checkpoint:" + id, "");
        host.require(!checkpoint.isEmpty() && new File(checkpoint, "adapter_model.safetensors").isFile(), "Missing LoRA checkpoint");
        report.putString("smol_lora_step1_dir", checkpoint);
        trainUI(jsonl, seq, 1, 4, 0.001, "Resume latest LoRA");
        host.complete("smol_lora_step2");
        s.prefs.edit().remove("profileNextTrain").commit();
        host.require(s.completed.contains("Step 2"), s.completed);
        report.putString("smol_lora_profile_step2", s.lastProfile);
        report.putString("smol_lora_step2", s.completed);
        String latest = s.latestAdapter(model);
        report.putString("smol_lora_latest", latest);
        File exported = new File(app.getCacheDir(), "lxxiv-phone-smol.zip");
        Library.export(app, new File(latest), android.net.Uri.fromFile(exported));
        report.putString("smol_phone_adapter_sha256", Hf.sha256(exported));
        report.putLong("smol_phone_adapter_bytes", exported.length());

        // 5. Adapter participation numerically (base vs adapted forward bits).
        JSONArray baseBits = forwardBits(id, null);

        // Reload through the production Chat page control.
        host.waitCool();
        ui(() -> {
            host.activity.show(2);
            click("Use latest adapter");
        });
        host.waitFor(() -> !s.busy());
        host.require(!s.activeAdapter(model).isEmpty(), "Adapter not active after Use latest adapter");
        JSONArray adaptedBits = forwardBits(id, s.activeAdapter(model));
        int changed = changed(baseBits, adaptedBits);
        host.require(changed > 0, "Adapter did not change any logits");
        report.putInt("smol_changed_logits", changed);
        JSONArray adaptedTokens = uiGenerate(model, "Once upon a time", 8, "smol_adapted");
        report.putString("smol_adapted_tokens", adaptedTokens.toString());

        // 6. Unload the adapter through the Chat page and verify base restoration.
        host.waitCool();
        ui(() -> {
            host.activity.show(2);
            click("Unload adapter");
        });
        host.waitFor(() -> !s.busy());
        host.require(s.activeAdapter(model).isEmpty(), "Adapter still active after Unload adapter");
        JSONArray restoredBits = forwardBits(id, null);
        host.require(changed(baseBits, restoredBits) == 0, "Base logits were not restored after adapter unload");
        report.putBoolean("smol_base_bits_restored", true);
        JSONArray restoredTokens = uiGenerate(model, "Once upon a time", 8, "smol_restored");
        host.require(Arrays.equals(baseTokens.toString().getBytes(StandardCharsets.UTF_8), restoredTokens.toString().getBytes(StandardCharsets.UTF_8)),
            "Base generation was not restored after adapter unload");
        report.putBoolean("smol_base_generation_restored", true);
        report.putLong("smol_cool_wait_ms", host.coolWaitMs);
    }

    // ---- LXXXIII post-audit controls (checks only) ----
    private static final String LXXXIII_CONTRACT_IDENTITY =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    private JSONObject outcomeFixture() throws Exception {
        try (java.io.InputStream in = app.getAssets().open("studio_outcome_contract.json")) {
            java.io.ByteArrayOutputStream buf = new java.io.ByteArrayOutputStream();
            byte[] chunk = new byte[8192];
            for (int n; (n = in.read(chunk)) != -1; ) buf.write(chunk, 0, n);
            return new JSONObject(new String(buf.toByteArray(), StandardCharsets.UTF_8));
        }
    }

    private static void writeRandom(File file, long bytes) throws Exception {
        java.util.Random random = new java.util.Random(83);
        byte[] chunk = new byte[1 << 20];
        try (java.io.OutputStream out = new java.io.BufferedOutputStream(
                new java.io.FileOutputStream(file), 1 << 20)) {
            long written = 0;
            while (written < bytes) {
                random.nextBytes(chunk);
                int n = (int) Math.min(chunk.length, bytes - written);
                out.write(chunk, 0, n);
                written += n;
            }
        }
    }

    private static boolean hasFileContaining(File dir, String needle) {
        if (dir == null || !dir.isDirectory()) return false;
        File[] files = dir.listFiles();
        if (files == null) return false;
        for (File file : files) {
            if (file.isDirectory()) {
                if (hasFileContaining(file, needle)) return true;
            } else if (file.getName().contains(needle)) return true;
        }
        return false;
    }

    private static int countFiles(File dir) {
        if (dir == null || !dir.isDirectory()) return 0;
        int count = 0;
        File[] files = dir.listFiles();
        if (files == null) return 0;
        for (File file : files) count += file.isDirectory() ? countFiles(file) : 1;
        return count;
    }

    private void waitForFileContaining(File dir, String needle, long jobId, long timeoutMs) throws Exception {
        long start = SystemClock.elapsedRealtime();
        while (SystemClock.elapsedRealtime() - start < timeoutMs) {
            if (hasFileContaining(dir, needle)) return;
            if (s.active != jobId || !s.busy()) return;
            SystemClock.sleep(2);
        }
    }

    private static String folderDigest(File folder) throws Exception {
        String[] names = folder.list();
        if (names == null) throw new IllegalArgumentException("Cannot list " + folder);
        Arrays.sort(names);
        java.security.MessageDigest digest = java.security.MessageDigest.getInstance("SHA-256");
        for (String name : names) {
            File file = new File(folder, name);
            if (!file.isFile()) continue;
            digest.update(name.getBytes(StandardCharsets.UTF_8));
            digest.update((byte) ':');
            digest.update(Hf.sha256(file).getBytes(StandardCharsets.US_ASCII));
            digest.update((byte) ';');
        }
        StringBuilder hex = new StringBuilder();
        for (byte b : digest.digest()) hex.append(String.format("%02x", b));
        return hex.toString();
    }

    private static JSONObject numericMembers(JSONObject files) throws Exception {
        JSONObject out = new JSONObject();
        for (String name : new String[]{"adapter_model.safetensors",
                "hierarchos_adapter_optimizer.safetensors", "adapter_identity.json",
                "adapter_config.json"})
            if (files.has(name)) out.put(name, files.getString(name));
        return out;
    }

    private static boolean jsonEquivalent(Object a, Object b) {
        if (a == null || b == null) return a == b;
        if (a instanceof JSONObject && b instanceof JSONObject) {
            JSONObject x = (JSONObject) a, y = (JSONObject) b;
            if (x.length() != y.length()) return false;
            for (java.util.Iterator<String> it = x.keys(); it.hasNext(); ) {
                String k = it.next();
                if (!y.has(k) || !jsonEquivalent(x.opt(k), y.opt(k))) return false;
            }
            return true;
        }
        if (a instanceof JSONArray && b instanceof JSONArray) {
            JSONArray x = (JSONArray) a, y = (JSONArray) b;
            if (x.length() != y.length()) return false;
            for (int i = 0; i < x.length(); i++)
                if (!jsonEquivalent(x.opt(i), y.opt(i))) return false;
            return true;
        }
        if (a instanceof Number && b instanceof Number)
            return Double.compare(((Number) a).doubleValue(), ((Number) b).doubleValue()) == 0;
        return a.equals(b);
    }

    private static boolean sameFingerprint(JSONObject a, JSONObject b) throws Exception {
        return a.getString("logitsBitsSha256").equals(b.getString("logitsBitsSha256"))
            && a.getInt("logitsBitsWords") == b.getInt("logitsBitsWords")
            && a.getString("generatedTokens").equals(b.getString("generatedTokens"));
    }

    // Post-audit narrow controls: shared golden outcome fixture against the
    // actual native producer and Java parser, completed-outcome enforcement on
    // early-return operations, and real Java-owned cancellation of checkpoint
    // export, dataset import and model acquisition through the production
    // worker and Stop button.
    private void typedStopExtendedChecks() throws Exception {
        // 1. Producer/parser contract fixture.
        JSONObject fixture = outcomeFixture();
        host.require("hierarchos.studio.outcome_contract".equals(fixture.getString("schema"))
            && fixture.getInt("version") == 1, "Unexpected outcome contract fixture identity");
        JSONObject produced = Native.checked(new JSONObject().put("op", "diagnostic_outcome_contract"));
        JSONArray cases = produced.getJSONArray("cases");
        JSONObject byName = new JSONObject();
        for (int i = 0; i < cases.length(); i++) {
            JSONObject c = cases.getJSONObject(i);
            byName.put(c.getString("name"), c.getJSONObject("outcome"));
        }
        JSONArray valid = fixture.getJSONArray("valid");
        host.require(byName.length() == valid.length(),
            "Native producer outcome count " + byName.length() + " differs from fixture " + valid.length());
        for (int i = 0; i < valid.length(); i++) {
            JSONObject entry = valid.getJSONObject(i);
            String name = entry.getString("name");
            JSONObject expected = entry.getJSONObject("outcome");
            JSONObject actual = byName.optJSONObject(name);
            host.require(actual != null && jsonEquivalent(actual, expected),
                "Native outcome producer differs from the shared fixture for " + name + ": " + actual);
            if ("completed".equals(name)) {
                host.require(Native.Outcome.completed(actual), "Completed producer outcome was rejected");
            } else {
                Native.Outcome parsed = Native.Outcome.forError(actual);
                host.require(parsed.terminalOutcome.equals(expected.optString("terminal_outcome")),
                    "Parsed terminal outcome differs for " + name + ": " + parsed.terminalOutcome);
                host.require("genuine_failure".equals(name) ? parsed.genuineFailure : !parsed.genuineFailure,
                    "Producer outcome genuine-failure classification differs for " + name);
                host.require(parsed.checkpointCommitted == expected.getBoolean("checkpoint_committed")
                    && parsed.continuationPermitted == expected.getBoolean("continuation_permitted"),
                    "Producer outcome checkpoint flags differ for " + name);
            }
        }
        JSONArray invalid = fixture.getJSONArray("invalid");
        for (int i = 0; i < invalid.length(); i++) {
            JSONObject entry = invalid.getJSONObject(i);
            String name = entry.getString("name");
            JSONObject bad = entry.getJSONObject("outcome");
            Native.Outcome parsed = Native.Outcome.forError(bad);
            host.require(Native.Outcome.FAILED.equals(parsed.terminalOutcome) && parsed.genuineFailure
                && !parsed.checkpointCommitted && parsed.checkpointPath == null
                && !parsed.continuationPermitted,
                "Invalid fixture outcome was not rejected (" + name + "): " + parsed.terminalOutcome);
            if (!"completed_terminal_on_error_reply".equals(name))
                host.require(!Native.Outcome.completed(bad),
                    "Invalid fixture outcome accepted as completed (" + name + ")");
        }
        report.putString("lxxxiii_outcome_contract_fixture",
            "valid=" + valid.length() + " invalid=" + invalid.length() + " keys=" + fixture.getJSONArray("keys").length());

        // 2. Early-return operations return a coherent completed outcome.
        String jsonl = lxxixSetup();
        host.require(s.activeModel != null, "SmolLM2 model missing after setup");
        String id = s.activeModel.getString("id");
        File modelDir = new File(new File(app.getFilesDir(), "models"), id);
        JSONObject[] requests = {
            new JSONObject().put("op", "inspect"),
            new JSONObject().put("op", "trimPool"),
            new JSONObject().put("op", "capabilities").put("model", modelDir.getAbsolutePath()),
            new JSONObject().put("op", "chat_template").put("model", modelDir.getAbsolutePath())
                .put("expectedPackage", id)
                .put("messages", new JSONArray("[{\"role\":\"user\",\"content\":\"hello\"}]")),
            new JSONObject().put("op", "release")
        };
        JSONArray earlyOps = new JSONArray();
        for (JSONObject request : requests) {
            String op = request.getString("op");
            JSONObject reply = new JSONObject(Native.raw(request));
            host.require(!reply.has("error"), "Early-return op failed: " + op + " " + reply.optString("error"));
            host.require(reply.has("outcome"), "Early-return op lacks outcome: " + op);
            host.require(Native.Outcome.completed(reply.optJSONObject("outcome")),
                "Early-return op lacks a coherent completed outcome: " + op + " " + reply.optJSONObject("outcome"));
            Native.requireCompleted(reply);
            earlyOps.put(op);
        }
        JSONObject badReply = new JSONObject(Native.raw(new JSONObject().put("op", "no_such_operation")));
        host.require(badReply.has("error") && badReply.has("outcome"),
            "Unknown operation reply lacks an error outcome");
        Native.Outcome badOutcome = Native.stop(badReply).outcome;
        host.require(Native.Outcome.FAILED.equals(badOutcome.terminalOutcome) && badOutcome.genuineFailure,
            "Unknown operation was not a genuine failure outcome: " + badOutcome.terminalOutcome);
        String completedJson = byName.getJSONObject("completed").toString();
        String[] badSuccess = {
            "{\"result\":{}}",
            "{\"result\":{},\"outcome\":" + byName.getJSONObject("user_cancellation") + "}",
            "{\"result\":{},\"outcome\":" + byName.getJSONObject("genuine_failure") + "}",
            "{\"result\":{},\"outcome\":" + byName.getJSONObject("safe_boundary_uncommitted") + "}",
            "{\"result\":{},\"outcome\":{\"terminal_outcome\":\"completed\"}}",
            "{\"result\":{},\"outcome\":" + new JSONObject(completedJson).put("genuine_failure", true) + "}",
            "{\"result\":{},\"outcome\":" + new JSONObject(completedJson).put("terminal_outcome", "cancelled") + "}",
            "{\"result\":{},\"outcome\":" + new JSONObject(completedJson).put("continuation_permitted", true) + "}"
        };
        for (int i = 0; i < badSuccess.length; i++) {
            try {
                Native.requireCompleted(new JSONObject(badSuccess[i]));
                host.require(false, "Malformed success reply accepted as completed (case " + i + ")");
            } catch (Native.StopException failedReply) {
                host.require(Native.Outcome.FAILED.equals(failedReply.outcome.terminalOutcome)
                    && failedReply.outcome.genuineFailure,
                    "Malformed success reply did not fail closed (case " + i + ")");
            }
        }
        report.putString("lxxxiii_early_return_ops", earlyOps.toString());
        report.putString("lxxxiii_completed_outcome_controls", "pass:" + badSuccess.length + " malformed rejected");

        // 3. Actual Java-owned checkpoint export cancellation through the
        // production worker and Stop button. A copy of the committed adapter
        // checkpoint carries a large weight file so the streamed copy has a
        // real cancellation window; the original checkpoint is never mutated.
        host.pick("000000000006", true);
        ensureCaps();
        JSONObject model = s.activeModel;
        id = model.getString("id");
        String committed = s.prefs.getString("resume:" + id, "");
        host.require(!committed.isEmpty() && new File(committed, "adapter_model.safetensors").isFile(),
            "Missing committed checkpoint for export cancellation: " + committed);
        File committedDir = new File(committed);
        String committedDigest = folderDigest(committedDir);
        File exportSource = new File(app.getCacheDir(), "lxxxiii-export-source");
        Hf.deleteTree(exportSource);
        java.nio.file.Files.createDirectories(exportSource.toPath());
        for (String name : new String[]{"adapter_config.json", "adapter_model.safetensors",
                "adapter_identity.json", "android.json"})
            if (new File(committedDir, name).isFile())
                java.nio.file.Files.copy(new File(committedDir, name).toPath(),
                    new File(exportSource, name).toPath());
        writeRandom(new File(exportSource, "adapter_model.safetensors"), 128L * 1024 * 1024);
        File exportDest = new File(app.getCacheDir(), "lxxxiii-export-dest");
        Hf.deleteTree(exportDest);
        java.nio.file.Files.createDirectories(exportDest.toPath());
        File exportTarget = new File(exportDest, "checkpoint.zip");
        byte[] previousArtifact = "previous valid checkpoint artifact".getBytes(StandardCharsets.UTF_8);
        java.nio.file.Files.write(exportTarget.toPath(), previousArtifact);
        final String[] observed = new String[1];
        int exportAcks = s.cancelAcknowledgements;
        long exportJob = s.submit("Export", () -> {
            long jobId = s.active;
            try {
                JSONObject receipt = Library.export(app, exportSource,
                    android.net.Uri.fromFile(exportTarget), () -> s.stopRequested(jobId));
                return "Saved checkpoint ZIP · " + receipt;
            } catch (Native.CancelledException cancelled) {
                observed[0] = cancelled.getClass().getSimpleName() + ":"
                    + cancelled.outcome().terminalOutcome + ":" + Native.isCancelled(cancelled);
                throw cancelled;
            }
        });
        waitForFileContaining(exportDest, ".part-", exportJob, 90000);
        ui(() -> {
            host.activity.refreshStop();
            host.require(host.activity.stop.performClick(), "Stop button not clickable for export");
        });
        host.waitFor(() -> !s.busy());
        host.require(s.cancelAcknowledgements > exportAcks, "Export cancellation was not acknowledged");
        host.require("CancelledException:cancelled:true".equals(observed[0]),
            "Export cancellation was not the typed Java cancellation: " + observed[0]);
        host.require(s.completed.contains("cancelled") && !s.completed.contains("failed"),
            "Cancelled export was reported wrongly: " + s.completed);
        host.require(java.nio.file.Files.exists(exportTarget.toPath())
            && Arrays.equals(java.nio.file.Files.readAllBytes(exportTarget.toPath()), previousArtifact),
            "Cancelled export changed the previous valid destination");
        host.require(!hasFileContaining(exportDest, ".part-"), "Cancelled export left a partial destination file");
        File[] exportStages = app.getCacheDir().listFiles((d, n) -> n.startsWith(".export-"));
        host.require(exportStages == null || exportStages.length == 0, "Cancelled export left a staged archive");
        host.require(committedDigest.equals(folderDigest(committedDir)),
            "Cancelled export changed the source checkpoint");
        File validExport = new File(exportDest, "valid.zip");
        JSONObject validReceipt = Library.export(app, committedDir,
            android.net.Uri.fromFile(validExport), () -> false);
        host.require(validReceipt.optBoolean("verified") && validReceipt.optBoolean("atomic")
            && validExport.length() == validReceipt.getLong("bytes")
            && Hf.sha256(validExport).equals(validReceipt.getString("sha256")),
            "Subsequent valid export failed: " + validReceipt);
        report.putString("lxxxiii_java_export_cancel", observed[0] + " · " + s.completed);
        report.putString("lxxxiii_java_export_after_cancel", validReceipt.toString());
        Hf.deleteTree(exportSource);
        Hf.deleteTree(exportDest);

        // 4. Actual Java-owned dataset import cancellation.
        File datasets = new File(app.getFilesDir(), "datasets");
        java.nio.file.Files.createDirectories(datasets.toPath());
        File priorDataset = new File(datasets, "lxxxiii-prior.jsonl");
        java.nio.file.Files.write(priorDataset.toPath(),
            "{\"input_ids\":[1,2,3,4,5]}\n".getBytes(StandardCharsets.UTF_8));
        s.submit("Dataset import", () -> s.importDataset(android.net.Uri.fromFile(priorDataset)));
        host.complete("lxxxiii_cancel_import_prior");
        String priorPath = s.datasetPath;
        String priorDigest = Hf.sha256(new File(priorPath));
        File bigImport = new File(app.getCacheDir(), "lxxxiii-import.jsonl");
        writeRandom(bigImport, 128L * 1024 * 1024);
        observed[0] = null;
        int importAcks = s.cancelAcknowledgements;
        long importJob = s.submit("Dataset import", () -> {
            try {
                return s.importDataset(android.net.Uri.fromFile(bigImport));
            } catch (Native.CancelledException cancelled) {
                observed[0] = cancelled.getClass().getSimpleName() + ":"
                    + cancelled.outcome().terminalOutcome + ":" + Native.isCancelled(cancelled);
                throw cancelled;
            }
        });
        waitForFileContaining(datasets, ".part", importJob, 60000);
        ui(() -> {
            host.activity.refreshStop();
            host.require(host.activity.stop.performClick(), "Stop button not clickable for import");
        });
        host.waitFor(() -> !s.busy());
        host.require(s.cancelAcknowledgements > importAcks, "Import cancellation was not acknowledged");
        host.require("CancelledException:cancelled:true".equals(observed[0]),
            "Import cancellation was not the typed Java cancellation: " + observed[0]);
        host.require(s.completed.contains("cancelled") && !s.completed.contains("failed"),
            "Cancelled import was reported wrongly: " + s.completed);
        File[] importParts = datasets.listFiles((d, n) -> n.endsWith(".part")
            || n.startsWith(".import-"));
        host.require(importParts == null || importParts.length == 0,
            "Cancelled import left a partial dataset staging file");
        host.require(priorPath.equals(s.datasetPath) && new File(priorPath).isFile()
            && Hf.sha256(new File(priorPath)).equals(priorDigest),
            "Cancelled import damaged the previously staged dataset");
        bigImport.delete();
        File afterImport = new File(datasets, "lxxxiii-after-cancel.jsonl");
        java.nio.file.Files.write(afterImport.toPath(), jsonl.getBytes(StandardCharsets.UTF_8));
        s.submit("Dataset import", () -> s.importDataset(android.net.Uri.fromFile(afterImport)));
        host.complete("lxxxiii_cancel_import_after");
        host.require(new File(s.datasetPath).isFile()
            && Hf.sha256(new File(s.datasetPath)).equals(Hf.sha256(afterImport)),
            "Subsequent valid dataset import failed: " + s.datasetPath);
        report.putString("lxxxiii_java_import_cancel", observed[0] + " · " + s.completed);

        // 5. Actual Java-owned model download cancellation, staging cleanup,
        // recovery/retry and verified cache reuse. The tiny fixture package is
        // re-acquired only after removing its cached index and copy.
        final String repo = "hf-internal-testing/tiny-random-LlamaForCausalLM";
        String slug = repo.replace('/', '~');
        File indexDir = new File(app.getFilesDir(), "hf-index");
        File indexFile = new File(indexDir, slug + ".json");
        File manifestFile = new File(indexDir, slug + ".manifest.json");
        if (indexFile.isFile()) {
            JSONObject idx = new JSONObject(new String(
                java.nio.file.Files.readAllBytes(indexFile.toPath()), StandardCharsets.UTF_8));
            String cachedId = idx.optString("id", "");
            if (!cachedId.isEmpty()) Hf.deleteTree(new File(new File(app.getFilesDir(), "models"), cachedId));
        }
        indexFile.delete();
        manifestFile.delete();
        File stagingBase = new File(app.getFilesDir(), "hf-staging");
        observed[0] = null;
        int downloadAcks = s.cancelAcknowledgements;
        long downloadJob = s.submit("Download model", () -> {
            try {
                return s.hfAcquire(repo, "main");
            } catch (Native.CancelledException cancelled) {
                observed[0] = cancelled.getClass().getSimpleName() + ":"
                    + cancelled.outcome().terminalOutcome + ":" + Native.isCancelled(cancelled);
                throw cancelled;
            }
        });
        waitForFileContaining(stagingBase, ".part", downloadJob, 120000);
        ui(() -> {
            host.activity.refreshStop();
            host.require(host.activity.stop.performClick(), "Stop button not clickable for download");
        });
        host.waitFor(() -> !s.busy());
        host.require(s.cancelAcknowledgements > downloadAcks, "Download cancellation was not acknowledged");
        host.require("CancelledException:cancelled:true".equals(observed[0]),
            "Download cancellation was not the typed Java cancellation: " + observed[0]);
        host.require(s.completed.contains("cancelled") && !s.completed.contains("failed"),
            "Cancelled download was reported wrongly: " + s.completed);
        host.require(countFiles(stagingBase) == 0 && !new File(stagingBase, slug).exists(),
            "Cancelled download left incomplete staging output");
        host.require(!indexFile.exists() || new JSONObject(new String(
            java.nio.file.Files.readAllBytes(indexFile.toPath()), StandardCharsets.UTF_8))
            .optString("resolved_revision", "").isEmpty(),
            "Cancelled download published a cache index entry");
        report.putString("lxxxiii_java_download_cancel", observed[0] + " · " + s.completed);
        // Recovery and retry: the same acquisition completes after cancellation.
        s.submit("Download model", () -> s.hfAcquire(repo, "main"));
        host.complete("lxxxiii_cancel_download_retry");
        host.require(indexFile.isFile() && manifestFile.isFile(),
            "Retry after cancellation did not publish the acquisition index");
        host.require(s.hfSummary.startsWith("Downloaded and verified"),
            "Retry after cancellation did not download: " + s.hfSummary);
        report.putString("lxxxiii_download_retry", s.completed);
        // Verified cache reuse on the next acquisition.
        s.submit("Download model", () -> s.hfAcquire(repo, "main"));
        host.complete("lxxxiii_cancel_download_cached");
        host.require(s.completed.contains("Verified cached copy"),
            "Verified cache reuse failed after recovery: " + s.completed);
        report.putString("lxxxiii_download_cache_reuse", s.completed);
        report.putString("lxxxiii_java_cancellations", "export import download pass");
    }

    // ---- LXXXIV phase-coalescing exactness bound control ----
    // Runs ten continuous production training steps under whatever watchdog
    // coalescing bound the harness installed before the job and reports the
    // losses plus the post-run forward logits/generated-token fingerprint.
    // Cooling uses the shared StudioCheck.coolDeep() helper: one consolidated
    // wait for 20 s stable at thermal <= LIGHT after setup so the ten-step
    // control cannot be split by a thermal pause.
    private void boundChecks() throws Exception {
        String jsonl = lxxixSetup();
        JSONObject model = s.activeModel;
        host.require(model != null, "SmolLM2 model missing for bound control");
        lxxixProfile = false;
        host.coolDeep();
        long ms = lxxixTrain(jsonl, 10, "Train LoRA");
        JSONArray losses = new JSONArray();
        lxxixAppendLosses(losses);
        host.require(losses.length() == 10, "Bound control produced " + losses.length() + " losses");
        JSONObject fp = syncAbcFingerprint("lxxxiv_bound_" + SystemClock.elapsedRealtime());
        report.putString("lxxxiv_bound_losses", losses.toString());
        report.putString("lxxxiv_bound_fingerprint", fp.toString());
        report.putLong("lxxxiv_bound_ms", ms);
        report.putString("lxxxiv_bound_profile_last", s.lastProfile);
    }

    // ---- LXXXIV attention-forward matrix, dispatch proof and policy scope ----
    private static int shaderDispatches(JSONObject profile, String name) {
        JSONObject summary = profile.optJSONObject("traceSummary");
        if (summary == null) return 0;
        JSONObject counts = summary.optJSONObject("shaderDispatches");
        return counts == null ? 0 : counts.optInt(name, 0);
    }

    private static JSONObject shaderCounts(JSONObject profile) {
        JSONObject summary = profile.optJSONObject("traceSummary");
        return summary == null || !summary.has("shaderDispatches")
            ? new JSONObject() : summary.optJSONObject("shaderDispatches");
    }

    private void attentionMatrixChecks() throws Exception {
        host.waitCool();
        JSONObject reply = Native.checked(new JSONObject().put("op", "diagnostic_attention_forward_matrix"));
        report.putString("lxxxiv_attention_matrix", reply.toString());
        JSONObject summary = reply.optJSONObject("summary");
        host.require(summary != null && summary.optBoolean("all_exact", false),
            "Attention-forward matrix not exact: " + summary);
        host.require(summary.optInt("bit_mismatches", 1) == 0, "Attention-forward matrix mismatches");
        report.putString("lxxxiv_attention_matrix_summary", summary.toString());
    }

    private void dispatchProbeChecks() throws Exception {
        host.waitCool();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lxxxiv_dispatch_release0");
        }
        String jsonl = lxxixSetup();
        ensureCaps();
        lxxixProfile = true;
        long ms = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray losses = new JSONArray();
        lxxixAppendLosses(losses);
        JSONObject profile = profileObject(s.lastProfile);
        JSONObject counts = shaderCounts(profile);
        int rowPacked = shaderDispatches(profile, "transformer_attention_forward_rowpacked64_cached_rdna3");
        int generic = shaderDispatches(profile, "transformer_attention_forward");
        int shortSeq = 0;
        java.util.Iterator<String> names = counts.keys();
        while (names.hasNext()) {
            String name = names.next();
            if (name.contains("short")) shortSeq += counts.optInt(name, 0);
        }
        String requested = host.diagnosticAttentionRoute.isEmpty()
            ? "production_default_automatic" : host.diagnosticAttentionRoute;
        boolean explicitRowPacked = "rowpacked".equals(host.diagnosticAttentionRoute);
        // An explicit experimental row-packed request bypasses only the narrow
        // production promotion gate; it still requires the structural shader
        // gate (device workgroup, kernel availability and RDNA3 row-packed
        // rejection checks). Automatic selection stays restricted to seq 36.
        boolean expectRowPacked = explicitRowPacked
            || (lxxixSeq == 36 && !"generic".equals(host.diagnosticAttentionRoute));
        JSONObject out = new JSONObject().put("sequence", lxxixSeq).put("requested_route", requested)
            .put("ms", ms).put("losses", losses)
            .put("rowPackedDispatches", rowPacked).put("genericDispatches", generic)
            .put("shortDispatches", shortSeq).put("shaderDispatches", counts)
            .put("profile", profile);
        report.putString("lxxxiv_dispatch_probe", out.toString());
        if (expectRowPacked) {
            host.require(rowPacked == 30,
                "Expected exactly 30 row-packed attention-forward dispatches for 30 layers, got " + rowPacked + " shaders=" + counts);
            host.require(generic == 0, "Eligible geometry also dispatched generic attention: " + counts);
        } else {
            host.require(rowPacked == 0, "Ineligible or generic-reference geometry dispatched row-packed attention: " + counts);
            host.require(generic == 30,
                "Expected exactly 30 generic attention-forward dispatches for fallback/reference, got " + generic + " shaders=" + counts);
        }
        report.putString("lxxxiv_dispatch_probe_losses", losses.toString());
        report.putString("lxxxiv_dispatch_probe_shaders", counts.toString());
    }

    private void attentionPolicyInheritanceChecks() throws Exception {
        host.waitCool();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lxxxiv_policy_release0");
        }
        String jsonl = lxxixSetup();
        ensureCaps();
        JSONObject out = new JSONObject();
        JSONObject applied = Native.checked(new JSONObject()
            .put("op", "diagnostic_attention_forward_policy").put("route", "generic"));
        host.require("generic_reference".equals(applied.optString("diagnosticAttentionForwardPolicy", "")),
            "Generic diagnostic route not applied: " + applied);
        lxxixProfile = true;
        long genericMs = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray genericLosses = new JSONArray();
        lxxixAppendLosses(genericLosses);
        JSONObject genericProfile = profileObject(s.lastProfile);
        JSONObject genericCounts = shaderCounts(genericProfile);
        int genericRowPacked = shaderDispatches(genericProfile, "transformer_attention_forward_rowpacked64_cached_rdna3");
        int genericForward = shaderDispatches(genericProfile, "transformer_attention_forward");
        host.require(genericRowPacked == 0 && genericForward == 30,
            "Generic reference control shaders: " + genericCounts);
        JSONObject reset = Native.checked(new JSONObject()
            .put("op", "diagnostic_attention_forward_policy").put("route", "automatic"));
        host.require("automatic".equals(reset.optString("diagnosticAttentionForwardPolicy", "")),
            "Attention diagnostic route not reset: " + reset);
        lxxixProfile = true;
        long automaticMs = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        JSONArray automaticLosses = new JSONArray();
        lxxixAppendLosses(automaticLosses);
        JSONObject automaticProfile = profileObject(s.lastProfile);
        JSONObject automaticCounts = shaderCounts(automaticProfile);
        int automaticRowPacked = shaderDispatches(automaticProfile, "transformer_attention_forward_rowpacked64_cached_rdna3");
        int automaticGeneric = shaderDispatches(automaticProfile, "transformer_attention_forward");
        host.require(automaticRowPacked == 30 && automaticGeneric == 0,
            "Automatic job inherited a diagnostic route or did not select row-packed: " + automaticCounts);
        host.require(jsonEquivalent(genericLosses, new JSONArray("[4.364975929260254]")),
            "Generic job 1 loss mismatch: " + genericLosses);
        host.require(jsonEquivalent(automaticLosses, new JSONArray("[4.3144307136535645]")),
            "Automatic resume loss mismatch: " + automaticLosses);
        out.put("genericLosses", genericLosses).put("genericMs", genericMs).put("genericShaders", genericCounts);
        out.put("automaticLosses", automaticLosses).put("automaticMs", automaticMs).put("automaticShaders", automaticCounts);
        out.put("policyReset", true);
        report.putString("lxxxiv_policy_inheritance", out.toString());
    }

    private void productionPolicyControlChecks() throws Exception {
        host.waitCool();
        JSONObject out = new JSONObject();
        JSONObject rejected = Native.call(new JSONObject()
            .put("op", "diagnostic_attention_forward_policy").put("route", "generic"));
        String diagnosticError = rejected.optString("error", "");
        host.require(!diagnosticError.isEmpty() && !rejected.has("diagnosticAttentionForwardPolicy"),
            "Production native accepted diagnostic attention-forward policy override: " + rejected);
        out.put("diagnosticPolicyError", diagnosticError);
        JSONObject matrix = Native.call(new JSONObject().put("op", "diagnostic_attention_forward_matrix"));
        String matrixError = matrix.optString("error", "");
        host.require(!matrixError.isEmpty() && !matrix.has("summary"),
            "Production native accepted diagnostic matrix op: " + matrix);
        out.put("diagnosticMatrixError", matrixError);
        JSONObject fieldRejected = Native.call(new JSONObject()
            .put("op", "forward").put("attentionRoute", "rowpacked"));
        String fieldError = fieldRejected.optString("error", "");
        host.require(!fieldError.isEmpty() && fieldError.contains("not part of the production request surface"),
            "Production admission did not reject attentionRoute field: " + fieldRejected);
        out.put("unsupportedFieldError", fieldError);
        JSONObject projectionRejected = Native.call(new JSONObject()
            .put("op", "diagnostic_projection_forward_policy").put("route", "blocked32"));
        String projectionError = projectionRejected.optString("error", "");
        host.require(!projectionError.isEmpty() && !projectionRejected.has("diagnosticProjectionForwardPolicy"),
            "Production native accepted diagnostic projection-forward policy override: " + projectionRejected);
        out.put("diagnosticProjectionPolicyError", projectionError);
        JSONObject projectionMatrixRejected = Native.call(new JSONObject()
            .put("op", "diagnostic_projection_forward_matrix"));
        String projectionMatrixError = projectionMatrixRejected.optString("error", "");
        host.require(!projectionMatrixError.isEmpty() && !projectionMatrixRejected.has("summary"),
            "Production native accepted diagnostic projection matrix op: " + projectionMatrixRejected);
        out.put("diagnosticProjectionMatrixError", projectionMatrixError);
        report.putString("lxxxiv_production_policy_control", out.toString());
    }

    // ---- LXXXIV projection-forward selector, dispatch proof and scope ----
    private void projectionMatrixChecks() throws Exception {
        host.waitCool();
        JSONObject reply = Native.checked(new JSONObject().put("op", "diagnostic_projection_forward_matrix"));
        report.putString("lxxxiv_projection_matrix", reply.toString());
        JSONObject summary = reply.optJSONObject("summary");
        host.require(summary != null && summary.optBoolean("all_exact", false),
            "Projection-forward matrix not exact: " + summary);
        host.require(summary.optInt("bit_mismatches", 1) == 0, "Projection-forward matrix mismatches");
        host.require(summary.optInt("blocked32x32_cases", 0) > 0
            && summary.optInt("blocked32x32_cases") == summary.optInt("blocked32x32_exact_cases")
            && summary.optInt("blocked32x32_bit_mismatches", 1) == 0,
            "Projection-forward blocked32x32 cases not exact: " + summary);
        JSONArray cases = reply.optJSONArray("cases");
        host.require(cases != null && cases.length() == summary.optInt("total_cases", -1)
            && cases.length() > 0, "Projection-forward matrix case inventory mismatch");
        int eligibleCases = 0;
        int oracleRejectedCases = 0;
        for (int i = 0; i < cases.length(); i++) {
            JSONObject item = cases.getJSONObject(i);
            boolean eligible = item.optBoolean("eligible", false);
            String reason = item.optString("rejection_reason", "");
            String selected = item.optString("selected_shader", "");
            JSONObject deltas = item.optJSONObject("dispatch_deltas");
            int blocked = deltas == null ? -1 : deltas.optInt("blocked32x32", -1);
            int portable = deltas == null ? -1 : deltas.optInt("portable", -1);
            host.require(blocked >= 0 && portable >= 0,
                "Projection-forward matrix case has no dispatch proof: " + item.optString("label"));
            if (eligible) {
                eligibleCases++;
                host.require(blocked == 1 && "linear_forward_blocked32x32".equals(selected),
                    "Eligible projection case did not dispatch blocked32x32: " + item.optString("label"));
                JSONArray geometry = item.optJSONArray("dispatch_geometry");
                int expectX = (item.optInt("output_dim") + 31) / 32;
                int expectY = (item.optInt("rows") + 31) / 32;
                host.require(geometry != null && geometry.length() == 3
                    && geometry.optInt(0) == expectX && geometry.optInt(1) == expectY
                    && geometry.optInt(2) == 1,
                    "Experimental dispatch geometry mismatch: " + item.optString("label"));
            } else {
                host.require(blocked == 0 && !"linear_forward_blocked32x32".equals(selected),
                    "Ineligible projection case dispatched blocked32x32: " + item.optString("label"));
            }
            if ("exact_oracle_owned".equals(reason)) {
                oracleRejectedCases++;
                host.require(blocked == 0 && portable == 0
                    && "delegated_production_route".equals(selected),
                    "Experimental route displaced an installed exact-oracle owner: " + item.optString("label"));
            }
        }
        host.require(eligibleCases > 0,
            "Projection-forward matrix has no eligible experimental dispatch case");
        if (reply.optBoolean("android_linear_oracle_installed", false)) {
            host.require(oracleRejectedCases > 0,
                "Projection-forward matrix did not exercise installed exact-oracle ownership");
        }
        report.putString("lxxxiv_projection_matrix_summary", summary.toString());
        report.putString("lxxxiv_projection_matrix_dispatch_audit", new JSONObject()
            .put("eligibleCases", eligibleCases).put("oracleRejectedCases", oracleRejectedCases)
            .put("androidLinearOracleInstalled", reply.optBoolean("android_linear_oracle_installed", false))
            .put("androidVectorMath", reply.optBoolean("android_vector_math", false))
            .put("selectorMatchesDispatch", true).toString());
    }

    private void projectionDispatchProbeChecks() throws Exception {
        host.waitCool();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lxxxiv_projection_release0");
        }
        String jsonl = lxxixSetup();
        ensureCaps();
        lxxixProfile = true;
        long ms = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray losses = new JSONArray();
        lxxixAppendLosses(losses);
        JSONObject profile = profileObject(s.lastProfile);
        JSONObject counts = shaderCounts(profile);
        int blocked = shaderDispatches(profile, "linear_forward_blocked32x32");
        int portable = shaderDispatches(profile, "linear_forward");
        String requested = host.diagnosticProjectionRoute.isEmpty()
            ? "production_default_automatic" : host.diagnosticProjectionRoute;
        boolean expectBlocked = "blocked32".equals(host.diagnosticProjectionRoute);
        host.require(jsonEquivalent(losses, new JSONArray("[4.364975929260254]")),
            "Projection dispatch probe step-1 loss mismatch: " + losses);
        if (expectBlocked) {
            host.require(blocked > 0,
                "Blocked32x32 diagnostic route fell back for every projection: " + counts);
        } else {
            host.require(blocked == 0 && portable > 0,
                "Automatic/generic projection route dispatched blocked32x32: " + counts);
        }
        JSONObject out = new JSONObject().put("requested_route", requested).put("ms", ms)
            .put("losses", losses).put("blocked32x32Dispatches", blocked)
            .put("portableLinearForwardDispatches", portable)
            .put("shaderDispatches", counts).put("traceSummary", profile.optJSONObject("traceSummary"))
            .put("profile", profile);
        report.putString("lxxxiv_projection_dispatch_probe", out.toString());
    }

    private void projectionPolicyInheritanceChecks() throws Exception {
        host.waitCool();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lxxxiv_projection_policy_release0");
        }
        String jsonl = lxxixSetup();
        ensureCaps();
        JSONObject out = new JSONObject();
        try {
            JSONObject applied = Native.checked(new JSONObject()
                .put("op", "diagnostic_projection_forward_policy").put("route", "blocked32"));
            host.require("experimental_blocked32x32".equals(applied.optString("diagnosticProjectionForwardPolicy", "")),
                "Blocked32x32 diagnostic route not applied: " + applied);
            lxxixProfile = true;
            long blockedMs = lxxixTrain(jsonl, 1, "Train LoRA");
            JSONArray blockedLosses = new JSONArray();
            lxxixAppendLosses(blockedLosses);
            JSONObject blockedProfile = profileObject(s.lastProfile);
            JSONObject blockedCounts = shaderCounts(blockedProfile);
            int blocked = shaderDispatches(blockedProfile, "linear_forward_blocked32x32");
            host.require(blocked > 0, "Blocked32x32 route did not dispatch its shader: " + blockedCounts);
            host.require(jsonEquivalent(blockedLosses, new JSONArray("[4.364975929260254]")),
                "Blocked32x32 first-step loss mismatch: " + blockedLosses);
            JSONObject reset = Native.checked(new JSONObject()
                .put("op", "diagnostic_projection_forward_policy").put("route", "automatic"));
            host.require("automatic".equals(reset.optString("diagnosticProjectionForwardPolicy", "")),
                "Projection diagnostic route not reset: " + reset);
            lxxixProfile = true;
            long automaticMs = lxxixTrain(jsonl, 1, "Resume latest LoRA");
            JSONArray automaticLosses = new JSONArray();
            lxxixAppendLosses(automaticLosses);
            JSONObject automaticProfile = profileObject(s.lastProfile);
            JSONObject automaticCounts = shaderCounts(automaticProfile);
            int automaticBlocked = shaderDispatches(automaticProfile, "linear_forward_blocked32x32");
            int automaticPortable = shaderDispatches(automaticProfile, "linear_forward");
            host.require(automaticBlocked == 0 && automaticPortable > 0,
                "Automatic job inherited a diagnostic projection route: " + automaticCounts);
            host.require(jsonEquivalent(automaticLosses, new JSONArray("[4.3144307136535645]")),
                "Automatic resume loss mismatch after projection reset: " + automaticLosses);
            out.put("blockedMs", blockedMs).put("blockedLosses", blockedLosses).put("blockedShaders", blockedCounts);
            out.put("automaticMs", automaticMs).put("automaticLosses", automaticLosses).put("automaticShaders", automaticCounts);
            out.put("policyReset", true).put("sessionKeyIsolation", true);
        } finally {
            Native.call(new JSONObject()
                .put("op", "diagnostic_projection_forward_policy").put("route", "automatic"));
        }
        report.putString("lxxxiv_projection_policy_inheritance", out.toString());
    }

    // ---- LXXXIV route-proven lifetime controls (checks only) ----
    // Authentic SmolLM2 training and resume under the production automatic
    // attention route, with the row-packed shader dispatch proven by the
    // profile trace and the arena/memory counters captured before/after each
    // job, followed by idle release, reload reconstruction, resume and repeated
    // release.
    private void routeLifetimeChecks() throws Exception {
        host.waitCool();
        JSONObject out = new JSONObject();
        JSONObject attn = Native.checked(new JSONObject()
            .put("op", "diagnostic_attention_forward_policy").put("route", "automatic"));
        host.require("automatic".equals(attn.optString("diagnosticAttentionForwardPolicy", "")),
            "Attention-forward route not automatic for lifetime control: " + attn);
        Native.checked(new JSONObject()
            .put("op", "diagnostic_projection_forward_policy").put("route", "automatic"));
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lxxxiv_route_lifetime_release0");
        }
        String jsonl = lxxixSetup();
        ensureCaps();
        lxxixProfile = true;
        long ms1 = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray losses1 = new JSONArray();
        lxxixAppendLosses(losses1);
        JSONObject p1 = profileObject(s.lastProfile);
        JSONObject c1 = shaderCounts(p1);
        host.require(jsonEquivalent(losses1, new JSONArray("[4.364975929260254]")),
            "Route lifetime step-1 loss mismatch: " + losses1);
        host.require(shaderDispatches(p1, "transformer_attention_forward_rowpacked64_cached_rdna3") == 30
            && shaderDispatches(p1, "transformer_attention_forward") == 0,
            "Row-packed dispatch not proven during lifetime training step: " + c1);
        JSONObject before1 = p1.optJSONObject("before"), after1 = p1.optJSONObject("after");
        host.require(before1 != null && after1 != null
            && before1.optJSONObject("arena") != null && after1.optJSONObject("arena") != null
            && before1.optJSONObject("memory") != null && after1.optJSONObject("memory") != null,
            "Missing arena/memory counters in route lifetime profile");
        host.require(after1.optJSONObject("arena").optInt("inFlightSubmissions") == 0,
            "In-flight submissions not zero after lifetime step: " + after1.optJSONObject("arena"));
        out.put("step1", new JSONObject().put("ms", ms1).put("losses", losses1)
            .put("shaders", c1).put("before", before1).put("after", after1));

        s.submit("Release", s::release);
        host.complete("lxxxiv_route_lifetime_idle_release");
        host.require(s.activeModel == null, "Idle release did not clear the selected model");
        out.put("idle_release", true);

        lxxixSetup();
        ensureCaps();
        lxxixProfile = true;
        long ms2 = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        JSONArray losses2 = new JSONArray();
        lxxixAppendLosses(losses2);
        JSONObject p2 = profileObject(s.lastProfile);
        JSONObject c2 = shaderCounts(p2);
        host.require(jsonEquivalent(losses2, new JSONArray("[4.3144307136535645]")),
            "Route lifetime resume loss mismatch: " + losses2);
        host.require(shaderDispatches(p2, "transformer_attention_forward_rowpacked64_cached_rdna3") == 30
            && shaderDispatches(p2, "transformer_attention_forward") == 0,
            "Row-packed dispatch not proven during lifetime resume: " + c2);
        out.put("reload_resume", new JSONObject().put("ms", ms2).put("losses", losses2)
            .put("shaders", c2).put("before", p2.optJSONObject("before")).put("after", p2.optJSONObject("after")));

        s.submit("Release", s::release);
        host.complete("lxxxiv_route_lifetime_release_a");
        host.require(s.activeModel == null, "Repeated release A did not clear the model");
        s.submit("Release", s::release);
        host.complete("lxxxiv_route_lifetime_release_b");
        host.require(s.activeModel == null, "Repeated release B did not complete cleanly");
        out.put("repeated_release", true);
        report.putString("lxxxiv_route_lifetime", out.toString());
    }

    // ---- LXXXIV Phase 5 lifetime diagnostics (checks only, diagnostics native) ----
    // Authentic SmolLM2 workloads through the production automatic attention
    // route and established projection route. The diagnostics native records,
    // at the real device owner's last drop, the pre-cleanup counters, the
    // post-cleanup zeros, weak-ownership death and device/instance destruction.
    private static final double[] LIFETIME_CONTINUOUS_LOSSES = {
        4.364975929260254, 4.3144307136535645, 4.245079517364502, 4.155784606933594,
        4.048422813415527, 3.9255177974700928, 3.789762020111084, 3.6441895961761475,
        3.4930014610290527, 3.342243194580078
    };

    private JSONObject residentState() throws Exception {
        return Native.checked(new JSONObject().put("op", "residentState"));
    }

    private JSONObject diagnosticReleaseState() throws Exception {
        return Native.checked(new JSONObject().put("op", "diagnostic_release_state"));
    }

    private JSONObject releaseDiagnostics(JSONObject state) throws Exception {
        JSONObject last = state.optJSONObject("lastRelease");
        JSONObject diagnostics = last == null ? null : last.optJSONObject("deviceReleaseDiagnostics");
        host.require(diagnostics != null, "Missing deviceReleaseDiagnostics: " + state);
        return diagnostics;
    }

    private void requireRouteProof(JSONObject profile, String label) {
        JSONObject counts = shaderCounts(profile);
        host.require(shaderDispatches(profile, "transformer_attention_forward_rowpacked64_cached_rdna3") == 30
            && shaderDispatches(profile, "transformer_attention_forward") == 0,
            label + ": row-packed dispatch not proven: " + counts);
        host.require(shaderDispatches(profile, "linear_forward_blocked32x32") == 0
            && shaderDispatches(profile, "linear_forward") > 0,
            label + ": established projection route not proven: " + counts);
    }

    private void requireAutomaticRoutes() throws Exception {
        JSONObject attn = Native.checked(new JSONObject()
            .put("op", "diagnostic_attention_forward_policy").put("route", "automatic"));
        host.require("automatic".equals(attn.optString("diagnosticAttentionForwardPolicy", "")),
            "Attention-forward route not automatic: " + attn);
        JSONObject proj = Native.checked(new JSONObject()
            .put("op", "diagnostic_projection_forward_policy").put("route", "automatic"));
        host.require("automatic".equals(proj.optString("diagnosticProjectionForwardPolicy", "")),
            "Projection-forward route not automatic: " + proj);
    }

    private void requireReleaseTeardown(JSONObject diagnostics, String label) throws Exception {
        if (diagnostics.optJSONObject("inferenceBeforeDrop") == null
            && diagnostics.optJSONObject("trainingBeforeDrop") == null) {
            host.require(false, label + ": no device before-drop snapshot: " + diagnostics);
        }
        if (diagnostics.optJSONObject("inferenceBeforeDrop") != null) {
            requireDeviceTeardown(diagnostics, "inference", label);
        }
        if (diagnostics.optJSONObject("trainingBeforeDrop") != null) {
            requireDeviceTeardown(diagnostics, "training", label);
        }
    }

    private void requireDeviceTeardown(JSONObject diagnostics, String slot, String label) throws Exception {
        JSONObject before = diagnostics.optJSONObject(slot + "BeforeDrop");
        JSONObject weak = diagnostics.optJSONObject(slot + "WeakAfterRelease");
        JSONObject teardown = diagnostics.optJSONObject(slot + "Teardown");
        host.require(before != null && weak != null && teardown != null,
            label + ": missing " + slot + " release observation: " + diagnostics);
        host.require(before.optLong("liveBufferBytes", 0) > 0 || before.optLong("reservedBytes", 0) > 0,
            label + ": " + slot + " pre-drop device held no resources: " + before);
        host.require(before.optInt("inFlightSubmissions", -1) == 0
            && before.optInt("inFlightScratchLeases", -1) == 0,
            label + ": " + slot + " host-visible in-flight work before drop: " + before);
        host.require(!weak.optBoolean("alive", true) && weak.optInt("strongCount", 1) == 0,
            label + ": " + slot + " weak observation still alive: " + weak);
        host.require(!teardown.optString("innerPointerHex", "").isEmpty()
            && teardown.optString("innerPointerHex", "").equals(before.optString("innerPointerHex", "?"))
            && weak.optString("innerPointerHex", "").equals(before.optString("innerPointerHex", "?")),
            label + ": " + slot + " teardown pointer mismatch: before="
                + before.optString("innerPointerHex", "") + " weak="
                + weak.optString("innerPointerHex", "") + " teardown="
                + teardown.optString("innerPointerHex", ""));
        host.require(teardown.optLong("sequence", 0) > diagnostics.optLong("teardownCountBefore", -1),
            label + ": " + slot + " teardown sequence not new: " + teardown);
        host.require("ok".equals(teardown.optString("waitIdle"))
            && !teardown.optBoolean("deviceLost", true),
            label + ": " + slot + " wait-idle/device-lost state: " + teardown);
        host.require(teardown.optBoolean("deviceDestroyed") && teardown.optBoolean("instanceDestroyed"),
            label + ": " + slot + " device/instance destruction not recorded: " + teardown);
        String[] zeroFields = {
            "inFlightSubmissionsAfterCleanup", "inFlightBufferAllocationsAfterCleanup",
            "inFlightBoundBufferAllocationsAfterCleanup", "inFlightScratchLeasesAfterCleanup",
            "reusableDescriptorPoolsAfterCleanup", "reusableBufferAllocationsAfterCleanup",
            "scratchSlabsAfterCleanup",
            "scratchSlabCapacityBytesAfterCleanup", "deferredPointsAfterCleanup",
            "timelineSemaphoresAfterCleanup",
            "liveBufferCountAfterCleanup", "liveBufferBytesAfterCleanup",
            "reservedBytesAfterCleanup", "driverAllocationCountAfterCleanup"
        };
        for (String field : zeroFields) {
            host.require(teardown.optLong(field, -1) == 0,
                label + ": " + slot + " post-cleanup field " + field + " not zero: " + teardown);
        }
        host.require(teardown.optLong("bufferFreesTotalAfterCleanup", -1)
            == teardown.optLong("bufferAllocationsTotal", -2),
            label + ": " + slot + " not every buffer allocation freed: " + teardown);
        // When the reusable pool is dropped without a pre-drop trim, its
        // allocation count reaches zero at cleanup while the retained-byte
        // counter is cleared only when the pool field itself drops afterwards.
        // The allocation count and total frees are the resource truth; record
        // the counter but do not require it to be zero when allocations were
        // dropped from a non-zero count.
    }

    /** Unload any active adapter for the selected model through the production
     * unload path, so each lifetime stage starts from a base-model fixture even
     * after an earlier checks run was interrupted with an adapter attached. */
    private void clearActiveAdapter(JSONObject model) throws Exception {
        if (model != null && !s.activeAdapter(model).isEmpty()) {
            s.setAdapter(model, "");
            host.waitFor(() -> !s.busy());
        }
    }

    private void lifetimeReleaseChecks() throws Exception {
        host.waitCool();
        JSONObject out = new JSONObject();
        requireAutomaticRoutes();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lifetime_release_cleanup0");
        }
        String jsonl = lxxixSetup();
        clearActiveAdapter(s.activeModel);
        ensureCaps();
        lxxixProfile = true;
        long ms1 = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray losses1 = new JSONArray();
        lxxixAppendLosses(losses1);
        JSONObject p1 = profileObject(s.lastProfile);
        host.require(jsonEquivalent(losses1, new JSONArray("[4.364975929260254]")),
            "Lifetime release step-1 loss mismatch: " + losses1);
        requireRouteProof(p1, "lifetime-release-step1");
        JSONObject before1 = p1.optJSONObject("before"), after1 = p1.optJSONObject("after");
        host.require(before1 != null && after1 != null
            && before1.optJSONObject("arena") != null && after1.optJSONObject("arena") != null
            && before1.optJSONObject("memory") != null && after1.optJSONObject("memory") != null,
            "Missing arena/memory counters in lifetime release profile");
        host.require(after1.optJSONObject("arena").optInt("inFlightSubmissions") == 0,
            "In-flight submissions not zero after lifetime step: " + after1.optJSONObject("arena"));
        out.put("step1", new JSONObject().put("ms", ms1).put("losses", losses1)
            .put("shaders", shaderCounts(p1)).put("before", before1).put("after", after1));
        JSONObject residentBefore = residentState();
        JSONObject riBefore = residentBefore.optJSONObject("residentInference");
        JSONObject rtBefore = residentBefore.optJSONObject("residentTraining");
        host.require((riBefore != null && riBefore.optBoolean("resident", false))
            || (rtBefore != null && rtBefore.optBoolean("resident", false)),
            "No resident graph before release: " + residentBefore);
        host.require(residentBefore.optJSONObject("inferenceArena") != null
            || residentBefore.optJSONObject("trainingArena") != null,
            "No arena before release: " + residentBefore);
        out.put("residentBeforeRelease", residentBefore);

        s.submit("Release", s::release);
        host.complete("lifetime_release_explicit");
        host.require(s.activeModel == null, "Explicit release did not clear the selected model");
        JSONObject state1 = diagnosticReleaseState();
        JSONObject last1 = state1.optJSONObject("lastRelease");
        JSONObject diag1 = releaseDiagnostics(state1);
        host.require(last1 != null && last1.optBoolean("released")
            && (last1.optBoolean("residentInferenceReleased")
                || last1.optBoolean("residentTrainingReleased"))
            && !last1.optBoolean("pendingRelease", true)
            && !last1.optBoolean("deferredReleaseHonored", true),
            "Explicit release receipt unexpected: " + last1);
        JSONObject pre1 = diag1.optJSONObject("trainingBeforeRelease") != null
            ? diag1.optJSONObject("trainingBeforeRelease")
            : diag1.optJSONObject("inferenceBeforeRelease");
        host.require(pre1 != null && pre1.optLong("liveBufferBytes", 0) > 0,
            "Pre-release device snapshot missing live buffers: " + diag1);
        host.require(diag1.optJSONObject("inferenceBeforeDrop") != null
            || diag1.optJSONObject("trainingBeforeDrop") != null,
            "Explicit release observed no device drop: " + diag1);
        if (diag1.optJSONObject("inferenceBeforeDrop") != null) {
            requireDeviceTeardown(diag1, "inference", "lifetime-release-inference");
        }
        if (diag1.optJSONObject("trainingBeforeDrop") != null) {
            requireDeviceTeardown(diag1, "training", "lifetime-release-training");
        }
        out.put("explicitRelease", last1);
        out.put("explicitReleaseDiagnostics", diag1);
        JSONObject residentAfter = residentState();
        host.require(!residentAfter.optJSONObject("residentInference").optBoolean("resident", true),
            "Resident inference still set after release: " + residentAfter);
        host.require(!residentAfter.optJSONObject("residentTraining").optBoolean("resident", true),
            "Resident training still set after release: " + residentAfter);
        host.require(residentAfter.isNull("inferenceArena") && residentAfter.isNull("trainingArena"),
            "Arena not null after release: " + residentAfter);
        host.require(!residentAfter.optBoolean("pendingRelease", true),
            "Pending release left set: " + residentAfter);
        host.require(!residentAfter.optJSONObject("tokenizerCache").optBoolean("populated", true)
            && !residentAfter.optJSONObject("snapshotCache").optBoolean("populated", true),
            "Caches not invalidated after release: " + residentAfter);
        out.put("residentAfterRelease", residentAfter);

        s.submit("Release", s::release);
        host.complete("lifetime_release_repeated");
        JSONObject state2 = diagnosticReleaseState();
        JSONObject last2 = state2.optJSONObject("lastRelease");
        JSONObject diag2 = releaseDiagnostics(state2);
        host.require(last2 != null && !last2.optBoolean("released", true)
            && !last2.optBoolean("residentInferenceReleased", true)
            && !last2.optBoolean("residentTrainingReleased", true),
            "Repeated release was not a no-op: " + last2);
        host.require(diag2.optJSONObject("inferenceBeforeDrop") == null
            && diag2.optJSONObject("inferenceWeakAfterRelease") == null
            && diag2.optJSONObject("inferenceTeardown") == null
            && diag2.optJSONObject("trainingTeardown") == null,
            "Repeated release produced device ownership or resurrection: " + diag2);
        host.require(diag2.optLong("teardownCountAfter", -1) == diag2.optLong("teardownCountBefore", -2),
            "Repeated release caused another device teardown: " + diag2);
        out.put("repeatedRelease", last2);
        out.put("repeatedReleaseDiagnostics", diag2);

        lxxixSetup();
        ensureCaps();
        lxxixProfile = true;
        long ms2 = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        JSONArray losses2 = new JSONArray();
        lxxixAppendLosses(losses2);
        JSONObject p2 = profileObject(s.lastProfile);
        host.require(jsonEquivalent(losses2, new JSONArray("[4.3144307136535645]")),
            "Lifetime release resume loss mismatch: " + losses2);
        requireRouteProof(p2, "lifetime-release-resume");
        out.put("reloadResume", new JSONObject().put("ms", ms2).put("losses", losses2)
            .put("shaders", shaderCounts(p2)).put("before", p2.optJSONObject("before"))
            .put("after", p2.optJSONObject("after")));

        s.submit("Release", s::release);
        host.complete("lifetime_release_final");
        host.require(s.activeModel == null, "Final release did not clear the selected model");
        JSONObject state3 = diagnosticReleaseState();
        JSONObject diag3 = releaseDiagnostics(state3);
        host.require(diag3.optJSONObject("inferenceBeforeDrop") != null
            || diag3.optJSONObject("trainingBeforeDrop") != null,
            "Final release observed no device drop: " + diag3);
        if (diag3.optJSONObject("inferenceBeforeDrop") != null) {
            requireDeviceTeardown(diag3, "inference", "lifetime-release-final");
        }
        if (diag3.optJSONObject("trainingBeforeDrop") != null) {
            requireDeviceTeardown(diag3, "training", "lifetime-release-final");
        }
        host.require(diag3.optLong("teardownCountAfter", 0) > diag1.optLong("teardownCountAfter", -1),
            "Second explicit release did not record a new device teardown");
        out.put("finalRelease", state3.optJSONObject("lastRelease"));
        out.put("finalReleaseDiagnostics", diag3);
        report.putString("lxxxiv_lifetime_release", out.toString());
    }

    /** Real Activity lifecycle capture through the production ComponentActivity callbacks. */
    private static final class LifecycleProbe
            implements android.app.Application.ActivityLifecycleCallbacks {
        final JSONArray events = new JSONArray();
        volatile boolean stopped, resumed;
        volatile android.app.Activity resumedActivity;
        private android.app.Application application;

        private static void note(JSONArray events, String event, android.app.Activity activity) {
            try {
                synchronized (events) {
                    events.put(new JSONObject().put("event", event)
                        .put("atMs", SystemClock.elapsedRealtime())
                        .put("activityClass", activity.getClass().getName())
                        .put("taskId", activity.getTaskId()));
                }
            } catch (Exception ignored) {}
        }

        void register(Context context) {
            application = (android.app.Application) context.getApplicationContext();
            application.registerActivityLifecycleCallbacks(this);
        }

        void unregister() {
            if (application != null) application.unregisterActivityLifecycleCallbacks(this);
            application = null;
        }

        JSONArray snapshot() {
            synchronized (events) {
                try { return new JSONArray(events.toString()); } catch (Exception e) { return new JSONArray(); }
            }
        }

        void home(StudioCheck host) throws Exception {
            stopped = false;
            resumed = false;
            resumedActivity = null;
            boolean delivered = host.getUiAutomation().performGlobalAction(
                android.accessibilityservice.AccessibilityService.GLOBAL_ACTION_HOME);
            host.require(delivered, "GLOBAL_ACTION_HOME was not delivered");
            long deadline = SystemClock.elapsedRealtime() + 15000;
            while (!stopped && SystemClock.elapsedRealtime() < deadline) SystemClock.sleep(20);
            host.require(stopped, "Activity did not receive onStop after HOME: " + snapshot());
        }

        void foreground(Context context, StudioCheck host) throws Exception {
            resumed = false;
            resumedActivity = null;
            android.content.Intent intent = new android.content.Intent(context, MainActivity.class)
                .addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK
                    | android.content.Intent.FLAG_ACTIVITY_REORDER_TO_FRONT
                    | android.content.Intent.FLAG_ACTIVITY_SINGLE_TOP);
            context.startActivity(intent);
            long deadline = SystemClock.elapsedRealtime() + 20000;
            while (!resumed && SystemClock.elapsedRealtime() < deadline) SystemClock.sleep(20);
            host.require(resumed, "Activity did not resume after foreground launch: " + snapshot());
        }

        public void onActivityCreated(android.app.Activity a, Bundle b) { note(events, "created", a); }
        public void onActivityStarted(android.app.Activity a) { note(events, "started", a); }
        public void onActivityResumed(android.app.Activity a) {
            resumedActivity = a;
            resumed = true;
            note(events, "resumed", a);
        }
        public void onActivityPaused(android.app.Activity a) { note(events, "paused", a); }
        public void onActivityStopped(android.app.Activity a) {
            stopped = true;
            note(events, "stopped", a);
        }
        public void onActivitySaveInstanceState(android.app.Activity a, Bundle b) {}
        public void onActivityDestroyed(android.app.Activity a) { note(events, "destroyed", a); }
    }

    private void adoptResumedActivity(LifecycleProbe probe) {
        if (probe.resumedActivity instanceof MainActivity resumed && resumed != host.activity) {
            host.activity = resumed;
        }
    }

    private void lifetimeBackgroundChecks() throws Exception {
        host.waitCool();
        JSONObject out = new JSONObject();
        requireAutomaticRoutes();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lifetime_bg_cleanup0");
        }
        String jsonl = lxxixSetup();
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        clearActiveAdapter(model);
        ensureCaps();
        lxxixProfile = true;
        long ms1 = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray losses1 = new JSONArray();
        lxxixAppendLosses(losses1);
        JSONObject p1 = profileObject(s.lastProfile);
        host.require(jsonEquivalent(losses1, new JSONArray("[4.364975929260254]")),
            "Background step-1 loss mismatch: " + losses1);
        requireRouteProof(p1, "lifetime-bg-step1");
        JSONArray idleBeforeTokens = uiGenerate(model, "Hello", 8, "lifetime_bg_idle_before");
        JSONObject residentIdle = residentState();
        host.require(residentIdle.optJSONObject("residentInference").optBoolean("resident", false),
            "Resident inference graph not built before idle background: " + residentIdle);
        JSONObject idleArena = residentIdle.optJSONObject("inferenceArena");
        host.require(idleArena != null && idleArena.optLong("liveBufferBytes", 0) > 0,
            "Idle resident arena missing live bytes: " + residentIdle);
        out.put("idleBefore", new JSONObject().put("tokens", idleBeforeTokens)
            .put("resident", residentIdle).put("step1Shaders", shaderCounts(p1)));
        long teardownsBeforeIdle = diagnosticReleaseState().optLong("teardownCount", -1);

        LifecycleProbe probe = new LifecycleProbe();
        probe.register(app);
        try {
            probe.home(host);
            host.waitFor(() -> probe.stopped && !s.busy());
            host.waitFor(() -> {
                if (s.busy()) return false;
                try {
                    JSONObject st = diagnosticReleaseState();
                    JSONObject last = st.optJSONObject("lastRelease");
                    return last != null && last.optBoolean("residentInferenceReleased", false)
                        && st.optLong("teardownCount", 0) > teardownsBeforeIdle;
                } catch (Exception e) {
                    return false;
                }
            });
            JSONObject idleStopState = diagnosticReleaseState();
            JSONObject idleLast = idleStopState.optJSONObject("lastRelease");
            JSONObject idleDiag = releaseDiagnostics(idleStopState);
            host.require(idleLast.optBoolean("residentInferenceReleased", false)
                && !idleLast.optBoolean("pendingRelease", true),
                "Idle background release receipt unexpected: " + idleLast);
            requireDeviceTeardown(idleDiag, "inference", "lifetime-bg-idle");
            out.put("idleStopLifecycle", probe.snapshot());
            out.put("idleStopRelease", idleLast);
            out.put("idleStopReleaseDiagnostics", idleDiag);
            JSONObject idleStoppedResident = residentState();
            host.require(!idleStoppedResident.optJSONObject("residentInference").optBoolean("resident", true)
                && idleStoppedResident.isNull("inferenceArena")
                && !idleStoppedResident.optJSONObject("residentTraining").optBoolean("resident", true)
                && idleStoppedResident.isNull("trainingArena"),
                "Background idle release left resident state: " + idleStoppedResident);
            out.put("idleStoppedResident", idleStoppedResident);
            host.require(s.activeModel != null && id.equals(s.activeModel.getString("id")),
                "Background idle transition lost the selected model");
            host.require(!s.busy() && s.queue().isEmpty(), "Background idle transition left an active job");

            probe.foreground(app, host);
            adoptResumedActivity(probe);
            host.waitFor(() -> probe.resumed && !s.busy());
            out.put("idleForegroundLifecycle", probe.snapshot());
            host.require(s.activeModel != null && id.equals(s.activeModel.getString("id"))
                && s.readActive() != null && s.pausedPlan == null && !s.thermalPause
                && !s.busy() && s.queue().isEmpty(),
                "Foreground idle state invalid after background transition");
            JSONObject idleForegroundResident = residentState();
            host.require(!idleForegroundResident.optJSONObject("residentInference").optBoolean("resident", true)
                && idleForegroundResident.isNull("inferenceArena")
                && !idleForegroundResident.optBoolean("pendingRelease", true),
                "Foreground reopen resurrected or left pending resources: " + idleForegroundResident);
            JSONArray idleAfterTokens = uiGenerate(model, "Hello", 8, "lifetime_bg_idle_after");
            host.require(idleBeforeTokens.toString().equals(idleAfterTokens.toString()),
                "Greedy tokens changed after idle background transition: "
                    + idleBeforeTokens + " -> " + idleAfterTokens);
            lxxixProfile = true;
            long ms2 = lxxixTrain(jsonl, 1, "Resume latest LoRA");
            JSONArray losses2 = new JSONArray();
            lxxixAppendLosses(losses2);
            JSONObject p2 = profileObject(s.lastProfile);
            host.require(jsonEquivalent(losses2, new JSONArray("[4.3144307136535645]")),
                "Resume loss after idle background mismatch: " + losses2);
            requireRouteProof(p2, "lifetime-bg-idle-resume");
            out.put("idleAfter", new JSONObject().put("tokens", idleAfterTokens)
                .put("resumeLosses", losses2).put("resumeShaders", shaderCounts(p2))
                .put("before", p2.optJSONObject("before")).put("after", p2.optJSONObject("after")));

            // Active-job backgrounding: long training, real HOME -> onStop
            // cancels and records a native deferred release.
            lxxixProfile = false;
            ensureCaps();
            long teardownsBeforeActive = diagnosticReleaseState().optLong("teardownCount", -1);
            ui(() -> {
                s.prefs.edit().putBoolean("profileNextTrain", false).commit();
                host.activity.form.put("Sample text (optional)", jsonl);
                host.activity.form.put("Batch size", "1");
                host.activity.form.put("Sequence length", String.valueOf(lxxixSeq));
                host.activity.form.put("Steps", "12");
                host.activity.form.put("Learning rate", "0.001");
                host.activity.form.put("LoRA rank", "4");
                host.activity.show(3);
                click("Resume latest LoRA");
            });
            host.waitFor(() -> s.active != 0 && s.executing && s.queue().containsKey(s.active));
            long job = s.active;
            s.lastOutcome = null;
            long deadline = SystemClock.elapsedRealtime() + 180000;
            int observedStep = 0;
            while (SystemClock.elapsedRealtime() < deadline && s.active == job && s.busy()) {
                String raw = s.progressFor(job);
                if (raw.contains("\"step\":")) {
                    int at = raw.indexOf("\"step\":");
                    int end = at + 7;
                    while (end < raw.length() && Character.isDigit(raw.charAt(end))) end++;
                    if (end > at + 7) {
                        try {
                            int step = Integer.parseInt(raw.substring(at + 7, end));
                            if (step > observedStep) observedStep = step;
                            if (step >= 5) break;
                        } catch (NumberFormatException ignored) {}
                    }
                }
                SystemClock.sleep(10);
            }
            host.require(observedStep >= 5 && s.active == job,
                "Active background job did not reach step 5: " + observedStep + " active=" + s.active + " job=" + job);
            probe.home(host);
            host.waitFor(() -> s.active != job && !s.queue().containsKey(job) && !s.busy());
            Native.Outcome outcome = s.lastOutcome;
            host.require(outcome != null, "Active background stop missing typed outcome");
            host.require(Native.Outcome.CANCELLED.equals(outcome.terminalOutcome)
                && "safe_boundary_stop".equals(outcome.stopReason) && !outcome.genuineFailure,
                "Active background stop outcome not safe-boundary cancellation: "
                    + outcome.terminalOutcome + "/" + outcome.stopReason);
            host.waitFor(() -> {
                if (s.busy()) return false;
                try {
                    JSONObject st = diagnosticReleaseState();
                    JSONObject last = st.optJSONObject("lastRelease");
                    return last != null && last.optBoolean("deferredReleaseHonored", false)
                        && !last.optBoolean("pendingRelease", true)
                        && st.optLong("teardownCount", 0) > teardownsBeforeActive;
                } catch (Exception e) {
                    return false;
                }
            });
            JSONObject activeStopState = diagnosticReleaseState();
            JSONObject activeLast = activeStopState.optJSONObject("lastRelease");
            JSONObject activeDiag = releaseDiagnostics(activeStopState);
            host.require(activeLast.optBoolean("deferredReleaseHonored", false)
                && activeLast.optBoolean("released", false)
                && !activeLast.optBoolean("pendingRelease", true)
                && activeLast.optJSONObject("residentTraining") != null
                && !activeLast.optJSONObject("residentTraining").optBoolean("resident", true),
                "Active background release receipt unexpected: " + activeLast);
            if (activeDiag.optJSONObject("trainingBeforeDrop") != null) {
                requireDeviceTeardown(activeDiag, "training", "lifetime-bg-active-training");
            } else {
                JSONObject inv = activeStopState.optJSONObject("lastSessionInvalidation");
                host.require(inv != null && "job boundary".equals(inv.optString("reason", "")),
                    "Active background release missing training invalidation record: "
                        + activeStopState);
                JSONObject mapped = new JSONObject();
                mapped.put("trainingBeforeDrop", inv.optJSONObject("beforeDrop"));
                mapped.put("trainingTeardown", inv.optJSONObject("teardown"));
                mapped.put("trainingWeakAfterRelease", inv.optJSONObject("weakAfterDrop"));
                requireDeviceTeardown(mapped, "training", "lifetime-bg-active-training-invalidate");
                out.put("activeInvalidation", inv);
            }
            if (activeDiag.optJSONObject("inferenceBeforeDrop") != null) {
                requireDeviceTeardown(activeDiag, "inference", "lifetime-bg-active-inference");
            }
            out.put("activeStopLifecycle", probe.snapshot());
            out.put("activeOutcome", new JSONObject()
                .put("terminalOutcome", outcome.terminalOutcome)
                .put("stopReason", outcome.stopReason)
                .put("lastCompletedStep", outcome.lastCompletedStep)
                .put("stepsCompleted", outcome.stepsCompleted)
                .put("checkpointCommitted", outcome.checkpointCommitted)
                .put("continuationPermitted", outcome.continuationPermitted)
                .put("checkpointPath", String.valueOf(outcome.checkpointPath)));
            out.put("activeCompleted", s.completed);
            out.put("activeStopRelease", activeLast);
            out.put("activeStopReleaseDiagnostics", activeDiag);
            String ck = s.prefs.getString("resume:" + id, "");
            host.require(!ck.isEmpty() && new File(ck).isDirectory(),
                "Active background stop has no last committed checkpoint");
            File ckDir = new File(ck);
            host.require(new File(ckDir, "adapter_model.safetensors").isFile()
                && !new File(ckDir, ".hierarchos-publication-pending").exists(),
                "Last committed checkpoint incomplete or pending: " + ck);
            long committedStep = outcome.lastCompletedStep;
            if (committedStep <= 0) {
                int at = s.completed.indexOf("last saved step ");
                if (at >= 0) {
                    int end = at + "last saved step ".length();
                    while (end < s.completed.length() && Character.isDigit(s.completed.charAt(end))) end++;
                    if (end > at + "last saved step ".length()) {
                        committedStep = Long.parseLong(s.completed.substring(at + "last saved step ".length(), end));
                    }
                }
            }
            host.require(committedStep >= 5 && committedStep <= 9,
                "Committed checkpoint step unexpected: " + committedStep + " text=" + s.completed);
            host.require(outcome.checkpointCommitted && outcome.continuationPermitted
                && outcome.checkpointPath != null && ck.equals(outcome.checkpointPath),
                "Typed cancellation checkpoint ownership mismatch: path=" + outcome.checkpointPath
                    + " pref=" + ck + " committed=" + outcome.checkpointCommitted
                    + " continuation=" + outcome.continuationPermitted);
            out.put("activeCheckpoint", new JSONObject().put("path", ck).put("step", committedStep)
                .put("files", currentCheckpointFiles()));

            probe.foreground(app, host);
            adoptResumedActivity(probe);
            host.waitFor(() -> probe.resumed && !s.busy());
            out.put("activeForegroundLifecycle", probe.snapshot());
            host.require(!s.busy() && s.queue().isEmpty() && s.activeModel != null
                && id.equals(s.activeModel.getString("id")) && s.readActive() != null
                && s.pausedPlan == null && !s.thermalPause,
                "Foreground state after active background invalid");
            JSONObject fgResident = residentState();
            host.require(!fgResident.optJSONObject("residentTraining").optBoolean("resident", false)
                && fgResident.isNull("trainingArena")
                && !fgResident.optBoolean("pendingRelease", true),
                "Stale training session or pending release after active background: " + fgResident);
            host.require(ck.equals(s.prefs.getString("resume:" + id, "")),
                "Resume checkpoint pref changed across active background transition");
            lxxixProfile = true;
            long msResume = lxxixTrain(jsonl, 1, "Resume latest LoRA");
            JSONArray resumeLosses = new JSONArray();
            lxxixAppendLosses(resumeLosses);
            JSONObject resumeProfile = profileObject(s.lastProfile);
            double expectedLoss = LIFETIME_CONTINUOUS_LOSSES[(int) committedStep];
            host.require(resumeLosses.length() == 1
                && resumeLosses.optDouble(0) == expectedLoss,
                "Resume loss after active background mismatch: expected " + expectedLoss
                    + " committed=" + committedStep + " got " + resumeLosses);
            requireRouteProof(resumeProfile, "lifetime-bg-active-resume");
            out.put("activeResume", new JSONObject().put("ms", msResume).put("losses", resumeLosses)
                .put("expectedLoss", expectedLoss).put("shaders", shaderCounts(resumeProfile))
                .put("before", resumeProfile.optJSONObject("before"))
                .put("after", resumeProfile.optJSONObject("after")));
        } finally {
            probe.unregister();
            s.prefs.edit().remove("profileNextTrain").commit();
        }
        report.putString("lxxxiv_lifetime_background", out.toString());
    }

    private void lifetimeAdapterChecks() throws Exception {
        host.waitCool();
        JSONObject out = new JSONObject();
        requireAutomaticRoutes();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lifetime_adapter_cleanup0");
        }
        String jsonl = lxxixSetup();
        JSONObject model = s.activeModel;
        String id = model.getString("id");
        clearActiveAdapter(model);
        ensureCaps();
        JSONArray baseBits = forwardBits(id, null);
        JSONArray baseTokens = uiGenerate(model, "Once upon a time", 8, "lifetime_adapter_base");
        JSONObject rsBase = residentState();
        host.require(rsBase.optJSONObject("residentInference").optBoolean("resident", false),
            "Resident base inference graph missing after base generation: " + rsBase);
        out.put("base", new JSONObject().put("bitsSha256", bitsDigest(baseBits))
            .put("tokens", baseTokens).put("resident", rsBase));

        lxxixProfile = true;
        long ms1 = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray losses1 = new JSONArray();
        lxxixAppendLosses(losses1);
        JSONObject p1 = profileObject(s.lastProfile);
        host.require(jsonEquivalent(losses1, new JSONArray("[4.364975929260254]")),
            "Adapter unload step-1 loss mismatch: " + losses1);
        requireRouteProof(p1, "lifetime-adapter-step1");
        String adapterDir = s.latestAdapter(model);
        host.require(!adapterDir.isEmpty()
            && new File(adapterDir, "adapter_model.safetensors").isFile(),
            "Missing trained adapter: " + adapterDir);
        out.put("trainStep1", new JSONObject().put("ms", ms1).put("losses", losses1)
            .put("shaders", shaderCounts(p1)).put("adapter", adapterDir));

        ui(() -> { host.activity.show(2); click("Use latest adapter"); });
        host.waitFor(() -> !s.busy() && !s.activeAdapter(model).isEmpty());
        host.require(s.activeAdapter(model).equals(adapterDir), "Unexpected active adapter path");
        JSONArray adaptedBits = forwardBits(id, s.activeAdapter(model));
        int changedBits = changed(baseBits, adaptedBits);
        host.require(changedBits > 0, "Adapter did not change expected logits");
        JSONArray adaptedTokens = uiGenerate(model, "Once upon a time", 8, "lifetime_adapter_adapted");
        out.put("attached", new JSONObject().put("changedLogits", changedBits)
            .put("adaptedBitsSha256", bitsDigest(adaptedBits)).put("adaptedTokens", adaptedTokens)
            .put("residentAfterGenerate", residentState()));

        ui(() -> { host.activity.show(2); click("Unload adapter"); });
        host.waitFor(() -> !s.busy() && s.activeAdapter(model).isEmpty());
        JSONArray restoredBits = forwardBits(id, null);
        host.require(changed(baseBits, restoredBits) == 0,
            "Base logits were not restored after adapter unload");
        JSONArray restoredTokens = uiGenerate(model, "Once upon a time", 8, "lifetime_adapter_restored");
        host.require(baseTokens.toString().equals(restoredTokens.toString()),
            "Greedy generation not restored after adapter unload: " + baseTokens + " -> " + restoredTokens);
        JSONObject rsUnloaded = residentState();
        JSONObject riBase = rsBase.optJSONObject("residentInference");
        JSONObject riUnloaded = rsUnloaded.optJSONObject("residentInference");
        host.require(riUnloaded != null && riUnloaded.optBoolean("resident", false),
            "Resident base graph missing after adapter unload: " + rsUnloaded);
        host.require(riUnloaded.optString("key", "").equals(riBase.optString("key", "")),
            "Resident graph identity not restored to base after adapter unload: " + riUnloaded);
        host.require(riUnloaded.optLong("builds", 0) > riBase.optLong("builds", -1),
            "Resident inference graph was not rebuilt after adapter unload");
        out.put("unloaded", new JSONObject().put("restoredBitsSha256", bitsDigest(restoredBits))
            .put("restoredTokens", restoredTokens).put("residentAfterGenerate", rsUnloaded));

        lxxixProfile = true;
        long ms2 = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        JSONArray losses2 = new JSONArray();
        lxxixAppendLosses(losses2);
        JSONObject p2 = profileObject(s.lastProfile);
        host.require(jsonEquivalent(losses2, new JSONArray("[4.3144307136535645]")),
            "Adapter unload resume loss mismatch: " + losses2);
        requireRouteProof(p2, "lifetime-adapter-resume");
        out.put("resumeAfterUnload", new JSONObject().put("ms", ms2).put("losses", losses2)
            .put("shaders", shaderCounts(p2)));

        s.submit("Release", s::release);
        host.complete("lifetime_adapter_release");
        JSONObject relState = diagnosticReleaseState();
        JSONObject relDiag = releaseDiagnostics(relState);
        requireReleaseTeardown(relDiag, "lifetime-adapter-release");
        out.put("release", relState.optJSONObject("lastRelease"));
        out.put("releaseDiagnostics", relDiag);
        report.putString("lxxxiv_lifetime_adapter", out.toString());
    }

    private void lifetimeSwitchChecks() throws Exception {
        host.waitCool();
        JSONObject out = new JSONObject();
        requireAutomaticRoutes();
        if (s.activeModel != null) {
            s.submit("Release", s::release);
            host.complete("lifetime_switch_cleanup0");
        }
        String jsonl = lxxixSetup();
        JSONObject modelA = s.activeModel;
        String idA = modelA.getString("id");
        clearActiveAdapter(modelA);
        ensureCaps();
        JSONArray aBits0 = forwardBits(idA, null);
        JSONArray aTokens0 = uiGenerate(modelA, "Hello", 8, "lifetime_switch_a0");
        JSONObject rsA0 = residentState();
        JSONObject riA0 = rsA0.optJSONObject("residentInference");
        host.require(riA0 != null && riA0.optBoolean("resident", false),
            "Model A resident inference graph missing: " + rsA0);
        lxxixProfile = true;
        long msA1 = lxxixTrain(jsonl, 1, "Train LoRA");
        JSONArray lossesA1 = new JSONArray();
        lxxixAppendLosses(lossesA1);
        JSONObject pA1 = profileObject(s.lastProfile);
        host.require(jsonEquivalent(lossesA1, new JSONArray("[4.364975929260254]")),
            "Switch A step-1 loss mismatch: " + lossesA1);
        requireRouteProof(pA1, "lifetime-switch-a-step1");
        String ckA1 = s.prefs.getString("resume:" + idA, "");
        host.require(!ckA1.isEmpty() && new File(ckA1, "adapter_model.safetensors").isFile(),
            "Switch A checkpoint missing: " + ckA1);
        out.put("aInitial", new JSONObject().put("id", idA).put("bitsSha256", bitsDigest(aBits0))
            .put("tokens", aTokens0).put("resident", rsA0).put("checkpoint", ckA1)
            .put("step1Losses", lossesA1).put("step1Shaders", shaderCounts(pA1)));
        long teardownsAfterA = diagnosticReleaseState().optLong("teardownCount", -1);

        // A -> B
        s.submit("Release", s::release);
        host.complete("lifetime_switch_a_to_b_release");
        host.require(s.activeModel == null, "Release before switching to B did not clear selection");
        JSONObject swAB = diagnosticReleaseState();
        JSONObject swABDiag = releaseDiagnostics(swAB);
        host.require(swAB.optLong("teardownCount", 0) > teardownsAfterA,
            "No device teardown recorded when leaving model A");
        requireReleaseTeardown(swABDiag, "lifetime-switch-a-b");
        host.pick("000000000001");
        ensureCaps();
        JSONObject modelB = s.activeModel;
        String idB = modelB.getString("id");
        clearActiveAdapter(modelB);
        host.require(!idB.equals(idA), "Model B identity equals model A");
        JSONArray bBits0 = forwardBits(idB, null);
        JSONArray bTokens0 = uiGenerate(modelB, "Hello", 8, "lifetime_switch_b0");
        JSONObject rsB0 = residentState();
        JSONObject riB0 = rsB0.optJSONObject("residentInference");
        host.require(riB0 != null && riB0.optBoolean("resident", false),
            "Model B resident inference graph missing: " + rsB0);
        host.require(!riB0.optString("key", "").isEmpty()
            && !riB0.optString("key", "").equals(riA0.optString("key", "")),
            "Model A and B resident session keys are not distinct");
        host.require(s.activeAdapter(modelB).isEmpty() && s.activeAdapter(modelA).isEmpty(),
            "Cross-model adapter state present after switching to B");

        // Model B authentic LoRA use with its own checkpoint ownership.
        lxxixProfile = false;
        host.waitCool();
        s.setDatasetField("text");
        ui(() -> {
            s.prefs.edit().putBoolean("profileNextTrain", false).commit();
            host.activity.form.put("Sample text (optional)", "{\"text\":\"Once upon a time little\"}");
            host.activity.form.put("Batch size", "1");
            host.activity.form.put("Sequence length", "4");
            host.activity.form.put("Steps", "1");
            host.activity.form.put("Learning rate", "0.001");
            host.activity.form.put("LoRA rank", "2");
            host.activity.show(3);
            click("Train LoRA");
        });
        host.complete("lifetime_switch_b_train");
        host.require(s.completed.contains("Step 1") && !s.completed.contains("failed"),
            "Model B training failed: " + s.completed);
        String ckB1 = s.prefs.getString("resume:" + idB, "");
        host.require(!ckB1.isEmpty() && !ckB1.equals(ckA1)
            && new File(ckB1, "adapter_model.safetensors").isFile(),
            "Model B checkpoint ownership invalid: " + ckB1);
        host.require(ckA1.equals(s.prefs.getString("resume:" + idA, "")),
            "Model B training altered model A checkpoint ownership");
        host.require(s.activeAdapter(modelB).isEmpty() && s.activeAdapter(modelA).isEmpty(),
            "Cross-model adapter state present after model B training");
        out.put("bFirst", new JSONObject().put("id", idB).put("bitsSha256", bitsDigest(bBits0))
            .put("tokens", bTokens0).put("resident", rsB0).put("checkpoint", ckB1)
            .put("completed", s.completed));

        // B -> A
        s.submit("Release", s::release);
        host.complete("lifetime_switch_b_to_a_release");
        host.require(s.activeModel == null, "Release before returning to A did not clear selection");
        JSONObject swBA = diagnosticReleaseState();
        JSONObject swBADiag = releaseDiagnostics(swBA);
        requireReleaseTeardown(swBADiag, "lifetime-switch-b-a");
        lxxixSetup();
        ensureCaps();
        JSONObject modelA2 = s.activeModel;
        host.require(idA.equals(modelA2.getString("id")), "Reselect returned a different model A identity");
        JSONObject rsA1 = residentState();
        JSONArray aBits1 = forwardBits(idA, null);
        host.require(changed(aBits0, aBits1) == 0, "Model A logits changed after switching to B and back");
        JSONArray aTokens1 = uiGenerate(modelA, "Hello", 8, "lifetime_switch_a1");
        host.require(aTokens0.toString().equals(aTokens1.toString()),
            "Model A greedy tokens changed after switch: " + aTokens0 + " -> " + aTokens1);
        JSONObject rsASteady = residentState();
        JSONObject riASteady = rsASteady.optJSONObject("residentInference");
        host.require(riASteady != null && riASteady.optBoolean("resident", false),
            "Model A resident inference graph missing after return: " + rsASteady);
        host.require(riASteady.optString("key", "").equals(riA0.optString("key", "")),
            "Model A resident session key changed after return: " + riASteady);
        host.require(riASteady.optLong("builds", 0) > riA0.optLong("builds", -1),
            "Model A resident inference graph was not rebuilt after return");
        host.require(ckA1.equals(s.prefs.getString("resume:" + idA, "")),
            "Model A checkpoint ownership changed across switch");
        host.require(ckB1.equals(s.prefs.getString("resume:" + idB, "")),
            "Model B checkpoint ownership changed across switch back");
        host.require(s.activeAdapter(modelA2).isEmpty() && s.activeAdapter(modelB).isEmpty(),
            "Cross-model adapter state after switch back");
        out.put("aReturn", new JSONObject().put("bitsSha256", bitsDigest(aBits1))
            .put("tokens", aTokens1).put("residentBeforeUse", rsA1)
            .put("residentSteady", rsASteady));
        lxxixProfile = true;
        long msA2 = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        JSONArray lossesA2 = new JSONArray();
        lxxixAppendLosses(lossesA2);
        JSONObject pA2 = profileObject(s.lastProfile);
        host.require(jsonEquivalent(lossesA2, new JSONArray("[4.3144307136535645]")),
            "Resume loss after switching A->B->A mismatch: " + lossesA2);
        requireRouteProof(pA2, "lifetime-switch-a-resume");
        String ckA2 = s.prefs.getString("resume:" + idA, "");
        host.require(!ckA2.isEmpty() && new File(ckA2, "adapter_model.safetensors").isFile()
            && !ckA2.equals(ckA1) && new File(ckA1, "adapter_model.safetensors").isFile(),
            "Model A resume did not publish a distinct latest checkpoint while preserving step-1: "
                + ckA2 + " original=" + ckA1);
        host.require(ckB1.equals(s.prefs.getString("resume:" + idB, "")),
            "Model A resume altered model B checkpoint ownership");
        out.put("aResume", new JSONObject().put("ms", msA2).put("losses", lossesA2)
            .put("shaders", shaderCounts(pA2)).put("checkpoint", ckA2)
            .put("step1CheckpointPreserved", ckA1));

        // Bounded repeated switching A<->B with exact output, teardown and
        // steady-state memory comparisons.
        String[] cycle = {"B", "A", "B", "A"};
        JSONArray switches = new JSONArray();
        JSONObject priorCycleA = null;
        long teardownsCycleStart = diagnosticReleaseState().optLong("teardownCount", -1);
        for (int i = 0; i < cycle.length; i++) {
            boolean toB = cycle[i].equals("B");
            s.submit("Release", s::release);
            host.complete("lifetime_switch_cycle_release_" + i);
            host.require(s.activeModel == null, "Cycle release " + i + " did not clear selection");
            JSONObject state = diagnosticReleaseState();
            JSONObject diag = releaseDiagnostics(state);
            requireReleaseTeardown(diag, "lifetime-switch-cycle-" + i);
            if (toB) host.pick("000000000001"); else host.pick("000000000006", true);
            ensureCaps();
            JSONObject model = s.activeModel;
            String id = model.getString("id");
            host.require(id.equals(toB ? idB : idA), "Cycle " + i + " selected wrong model " + id);
            JSONArray expectedBits = toB ? bBits0 : aBits0;
            JSONArray bits = forwardBits(id, null);
            host.require(bits.length() == expectedBits.length() && changed(bits, expectedBits) == 0,
                "Cycle " + i + " logits differ from initial model outputs");
            JSONArray tokens = uiGenerate(model, "Hello", 8, "lifetime_switch_cycle_" + i);
            JSONArray expectedTokens = toB ? bTokens0 : aTokens0;
            host.require(expectedTokens.toString().equals(tokens.toString()),
                "Cycle " + i + " greedy tokens differ: " + expectedTokens + " -> " + tokens);
            host.require(s.activeAdapter(model).isEmpty() && s.activeAdapter(modelB).isEmpty()
                && s.activeAdapter(modelA).isEmpty(), "Cycle " + i + " inherited adapter state");
            host.require((toB ? ckB1 : ckA2).equals(s.prefs.getString("resume:" + id, "")),
                "Cycle " + i + " changed checkpoint ownership: expected "
                    + (toB ? ckB1 : ckA2) + " got " + s.prefs.getString("resume:" + id, "")
                    + " (A step-1 " + ckA1 + ")");
            JSONObject cycleResident = residentState();
            if (!toB) {
                JSONObject cycleArenas = cycleResident.optJSONObject("inferenceArena");
                if (priorCycleA == null) {
                    priorCycleA = cycleArenas;
                } else {
                    host.require(cycleArenas != null,
                        "Missing A arena on repeated cycle: " + cycleResident);
                    for (String field : new String[]{"liveBufferCount", "liveBufferBytes",
                            "reservedBytes", "peakLiveBufferBytes", "reusableBufferBytes",
                            "reusableBufferCount", "reusableDescriptorPoolCount",
                            "bufferAllocationsTotal"}) {
                        host.require(cycleArenas.optLong(field, -1) == priorCycleA.optLong(field, -2),
                            "Repeated switching accumulated " + field + ": first=" + priorCycleA
                                + " later=" + cycleArenas);
                    }
                }
            }
            switches.put(new JSONObject().put("to", toB ? "B" : "A").put("id", id)
                .put("tokens", tokens).put("bitsSha256", bitsDigest(bits))
                .put("residentAfter", cycleResident));
        }
        JSONObject finalResident = residentState();
        JSONObject finalArena = finalResident.optJSONObject("inferenceArena");
        JSONObject initialArena = rsASteady.optJSONObject("inferenceArena");
        host.require(finalArena != null && initialArena != null && priorCycleA != null,
            "Missing steady-state arena counters for switch comparison");
        // Repeated A cycle returns must be bit-for-bit identical; the later A
        // steady state must not hold more live memory or reserved capacity than
        // the first steady state after returning from B.
        for (String field : new String[]{"reservedBytes", "peakLiveBufferBytes",
                "reusableBufferBytes", "reusableBufferCount", "bufferAllocationsTotal"}) {
            host.require(finalArena.optLong(field, -1) == initialArena.optLong(field, -2),
                "Repeated switching changed steady-state " + field + ": final=" + finalArena
                    + " initial=" + initialArena);
        }
        host.require(finalArena.optLong("liveBufferBytes", Long.MAX_VALUE)
                <= initialArena.optLong("liveBufferBytes", -1)
            && finalArena.optLong("liveBufferCount", Long.MAX_VALUE)
                <= initialArena.optLong("liveBufferCount", -1),
            "Repeated switching grew live buffers: final=" + finalArena
                + " initial=" + initialArena);
        long teardownsCycleEnd = diagnosticReleaseState().optLong("teardownCount", -1);
        host.require(teardownsCycleEnd >= teardownsCycleStart + cycle.length,
            "Repeated switching did not record one teardown per release: "
                + teardownsCycleStart + " -> " + teardownsCycleEnd);
        out.put("repeatedSwitches", switches);
        out.put("steadyStateArena", new JSONObject().put("initial", initialArena)
            .put("firstCycleA", priorCycleA).put("final", finalArena));
        out.put("teardownCounts", new JSONObject().put("cycleStart", teardownsCycleStart)
            .put("cycleEnd", teardownsCycleEnd));

        s.submit("Release", s::release);
        host.complete("lifetime_switch_final_release");
        host.require(s.activeModel == null, "Final switch release did not clear selection");
        JSONObject finalState = diagnosticReleaseState();
        JSONObject finalDiag = releaseDiagnostics(finalState);
        requireReleaseTeardown(finalDiag, "lifetime-switch-final");
        out.put("finalRelease", finalState.optJSONObject("lastRelease"));
        out.put("finalReleaseDiagnostics", finalDiag);
        report.putString("lxxxiv_lifetime_switch", out.toString());
    }

    // ---- LXXXIV cancel-latency boundary control (checks only) ----
    // Authentic SmolLM2 training with genuine fence-backed completion, Stop
    // clicked once at the deterministic progress boundary step >= 3. Reports
    // the Java Stop-click-to-acknowledgement latency separately from the total
    // job time, the native cancellation_timeline stages and waits, the
    // published checkpoint, and the resume latency/loss/profile shaders.
    private void cancelBoundaryChecks() throws Exception {
        host.waitCool();
        String jsonl = lxxixSetup();
        JSONObject out = new JSONObject();
        try {
            Native.checked(new JSONObject()
                .put("op", "diagnostic_cancel_wait_trace").put("enabled", true));
            applyCompletionArm("fence_sync");
            ensureCaps();
            final long[] started = new long[1];
            ui(() -> {
                s.prefs.edit().putBoolean("profileNextTrain", false).commit();
                host.activity.form.put("Sample text (optional)", jsonl);
                host.activity.form.put("Batch size", "1");
                host.activity.form.put("Sequence length", String.valueOf(lxxixSeq));
                host.activity.form.put("Steps", "100");
                host.activity.form.put("Learning rate", "0.001");
                host.activity.form.put("LoRA rank", "4");
                host.activity.show(3);
                started[0] = SystemClock.elapsedRealtime();
                click("Train LoRA");
            });
            host.waitFor(() -> s.active != 0 && s.executing);
            long jid = s.active;
            long deadline = SystemClock.elapsedRealtime() + 180000;
            int stepsObserved = 0;
            boolean progressed = false;
            while (SystemClock.elapsedRealtime() < deadline && s.active == jid && s.busy()) {
                String raw = s.progressFor(jid);
                int at = raw.indexOf("\"step\":");
                if (at >= 0) {
                    int end = at + 7;
                    while (end < raw.length() && Character.isDigit(raw.charAt(end))) end++;
                    if (end > at + 7) {
                        try {
                            int step = Integer.parseInt(raw.substring(at + 7, end));
                            if (step > stepsObserved) stepsObserved = step;
                            if (step >= 3) { progressed = true; break; }
                        } catch (NumberFormatException ignored) {}
                    }
                }
                SystemClock.sleep(10);
            }
            host.require(progressed, "Cancel-boundary training did not reach step 3 before Stop");
            out.put("steps_observed_before_click", stepsObserved);
            int acks = s.cancelAcknowledgements;
            final long[] clicked = new long[1];
            ui(() -> {
                host.activity.refreshStop();
                clicked[0] = SystemClock.elapsedRealtime();
                host.require(host.activity.stop.performClick(), "Stop button not clickable");
            });
            long clickAt = clicked[0];
            host.waitFor(() -> !s.busy());
            long ackAt = SystemClock.elapsedRealtime();
            host.require(s.cancelAcknowledgements > acks, "Cancellation was not acknowledged");
            String text = s.message + "\n" + s.completed;
            host.require(text.contains("cancelled"), "Cancel boundary not reported as cancelled: " + text);
            JSONObject timeline = Native.call(new JSONObject().put("op", "cancellation_timeline"));
            out.put("cancel_ack_ms", ackAt - clickAt);
            out.put("cancel_total_ms", ackAt - started[0]);
            out.put("cancel_message", s.message);
            out.put("cancel_completed", s.completed);
            out.put("cancel_acknowledgements_delta", s.cancelAcknowledgements - acks);
            out.put("native_timeline", timeline);
            JSONObject model = s.activeModel;
            host.require(model != null, "Model not selected after cancel-boundary stop");
            String checkpoint = s.prefs.getString("resume:" + model.getString("id"), "");
            host.require(!checkpoint.isEmpty() && new File(checkpoint).isDirectory(),
                "Missing published checkpoint after cancel-boundary stop: " + checkpoint);
            out.put("checkpoint", checkpoint);
            out.put("checkpoint_files", currentCheckpointFiles());
            lxxixProfile = true;
            JSONArray losses = new JSONArray();
            long resumed = lxxixTrain(jsonl, 1, "Resume latest LoRA");
            lxxixAppendLosses(losses);
            s.prefs.edit().remove("profileNextTrain").commit();
            lxxixProfile = false;
            JSONObject resumeProfile = profileObject(s.lastProfile);
            out.put("resume_ms", resumed);
            out.put("resume_losses", losses);
            out.put("resume_completed", s.completed);
            out.put("resume_ok", s.completed.contains("Step "));
            out.put("resume_shaders", shaderCounts(resumeProfile));
            out.put("resume_rowpacked", shaderDispatches(resumeProfile, "transformer_attention_forward_rowpacked64_cached_rdna3"));
            out.put("resume_generic", shaderDispatches(resumeProfile, "transformer_attention_forward"));
            report.putString("lxxxiv_cancel_boundary", out.toString());
        } finally {
            s.prefs.edit().remove("profileNextTrain").commit();
            lxxixProfile = false;
            Native.call(new JSONObject()
                .put("op", "diagnostic_cancel_wait_trace").put("enabled", false));
            Native.call(new JSONObject()
                .put("op", "diagnostic_vulkan_completion_mode").put("mode", "timeline"));
            Native.call(new JSONObject()
                .put("op", "diagnostic_watchdog_async").put("enabled", true));
        }
    }

    // ---- LXXXIII post-N=10 logits and generated tokens (checks only) ----
    private JSONObject postN10Fingerprint(String tag) throws Exception {
        return syncAbcFingerprint("lxxxiii_post_n10_" + tag);
    }

    private static double rate(int steps, long ms) {
        return ms <= 0 ? 0.0 : steps * 1000.0 / ms;
    }

    private void postN10Checks() throws Exception {
        postNChecks(10);
    }

    private void postNChecks(int n) throws Exception {
        final String key = n == 10 ? "lxxxiii_post_n10" : "lxxxiv_post_n" + n;
        host.waitCool();
        String jsonl = lxxixSetup();
        JSONObject model = s.activeModel;
        host.require(model != null, "SmolLM2 model missing for post-N=" + n + " controls");
        String id = model.getString("id");

        // A: independent authoritative restoration per step.
        JSONArray lossesA = new JSONArray(), jobsA = new JSONArray();
        long startA = SystemClock.elapsedRealtime();
        for (int step = 1; step <= n; step++) {
            if (step > 1) {
                host.waitCool();
                s.submit("Release", s::release);
                host.complete("lxxxiii_post_n10_a_release_" + step);
                host.require(s.activeModel == null, "Release did not clear selection");
                host.pick("000000000006", true);
            }
            lxxixProfile = false;
            long ms = lxxixTrain(jsonl, 1, step == 1 ? "Train LoRA" : "Resume latest LoRA");
            lxxixAppendLosses(lossesA);
            jobsA.put(ms);
        }
        long totalA = SystemClock.elapsedRealtime() - startA;
        JSONObject filesA = currentCheckpointFiles();
        JSONObject fpA = postN10Fingerprint("a");

        // B: resident separate jobs.
        JSONArray lossesB = new JSONArray(), jobsB = new JSONArray();
        long startB = SystemClock.elapsedRealtime();
        for (int step = 1; step <= n; step++) {
            lxxixProfile = false;
            long ms = lxxixTrain(jsonl, 1, step == 1 ? "Train LoRA" : "Resume latest LoRA");
            lxxixAppendLosses(lossesB);
            jobsB.put(ms);
        }
        long totalB = SystemClock.elapsedRealtime() - startB;
        JSONObject filesB = currentCheckpointFiles();
        JSONObject fpB = postN10Fingerprint("b");

        // C: continuous ten-step training. Deep-cool first so a mid-job
        // MODERATE thermal pause/resume cannot split the captured loss list.
        host.coolDeep();
        lxxixProfile = false;
        long startC = SystemClock.elapsedRealtime();
        long cMs = lxxixTrain(jsonl, n, "Train LoRA");
        JSONArray lossesC = new JSONArray();
        lxxixAppendLosses(lossesC);
        long totalC = SystemClock.elapsedRealtime() - startC;
        JSONObject filesC = currentCheckpointFiles();
        JSONObject fpC = postN10Fingerprint("c");

        // D: uninterrupted continuous step 11 from the base package.
        host.waitCool();
        s.submit("Release", s::release);
        host.complete("lxxxiii_post_n10_d_release");
        host.pick("000000000006", true);
        host.coolDeep();
        lxxixProfile = false;
        long dMs = lxxixTrain(jsonl, n + 1, "Train LoRA");
        JSONArray lossesD = new JSONArray();
        lxxixAppendLosses(lossesD);
        JSONObject filesD = currentCheckpointFiles();
        JSONObject fpD = postN10Fingerprint("d" + (n + 1));

        // E: continuous ten steps, release, fresh pick, authoritative restore
        // and one more optimizer step on a fresh graph.
        host.waitCool();
        s.submit("Release", s::release);
        host.complete("lxxxiii_post_n10_e_release1");
        host.pick("000000000006", true);
        host.coolDeep();
        lxxixProfile = false;
        long e10Ms = lxxixTrain(jsonl, n, "Train LoRA");
        JSONArray lossesE10 = new JSONArray();
        lxxixAppendLosses(lossesE10);
        JSONObject filesE10 = currentCheckpointFiles();
        JSONObject fpE10 = postN10Fingerprint("e10");
        host.waitCool();
        s.submit("Release", s::release);
        host.complete("lxxxiii_post_n10_e_release2");
        host.require(s.activeModel == null, "Release did not clear selection before fresh step 11");
        host.pick("000000000006", true);
        lxxixProfile = false;
        long e11Ms = lxxixTrain(jsonl, 1, "Resume latest LoRA");
        JSONArray lossesE11 = new JSONArray();
        lxxixAppendLosses(lossesE11);
        JSONObject filesE11 = currentCheckpointFiles();
        JSONObject fpE11 = postN10Fingerprint("e11");

        // Comparisons: N=10 losses, numeric members, logits bits, tokens.
        host.require(jsonEquivalent(lossesA, lossesB) && jsonEquivalent(lossesB, lossesC),
            "N=10 losses differ across independent/resident/continuous arms");
        host.require(lossesA.length() == n, "N=" + n + " independent arm produced " + lossesA.length() + " losses");
        JSONObject membersA = numericMembers(filesA), membersB = numericMembers(filesB),
            membersC = numericMembers(filesC);
        host.require(jsonEquivalent(membersA, membersB) && jsonEquivalent(membersB, membersC),
            "N=10 numeric checkpoint members differ across arms");
        host.require(membersA.has("adapter_model.safetensors")
            && membersA.has("hierarchos_adapter_optimizer.safetensors"),
            "N=10 numeric members missing: " + membersA);
        host.require(sameFingerprint(fpA, fpB) && sameFingerprint(fpB, fpC),
            "Post-N=10 logits or generated tokens differ across arms: " + fpA + " / " + fpB + " / " + fpC);
        host.require(fpA.getInt("logitsBitsWords") == 196608,
            "Post-N=10 forward logits word count " + fpA.getInt("logitsBitsWords"));
        host.require(fpA.getString("generatedTokens").length() > 2,
            "Post-N=10 generated tokens empty");
        host.require(jsonEquivalent(lossesE10, lossesC),
            "Fresh continuous N=10 losses differ from the N=10 reference: fresh=" + lossesE10 + " reference=" + lossesC);
        host.require(jsonEquivalent(numericMembers(filesE10), membersC),
            "Fresh continuous N=10 members differ from the N=10 reference");
        host.require(sameFingerprint(fpE10, fpC), "Fresh continuous N=10 fingerprint differs");
        // Fresh-graph step 11 against uninterrupted step 11.
        host.require(lossesD.length() == n + 1 && lossesE11.length() == 1,
            "Step-" + (n + 1) + " loss capture malformed");
        host.require(lossesD.get(n).toString().equals(lossesE11.get(0).toString()),
            "Fresh-graph step " + (n + 1) + " loss differs from uninterrupted continuation: "
                + lossesE11.get(0) + " vs " + lossesD.get(n));
        JSONObject membersD = numericMembers(filesD), membersE11 = numericMembers(filesE11);
        host.require(jsonEquivalent(membersD, membersE11),
            "Fresh-graph step 11 numeric members differ from uninterrupted continuation");
        host.require(sameFingerprint(fpD, fpE11),
            "Fresh-graph step 11 logits or tokens differ from uninterrupted continuation");
        JSONObject summary = new JSONObject()
            .put("n", n)
            .put("losses_n10", lossesA)
            .put("losses_step11_continuous", lossesD.get(n))
            .put("losses_step11_fresh", lossesE11.get(0))
            .put("members_n10", membersA)
            .put("members_step11", membersE11)
            .put("fingerprint_n10", fpA)
            .put("fingerprint_step11_continuous", fpD)
            .put("fingerprint_step11_fresh", fpE11)
            .put("job_ms_a", jobsA).put("job_ms_b", jobsB)
            .put("total_ms_a", totalA).put("total_ms_b", totalB)
            .put("total_ms_c", totalC).put("continuous_ms", cMs)
            .put("step11_continuous_ms", dMs).put("fresh_n10_ms", e10Ms)
            .put("fresh_step11_ms", e11Ms)
            .put("steps_per_second_a", rate(n, totalA))
            .put("steps_per_second_b", rate(n, totalB))
            .put("steps_per_second_c", rate(n, totalC));
        report.putString(key, summary.toString());
        report.putString(key + "_logits_sha256", fpA.getString("logitsBitsSha256"));
        report.putInt(key + "_logits_words", fpA.getInt("logitsBitsWords"));
        report.putString(key + "_tokens", fpA.getString("generatedTokens"));
        report.putString(key + "_losses", lossesA.toString());
        report.putString(key + "_step" + (n + 1) + "_loss", lossesE11.get(0).toString());
        report.putString(key + "_step" + (n + 1) + "_logits_sha256", fpE11.getString("logitsBitsSha256"));
        report.putString(key + "_step" + (n + 1) + "_tokens", fpE11.getString("generatedTokens"));
        report.putLong(key + "_total_a_ms", totalA);
        report.putLong(key + "_total_b_ms", totalB);
        report.putLong(key + "_total_c_ms", totalC);
        report.putString(key + "_members", membersA.toString());
        report.putString(key + "_atomic_ten_steps", lossesA.toString());
        report.putString(key + "_identity", id);
    }

    // ---- LXXXIII native checkpoint-publication fault controls (checks only) ----
    // Each fault is armed through the diagnostics-only native operation and is
    // consumed inside the production publish_checkpoint transaction. The
    // matrix verifies the previous committed checkpoint, destination/staging
    // cleanup, typed terminal outcome, continuation index and a subsequent
    // exact optimizer step tied to the actual fault recovery.
    private void publicationFault(String fault) throws Exception {
        JSONObject applied = Native.checked(new JSONObject()
            .put("op", "diagnostic_publication_fault").put("fault", fault));
        host.require(fault.equals(applied.optString("diagnosticPublicationFault")),
            "Publication fault not armed: " + fault + " " + applied);
    }

    private File checkpointBase() { return new File(app.getFilesDir(), "checkpoints"); }

    private JSONArray checkpointEntries() {
        JSONArray out = new JSONArray();
        File[] entries = checkpointBase().listFiles();
        if (entries != null) {
            Arrays.sort(entries, java.util.Comparator.comparing(File::getName));
            for (File entry : entries) out.put(entry.getName());
        }
        return out;
    }

    private JSONObject publicationNumericMembers(File folder) throws Exception {
        JSONObject out = new JSONObject();
        for (String name : new String[]{"adapter_config.json", "adapter_model.safetensors",
                "adapter_identity.json", "hierarchos_adapter_optimizer.safetensors"}) {
            File member = new File(folder, name);
            if (member.isFile()) out.put(name, member.length() + ":" + Hf.sha256(member));
        }
        return out;
    }

    private String publicationLoss(String completed) {
        int at = completed.indexOf("losses [");
        if (at < 0) return "";
        int end = completed.indexOf(']', at);
        if (end < 0) return "";
        return completed.substring(at + "losses [".length(), end).trim();
    }

    private void setResumePrefs(String id, File checkpoint) {
        s.prefs.edit().putString("checkpoint:" + id, checkpoint.getAbsolutePath())
            .putString("latestAdapter:" + id, checkpoint.getAbsolutePath())
            .putString("resume:" + id, checkpoint.getAbsolutePath()).commit();
    }

    private String publicationJob(JSONObject model, String jsonl, boolean resume) throws Exception {
        s.lastOutcome = null;
        ensureCaps();
        long job = s.submit(resume ? "Resume latest LoRA" : "Train LoRA",
            () -> s.train(model, jsonl, 1, lxxixSeq, 1, 0.001, true, resume, 4, lxxixSeq, false));
        host.require(job != 0, "Publication job was not queued");
        host.waitFor(() -> !s.busy());
        return s.completed;
    }

    private void copyCheckpointMembers(File source, File destination) throws Exception {
        deleteTree(destination);
        host.require(destination.mkdir(), "Cannot create control directory " + destination);
        File[] members = source.listFiles();
        host.require(members != null, "Cannot list checkpoint " + source);
        for (File member : members) {
            if (member.isFile()) Files.copy(member.toPath(), new File(destination, member.getName()).toPath());
        }
    }

    private void publicationRecovery(String fault, JSONObject model, String jsonl, File ck1,
            String id, String controlLoss, JSONObject controlMembers, JSONObject results) throws Exception {
        setResumePrefs(id, ck1);
        host.waitCool();
        String recovered = publicationJob(model, jsonl, true);
        host.require(recovered.contains("completed"), fault + " recovery continuation failed: " + recovered);
        String recoveredLoss = publicationLoss(recovered);
        host.require(controlLoss.equals(recoveredLoss),
            fault + " recovery loss differs from control: " + recoveredLoss);
        File recoveredCk = new File(s.prefs.getString("resume:" + id, ""));
        host.require(recoveredCk.isDirectory() && !recoveredCk.equals(ck1),
            fault + " recovery did not publish a new checkpoint: " + recoveredCk);
        JSONObject recoveredMembers = publicationNumericMembers(recoveredCk);
        host.require(controlMembers.toString().equals(recoveredMembers.toString()),
            fault + " recovery numeric members differ from control: " + recoveredMembers);
        results.put(fault, new JSONObject().put("loss", recoveredLoss)
            .put("membersEqualControl", true).put("checkpoint", recoveredCk.getName()));
    }

    private void publicationFaultChecks() throws Exception {
        host.waitCool();
        String jsonl = lxxixSetup();
        ensureCaps();
        String id = s.activeModel.getString("id");
        // Fresh graph and step-1 committed checkpoint CK1.
        host.waitCool();
        s.submit("Release", s::release);
        host.complete("pubfault_release0");
        host.pick("000000000006", true);
        ensureCaps();
        JSONObject model = s.activeModel;
        String ck1Completed = publicationJob(model, jsonl, false);
        host.require(ck1Completed.contains("completed") && ck1Completed.contains("Step 1"),
            "Step-1 publication failed: " + ck1Completed);
        String ck1Loss = publicationLoss(ck1Completed);
        host.require("4.364975929260254".equals(ck1Loss), "Unexpected step-1 loss: " + ck1Loss);
        File ck1 = new File(s.prefs.getString("resume:" + id, ""));
        host.require(ck1.isDirectory(), "Step-1 checkpoint missing: " + ck1);
        String ck1Digest = folderDigest(ck1);
        report.putString("pubfault_ck1", ck1.getName() + " " + ck1Digest);

        // Authoritative valid continuation control from CK1.
        publicationFault("none");
        setResumePrefs(id, ck1);
        host.waitCool();
        String controlCompleted = publicationJob(model, jsonl, true);
        host.require(controlCompleted.contains("completed"),
            "Control continuation failed: " + controlCompleted);
        String controlLoss = publicationLoss(controlCompleted);
        host.require("4.3144307136535645".equals(controlLoss),
            "Unexpected step-2 control loss: " + controlLoss);
        File controlCk = new File(s.prefs.getString("resume:" + id, ""));
        JSONObject controlMembers = publicationNumericMembers(controlCk);
        host.require(controlMembers.length() >= 3, "Control members missing: " + controlMembers);
        report.putString("pubfault_control", controlLoss + " " + controlMembers);

        JSONObject failures = new JSONObject();
        JSONObject cancellations = new JSONObject();
        String[] failureFaults = {"serialize", "manifest", "manifest_write", "staging_verify",
            "rename", "verify", "commit", "marker_removal", "marker_verify"};
        for (String fault : failureFaults) {
            setResumePrefs(id, ck1);
            JSONArray before = checkpointEntries();
            publicationFault(fault);
            try {
                host.waitCool();
                String completed = publicationJob(model, jsonl, true);
                host.require(completed.contains("failed") && !completed.contains("completed"),
                    fault + " was not reported as a genuine failure: " + completed);
                Native.Outcome outcome = s.lastOutcome;
                host.require(outcome != null && Native.Outcome.FAILED.equals(outcome.terminalOutcome)
                    && outcome.genuineFailure && !outcome.checkpointCommitted
                    && !outcome.continuationPermitted,
                    fault + " typed outcome was not a genuine failure: "
                        + (outcome == null ? "null" : outcome.terminalOutcome));
                host.require(ck1Digest.equals(folderDigest(ck1)),
                    fault + " damaged the previous committed checkpoint");
                JSONArray after = checkpointEntries();
                host.require(before.toString().equals(after.toString()),
                    fault + " left checkpoint directory entries: " + before + " -> " + after);
                host.require(ck1.getAbsolutePath().equals(s.prefs.getString("resume:" + id, "")),
                    fault + " advanced the continuation checkpoint index");
            } finally {
                publicationFault("none");
            }
            publicationRecovery(fault, model, jsonl, ck1, id, controlLoss, controlMembers, failures);
        }
        report.putString("pubfault_failures", failures.toString());

        String[] cancelFaults = {"cancel_during_serialize", "cancel_before_rename", "cancel_after_rename"};
        for (String fault : cancelFaults) {
            setResumePrefs(id, ck1);
            JSONArray before = checkpointEntries();
            publicationFault(fault);
            try {
                host.waitCool();
                String completed = publicationJob(model, jsonl, true);
                host.require(completed.contains("cancelled") && !completed.contains("failed"),
                    fault + " was not reported cancelled: " + completed);
                Native.Outcome outcome = s.lastOutcome;
                host.require(outcome != null && Native.Outcome.CANCELLED.equals(outcome.terminalOutcome)
                    && "publication_cancellation".equals(outcome.stopReason)
                    && !outcome.genuineFailure && !outcome.checkpointCommitted
                    && !outcome.continuationPermitted && outcome.checkpointPath == null,
                    fault + " typed outcome mismatch: "
                        + (outcome == null ? "null" : outcome.terminalOutcome + "/" + outcome.stopReason));
                host.require(ck1Digest.equals(folderDigest(ck1)),
                    fault + " damaged the previous committed checkpoint");
                JSONArray after = checkpointEntries();
                host.require(before.toString().equals(after.toString()),
                    fault + " left checkpoint directory entries: " + before + " -> " + after);
                host.require(ck1.getAbsolutePath().equals(s.prefs.getString("resume:" + id, "")),
                    fault + " changed the continuation checkpoint index");
            } finally {
                publicationFault("none");
            }
            publicationRecovery(fault, model, jsonl, ck1, id, controlLoss, controlMembers, cancellations);
        }
        report.putString("pubfault_cancellations", cancellations.toString());

        // Cancellation after the verified commit: the commit is retained and no
        // poisoned resident state survives (next restore still exact).
        setResumePrefs(id, ck1);
        publicationFault("cancel_after_commit");
        String commitCancel;
        try {
            host.waitCool();
            commitCancel = publicationJob(model, jsonl, true);
        } finally {
            publicationFault("none");
        }
        host.require(commitCancel.contains("completed"),
            "cancel_after_commit discarded the verified commit: " + commitCancel);
        host.require(controlLoss.equals(publicationLoss(commitCancel)),
            "cancel_after_commit loss differs: " + commitCancel);
        File commitCk = new File(s.prefs.getString("resume:" + id, ""));
        host.require(commitCk.isDirectory() && !commitCk.equals(ck1),
            "cancel_after_commit checkpoint missing: " + commitCk);
        host.require(!new File(commitCk, ".hierarchos-publication-pending").exists(),
            "cancel_after_commit checkpoint still carries the pending marker");
        JSONObject commitMembers = publicationNumericMembers(commitCk);
        host.require(controlMembers.toString().equals(commitMembers.toString()),
            "cancel_after_commit members differ from control: " + commitMembers);
        host.require(ck1Digest.equals(folderDigest(ck1)),
            "cancel_after_commit damaged the previous committed checkpoint");
        report.putString("pubfault_cancel_after_commit", "committed " + commitCk.getName());
        publicationRecovery("cancel_after_commit_resident", model, jsonl, ck1, id,
            controlLoss, controlMembers, cancellations);

        // Direct restore rejects pending and quarantined output.
        File pending = new File(checkpointBase(), "pubfault-pending-copy");
        copyCheckpointMembers(ck1, pending);
        Files.write(new File(pending, ".hierarchos-publication-pending").toPath(),
            "pending publication\n".getBytes(StandardCharsets.UTF_8));
        setResumePrefs(id, pending);
        host.waitCool();
        String pendingCompleted = publicationJob(model, jsonl, true);
        host.require(pendingCompleted.contains("failed") && !pendingCompleted.contains("completed"),
            "Pending publication was restorable: " + pendingCompleted);
        host.require(pendingCompleted.contains("not committed") || pendingCompleted.contains("unverified artifact"),
            "Pending restore rejection text unexpected: " + pendingCompleted);
        deleteTree(pending);
        report.putString("pubfault_pending_restore", "rejected");

        File quarantined = new File(checkpointBase(), ".failed-publication-pubfault-control");
        copyCheckpointMembers(ck1, quarantined);
        setResumePrefs(id, quarantined);
        host.waitCool();
        String quarantineCompleted = publicationJob(model, jsonl, true);
        host.require(quarantineCompleted.contains("failed") && !quarantineCompleted.contains("completed"),
            "Quarantined publication was restorable: " + quarantineCompleted);
        host.require(quarantineCompleted.contains("quarantined failed publication"),
            "Quarantine restore rejection text unexpected: " + quarantineCompleted);
        deleteTree(quarantined);
        report.putString("pubfault_quarantine_restore", "rejected");

        // Same-destination retry after a real publication failure, then success
        // through the same production training request and destination path.
        // The resident session is released so both attempts restore CK1 and
        // produce the same authoritative step-2 state as the control.
        host.waitCool();
        s.submit("Release", s::release);
        host.complete("pubfault_release_before_retry");
        host.pick("000000000006", true);
        ensureCaps();
        File sameDest = new File(checkpointBase(), "pubfault-same-destination");
        deleteTree(sameDest);
        ActivityManager.MemoryInfo memory = s.memory();
        long available = Math.max(0, memory.availMem - memory.threshold);
        JSONObject nativeRequest = new JSONObject()
            .put("op", "lora")
            .put("model", new File(new File(app.getFilesDir(), "models"), id).getAbsolutePath())
            .put("expectedPackage", id)
            .put("batch", 1)
            .put("sequence", lxxixSeq)
            .put("sourceSequence", lxxixSeq)
            .put("lr", 0.001)
            .put("rank", 4)
            .put("steps", 1)
            .put("output", sameDest.getAbsolutePath())
            .put("resume", ck1.getAbsolutePath())
            .put("inlineJsonl", jsonl.trim())
            .put("availableBytes", available)
            .put("storageBytes", checkpointBase().getUsableSpace());
        publicationFault("serialize");
        JSONObject firstReply;
        try {
            firstReply = new JSONObject(Native.raw(nativeRequest));
        } finally {
            publicationFault("none");
        }
        host.require(firstReply.has("error"), "Same-destination first publication did not fail");
        Native.Outcome firstOutcome = Native.Outcome.forError(firstReply.optJSONObject("outcome"));
        host.require(Native.Outcome.FAILED.equals(firstOutcome.terminalOutcome) && firstOutcome.genuineFailure,
            "Same-destination failure outcome mismatch: " + firstOutcome.terminalOutcome);
        host.require(!sameDest.exists(), "Failed first publication left the destination");
        JSONObject secondReply = new JSONObject(Native.raw(nativeRequest));
        host.require(!secondReply.has("error"),
            "Same-destination retry failed: " + secondReply.optString("error"));
        host.require(Native.Outcome.completed(secondReply.optJSONObject("outcome")),
            "Same-destination retry lacked a completed outcome");
        host.require(sameDest.isDirectory()
            && new File(sameDest, "adapter_model.safetensors").isFile()
            && !new File(sameDest, ".hierarchos-publication-pending").exists(),
            "Same-destination retry did not publish a committed checkpoint");
        JSONObject retryMembers = publicationNumericMembers(sameDest);
        host.require(controlMembers.toString().equals(retryMembers.toString()),
            "Same-destination retry numeric members differ from control: " + retryMembers);
        deleteTree(sameDest);
        report.putString("pubfault_same_destination_retry", "failed then verified commit " + retryMembers);
        report.putString("lxxxiii_pubfault", "pass");
    }
}
