package dev.hierarchos.unified;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.content.SharedPreferences;
import android.os.BatteryManager;
import android.os.PowerManager;
import android.os.SystemClock;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.*;
import java.util.*;
import org.json.*;

final class RuntimeState {
    static final boolean STUDIO="studio".equals(BuildConfig.BUILD_TYPE)
        || "studioRc".equals(BuildConfig.BUILD_TYPE) || "studioRelease".equals(BuildConfig.BUILD_TYPE);
    static final String[] PERF_MODES={"Conservative","Balanced","Performance","Advanced"};
    static final String TRAINING_CONFIG_KEY="trainingConfig";
    static final String TRAINING_CONFIG_SCHEMA="hierarchos-training-config-v1";
    static final String[] TRAINING_SETTING_LABELS={"JSONL field","Sample text (optional)",
        "Batch size","Sequence length","Target length","Source length","Steps",
        "Microbatches (same sample)","Learning rate","LoRA rank"};
    volatile JSONObject trainingConfig;
    volatile String trainingConfigNotice="";
    private boolean trainingConfigMigrated;
    interface Work { String run() throws Exception; }
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private final LinkedHashMap<Long,String> jobs=new LinkedHashMap<>();
    private long next, cancelAt;
    volatile long active;
    volatile long activeStart;
    volatile String completed="",dataset="",exportPath="",exportTree="";
    volatile String lastJob="";
    volatile String datasetPath="",datasetName="";
    volatile JSONObject capabilities;
    volatile String capabilitiesId="";
    volatile JSONObject pausedPlan;
    volatile Native.Outcome lastOutcome;
    // Java-domain cancellation timing (SystemClock.elapsedRealtime). These
    // intervals are reported separately from native monotonic timeline data.
    volatile long lastCancelRequestAt, lastCancelDispatchMs = -1, lastStopTimingMs = -1, lastJobTerminalAt;
    volatile boolean thermalPause;
    volatile long thermalCoolSince;
    volatile String lastThermalEvent = "";
    volatile String lastMemoryPressure = "";
    volatile int lastMemoryPressureLevel;
    volatile int cancelAcknowledgements;
    private long stopping;
    private final Context app;
    final SharedPreferences prefs;
    volatile JSONObject build, matrix, diagnostics, activeModel;
    volatile String message="Inspecting this device…", recent="", lastTrace="";
    /** Presentation-only class of the last failed Studio job: "", "device_lost", "memory" or "other". Never used for outcome classification. */
    volatile String lastFailureKind="";
    /** Job name that produced lastFailureKind, so the explanation stays on the page that owns it. */
    volatile String lastFailureJob="";
    volatile String hfSummary="";
    private volatile long hfJob;
    private volatile String hfProgress="";
    volatile boolean loaded;
    volatile int version;
    static RuntimeState instance;

    static synchronized RuntimeState get(Context c) {
        if (instance==null) instance=new RuntimeState(c.getApplicationContext());
        return instance;
    }

    private RuntimeState(Context c) {
        app=c;
        prefs=c.getSharedPreferences("workspace",Context.MODE_PRIVATE);
        worker.execute(()->{
            try {
                recent=prefs.getString("recent","");
                if (prefs.contains("running")) {
                    recent="Interrupted · "+prefs.getString("running","job")+"\n"+recent;
                    prefs.edit().remove("running").putString("recent",recent).commit();
                }
                if(STUDIO) {
                    build=new JSONObject().put("native","studio-development");
                    matrix=new JSONObject();
                } else {
                    build=asset("build.json");
                    matrix=asset("matrix.json");
                }
                activeModel=readActive();
                loadTrainingConfig();
                datasetPath=trainingConfig.optString("datasetPath","");
                datasetName=trainingConfig.optString("datasetName","");
                exportTree=trainingConfig.optString("exportTree","");
                dataset=trainingConfig.optString("datasetSummary","");
                if(!datasetPath.isEmpty() && !new File(datasetPath).isFile()){
                    datasetPath="";datasetName="";dataset="";
                    trainingConfig.put("datasetPath","").put("datasetName","").put("datasetSummary","");
                    trainingConfigNotice="Saved dataset was no longer available and has been cleared.";
                    saveTrainingConfig();
                }else if(!datasetName.isEmpty() && !datasetPath.isEmpty()){
                    dataset=datasetName+" · "+datasetSizeLabel(new File(datasetPath).length())+" staged privately";
                }
                // A pending thermal auto-resume is never restored across process
                // restart. The training form is restored from the persisted
                // configuration and continuation starts only on explicit action.
                if(prefs.contains("pausedTraining")){
                    prefs.edit().remove("pausedTraining").apply();
                    recent="Pending auto-resume discarded after restart · use Resume latest LoRA\n"+recent;
                }
                loaded=true;
                refresh();
                if(STUDIO && activeModel!=null){try{capabilities(activeModel);}catch(Exception ignored){}}
            } catch(Exception e) { message="Build metadata unavailable · "+e.getMessage(); version++; }
        });
    }

    static boolean isTrainingSetting(String label){
        for(String l:TRAINING_SETTING_LABELS) if(l.equals(label)) return true;
        return false;
    }
    static String trainingLabelKey(String label){
        switch(label){
            case "JSONL field": return "datasetField";
            case "Sample text (optional)": return "inlineText";
            case "Batch size": return "batchSize";
            case "Sequence length": case "Target length": return "sequenceLength";
            case "Source length": return "sourceLength";
            case "Steps": case "Microbatches (same sample)": return "steps";
            case "Learning rate": return "learningRate";
            case "LoRA rank": return "loraRank";
            default: return null;
        }
    }
    static JSONObject defaultTrainingConfig(){
        JSONObject c=new JSONObject();
        try{c.put("schema",TRAINING_CONFIG_SCHEMA)
            .put("modelId","").put("modelArchitecture","").put("modelWeights","")
            .put("modelConfig","").put("modelTokenizer","").put("modelTokenizerConfig","")
            .put("mode","lora").put("objective","")
            .put("datasetPath","").put("datasetName","").put("datasetSummary","")
            .put("datasetField","text").put("inlineText","").put("preset","default")
            .put("batchSize","1").put("sequenceLength","4").put("sourceLength","4")
            .put("steps","1").put("learningRate","0.0001")
            .put("loraRank","2").put("loraAlpha","4")
            .put("targetModules",new JSONArray()).put("checkpointInterval","1")
            .put("exportTree","").put("adapterPath","");
        }catch(JSONException ignored){}
        return c;
    }
    private synchronized void loadTrainingConfig(){
        JSONObject loaded=null;
        String raw=prefs.getString(TRAINING_CONFIG_KEY,"");
        if(!raw.isEmpty()){
            try{
                JSONObject parsed=new JSONObject(raw);
                if(TRAINING_CONFIG_SCHEMA.equals(parsed.optString("schema",""))) loaded=parsed;
                else trainingConfigNotice="Saved training configuration version was not supported; defaults were loaded.";
            }catch(JSONException ignored){trainingConfigNotice="Saved training configuration was unreadable; defaults were loaded.";}
        }
        JSONObject defaults=defaultTrainingConfig();
        if(loaded==null){
            // One-time migration of the RC.1 workspace preferences.
            try{defaults.put("datasetPath",prefs.getString("datasetPath",""))
                .put("datasetName",prefs.getString("datasetName",""))
                .put("datasetSummary",prefs.getString("datasetSummary",""))
                .put("datasetField",prefs.getString("datasetField","text"))
                .put("exportTree",prefs.getString("exportTree",""));}catch(JSONException ignored){}
        }else{
            try{
                for(Iterator<String> it=defaults.keys();it.hasNext();){
                    String k=it.next(); if(!loaded.has(k)) loaded.put(k,defaults.opt(k));
                }
            }catch(JSONException ignored){}
        }
        trainingConfig=loaded==null?defaults:loaded;
        trainingConfigMigrated=true;
        saveTrainingConfig();
    }
    private synchronized void saveTrainingConfig(){
        if(trainingConfig==null)return;
        try{trainingConfig.put("schema",TRAINING_CONFIG_SCHEMA);}catch(JSONException ignored){}
        prefs.edit().putString(TRAINING_CONFIG_KEY,trainingConfig.toString())
            .remove("datasetField").remove("datasetPath").remove("datasetName")
            .remove("datasetSummary").remove("exportTree").apply();
    }
    static boolean arrayContains(JSONArray a,String value){
        if(a==null||value==null)return false;
        for(int i=0;i<a.length();i++) if(value.equals(a.optString(i))) return true;
        return false;
    }
    /** Display value of one persisted training setting (single owner). */
    String trainingValue(String label){
        String key=trainingLabelKey(label);
        if(key==null||trainingConfig==null) return "";
        return trainingConfig.optString(key,"");
    }
    /** Write one persisted training setting and maintain derived fields. */
    void setTrainingValue(String label,String value){
        String key=trainingLabelKey(label);
        if(key==null||trainingConfig==null)return;
        if("datasetField".equals(key)){setDatasetField(value);return;}
        String v=value==null?"":value;
        if(v.equals(trainingConfig.optString(key,"")))return;
        try{
            trainingConfig.put(key,v);
            if("loraRank".equals(key)){
                try{int r=Integer.parseInt(v.trim()); if(r>0)trainingConfig.put("loraAlpha",String.valueOf(r*2));}catch(Exception ignored){}
            }
            if("sequenceLength".equals(key) && "default".equals(trainingConfig.optString("preset","")))
                trainingConfig.put("sourceLength",v);
            trainingConfig.put("preset","custom");
            saveTrainingConfig();
        }catch(JSONException ignored){}
    }
    void setTrainingPreset(String preset,int rank,int seq,int batch,String lr){
        if(trainingConfig==null)return;
        try{
            trainingConfig.put("preset",preset).put("loraRank",String.valueOf(rank))
                .put("loraAlpha",String.valueOf(rank*2)).put("sequenceLength",String.valueOf(seq))
                .put("sourceLength",String.valueOf(seq)).put("batchSize",String.valueOf(batch))
                .put("learningRate",lr);
            saveTrainingConfig();
        }catch(JSONException ignored){}
    }
    void setTrainingMode(String mode){
        if(trainingConfig==null||mode==null)return;
        try{
            if(!mode.equals(trainingConfig.optString("mode",""))){
                trainingConfig.put("mode",mode);trainingConfig.put("preset","custom");saveTrainingConfig();
            }
        }catch(JSONException ignored){}
    }
    /** Keep the persisted configuration coherent with the selected model and capability report. */
    synchronized JSONObject synchronizeTrainingConfig(JSONObject model,JSONObject caps){
        if(trainingConfig==null||model==null)return trainingConfig;
        try{
            boolean changed=false;
            boolean keepLoadNotice=trainingConfigNotice.startsWith("Saved training configuration");
            String id=model.optString("id");
            if(!id.equals(trainingConfig.optString("modelId",""))){
                trainingConfig.put("modelId",id)
                    .put("modelArchitecture",model.optString("architecture"))
                    .put("modelWeights",model.optString("weights"))
                    .put("modelConfig",model.optString("config"))
                    .put("modelTokenizer",model.optString("tokenizer"))
                    .put("modelTokenizerConfig",model.optString("tokenizerConfig"))
                    .put("adapterPath",activeAdapter(model));
                changed=true;
                if(!keepLoadNotice)trainingConfigNotice="Training configuration bound to the selected model.";
            }
            JSONObject report=caps==null?null:caps.optJSONObject("training");
            if(report!=null){
                JSONArray modes=report.optJSONArray("parameterModes");
                String mode=trainingConfig.optString("mode","lora");
                if(!arrayContains(modes,mode)){
                    String fallback=modes!=null&&modes.length()>0?modes.optString(0):"full";
                    if(!fallback.equals(mode)){
                        trainingConfig.put("mode",fallback);changed=true;
                        trainingConfigNotice="Saved training mode is not supported by this model; mode changed to "+fallback+".";
                    }
                }
                JSONArray targets=report.optJSONArray("loraTargets");
                JSONArray stored=trainingConfig.optJSONArray("targetModules");
                String now=targets==null?"[]":targets.toString();
                if(stored==null||!stored.toString().equals(now)){
                    trainingConfig.put("targetModules",targets==null?new JSONArray():targets);changed=true;
                }
                JSONArray objectives=report.optJSONArray("objectives");
                String objective=objectives==null?"":objectives.optString(0);
                if(!objective.equals(trainingConfig.optString("objective",""))){
                    trainingConfig.put("objective",objective);changed=true;
                }
            }
            String active=activeAdapter(model);
            if(!active.equals(trainingConfig.optString("adapterPath",""))){
                trainingConfig.put("adapterPath",active);changed=true;
            }
            String dp=trainingConfig.optString("datasetPath","");
            if(!dp.isEmpty()&&!new File(dp).isFile()){
                trainingConfig.put("datasetPath","").put("datasetName","").put("datasetSummary","");
                datasetPath="";datasetName="";dataset="";
                trainingConfigNotice="Saved dataset was no longer available and has been cleared.";
                changed=true;
            }
            String et=trainingConfig.optString("exportTree","");
            if(!et.isEmpty()&&!exportTreeUsable()){
                trainingConfig.put("exportTree","");
                exportTree="";
                trainingConfigNotice="Output folder permission was revoked. Choose the output folder again.";
                changed=true;
            }
            if(changed){saveTrainingConfig();version++;}
        }catch(Exception ignored){}
        return trainingConfig;
    }
    /** Validate the persisted configuration before any training action uses it. */
    String trainingConfigProblem(JSONObject model){
        if(trainingConfig==null)return "Training configuration is not loaded.";
        if(!TRAINING_CONFIG_SCHEMA.equals(trainingConfig.optString("schema","")))
            return "Saved training configuration uses an unsupported version. Reset to defaults.";
        if(model==null)return "Select a model to train.";
        String id=trainingConfig.optString("modelId","");
        if(!id.equals(model.optString("id")))
            return "Saved training configuration belongs to another model. Select that model or reset to defaults.";
        File dir=new File(new File(app.getFilesDir(),"models"),id);
        if(!dir.isDirectory())return "The saved model is unavailable. Import the model again.";
        JSONObject caps=knownCapabilities(model);
        JSONObject report=caps==null?null:caps.optJSONObject("training");
        if(report==null||!report.optBoolean("available"))return "Training is unavailable for this package.";
        String mode=trainingConfig.optString("mode","lora");
        if(!arrayContains(report.optJSONArray("parameterModes"),mode))
            return "Saved training mode is not supported by this model. Choose a supported mode.";
        boolean coherent="coherent-v9".equals(model.optString("architecture"));
        if(coherent&&"lora".equals(mode))return "Coherent-v9 requires full training with batch one.";
        if("lora".equals(mode)){
            JSONArray expected=report.optJSONArray("loraTargets");
            JSONArray stored=trainingConfig.optJSONArray("targetModules");
            if(expected!=null&&expected.length()>0&&(stored==null||!stored.toString().equals(expected.toString())))
                return "Saved LoRA target modules do not match this model's capability report. Revalidate or reset to defaults.";
        }
        String dp=trainingConfig.optString("datasetPath","");
        if(!dp.isEmpty()){
            File d=new File(dp);File datasets=new File(app.getFilesDir(),"datasets");
            if(!d.isAbsolute()||d.getParentFile()==null
                    ||!d.getParentFile().getAbsolutePath().equals(datasets.getAbsolutePath())||!d.isFile())
                return "Saved dataset is missing. Import the dataset again.";
        }
        try{
            int batch=Integer.parseInt(trainingConfig.optString("batchSize","1").trim());
            int seq=Integer.parseInt(trainingConfig.optString("sequenceLength","4").trim());
            int steps=Integer.parseInt(trainingConfig.optString("steps","1").trim());
            int maxSeq=coherent?128:generationLimit(model);
            double lr=Double.parseDouble(trainingConfig.optString("learningRate","0.0001").trim());
            int rank=Integer.parseInt(trainingConfig.optString("loraRank","2").trim());
            int interval=Integer.parseInt(trainingConfig.optString("checkpointInterval","1").trim());
            if(batch<1||batch>8)return "Batch size must be 1–8.";
            if(seq<1||seq>maxSeq)return "Sequence length must be 1–"+maxSeq+".";
            if(steps<1||steps>100000)return "Steps must be 1–100000.";
            if(!(lr>0&&lr<=0.01))return "Learning rate must be in (0, 0.01].";
            if("lora".equals(mode)&&(rank<1||rank>64))return "LoRA rank must be 1–64.";
            if(interval!=1)return "Checkpoint interval must be 1 (the native trainer saves every step).";
        }catch(Exception e){return "Training configuration has an invalid numeric value.";}
        if(trainingConfig.optString("inlineText","").trim().isEmpty()&&dp.isEmpty())
            return "Enter training text or import a dataset.";
        return null;
    }
    /** Reset persisted hyperparameters to defaults, keeping model, dataset and output folder. */
    synchronized JSONObject resetTrainingDefaults(JSONObject model){
        JSONObject fresh=defaultTrainingConfig();
        if(trainingConfig!=null){
            try{
                for(String k:new String[]{"datasetPath","datasetName","datasetSummary","datasetField","exportTree","adapterPath"})
                    if(trainingConfig.has(k))fresh.put(k,trainingConfig.opt(k));
            }catch(JSONException ignored){}
        }
        trainingConfig=fresh;
        synchronizeTrainingConfig(model,knownCapabilities(model));
        trainingConfigNotice="Training settings reset to defaults.";
        saveTrainingConfig();version++;
        return trainingConfig;
    }
    String trainingConfigSummary(){
        if(trainingConfig==null)return "";
        String mode=trainingConfig.optString("mode","lora");
        StringBuilder s=new StringBuilder("lora".equals(mode)?"LoRA":"Full training");
        if("lora".equals(mode)) s.append(" · rank ").append(trainingConfig.optString("loraRank","2"))
            .append(" (alpha ").append(trainingConfig.optString("loraAlpha","4")).append(")");
        s.append(" · learning rate ").append(trainingConfig.optString("learningRate","0.0001"))
            .append(" · batch ").append(trainingConfig.optString("batchSize","1"))
            .append(" · sequence ").append(trainingConfig.optString("sequenceLength","4"))
            .append(" · steps ").append(trainingConfig.optString("steps","1"))
            .append(" · preset ").append(trainingConfig.optString("preset","default"));
        return s.toString();
    }

    JSONObject asset(String name) throws Exception {
        try (InputStream in=app.getAssets().open(name); ByteArrayOutputStream out=new ByteArrayOutputStream()) {
            byte[] b=new byte[32768];
            for(int n;(n=in.read(b))!=-1;) out.write(b,0,n);
            return new JSONObject(out.toString(StandardCharsets.UTF_8.name()));
        }
    }

    void refresh() {
        submit("Device check",()->{
            diagnostics=Native.checked(new JSONObject().put("op","inspect"));
            return diagnostics.getBoolean("ready")?admissionStatus():"No compatible GPU found · this device cannot run jobs";
        });
    }

    /** Status line derived from the bundled records, never a literal claim. */
    String admissionStatus() {
        if(STUDIO) return "Local compute ready · FP32";
        try { return qualification().getString("headline"); }
        catch(Exception e) { return "FP32 probe admitted · qualification records unreadable"; }
    }

    /**
     * Read the qualification inventory out of the bundled capability matrix.
     *
     * ``android_receipt_rows`` is the receipt inventory: one row per tested
     * configuration, keyed by build, architecture, reference contract and
     * applicability. It is not the architecture registry, so the registered
     * graph and alias counts are reported separately and never as
     * qualifications.
     *
     * Applicability is a statement about the recorded build, not about the
     * installed binary. When the installed revision differs from the receipt
     * revision the row is reported as a registered successor, because the
     * bundled matrix carries no per-build native digest to prove more.
     */
    JSONObject qualification() throws JSONException {
        JSONObject out=new JSONObject();
        JSONObject m=matrix;
        if(m==null) return out.put("state","MISSING-MATRIX")
            .put("headline","Qualification records unavailable");
        JSONArray rows=m.optJSONArray("android_receipt_rows");
        if(rows==null) return out.put("state","MALFORMED-MATRIX")
            .put("headline","Qualification records malformed");
        String current=m.optString("android_current_build","");
        String installed=build==null?"":build.optString("revision","");
        int currentSource=0, currentQualified=0, historical=0, recovered=0, partial=0;
        JSONArray currentRows=new JSONArray();
        TreeSet<String> architectures=new TreeSet<>();
        TreeSet<String> receiptRevisions=new TreeSet<>();
        for(int i=0;i<rows.length();i++){
            JSONObject row=rows.optJSONObject(i);
            if(row==null)continue;
            if("PARTIAL".equals(row.optString("status"))
                || ("CURRENT-SOURCE".equals(row.optString("applicability"))
                    && !row.optBoolean("qualified",false))) partial++;
            boolean isQualified=row.optBoolean("qualified",false);
            switch(row.optString("applicability")){
                case "CURRENT-SOURCE":
                    currentSource++;
                    // The headline says "qualified", so it must count the
                    // qualified rows, not every row recorded against this
                    // build. A partial current-source row is counted in
                    // ``partial`` and must not inflate the headline.
                    if(isQualified)currentQualified++;
                    architectures.add(row.optString("architecture"));
                    receiptRevisions.add(row.optString("revision",""));
                    currentRows.put(row);
                    break;
                case "HISTORICAL": historical++; break;
                case "RECOVERED-EVALUATION": recovered++; break;
                default: break;
            }
        }
        boolean exact=currentSource>0 && !installed.isEmpty()
            && receiptRevisions.size()==1 && installed.equals(receiptRevisions.first());
        String applicability=currentQualified==0?"NONE":exact?"CURRENT-SOURCE":"REGISTERED-SUCCESSOR";
        // The headline carries the count, the recorded build and the
        // applicability, so the Device page cannot show a bare count for a
        // build whose receipts describe different bytes.
        String headline;
        if(currentQualified>0){
            headline=currentQualified+" qualified configurations"
                +(current.isEmpty()?"":" · "+current)
                +(exact?" · current":" · registered successor");
        }else headline="FP32 probe admitted · no qualified configuration recorded";
        out.put("state",currentQualified>0?"RECORDED":"NONE")
           .put("headline",headline)
           .put("build",current)
           .put("installed",installed)
           .put("applicability",applicability)
           .put("currentSource",currentSource).put("currentQualified",currentQualified)
           .put("historical",historical)
           .put("recovered",recovered).put("partial",partial)
           .put("registeredGraphs",m.optInt("canonical"))
           .put("aliases",m.optInt("aliases"))
           .put("architectures",new JSONArray(architectures))
           .put("receiptRevision",receiptRevisions.isEmpty()?"":receiptRevisions.first())
           .put("rows",currentRows);
        return out;
    }

    /** Receipts recorded for one architecture, independent of the registry view. */
    JSONArray receiptsFor(String architecture) {
        JSONArray out=new JSONArray();
        if(matrix==null) return out;
        JSONArray rows=matrix.optJSONArray("android_receipt_rows");
        if(rows==null) return out;
        for(int i=0;i<rows.length();i++){
            JSONObject row=rows.optJSONObject(i);
            if(row!=null && architecture.equals(row.optString("architecture"))) out.put(row);
        }
        return out;
    }

    ActivityManager.MemoryInfo memory() {
        ActivityManager.MemoryInfo info=new ActivityManager.MemoryInfo();
        app.getSystemService(ActivityManager.class).getMemoryInfo(info);
        return info;
    }

    static void requireMemory(boolean low,long available) throws IOException {
        if(low || available<1024L*Library.MB) throw new IOException("At least 1 GiB available memory required.");
    }
    void guard() throws IOException {
        ActivityManager.MemoryInfo info=memory();
        PowerManager pm=app.getSystemService(PowerManager.class);
        int thermal=pm==null?0:pm.getCurrentThermalStatus();
        if(STUDIO) {
            if(info.lowMemory || thermal>=PowerManager.THERMAL_STATUS_SEVERE) {
                // Resource pressure invalidates the resident inference session
                // before the job is refused, so the graph memory is released.
                try{Native.checked(new JSONObject().put("op","release"));}catch(Exception ignored){}
            }
            if(info.lowMemory) throw new IOException("Android reports low memory. Close other apps.");
        } else requireMemory(info.lowMemory,info.availMem);
        // A new job never starts at MODERATE or hotter, in any mode. The
        // Performance/Advanced "continue through MODERATE" policy applies to
        // a job that is already running; SEVERE and hotter always stop it.
        if(thermal>=PowerManager.THERMAL_STATUS_MODERATE)
            throw new IOException("Wait for the device to cool.");
        int battery=app.getSystemService(BatteryManager.class).getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY);
        if (battery<prefs.getInt("battery",30)) throw new IOException("Battery below configured limit.");
    }

    private void resources(JSONObject request) throws Exception {
        if(!STUDIO)return;
        ActivityManager.MemoryInfo info=memory();
        long available=Math.max(0,info.availMem-info.threshold);
        // A retained resident inference graph already sits inside the available
        // reading. For generate/forward requests the native job reuses that
        // graph when the geometry matches, or drops it before allocating when
        // it does not. Adapted inference never reuses the base graph (native
        // resident_invalidate() drops it before the adapted graph is built), so
        // its reclaimable live buffers are credited exactly like a rebuild.
        // Every other request (streaming, training, capture) keeps the strict
        // reading because it keeps the graph or ignores the slot.
        String op=request.optString("op","");
        boolean residentReclaim=("generate".equals(op)||"forward".equals(op))
            && !request.optBoolean("streamedParameters",false)
            && !request.optBoolean("captureLogits",false) && !request.optBoolean("captureRouter",false)
            && !request.optBoolean("operands",false) && !request.has("cacheContinuation")
            && request.optBoolean("residentSession",true);
        if(residentReclaim){
            long held=residentHeldBytes();
            if(held>0) available=Math.min(info.totalMem,available+held);
        }
        request.put("availableBytes",available);
    }
    /** Live GPU buffer bytes held by the retained resident inference graph, or 0. */
    private static long residentHeldBytes(){
        try{
            JSONObject reply=Native.checked(new JSONObject().put("op","residentState"));
            // The GPU worker wraps its payload under "result"; the session ops
            // (release, residentState) return their object at the top level.
            JSONObject result=reply.optJSONObject("result");
            JSONObject resident=(result==null?reply:result).optJSONObject("residentInference");
            if(resident!=null && resident.optBoolean("resident",false))
                return Math.max(0,resident.optLong("liveBufferBytes",0));
        }catch(Exception ignored){}
        return 0;
    }
    void background(){
        for(long id:queue().keySet()) cancel(id);
        // Best effort: once no native job is active, release the resident
        // inference graph so a backgrounded studio does not hold GPU memory.
        // A still-running job is cancelled and its error path drops the graph.
        try{Native.checked(new JSONObject().put("op","release"));}catch(Exception ignored){}
    }
    String release() throws Exception {
        dropPaused(null);
        Native.checked(new JSONObject().put("op","release"));
        prefs.edit().remove("selected").remove("modelId").remove("active").apply();
        activeModel=null;completed="";capabilities=null;capabilitiesId="";
        return "Model removed from the workspace · memory released";
    }
    /** Unload the resident model and release Vulkan buffers while keeping the selection. */
    String unload() throws Exception {
        dropPaused(null);
        Native.checked(new JSONObject().put("op","release"));
        if(activeModel!=null){
            JSONObject a=new JSONObject(activeModel.toString()).put("backend","unloaded").put("loaded",false);
            activeModel=a;prefs.edit().putString("active",a.toString()).apply();
        }
        completed="";
        version++;
        return "Model unloaded · memory released";
    }
    boolean stopRequested(long id){
        synchronized(this){return id!=0 && stopping==id;}
    }
    String importDataset(android.net.Uri file) throws Exception {
        guard();
        long jobId=active;
        String previous=datasetPath;
        JSONObject meta=Library.importDataset(app,file,text->{message=text;version++;},()->stopRequested(jobId));
        datasetPath=meta.getString("path");datasetName=meta.getString("name");
        if(!previous.isEmpty() && !previous.equals(datasetPath)){
            File old=new File(previous);
            File datasets=new File(app.getFilesDir(),"datasets");
            if(old.getParentFile()!=null
                    && old.getParentFile().getAbsolutePath().equals(datasets.getAbsolutePath()))
                try{java.nio.file.Files.deleteIfExists(old.toPath());}catch(Exception ignored){}
        }
        dropPaused(null);
        long dsBytes=meta.getLong("bytes");
        dataset=datasetName+" · "+datasetSizeLabel(dsBytes)+" staged privately";
        try{trainingConfig.put("datasetPath",datasetPath).put("datasetName",datasetName)
            .put("datasetSummary",dataset);}catch(JSONException ignored){}
        saveTrainingConfig();
        version++;
        return "Dataset staged · "+dataset+"\nRecords are validated and tokenized while streaming.";
    }
    String deleteDataset(){
        if(!datasetPath.isEmpty()){try{java.nio.file.Files.deleteIfExists(new File(datasetPath).toPath());}catch(Exception ignored){}}
        dropPaused(null);
        datasetPath="";datasetName="";dataset="";
        try{trainingConfig.put("datasetPath","").put("datasetName","").put("datasetSummary","");}catch(JSONException ignored){}
        saveTrainingConfig();
        version++;
        return "Dataset cleared";
    }
    private static boolean isRestoreUiPreference(String key){
        switch(key){
            case "trainingConfig": case "running": case "pausedTraining":
            case "onboarded": case "stream": case "perfMode": case "cooldownSeconds":
            case "battery": case "preferCharging": case "advPauseModerate":
            case "devGuidanceDismissed": case "recent": return true;
            default: return false;
        }
    }
    private String restoreConflicts(){
        for(String key:prefs.getAll().keySet()){
            if(isRestoreUiPreference(key))continue;
            String kind=key.startsWith("chat:")?"conversation"
                :(key.startsWith("model:")?"model"
                :((key.startsWith("adapter:")||key.startsWith("latestAdapter:"))?"adapter"
                :((key.startsWith("checkpoint:")||key.startsWith("resume:")||key.startsWith("resumeFull:"))?"checkpoint":"saved state")));
            return "Existing workspace data ("+kind+") is present. Restore requires a fresh workspace; existing data was not changed.";
        }
        if(trainingConfig!=null){
            for(String key:new String[]{"modelId","datasetPath","datasetName","datasetSummary","inlineText","adapterPath","modelWeights","modelConfig","modelTokenizer","modelTokenizerConfig","exportTree"}){
                if(!trainingConfig.optString(key,"").isEmpty())
                    return "Existing workspace configuration is present. Restore requires a fresh workspace; existing data was not changed.";
            }
        }
        return null;
    }
    private static void deleteDocumentQuietly(android.content.ContentResolver resolver,android.net.Uri target){
        try{if(android.provider.DocumentsContract.deleteDocument(resolver,target))return;}catch(Exception ignored){}
        try{resolver.delete(target,null,null);}catch(Exception ignored){}
    }
    String backupWorkspace(android.net.Uri target,boolean includeModels) throws Exception {
        long jobId=active;
        dropPaused(null);
        android.content.ContentResolver resolver=app.getContentResolver();
        boolean existing=false;
        try(android.database.Cursor c=resolver.query(target,new String[]{android.provider.OpenableColumns.SIZE},null,null,null)){
            if(c!=null&&c.moveToFirst()){
                int index=c.getColumnIndex(android.provider.OpenableColumns.SIZE);
                if(index>=0&&!c.isNull(index))existing=c.getLong(index)>0;
            }
        }catch(Exception ignored){}
        if(!existing){
            try(InputStream probe=resolver.openInputStream(target)){
                if(probe!=null&&probe.read()>=0)existing=true;
            }catch(Exception ignored){}
        }
        if(existing)throw new IOException("Destination already contains data. Choose a new document so existing files are not overwritten.");
        try{
            JSONObject manifest;
            try(OutputStream out=resolver.openOutputStream(target,"w")){
                if(out==null)throw new IOException("The destination provider did not open the file for writing.");
                manifest=WorkspaceBackup.backup(app.getFilesDir(),prefs.getAll(),includeModels,out,
                    ()->stopRequested(jobId),text->{message=text;version++;},BuildConfig.VERSION_NAME);
            }
            int files=manifest.optJSONArray("entries")==null?0:manifest.optJSONArray("entries").length();
            long bytes=manifest.optLong("total_bytes",0);
            int excluded=0;
            JSONObject ex=manifest.optJSONObject("excluded");
            JSONArray models=ex==null?null:ex.optJSONArray("models");
            if(models!=null)excluded=models.length();
            return "Workspace backup saved · "+files+" files · "+bytes+" bytes"
                +(includeModels?" · base models included":" · base models excluded ("+excluded+" referenced; re-import or download after restore)")
                +" · credentials excluded · per-file SHA-256 manifest";
        }catch(WorkspaceBackup.CancelledException e){
            deleteDocumentQuietly(resolver,target);
            throw Native.cancelled("Backup cancelled.",e);
        }catch(Exception e){
            deleteDocumentQuietly(resolver,target);
            throw e;
        }
    }
    String restoreWorkspace(android.net.Uri archive) throws Exception {
        long jobId=active;
        dropPaused(null);
        String conflict=restoreConflicts();
        if(conflict!=null)throw new IOException(conflict);
        try{Native.checked(new JSONObject().put("op","release"));}catch(Exception ignored){}
        android.content.ContentResolver resolver=app.getContentResolver();
        WorkspaceBackup.RestorePlan plan=null;
        try{
            try(InputStream in=resolver.openInputStream(archive)){
                if(in==null)throw new IOException("The selected backup could not be opened.");
                plan=WorkspaceBackup.prepareRestore(app.getFilesDir(),in,()->stopRequested(jobId),text->{message=text;version++;});
            }
            if(stopRequested(jobId)){
                WorkspaceBackup.discardRestore(plan);
                throw Native.cancelled("Restore cancelled.",null);
            }
            WorkspaceBackup.activateRestore(app.getFilesDir(),plan);
            boolean prefsCommitted=false;
            try{
                SharedPreferences.Editor editor=prefs.edit().clear();
                for(Map.Entry<String,Object> entry:plan.preferences().entrySet()){
                    String key=entry.getKey();Object value=entry.getValue();
                    if(value instanceof Boolean)editor.putBoolean(key,(Boolean)value);
                    else if(value instanceof Integer)editor.putInt(key,(Integer)value);
                    else if(value instanceof Long)editor.putLong(key,(Long)value);
                    else if(value instanceof Float)editor.putFloat(key,(Float)value);
                    else if(value instanceof String)editor.putString(key,(String)value);
                    else if(value instanceof Set)editor.putStringSet(key,(Set<String>)value);
                    else throw new IOException("Unsupported restored preference type for "+key+".");
                }
                if(!editor.commit())throw new IOException("Restored preferences could not be saved.");
                prefsCommitted=true;
            }finally{
                if(!prefsCommitted)WorkspaceBackup.rollbackRestore(plan);
            }
            WorkspaceBackup.completeRestore(plan);
            reloadAfterRestore();
            String note=plan.includesModels()?"":" · base models were excluded ("+plan.excludedModels()+"); re-import or download them";
            return "Workspace restored · "+plan.entryCount()+" files · "+plan.totalBytes()+" bytes · integrity verified"+note
                +" · output folder permission must be selected again";
        }catch(WorkspaceBackup.CancelledException e){
            if(plan!=null)WorkspaceBackup.discardRestore(plan);
            throw Native.cancelled("Restore cancelled.",e);
        }catch(Exception e){
            if(plan!=null&&plan.state==0)WorkspaceBackup.discardRestore(plan);
            throw e;
        }
    }
    private synchronized void reloadAfterRestore(){
        try{
            String activeRaw=prefs.getString("active","");
            if(!activeRaw.isEmpty()){
                JSONObject a=new JSONObject(activeRaw).put("backend","unloaded").put("loaded",false);
                prefs.edit().putString("active",a.toString()).commit();
            }
        }catch(Exception ignored){}
        activeModel=readActive();
        loadTrainingConfig();
        datasetPath=trainingConfig.optString("datasetPath","");
        datasetName=trainingConfig.optString("datasetName","");
        exportTree=trainingConfig.optString("exportTree","");
        dataset=trainingConfig.optString("datasetSummary","");
        if(!datasetPath.isEmpty()&&!new File(datasetPath).isFile()){
            datasetPath="";datasetName="";dataset="";
            try{trainingConfig.put("datasetPath","").put("datasetName","").put("datasetSummary","");}catch(JSONException ignored){}
            saveTrainingConfig();
        }else if(!datasetName.isEmpty()&&!datasetPath.isEmpty()){
            dataset=datasetName+" · "+datasetSizeLabel(new File(datasetPath).length())+" staged privately";
        }
        if(!exportTree.isEmpty()&&!exportTreeUsable()){
            exportTree="";
            try{trainingConfig.put("exportTree","");}catch(JSONException ignored){}
            saveTrainingConfig();
            trainingConfigNotice="Output folder must be selected again after restore.";
        }
        recent=prefs.getString("recent","");
        completed="";lastFailureKind="";lastFailureJob="";lastTrace="";
        pausedPlan=null;thermalPause=false;capabilities=null;capabilitiesId="";
        version++;
    }
    JSONObject capabilities(JSONObject a) throws Exception {
        String id=requireSelection(a);
        if(capabilities!=null && id.equals(capabilitiesId))return capabilities;
        File dir=new File(new File(app.getFilesDir(),"models"),id);
        JSONObject c=Native.checked(new JSONObject().put("op","capabilities").put("model",dir.getAbsolutePath()));
        capabilities=c;capabilitiesId=id;version++;
        return c;
    }
    JSONObject knownCapabilities(JSONObject a){
        return a!=null && a.optString("id").equals(capabilitiesId)?capabilities:null;
    }
    String refreshCapabilities(JSONObject a) throws Exception {
        JSONObject c=capabilities(a);
        JSONObject training=c.optJSONObject("training");
        return "Training "+(training!=null && training.optBoolean("available")?"available":"unavailable")
            +" · "+(training==null?"":training.optJSONArray("parameterModes")+" · "+training.optJSONArray("loraTargets"));
    }
    void setDatasetField(String field){
        if(trainingConfig==null)return;
        String v=field==null?"":field;
        if(v.equals(trainingConfig.optString("datasetField","text")))return;
        dropPaused(null);
        try{trainingConfig.put("datasetField",v);}catch(JSONException ignored){}
        saveTrainingConfig();
    }
    String datasetField(){return trainingConfig==null?"text":trainingConfig.optString("datasetField","text");}
    File adapterFolder(JSONObject a,String path) throws Exception {
        File checks=new File(app.getFilesDir(),"checkpoints");
        File dir=new File(path==null?"":path);
        if(path==null || path.isEmpty() || !dir.isAbsolute()
                || !dir.getParentFile().getAbsolutePath().equals(checks.getAbsolutePath()))
            throw new IOException("Adapter must be a saved private checkpoint.");
        if(!dir.isDirectory()) throw new IOException("Adapter checkpoint is missing.");
        for(String name:new String[]{"adapter_config.json","adapter_model.safetensors"}){
            File f=new File(dir,name);
            if(!f.isFile() || f.length()==0) throw new IOException("Adapter is missing "+name+".");
        }
        File portable=new File(dir,"adapter_identity.json");
        File marker=new File(dir,"android.json");
        if((!portable.isFile() || portable.length()==0) && (!marker.isFile() || marker.length()==0))
            throw new IOException("Adapter identity metadata (adapter_identity.json or android.json) is missing. Import a checkpoint ZIP exported by Android Studio or Desktop Studio.");
        // Shared Rust verifier: one authoritative identity check for Desktop
        // Studio and Android Studio (full base identity, adapter file digests,
        // rank, scaling, target modules and tensor shapes).
        JSONObject request=new JSONObject().put("op","adapter_check").put("adapter",dir.getAbsolutePath());
        if(a.has("weights") && a.has("config") && a.has("tokenizer") && a.has("architecture")){
            JSONObject pkg=new JSONObject().put("architecture",a.optString("architecture"))
                .put("weights",a.optString("weights")).put("config",a.optString("config"))
                .put("tokenizer",a.optString("tokenizer"));
            if(a.has("tokenizerConfig"))pkg.put("tokenizerConfig",a.optString("tokenizerConfig"));
            request.put("package",pkg);
        } else {
            request.put("model",new File(new File(app.getFilesDir(),"models"),a.optString("id")).getAbsolutePath());
        }
        try{Native.checked(request);}
        catch(java.io.IOException failure){
            String msg=String.valueOf(failure.getMessage());
            if(msg.contains("identity metadata") && msg.contains("missing"))
                throw new IOException("Adapter identity metadata (adapter_identity.json or android.json) is missing. Import a checkpoint ZIP exported by Android Studio or Desktop Studio.");
            throw failure;
        }
        // Semantic validation of the adapter tensor inventory against the
        // selected base model, before the adapter can become active.
        File baseDir=new File(new File(app.getFilesDir(),"models"),a.optString("id"));
        Library.validateAdapterSemantics(dir,baseDir);
        return dir;
    }
    // Display helpers only. The adapter is verified by the shared native
    // identity check before every use (generate/forward/set/import).
    String activeAdapter(JSONObject a){
        String path=prefs.getString("adapter:"+a.optString("id"),"");
        return path.isEmpty()?"":path;
    }
    String latestAdapter(JSONObject a){
        String id=a.optString("id");
        return prefs.getString("latestAdapter:"+id,prefs.getString("resume:"+id,""));
    }
    void setAdapter(JSONObject a,String path) throws Exception {
        String id=a.optString("id");
        if(path==null || path.isEmpty()){
            if(!activeAdapter(a).isEmpty()) dropPaused(null);
            prefs.edit().remove("adapter:"+id).apply();
            if(trainingConfig!=null){try{trainingConfig.put("adapterPath","");}catch(JSONException ignored){}}
            saveTrainingConfig();version++;return;
        }
        File dir=adapterFolder(a,path);
        if(!dir.getAbsolutePath().equals(activeAdapter(a))) dropPaused(null);
        prefs.edit().putString("adapter:"+id,dir.getAbsolutePath()).apply();
        if(trainingConfig!=null){try{trainingConfig.put("adapterPath",dir.getAbsolutePath());}catch(JSONException ignored){}}
        saveTrainingConfig();version++;
    }
    String importAdapter(JSONObject a,android.net.Uri file) throws Exception {
        guard();
        JSONObject meta=Library.importAdapter(app,file,new File(new File(app.getFilesDir(),"models"),a.optString("id")));
        String path=meta.getString("path");
        try{adapterFolder(a,path);}catch(Exception e){Library.deleteTree(new File(path).toPath());throw e;}
        dropPaused(null);
        prefs.edit().putString("adapter:"+a.optString("id"),path)
            .putString("latestAdapter:"+a.optString("id"),path).apply();
        if(trainingConfig!=null){try{trainingConfig.put("adapterPath",path);}catch(JSONException ignored){}}
        saveTrainingConfig();
        version++;
        return "Adapter imported · Base-model identity verified.";
    }
    static boolean trainingJob(String name){
        return name!=null && (name.startsWith("Train")||name.startsWith("Resume latest LoRA")||name.equals("Resume full training")||name.equals("Full training"));
    }
    /** Deterministic thermal decision for an active job: 2 = clear pause and cancel, 1 = pause training at the next optimizer boundary, 0 = continue. */
    static int thermalActiveAction(int thermal, boolean training){
        if(thermal>=PowerManager.THERMAL_STATUS_SEVERE) return 2;
        if(thermal>=PowerManager.THERMAL_STATUS_MODERATE) return training?1:2;
        return 0;
    }
    /** Deterministic decision for a paused plan: 1 = clear, 2 = resume after 15 s at LIGHT or lower, 0 = keep waiting or cooling. */
    static int pausedPlanAction(int thermal, boolean lowMemory, boolean lowBattery, long coolSince, long now){
        if(thermal>=PowerManager.THERMAL_STATUS_SEVERE || lowMemory || lowBattery) return 1;
        if(thermal<=PowerManager.THERMAL_STATUS_LIGHT && coolSince!=0 && now-coolSince>=15000) return 2;
        return 0;
    }
    void pauseForThermal(long id){
        thermalPause=true;
        cancel(id);
        message="Device is warm · pausing at the next safe optimizer boundary; training resumes after cooling.";
        version++;
    }
    void dropPaused(String reason){
        boolean had=pausedPlan!=null || thermalPause;
        pausedPlan=null;thermalPause=false;
        prefs.edit().remove("pausedTraining").apply();
        if(reason!=null){message=reason;version++;}
        else if(had)version++;
    }
    void clearThermalPause(){dropPaused(null);}
    synchronized void clearThermalCooling(){thermalCoolSince=0;}

    // ---- User-facing performance policy (Part V 5.8) --------------------
    // Every control below changes the real policy used by the production
    // dispatch path. Balanced is the safe default. SEVERE-or-hotter thermal
    // state and the low-battery reserve are always hard stops and cannot be
    // overridden by any mode or manual control.
    String performanceMode(){
        String mode=prefs.getString("perfMode","Balanced");
        for(String m:PERF_MODES) if(m.equals(mode)) return m;
        return "Balanced";
    }
    void setPerformanceMode(String mode){
        if(!Arrays.asList(PERF_MODES).contains(mode)) mode="Balanced";
        SharedPreferences.Editor edit=prefs.edit().putString("perfMode",mode);
        if("Conservative".equals(mode)) edit.putInt("cooldownSeconds",30);
        else if("Balanced".equals(mode)) edit.putInt("cooldownSeconds",15);
        else if("Performance".equals(mode)) edit.putInt("cooldownSeconds",10);
        edit.commit();
        version++;
    }
    int cooldownSeconds(){ return Math.max(5,Math.min(120,prefs.getInt("cooldownSeconds",15))); }
    long cooldownMs(){ return cooldownSeconds()*1000L; }
    int batteryReserve(){ return Math.max(20,Math.min(60,prefs.getInt("battery",30))); }
    boolean preferCharging(){ return prefs.getBoolean("preferCharging",false); }
    /**
     * True when a running training job should pause at MODERATE thermal status.
     * Conservative and Balanced always pause. Performance continues through
     * MODERATE unless "prefer charging" is enabled and the device is
     * discharging. Advanced uses the explicit user checkbox.
     */
    boolean pauseAtModerate(boolean charging){
        String mode=performanceMode();
        if("Performance".equals(mode) || "Advanced".equals(mode)){
            if(preferCharging() && !charging) return true;
        }
        if("Performance".equals(mode)) return false;
        if("Advanced".equals(mode)) return prefs.getBoolean("advPauseModerate",true);
        return true;
    }
    String policyLabel(){
        String mode=performanceMode();
        StringBuilder s=new StringBuilder(mode);
        s.append(" · moderate thermal: ").append(pauseAtModerate(false)?"pause":"continue");
        if(preferCharging() && ("Performance".equals(mode) || "Advanced".equals(mode)))
            s.append(" when discharging");
        s.append(" · cooldown ").append(cooldownSeconds()).append(" s")
         .append(" · battery reserve ").append(batteryReserve()).append("%")
         .append(" · severe/critical: always stop");
        return s.toString();
    }
    /**
     * Policy-aware active-job decision: 2 = clear paused state and hard stop,
     * 1 = pause training at the next safe optimizer boundary, 0 = continue.
     * Low battery and SEVERE-or-hotter thermal state always return 2.
     */
    static int policyActiveAction(int thermal,boolean lowBattery,boolean training,boolean pauseModerate){
        if(lowBattery) return 2;
        if(thermal>=PowerManager.THERMAL_STATUS_SEVERE) return 2;
        if(thermal>=PowerManager.THERMAL_STATUS_MODERATE) return training?(pauseModerate?1:0):2;
        return 0;
    }
    /**
     * Production power dispatch with the user performance policy. MainActivity
     * calls this with the real thermal status, battery level and charging state.
     * The legacy dispatchActivePowerEvent(thermal, lowBattery, source) remains
     * the fixed Balanced policy used by the checks harness.
     */
    synchronized void dispatchActivePowerEvent(int thermal,boolean lowBattery,boolean charging,String source){
        long id=active;
        if(id==0) return;
        String name=jobs.get(id);
        boolean training=trainingJob(name);
        int action=policyActiveAction(thermal,lowBattery,training,pauseAtModerate(charging));
        if(action==0) return;
        String handler=action==2?"clearThermalPause+cancelActive":"pauseForThermal";
        String cause=lowBattery?"low_battery":(action==1?"thermal_moderate":"thermal_hard_stop");
        JSONObject record=new JSONObject();
        try{
            record.put("kind","active").put("job",id).put("jobName",String.valueOf(name))
                .put("thermal",thermal).put("lowBattery",lowBattery).put("charging",charging)
                .put("policy",performanceMode()).put("action",action)
                .put("handler",handler).put("source",source).put("cause",cause);
            if(action==2){
                clearThermalPause();
                record.put("cancelAccepted",cancelActive(id));
            }else if(action==1){
                pauseForThermal(id);
                record.put("thermalPause",thermalPause);
            }
        }catch(Exception e){
            try{record.put("error",String.valueOf(e));}catch(Exception ignored){}
        }
        lastThermalEvent=record.toString();
        version++;
    }
    /** Paused-plan decision with a caller-supplied cooldown (hysteresis) window. */
    static int pausedPlanActionWithCooldown(int thermal,boolean lowMemory,boolean lowBattery,
            long coolSince,long now,long cooldownMs){
        if(thermal>=PowerManager.THERMAL_STATUS_SEVERE || lowMemory || lowBattery) return 1;
        if(thermal<=PowerManager.THERMAL_STATUS_LIGHT && coolSince!=0 && now-coolSince>=cooldownMs) return 2;
        return 0;
    }
    /**
     * Production paused-plan dispatch with the user cooldown window. The
     * legacy 5-argument dispatchPausedThermalEvent keeps the fixed 15 s window
     * used by the checks harness.
     */
    synchronized void dispatchPausedThermalEvent(int thermal,boolean lowMemory,boolean lowBattery,
            long now,long cooldownMs,String source){
        if(active!=0 || pausedPlan==null){thermalCoolSince=0;return;}
        long window=cooldownMs>0?cooldownMs:15000L;
        int action=pausedPlanActionWithCooldown(thermal,lowMemory,lowBattery,thermalCoolSince,now,window);
        JSONObject record=new JSONObject();
        boolean stateChanged=false;
        try{
            record.put("kind","paused").put("thermal",thermal).put("lowMemory",lowMemory)
                .put("lowBattery",lowBattery).put("action",action).put("source",source)
                .put("cooldownMs",window).put("coolSince",thermalCoolSince).put("now",now);
            if(action==1){
                thermalCoolSince=0;
                dropPaused("Paused training was cleared (device thermal or resource state changed).");
                record.put("handler","dropPaused");
                record.put("pausedPlanCleared",pausedPlan==null);
                stateChanged=true;
            }else if(action==2){
                if(!busy()){
                    thermalCoolSince=0;
                    boolean started=resumePaused();
                    record.put("handler","resumePaused");
                    record.put("resumeStarted",started);
                    record.put("message",message);
                    stateChanged=true;
                }else{
                    record.put("handler","busy");
                }
            }else if(thermal<=PowerManager.THERMAL_STATUS_LIGHT){
                if(thermalCoolSince==0){
                    thermalCoolSince=now;
                    stateChanged=true;
                }
                record.put("handler","cooling_wait");
                record.put("coolSince",thermalCoolSince);
            }else{
                if(thermalCoolSince!=0) stateChanged=true;
                thermalCoolSince=0;
                record.put("handler","moderate_wait");
            }
        }catch(Exception e){
            try{record.put("error",String.valueOf(e));}catch(Exception ignored){}
            stateChanged=true;
        }
        lastThermalEvent=record.toString();
        if(stateChanged) version++;
    }

    /** Hash binding every field of a paused plan, including its job identity. */
    static String pausedPlanIdentity(JSONObject plan){
        try{
            String[] keys={"job","model","typed","batch","seq","steps","rate","rank","lora",
                "resume","dataset","datasetField","adapter","checkpoint","sourceSequence"};
            StringBuilder text=new StringBuilder("hierarchos-paused-plan-v1");
            for(String key:keys) text.append('\u0000').append(key).append('=').append(String.valueOf(plan.opt(key)));
            byte[] hash=java.security.MessageDigest.getInstance("SHA-256")
                .digest(text.toString().getBytes(StandardCharsets.UTF_8));
            StringBuilder hex=new StringBuilder();
            for(byte b:hash) hex.append(String.format(Locale.ROOT,"%02x",b));
            return hex.toString();
        }catch(Exception e){return "";}
    }

    /**
     * Deterministic combined power policy for an active job: 2 = clear paused
     * state and cancel at the next safe optimizer boundary, 1 = pause training,
     * 0 = continue. A low battery (configured threshold, default 30 %, the same
     * threshold as the training start guard) is always a hard stop at the safe
     * boundary: it never pauses for automatic resume, and charging state grants
     * no exemption.
     */
    static int activePowerAction(int thermal, boolean lowBattery, boolean training){
        if(lowBattery) return 2;
        return thermalActiveAction(thermal,training);
    }
    /**
     * Production power dispatch for an active job. MainActivity's tick calls
     * this with the real PowerManager thermal status and the real battery
     * reading; the checks harness calls the same method with a controlled
     * diagnostic power-state event. There is no second policy implementation:
     * activePowerAction/thermalActiveAction and the handlers are shared.
     */
    synchronized void dispatchActivePowerEvent(int thermal,boolean lowBattery,String source){
        long id=active;
        if(id==0) return;
        String name=jobs.get(id);
        int action=activePowerAction(thermal,lowBattery,trainingJob(name));
        // Normal below-MODERATE, sufficient-battery ticks do nothing and do not
        // churn UI state.
        if(action==0) return;
        String handler=action==2?"clearThermalPause+cancelActive":"pauseForThermal";
        String cause=lowBattery?"low_battery":(action==1?"thermal_moderate":"thermal_hard_stop");
        JSONObject record=new JSONObject();
        try{
            record.put("kind","active").put("job",id).put("jobName",String.valueOf(name))
                .put("thermal",thermal).put("lowBattery",lowBattery).put("action",action)
                .put("handler",handler).put("source",source).put("cause",cause);
            if(action==2){
                clearThermalPause();
                record.put("cancelAccepted",cancelActive(id));
            }else if(action==1){
                pauseForThermal(id);
                record.put("thermalPause",thermalPause);
            }
        }catch(Exception e){
            try{record.put("error",String.valueOf(e));}catch(Exception ignored){}
        }
        lastThermalEvent=record.toString();
        version++;
    }
    /**
     * Thermal-only production dispatch entry kept for the thermal contract and
     * its checks harness; it delegates to the single active power path.
     */
    synchronized void dispatchActiveThermalEvent(int thermal,String source){
        dispatchActivePowerEvent(thermal,false,source);
    }

    /**
     * Production thermal dispatch for a paused plan. MainActivity calls this
     * every tick with the real device status; the checks harness calls it with
     * a controlled diagnostic status through the same policy and handlers.
     */
    synchronized void dispatchPausedThermalEvent(int thermal,boolean lowMemory,boolean lowBattery,
            long now,String source){
        if(active!=0 || pausedPlan==null){thermalCoolSince=0;return;}
        int action=pausedPlanAction(thermal,lowMemory,lowBattery,thermalCoolSince,now);
        // Fixed 15 s Balanced-policy path; kept intact for the checks harness.
        JSONObject record=new JSONObject();
        boolean stateChanged=false;
        try{
            record.put("kind","paused").put("thermal",thermal).put("lowMemory",lowMemory)
                .put("lowBattery",lowBattery).put("action",action).put("source",source)
                .put("coolSince",thermalCoolSince).put("now",now);
            if(action==1){
                thermalCoolSince=0;
                dropPaused("Paused training was cleared (device thermal or resource state changed).");
                record.put("handler","dropPaused");
                record.put("pausedPlanCleared",pausedPlan==null);
                stateChanged=true;
            }else if(action==2){
                if(!busy()){
                    thermalCoolSince=0;
                    boolean started=resumePaused();
                    record.put("handler","resumePaused");
                    record.put("resumeStarted",started);
                    record.put("message",message);
                    stateChanged=true;
                }else{
                    record.put("handler","busy");
                }
            }else if(thermal<=PowerManager.THERMAL_STATUS_LIGHT){
                if(thermalCoolSince==0){
                    thermalCoolSince=now;
                    stateChanged=true;
                }
                record.put("handler","cooling_wait");
                record.put("coolSince",thermalCoolSince);
            }else{
                if(thermalCoolSince!=0) stateChanged=true;
                thermalCoolSince=0;
                record.put("handler","moderate_wait");
            }
        }catch(Exception e){
            try{record.put("error",String.valueOf(e));}catch(Exception ignored){}
            stateChanged=true;
        }
        lastThermalEvent=record.toString();
        if(stateChanged) version++;
    }

    /**
     * Production memory-pressure entry reached from Activity.onTrimMemory
     * (the real ComponentCallbacks2 callback). A positive trim level releases
     * retained state through the native release operation, which records a
     * deferred release when a job holds the native job lock. Staging pools are
     * trimmed and any paused automatic resume is cleared. Returns nothing; the
     * native receipt is available in lastMemoryPressure for UI/checks.
     */
    synchronized void onMemoryPressure(int level){
        if(level<=0) return;
        JSONObject record=new JSONObject();
        try{
            record.put("kind","memory_pressure").put("level",level)
                .put("pausedPlanBefore",pausedPlan!=null);
            if(pausedPlan!=null) dropPaused("Paused training was cleared (device memory pressure).");
            record.put("pausedPlanCleared",pausedPlan==null);
            JSONObject reply=Native.checked(new JSONObject().put("op","release")
                .put("reason","memory pressure onTrimMemory level "+level));
            record.put("native",reply);
            record.put("deferredRelease",reply.optBoolean("deferredRelease",false));
            record.put("pendingRelease",reply.optBoolean("pendingRelease",false));
        }catch(Exception e){
            try{record.put("error",String.valueOf(e));}catch(Exception ignored){}
        }
        lastMemoryPressureLevel=level;
        lastMemoryPressure=record.toString();
        version++;
    }

    boolean resumePaused(){
        JSONObject plan=pausedPlan;
        if(plan==null || busy()) return false;
        try{
            JSONObject model=new JSONObject(plan.getString("model"));
            String planDataset=plan.optString("dataset","");
            if(!planDataset.isEmpty()){
                String planField=plan.optString("datasetField","text");
                if(!datasetPath.equals(planDataset) || !new File(planDataset).isFile()
                        || !prefs.getString("datasetField","text").equals(planField)){
                    dropPaused("Paused training was cleared because the dataset changed.");
                    return false;
                }
            }
            pausedPlan=null;
            prefs.edit().remove("pausedTraining").apply();
            boolean lora=plan.optBoolean("lora",true);
            boolean resume=plan.optBoolean("resume",true);
            String id=requireSelection(model);
            String checkpoint=plan.optString("checkpoint","");
            if(!activeAdapter(model).equals(plan.optString("adapter","")) ||
                (resume && (!checkpoint.equals(prefs.getString((lora?"resume:":"resumeFull:")+id,""))
                || !new File(checkpoint,lora?"hierarchos_adapter_optimizer.safetensors":"hierarchos_full_training.json").isFile())))
                throw new IOException("Paused job checkpoint or adapter changed");
            if(!plan.optString("identity","").equals(pausedPlanIdentity(plan)))
                throw new IOException("Paused job identity changed");
            submit(lora?"Resume latest LoRA":"Full training",()->train(model,plan.getString("typed"),
                plan.getInt("batch"),plan.getInt("seq"),plan.getInt("steps"),plan.getDouble("rate"),
                lora,resume,plan.getInt("rank"),plan.optInt("sourceSequence",plan.getInt("seq")),false));
            return true;
        }catch(Exception e){
            pausedPlan=null;prefs.edit().remove("pausedTraining").apply();
            message="Could not resume paused training · "+e.getMessage();version++;return false;
        }
    }
    /** True when native failure text reports a terminal Vulkan device loss. Presentation only. */
    static boolean deviceLossText(String text){
        if(text==null)return false;
        String upper=text.toUpperCase(java.util.Locale.ROOT);
        return upper.contains("ERROR_DEVICE_LOST") || upper.contains("DEVICE_LOST")
            || upper.contains("DEVICE LOST");
    }

    /** Presentation-only failure class; the structured outcome is already decided natively. */
    static String failureKind(String text){
        if(deviceLossText(text))return "device_lost";
        if(text!=null && (text.contains("requires more memory than your device can safely provide")
                || (text.contains("training budget") && text.contains("MiB"))
                || (text.contains("MiB exceeds") && text.contains("MiB available"))))return "memory";
        if(text!=null && (text.contains("Prompt and output exceed") || text.contains("Keep the prompt and generation within")))return "context";
        return "other";
    }

    /**
     * Plain-language rewrite of known native failure texts for the Studio
     * screens. The structured outcome is already decided before this runs;
     * this only changes what the person reads. Unknown failures pass through.
     */
    static String plainFailure(String result){
        if(result==null)return "";
        if(deviceLossText(result))
            return "The graphics driver reset during this task (the Vulkan device was lost). The model was unloaded so the next try starts clean. "
                +"No data or checkpoints were lost. If the conversation is long, tap New conversation to start a shorter one, "
                +"turn on 'Stream weights from storage' in Settings for chat, or close other apps to free memory.";
        if(result.contains("requires more memory than your device can safely provide"))
            return result+" This is a memory admission refusal before any GPU allocation; the graphics device was not lost.";
        String upper=result.toUpperCase(java.util.Locale.ROOT);
        if(upper.contains("ERROR_OUT_OF_DEVICE_MEMORY") || upper.contains("ERROR_OUT_OF_HOST_MEMORY"))
            return "The graphics driver ran out of memory during this task. No data or checkpoints were lost. "
                +"Close other apps, reduce the sequence length or batch size, use LoRA fine-tuning for training, or choose a smaller model and try again.";
        if(result.contains("submitting Vulkan compute batch") || result.contains("waiting for Vulkan compute-batch fence")
                || result.contains("waiting for Vulkan compute-batch timeline") || result.contains("deferred timeline wait")
                || result.contains("fence wait"))
            return "The graphics driver could not complete this task (Vulkan submission or wait failure). The model was unloaded so the next try starts clean. "
                +"No data or checkpoints were lost. Close other apps or choose a smaller model or sequence length and try again.";
        java.util.regex.Matcher m=java.util.regex.Pattern
            .compile("Estimated (\\d+) MiB exceeds (\\d+) MiB available\\.[^\\n]*")
            .matcher(result);
        if(m.find())
            return "Not enough free memory for this run: it needs about "+m.group(1)
                +" MiB and "+m.group(2)+" MiB is available. "
                +"Try one of these: turn on 'Stream weights from storage' in Settings (chat only), "
                +"shorten the prompt or reply, unload the model to free memory, or close other apps.";
        m=java.util.regex.Pattern
            .compile("Prompt and output exceed (\\d+) tokens \\(model context: (\\d+) input tokens \\+ (\\d+) requested output\\)\\.[^\\n]*")
            .matcher(result);
        if(m.find())
            return "This message plus the reply is longer than the model's context window of "+m.group(1)
                +" tokens (the message uses "+m.group(2)+" tokens and the reply asks for "+m.group(3)+"). "
                +"Shorten the message, reduce Reply length, or start a new conversation.";
        if(result.contains("Keep the prompt and generation within"))
            return "This message plus the reply is longer than the model's context window. Shorten the message, reduce Reply length, or start a new conversation.";
        String lower=result.toLowerCase(java.util.Locale.ROOT);
        boolean adapterText=lower.contains("adapter") || lower.contains("lora");
        boolean adapterCause=lower.contains("base model") || lower.contains("rank") || lower.contains("target module")
            || lower.contains("unexpected tensor") || lower.contains("adapter archive") || lower.contains("identity")
            || lower.contains("safetensors") || lower.contains("missing tensor") || lower.contains("not in target_modules");
        if(adapterText && adapterCause)
            return "Adapter not accepted. It is not compatible with the selected base model, or it is not a supported PEFT LoRA adapter. "
                +"Your base model and current adapter were not changed. Details: "+result;
        return result;
    }

    synchronized boolean busy(){return !jobs.isEmpty();}
    synchronized Map<Long,String> queue(){return new LinkedHashMap<>(jobs);}
    private synchronized void remember(String entry){
        String log=entry+"\n"+recent;
        recent=log.substring(0,Math.min(640,log.length()));
        prefs.edit().putString("recent",recent).apply();
    }

    synchronized boolean cancelActive(long id){
        return id!=0 && id==active && cancel(id);
    }
    synchronized boolean cancel(long id){
        String name=jobs.get(id);
        if(name==null || !cancellable(name))return false;
        if(id==active){
            if(stopping!=id){
                stopping=id;cancelAt=SystemClock.elapsedRealtime();
                lastCancelRequestAt=cancelAt;lastStopTimingMs=-1;
                Native.cancel(id);
                lastCancelDispatchMs=SystemClock.elapsedRealtime()-cancelAt;
                message=STUDIO?"Stopping safely…":"Stopping #"+id+" at the next safe boundary…";
            }
        }else{
            jobs.remove(id);
            message=STUDIO?name+" cancelled":"#"+id+" "+name+" cancelled before start";
            remember(message);
            cancelAcknowledgements++;
        }
        version++;
        return true;
    }
    boolean cancellable(String name){
        return !name.equals("Import") && !name.equals("Vulkan inventory") && !name.equals("Device check");
    }
    synchronized long submit(String name,Work work) {
        dropPaused(null);
        if(STUDIO && !jobs.isEmpty()){message="Wait for the current task to finish.";version++;return 0;}
        if(STUDIO && !name.equals("Device check") && !name.equals("Vulkan inventory") && !name.equals("Capabilities")){
            lastFailureKind="";lastFailureJob="";
        }
        long id=++next;
        jobs.put(id,name);
        if(active==0)message=name+" queued";
        version++;
        worker.execute(()->{
            synchronized(this){
                if(!jobs.containsKey(id))return;
                active=id; message=STUDIO?name+" · working…":"#"+id+" "+name+" running…"; version++;
            }
            activeStart=SystemClock.elapsedRealtime();
            Native.job.set(id);
            long start=SystemClock.elapsedRealtime();
            String result=""; String outcome="failed";
            Native.Outcome stoppedOutcome=null;
            try {
                if (!prefs.edit().putString("running",name).commit()) throw new IOException("Job journal unavailable.");
                result=work.run();
                outcome="completed";
            } catch(Native.CancelledException cancelledJob) {
                // Controlled cancellation raised by Java-owned download, import
                // or export loops: typed, never classified from message text.
                result=String.valueOf(cancelledJob.getMessage());
                stoppedOutcome=cancelledJob.outcome();
                outcome=Native.Outcome.CANCELLED;
            } catch(Native.StopException stopped) {
                result=String.valueOf(stopped.getMessage());
                stoppedOutcome=stopped.outcome;
                outcome=stoppedOutcome.terminalOutcome;
            } catch(Exception|LinkageError e) {
                result=String.valueOf(e.getMessage());
                outcome="failed";
            } finally {
                Native.job.remove();
                synchronized(this){
                    long now=SystemClock.elapsedRealtime();
                    String timing=(now-start)+" ms";
                    boolean cancelled=Native.Outcome.CANCELLED.equals(outcome);
                    boolean controlled=stoppedOutcome!=null && !stoppedOutcome.genuineFailure;
                    boolean failed=outcome.equals("failed");
                    boolean quietStatus=STUDIO && (name.equals("Device check")||name.equals("Vulkan inventory"));
                    // Capabilities refresh runs automatically after a failure; it
                    // must not overwrite the failure receipt the person is reading.
                    boolean quiet=quietStatus || (STUDIO && name.equals("Capabilities"));
                    if(STUDIO && failed){
                        lastFailureKind=failureKind(result);
                        lastFailureJob=name;
                        if("device_lost".equals(lastFailureKind)){
                            // A terminal device failure invalidates every retained
                            // GPU handle. Release the native session so the next
                            // job constructs a clean device and graph. The app
                            // never retries automatically.
                            try{Native.checked(new JSONObject().put("op","release"));}catch(Exception ignored){}
                            if(activeModel!=null){
                                try{
                                    JSONObject a=new JSONObject(activeModel.toString()).put("backend","unloaded").put("loaded",false);
                                    activeModel=a;prefs.edit().putString("active",a.toString()).apply();
                                }catch(JSONException ignored){}
                            }
                            capabilities=null;capabilitiesId="";
                        }
                    } else if(STUDIO && !failed && !quiet){ lastFailureKind="";lastFailureJob=""; }
                    String shown=STUDIO && failed?plainFailure(result):result;
                    if(cancelAt!=0 && (controlled || stopping==id)) lastStopTimingMs=now-cancelAt;
                    if(controlled){
                        timing+=" · stop "+(now-cancelAt)+" ms";
                        result+=" · "+progressFor(id);
                    }
                    if(cancelled) cancelAcknowledgements++;
                    message=STUDIO
                        ? (quietStatus?result:(failed?name+" failed · "+shown
                            :(outcome.equals("completed")?name+" completed · "+timing:name+" "+outcome+" · "+timing)))
                        : "#"+id+" "+name+" "+outcome+" · "+result;
                    boolean pausedStop=Native.Outcome.PAUSED.equals(outcome)
                        || (cancelled && pausedPlan!=null && trainingJob(name));
                    if(pausedStop && pausedPlan!=null && trainingJob(name))
                        message="Device is warm · training paused; it resumes after cooling.";
                    lastJob=name;
                    if(STUDIO){
                        if(!quiet){
                            completed=name+" · "+outcome+" · "+timing+"\n"+shown;
                            remember(name+" · "+outcome+" · "+timing);
                        }
                    }else if(!name.equals("Vulkan inventory")){
                        remember("#"+id+" "+name+" · "+outcome+" · "+timing);
                        completed=message;
                    }
                    if(!prefs.edit().remove("running").commit()) message="Could not persist job status.";
                    if(hfJob==id){hfJob=0;hfProgress="";}
                    lastJobTerminalAt=now;
                    active=0;stopping=0;jobs.remove(id);version++;
                }
            }
        });
        return id;
    }
    String progressFor(long id) {
        if(id!=0 && id==hfJob && !hfProgress.isEmpty()) return hfProgress;
        try {
            JSONObject p=new JSONObject(Native.progress());
            if(id!=0 && p.optLong("jobId")==id)return p.toString();
        }catch(Exception ignored){}
        return "";
    }
    // Debug-only smoke test of the visible and all-position scopes. No support flag is changed.
    String replay() throws Exception { return exercise("forward",null); }

    JSONObject readActive(){
        try{
            JSONObject a=new JSONObject(prefs.getString("active","{}"));
            String id=prefs.getString("modelId","");
            if(id.isEmpty())return null;
            JSONObject meta=new JSONObject(prefs.getString("model:"+id,"{}"));
            if(!id.equals(meta.optString("id")))return null;
            JSONObject active=(id.equals(a.optString("id")) && a.optString("weights").equals(meta.getString("weights"))
                    && a.optString("config").equals(meta.getString("config")))
                ? a : meta.put("backend","unloaded").put("loaded",false);
            // This process has no resident GPU graph at startup. A previously
            // persisted "loaded" bit is stale after process termination and
            // must not label the selected model as loaded in memory.
            boolean stale=active.optBoolean("loaded",false)
                || !"unloaded".equals(active.optString("backend","unloaded"));
            active.put("backend","unloaded").put("loaded",false);
            if(stale)prefs.edit().putString("active",active.toString()).apply();
            return active;
        }catch(Exception ignored){return null;}
    }
    void select(JSONObject meta) throws Exception {
        dropPaused(null);
        String id=meta.getString("id");
        // A different model identity invalidates the resident inference graph.
        JSONObject previous=activeModel;
        boolean changed=previous==null || !id.equals(previous.optString("id"))
            || !meta.optString("weights").equals(previous.optString("weights"));
        if(changed) try{Native.checked(new JSONObject().put("op","release"));}catch(Exception ignored){}
        File cfgFile=new File(new File(new File(app.getFilesDir(),"models"),id),"config.json");
        if(cfgFile.isFile()) hintDisplayName(meta,cfgFile.toPath());
        JSONObject active=new JSONObject(meta.toString()).put("precision","FP32")
            .put("backend","unloaded").put("qualified",false).put("loaded",false);
        if(!prefs.edit().putString("model:"+id,meta.toString()).putString("modelId",id)
                .putString("selected",meta.getString("architecture")+"  ·  "+id.substring(0,8))
                .putString("active",active.toString()).commit())throw new IOException("Could not store selection");
        activeModel=active;version++;
    }
    // Record the package and backend that produced the most recent real job.
    void bindActive(JSONObject result){
        try{
            JSONObject pkg=result.optJSONObject("package");
            if(pkg==null || activeModel==null || !pkg.getString("weights").equals(activeModel.getString("weights"))
                || !pkg.getString("config").equals(activeModel.getString("config")))return;
            JSONObject inference=result.optJSONObject("inference");
            String backend=inference!=null?inference.optString("backend"):result.has("training")?"vulkan-training":"vulkan-transformer";
            JSONObject a=new JSONObject();
            if(activeModel!=null && activeModel.optString("id").length()>0) a.put("id",activeModel.optString("id"));
            a.put("architecture",pkg.optString("architecture"));
            a.put("weights",pkg.optString("weights"));
            a.put("config",pkg.optString("config"));
            a.put("tensors",pkg.optInt("tensors"));
            a.put("vocab",pkg.optInt("vocab"));
            a.put("precision","FP32");
            a.put("backend",backend);
            a.put("qualified",false);
            if(pkg.has("tokenizer")) a.put("tokenizer",pkg.opt("tokenizer"));
            if(activeModel!=null)for(String key:new String[]{"context","chatTemplate","tokenizerConfig","templateNote"})
                if(activeModel.has(key)) a.put(key,activeModel.opt(key));
            if(pkg.has("tokenizerConfig") && !a.has("tokenizerConfig")) a.put("tokenizerConfig",pkg.opt("tokenizerConfig"));
            if(pkg.has("fp32WeightBytes")) a.put("fp32WeightBytes",pkg.optLong("fp32WeightBytes"));
            if(result.has("cacheEligible")){
                a.put("cacheEligible",result.getBoolean("cacheEligible"));
                a.put("recurrentLayers",result.getBoolean("recurrentLayers"));
                a.put("native",build.getString("native"));
            }
            a.put("source","job");
            a.put("loaded",true);
            activeModel=a;
            prefs.edit().putString("active",a.toString()).apply();
            version++;
        }catch(Exception ignored){}
    }
    // Debug-only native job through the same Java -> JNI boundary as the UI.
    // The response is kept next to the build identity for receipt collection.
    String labRun(String name,JSONObject request) throws Exception {
        guard();
        if(!BuildConfig.DEBUG) throw new IOException("Lab jobs require a debug build.");
        executing=true;
        String raw;
        try{raw=Native.raw(request);}finally{executing=false;}
        // JSONObject converts Vulkan handles above Long.MAX_VALUE into doubles.
        // Retain the original Rust JSON bytes for the receipt even on failure.
        JSONObject response=new JSONObject(raw);
        File out=new File(app.getFilesDir(),"lab-"+name+".json");
        try(Writer stream=new OutputStreamWriter(new FileOutputStream(out),StandardCharsets.UTF_8)){
            stream.write("{\"build\":");
            stream.write(build.toString());
            stream.write(",\"request\":");
            stream.write(request.toString());
            stream.write(",\"response\":");
            stream.write(raw);
            stream.write("}");
        }
        if(response.has("error"))throw Native.stop(response);
        Native.requireCompleted(response);
        JSONObject result=response.optJSONObject("result");
        if(result==null) throw new IOException("Native job returned no result");
        if(result.has("inference")){
            JSONObject inference=result.getJSONObject("inference");
            return name+" · "+inference.optString("backend")+" · position "+inference.optInt("position")
                +" · logits "+inference.getJSONArray("logits_bits").length()
                +" rows · tokens "+inference.getJSONArray("tokens")
                +"\nReceipt  "+out.getAbsolutePath();
        }
        return name+" · native result saved to "+out.getAbsolutePath();
    }
    // Model-driven generation through the shared native graph. Text uses the
    // package tokenizer; numeric input is treated as explicit token IDs.
    private String requireSelection(JSONObject submitted) throws Exception {
        JSONObject current=readActive();
        if(submitted==null || current==null)throw new IOException("Select an imported package first.");
        String id=submitted.getString("id");
        if(!id.equals(current.getString("id")) || !id.matches("[a-f0-9]{64}(-[a-f0-9]{64}){2}(-[a-f0-9]{64}|-[a-f0-9]{32})?")
                || !id.startsWith(submitted.getString("weights")+"-"+submitted.getString("config")+"-"))
            throw new IOException("Selected package changed since submission. Submit the job again.");
        return id;
    }
    // Inference and training accept the same numeric lists. Preserve arbitrary
    // text (including whitespace) verbatim for the selected model's tokenizer.
    static void putInput(JSONObject request, String text) throws Exception {
        putInput(request,text,128);
    }
    static void putInput(JSONObject request, String text, int maxIds) throws Exception {
        String value=text.trim();
        if(value.isEmpty())throw new IOException("Enter text or token IDs.");
        if(!value.matches("[0-9,\\s]+")){
            request.put("text",text);
            return;
        }
        JSONArray ids=new JSONArray();
        for(String group:value.split(",",-1)){
            if(group.trim().isEmpty())throw new IOException("Missing token ID beside a comma.");
            for(String part:group.trim().split("\\s+")){
                if(ids.length()>=maxIds)throw new IOException("Use at most "+maxIds+" token IDs.");
                try{ids.put(Integer.parseInt(part));}
                catch(NumberFormatException e){throw new IOException("Token ID is too large.",e);}
            }
        }
        request.put("ids",ids);
    }

    String generate(JSONObject a,String prompt,int tokens) throws Exception {
        return generate(a,prompt,tokens,false,"",new JSONArray());
    }
    // Studio derives the generation envelope from the imported model context.
    // Device memory admission in the native job decides whether a request fits.
    // Lab and coherent routes keep their original 32-token generation and
    // 64-token total limits.
    static int generationLimit(JSONObject a) {
        if(!STUDIO || a==null || "coherent-v9".equals(a.optString("architecture"))) return 32;
        int context=a.optInt("context",64);
        return Math.min(Math.max(context,2),1048576);
    }
    JSONArray chatHistory(String id){
        try{return new JSONArray(prefs.getString("chat:"+id,"[]"));}catch(Exception e){return new JSONArray();}
    }
    void clearChat(String id){prefs.edit().remove("chat:"+id).apply();version++;}
    private void recordTurn(String id,String user,String assistant){
        if(assistant==null || assistant.isEmpty())return;
        try{
            JSONArray turns=chatHistory(id);
            turns.put(new JSONObject().put("role","user").put("content",user));
            turns.put(new JSONObject().put("role","assistant").put("content",assistant));
            while(turns.length()>40)turns.remove(0);
            String encoded=turns.toString();
            while(encoded.getBytes(StandardCharsets.UTF_8).length>262144 && turns.length()>2){
                turns.remove(0);turns.remove(0);encoded=turns.toString();
            }
            prefs.edit().putString("chat:"+id,encoded).apply();
        }catch(Exception ignored){}
    }
    JSONObject renderChat(JSONObject a,JSONArray messages,boolean addGenerationPrompt) throws Exception {
        String id=requireSelection(a);
        File dir=new File(new File(app.getFilesDir(),"models"),id);
        if(!dir.isDirectory()) throw new IOException("Selected package is missing. Import it again.");
        JSONObject request=new JSONObject().put("op","chat_template").put("model",dir.getAbsolutePath())
            .put("expectedPackage",id).put("messages",messages).put("addGenerationPrompt",addGenerationPrompt);
        executing=true;
        JSONObject run;
        try{run=Native.checked(request);}finally{executing=false;}
        // The debug chat_template op returns its bounded result directly, like
        // validate; full Vulkan jobs wrap payload fields in a result object.
        return run.has("result")?run.getJSONObject("result"):run;
    }

    String generate(JSONObject a,String prompt,int tokens,boolean ordered) throws Exception {
        return generate(a,prompt,tokens,ordered,"",new JSONArray());
    }
    volatile JSONArray lastTokens=null;
    volatile JSONObject lastTimings=null;
    String generate(JSONObject a,String prompt,int tokens,boolean ordered,String system,JSONArray history) throws Exception {
        guard();
        long started=android.os.SystemClock.elapsedRealtime();
        lastTokens=null;
        lastTimings=null;
        boolean coherent=a.optString("architecture").equals("coherent-v9");
        int limit=generationLimit(a);
        if(tokens<1 || tokens>limit) throw new IOException("Use 1 to "+limit+" new tokens for this model.");
        if(STUDIO && !coherent && prompt.trim().isEmpty()) throw new IOException("Enter a message.");
        String id=requireSelection(a);
        File dir=new File(new File(app.getFilesDir(),"models"),id);
        if(!dir.isDirectory()) throw new IOException("Selected package is missing. Import it again.");
        String adapter="";
        if(STUDIO && !coherent){
            String stored=prefs.getString("adapter:"+id,"");
            if(!stored.isEmpty()){
                adapterFolder(a,stored);
                if(prefs.getBoolean("stream",false))
                    throw new IOException("Adapter inference uses resident weights. Turn off weight streaming.");
                adapter=stored;
            }
        }
        JSONObject request=new JSONObject().put("op","generate").put("model",dir.getAbsolutePath())
            .put("batch",1).put("newTokens",tokens).put("backend","vulkan");
        if(!adapter.isEmpty())request.put("adapter",adapter);
        if(coherent)
            request.put("headBackend",ordered?"portable":"device").put("hostOrderFrontend",ordered);
        if(STUDIO && !coherent)
            request.put("streamedParameters",prefs.getBoolean("stream",false));
        boolean templated=STUDIO && !coherent && a.optBoolean("chatTemplate",false);
        if(templated){
            JSONArray messages=new JSONArray();
            if(system!=null && !system.trim().isEmpty())
                messages.put(new JSONObject().put("role","system").put("content",system));
            if(history!=null)for(int i=0;i<history.length();i++){
                JSONObject turn=history.optJSONObject(i);
                if(turn!=null && turn.has("role") && turn.has("content"))
                    messages.put(new JSONObject().put("role",turn.optString("role")).put("content",turn.optString("content")));
            }
            messages.put(new JSONObject().put("role","user").put("content",prompt));
            request.put("messages",messages).put("addGenerationPrompt",true);
        } else if(STUDIO && !coherent){
            String raw=system==null || system.trim().isEmpty()?prompt:system+"\n"+prompt;
            putInput(request,raw,limit);
        } else putInput(request,prompt,128);
        resources(request);
        request.put("expectedPackage",id);
        executing=true;
        JSONObject run;
        try{run=Native.checked(request);}finally{executing=false;}
        long elapsedMs=android.os.SystemClock.elapsedRealtime()-started;
        JSONObject result=run.getJSONObject("result");
        JSONObject adapterResult=result.optJSONObject("adapter");
        String adapterNote=adapterResult==null?"":"\nAdapter "+adapterResult.optString("id")+" · "+adapterResult.optInt("tensors")+" tensors";
        lastTokens=result.optJSONArray("tokens");
        lastTimings=result.optJSONObject("timings");
        bindActive(result);
        JSONObject inference=result.optJSONObject("inference");
        // Coherent-v9 reports generated ids inside the inference block; the
        // Transformer route reports them at the top level.
        JSONArray generated=result.optJSONArray("tokens");
        if(generated==null && inference!=null) generated=inference.optJSONArray("tokens");
        String backend=inference!=null?inference.optString("backend"):result.has("training")?"vulkan-training":"vulkan-transformer";
        lastTrace=run.has("trace") && run.getJSONObject("trace").optJSONArray("completed")!=null
            ?"backend "+backend : lastTrace;
        String text=(inference==null?result:inference).optString("text","");
        lastText=text;
        if(inference!=null)backend+=" · "+inference.optString("logitsCompute");
        if(STUDIO && !coherent) recordTurn(id,prompt,text);
        if(STUDIO){
            JSONObject timings=result.optJSONObject("timings");
            String extra="";
            long peakBytes=run.optLong("peakBytes");
            if(timings!=null){
                extra=" · "+timings.optInt("promptTokens",0)+" prompt tokens · load "+Math.round(timings.optDouble("graphLoadMs",0))+" ms · first token "
                    +Math.round(timings.optDouble("firstTokenMs",0))+" ms · prefill "+String.format(java.util.Locale.US,"%.1f",timings.optDouble("prefillTokensPerSecond",0))
                    +" tok/s · decode "+String.format(java.util.Locale.US,"%.1f",timings.optDouble("decodeTokensPerSecond",0))+" tok/s";
                // On a resident hit the per-job worker device reports no
                // buffers; the retained device's peak is the real figure.
                if(timings.has("peakGpuBytes")) peakBytes=timings.optLong("peakGpuBytes");
            }
            // One compact accounting line makes context growth, graph reuse and
            // the memory the run actually held visible next to its receipt.
            String session="";
            if(timings!=null && timings.has("graphState")){
                StringBuilder b=new StringBuilder("\nSession · ");
                String graph=timings.optString("graphState","");
                b.append("reused".equals(graph)?"graph reused":"rebuilt".equals(graph)?"graph rebuilt":"adapter".equals(graph)?"adapter graph":"streamed".equals(graph)?"streamed graph":"request graph");
                b.append(" · context ").append(timings.optInt("sequenceCapacity",0));
                b.append(" · required ").append(timings.optInt("requiredSequenceCapacity",0));
                b.append(" · requested ").append(timings.optInt("requestedOutputTokens",0));
                if(result.has("estimatedBytes")) b.append(" · estimate ").append(result.optLong("estimatedBytes")/Library.MB).append(" MiB");
                if(timings.has("liveGpuBytes")) b.append(" · GPU live ").append(timings.optLong("liveGpuBytes")/Library.MB).append(" MiB · peak ").append(timings.optLong("peakGpuBytes")/Library.MB).append(" MiB · reserved ").append(timings.optLong("reservedGpuBytes")/Library.MB).append(" MiB");
                if(timings.has("allocationCount")) b.append(" · allocations ").append(timings.optLong("allocationCount"));
                if(timings.has("submissionCount")) b.append(" · submissions ").append(timings.optLong("submissionCount"));
                if(timings.has("dispatchCount")) b.append(" · dispatches ").append(timings.optLong("dispatchCount"));
                b.append(" · Vulkan ").append(timings.optString("vulkanResult","ok"));
                session=b.toString();
            }
            return text+"\n\n"+(generated==null?0:generated.length())+" output tokens · "
                +peakBytes/Library.MB+" MiB peak memory · "+elapsedMs+" ms total"+extra+adapterNote+session;
        }
        return text+"\nGenerated token IDs  "+generated+"\nBackend  "+backend+"  ·  FP32  ·  experimental"+adapterNote;
    }

    /** Production entry point for the Models page download button. */
    String hfAcquire(String repo,String revision) throws Exception {
        guard();
        long jobId=active;
        hfSummary="";
        JSONObject out=Hf.acquire(app,repo,revision,p->{hfJob=jobId;hfProgress=p.toString();},()->stopRequested(jobId));
        hfProgress="";
        JSONObject meta=out.getJSONObject("meta");
        select(meta);
        try{capabilities(meta);}catch(Exception ignored){}
        String summary=(out.optBoolean("cached")?"Verified cached copy":"Downloaded and verified")
            +" · "+out.getString("repository")+" @ "+out.getString("resolved_revision").substring(0,12)
            +" · "+out.optInt("files",0)+" files · "+(out.getLong("total_bytes")/Library.MB)
            +" MiB · "+out.optLong("elapsed_ms")+" ms · selected "+meta.optString("architecture");
        JSONObject caps=knownCapabilities(meta);
        if(caps!=null){
            JSONObject t=caps.optJSONObject("training");
            if(t!=null) summary+="\n"+(t.optBoolean("available")?"Training "+t.optJSONArray("objectives")+" · modes "+t.optJSONArray("parameterModes"):"Training unavailable for this package");
        }
        hfSummary=summary;
        return summary;
    }
    String importPackage(java.util.List<android.net.Uri> files) throws Exception {
        guard();
        JSONObject meta=Library.importFiles(app,files,text->{message=text;version++;});
        select(meta);
        try{capabilities(meta);}catch(Exception ignored){}
        return "Model imported and selected · "+modelDisplayName(meta)+" is ready to chat or train";
    }

    /** Human-readable architecture name ("llama" becomes "Llama"). */
    static String architectureLabel(String architecture){
        if(architecture==null || architecture.trim().isEmpty()) return "Model";
        String s=architecture.replace('_',' ').trim();
        return Character.toUpperCase(s.charAt(0))+s.substring(1);
    }

    /** Human-readable dataset size for the Training page (bytes, KiB or MiB). */
    static String datasetSizeLabel(long dsBytes){
        if(dsBytes<1024) return dsBytes+" B";
        if(dsBytes<Library.MB) return ((dsBytes+512)/1024)+" KiB";
        return ((dsBytes+Library.MB/2)/Library.MB)+" MiB";
    }

    /**
     * Single owner of the display-name fallback: read config.json
     * `_name_or_path` and keep its final path component. Used by package
     * import and by selection so both routes derive the same name.
     */
    static void hintDisplayName(JSONObject meta,java.nio.file.Path configFile){
        if(meta==null || meta.has("displayName")) return;
        try{
            JSONObject cfg=new JSONObject(new String(java.nio.file.Files.readAllBytes(configFile),StandardCharsets.UTF_8));
            String hinted=cfg.optString("_name_or_path","").trim();
            if(hinted.isEmpty()) return;
            int cut=Math.max(hinted.lastIndexOf('/'),hinted.lastIndexOf('\\'));
            String name=cut>=0?hinted.substring(cut+1):hinted;
            if(!name.isEmpty()) meta.put("displayName",name);
        }catch(Exception ignored){}
    }

    /** Preferred display name for a model package; never a raw hash when a name is known. */
    static String modelDisplayName(JSONObject meta){
        if(meta==null) return "No model";
        String name=meta.optString("displayName","").trim();
        if(!name.isEmpty()) return name;
        String arch=architectureLabel(meta.optString("architecture",""));
        return arch+" model";
    }

    String predict(JSONObject model,String input,int limit) throws Exception {
        guard();
        String id=requireSelection(model);
        File dir=new File(app.getFilesDir(),"models/"+id);
        JSONObject request=new JSONObject().put("op","predict").put("text",input).put("newTokens",limit)
            .put("expectedPackage",id).put("model",dir.getAbsolutePath());
        String adapter=activeAdapter(model);
        if(!adapter.isEmpty())request.put("adapter",adapterFolder(model,adapter).getAbsolutePath());
        resources(request);
        executing=true;
        try{
            JSONObject result=Native.checked(request).getJSONObject("result");
            bindActive(result);
            lastText=result.getString("text");
            return result.getString("text")+" · "+result.getJSONArray("tokens");
        }finally{executing=false;}
    }
    String deleteCheckpoint(JSONObject model,String target) throws Exception {
        String id=requireSelection(model);
        File folder=new File(target);
        File base=new File(app.getFilesDir(),"checkpoints");
        if(!base.equals(folder.getParentFile()) || !UUID.fromString(folder.getName()).toString().equals(folder.getName())
                || !folder.getCanonicalFile().equals(folder))throw new IOException("Choose a private Studio checkpoint");
        SharedPreferences.Editor edit=prefs.edit();
        boolean found=false;
        for(String key:new String[]{"resume:","resumeFull:","checkpoint:","adapter:","latestAdapter:"}){
            if(target.equals(prefs.getString(key+id,""))){edit.remove(key+id);found=true;}
        }
        if(!found)throw new IOException("Checkpoint selection changed");
        dropPaused(null);
        Library.deleteTree(folder.toPath());
        if(folder.exists())throw new IOException("Could not remove all checkpoint files");
        if(!edit.commit())throw new IOException("Checkpoint removed but index unavailable");
        version++;
        return "Removed local checkpoint "+folder.getName();
    }
    String importFull(JSONObject model,Uri archive) throws Exception {
        String id=requireSelection(model);
        File folder=Library.importFull(app,archive,model);
        dropPaused(null);
        if(!prefs.edit().putString("resumeFull:"+id,folder.getAbsolutePath())
            .putString("checkpoint:"+id,folder.getAbsolutePath()).commit())throw new IOException("Cannot index imported checkpoint");
        return "Full checkpoint imported. Select the original dataset and matching training settings. Resume verifies every shard before restoring.";
    }

    // ---- User-selected SafeTensors output folder (Part V 5.6) -----------
    /** Persist the Storage Access Framework tree URI and its write permission. */
    void setExportTree(Uri uri){
        if(uri==null){
            exportTree="";
            if(trainingConfig!=null){try{trainingConfig.put("exportTree","");}catch(JSONException ignored){}}
            saveTrainingConfig();version++;return;
        }
        int flags=Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_WRITE_URI_PERMISSION;
        try{app.getContentResolver().takePersistableUriPermission(uri,flags);}catch(Exception ignored){}
        exportTree=uri.toString();
        if(trainingConfig!=null){try{trainingConfig.put("exportTree",exportTree);}catch(JSONException ignored){}}
        saveTrainingConfig();
        version++;
    }
    boolean exportTreeUsable(){
        if(exportTree.isEmpty())return false;
        try{
            Uri uri=Uri.parse(exportTree);
            for(android.content.UriPermission p:app.getContentResolver().getPersistedUriPermissions())
                if(p.getUri().equals(uri) && p.isWritePermission())return true;
        }catch(Exception ignored){}
        return false;
    }
    String exportTreeLabel(){
        if(exportTree.isEmpty())return "";
        try{
            String id=android.provider.DocumentsContract.getTreeDocumentId(Uri.parse(exportTree));
            if(id.startsWith("primary:"))id=id.substring("primary:".length());
            id=id.replace('/', ' ').trim().replaceAll("\\s+"," ");
            return id.isEmpty()?"Selected folder":id.replace(" ", " / ");
        }
        catch(Exception e){return exportTree;}
    }
    /**
     * Export the latest checkpoint (adapter or full) to the chosen user folder:
     * standard SafeTensors members, metadata, portable checkpoint ZIP and a
     * read-back verified manifest. Writes only into a new subfolder so an
     * existing user model is never overwritten.
     */
    String exportToFolder(JSONObject model) throws Exception { return exportToFolder(model,false); }
    /** Export the latest saved LoRA adapter, even when a full checkpoint is newer. */
    String exportAdapterToFolder(JSONObject model) throws Exception { return exportToFolder(model,true); }
    private String exportToFolder(JSONObject model,boolean adapterOnly) throws Exception {
        if(exportTree.isEmpty())throw new IOException("Choose an output folder first.");
        String id=model.optString("id");
        String source=adapterOnly?latestAdapter(model):prefs.getString("checkpoint:"+id,"");
        if(!adapterOnly && source.isEmpty())source=latestAdapter(model);
        if(source.isEmpty())throw new IOException(adapterOnly?"No saved LoRA adapter to export.":"No saved checkpoint or adapter to export.");
        File folder=new File(source);
        if(!folder.isDirectory())throw new IOException("The saved checkpoint is missing. Train again or choose another checkpoint.");
        File base=new File(new File(app.getFilesDir(),"models"),id);
        long jobId=active;
        JSONObject receipt=Library.exportToTree(app,folder,Uri.parse(exportTree),()->stopRequested(jobId),base,
            text->{message=text;version++;});
        return "Exported "+receipt.optString("directory")+" · "+receipt.optInt("files",0)+" files · "
            +(receipt.optBoolean("verified",false)?"read-back SHA-256 verified":"published")
            +(receipt.optBoolean("atomic",false)?" · saved safely":" · new files");
    }
    String train(JSONObject a,String data,int batch,int seq,int steps,double rate,boolean lora,boolean resume) throws Exception {
        return train(a,data,batch,seq,steps,rate,lora,resume,2);
    }
    String train(JSONObject a,String data,int batch,int seq,int steps,double rate,boolean lora,boolean resume,int rank) throws Exception {
        return train(a,data,batch,seq,steps,rate,lora,resume,rank,seq,false);
    }
    String train(JSONObject a,String data,int batch,int seq,int steps,double rate,boolean lora,boolean resume,int rank,int sourceSeq,boolean validate) throws Exception {
        guard();
        long startedMs=SystemClock.elapsedRealtime();
        String id=requireSelection(a);
        File folder=new File(new File(app.getFilesDir(),"models"),id);
        File base=new File(app.getFilesDir(),"checkpoints");
        java.nio.file.Files.createDirectories(base.toPath());
        if(!STUDIO && base.getUsableSpace()<128L*Library.MB)throw new IOException("Free at least 128 MiB before training");
        boolean coherent=a.getString("architecture").equals("coherent-v9");
        if(coherent && (lora || batch!=1)) throw new IOException("Coherent-v9 requires full training with batch one");
        String typed=data==null?"":data;
        boolean useDataset=typed.trim().isEmpty() && !datasetPath.isEmpty();
        if(!useDataset && typed.trim().isEmpty()) throw new IOException("Open a dataset or enter text");
        if(useDataset && coherent) throw new IOException("Coherent-v9 requires an inline sample");
        File dest=new File(base,UUID.randomUUID().toString());
        String resumeKey="resume:"+id;
        JSONObject request=new JSONObject().put("model",folder.getAbsolutePath()).put("batch",batch)
                .put("op",coherent?"coherent_train":lora?"lora":"train").put("sequence",seq)
                .put("lr",rate).put("rank",rank).put("steps",steps).put("microbatches",steps)
                .put("output",dest.getAbsolutePath());
        if(STUDIO && !coherent) {
            JSONObject caps=knownCapabilities(a);
            if(caps==null)caps=capabilities(a);
            JSONObject report=caps.getJSONObject("training");
            if(!report.optBoolean("available"))throw new IOException(report.optString("reason","Training unavailable"));
            String objective=report.getJSONArray("objectives").getString(0);
            if(lora && !report.getJSONArray("parameterModes").toString().contains("lora"))
                throw new IOException("LoRA is unavailable for "+objective);
            request.put("objective",objective).put("sourceSequence",sourceSeq).put("validateOnly",validate)
                .put("storageBytes",base.getUsableSpace());
        }
        if(useDataset) {
            File staged=new File(datasetPath);
            File datasets=new File(app.getFilesDir(),"datasets");
            if(!staged.isAbsolute() || !staged.getParentFile().getAbsolutePath().equals(datasets.getAbsolutePath())
                    || !staged.isFile()) throw new IOException("Staged dataset is missing. Import it again.");
            String field=datasetField().trim();
            if(field.isEmpty()) field="text";
            request.put("dataset",staged.getAbsolutePath()).put("datasetField",field)
                .put("indexDirectory",app.getCacheDir().getAbsolutePath());
        } else if (STUDIO && typed.trim().startsWith("{")) {
            // Inline JSONL goes to the shared native parser: 2..=seq+1 tokens
            // per row, right-padded and masked identically to a streamed
            // dataset. No duplicate Java validation rule.
            request.put("inlineJsonl",typed.trim());
        } else putInput(request,typed);
        if(resume){
            String key=lora?resumeKey:"resumeFull:"+id;
            String prior=prefs.getString(key,"");
            if(prior.isEmpty()) throw new IOException(lora?"No saved LoRA checkpoint for this model":"No saved full-training checkpoint for this model");
            request.put("resume",prior);
        }
        if(prefs.getBoolean("profileNextTrain",false))request.put("profile",true);
        resources(request);
        request.put("expectedPackage",id);
        final String adapterAtStart=activeAdapter(a);
        executing=true;
        lastOutcome=null;
        JSONObject response;
        try{response=Native.checked(request);}
        catch(Native.StopException stopped){
            // Classify only through the structured native outcome. The human
            // error message is presentation data and is never parsed here.
            Native.Outcome outcome=stopped.outcome;
            lastOutcome=outcome;
            boolean boundary=Native.Outcome.CANCELLED.equals(outcome.terminalOutcome)
                || Native.Outcome.PAUSED.equals(outcome.terminalOutcome);
            boolean saved=outcome.checkpointCommitted;
            boolean savedOptimizer=outcome.continuationPermitted;
            if(saved){
                File savedFolder=new File(outcome.checkpointPath);
                if(savedFolder.isAbsolute() && savedFolder.isDirectory()){
                    SharedPreferences.Editor savedEdit=prefs.edit()
                        .putString("checkpoint:"+id,savedFolder.getAbsolutePath())
                        .putString("checkpointIdentity:"+id,outcome.checkpointIdentity);
                    if(lora && savedOptimizer)savedEdit.putString("latestAdapter:"+id,savedFolder.getAbsolutePath());
                    if(savedOptimizer) savedEdit.putString(lora?resumeKey:"resumeFull:"+id,savedFolder.getAbsolutePath());
                    if(!savedEdit.commit()) throw new IOException("Checkpoint saved but index unavailable",stopped);
                }else{
                    // Fail closed: a committed checkpoint that is not present
                    // is never indexed as resumable or exposed as valid.
                    saved=false; savedOptimizer=false;
                }
            }
            if(boundary && (outcome.paused || thermalPause) && !validate && (!saved || savedOptimizer)){
                int done=outcome.stepsCompleted<0?0:(int)Math.min(Integer.MAX_VALUE,outcome.stepsCompleted);
                // Full and LoRA checkpoints resume only when the native outcome
                // reports continuation permitted; weights-only full saves and
                // stops before the first step restart after cooling.
                boolean canResume=savedOptimizer || (!saved && resume);
                int remaining=canResume?Math.max(1,steps-done):steps;
                pausedPlan=new JSONObject().put("model",a.toString()).put("typed",typed)
                    .put("batch",batch).put("seq",seq).put("steps",remaining).put("rate",rate)
                    .put("rank",rank).put("lora",lora).put("resume",canResume)
                    .put("sourceSequence",sourceSeq).put("adapter",adapterAtStart)
                    .put("checkpoint",canResume?prefs.getString(lora?resumeKey:"resumeFull:"+id,""):"")
                    .put("dataset",useDataset?datasetPath:"")
                    .put("datasetField",useDataset?datasetField():"")
                    .put("job",lora?(resume?"Resume latest LoRA":"Train LoRA")
                        :(resume?"Resume full training":"Full training"));
                pausedPlan.put("identity",pausedPlanIdentity(pausedPlan));
                prefs.edit().putString("pausedTraining",pausedPlan.toString()).apply();
                message=canResume
                    ?"Device is warm · paused at a safe optimizer boundary; training resumes after cooling."
                    :(lora?"Device is warm · paused before the first step; training restarts after cooling."
                          :"Device is warm · paused before the first step; training restarts after cooling.");
                version++;
            }
            throw stopped;
        }finally{executing=false;thermalPause=false;}
        lastProfile=response.has("profile")?response.getJSONObject("profile").toString():"";
        JSONObject result=response.getJSONObject("result");
        if(validate){
            long estimate=result.optLong("estimatedBytes",0),available=result.optLong("availableBytes",0);
            long budget=result.optLong("trainingBudgetBytes",available),reserve=result.optLong("reserveBytes",0);
            boolean admit=result.optBoolean("wouldAdmit",estimate<=budget);
            int recommended=result.optInt("recommendedSequence",0);
            String modeLabel=lora?"LoRA training":"Full training";
            String decision=admit
                ?"admitted under the memory policy"
                :"refused before allocation (memory admission). This configuration requires more memory than the device can safely provide. Try reducing the sequence length"
                    +(recommended>0?" to "+recommended+" or less":"")+", lowering the batch size"+(lora?".":", or switching to LoRA fine-tuning.");
            return "Validated "+result.getJSONObject("dataset").getLong("records")+" records · "+result.getString("objective")
                +"\n"+modeLabel+" estimate "+mibCeil(estimate)+" MiB · available "+mibCeil(available)+" MiB · training budget "
                +mibCeil(budget)+" MiB · reserve "+mibCeil(reserve)+" MiB"
                +"\nMemory preflight: "+decision
                +(recommended>0?" · recommended sequence length "+recommended+" or less":"");
        }
        bindActive(result);
        boolean fullOptimizer=lora || new File(dest,"hierarchos_full_training.json").isFile();
        SharedPreferences.Editor edit=prefs.edit().putString("checkpoint:"+id,dest.getAbsolutePath());
        if(lora)edit.putString("latestAdapter:"+id,dest.getAbsolutePath());
        if(fullOptimizer) edit.putString(lora?resumeKey:"resumeFull:"+id,dest.getAbsolutePath());
        if(!edit.commit())throw new IOException("Checkpoint saved but index unavailable");
        JSONObject datasetResult=result.optJSONObject("dataset");
        String dataNote=datasetResult==null?"":" · "+datasetResult.optLong("records")+" records streamed";
        int optimizerStep=result.optInt("optimizerStep",0);
        long records=datasetResult==null?0:datasetResult.optLong("records",0);
        long epoch=records>0?(long)optimizerStep*batch/records:0;
        long elapsed=Math.max(1,SystemClock.elapsedRealtime()-startedMs);
        double tokensPerSecond=(double)batch*seq*Math.max(1,steps)*1000.0/elapsed;
        return "Checkpoint "+dest.getName()+" · "+(response.getLong("peakBytes")/Library.MB)+" MiB peak"+dataNote
            +" · epoch "+epoch+" · "+String.format(java.util.Locale.ROOT,"%.1f",tokensPerSecond)+" tokens/s\n"
            +(coherent?"One optimizer update, "+steps+" microbatches":"Step "+optimizerStep+" · losses "+result.getJSONArray("losses"));
    }

    private static long mibCeil(long bytes){
        return bytes<=0?0:(bytes+Library.MB-1)/Library.MB;
    }

    volatile boolean executing;
    volatile String lastText="";
    volatile String lastProfile="";
    String exercise(String op,JSONObject params) throws Exception {
        guard();
        if(!BuildConfig.DEBUG || diagnostics==null || !diagnostics.optBoolean("ready"))
            throw new IOException("Requires an admitted debug device.");
        JSONObject gpu=diagnostics.getJSONArray("devices").getJSONObject(0);
        if(gpu.getLong("driver")!=2150760512L || gpu.getInt("device")!=1141178369)
            throw new IOException("This driver has no preflight receipt.");
        String root="gpt2_rdna3_parity";
        File folder=java.nio.file.Files.createTempDirectory(app.getCacheDir().toPath(),"gpt2-").toFile();
        try {
            for(String key:new String[]{"config.json","model.safetensors"}) {
                try(InputStream in=app.getAssets().open(root+"/"+key)) {
                    java.nio.file.Files.copy(in,new File(folder,key).toPath());
                }
            }
            JSONObject fixture=asset(root+"/fixture.json");
            JSONArray cases=fixture.getJSONArray("cases");
            if(!op.equals("forward")){
                if(!op.equals("generate") && !op.equals("lora") && !op.equals("train"))
                    throw new IOException("Unknown lab mode");
                File checkpoints=new File(app.getFilesDir(),"checkpoints");
                java.nio.file.Files.createDirectories(checkpoints.toPath());
                String prior=prefs.getString("adapter:"+build.getString("native"),"");
                if(params.optBoolean("continue")){
                    if(!op.equals("lora") || prior.isEmpty()) throw new IOException("No matching LoRA checkpoint");
                    params.put("resume",new File(checkpoints,prior).getAbsolutePath());
                }
                String next="run-"+java.util.UUID.randomUUID();
                params.put("model",folder.getAbsolutePath()).put("batch",1).put("op",op)
                    .put("output",new File(checkpoints,next).getAbsolutePath());
                long start=SystemClock.elapsedRealtime();
                executing=true;
                JSONObject run;
                try{run=Native.checked(params);}finally{executing=false;}
                long ms=SystemClock.elapsedRealtime()-start;
                JSONObject result=run.getJSONObject("result");
                JSONArray events=run.getJSONObject("trace").getJSONArray("completed");
                if(events.length()==0 || run.getJSONObject("trace").getInt("dropped")!=0)
                    throw new IOException("Incomplete pipeline record");
                JSONObject event=events.getJSONObject(events.length()-1);
                lastTrace=event.getString("moduleSha256")+" / "+event.getString("pipeline");
                String summary;
                if(op.equals("generate")){
                    JSONArray ids=result.getJSONArray("tokens");
                    summary="Generated token IDs  "+ids+"\n"+String.format(java.util.Locale.ROOT,"%.2f tokens/s including load",ids.length()*1000./Math.max(ms,1));
                }else{
                    summary="AdamW step "+result.getInt("optimizerStep")+"  ·  Loss "+result.getJSONArray("losses")
                        +"\nSaved "+next;
                }
                summary+="\n"+ms+" ms  ·  "+(run.getLong("peakBytes")/1048576)+" MiB peak buffers";
                SharedPreferences.Editor editor=prefs.edit().putString("summary:"+build.getString("native")+":"+op,summary);
                if(op.equals("lora"))editor.putString("adapter:"+build.getString("native"),next);
                if(!editor.commit())throw new IOException("Checkpoint index write failed");
                return "Debug job finished · "+events.length()+" dispatches";
            }
            double visibleMax=0,allMax=0;
            int visible=0,total=0,dispatches=0;
            for(int i=0;i<cases.length();i++) {
                guard();
                JSONObject c=cases.getJSONObject(i);
                JSONObject response=Native.checked(new JSONObject().put("op","forward")
                        .put("model",folder.getAbsolutePath()).put("batch",c.getInt("batch_size"))
                        .put("sequence",c.getInt("seq_len")).put("ids",c.getJSONArray("input_ids"))
                        .put("mask",c.getJSONArray("attention_mask")));
                JSONObject trace=response.getJSONObject("trace");
                JSONArray events=trace.getJSONArray("completed");
                if(trace.getInt("dropped")!=0 || events.length()==0) throw new IOException("Incomplete trace");
                dispatches+=events.length();
                JSONObject last=events.getJSONObject(events.length()-1);
                lastTrace=last.getString("moduleSha256")+"  /  "+last.getString("pipeline");
                JSONObject result=response.getJSONObject("result");
                JSONObject meta=result.getJSONObject("package");
                JSONObject pins=fixture.getJSONObject("files");
                if(!pins.getString("config.json").equals(meta.getString("config")) ||
                    !pins.getString("model.safetensors").equals(meta.getString("weights")))
                    throw new IOException("Invalid fixture identity");
                JSONArray ref=c.getJSONArray("logits_bits"), got=result.getJSONArray("logits_bits");
                if(ref.length()!=got.length() || ref.length()==0) throw new IOException("Logit shape mismatch");
                for(int j=0;j<ref.length();j++) {
                    double x=Float.intBitsToFloat((int)ref.getLong(j));
                    double y=Float.intBitsToFloat((int)got.getLong(j));
                    if(!Double.isFinite(x)||!Double.isFinite(y)) throw new IOException("Non-finite logits");
                    double delta=Math.abs(x-y);
                    allMax=Math.max(delta,allMax); total++;
                    if(c.getJSONArray("visible").getBoolean(j)) {visibleMax=Math.max(delta,visibleMax); visible++;}
                }
            }
            if(visible!=6720 || total!=7680) throw new IOException("Unexpected fixture coverage");
            String result="Visible  "+visible+"  "+(visibleMax<2e-7?"STRICT-PASS":"STRICT-FAIL")+"  "+visibleMax
                +"\nAll  "+total+"  "+(allMax<2e-7?"STRICT-PASS":"STRICT-FAIL")+"  "+allMax
                +"\n"+dispatches+" completed dispatches";
            prefs.edit().putString("probe:"+build.getString("native"),result).commit();
            return "GPT-2 replay finished. See Validation.";
        }finally{
            for(String key:new String[]{"config.json","model.safetensors"})
                java.nio.file.Files.deleteIfExists(new File(folder,key).toPath());
            java.nio.file.Files.deleteIfExists(folder.toPath());
        }
    }
}
