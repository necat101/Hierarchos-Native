package dev.hierarchos.unified;

import android.app.ActivityManager;
import android.app.Instrumentation;
import android.content.*;
import android.graphics.*;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.widget.Button;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.function.BooleanSupplier;
import org.json.*;

/** Development only. Exercises the same picker result, controls, worker and JNI as Studio. */
public final class StudioCheck extends Instrumentation {
    MainActivity activity;
    RuntimeState s;
    Bundle report=new Bundle();
    boolean scaled, practical, trainOnly, probe, lxviii;
    String lxix="";
    String lxxii="";
    String lxxiii="";
    String lxxiv="";
    String lxxx="";
    String diagnosticAttentionRoute="";
    String diagnosticProjectionRoute="";
    int probeSeq=36, probeRank=4;
    long jobTimeout=120000;
    long coolWaitMs=0;
    void waitCool(){
        PowerManager pm=getTargetContext().getSystemService(PowerManager.class);
        long start=SystemClock.elapsedRealtime();
        while(pm.getCurrentThermalStatus()>=PowerManager.THERMAL_STATUS_MODERATE){
            if(SystemClock.elapsedRealtime()-start>180000)throw new AssertionError("Device did not cool");
            SystemClock.sleep(1000);
        }
        coolWaitMs+=SystemClock.elapsedRealtime()-start;
    }
    void coolDeep(){
        PowerManager pm=getTargetContext().getSystemService(PowerManager.class);
        long start=SystemClock.elapsedRealtime(), cool=0;
        while(true){
            if(pm.getCurrentThermalStatus()<=PowerManager.THERMAL_STATUS_LIGHT){
                if(cool==0)cool=SystemClock.elapsedRealtime();
                if(SystemClock.elapsedRealtime()-cool>=20000)return;
            } else cool=0;
            if(SystemClock.elapsedRealtime()-start>300000)throw new AssertionError("Device did not cool to LIGHT");
            SystemClock.sleep(500);
        }
    }
    private void waitProgress(long id,String needle,long timeoutMs,String label){
        long start=SystemClock.elapsedRealtime();
        String last="";
        while(SystemClock.elapsedRealtime()-start<timeoutMs){
            if(s.active!=id || !s.busy())
                throw new AssertionError(label+" job #"+id+" ended before progress "+needle+": "+s.completed);
            last=s.progressFor(id);
            if(last.contains(needle))return;
            SystemClock.sleep(5);
        }
        throw new AssertionError(label+" timeout waiting for "+needle+" on #"+id+"; last="+last);
    }
    @Override public void onCreate(Bundle args){
        super.onCreate(args);
        scaled="true".equals(args.getString("scaled"));
        practical="true".equals(args.getString("practical"));
        trainOnly="true".equals(args.getString("trainonly"));
        probe="true".equals(args.getString("trainprobe"));
        lxviii="true".equals(args.getString("lxviii"));
        lxix=args.getString("lxix","");
        lxxii=args.getString("lxxii","");
        lxxiii=args.getString("lxxiii","");
        lxxiv=args.getString("lxxiv","");
        lxxx=args.getString("lxxx","");
        if(args.containsKey("coalesce") && !args.getString("coalesce","").isEmpty())
            throw new IllegalArgumentException("coalesce extra is retired; phase coalescing default is 0");
        String attentionRoute=args.getString("attention_route","");
        if(!attentionRoute.isEmpty()){
            if(!attentionRoute.equals("automatic") && !attentionRoute.equals("generic")
                && !attentionRoute.equals("rowpacked"))
                throw new IllegalArgumentException("Unknown attention_route extra " + attentionRoute);
            diagnosticAttentionRoute=attentionRoute;
        }
        String projectionRoute=args.getString("projection_route","");
        if(!projectionRoute.isEmpty()){
            if(!projectionRoute.equals("automatic") && !projectionRoute.equals("generic")
                && !projectionRoute.equals("blocked32"))
                throw new IllegalArgumentException("Unknown projection_route extra " + projectionRoute);
            diagnosticProjectionRoute=projectionRoute;
        }
        if(args.containsKey("seq"))probeSeq=Integer.parseInt(args.getString("seq"));
        if(args.containsKey("rank"))probeRank=Integer.parseInt(args.getString("rank"));
        jobTimeout=practical||trainOnly||probe||lxviii||!lxxii.isEmpty()||!lxxiv.isEmpty()||!lxxx.isEmpty()?900000:120000;
        start();
    }
    void require(boolean ok,String what){if(!ok)throw new AssertionError(what);}
    void applyDiagnosticAttentionRoute() throws Exception{
        if(diagnosticAttentionRoute.isEmpty())return;
        String expected=switch(diagnosticAttentionRoute){
            case "generic" -> "generic_reference";
            case "rowpacked" -> "experimental_rowpacked";
            default -> "automatic";
        };
        JSONObject applied=Native.checked(new JSONObject()
            .put("op","diagnostic_attention_forward_policy").put("route",diagnosticAttentionRoute));
        require(expected.equals(applied.optString("diagnosticAttentionForwardPolicy","")),
            "Attention-forward diagnostic route not applied: " + applied);
    }
    void resetDiagnosticAttentionRoute() throws Exception{
        JSONObject applied=Native.checked(new JSONObject()
            .put("op","diagnostic_attention_forward_policy").put("route","automatic"));
        require("automatic".equals(applied.optString("diagnosticAttentionForwardPolicy","")),
            "Attention-forward diagnostic route not reset: " + applied);
    }
    void applyDiagnosticProjectionRoute() throws Exception{
        if(diagnosticProjectionRoute.isEmpty())return;
        String expected=switch(diagnosticProjectionRoute){
            case "generic" -> "generic_reference";
            case "blocked32" -> "experimental_blocked32x32";
            default -> "automatic";
        };
        JSONObject applied=Native.checked(new JSONObject()
            .put("op","diagnostic_projection_forward_policy").put("route",diagnosticProjectionRoute));
        require(expected.equals(applied.optString("diagnosticProjectionForwardPolicy","")),
            "Projection-forward diagnostic route not applied: " + applied);
    }
    void resetDiagnosticProjectionRoute() throws Exception{
        JSONObject applied=Native.checked(new JSONObject()
            .put("op","diagnostic_projection_forward_policy").put("route","automatic"));
        require("automatic".equals(applied.optString("diagnosticProjectionForwardPolicy","")),
            "Projection-forward diagnostic route not reset: " + applied);
    }
    void waitFor(BooleanSupplier ok){
        long start=SystemClock.elapsedRealtime();
        while(!ok.getAsBoolean()){
            if(SystemClock.elapsedRealtime()-start>jobTimeout)throw new AssertionError("Timeout: "+s.message);
            SystemClock.sleep(5);
        }
    }
    Button button(View v,String label){
        if(v instanceof Button b && label.contentEquals(b.getText()))return b;
        if(v instanceof ViewGroup g)for(int i=0;i<g.getChildCount();i++){
            Button match=button(g.getChildAt(i),label);if(match!=null)return match;
        }
        return null;
    }
    private void act(int tab,String label,String count){
        runOnMainSync(()->{
            activity.form.put("Message","Once upon");
            activity.form.put("New tokens",count);
            activity.form.put("Steps",count);
            activity.form.put("Sample text (optional)","{\"text\":\"Once upon a time little\"}");
            activity.show(tab);
            Button b=button(activity.body,label);
            require(b!=null && b.isEnabled() && b.performClick(),label+" unavailable");
        });
    }
    void complete(String key){
        waitCool();
        long start=SystemClock.elapsedRealtime();
        // A thermally paused training job is resumed automatically after the
        // device stays cool; wait through that pause/resume cycle.
        while(s.busy() || s.pausedPlan!=null){
            if(SystemClock.elapsedRealtime()-start>jobTimeout*2)
                throw new AssertionError("Timeout waiting for "+key+": "+s.message);
            SystemClock.sleep(20);
        }
        report.putString(key,s.completed);
        require(s.message.contains("completed"),s.message);
    }
    void pick(String folder){pick(folder,false);}
    void pick(String folder,boolean withTemplate){
        String[] files=withTemplate
            ?new String[]{"tokenizer_config.json","config.json","model.safetensors","tokenizer.json"}
            :new String[]{"config.json","model.safetensors","tokenizer.json"};
        ClipData clip=null;
        for(String file:files){
            Uri uri=Uri.parse("content://"+getTargetContext().getPackageName()+".samples/"+folder+"/"+file);
            if(clip==null)clip=ClipData.newRawUri("model",uri);
            else clip.addItem(new ClipData.Item(uri));
        }
        Intent data=new Intent();data.setClipData(clip);
        runOnMainSync(()->activity.onActivityResult(41,-1,data));
        complete("import"+folder);
    }
    void capture(String filename){
        SystemClock.sleep(450);
        runOnMainSync(()->{
            View decor=activity.getWindow().getDecorView();
            Bitmap b=Bitmap.createBitmap(decor.getWidth(),decor.getHeight(),Bitmap.Config.ARGB_8888);
            decor.draw(new Canvas(b));
            try(FileOutputStream out=new FileOutputStream(new File(activity.getCacheDir(),filename))){
                b.compress(Bitmap.CompressFormat.PNG,100,out);
            }catch(Exception e){throw new RuntimeException(e);}finally{b.recycle();}
        });
    }
    private JSONArray msgs(String system,JSONArray history,String user) throws Exception {
        JSONArray m=new JSONArray();
        if(system!=null && !system.trim().isEmpty())
            m.put(new JSONObject().put("role","system").put("content",system));
        if(history!=null)for(int i=0;i<history.length();i++){
            JSONObject turn=history.getJSONObject(i);
            m.put(new JSONObject().put("role",turn.getString("role")).put("content",turn.getString("content")));
        }
        if(user!=null)m.put(new JSONObject().put("role","user").put("content",user));
        return m;
    }
    private JSONObject readVectors() throws Exception {
        File file=new File(getTargetContext().getCacheDir(),"samples/000000000006/sample.txt");
        require(file.isFile(),"Missing staged chat reference vectors");
        return new JSONObject(new String(java.nio.file.Files.readAllBytes(file.toPath()),StandardCharsets.UTF_8));
    }
    private void genUI(String prompt,String count,String system){
        waitCool();
        runOnMainSync(()->{
            activity.form.put("Message",prompt);
            activity.form.put("New tokens",count);
            if(system==null)activity.form.remove("System message (optional)");
            else activity.form.put("System message (optional)",system);
            activity.show(2);
            Button b=button(activity.body,"Generate");
            require(b!=null && b.isEnabled() && b.performClick(),"Generate unavailable");
        });
    }
    private void trainUI(String jsonl,int seq,int steps,int rank,double rate,String label){
        waitCool();
        runOnMainSync(()->{
            activity.form.put("Sample text (optional)",jsonl);
            activity.form.put("Batch size","1");
            activity.form.put("Sequence length",String.valueOf(seq));
            activity.form.put("Steps",String.valueOf(steps));
            activity.form.put("Learning rate",String.valueOf(rate));
            activity.form.put("LoRA rank",String.valueOf(rank));
            activity.show(3);
            Button b=button(activity.body,label);
            require(b!=null && b.isEnabled() && b.performClick(),label+" unavailable");
        });
    }
    private String measure(String name,JSONObject a,String prompt,int tokens,String system,JSONArray history) throws Exception {
        waitCool();
        String out=s.generate(a,prompt,tokens,false,system,history);
        report.putString("gen_"+name,out);
        JSONObject t=s.lastTimings;
        if(t!=null){
            report.putInt("promptTokens_"+name,t.optInt("promptTokens",-1));
            report.putInt("generatedTokens_"+name,t.optInt("generatedTokens",-1));
            report.putInt("sequenceCapacity_"+name,t.optInt("sequenceCapacity",-1));
            report.putDouble("firstTokenMs_"+name,t.optDouble("firstTokenMs",-1));
            report.putDouble("graphLoadMs_"+name,t.optDouble("graphLoadMs",-1));
            report.putDouble("generationMs_"+name,t.optDouble("generationMs",-1));
            report.putDouble("decodeMs_"+name,t.optDouble("decodeMs",-1));
            report.putDouble("prefillTokPerSec_"+name,t.optDouble("prefillTokensPerSecond",-1));
            report.putDouble("decodeTokPerSec_"+name,t.optDouble("decodeTokensPerSecond",-1));
            report.putBoolean("streamed_"+name,t.optBoolean("streamedParameters",false));
        }
        report.putString("tokens_"+name,s.lastTokens==null?"[]":s.lastTokens.toString());
        return out;
    }
    private void datasetTrainUI(int seq,int steps,int rank,double rate,String label){
        s.setDatasetField("input_ids");
        waitCool();
        runOnMainSync(()->{
            activity.form.put("Sample text (optional)","");
            activity.form.put("JSONL field","input_ids");
            activity.form.put("Batch size","1");
            activity.form.put("Sequence length",String.valueOf(seq));
            activity.form.put("Steps",String.valueOf(steps));
            activity.form.put("Learning rate",String.valueOf(rate));
            activity.form.put("LoRA rank",String.valueOf(rank));
            activity.show(3);
            Button b=button(activity.body,label);
            require(b!=null && b.isEnabled() && b.performClick(),label+" unavailable");
        });
    }
    private JSONObject forwardWith(File dir,String id,JSONArray ids,String adapter) throws Exception {
        ActivityManager.MemoryInfo mi=s.memory();
        JSONArray mask=new JSONArray();
        for(int i=0;i<ids.length();i++)mask.put(1);
        JSONObject request=new JSONObject().put("op","forward").put("model",dir.getAbsolutePath())
            .put("batch",1).put("sequence",ids.length()).put("ids",ids).put("mask",mask)
            .put("expectedPackage",id).put("availableBytes",Math.max(0,mi.availMem-mi.threshold));
        if(adapter!=null)request.put("adapter",adapter);
        return Native.checked(request);
    }
    private void lxixRun() throws Exception {
        waitCool();
        Context app=getTargetContext();
        File cache=app.getCacheDir();
        if(lxix.equals("smol")){
            pick("000000000006",true);
            JSONObject model=s.activeModel;
            String id=model.getString("id");
            File dir=new File(app.getFilesDir(),"models/"+id);
            JSONArray probe=new JSONArray("[1,2,3,4]");
            JSONArray base=forwardWith(dir,id,probe,null).getJSONObject("result").getJSONArray("logits_bits");
            report.putString("import",s.importAdapter(model,Uri.fromFile(new File(cache,"desktop-smol.zip"))));
            waitCool();
            JSONObject adapted=forwardWith(dir,id,probe,s.activeAdapter(model)).getJSONObject("result");
            require(adapted.getJSONObject("adapter").getInt("tensors")>0,"No LoRA attachment");
            JSONArray logits=adapted.getJSONArray("logits_bits");
            int changed=0;
            for(int i=0;i<base.length();i++)if(base.getLong(i)!=logits.getLong(i))changed++;
            require(changed>0,"No changed logits");
            report.putInt("changed_logits",changed);
            s.setAdapter(model,"");
            waitCool();
            require(base.toString().equals(forwardWith(dir,id,probe,null).getJSONObject("result").getJSONArray("logits_bits").toString()),"Unloading adapter did not restore base");
            report.putBoolean("restored_base",true);
            waitCool();
            s.submit("Train LoRA",()->s.train(model,"{\"input_ids\":[3,5,8,13,21]}",1,4,1,0.001,true,false,2));
            complete("phone_adapter");
            Library.export(app,new File(s.latestAdapter(model)),Uri.fromFile(new File(cache,"phone-smol.zip")));
            return;
        }
        String folder=switch(lxix){
            case "gpt2" -> "000000000001";
            case "bert" -> "000000000011";
            case "albert" -> "000000000012";
            case "bart" -> "000000000013";
            case "t5" -> "000000000014";
            case "switch_transformers" -> "000000000015";
            case "llava" -> "000000000016";
            default -> throw new IOException("Unknown LXIX fixture");
        };
        pick(folder,!lxix.equals("gpt2"));
        JSONObject model=s.activeModel;
        String id=model.getString("id");
        JSONObject cap=s.capabilities(model).getJSONObject("training");
        report.putString("training",cap.toString());
        require(cap.getBoolean("fullResume"),"Full resume missing");
        String objective=cap.getJSONArray("objectives").getString(0);
        int seq=objective.equals("seq2seq")?5:objective.equals("image_text")?7:4;
        s.setDatasetField(lxix.equals("gpt2")?"input_ids":"text");
        File data=new File(cache,"lxix-"+lxix+".jsonl");
        s.submit("Dataset import",()->s.importDataset(Uri.fromFile(data)));
        complete("dataset_import");
        s.submit("Validate dataset",()->s.train(model,"",1,seq,1,0.001,false,false,2,3,true));
        complete("validate");
        if(objective.equals("masked_lm") || objective.equals("seq2seq")){
            s.submit("Predict",()->s.predict(model,"[2,1,3]",3));
            complete("prediction");
        }
        String key="resumeFull:"+id;
        for(int run=0;run<3;run++){
            boolean resume=run==1;
            int steps=run==2?2:1;
            waitCool();
            s.submit(resume?"Resume full training":"Full training",()->s.train(model,"",1,seq,steps,0.001,false,resume,2,3,false));
            complete("update"+run);
            File checkpoint=new File(s.prefs.getString(key,""));
            JSONObject m=manifest(checkpoint);
            int step=run==0?1:2;
            require(m.getInt("optimizer_step")==step && m.getInt("embedding_step")==step,"Wrong optimizer step");
            require(m.getJSONObject("dataset").getInt("cursor")==step%2,"Wrong dataset cursor");
            JSONArray shards=m.getJSONArray("shards");
            StringBuilder hashes=new StringBuilder();
            for(int i=0;i<shards.length();i++)hashes.append(shards.getJSONObject(i).getString("sha256"));
            String hash=hashes.toString();
            report.putString("state"+run,hash);
            if(run==0)Library.export(app,checkpoint,Uri.fromFile(new File(cache,"phone-"+lxix+".zip")));
            if(run==1)Library.export(app,checkpoint,Uri.fromFile(new File(cache,"continued-"+lxix+".zip")));
            if(run==2)require(hash.equals(report.getString("state1")),"Resumed optimizer state differs from continuous");
        }
        if(lxix.equals("bert")){
            waitCool();
            s.submit("Train LoRA",()->s.train(model,"",1,seq,1,0.001,true,false,2,3,false));
            complete("masked_lora");
            String first=s.latestAdapter(model);
            s.submit("Resume latest LoRA",()->s.train(model,"",1,seq,1,0.001,true,true,2,3,false));
            complete("masked_lora_resume");
            require(s.completed.contains("Step 2 "),"Wrong masked LoRA step");
            String second=s.latestAdapter(model);
            require(!java.util.Arrays.equals(
                java.nio.file.Files.readAllBytes(new File(first,"adapter_model.safetensors").toPath()),
                java.nio.file.Files.readAllBytes(new File(second,"adapter_model.safetensors").toPath())),
                "No masked adapter updates");
            s.setAdapter(model,second);
            s.submit("Prediction",()->s.predict(model,"[2,1,3]",3));
            complete("adapted_masked_prediction");
            s.setAdapter(model,"");
        }
        if(lxix.equals("gpt2")){
            report.putString("transfer",s.importFull(model,Uri.fromFile(new File(cache,"desktop-gpt2.zip"))));
            waitCool();
            s.submit("Resume full training",()->s.train(model,"",1,seq,1,0.001,false,true,2,3,false));
            complete("transfer_update");
            JSONObject m=manifest(new File(s.prefs.getString(key,"")));
            require(m.getInt("optimizer_step")==2 && m.getJSONObject("dataset").getInt("epoch")==1,"Transferred cursor or step mismatch");
            // Inject the production pause action. Real guards and the LIGHT
            // hysteresis remain active, without heating or overriding Android.
            waitCool();
            long job=s.submit("Full training",()->s.train(model,"",1,seq,6,0.001,false,false,2,3,false));
            waitFor(()->s.active==job && s.executing);
            waitProgress(job,"\"losses\":",90000,"full thermal pause");
            runOnMainSync(()->s.pauseForThermal(job));
            waitFor(()->!s.busy());
            JSONObject paused=s.pausedPlan;
            require(paused!=null && paused.getBoolean("resume") && !paused.getBoolean("lora"),"Missing full pause plan "+s.completed);
            JSONObject partial=manifest(new File(paused.getString("checkpoint")));
            int completed=partial.getInt("optimizer_step");
            require(completed>0 && completed<6 && paused.getInt("steps")==6-completed,"Incorrect remaining full updates");
            report.putInt("thermal_step",completed);
            long waiting=SystemClock.elapsedRealtime();
            complete("thermal_resume");
            long elapsed=SystemClock.elapsedRealtime()-waiting;
            require(elapsed>=14900,"Cooling window skipped");
            report.putLong("thermal_wait_ms",elapsed);
            JSONObject end=manifest(new File(s.prefs.getString(key,"")));
            require(end.getInt("optimizer_step")==6 && end.getInt("embedding_step")==6
                && end.getJSONObject("dataset").getInt("epoch")==3,"Thermal resume lost optimizer state");
        }
    }
    private String fileSha256(File file) throws Exception {
        java.security.MessageDigest digest=java.security.MessageDigest.getInstance("SHA-256");
        try(java.io.InputStream in=java.nio.file.Files.newInputStream(file.toPath())){
            byte[] buf=new byte[65536];
            for(int n;(n=in.read(buf))!=-1;)digest.update(buf,0,n);
        }
        StringBuilder out=new StringBuilder();
        for(byte b:digest.digest())out.append(String.format("%02x",b));
        return out.toString();
    }
    private String shardDigest(JSONObject m) throws Exception {
        JSONArray shards=m.getJSONArray("shards");
        StringBuilder out=new StringBuilder();
        for(int i=0;i<shards.length();i++){
            JSONObject shard=shards.getJSONObject(i);
            out.append(shard.getString("file")).append(':').append(shard.getString("sha256")).append(':').append(shard.getLong("bytes")).append(';');
        }
        return out.toString();
    }
    private String requireQwen4Ple(JSONObject m,File dir,int step) throws Exception {
        require(m.getInt("optimizer_step")==step,"Qwen4 optimizer step "+m.getInt("optimizer_step")+" != "+step);
        require(m.getInt("embedding_step")==step,"Qwen4 embedding step "+m.getInt("embedding_step")+" != "+step);
        JSONObject ple=m.getJSONObject("qwen4_sparse_ple");
        require(ple.getInt("version")==1,"Unexpected Qwen4 sparse PLE extension version");
        JSONArray layers=ple.getJSONArray("layers");
        require(layers.length()==1,"Expected exactly one sparse PLE layer, got "+layers.length());
        JSONObject layer=layers.getJSONObject(0);
        JSONArray history=layer.getJSONArray("history");
        require(history.length()==step,"PLE history length "+history.length()+" != "+step);
        for(int i=0;i<history.length();i++){
            JSONObject entry=history.getJSONObject(i);
            require(entry.getInt("step")==i+1,"PLE history step mismatch at index "+i);
            require(entry.getJSONArray("hyper").length()==5,"PLE history hyper arity");
        }
        double decay=layer.getDouble("untouched_decay");
        require(decay>0.0 && decay<=1.0,"Invalid untouched decay "+decay);
        String file=layer.getString("file");
        require(file.equals(String.format(java.util.Locale.ROOT,"qwen4-ple-layer-%04d.bin",layer.getInt("layer"))),
            "Unexpected PLE payload name "+file);
        File payload=new File(dir,file);
        require(payload.isFile() && payload.length()==layer.getLong("bytes"),
            "PLE payload missing or wrong size: "+file+" bytes "+layer.getLong("bytes"));
        String sha=layer.getString("sha256");
        require(sha.equals(fileSha256(payload)),"PLE payload SHA-256 mismatch for "+file);
        return sha;
    }
    private String qwen4Generate(JSONObject model,String label,String prompt,int tokens) throws Exception {
        waitCool();
        String out=s.generate(model,prompt,tokens,false);
        JSONArray ids=s.lastTokens;
        String list=ids==null?"[]":ids.toString();
        report.putString("gen_"+label,out);
        report.putString("gen_tokens_"+label,list);
        if(s.lastTimings!=null)report.putDouble("gen_first_ms_"+label,s.lastTimings.optDouble("firstTokenMs",-1));
        return list;
    }
    private JSONObject fullTrain(JSONObject model,int steps,boolean resume,String key) throws Exception {
        waitCool();
        s.submit(resume?"Resume full training":"Full training",
            ()->s.train(model,"",1,4,steps,0.001,false,resume,2,3,false));
        complete(key);
        String id=model.getString("id");
        return manifest(new File(s.prefs.getString("resumeFull:"+id,"")));
    }
    private void lxxiiRun() throws Exception {
        // Qwen4-Exp production workflow on the physical Android device through
        // the real picker result, Studio worker, shared Trainer and JNI.
        waitCool();
        Context app=getTargetContext();
        File cache=app.getCacheDir();
        String folder="000000000020";
        pick(folder);
        JSONObject model=s.activeModel;
        require(model!=null,"Qwen4 package was not selected");
        String id=model.getString("id");
        require("qwen4_exp_text".equals(model.optString("architecture")),"Unexpected architecture "+model.optString("architecture"));
        JSONObject caps=s.capabilities(model);
        JSONObject t=caps.getJSONObject("training");
        report.putString("capabilities",caps.toString());
        require(t.getBoolean("available"),"Qwen4 training unavailable: "+t.optString("reason"));
        require(t.getBoolean("fullResume") && t.getBoolean("exactResume"),"Qwen4 exact resume missing");
        require("hierarchos-full-training-v1".equals(t.getString("fullCheckpoint")),"Qwen4 full checkpoint format missing");
        require(!t.getBoolean("weightsOnlyFallback"),"Qwen4 must not fall back to weights only");
        require(t.getJSONArray("objectives").toString().contains("causal_lm"),"Qwen4 causal_lm objective missing");
        require(t.getJSONArray("parameterModes").toString().contains("full"),"Qwen4 full training missing");
        require(t.getJSONArray("parameterModes").toString().contains("lora"),"Qwen4 LoRA missing");
        report.putString("architecture",model.getString("architecture"));
        s.setDatasetField("input_ids");
        File data=new File(cache,"lxix-qwen4.jsonl");
        require(data.isFile(),"Missing staged Qwen4 dataset "+data);
        s.submit("Dataset import",()->s.importDataset(Uri.fromFile(data)));
        complete("dataset_import");
        s.submit("Validate dataset",()->s.train(model,"",1,4,1,0.001,false,false,2,3,true));
        complete("validate");
        String baseTokens=qwen4Generate(model,"before","Once upon a time",3);
        report.putString("base_tokens",baseTokens);
        // Uninterrupted 3-step reference run from the base package.
        JSONObject continuous=fullTrain(model,3,false,"continuous_train");
        String continuousHash=shardDigest(continuous);
        String continuousPle=requireQwen4Ple(continuous,new File(s.prefs.getString("resumeFull:"+id,"")),3);
        report.putString("continuous_shards",continuousHash);
        report.putString("continuous_ple_sha256",continuousPle);
        // Two-step Android run, exported, imported and resumed by one step.
        JSONObject partial=fullTrain(model,2,false,"partial_train");
        String partialHash=shardDigest(partial);
        File partialDir=new File(s.prefs.getString("resumeFull:"+id,""));
        String partialPle=requireQwen4Ple(partial,partialDir,2);
        report.putString("partial_shards",partialHash);
        report.putString("partial_ple_sha256",partialPle);
        File phoneZip=new File(cache,"android-qwen4-step2.zip");
        Library.export(app,partialDir,Uri.fromFile(phoneZip));
        report.putLong("android_zip_bytes",phoneZip.length());
        report.putString("android_zip_sha256",fileSha256(phoneZip));
        // Archive contract negative control: a checkpoint with a missing PLE
        // payload must fail export instead of producing a partial archive.
        File tampered=new File(cache,"tampered-qwen4");
        java.nio.file.Files.createDirectories(tampered.toPath());
        for(File f:partialDir.listFiles())if(f.isFile())java.nio.file.Files.copy(f.toPath(),new File(tampered,f.getName()).toPath(),java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        require(new File(tampered,"qwen4-ple-layer-0000.bin").delete(),"Could not stage tampered checkpoint");
        boolean exportRejected=false;
        String exportError="";
        try{Library.export(app,tampered,Uri.fromFile(new File(cache,"tampered-qwen4.zip")));}
        catch(IOException ex){exportRejected=true;exportError=String.valueOf(ex.getMessage());}
        Library.deleteTree(tampered.toPath());
        require(exportRejected,"Export accepted a checkpoint with a missing PLE payload: "+exportError);
        report.putString("tampered_export_rejected",exportError);
        report.putString("import_own",s.importFull(model,Uri.fromFile(phoneZip)));
        report.putString("resume_from_android_step2",s.prefs.getString("resumeFull:"+id,""));
        JSONObject resumed=fullTrain(model,1,true,"resume_android_train");
        String resumedHash=shardDigest(resumed);
        File resumedDir=new File(s.prefs.getString("resumeFull:"+id,""));
        String resumedPle=requireQwen4Ple(resumed,resumedDir,3);
        report.putString("resumed_shards",resumedHash);
        report.putString("resumed_ple_sha256",resumedPle);
        require(resumedHash.equals(continuousHash),"Resumed Qwen4 state differs from uninterrupted same-device training");
        require(resumedPle.equals(continuousPle),"Resumed Qwen4 sparse PLE payload differs from uninterrupted same-device training");
        report.putBoolean("resumed_matches_continuous",true);
        File continuedZip=new File(cache,"android-qwen4-continued-step3.zip");
        Library.export(app,resumedDir,Uri.fromFile(continuedZip));
        report.putLong("android_continued_zip_bytes",continuedZip.length());
        report.putString("android_continued_zip_sha256",fileSha256(continuedZip));
        String afterTokens=qwen4Generate(model,"after","Once upon a time",3);
        report.putString("after_tokens",afterTokens);
        // Optional Desktop -> Android transfer: when the Desktop-exported ZIP
        // is staged in the cache, import it and resume one optimizer step.
        File fromDesktop=new File(cache,"desktop-qwen4-step2.zip");
        if(fromDesktop.isFile()){
            report.putString("desktop_zip_sha256",fileSha256(fromDesktop));
            report.putString("import_desktop",s.importFull(model,Uri.fromFile(fromDesktop)));
            JSONObject importedManifest=manifest(new File(s.prefs.getString("resumeFull:"+id,"")));
            require(importedManifest.getInt("optimizer_step")==2,"Desktop checkpoint did not validate at step 2");
            requireQwen4Ple(importedManifest,new File(s.prefs.getString("resumeFull:"+id,"")),2);
            report.putString("desktop_import_shards",shardDigest(importedManifest));
            JSONObject cross=fullTrain(model,1,true,"resume_desktop_train");
            File crossDir=new File(s.prefs.getString("resumeFull:"+id,""));
            String crossPle=requireQwen4Ple(cross,crossDir,3);
            report.putString("desktop_resumed_shards",shardDigest(cross));
            report.putString("desktop_resumed_ple_sha256",crossPle);
            report.putLong("desktop_loss_count",cross.has("losses")?cross.getJSONArray("losses").length():-1);
            File crossZip=new File(cache,"android-from-desktop-step3.zip");
            Library.export(app,crossDir,Uri.fromFile(crossZip));
            report.putLong("android_from_desktop_zip_bytes",crossZip.length());
            report.putString("android_from_desktop_zip_sha256",fileSha256(crossZip));
        }
    }
    JSONObject manifest(File folder) throws Exception {
        return new JSONObject(new String(java.nio.file.Files.readAllBytes(new File(folder,"hierarchos_full_training.json").toPath()),StandardCharsets.UTF_8));
    }
    private void lxviiiRun() throws Exception {
        // Begin below the MODERATE thermal band; if Android still reports
        // MODERATE during a job the app pauses safely and resumes after cooling.
        coolDeep();
        // Authentic SmolLM2: capability discovery exposes both full training and LoRA.
        pick("000000000006", true);
        JSONObject llama=s.activeModel; String llamaId=llama.getString("id");
        JSONObject llamaCaps=s.capabilities(llama);
        JSONObject llamaTrain=llamaCaps.getJSONObject("training");
        require(llamaTrain.getBoolean("available"),"llama training unavailable: "+llamaTrain);
        require(llamaTrain.getJSONArray("parameterModes").toString().contains("full"),"llama full training missing");
        require(llamaTrain.getJSONArray("parameterModes").toString().contains("lora"),"llama LoRA missing");
        require(llamaCaps.getJSONObject("dataset").isNull("aggregateSizeLimit"),"dataset aggregate limit present");
        report.putString("caps_llama",llamaCaps.toString());
        JSONArray msgs=new JSONArray("[{\"role\":\"user\",\"content\":\"Say hello.\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]");
        JSONArray row=s.renderChat(llama,msgs,false).getJSONArray("ids");
        int seq=row.length()-1;
        require(seq>=1 && seq<=64,"llama training seq out of range");
        String jsonl=new JSONObject().put("input_ids",row).toString()+"\n";
        trainUI(jsonl,seq,1,2,0.0001,"Train LoRA");
        complete("llama_train");
        require(s.completed.contains("Step 1 "),"llama train did not complete: "+s.completed);
        report.putString("llama_train",s.completed);
        String llamaCheckpoint=s.prefs.getString("checkpoint:"+llamaId,"");
        require(!llamaCheckpoint.isEmpty(),"llama checkpoint missing");
        // Authentic SmolLM2 adapter: numerical participation on real weights.
        File llamaDir=new File(new File(getTargetContext().getFilesDir(),"models"),llamaId);
        JSONArray llamaProbe=new JSONArray("[1,5,9]");
        JSONArray llamaBaseBits=forwardWith(llamaDir,llamaId,llamaProbe,null).getJSONObject("result").getJSONArray("logits_bits");
        JSONObject llamaAdapted=forwardWith(llamaDir,llamaId,llamaProbe,llamaCheckpoint);
        JSONArray llamaAdaptedBits=llamaAdapted.getJSONObject("result").getJSONArray("logits_bits");
        JSONObject llamaAdapterInfo=llamaAdapted.getJSONObject("result").optJSONObject("adapter");
        int llamaDiffs=0;
        for(int i=0;i<llamaBaseBits.length();i++)if(llamaBaseBits.getLong(i)!=llamaAdaptedBits.getLong(i))llamaDiffs++;
        require(llamaDiffs>0,"SmolLM2 adapter did not change logits");
        require(llamaAdapterInfo!=null && llamaAdapterInfo.getInt("tensors")>0,"SmolLM2 adapter tensors not reported");
        report.putInt("llama_adapter_logit_diffs",llamaDiffs);
        report.putString("llama_adapter_info",llamaAdapterInfo.toString());
        s.submit("Release",s::release); complete("release_llama");

        // GPT-2 fixture: stream a physically staged 75.4 MB / 2.9M-record JSONL.
        pick("000000000001");
        JSONObject tiny=s.activeModel; String tinyId=tiny.getString("id");
        JSONObject tinyCaps=s.capabilities(tiny);
        require(tinyCaps.getJSONObject("training").getBoolean("available"),"gpt2 training unavailable");
        report.putString("caps_tiny",tinyCaps.toString());
        String pkg=getTargetContext().getPackageName();
        Uri good=Uri.parse("content://"+pkg+".samples/000000000007/dataset.jsonl");
        runOnMainSync(()->activity.onActivityResult(42,-1,new Intent().setData(good)));
        complete("dataset_import");
        report.putString("dataset_import_receipt",s.completed);
        require(!s.datasetPath.isEmpty(),"dataset path missing");
        File staged=new File(s.datasetPath);
        report.putLong("dataset_bytes",staged.length());
        require(staged.length()==75400000L,"staged dataset size mismatch: "+staged.length());
        long t0=SystemClock.elapsedRealtime();
        datasetTrainUI(4,2,2,0.001,"Train LoRA");
        complete("dataset_train");
        report.putLong("dataset_train_ms",SystemClock.elapsedRealtime()-t0);
        require(s.completed.contains("Step 2 "),"streamed dataset train failed: "+s.completed);
        require(s.completed.contains("records streamed"),"dataset receipt missing: "+s.completed);
        report.putString("dataset_train",s.completed);
        String ck1=s.prefs.getString("checkpoint:"+tinyId,"");
        JSONObject meta1=new JSONObject(new String(java.nio.file.Files.readAllBytes(new File(ck1,"android.json").toPath()),StandardCharsets.UTF_8));
        report.putString("dataset_record",meta1.getJSONObject("dataset").toString());
        require(meta1.getJSONObject("dataset").getLong("records")==2900000L,"unexpected record count");
        require(meta1.getJSONObject("dataset").getLong("bytes")==75400000L,"unexpected dataset byte count");

        // Stop at an optimizer boundary: finished steps are published, then resume.
        // Let the phone settle below the MODERATE thermal band first so the
        // manual stop, not thermal pause, is what interrupts this job.
        coolDeep();
        datasetTrainUI(4,4,2,0.001,"Train LoRA");
        waitFor(()->s.active!=0 && s.executing);
        long interruptJob=s.active;
        waitProgress(interruptJob,"\"losses\":",90000,"interruption");
        runOnMainSync(()->{activity.refreshStop();activity.stop.performClick();});
        waitFor(()->!s.busy());
        runOnMainSync(()->s.clearThermalPause());
        report.putString("interrupt_receipt",s.completed);
        require(s.completed.contains("Job stopped at a safe boundary") && s.completed.contains("checkpoint "),
            "interrupted job did not publish a checkpoint: "+s.completed);
        String ckInterrupt=s.prefs.getString("checkpoint:"+tinyId,"");
        require(new File(ckInterrupt,"android.json").isFile(),"interrupted checkpoint missing");
        JSONObject interrupted=new JSONObject(new String(java.nio.file.Files.readAllBytes(new File(ckInterrupt,"android.json").toPath()),StandardCharsets.UTF_8));
        int doneSteps=interrupted.optInt("optimizerStep");
        require(doneSteps>=1 && doneSteps<=3,"unexpected interrupted step: "+doneSteps);
        report.putInt("interrupt_step",doneSteps);
        datasetTrainUI(4,1,2,0.001,"Resume latest LoRA");
        complete("dataset_resume");
        require(s.completed.contains("Step "+(doneSteps+1)+" "),"dataset resume failed: "+s.completed);
        report.putString("dataset_resume",s.completed);

        // Malformed staged dataset is rejected with line information.
        File malformedData=new File(s.datasetPath);
        java.nio.file.Files.write(malformedData.toPath(),
            "{\"input_ids\":[1,2]}\n{\"input_ids\":[1,2,3,4,5]}\n{\"input_ids\":\n".getBytes(StandardCharsets.UTF_8));
        datasetTrainUI(4,1,2,0.001,"Train LoRA");
        waitFor(()->!s.busy());
        String badMsg=String.valueOf(s.completed);
        report.putString("malformed_receipt",badMsg);
        require(badMsg.contains("invalid") && badMsg.contains("Line"),"malformed dataset not rejected clearly: "+badMsg);
        File oldStaged=malformedData;
        runOnMainSync(()->activity.onActivityResult(42,-1,new Intent().setData(good)));
        complete("dataset_reimport");
        require(!oldStaged.exists(),"replaced dataset staging file was not removed");
        report.putString("dataset_staging_cleanup","removed "+oldStaged.getName());

        // Adapter inference: numerical participation, UI activation, unload, import.
        s.prefs.edit().remove("adapter:"+tinyId).commit();
        tiny=s.activeModel;
        String checkpoint=s.prefs.getString("checkpoint:"+tinyId,"");
        require(new File(checkpoint,"adapter_model.safetensors").isFile(),"adapter checkpoint missing");
        File tinyDir=new File(new File(getTargetContext().getFilesDir(),"models"),tinyId);
        JSONArray probe=new JSONArray("[1,5,9,3]");
        JSONArray baseBits=forwardWith(tinyDir,tinyId,probe,null).getJSONObject("result").getJSONArray("logits_bits");
        JSONObject adapted=forwardWith(tinyDir,tinyId,probe,checkpoint);
        JSONArray adaptedBits=adapted.getJSONObject("result").getJSONArray("logits_bits");
        JSONObject adapterInfo=adapted.getJSONObject("result").optJSONObject("adapter");
        int diffs=0;
        for(int i=0;i<baseBits.length();i++)if(baseBits.getLong(i)!=adaptedBits.getLong(i))diffs++;
        require(diffs>0,"adapter did not change logits");
        require(adapterInfo!=null && adapterInfo.getInt("tensors")>0,"adapter tensors not reported");
        report.putInt("adapter_logit_diffs",diffs);
        report.putString("adapter_info",adapterInfo.toString());

        act(2,"Generate","2"); complete("base_generate");
        String baseTokens=String.valueOf(s.lastTokens);
        report.putString("base_tokens",baseTokens);
        s.setAdapter(tiny,checkpoint);
        act(2,"Generate","2"); complete("adapter_generate");
        require(s.completed.contains("Adapter "+new File(checkpoint).getName()),"adapter identity missing: "+s.completed);
        report.putString("adapter_generate",s.completed);
        s.setAdapter(tiny,"");
        act(2,"Generate","2"); complete("unloaded_generate");
        require(baseTokens.equals(String.valueOf(s.lastTokens)),"base output not restored after unload");
        report.putString("unloaded_tokens",String.valueOf(s.lastTokens));

        File zip=new File(getTargetContext().getCacheDir(),"adapter-lxviii.zip");
        try(java.util.zip.ZipOutputStream out=new java.util.zip.ZipOutputStream(new FileOutputStream(zip))){
            for(String name:new String[]{"adapter_config.json","adapter_model.safetensors","android.json"}){
                out.putNextEntry(new java.util.zip.ZipEntry(name));
                out.write(java.nio.file.Files.readAllBytes(new File(checkpoint,name).toPath()));
                out.closeEntry();
            }
        }
        waitCool();
        String imported=s.importAdapter(tiny,Uri.fromFile(zip));
        report.putString("adapter_import",imported);
        String importedPath=s.activeAdapter(tiny);
        require(!importedPath.isEmpty() && !importedPath.equals(checkpoint),"adapter import did not select a new private folder");
        act(2,"Generate","2"); complete("imported_adapter_generate");
        require(s.completed.contains("Adapter "),"imported adapter not used");
        report.putString("imported_adapter_generate",s.completed);
        s.setAdapter(tiny,"");

        // Incompatible and malformed adapters are rejected with clear errors.
        s.prefs.edit().putString("adapter:"+tinyId,llamaCheckpoint).commit();
        String incompat="";
        try{s.generate(tiny,"Once upon",2,false);}catch(Exception ex){incompat=String.valueOf(ex.getMessage());}
        report.putString("incompatible_rejection",incompat);
        require(incompat.contains("different base model"),"incompatible adapter not rejected: "+incompat);
        File malformed=new File(new File(getTargetContext().getFilesDir(),"checkpoints"),"00000000-0000-0000-0000-000000000000");
        malformed.mkdirs();
        java.nio.file.Files.write(new File(malformed,"adapter_config.json").toPath(),"{}".getBytes(StandardCharsets.UTF_8));
        java.nio.file.Files.write(new File(malformed,"adapter_model.safetensors").toPath(),"not-safetensors".getBytes(StandardCharsets.UTF_8));
        java.nio.file.Files.copy(new File(checkpoint,"android.json").toPath(),new File(malformed,"android.json").toPath());
        s.prefs.edit().putString("adapter:"+tinyId,malformed.getAbsolutePath()).commit();
        String malformedMsg="";
        try{s.generate(tiny,"Once upon",2,false);}catch(Exception ex){malformedMsg=String.valueOf(ex.getMessage());}
        report.putString("malformed_rejection",malformedMsg);
        require(!malformedMsg.isEmpty() && !malformedMsg.contains("different base model"),"malformed adapter not rejected: "+malformedMsg);
        Library.deleteTree(malformed.toPath());

        // An adapter without android.json identity metadata is rejected.
        File nomarker=new File(new File(getTargetContext().getFilesDir(),"checkpoints"),"00000000-0000-0000-0000-000000000001");
        nomarker.mkdirs();
        java.nio.file.Files.copy(new File(checkpoint,"adapter_config.json").toPath(),new File(nomarker,"adapter_config.json").toPath());
        java.nio.file.Files.copy(new File(checkpoint,"adapter_model.safetensors").toPath(),new File(nomarker,"adapter_model.safetensors").toPath());
        s.prefs.edit().putString("adapter:"+tinyId,nomarker.getAbsolutePath()).commit();
        String noMarker="";
        try{s.generate(tiny,"Once upon",2,false);}catch(Exception ex){noMarker=String.valueOf(ex.getMessage());}
        report.putString("no_identity_rejection",noMarker);
        require(noMarker.contains("identity metadata") && noMarker.contains("missing"),"adapter without identity not rejected: "+noMarker);
        Library.deleteTree(nomarker.toPath());
        s.prefs.edit().remove("adapter:"+tinyId).commit();

        File zipNoId=new File(getTargetContext().getCacheDir(),"adapter-no-identity.zip");
        try(java.util.zip.ZipOutputStream out=new java.util.zip.ZipOutputStream(new FileOutputStream(zipNoId))){
            for(String name:new String[]{"adapter_config.json","adapter_model.safetensors"}){
                out.putNextEntry(new java.util.zip.ZipEntry(name));
                out.write(java.nio.file.Files.readAllBytes(new File(checkpoint,name).toPath()));
                out.closeEntry();
            }
        }
        String zipNoIdMsg="";
        try{s.importAdapter(tiny,Uri.fromFile(zipNoId));}catch(Exception ex){zipNoIdMsg=String.valueOf(ex.getMessage());}
        report.putString("import_no_identity_rejection",zipNoIdMsg);
        require(zipNoIdMsg.contains("identity metadata"),"adapter ZIP without identity not rejected: "+zipNoIdMsg);
        zipNoId.delete();

        // Portable identity (Desktop Studio export format): an adapter folder
        // with only adapter_identity.json is accepted, and a tampered weight
        // file is rejected even when the identity file is unchanged.
        File portable=new File(new File(getTargetContext().getFilesDir(),"checkpoints"),"00000000-0000-0000-0000-000000000002");
        portable.mkdirs();
        for(String name:new String[]{"adapter_config.json","adapter_model.safetensors","adapter_identity.json"}){
            require(new File(checkpoint,name).isFile(),"training checkpoint missing "+name);
            java.nio.file.Files.copy(new File(checkpoint,name).toPath(),new File(portable,name).toPath());
        }
        s.prefs.edit().putString("adapter:"+tinyId,portable.getAbsolutePath()).commit();
        JSONObject portableResult=forwardWith(tinyDir,tinyId,probe,portable.getAbsolutePath()).getJSONObject("result");
        JSONObject portableInfo=portableResult.optJSONObject("adapter");
        report.putString("portable_adapter_info",String.valueOf(portableInfo));
        require(portableInfo!=null && "adapter_identity.json".equals(portableInfo.optString("identity")),
            "portable identity not verified: "+portableInfo);
        act(2,"Generate","2"); complete("portable_adapter_generate");
        report.putString("portable_adapter_generate",s.completed);
        require(s.completed.contains("Adapter "+portable.getName()),"portable adapter not active: "+s.completed);
        byte[] tamper=java.nio.file.Files.readAllBytes(new File(portable,"adapter_model.safetensors").toPath());
        tamper[tamper.length-1]^=1;
        java.nio.file.Files.write(new File(portable,"adapter_model.safetensors").toPath(),tamper);
        String tampered="";
        try{s.generate(tiny,"Once upon",2,false);}catch(Exception ex){tampered=String.valueOf(ex.getMessage());}
        report.putString("tampered_adapter_rejection",tampered);
        require(tampered.contains("does not match the adapter files"),"tampered adapter not rejected: "+tampered);
        Library.deleteTree(portable.toPath());
        s.prefs.edit().remove("adapter:"+tinyId).commit();

        // Full-parameter training on the synthetic GPT-2 fixture is a separate route.
        waitCool();
        trainUI("{\"input_ids\":[1,2,3,4,5]}\n",4,1,2,0.001,"Full training");
        complete("tiny_full_train");
        require(s.completed.contains("Step 1 "),"full training did not complete: "+s.completed);
        String fullCk=s.prefs.getString("checkpoint:"+tinyId,"");
        require(new File(fullCk,"model.safetensors").isFile(),"full training weights missing");
        require(!new File(fullCk,"adapter_model.safetensors").exists(),"full training must not export an adapter");
        report.putString("tiny_full_train",s.completed);
        require(new File(fullCk,"hierarchos_full_training.json").isFile(),"full optimizer checkpoint manifest missing");
        JSONObject tinyTraining=tinyCaps.getJSONObject("training");
        require("hierarchos-full-training-v1".equals(tinyTraining.optString("fullCheckpoint","")),
            "full checkpoint semantics missing: "+tinyTraining);
        require(tinyTraining.optBoolean("fullResume",false),
            "full optimizer resume not advertised: "+tinyTraining);
        waitCool();
        trainUI("{\"input_ids\":[1,2,3,4,5]}\n",4,1,1,0.001,"Resume full training");
        complete("tiny_full_resume");
        require(s.completed.contains("Step 2 "),"full optimizer resume did not continue: "+s.completed);
        report.putString("tiny_full_resume",s.completed);

        // Inline JSONL and a streamed dataset with identical records produce
        // identical training batches and identical losses (batch 1, seq 4).
        String equiv="{\"input_ids\":[1,2]}\n{\"input_ids\":[3,4,5,6,7]}\n";
        coolDeep();
        trainUI(equiv,4,2,2,0.001,"Train LoRA");
        complete("inline_train");
        String inlineReceipt=s.completed;
        require(inlineReceipt.contains("Step 2 "),"inline variable-length training failed: "+inlineReceipt);
        String savedPath=s.datasetPath;
        String savedField=s.datasetField();
        s.setDatasetField("input_ids");
        File equivFile=new File(new File(getTargetContext().getFilesDir(),"datasets"),"inline-equiv.jsonl");
        java.nio.file.Files.write(equivFile.toPath(),equiv.getBytes(StandardCharsets.UTF_8));
        s.datasetPath=equivFile.getAbsolutePath();
        coolDeep();
        trainUI("",4,2,2,0.001,"Train LoRA");
        complete("streamed_equiv_train");
        String streamedReceipt=s.completed;
        require(streamedReceipt.contains("Step 2 "),"streamed equivalence training failed: "+streamedReceipt);
        String inlineLosses=inlineReceipt.substring(inlineReceipt.indexOf("losses ["));
        String streamedLosses=streamedReceipt.substring(streamedReceipt.indexOf("losses ["));
        report.putString("inline_equiv_receipt",inlineReceipt);
        report.putString("streamed_equiv_receipt",streamedReceipt);
        boolean thermalAutoResume=false;
        if(!inlineLosses.equals(streamedLosses)
                && streamedReceipt.contains("Resume latest LoRA completed")){
            String[] inParts=inlineLosses.substring(8,inlineLosses.length()-1).split(",");
            String[] stParts=streamedLosses.substring(8,streamedLosses.length()-1).split(",");
            if(stParts.length>=1 && stParts.length<inParts.length) thermalAutoResume=true;
            for(int i=0;thermalAutoResume && i<stParts.length;i++)
                if(!stParts[stParts.length-1-i].equals(inParts[inParts.length-1-i]))
                    thermalAutoResume=false;
        }
        report.putBoolean("inline_streamed_thermal_auto_resume",thermalAutoResume);
        require(inlineLosses.equals(streamedLosses)||thermalAutoResume,
            "inline and streamed losses differ: "+inlineLosses+" vs "+streamedLosses);
        s.datasetPath=savedPath;
        s.setDatasetField(savedField);
        java.nio.file.Files.deleteIfExists(equivFile.toPath());

        // Deterministic thermal-policy checks with injected transitions.
        require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_LIGHT,true)==0,"light training");
        require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_NONE,true)==0,"none training");
        require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_MODERATE,true)==1,"moderate training pause");
        require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_MODERATE,false)==2,"moderate inference cancel");
        require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_SEVERE,true)==2,"severe cancel");
        require(RuntimeState.thermalActiveAction(PowerManager.THERMAL_STATUS_EMERGENCY,true)==2,"emergency cancel");
        require(RuntimeState.pausedPlanAction(PowerManager.THERMAL_STATUS_SEVERE,false,false,1000,60000)==1,"severe clears paused");
        require(RuntimeState.pausedPlanAction(PowerManager.THERMAL_STATUS_MODERATE,false,false,1000,60000)==0,"moderate keeps cooling");
        require(RuntimeState.pausedPlanAction(PowerManager.THERMAL_STATUS_LIGHT,true,false,1000,60000)==1,"low memory clears paused");
        require(RuntimeState.pausedPlanAction(PowerManager.THERMAL_STATUS_LIGHT,false,true,1000,60000)==1,"low battery clears paused");
        require(RuntimeState.pausedPlanAction(PowerManager.THERMAL_STATUS_LIGHT,false,false,1000,15999)==0,"cool wait");
        require(RuntimeState.pausedPlanAction(PowerManager.THERMAL_STATUS_LIGHT,false,false,1000,16000)==2,"resume after 15 s at light");
        require(RuntimeState.pausedPlanAction(PowerManager.THERMAL_STATUS_LIGHT,false,false,0,60000)==0,"cool timer start");
        require(RuntimeState.trainingJob("Train LoRA") && RuntimeState.trainingJob("Resume latest LoRA")
            && RuntimeState.trainingJob("Full training") && !RuntimeState.trainingJob("Generate")
            && !RuntimeState.trainingJob(null),"training job classifier");
        // Paused plans are bound to the dataset, dataset field and adapter.
        String thermalSavedField=s.prefs.getString("datasetField","text");
        String thermalSavedDataset=s.datasetPath;
        File pauseFile=new File(getTargetContext().getFilesDir(),"pause-plan-test.jsonl");
        java.nio.file.Files.write(pauseFile.toPath(),"{\"text\":\"a b\"}\n".getBytes(StandardCharsets.UTF_8));
        try{
            s.datasetPath=pauseFile.getAbsolutePath();
            s.prefs.edit().putString("datasetField","text").commit();
            s.pausedPlan=new JSONObject().put("model","{}").put("dataset",pauseFile.getAbsolutePath()).put("datasetField","text")
                .put("lora",true).put("typed","").put("batch",1).put("seq",2).put("steps",1).put("rate",0.001).put("rank",2);
            s.prefs.edit().putString("datasetField","input_ids").commit();
            require(!s.resumePaused() && s.pausedPlan==null && s.message.contains("dataset changed"),
                "paused plan survived dataset field change: "+s.message);
            s.pausedPlan=new JSONObject().put("dataset",pauseFile.getAbsolutePath()).put("datasetField","input_ids")
                .put("lora",true).put("typed","").put("batch",1).put("seq",2).put("steps",1).put("rate",0.001).put("rank",2);
            s.prefs.edit().putString("adapter:00000000-0000-0000-0000-0000000000aa","/tmp/fake-adapter").commit();
            s.setAdapter(new JSONObject().put("id","00000000-0000-0000-0000-0000000000aa"),null);
            require(s.pausedPlan==null,"paused plan survived adapter change");
            s.pausedPlan=new JSONObject().put("dataset",pauseFile.getAbsolutePath()).put("datasetField","input_ids").put("lora",true);
            s.deleteDataset();
            require(s.pausedPlan==null,"paused plan survived dataset deletion");
        } finally {
            s.pausedPlan=null; s.thermalPause=false;
            s.datasetPath=thermalSavedDataset;
            s.setDatasetField(thermalSavedField);
            s.prefs.edit().remove("adapter:00000000-0000-0000-0000-0000000000aa").commit();
            java.nio.file.Files.deleteIfExists(pauseFile.toPath());
        }
        report.putString("thermal_policy_checks","pass");
        s.deleteDataset();
        s.submit("Release",s::release); complete("release");
        report.putString("lxviii_done","true");
    }
    private void practicalRun() throws Exception {
        pick("000000000006",true);
        JSONObject a=s.activeModel;
        require(a!=null,"No active model after SmolLM2 import");
        require(a.getInt("context")==8192,"Expected SmolLM2 context 8192, got "+a.optInt("context"));
        require(a.getBoolean("chatTemplate"),"SmolLM2 chat template not detected");
        require(a.has("tokenizerConfig"),"Missing tokenizerConfig digest");
        require(RuntimeState.generationLimit(a)==8192,"Android generation limit "+RuntimeState.generationLimit(a));
        report.putString("package_meta",a.toString());
        ActivityManager.MemoryInfo mi=s.memory();
        report.putLong("memory_avail_bytes",mi.availMem);
        report.putLong("memory_threshold_bytes",mi.threshold);
        report.putLong("memory_budget_bytes",Math.max(0,mi.availMem-mi.threshold));
        runOnMainSync(()->activity.show(1));
        capture("practical_models.png");
        String id=a.getString("id");
        // A previous interrupted check may have left the streamed preference on;
        // the UI comparison must start from the default resident mode.
        s.prefs.edit().putBoolean("stream",false).commit();

        // Shared template and tokenizer validation against the authoritative reference.
        JSONObject vectors=readVectors();
        report.putString("vectors_reference",vectors.optString("reference"));
        require(vectors.optString("revision").equals("12fd25f77366fa6b3b4b768ec3050bf629380bac"),"Reference revision mismatch");
        JSONArray cases=vectors.getJSONArray("cases");
        for(int i=0;i<cases.length();i++){
            JSONObject c=cases.getJSONObject(i);
            String name=c.getString("name");
            JSONObject got=s.renderChat(a,c.getJSONArray("messages"),c.getBoolean("add_generation_prompt"));
            String rendered=got.getString("rendered");
            require(rendered.equals(c.getString("rendered")),"Rendered bytes mismatch for "+name);
            JSONArray ids=got.getJSONArray("ids");
            JSONArray expected=c.getJSONArray("ids");
            require(ids.length()==expected.length(),"Token count mismatch for "+name);
            for(int j=0;j<ids.length();j++)
                require(ids.getLong(j)==expected.getLong(j),"Token ID mismatch for "+name+" at "+j);
            JSONArray special=c.getJSONArray("special_positions");
            for(int j=0;j<special.length();j++){
                JSONObject sp=special.getJSONObject(j);
                require(ids.getLong(sp.getInt("position"))==sp.getLong("id"),"Special token mismatch for "+name);
            }
            report.putString("template_"+name,"PASS bytes="+rendered.getBytes(StandardCharsets.UTF_8).length
                +" tokens="+ids.length()+" special="+special.length());
        }
        String emptyErr="";
        try{s.renderChat(a,new JSONArray(),true);}catch(Exception ex){emptyErr=String.valueOf(ex.getMessage());}
        require(emptyErr.contains("1 to 512")||emptyErr.contains("Conversation"),"Empty conversation accepted: "+emptyErr);
        String roleErr="";
        try{s.renderChat(a,new JSONArray("[{\"role\":\"bad role!\",\"content\":\"x\"}]"),true);}
        catch(Exception ex){roleErr=String.valueOf(ex.getMessage());}
        require(roleErr.contains("Unsupported message role"),"Bad role was not rejected: "+roleErr);
        String nulErr="";
        try{s.renderChat(a,new JSONArray("[{\"role\":\"user\",\"content\":\"a\\u0000b\"}]"),true);}
        catch(Exception ex){nulErr=String.valueOf(ex.getMessage());}
        require(nulErr.contains("NUL"),"NUL content was not rejected: "+nulErr);
        report.putString("template_errors",emptyErr+" | "+roleErr+" | "+nulErr);

        // UI chat: two turns, history persistence, clear conversation, screenshot.
        s.clearChat(id);
        String turn1="What is the capital of France?";
        genUI(turn1,"24","");
        complete("ui_turn1");
        require(s.chatHistory(id).length()==2,"History missing after first turn");
        JSONObject turn2Render=s.renderChat(a,msgs("",s.chatHistory(id),"And which river runs through it?"),true);
        int expectedTurn2=turn2Render.getJSONArray("ids").length();
        String turn2Rendered=turn2Render.getString("rendered");
        require(turn2Rendered.indexOf("You are a helpful AI assistant")==turn2Rendered.lastIndexOf("You are a helpful AI assistant"),
            "Default system prompt duplicated in multi-turn render");
        int starts=0;
        for(int pos=0;(pos=turn2Rendered.indexOf("<|im_start|>",pos))>=0;pos+=12)starts++;
        require(starts==5,"Unexpected role delimiter count in multi-turn prompt: "+starts);
        genUI("And which river runs through it?","24",null);
        complete("ui_turn2");
        require(s.chatHistory(id).length()==4,"History missing after second turn");
        JSONObject t2=s.lastTimings;
        require(t2!=null && t2.getInt("promptTokens")==expectedTurn2,"Multi-turn prompt tokens "
            +(t2==null?-1:t2.optInt("promptTokens"))+" != "+expectedTurn2);
        report.putString("ui_turn2_prompt_tokens",t2.getInt("promptTokens")+" == "+expectedTurn2);
        capture("practical_chat.png");
        runOnMainSync(()->{
            activity.show(2);
            Button clear=button(activity.body,"New conversation");
            require(clear!=null && clear.isEnabled(),"New conversation unavailable");
            clear.performClick();
        });
        waitFor(()->activity.confirmNewConversation!=null && activity.confirmNewConversation.isShowing());
        runOnMainSync(()->{
            Button confirm=activity.confirmNewConversation.getButton(android.app.AlertDialog.BUTTON_POSITIVE);
            require(confirm!=null && confirm.performClick(),"New conversation confirmation unavailable");
        });
        waitFor(()->s.chatHistory(id).length()==0);
        report.putString("ui_clear_chat","PASS");

        // Direct measurements on three ordinary prompts.
        JSONArray fresh=new JSONArray();
        measure("question",a,"What is the capital of France?",48,"",fresh);
        measure("summarize",a,"Summarize: The quick brown fox jumps over the lazy dog. It was a sunny morning.",48,"",fresh);
        measure("instruction",a,"What color is the sky on a clear day?",16,"Answer with one word.",fresh);
        String residentTokens=report.getString("tokens_question");
        require(!residentTokens.equals("[]"),"No token IDs recorded for baseline");

        // Streamed execution must reproduce resident greedy token IDs. Use a
        // four-token prefix for the streamed pass so heat stays bounded.
        measure("question_short",a,"What is the capital of France?",4,"",fresh);
        s.prefs.edit().putBoolean("stream",true).commit();
        measure("question_streamed",a,"What is the capital of France?",4,"",fresh);
        s.prefs.edit().putBoolean("stream",false).commit();
        require(report.getString("tokens_question_streamed").equals(report.getString("tokens_question_short")),
            "Streamed token IDs differ from resident: "+report.getString("tokens_question_streamed"));
        require(report.getBoolean("streamed_question_streamed",false),"Streamed flag not reported");

        // Release and reselect (reload) then verify deterministic token IDs again.
        s.submit("Release",s::release);
        complete("release");
        require(s.readActive()==null,"Session still selected after release");
        JSONObject meta=new JSONObject(s.prefs.getString("model:"+id,"{}"));
        s.select(meta);
        measure("question_reload",a,"What is the capital of France?",48,"",fresh);
        require(report.getString("tokens_question_reload").equals(residentTokens),"Reload changed greedy token IDs");

        // Cancellation during a longer generation. Stream weights so the 256
        // token capacity fits the device budget on every supported phone.
        s.prefs.edit().putBoolean("stream",true).commit();
        int acks=s.cancelAcknowledgements;
        waitCool();
        long cancelStart=SystemClock.elapsedRealtime();
        s.submit("Generate",()->s.generate(a,"Write a long story about a curious fox. ",256,false,"",new JSONArray()));
        waitFor(()->s.active!=0 && s.executing);
        SystemClock.sleep(1200);
        runOnMainSync(()->{activity.refreshStop();activity.stop.performClick();});
        waitFor(()->!s.busy());
        long cancelLatency=SystemClock.elapsedRealtime()-cancelStart;
        s.prefs.edit().putBoolean("stream",false).commit();
        report.putString("stop_generation",s.completed);
        report.putLong("stop_generation_wall_ms",cancelLatency);
        require(s.cancelAcknowledgements>acks,"Cancellation was not acknowledged");
        require(s.completed.contains("cancelled")||s.completed.contains("safe boundary"),s.completed);

        // Context scaling boundaries. Prompts are sized with the real template
        // and tokenizer so that prompt+output equals the requested total.
        int[] targets={512,513,1024,2048,4096,8192};
        String sentence="The quick brown fox jumps over the lazy dog. ";
        JSONObject r4=s.renderChat(a,msgs("",null,"Note.\n"+sentence.repeat(4)),true);
        JSONObject r8=s.renderChat(a,msgs("",null,"Note.\n"+sentence.repeat(8)),true);
        double per=(r8.getJSONArray("ids").length()-r4.getJSONArray("ids").length())/4.0;
        if(per<=0)per=10;
        report.putString("sizing_tokens_per_sentence",String.valueOf(per));
        boolean resourceBlocked=false;
        boolean prefillCancelTested=false;
        for(int target:targets){
            if(resourceBlocked){
                report.putString("ctx"+target+"_result","SKIPPED after resource rejection");
                continue;
            }
            int n=Math.max(0,(int)Math.round((target-r4.getJSONArray("ids").length())/per));
            String content="Summarize the following note.\n"+sentence.repeat(n);
            JSONObject rr=s.renderChat(a,msgs("",null,content),true);
            for(int attempt=0;attempt<12;attempt++){
                int p=rr.getJSONArray("ids").length();
                // Keep the decode tail short on streamed context checks: the
                // full target is still exercised by prefill plus cached decode.
                if(p<target && target-p>=1 && target-p<=4)break;
                int diff=target-p;
                int delta=(int)Math.round(diff/per);
                if(delta==0)delta=diff>0?1:-1;
                n=Math.max(0,n+delta);
                content="Summarize the following note.\n"+sentence.repeat(n);
                rr=s.renderChat(a,msgs("",null,content),true);
            }
            int p=rr.getJSONArray("ids").length();
            require(p<target && target-p>=1 && target-p<=8,"Prompt sizing for "+target+" produced "+p);
            int newTokens=target-p;
            report.putInt("ctx"+target+"_prompt_expected",p);
            report.putInt("ctx"+target+"_new_tokens",newTokens);
            String mode="resident";
            boolean loaded=false;
            s.prefs.edit().putBoolean("stream",false).commit();
            try{
                measure("ctx"+target,a,content,newTokens,"",new JSONArray());
                loaded=true;
            }catch(Exception ex){
                String msg=String.valueOf(ex.getMessage());
                if(msg.contains("Prompt and output exceed"))throw ex;
                if(msg.contains("exceeds")&&msg.contains("available")){
                    report.putString("ctx"+target+"_resident_rejection",msg);
                    mode="streamed";
                    s.prefs.edit().putBoolean("stream",true).commit();
                    try{
                        measure("ctx"+target,a,content,newTokens,"",new JSONArray());
                        loaded=true;
                    }catch(Exception ex2){
                        String msg2=String.valueOf(ex2.getMessage());
                        if(msg2.contains("Prompt and output exceed"))throw ex2;
                        report.putString("ctx"+target+"_result","REJECTED: "+msg2);
                        if(msg2.contains("exceeds")&&msg2.contains("available"))resourceBlocked=true;
                        else if(target<=513)throw ex2;
                    }
                }else{
                    report.putString("ctx"+target+"_result","REJECTED: "+msg);
                    if(target<=513)throw ex;
                }
            }
            if(!loaded){
                s.prefs.edit().putBoolean("stream",false).commit();
                continue;
            }
            JSONObject t=s.lastTimings;
            require(t!=null,"Missing timings for ctx"+target);
            require(t.getInt("sequenceCapacity")==target,"Capacity "+t.optInt("sequenceCapacity")+" != "+target);
            require(t.getInt("promptTokens")==p,"Prompt tokens "+t.optInt("promptTokens")+" != "+p);
            report.putString("ctx"+target+"_mode",mode);
            report.putString("ctx"+target+"_result","PASS");
            String over="";
            // Studio admits context from the model window (8192 here), not a
            // fixed per-run ceiling; verify prompt+output accounting against it.
            int modelLimit=RuntimeState.generationLimit(a);
            int overTokens=modelLimit-p+1;
            require(overTokens>=1 && overTokens<=modelLimit,"Invalid overflow request for "+target+": "+overTokens);
            waitCool();
            try{s.generate(a,content,overTokens,false,"",new JSONArray());}
            catch(Exception ex){over=String.valueOf(ex.getMessage());}
            require(over.contains("Prompt and output exceed "+modelLimit+" tokens (model context"),
                "Overflow rejection mismatch for "+target+": "+over);
            report.putString("ctx"+target+"_overflow",over);
            if(!prefillCancelTested && target>=512){
                int prior=s.cancelAcknowledgements;
                double loadMs=t.optDouble("graphLoadMs",0), firstMs=t.optDouble("firstTokenMs",0);
                final String prefillContent=content;
                waitCool();
                s.submit("Generate",()->s.generate(a,prefillContent,Math.min(32,newTokens),false,"",new JSONArray()));
                waitFor(()->s.active!=0 && s.executing);
                long delay=(long)Math.max(120,Math.min(20000,loadMs+firstMs*0.5));
                SystemClock.sleep(delay);
                runOnMainSync(()->{activity.refreshStop();activity.stop.performClick();});
                waitFor(()->!s.busy());
                require(s.cancelAcknowledgements>prior,"Long prefill cancellation not acknowledged");
                report.putString("ctx"+target+"_prefill_cancel",s.completed);
                report.putLong("ctx"+target+"_prefill_cancel_delay_ms",delay);
                report.putBoolean("ctx"+target+"_prefill_cancel_no_tokens",s.lastTokens==null || s.lastTokens.length()==0);
                prefillCancelTested=true;
            }
        }
        s.prefs.edit().putBoolean("stream",false).commit();
        waitCool();
        String oversize="";
        try{s.generate(a,"Hello",8193,false,"",new JSONArray());}
        catch(Exception ex){oversize=String.valueOf(ex.getMessage());}
        require(oversize.contains("Use 1 to 8192"),"Oversized request was not rejected: "+oversize);
        report.putString("oversize_rejection",oversize);

        practicalTrain(a);
        report.putLong("cool_wait_ms",coolWaitMs);
        report.putString("practical_done","true");
    }
    private void practicalTrain(JSONObject a) throws Exception {
        if (a==null) throw new AssertionError("No active model for training");
        String id=a.getString("id");
        // LoRA training on the authentic checkpoint using a model-formatted
        // instruction row (input_ids from the actual chat template).
        JSONArray trainMessages=new JSONArray("[{\"role\":\"user\",\"content\":\"Say hello.\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]");
        JSONObject trainRender=s.renderChat(a,trainMessages,false);
        JSONArray row=trainRender.getJSONArray("ids");
        int seq=row.length()-1;
        require(seq>=1 && seq<=64,"Android training sequence out of range: "+seq);
        String jsonl=new JSONObject().put("input_ids",row).toString()+"\n";
        report.putInt("train_seq",seq);
        report.putString("train_row_ids",row.toString());
        trainUI(jsonl,seq,1,4,0.001,"Train LoRA");
        complete("train");
        require(s.completed.contains("Step 1 "),s.completed);
        require(s.completed.contains("losses ["),s.completed);
        report.putString("train_step1",s.completed);
        String checkpoint=s.prefs.getString("checkpoint:"+id,"");
        require(!checkpoint.isEmpty(),"No training checkpoint recorded");
        File ck=new File(checkpoint);
        report.putString("train_checkpoint",checkpoint);
        for(String f:new String[]{"adapter_model.safetensors","adapter_config.json","android.json"})
            require(new File(ck,f).isFile(),"Missing checkpoint file "+f);
        String[] listed=ck.list();
        report.putString("train_checkpoint_files",java.util.Arrays.toString(listed));
        trainUI(jsonl,seq,1,4,0.001,"Resume latest LoRA");
        complete("resume");
        require(s.completed.contains("Step 2 "),s.completed);
        report.putString("train_step2_resume",s.completed);
        String checkpoint2=s.prefs.getString("checkpoint:"+id,"");
        require(!checkpoint2.isEmpty(),"No resumed checkpoint recorded");
        StringBuilder files=new StringBuilder();
        for(String f:new String[]{"adapter_model.safetensors","adapter_config.json","android.json"}){
            File item=new File(checkpoint2,f);
            require(item.isFile(),"Missing resumed checkpoint file "+f);
            files.append(f).append("=").append(item.length()).append(" ");
        }
        report.putString("train_resumed_checkpoint",checkpoint2);
        report.putString("train_resumed_files",files.toString().trim());
        runOnMainSync(()->activity.show(3));
        capture("practical_train.png");
        s.release();
    }
    private void probeTrain() throws Exception {
        pick("000000000006",true);
        JSONObject a=s.activeModel;
        require(a!=null,"No active model after SmolLM2 import");
        String id=a.getString("id");
        JSONArray base=new JSONArray("[1,9690,198,2683,359,253,5356,5646,11173,3365,3511,308,34519,28,7018,411,407,19712,8182,2,198,1,4093,198,36218,33662,30,2,198,1,520,9531,198,19556,17,2,198]");
        int seq=Math.max(1,Math.min(64,probeSeq));
        JSONArray row=new JSONArray();
        for(int i=0;i<=seq;i++)row.put(i<base.length()?base.getInt(i):2);
        JSONObject out=new JSONObject().put("seq",seq).put("rank",probeRank);
        report.putString("probe_request",out.toString());
        File dir=new File(new File(getTargetContext().getFilesDir(),"models"),id);
        File dest=new File(new File(getTargetContext().getFilesDir(),"checkpoints"),"probe-"+System.currentTimeMillis());
        java.nio.file.Files.createDirectories(dest.getParentFile().toPath());
        ActivityManager.MemoryInfo mi=s.memory();
        JSONObject request=new JSONObject().put("op","lora").put("model",dir.getAbsolutePath())
            .put("batch",1).put("sequence",seq).put("lr",0.001).put("rank",probeRank)
            .put("steps",1).put("microbatches",1).put("output",dest.getAbsolutePath())
            .put("ids",row).put("availableBytes",Math.max(0,mi.availMem-mi.threshold))
            .put("expectedPackage",id).put("profile",true);
        waitCool();
        long started=SystemClock.elapsedRealtime();
        String raw=Native.raw(request);
        report.putDouble("probe_seconds",(SystemClock.elapsedRealtime()-started)/1000.0);
        JSONObject reply=new JSONObject(raw);
        report.putString("probe_error",reply.optString("error",""));
        JSONObject profile=reply.optJSONObject("profile");
        if(profile!=null){
            report.putString("probe_wall",String.valueOf(profile.optDouble("executeWallSeconds",-1)));
            report.putString("probe_trace",String.valueOf(profile.optJSONObject("traceSummary")));
            JSONObject after=profile.optJSONObject("after");
            if(after!=null)report.putString("probe_after_memory",String.valueOf(after.optJSONObject("memory")));
        }
        if(reply.has("result")){
            JSONObject result=reply.getJSONObject("result");
            report.putString("probe_result","losses="+result.optJSONArray("losses")+" step="+result.optInt("optimizerStep"));
        }
        report.putString("probe_keys",reply.names()==null?"":reply.names().toString());
    }
    @Override public void onStart(){
        int result=0;
        try{
            activity=(MainActivity)startActivitySync(new Intent(getTargetContext(),MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            s=activity.state;
            waitFor(()->s.loaded && s.diagnostics!=null && !s.busy());
            report.putString("device",s.diagnostics.getJSONArray("devices").getJSONObject(0).getString("name"));
            require(s.diagnostics.getBoolean("ready"),s.message);
                        if (practical) {
                practicalRun();
                finish(-1,report);return;
            }
            if (!lxix.isEmpty()) {
                lxixRun();
                finish(-1,report);return;
            }
            if (!lxxiii.isEmpty()) {
                new LxxiiiCheck(this).run(lxxiii);
                finish(-1,report);return;
            }
            if (!lxxx.isEmpty()) {
                new LxxxCheck(this).run(lxxx);
                finish(-1,report);return;
            }
            if (!lxxiv.isEmpty()) {
                boolean routeApplied=!diagnosticAttentionRoute.isEmpty();
                boolean projectionRouteApplied=!diagnosticProjectionRoute.isEmpty();
                try{
                    applyDiagnosticAttentionRoute();
                    applyDiagnosticProjectionRoute();
                    new LxxivCheck(this).run(lxxiv);
                }finally{
                    if(routeApplied)resetDiagnosticAttentionRoute();
                    if(projectionRouteApplied)resetDiagnosticProjectionRoute();
                }
                finish(-1,report);return;
            }
            if (!lxxii.isEmpty()) {
                lxxiiRun();
                finish(-1,report);return;
            }
            if (lxviii) {
                lxviiiRun();
                finish(-1,report);return;
            }
            if (probe) {
                probeTrain();
                finish(-1,report);return;
            }
            if (trainOnly) {
                pick("000000000006",true);
                JSONObject a=s.activeModel;
                require(a!=null,"No active model after SmolLM2 import");
                require(a.getBoolean("chatTemplate"),"SmolLM2 chat template not detected");
                report.putString("package_meta",a.toString());
                runOnMainSync(()->activity.show(1));
                practicalTrain(a);
                report.putLong("cool_wait_ms",coolWaitMs);
                report.putString("practical_train_done","true");
                finish(-1,report);return;
            }
            if(scaled) {
                pick("000000000003");
                s.prefs.edit().putBoolean("stream",true).commit();
                report.putLong("bytes",s.activeModel.getLong("bytes"));
                act(2,"Generate","2");complete("streamed");capture("scaled.png");
                s.prefs.edit().putBoolean("stream",false).commit();
                s.submit("Release",s::release);complete("release");
                finish(-1,report);return;
            }
            pick("000000000001");
            require(!s.activeModel.optBoolean("chatTemplate",false),"Fixture must stay on the raw completion path");
            report.putString("raw_template_note",s.activeModel.optString("templateNote"));
            act(2,"Generate","5");complete("generate");capture("chat.png");
            act(3,"Train LoRA","1");complete("train");require(s.completed.contains("Step 1 "),s.message);
            act(3,"Resume latest LoRA","1");complete("resume");require(s.completed.contains("Step 2 "),s.message);
            capture("train.png");
            int acks=s.cancelAcknowledgements;
            act(2,"Generate","12");
            waitFor(()->s.active!=0 && s.executing);
            runOnMainSync(()->{activity.refreshStop();activity.stop.performClick();});
            waitFor(()->!s.busy());
            require(s.cancelAcknowledgements>acks,s.message);
            report.putString("stop",s.completed);
            pick("000000000002");
            long bytes=s.activeModel.getLong("bytes");require(bytes>64L*1024*1024,"Expected large model");
            report.putLong("bytes",bytes);
            act(2,"Generate","2");complete("large");capture("large.png");
            s.prefs.edit().putBoolean("stream",true).commit();
            act(2,"Generate","2");complete("streamed");
            s.prefs.edit().putBoolean("stream",false).commit();
            runOnMainSync(()->activity.recreate());
            SystemClock.sleep(900);
            require(s.readActive()!=null && !s.busy(),"Selection lost");
            s.submit("Release",s::release);complete("release");
            require(s.readActive()==null,"Session still selected");
            // Long-context fixture: the Studio range must cover the old 64-token
            // boundary and scale to the model context instead of a 32-token cap.
            pick("000000000004");
            JSONObject lc=s.activeModel;
            require(lc.has("context") && lc.getInt("context")==512,"Missing imported model context");
            require(RuntimeState.generationLimit(lc)==512,"Unexpected Studio generation limit");
            report.putInt("context",lc.getInt("context"));
            report.putInt("limit",RuntimeState.generationLimit(lc));
            act(2,"Generate","62");complete("tokens64");
            require(s.completed.contains("62 output tokens"),s.completed);
            require(s.activeModel.has("context") && s.activeModel.getInt("context")==512,"Context lost after generation");
            act(2,"Generate","126");complete("tokens128");
            require(s.completed.contains("126 output tokens"),s.completed);
            act(2,"Generate","254");complete("tokens256");
            require(s.completed.contains("254 output tokens"),s.completed);
            act(2,"Generate","510");complete("tokens512");
            require(s.completed.contains("510 output tokens"),s.completed);
            s.prefs.edit().putBoolean("stream",true).commit();
            act(2,"Generate","510");complete("streamed512");
            require(s.completed.contains("510 output tokens"),s.completed);
            s.prefs.edit().putBoolean("stream",false).commit();
            String rejectedMsg="";boolean rejected=false;
            try{s.generate(lc,"Once upon",513,false);}
            catch(java.io.IOException ex){rejectedMsg=String.valueOf(ex.getMessage());rejected=rejectedMsg.contains("Use 1 to 512");}
            require(rejected,"Oversized generation request was not rejected: "+rejectedMsg);
            String overMsg="";boolean overContext=false;
            try{s.generate(lc,"Once upon a time little",510,false);}
            catch(Exception ex){overMsg=String.valueOf(ex.getMessage());overContext=overMsg.contains("Prompt and output exceed 512 tokens (model context");}
            require(overContext,"Prompt plus output beyond context was not rejected: "+overMsg);
            report.putString("rejected",rejectedMsg);
            report.putString("overContext",overMsg);
            s.submit("Release",s::release);complete("release");
            require(s.readActive()==null,"Session still selected");
            // EOS fixture: the greedy first token equals config eos_token_id.
            pick("000000000005");
            act(2,"Generate","5");complete("eos");
            require(s.completed.contains("1 output tokens"),s.completed);
            s.submit("Release",s::release);complete("release");
            require(s.readActive()==null,"Session still selected");
            result=-1;
        } catch(Throwable t){report.putString("failure",android.util.Log.getStackTraceString(t));}
        finish(result,report);
    }
}
