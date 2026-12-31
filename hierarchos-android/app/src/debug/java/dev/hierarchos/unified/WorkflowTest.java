package dev.hierarchos.unified;

import android.app.Instrumentation;
import android.content.Intent;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.*;
import android.widget.*;
import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.BooleanSupplier;
import org.json.*;

/** Bounded, in-package device test. Requires an explicitly selected scaled Qwen2 fixture. */
public final class WorkflowTest extends Instrumentation {
    private RuntimeState state;
    private MainActivity activity;
    private String id, fixtures, coherentFixtures, hybridFixtures;
    private JSONObject model;
    private final JSONObject result=new JSONObject();
    private static final String SAMPLE="word1 word2 word3 word4 word7";

    @Override public void onCreate(Bundle args) {
        super.onCreate(args);
        id=args.getString("selected","");
        fixtures=args.getString("fixtures","");
        hybridFixtures=args.getString("hybridFixtures","");
        coherentFixtures=args.getString("coherentFixtures","");
        checkQualificationSummary();
        start();
    }

    private static void check(boolean ok,String message) {
        if(!ok)throw new AssertionError(message);
    }

    /**
     * The recorded status is derived, so it can be wrong in the way a constant
     * cannot be. Recount the bundled inventory independently of the derivation
     * and require the summary to agree before any fixture work starts.
     */
    private void checkQualificationSummary() {
        try{
            RuntimeState s=RuntimeState.get(getTargetContext());
            await(()->s.matrix!=null);
            JSONObject q=s.qualification();
            JSONArray rows=s.matrix.getJSONArray("android_receipt_rows");
            int qualified=0, current=0;
            for(int i=0;i<rows.length();i++){
                JSONObject row=rows.optJSONObject(i);
                if(row==null||!"CURRENT-SOURCE".equals(row.optString("applicability")))continue;
                current++;
                if(row.optBoolean("qualified",false))qualified++;
            }
            check(q.getInt("currentQualified")==qualified,
                "qualified count "+q.getInt("currentQualified")+" != "+qualified);
            check(q.getInt("currentSource")==current,
                "current-source count "+q.getInt("currentSource")+" != "+current);
            check(qualified<=current,"qualified exceeds current-source rows");
            check(q.getString("headline").startsWith(String.valueOf(qualified)),
                "headline does not lead with the qualified count: "+q.getString("headline"));
            check(!q.getString("headline").contains("pending"),
                "headline still asserts a pending state: "+q.getString("headline"));
        }catch(JSONException e){throw new AssertionError("qualification summary: "+e);}
    }

    private static void await(BooleanSupplier done) {
        long deadline=SystemClock.elapsedRealtime()+20000;
        while(!done.getAsBoolean()){
            check(SystemClock.elapsedRealtime()<deadline,"job timed out");
            SystemClock.sleep(4);
        }
    }

    private void click(View view,String label) {
        if(view instanceof Button b && label.contentEquals(b.getText())){
            check(b.isEnabled() && b.performClick(),label+" disabled");
            clicked=true;
        }else if(view instanceof ViewGroup group){
            for(int i=0;!clicked && i<group.getChildCount();i++)click(group.getChildAt(i),label);
        }
    }
    private boolean clicked;
    private long submitButton(int tab,String label,String count) {
        runOnMainSync(()->{
            activity.form.put("Prompt or token IDs","word1 word2");
            activity.form.put("New tokens",count);
            activity.form.put("Text or token IDs (overrides file)",SAMPLE);
            activity.form.put("Steps",count);
            activity.show(tab);
            clicked=false;
            click(activity.body,label);
        });
        check(clicked,"missing "+label);
        Map<Long,String> pending=state.queue();
        check(pending.size()==1 && pending.containsValue(label),"unexpected queue "+pending);
        return pending.keySet().iterator().next();
    }

    private void stream() throws Exception {
        long start=SystemClock.elapsedRealtime();
        long job=submitButton(2,"Generate","32");
        JSONArray events=new JSONArray(),frames=new JSONArray();
        result.put("events",events).put("frames",frames).put("generationId",job);
        int count=0;
        String last="";
        while(state.busy()){
            long elapsed=SystemClock.elapsedRealtime()-start;
            check(elapsed<20000,"generation timed out");
            String raw=state.progressFor(job);
            if(!raw.isEmpty()){
                JSONObject progress=new JSONObject(raw);
                JSONArray tokens=progress.optJSONArray("tokens");
                if(tokens!=null && tokens.length()>count){
                    count=tokens.length();
                    events.put(progress.put("ms",elapsed));
                }
            }
            final String[] current={""};
            runOnMainSync(()->{
                if(state.active==job && activity.live!=null && activity.live.isShown())
                    current[0]=activity.live.getText().toString();
            });
            if(current[0].startsWith("Streaming") && !last.equals(current[0])){
                last=current[0];
                frames.put(new JSONObject().put("ms",SystemClock.elapsedRealtime()-start).put("view",last));
            }
            SystemClock.sleep(8);
        }
        result.put("completionMs",SystemClock.elapsedRealtime()-start).put("generation",state.completed)
                .put("binding",state.readActive());
        check(state.completed.contains("Generate completed") && id.equals(state.readActive().getString("id")),
              state.completed);
    }

    private List<String> checkpoints(){
        String[] list=new File(getTargetContext().getFilesDir(),"checkpoints").list();
        if(list==null)return List.of();
        Arrays.sort(list);
        return Arrays.asList(list);
    }

    private void cancel(boolean training) throws Exception {
        List<String> before=checkpoints();
        String key="resume:"+id;
        String prior=state.prefs.getString(key,"");
        int acknowledgements=state.cancelAcknowledgements;
        long active=training?submitButton(3,"Full training","4"):submitButton(2,"Generate","32");
        JSONObject row=new JSONObject().put("active",active).put("model",id)
                .put("input",training?SAMPLE:"word1 word2").put("requested",training?4:32)
                .put("availableBytes",state.memory().availMem).put("reserveBytes",1024L*Library.MB);
        result.put(training?"cancelTraining":"cancelGeneration",row);
        AtomicBoolean ran=new AtomicBoolean();
        if(!training){
            long gen=state.submit("Generate",()->{ran.set(true);return state.generate(model,"word1",2);});
            long train=state.submit("Rank-2 LoRA",()->{ran.set(true);return state.train(model,SAMPLE,1,4,1,.0001,true,false);});
            long t=SystemClock.elapsedRealtimeNanos();
            check(state.cancel(gen) && state.cancel(train) && !state.cancel(train),"queue cancellation");
            row.put("queuedGeneration",gen).put("queuedTraining",train)
               .put("removeBothUs",(SystemClock.elapsedRealtimeNanos()-t)/1000);
            check(state.queue().size()==1 && state.queue().containsKey(active),"unrelated queue change");
        }
        check(!state.cancelActive(active+1),"stale stop affected another job");
        // Native.progress carries the job ID. A nonempty loss list is published
        // only after train_step returns. A token is published by the stream callback.
        String field=training?"losses":"tokens";
        String[] observed={null};
        long[] clickNs={0};
        await(()->{
            runOnMainSync(()->{
                View view=activity.getWindow().getDecorView().findViewWithTag("stop-active-job");
                if(!(view instanceof Button control) || !control.isEnabled()
                        || !control.getText().toString().startsWith("Stop #"+active+" "))return;
                String raw=state.progressFor(active);
                if(raw.isEmpty())return;
                try{
                    JSONArray values=new JSONObject(raw).optJSONArray(field);
                    if(values==null || values.length()==0 || values.length()>=(training?4:32))return;
                }catch(JSONException invalid){return;}
                if(state.active!=active)return;
                observed[0]=raw;
                clickNs[0]=SystemClock.elapsedRealtimeNanos();
                if(!control.performClick())clickNs[0]=0;
            });
            return observed[0]!=null || !state.busy();
        });
        row.put("requestedNs",clickNs[0]);
        if(clickNs[0]==0)row.put("outcome",state.completed);
        check(clickNs[0]!=0,"job completed before active Stop: "+state.completed);
        JSONObject progress=new JSONObject(observed[0]);
        row.put("before",progress).put("beforeCount",progress.getJSONArray(field).length());
        long t=clickNs[0];
        await(()->!state.busy());
        long acknowledged=SystemClock.elapsedRealtimeNanos();
        row.put("outcome",state.completed).put("acknowledgedNs",acknowledged);
        JSONObject terminal=new JSONObject(state.progressFor(active));
        row.put("terminal",terminal).put("finalCount",terminal.getJSONArray(field).length());
        check(state.active==0 && state.queue().isEmpty(),"worker did not release the job");
        check(!state.cancel(active),"cancel after terminal state");
        row.put("ackUs",(acknowledged-t)/1000)
           .put("depth",state.queue().size()).put("queuedBodyRan",ran.get())
           .put("newAcknowledgements",state.cancelAcknowledgements-acknowledgements);
        check(state.completed.contains("cancelled") && !ran.get() &&
              state.cancelAcknowledgements-acknowledgements==(training?1:3),"incorrect stop "+state.completed);
        check(before.equals(checkpoints()) && prior.equals(state.prefs.getString(key,"")),"checkpoint changed");
        row.put("checkpointIndexUnchanged",true);
    }

    private void train(String label,int step) throws Exception {
        long job=submitButton(3,label,"1");
        await(()->!state.busy());
        result.put(label,state.completed);
        check(state.completed.startsWith("#"+job+" "+label+" completed"),state.completed);
        File folder=new File(state.prefs.getString("checkpoint:"+id,""));
        JSONObject receipt=new JSONObject(new String(Files.readAllBytes(new File(folder,"android.json").toPath()), java.nio.charset.StandardCharsets.UTF_8));
        check(receipt.getInt("optimizerStep")==step,"wrong step");
        result.put(label+"Receipt",receipt).put(label+"Path",folder.getAbsolutePath());
    }

    private void verifyArchive() throws Exception {
        File root=new File(state.prefs.getString("checkpoint:"+id,""));
        File file=File.createTempFile("workflow-", ".zip",getTargetContext().getCacheDir());
        Library.export(getTargetContext(),root,android.net.Uri.fromFile(file));
        int count=0;
        try(java.util.zip.ZipFile zip=new java.util.zip.ZipFile(file);
            java.util.stream.Stream<java.nio.file.Path> paths=Files.walk(root.toPath())){
            for(java.nio.file.Path p:(Iterable<java.nio.file.Path>)paths::iterator){
                if(!Files.isRegularFile(p))continue;
                String name=root.toPath().relativize(p).toString();
                try(java.io.InputStream input=zip.getInputStream(zip.getEntry(name))){
                    byte[] bytes=new byte[8192];
                    java.security.MessageDigest hash=java.security.MessageDigest.getInstance("SHA-256");
                    for(int n;(n=input.read(bytes))!=-1;) hash.update(bytes,0,n);
                    byte[] expected=java.security.MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(p));
                    check(Arrays.equals(hash.digest(),expected),"ZIP content mismatch");
                }
                count++;
            }
            check(count>0 && count==zip.size(),"ZIP inventory mismatch");
        }
        result.put("archive",file.getAbsolutePath()).put("archiveMatches",count);
    }

    private void recreateDuringJob() throws Exception {
        ActivityMonitor monitor=addMonitor(MainActivity.class.getName(),null,false);
        try {
            long job=submitButton(2,"Generate","32");
            await(()->state.active==job || !state.busy());
            check(state.active==job,"no active job at recreation");
            runOnMainSync(activity::recreate);
            MainActivity next=(MainActivity)monitor.waitForActivityWithTimeout(5000);
            check(next!=null && next!=activity && next.state==state,"missing recreated activity");
            activity=next;
            await(()->!state.busy());
            check(state.completed.startsWith("#"+job+" Generate completed") && id.equals(state.readActive().getString("id"))
                    && next.tab==2 && "word1 word2".equals(next.form.get("Prompt or token IDs")),"lost state after recreation");
            result.put("recreatedJob",job).put("recreatedResult",state.completed);
        }finally{removeMonitor(monitor);}
    }

    private android.net.Uri sample(String file){
        return android.net.Uri.parse("content://"+getTargetContext().getPackageName()+".samples/"+fixtures+"/"+file);
    }
    private void fromFile(String override) {
        runOnMainSync(()->{
            activity.form.put("Text or token IDs (overrides file)",override);
            activity.form.put("Steps","1");
            activity.show(3);
            clicked=false;
            click(activity.body,"Full training");
        });
        check(clicked,"missing training button");
    }
    private void extended() throws Exception {
        check(fixtures.matches("[a-f0-9]{12}"),"invalid fixture directory");
        RuntimeState.requireMemory(false,1024L*Library.MB);
        for(boolean low:new boolean[]{false,true}){
            try{
                RuntimeState.requireMemory(low,1024L*Library.MB-(low?0:1));
                throw new AssertionError("memory gate missed");
            }catch(java.io.IOException ok){result.put("memoryRefused"+low,ok.getMessage());}
        }
        runOnMainSync(()->activity.onActivityResult(42,-1,new Intent().setData(sample("sample.txt"))));
        await(()->!state.busy());
        // Accept the original test sample and a distinct file-only sentinel.
        boolean sentinel = "word3 word1 word4 word2 word7".equals(state.dataset);
        check(sentinel || SAMPLE.equals(state.dataset),state.completed);
        String expectedIds = sentinel ? "[3,1,4,2,7]" : "[1,2,3,4,7]";
        result.put("fileTokenIds",expectedIds);
        result.put("dataset",state.completed);
        List<String> before=checkpoints();
        fromFile("word1");
        await(()->!state.busy());
        result.put("failedTraining",state.completed);
        check(state.completed.contains("Full training failed") && before.equals(checkpoints()),state.completed);
        ActivityMonitor monitor=addMonitor(MainActivity.class.getName(),null,false);
        try{
            fromFile("");
            await(()->state.active!=0 || !state.busy());
            long job=state.active;
            check(job!=0,"missed active training");
            runOnMainSync(activity::recreate);
            MainActivity next=(MainActivity)monitor.waitForActivityWithTimeout(5000);
            check(next!=null && next!=activity && next.state==state,"lost training activity");
            activity=next;
            await(()->!state.busy());
            check(state.completed.startsWith("#"+job+" Full training completed") && next.tab==3,state.completed);
            File checkpoint=new File(state.prefs.getString("checkpoint:"+id,""),"android.json");
            JSONObject meta=new JSONObject(new String(Files.readAllBytes(checkpoint.toPath()),java.nio.charset.StandardCharsets.UTF_8));
            check(expectedIds.equals(meta.getJSONArray("ids").toString()),"training did not use imported tokens");
            check(id.equals(state.readActive().getString("id")),"package changed during file training");
            result.put("datasetTraining",meta).put("trainedAfterRecreation",state.completed);
            check(meta.getInt("optimizerStep")==1 && meta.getInt("batch")==1 && meta.getInt("sequence")==4,"wrong geometry");
            verifyArchive();
        }finally{removeMonitor(monitor);}
        runOnMainSync(()->activity.onActivityResult(41,-1,new Intent().setData(sample("config.json"))));
        await(()->!state.busy());
        check(state.completed.contains("Import failed") && id.equals(state.readActive().getString("id")),state.completed);
        result.put("failedImport",state.completed);
        android.content.ClipData files=android.content.ClipData.newRawUri("config",sample("config.json"));
        for(String name:List.of("tokenizer.json","model.safetensors"))
            files.addItem(new android.content.ClipData.Item(sample(name)));
        JSONObject prior=new JSONObject(state.prefs.getString("model:"+id,"{}"));
        try{
            runOnMainSync(()->{
                synchronized(state){
                    Intent pick=new Intent();
                    pick.setClipData(files);
                    activity.onActivityResult(41,-1,pick);
                    state.submit("Generate",()->state.generate(model,"word1",1));
                }
            });
            await(()->!state.busy());
            JSONObject selected=state.readActive();
            result.put("staleJob",state.completed).put("imported",selected);
            check("gpt2".equals(selected.getString("architecture")) &&
                    state.completed.contains("changed since submission"),state.completed);
            long loading=state.submit("Generate",()->state.generate(selected,"Hello Android",4));
            await(()->state.progressFor(loading).contains("loading") || !state.busy());
            result.put("loading",state.progressFor(loading));
            check(state.cancel(loading),"missed loading");
            await(()->!state.busy());
            result.put("cancelLoading",state.completed);
            check(state.completed.contains("cancelled"),state.completed);
            runOnMainSync(()->{
                activity.form.put("Prompt or token IDs","Hello Android");
                activity.form.put("New tokens","4");
                activity.show(2);
                clicked=false;
                click(activity.body,"Generate");
            });
            check(clicked,"missing Generate");
            JSONArray events=new JSONArray();
            result.put("genuineEvents",events);
            String last="";
            long deadline=SystemClock.elapsedRealtime()+20000;
            while(state.busy()){
                check(SystemClock.elapsedRealtime()<deadline,"timed out");
                String progress=state.progressFor(state.active);
                if(!progress.equals(last) && progress.contains("tokens")){
                    events.put(new JSONObject(progress));
                    last=progress;
                }
                SystemClock.sleep(2);
            }
            result.put("genuineResult",state.completed).put("genuineActive",state.readActive());
            check(state.completed.contains("Generate completed"),state.completed);
            if(!hybridFixtures.isEmpty()){
                fixtures=hybridFixtures;
                check(fixtures.matches("[a-f0-9]{12}"),"invalid hybrid directory");
                android.content.ClipData alt=android.content.ClipData.newRawUri("config",sample("config.json"));
                for(String name:List.of("tokenizer.json","model.safetensors"))
                    alt.addItem(new android.content.ClipData.Item(sample(name)));
                runOnMainSync(()->{ Intent pick=new Intent(); pick.setClipData(alt); activity.onActivityResult(41,-1,pick); });
                await(()->!state.busy());
                JSONObject hybrid=state.readActive();
                check("olmo_hybrid".equals(hybrid.getString("architecture")),state.completed);
                state.submit("Generate",()->state.generate(hybrid,"word1 word2",3));
                await(()->!state.busy());
                result.put("hybridGeneration",state.completed).put("hybridPackage",state.readActive());
                check(state.completed.contains("Generate completed") && state.activeModel.optBoolean("cacheEligible")
                    && state.activeModel.optBoolean("recurrentLayers"),state.completed);
                state.submit("Full training",()->state.train(hybrid,"1,9,9,17,7",1,4,1,0.0001,false,false));
                await(()->!state.busy());
                result.put("hybridTraining",state.completed);
                check(state.completed.contains("Full training completed"),state.completed);
            }
            if(!coherentFixtures.isEmpty()){
                fixtures=coherentFixtures;
                check(fixtures.matches("[a-f0-9]{12}"),"invalid coherent directory");
                android.content.ClipData alt=android.content.ClipData.newRawUri("config",sample("hierarchos_rust_config.json"));
                for(String name:List.of("tokenizer.json","model.safetensors"))
                    alt.addItem(new android.content.ClipData.Item(sample(name)));
                runOnMainSync(()->{
                    Intent pick=new Intent();
                    pick.setClipData(alt);
                    activity.onActivityResult(41,-1,pick);
                });
                await(()->!state.busy());
                result.put("coherentPackage",state.readActive());
                check("coherent-v9".equals(state.readActive().getString("architecture")),state.completed);
                runOnMainSync(()->{
                    activity.form.put("Prompt or token IDs","1,2");
                    activity.form.put("New tokens","4");
                    activity.form.put("ordered","true");
                    activity.show(2);
                    clicked=false;
                    click(activity.body,"Generate");
                });
                check(clicked,"missing coherent Generate");
                await(()->!state.busy());
                result.put("coherentGeneration",state.completed);
                check(state.completed.contains("Generate completed") && state.completed.contains("vulkan-portable-dot-v1"),
                    state.completed);
            }
        }finally{
            if(!state.busy())state.select(prior);
        }
        result.put("restored",state.readActive()).put("finalQueue",state.queue().size());
    }

    @Override public void onStart(){
        Bundle report=new Bundle();
        int status=0;
        try{
            activity=(MainActivity)startActivitySync(new Intent(getTargetContext(),MainActivity.class)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            state=activity.state;
            await(()->state.loaded && state.diagnostics!=null && !state.busy());
            model=state.readActive();
            check(model!=null && id.equals(model.getString("id")) && "qwen2".equals(model.getString("architecture"))
                    && model.getInt("tensors")==27,"select the scaled Qwen2 test package first");
            result.put("revision",state.build.getString("revision")).put("native",state.build.getString("native"))
                    .put("device",state.diagnostics).put("model",model);
            stream();
            cancel(false);
            long recovery=submitButton(2,"Generate","4");
            await(()->!state.busy());
            result.put("afterDecodeStop",state.completed);
            check(state.completed.startsWith("#"+recovery+" Generate completed"),state.completed);
            train("Rank-2 LoRA",1);
            cancel(true);
            train("Resume latest LoRA",2);
            train("Full training",1);
            verifyArchive();
            submitButton(2,"Generate","4");
            await(()->!state.busy());
            result.put("recovery",state.completed).put("depth",state.queue().size());
            check(state.completed.contains("Generate completed"),state.completed);
            recreateDuringJob();
            if(!fixtures.isEmpty())extended();
            status=-1;
        }catch(Throwable t){
            report.putString("failure",android.util.Log.getStackTraceString(t));
        }finally{
            report.putString("results",result.toString());
            finish(status,report);
        }
    }
}
