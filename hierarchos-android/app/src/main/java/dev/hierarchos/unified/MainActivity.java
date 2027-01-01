package dev.hierarchos.unified;

import android.app.Activity;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.*;
import android.text.InputType;
import android.view.*;
import android.widget.*;
import java.io.File;
import java.util.*;
import org.json.*;

public final class MainActivity extends Activity {
    private static final int BG=0xff10171a, PANEL=0xff1c272b, INK=0xffeff5f4,
        MUTED=0xffb4c5c8, MINT=0xff74d9c3, GOLD=0xffffce88;
    private static final boolean STUDIO=RuntimeState.STUDIO;
    private static final String[] PAGES=STUDIO
        ? new String[]{"Home","Models","Chat","Training","Device","Settings"}
        : new String[]{"Home","Models","Inference","Training","Device","Validation","Settings"};
    RuntimeState state;
    LinearLayout body,queue;
    ScrollView scroller;
    TextView status,live;
    // Persistent while a job controls the device: the queue rows are rebuilt
    // from native state, so the stop action must not depend on one of them
    // surviving a re-render.
    Button stop;
    private long displayedJob;

    Handler main=new Handler(Looper.getMainLooper());
    int tab, seen=-1;
    String librarySection="";
    android.app.AlertDialog confirmNewConversation;
    long lastGuard;
    // Training settings are owned by the single persisted RuntimeState
    // training configuration. This map is only a view over it for training
    // labels (so background harness code and EditTexts write one owner);
    // other form values stay activity-session state.
    final Map<String,String> form=new HashMap<String,String>(){
        @Override public String put(String k,String v){
            if(state!=null && RuntimeState.isTrainingSetting(k)) state.setTrainingValue(k,v);
            return super.put(k,v);
        }
        @Override public String getOrDefault(Object k,String d){
            if(state!=null && k instanceof String && RuntimeState.isTrainingSetting((String)k))
                return state.trainingValue((String)k);
            return super.getOrDefault(k,d);
        }
    };
    final Runnable tick=new Runnable(){
        public void run(){
            if(seen!=state.version){
                seen=state.version;
                if((tab!=2 && tab!=3) || !state.busy()) show(tab);
                status.setText(state.message);
                if(queue!=null)updateQueue();
            }
            refreshStop();
            // Any active native job publishes progress, including a lab job
            // that does not set the model-generation `executing` flag.
            if(state.active!=0) {
                if(live!=null) {
                    live.setVisibility(View.VISIBLE);
                    live.setText(progress());
                }
                // Production power dispatch must run while a job is active on
                // every page, not only while the Generate/Train editor owns a
                // live progress view. UI rendering stays gated on `live`.
                long now=android.os.SystemClock.elapsedRealtime();
                if(now-lastGuard>=250){
                    lastGuard=now;
                    android.os.PowerManager pm=getSystemService(android.os.PowerManager.class);
                    int thermal=pm==null?0:pm.getCurrentThermalStatus();
                    boolean lowBattery=false,charging=false;
                    try{
                        int battery=getSystemService(BatteryManager.class)
                            .getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY);
                        int bstatus=getSystemService(BatteryManager.class)
                            .getIntProperty(BatteryManager.BATTERY_PROPERTY_STATUS);
                        charging=bstatus==BatteryManager.BATTERY_STATUS_CHARGING
                            || bstatus==BatteryManager.BATTERY_STATUS_FULL;
                        lowBattery=battery<state.batteryReserve();
                    }catch(Exception ignored){}
                    // Production power dispatch: thermal, charging and low-battery
                    // policy and handlers live in RuntimeState.dispatchActivePowerEvent.
                    state.dispatchActivePowerEvent(thermal,lowBattery,charging,"os_power_manager");
                }
            }
            // A paused plan is cleared on a hard thermal/resource state, and
            // resumed only after the device stays at or below LIGHT for 15 s.
            if(state.active==0 && state.pausedPlan!=null){
                android.os.PowerManager pm=getSystemService(android.os.PowerManager.class);
                int thermal=pm==null?0:pm.getCurrentThermalStatus();
                boolean lowMemory=false,lowBattery=false;
                try{
                    android.app.ActivityManager.MemoryInfo info=state.memory();
                    int battery=getSystemService(BatteryManager.class)
                        .getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY);
                    lowMemory=info.lowMemory;
                    lowBattery=battery<state.batteryReserve();
                }catch(Exception ignored){}
                long now=android.os.SystemClock.elapsedRealtime();
                // Production paused-plan dispatch: configured cooldown at LIGHT
                // or lower, identity-checked automatic resume and clearing.
                state.dispatchPausedThermalEvent(thermal,lowMemory,lowBattery,now,state.cooldownMs(),"os_power_manager");
            } else state.clearThermalCooling();
            main.postDelayed(this,state.busy()?32:350);
        }
    };

    /**
     * Real ComponentCallbacks2 memory-pressure callback. Android delivers the
     * trim level here; RuntimeState.onMemoryPressure performs the production
     * release (deferred while a native job holds the job lock).
     */
    @Override public void onTrimMemory(int level){
        super.onTrimMemory(level);
        if(state!=null) state.onMemoryPressure(level);
    }

    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);
        state=RuntimeState.get(this);
        if(saved!=null){
            tab=saved.getInt("page");
            for(String key:saved.keySet()) if(key.startsWith("field-") && !RuntimeState.isTrainingSetting(key.substring(6)))
                form.put(key.substring(6),saved.getString(key));
        }
        LinearLayout root=column();
        root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v,w)->{
            Insets i=w.getInsets(WindowInsets.Type.systemBars()|WindowInsets.Type.displayCutout()|WindowInsets.Type.ime());
            v.setPadding(i.left+dp(18),i.top+dp(12),i.right+dp(18),i.bottom);
            return w;
        });
        text(root,STUDIO?"H I E R A R C H O S    /    S T U D I O":BuildConfig.DEBUG?"H I E R A R C H O S     /     D E V I C E   L A B":"H I E R A R C H O S     /     N A T I V E",12,MINT,true);
        status=text(root,state.message,14,MUTED,false);
        status.setMaxLines(3);status.setEllipsize(android.text.TextUtils.TruncateAt.END);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        HorizontalScrollView strip=new HorizontalScrollView(this);
        LinearLayout nav=new LinearLayout(this);
        if(STUDIO)root.addView(nav);else{strip.addView(nav);root.addView(strip);}
        for(int i=0;i<PAGES.length;i++){
            final int index=i;
            if(STUDIO && i==3 && getResources().getConfiguration().screenWidthDp<600){
                nav=new LinearLayout(this);
                root.addView(nav);
            }
            Button b=button(nav,PAGES[i],v->show(index));
            if(STUDIO){
                LinearLayout.LayoutParams cell=new LinearLayout.LayoutParams(0,-2,1);
                cell.setMargins(dp(2),dp(2),dp(2),dp(2));b.setLayoutParams(cell);
                b.setTextSize(14);b.setPadding(dp(3),0,dp(3),0);
            }
            b.setMinWidth(dp(74));
            b.setTag(i);
            b.setContentDescription(PAGES[i]);
        }
        scroller=new ScrollView(this);
        body=column(); body.setPadding(0,dp(10),0,dp(28));
        scroller.addView(body);
        root.addView(scroller,new LinearLayout.LayoutParams(-1,0,1));
        setContentView(root);
        show(tab);
        if(saved==null)labIntent(getIntent());
    }
    @Override protected void onNewIntent(Intent intent){super.onNewIntent(intent);setIntent(intent);labIntent(intent);}
    // Debug-only entry point for bounded native jobs driven by the lab harness.
    void labIntent(Intent intent){
        if(STUDIO || !BuildConfig.DEBUG || intent==null || !intent.hasExtra("labOp")) return;
        try{
            String op=intent.getStringExtra("labOp");
            JSONObject request=new JSONObject().put("op",op).put("model",intent.getStringExtra("labModel"));
            if(intent.hasExtra("labIds")){
                JSONArray ids=new JSONArray();
                for(String part:intent.getStringExtra("labIds").split(","))ids.put(Integer.parseInt(part.trim()));
                request.put("ids",ids);
            }
            if(intent.hasExtra("labBatch"))request.put("batch",Integer.parseInt(intent.getStringExtra("labBatch")));
            if(intent.hasExtra("labSequence"))request.put("sequence",Integer.parseInt(intent.getStringExtra("labSequence")));
            if(intent.hasExtra("labTokens"))request.put("newTokens",Integer.parseInt(intent.getStringExtra("labTokens")));
            if(intent.hasExtra("labSteps"))request.put("steps",Integer.parseInt(intent.getStringExtra("labSteps")));
            if(intent.hasExtra("labMicrobatches"))request.put("microbatches",Integer.parseInt(intent.getStringExtra("labMicrobatches")));
            if(intent.hasExtra("labRate"))request.put("lr",Double.parseDouble(intent.getStringExtra("labRate")));
            if(intent.hasExtra("labRank"))request.put("rank",Integer.parseInt(intent.getStringExtra("labRank")));
            if(intent.hasExtra("labMask")){
                JSONArray mask=new JSONArray();
                for(String part:intent.getStringExtra("labMask").split(","))mask.put(Double.parseDouble(part.trim()));
                request.put("mask",mask);
            }
            if(intent.hasExtra("labOutput"))request.put("output",intent.getStringExtra("labOutput"));
            if(intent.hasExtra("labStateOut"))request.put("stateOut",intent.getStringExtra("labStateOut"));
            if(intent.hasExtra("labStateIn"))request.put("stateIn",intent.getStringExtra("labStateIn"));
            if(intent.hasExtra("labProgress"))request.put("progressOut",intent.getStringExtra("labProgress"));
            if(intent.hasExtra("labContinue"))request.put("continue",true);
            if(intent.hasExtra("labBackend"))request.put("backend",intent.getStringExtra("labBackend"));
            if(intent.hasExtra("labHead"))request.put("headBackend",intent.getStringExtra("labHead"));
            if(intent.hasExtra("labTrace") && "coherent_train".equals(op)){
                File trace=new File(getCacheDir(),"trace-"+java.util.UUID.randomUUID()+".jsonl");
                request.put("traceFile",trace.getAbsolutePath());
            }
            if(intent.hasExtra("labCapture"))request.put("captureStages",true);
            if(intent.hasExtra("labOperands"))request.put("operands",true);
            if(intent.hasExtra("labFrontend"))request.put("hostOrderFrontend",true);
            if(intent.hasExtra("labCompare"))request.put("compareHeads",true);
            state.submit("Lab "+op,()->state.labRun(op,request));
        }catch(Exception ex){status.setText("Lab request rejected · "+ex.getMessage());}
    }
    // Real streaming: the native worker publishes token ids as they are
    // decoded. This renders that slot; it never replays a finished answer.
    String progress(){
        String raw=state.progressFor(state.active);
        if(raw==null || raw.isEmpty()){
            String current=state.message==null?"":state.message;
            if(STUDIO && !current.isEmpty()) return current;
            return STUDIO?"Starting…":"Starting the native job…";
        }
        try{
            JSONObject p=new JSONObject(raw);
            JSONArray tokens=p.optJSONArray("tokens");
            if(tokens!=null && tokens.length()>0){
                String text=p.optString("text","");
                if(STUDIO)return text+"\n\n"+tokens.length()+" tokens generated so far";
                return "Streaming  "+tokens.length()+" tokens\n"+text+"\n"+tokens;
            }
            if("prediction".equals(p.optString("phase")))return p.optString("text")+"\n"+p.optInt("tokens")+" tokens";
            if("hf_download".equals(p.optString("phase"))){
                String stage=p.optString("stage","checking");
                String file=p.optString("file","");
                if("download".equals(stage)){
                    long total=p.optLong("total",-1),done=p.optLong("done",0);
                    if(total>=0) return "Hugging Face download · "+p.optInt("filesDone",0)+"/"+p.optInt("filesTotal",0)
                        +" files · "+String.format(java.util.Locale.ROOT,"%.1f / %.1f MiB",done/1048576.,total/1048576.)+" · "+file;
                    return "Hugging Face download · "+p.optInt("filesDone",0)+"/"+p.optInt("filesTotal",0)
                        +" files · "+String.format(java.util.Locale.ROOT,"%.1f MiB",p.optLong("bytes",0)/1048576.)+" · "+file;
                }
                return "Hugging Face · "+file;
            }
            if(p.has("losses")) {
                long elapsed=state.activeStart==0?0:SystemClock.elapsedRealtime()-state.activeStart;
                JSONArray losses=p.optJSONArray("losses");
                int steps=losses==null?0:losses.length();
                double last=steps>0?losses.optDouble(steps-1,Double.NaN):Double.NaN;
                String tail="";
                if(steps>0){
                    StringBuilder lh=new StringBuilder();
                    for(int i=Math.max(0,steps-5);i<steps;i++){if(lh.length()>0)lh.append(", ");lh.append(String.format(java.util.Locale.ROOT,"%.4f",losses.optDouble(i)));}
                    tail="\nrecent losses  ["+lh+"]";
                }
                android.os.PowerManager pm=getSystemService(android.os.PowerManager.class);
                android.os.BatteryManager bm=getSystemService(android.os.BatteryManager.class);
                int thermal=pm==null?0:pm.getCurrentThermalStatus();
                int battery=bm==null?-1:bm.getIntProperty(android.os.BatteryManager.BATTERY_PROPERTY_CAPACITY);
                String rate=elapsed>0?String.format(java.util.Locale.ROOT,"%.2f steps/s",steps/(elapsed/1000.)):"0 steps/s";
                String ckpt=state.activeModel==null?"":state.prefs.getString("checkpoint:"+state.activeModel.optString("id"),"");
                String target=state.trainingConfig==null?"":state.trainingConfig.optString("steps","");
                String stepLine=STUDIO?("Training · step "+p.optInt("step")+(target.isEmpty()?"":" of "+target))
                    :("Training · step "+p.optInt("step"));
                return stepLine+" · "+rate+" · elapsed "+String.format(java.util.Locale.ROOT,"%.1f s",elapsed/1000.)
                    +"\nlast loss "+String.format(java.util.Locale.ROOT,"%.5f",last)+tail
                    +"\nthermal "+thermalName(thermal)+" · battery "+battery+"% · policy "+state.policyLabel()
                    +"\ncheckpoint "+(ckpt.isEmpty()?"none yet":"saved locally")+" · output folder "+(state.exportTree.isEmpty()?"not selected":state.exportTreeLabel());
            }
            if(p.has("estimatedBytes"))return STUDIO?"Checking memory · about "+(p.optLong("estimatedBytes")/1048576)+" MiB needed"
                :"Vulkan working estimate · "+(p.optLong("estimatedBytes")/1048576)+" MiB";
            if(p.has("bytes")) return STUDIO?"Importing dataset · "+(p.optLong("bytes")/1048576)+" MiB processed"
                :"Streaming dataset  ·  "+(p.optLong("bytes")/1048576)+" MiB scanned";
        }catch(Exception ignored){}
        if(STUDIO)return "Preparing local model…";
        return raw.length()>240?raw.substring(0,240)+"…":raw;
    }
    @Override protected void onStart(){super.onStart();main.post(tick);}
    @Override protected void onStop(){main.removeCallbacks(tick);if(STUDIO && !isChangingConfigurations())state.background();super.onStop();}
    @Override public void onBackPressed(){if(tab!=0){show(0);return;}super.onBackPressed();}
    @Override protected void onSaveInstanceState(Bundle b){
        super.onSaveInstanceState(b);
        b.putInt("page",tab);
        for(Map.Entry<String,String> e:form.entrySet())
            if(!RuntimeState.isTrainingSetting(e.getKey())) b.putString("field-"+e.getKey(),e.getValue());
    }
    int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
    LinearLayout column(){
        LinearLayout p=new LinearLayout(this);p.setOrientation(LinearLayout.VERTICAL);return p;
    }
    GradientDrawable surface(int color,int radius){
        GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));return d;
    }
    LinearLayout panel(String label){
        LinearLayout p=column();
        p.setBackground(surface(PANEL,18));p.setPadding(dp(16),dp(10),dp(16),dp(16));
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.bottomMargin=dp(12);
        body.addView(p,lp);text(p,label,14,MINT,true);return p;
    }
    TextView text(LinearLayout p,String msg,int size,int color,boolean bold){
        TextView t=new TextView(this);t.setText(msg);t.setTextColor(color);t.setTextSize(size);
        t.setPadding(0,dp(6),0,dp(6));t.setLineSpacing(dp(2),1);
        if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);
        p.addView(t);return t;
    }
    Button button(LinearLayout p,String label,View.OnClickListener action){
        Button b=new Button(this);b.setAllCaps(false);b.setText(label);b.setTextSize(15);
        b.setMinHeight(dp(48));b.setPadding(dp(12),dp(6),dp(12),dp(6));
        b.setEnabled(action!=null);b.setOnClickListener(action);
        b.setTextColor(action==null?MUTED:BG);b.setBackground(surface(action==null?0xff324247:MINT,14));
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(p.getOrientation()==LinearLayout.VERTICAL?-1:-2,-2);
        lp.setMargins(0,dp(6),dp(6),dp(6));p.addView(b,lp);return b;
    }
    EditText field(LinearLayout p,String label,String initial,boolean numeric){
        text(p,label,13,MUTED,false);
        EditText value=new EditText(this);value.setTextColor(INK);value.setTextSize(17);
        if(numeric)value.setInputType(InputType.TYPE_CLASS_NUMBER|InputType.TYPE_NUMBER_FLAG_DECIMAL);
        value.setText(form.getOrDefault(label,initial));value.setMinHeight(dp(48));
        value.setContentDescription(label);
        value.addTextChangedListener(new android.text.TextWatcher(){
            public void beforeTextChanged(CharSequence s,int a,int b,int c){}
            public void onTextChanged(CharSequence s,int a,int b,int c){form.put(label,s.toString());}
            public void afterTextChanged(android.text.Editable e){}
        });
        p.addView(value);return value;
    }
    void show(int page){
        int oldTab=tab; int keepScroll=scroller==null?0:scroller.getScrollY();
        tab=page; live=null; queue=null; stop=null;
        body.removeAllViews();
        for(int i=0;i<PAGES.length;i++){
            Button nav=getWindow().getDecorView().findViewWithTag(i);
            if(nav!=null){nav.setBackground(surface(i==tab?MINT:PANEL,18));nav.setTextColor(i==tab?BG:INK);}
        }
        if(page!=oldTab || page!=1) scroller.scrollTo(0,0);
        else if(keepScroll>0) scroller.post(()->scroller.scrollTo(0,keepScroll));
        text(body,tab==0?"On this device":PAGES[tab],26,INK,true);
        if(!state.loaded){text(body,state.message,16,MUTED,false);return;}
        try{
            switch(tab){
                case 0: home();break;
                case 1: library();break;
                case 2: case 3: editor(tab==3);break;
                case 4: diagnostics();break;
                case 5: if(STUDIO)settings();else validation();break;
                default: settings();
            }
        }catch(Exception ex){text(body,"Could not display details · "+ex.getMessage(),16,GOLD,false);}
    }
    String current(){return state.prefs.getString("selected","No model selected");}
    void home() throws Exception{
        if(STUDIO && !state.prefs.getBoolean("onboarded",false)){
            LinearLayout w=panel("WELCOME TO HIERARCHOS STUDIO");
            text(w,"Run and fine-tune AI models locally on this phone. Your models and data stay on this device unless you start a download.",16,INK,false);
            text(w,"1  Add a model — import files from storage or download a public Hugging Face model.\n2  Chat — choose a model and start a conversation.\n3  Fine-tune — import a JSONL dataset, pick LoRA or full training, and start.\n4  Export — choose an output folder to save SafeTensors models or LoRA adapters.",15,MUTED,false);
            button(w,"Import a local model",v->{librarySection="import";show(1);});
            button(w,"Download a model",v->{librarySection="download";show(1);});
            button(w,"Start a conversation",v->show(2));
            button(w,"Fine-tune a model",v->show(3));
            button(w,"Skip guide",v->{state.prefs.edit().putBoolean("onboarded",true).apply();show(0);});
            text(w,"You can reopen this guide from Settings.",13,MUTED,false);
        }
        LinearLayout p=panel("LOCAL COMPUTE");
        JSONObject gpu=null;
        JSONArray devices=state.diagnostics==null?null:state.diagnostics.optJSONArray("devices");
        if(devices!=null && devices.length()>0) gpu=devices.optJSONObject(0);
        if(gpu==null){
            text(p,state.diagnostics==null?"Checking this device…":"Local compute unavailable",23,INK,true);
            text(p,state.diagnostics==null?"The device check runs in the background.":"This device did not pass the compute check. See Device for details.",15,MUTED,false);
        }else{
            text(p,gpu.optString("name"),23,INK,true);
            if(STUDIO) text(p,gpu.optBoolean("admitted")?"Ready for local inference and training":"Not supported on this device"
                +"  ·  "+gpu.optInt("api")+"  ·  FP32",15,gpu.optBoolean("admitted")?MINT:GOLD,false);
            else text(p,String.format(Locale.ROOT,"Vulkan %s  ·  driver 0x%08x  ·  %s",
                gpu.optInt("api"),gpu.optLong("driver"),gpu.optBoolean("admitted")?"admitted":"blocked"),15,MUTED,false);
            if(!STUDIO)text(p,"Init "+(gpu.optBoolean("admitted")?"ADMITTED":"NOT ADMITTED")
                +"  ·  backend Vulkan FP32  ·  policy "+gpu.optString("policy","Experimental FP32 only"),15,INK,false);
        }
        boolean ready=state.diagnostics!=null && state.diagnostics.optBoolean("ready");
        if(!STUDIO) text(p,state.diagnostics==null?"Vulkan status  ·  probing…"
            :ready?"Vulkan compute ready  ·  arithmetic FP32 only"
            :"Vulkan compute unavailable  ·  jobs cannot run on this device",14,ready?MINT:GOLD,false);
        else if(state.diagnostics!=null) text(p,ready?"Compute check passed · inference and training can run":"Compute check failed · jobs cannot run",14,ready?MINT:GOLD,false);
        if(state.diagnostics!=null && !ready)
            text(p,"This device or driver did not pass the compute check. See the Device page for the reason. FP16 and quantized weights are not supported.",13,MUTED,false);
        text(p,String.format(Locale.ROOT,"%.1f GiB memory available  ·  %.1f GiB app storage free  ·  %s",
            state.memory().availMem/1073741824.,getFilesDir().getUsableSpace()/1073741824.,Build.MODEL),16,MUTED,false);
        p=panel("ACTIVE MODEL");
        JSONObject a=state.activeModel;
        if(a==null){
            text(p,"No model yet",18,INK,true);
            if(STUDIO) text(p,"Add a model to get started: import model files from storage or download a public Hugging Face model.",14,MUTED,false);
            if(STUDIO) button(p,"Open Models",v->show(1));
        }
        else{
            String weights=a.optString("weights");
            text(p,STUDIO?RuntimeState.modelDisplayName(a):a.optString("architecture")+"  ·  "+(weights.length()>=8?weights.substring(0,8):weights),18,INK,true);
            if(STUDIO) text(p,RuntimeState.architectureLabel(a.optString("architecture"))+" architecture  ·  FP32  ·  "+a.optInt("tensors")+" tensors  ·  "+(a.optBoolean("loaded",false)?"loaded in memory":"not loaded"),14,MUTED,false);
            else text(p,"Checkpoint  "+a.optString("config")+"\nTensors  "+a.optInt("tensors")
                +"  ·  Precision  "+a.optString("precision","FP32")+"\nBackend  "+a.optString("backend","unknown"),14,MUTED,false);
            if(!STUDIO && a.has("cacheEligible") && state.build.optString("native").equals(a.optString("native"))){
                String cache=a.optBoolean("cacheEligible")
                    ? (a.optBoolean("recurrentLayers")?"Cache eligible · recurrent state":"Cache eligible · attention")
                    : "Cached generation unavailable for this graph";
                text(p,cache,14,MUTED,false);
            }
            if(!STUDIO)text(p,a.optBoolean("qualified")?"QUALIFIED":"EXPERIMENTAL  ·  no strict external parity",14,a.optBoolean("qualified")?MINT:GOLD,true);
            if(!STUDIO) button(p,"Open library",v->show(1));
            if(STUDIO){ button(p,"Open Models",v->show(1)); button(p,"Start a chat",v->show(2)); }
        }
        if(!STUDIO && a==null) button(p,"Open library",v->show(1));
        p=panel("RECENT ACTIVITY");text(p,state.recent.isEmpty()?"No recent jobs yet.":state.recent,15,MUTED,false);
    }
    void library() throws Exception{
        LinearLayout importPanel=panel("IMPORT A MODEL");
        LinearLayout p=importPanel;
        if(STUDIO) text(p,"Choose model.safetensors (or model.safetensors.index.json with its .safetensors shards), tokenizer.json, one config.json and, if present, tokenizer_config.json. Files are copied to private storage and verified before use. Sharded models are supported.",15,MUTED,false);
        else text(p,"Select model.safetensors (up to 64 MiB), tokenizer.json and either config.json or hierarchos_rust_config.json.",15,MUTED,false);
        if(STUDIO) text(p,"After you select a model, open Chat to load it with your first message, or open Training to prepare fine-tuning.",13,MUTED,false);
        button(p,STUDIO?"Import model files":"Import three files",v->{
            Intent pick=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*").addCategory(Intent.CATEGORY_OPENABLE)
                .putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true);
            startActivityForResult(pick,41);
        }).setEnabled(!state.busy());
        final LinearLayout[] downloadFocus=new LinearLayout[1];
        final EditText[] repoFocus=new EditText[1];
        if(STUDIO){
            LinearLayout hf=panel("DOWNLOAD FROM HUGGING FACE");
            downloadFocus[0]=hf;
            EditText repoField=field(hf,"Hugging Face repository","",false);
            repoFocus[0]=repoField;
            EditText revField=field(hf,"Revision (optional)","",false);
            text(hf,"Enter a public model such as owner/model. Studio resolves the repository, downloads the required files over HTTPS into private storage, verifies them, and adds the model here. A network connection is needed only for this step. Public models need no token; repository code is never executed.",13,MUTED,false);
            if(!state.hfSummary.isEmpty()) text(hf,state.hfSummary,13,MINT,false);
            button(hf,"Download & import",v->{
                String repo=repoField.getText().toString().trim();
                String rev=revField.getText().toString().trim();
                if(repo.isEmpty()){status.setText("Enter a Hugging Face repository identifier such as owner/model.");return;}
                state.completed="";
                state.submit("Download model",()->state.hfAcquire(repo,rev));
            }).setEnabled(!state.busy());
        }
        boolean anyModel=false;
        for(Map.Entry<String,?> item:state.prefs.getAll().entrySet()) if(item.getKey().startsWith("model:")) anyModel=true;
        if(STUDIO && !anyModel){
            LinearLayout empty=panel("MODEL LIBRARY");
            text(empty,"No models yet. Import model files from this device or download a public Hugging Face model above. After import, select the model here to check training and adapter support.",15,MUTED,false);
        }
        for(Map.Entry<String,?> item:state.prefs.getAll().entrySet()){
            if(!item.getKey().startsWith("model:"))continue;
            JSONObject meta=new JSONObject(item.getValue().toString());
            boolean selected=state.activeModel!=null && meta.optString("id").equals(state.activeModel.optString("id"));
            boolean loaded=selected && state.activeModel!=null && state.activeModel.optBoolean("loaded",false);
            String label=STUDIO
                ? RuntimeState.modelDisplayName(meta)
                : meta.getString("architecture")+"  ·  "+meta.getString("id").substring(0,8)+(selected?"  ·  selected":"");
            LinearLayout tile=panel(label);
            if(STUDIO && selected) text(tile,loaded?"Selected · loaded in memory":"Selected · not loaded",14,MINT,true);
            if(!STUDIO && selected) text(tile,"Selected on this device"+(state.loaded?" · loaded":" · not loaded"),14,MINT,true);
            if(STUDIO) text(tile,RuntimeState.architectureLabel(meta.optString("architecture"))+" architecture  ·  FP32  ·  "+meta.getInt("tensors")+" tensors",16,INK,true);
            text(tile,String.format(Locale.ROOT,"%.1f MiB SafeTensors weights  ·  load estimate about %.1f MiB (weights only; working memory is higher)",
                meta.getLong("bytes")/1048576.,meta.getLong("bytes")/1048576.),STUDIO?14:16,MUTED,false);
            if(STUDIO && meta.has("context")) text(tile,"Context window "+meta.optInt("context")+" tokens  ·  SafeTensors format",14,MUTED,false);
            JSONObject caps=selected?state.knownCapabilities(meta):null;
            if(STUDIO && caps!=null){
                JSONObject t=caps.optJSONObject("training");
                JSONObject inf=caps.optJSONObject("inference");
                if(t!=null){
                    if(t.optBoolean("available")){
                        JSONArray tm=t.optJSONArray("parameterModes");
                        StringBuilder ml=new StringBuilder();
                        for(int i=0;tm!=null && i<tm.length();i++){
                            String m=tm.optString(i);
                            if(ml.length()>0)ml.append(" and ");
                            ml.append("lora".equals(m)?"LoRA":"full training");
                        }
                        text(tile,"Training: "+(ml.length()==0?"available":ml.toString())+(t.optBoolean("fullResume")?"  ·  exact resume":""),14,MINT,false);
                    } else text(tile,"Training: not available for this model",14,MUTED,false);
                }
                if(inf!=null && inf.optBoolean("adapterInference")) text(tile,"LoRA adapters can be used for chat with this model",14,MUTED,false);
            } else if(STUDIO) {
                text(tile,"Select this model to check its training and adapter support.",14,MUTED,false);
            } else {
                text(tile,"Header and tokenizer checked. Capabilities are inspected when selected.",14,MUTED,false);
            }
            if(!STUDIO) button(tile,"Select",v->{
                try{
                    state.select(meta);show(0);
                }catch(Exception ex){status.setText("Could not select model · "+ex.getMessage());}
            }).setEnabled(!state.busy());
            if(STUDIO && !selected) button(tile,"Select",v->{
                if(state.busy())return;
                state.submit("Select model",()->{
                    state.select(meta);
                    return "Selected "+RuntimeState.modelDisplayName(meta)+" · check support below, then open Chat or Training";
                });
            }).setEnabled(!state.busy());
            if(STUDIO && selected) button(tile,"Unload model",v->state.submit("Unload",state::unload)).setEnabled(!state.busy());
            if(STUDIO && !selected) text(tile,"Selecting another model releases the current model from memory. LoRA adapters stay attached only to their own base model.",12,MUTED,false);
        }
        if(STUDIO && !librarySection.isEmpty()){
            final boolean toDownload="download".equals(librarySection);
            librarySection="";
            final LinearLayout target=toDownload?downloadFocus[0]:importPanel;
            if(target!=null) body.post(()->{
                scroller.scrollTo(0,target.getTop());
                if(toDownload && repoFocus[0]!=null) repoFocus[0].requestFocus();
            });
        }
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(result!=RESULT_OK || data==null)return;
        if(request==46 && data.getData()!=null){
            state.setExportTree(data.getData());
            status.setText("Output folder selected · "+state.exportTreeLabel());
            show(tab);
            return;
        }
        if(request==42 && data.getData()!=null){
            Uri sample=data.getData();
            state.submit("Dataset import",()->state.importDataset(sample));
            return;
        }
        if(request==45 && data.getData()!=null && state.activeModel!=null){
            JSONObject model=state.activeModel;
            state.submit("Import full checkpoint",()->state.importFull(model,data.getData()));
            return;
        }
        if(request==44 && data.getData()!=null && state.activeModel!=null){
            Uri archive=data.getData();
            JSONObject model=state.activeModel;
            state.submit("Import adapter",()->state.importAdapter(model,archive));
            return;
        }
        if((request==47||request==49) && data.getData()!=null){
            Uri target=data.getData();boolean includeModels=request==47;
            state.submit("Backup workspace",()->state.backupWorkspace(target,includeModels));
            return;
        }
        if(request==48 && data.getData()!=null){
            Uri archive=data.getData();
            state.submit("Restore workspace",()->state.restoreWorkspace(archive));
            return;
        }
        if(request==43 && data.getData()!=null && !state.exportPath.isEmpty()){
            File source=new File(state.exportPath);
            Uri target=data.getData();
            state.submit("Export",()->{
                long id=state.active;
                JSONObject receipt=Library.export(getApplicationContext(),source,target,()->state.stopRequested(id));
                boolean verified=receipt.optBoolean("verified",false);
                return "Saved checkpoint ZIP · "+receipt.optLong("bytes")+" bytes · "
                    +(verified?"read-back SHA-256 verified":"published; provider read-back not supported")
                    +(receipt.optBoolean("atomic",false)?" · atomic replace":" · new document");
            });
            return;
        }
        if(request!=41)return;
        List<Uri> files=new ArrayList<>();
        if(data.getClipData()!=null){
            ClipData clip=data.getClipData();
            for(int i=0;i<clip.getItemCount();i++)files.add(clip.getItemAt(i).getUri());
        }else if(data.getData()!=null)files.add(data.getData());
        state.submit("Import",()->state.importPackage(files));
    }
    void refreshStop(){
        Button button=stop;
        if(button==null)return;
        Map<Long,String> jobs=state.queue();
        long active=state.active;
        String name=jobs.get(active);
        boolean can=active!=0 && name!=null && state.cancellable(name);
        displayedJob=can?active:0;
        if(STUDIO)button.setVisibility(can?View.VISIBLE:View.GONE);
        if(button.isEnabled()!=can)button.setEnabled(can);
        String label=can?(STUDIO?"Stop safely":"Stop #"+active+" at next safe boundary"):"No active job to stop";
        if(!label.contentEquals(button.getText()))button.setText(label);
    }
    void updateQueue(){
        queue.removeAllViews();
        for(Map.Entry<Long,String> entry:state.queue().entrySet()){
            long id=entry.getKey();
            if(!state.cancellable(entry.getValue()))continue;
            String action=id==state.active?"Stop at next boundary":"Cancel queued";
            button(queue,action+"  #"+id+"  "+entry.getValue(),v->state.cancel(id));
        }
    }
    void adapterControls(LinearLayout p,JSONObject a){
        String activeAdapter=state.activeAdapter(a);
        String latestAdapter=state.latestAdapter(a);
        text(p,activeAdapter.isEmpty()
            ? (latestAdapter.isEmpty()?"No adapter active. Train LoRA or import an adapter ZIP.":"Saved adapter available · "+new File(latestAdapter).getName())
            : "Active adapter · "+new File(activeAdapter).getName()+" · applied to this base model during inference",
            13,activeAdapter.isEmpty()?MUTED:MINT,false);
        if(!activeAdapter.isEmpty())
            button(p,"Unload adapter",v->{
                try{state.setAdapter(a,"");show(2);}catch(Exception ex){status.setText(String.valueOf(ex.getMessage()));}
            }).setEnabled(!state.busy());
        if(!latestAdapter.isEmpty() && !latestAdapter.equals(activeAdapter))
            button(p,"Use latest adapter",v->{
                try{state.setAdapter(a,latestAdapter);show(2);}catch(Exception ex){status.setText(String.valueOf(ex.getMessage()));}
            }).setEnabled(!state.busy());
        button(p,"Import adapter ZIP",v->startActivityForResult(
            new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("application/zip"),44)).setEnabled(!state.busy());
    }
    void editor(boolean train){
        JSONObject a=state.activeModel;
        LinearLayout p=panel(a==null?"NO MODEL":(STUDIO?RuntimeState.modelDisplayName(a):a.optString("architecture")+"  ·  "+a.optString("id").substring(0,8)));
        queue=column();p.addView(queue);updateQueue();
        stop=button(p,"No active job to stop",v->{
            // A worker can finish and dequeue another job between UI ticks.
            // Never retarget a tap to a different job than the displayed one.
            long active=displayedJob;
            if(v!=stop || active==0 || !state.cancelActive(active)){
                status.setText("The displayed job is no longer active.");
                refreshStop();
                return;
            }
            status.setText("Stop requested for job #"+active+".");
        });
        stop.setTag("stop-active-job");
        stop.setEnabled(false);
        String last=state.completed;
        // Show the last job receipt only in the workspace it belongs to, so a
        // finished generation does not push the training form below the fold.
        if(STUDIO){
            boolean generation=state.lastJob.equals("Generate")||state.lastJob.equals("Predict");
            if(train==generation)last="";
        }
        if(STUDIO && last.contains("\n"))last=last.substring(last.indexOf('\n')+1);
        live=text(p,last,16,MINT,false);
        live.setTextIsSelectable(true);
        live.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        if(STUDIO && last.isEmpty())live.setVisibility(View.GONE);
        if(STUDIO && !train && a!=null && !state.busy()
                && (state.lastFailureJob.equals("Generate")||state.lastFailureJob.equals("Prediction"))
                && ("device_lost".equals(state.lastFailureKind)||"memory".equals(state.lastFailureKind)
                    ||"context".equals(state.lastFailureKind))){
            boolean loaded=a.optBoolean("loaded",false);
            text(p,"memory".equals(state.lastFailureKind)
                ?"Free memory by unloading the model, then try again; or turn on 'Stream weights from storage' above."
                :"context".equals(state.lastFailureKind)
                ?"This message plus the reply is longer than the model's context window. Shorten the message, reduce Reply length, or start a new conversation."
                :"The model was unloaded after the graphics reset. If the conversation is long, tap New conversation to shorten it; otherwise try again, or turn on 'Stream weights from storage' above.",14,GOLD,false);
            if("context".equals(state.lastFailureKind))
                button(p,"New conversation",v->{state.clearChat(a.optString("id"));state.completed="";show(2);}).setEnabled(!state.busy());
            if(loaded) button(p,"Unload model (free memory)",v->state.submit("Unload",state::unload)).setEnabled(!state.busy());
        }
        if(STUDIO) {
            if(!state.busy())stop.setVisibility(View.GONE);
            queue.setVisibility(View.GONE);
        }
        if(a==null){
            text(p,train?"Import a model in Models to start training.":"Choose a model in Models to start chatting.",15,MUTED,false);
            button(p,STUDIO?"Open Models":"Open library",v->show(1));
        }else{
            if(STUDIO){
                boolean loaded=a.optBoolean("loaded",false);
                text(p,loaded?"Loaded in memory":"Selected · not loaded yet (loads on the first run)",13,loaded?MINT:MUTED,false);
                button(p,"Change model",v->show(1)).setEnabled(!state.busy());
            }
            if(!STUDIO)text(p,"Backend "+a.optString("backend")+"  ·  Vulkan FP32  ·  experimental",14,GOLD,true);
            if(train){
                if("coherent-v9".equals(a.optString("architecture")))
                    text(p,"This model supports full training only, with batch size 1.",14,MUTED,false);
                training(p,a);
            }
            else {
                JSONObject caps=state.knownCapabilities(a);
                if(STUDIO && caps==null){
                    if(!state.busy())state.submit("Capabilities",()->state.refreshCapabilities(a));
                    text(p,"Inspecting inference capabilities…",14,MUTED,false);
                    return;
                }
                if(STUDIO && !caps.optJSONObject("inference").optBoolean("generation",true)){
                    String objective=caps.optJSONObject("training").optJSONArray("objectives").optString(0);
                    if(objective.equals("masked_lm") || objective.equals("seq2seq")){
                        boolean pairs=objective.equals("seq2seq");
                        if(caps.optJSONObject("inference").optBoolean("adapterInference"))adapterControls(p,a);
                        EditText input=field(p,pairs?"Source text or JSON token IDs":"Text with a mask token or JSON token IDs","",false);
                        EditText limit=pairs?field(p,"Output tokens","4",true):null;
                        button(p,pairs?"Generate from source":"Predict masked tokens",v->{
                            try{
                                String value=input.getText().toString();
                                int n=pairs?Integer.parseInt(limit.getText().toString()):1;
                                state.submit("Prediction",()->state.predict(a,value,n));
                            }catch(Exception ex){status.setText(ex.getMessage());}
                        }).setEnabled(!state.busy());
                        if(STUDIO) button(p,"Copy result",v->copyOutput()).setEnabled(!state.busy() && !state.lastText.isEmpty());
                    }
                    text(p,"This model uses "+caps.optJSONObject("training").optJSONArray("objectives")+". Open Training for dataset and checkpoint controls.",15,MUTED,false);
                    button(p,"Open training",v->show(3));
                    return;
                }
                String promptLabel=STUDIO?"Message":"Prompt or token IDs";
                EditText prompt=field(p,promptLabel,"",false);prompt.setMinLines(STUDIO?2:3);
                EditText count=field(p,STUDIO?"Reply length (tokens)":"New tokens","4",true);
                if(STUDIO && !"coherent-v9".equals(a.optString("architecture"))){
                    Switch stream=new Switch(this);
                    stream.setMinHeight(dp(48));stream.setText("Stream weights from storage");
                    stream.setChecked(state.prefs.getBoolean("stream",false));
                    stream.setOnCheckedChangeListener((view,on)->state.prefs.edit().putBoolean("stream",on).apply());
                    stream.setEnabled(!state.busy());p.addView(stream);
                }
                int limit=RuntimeState.generationLimit(a);
                boolean studioGraph=STUDIO && !"coherent-v9".equals(a.optString("architecture"));
                EditText system=studioGraph?field(p,"System message (optional)","",false):null;
                if(studioGraph){
                    boolean templated=a.optBoolean("chatTemplate",false);
                    text(p,templated
                        ? "Chat mode · replies use the chat template from this model's tokenizer configuration."
                        : "Raw completion mode · this model package has no chat template ("+a.optString("templateNote","none in package")+").",
                        14,templated?MINT:GOLD,false);
                    JSONArray history=state.chatHistory(a.optString("id"));
                    if(history.length()>0){
                        StringBuilder log=new StringBuilder();
                        int start=Math.max(0,history.length()-6);
                        for(int i=start;i<history.length();i++){
                            JSONObject turn=history.optJSONObject(i);if(turn==null)continue;
                            String content=turn.optString("content","");
                            if(content.length()>400)content=content.substring(0,400)+"…";
                            log.append("assistant".equals(turn.optString("role"))?"Assistant: ":"You: ").append(content).append("\n\n");
                        }
                        text(p,"Conversation ("+(history.length()/2)+" turns)\n\n"+log.toString().trim(),14,INK,false).setTextIsSelectable(true);
                        button(p,"New conversation",v->{
                            confirmNewConversation=new android.app.AlertDialog.Builder(this)
                                .setTitle("Start a new conversation?")
                                .setMessage("This clears the saved conversation for "+RuntimeState.modelDisplayName(a)+". The selected model and adapter stay attached.")
                                .setNegativeButton("Cancel",null)
                                .setPositiveButton("New conversation",(d,w)->{state.clearChat(a.optString("id"));state.completed="";show(2);})
                                .show();
                        }).setEnabled(!state.busy());
                    }
                    text(p,"Generation uses the selected model context; the native job rejects a prompt plus output that exceeds it.",13,MUTED,false);
                }
                text(p,studioGraph
                    ? "Greedy decoding picks the most likely next token at each step  ·  context window "+a.optInt("context",64)+" tokens"
                    : "Greedy decoding · up to 32 new tokens · 64 tokens total",14,MUTED,false);
                if(STUDIO && a.has("context")){
                    int history=state.chatHistory(a.optString("id")).length();
                    text(p,"Conversation turns "+(history/2)+"  ·  context window "+a.optInt("context")+" tokens"
                        +
                        (state.lastTimings==null?"":"  ·  last: "+state.lastTimings.optInt("promptTokens",0)+" prompt + "
                          +state.lastTimings.optInt("generatedTokens",0)+" output tokens, "
                          +String.format(Locale.ROOT,"%.1f",state.lastTimings.optDouble("decodeTokensPerSecond",0))+" tok/s decode"),
                        13,MUTED,false);
                }
                if(STUDIO && !"coherent-v9".equals(a.optString("architecture"))){
                    if(caps.optJSONObject("inference").optBoolean("adapterInference"))adapterControls(p,a);
                }
                CheckBox ordered=new CheckBox(this);
                if("coherent-v9".equals(a.optString("architecture"))){
                    ordered.setText("CPU-ordered FP32 on Vulkan (experimental)");
                    ordered.setTextColor(INK);
                    ordered.setChecked(Boolean.parseBoolean(form.get("ordered")));
                    ordered.setOnCheckedChangeListener((view,on)->form.put("ordered",String.valueOf(on)));
                    p.addView(ordered);
                }
                button(p,"Generate",v->{
                    try{
                        if(state.busy()) throw new IllegalStateException("Stop the active job before starting another.");
                        int n=Integer.parseInt(count.getText().toString());
                        if(n<1 || n>limit) throw new IllegalArgumentException("Use 1 to "+limit+" tokens");
                        String input=prompt.getText().toString();
                        String systemText=system==null?"":system.getText().toString();
                        JSONArray history=state.chatHistory(a.optString("id"));
                        boolean portable=ordered.isChecked() && "coherent-v9".equals(a.optString("architecture"));
                        state.submit("Generate",()->state.generate(a,input,n,portable,systemText,history));
                        ((Button)v).setEnabled(false);
                        main.removeCallbacks(tick);main.post(tick);
                    }catch(Exception ex){status.setText("Check the inputs · "+ex.getMessage());}
                }).setEnabled(admitted() && !state.busy());
            }
        }
        if(STUDIO && !train && a!=null){
            button(p,"Copy reply",v->copyOutput()).setEnabled(!state.busy() && state.lastText!=null && !state.lastText.isEmpty());
            button(p,"Clear prompt and result",v->{
                form.remove("Message");form.remove("Prompt or token IDs");state.completed="";state.lastText="";show(2);
            }).setEnabled(!state.busy());
        }
        if(!STUDIO)button(p,"See qualification details",v->show(5));
        if(BuildConfig.DEBUG && !STUDIO)lab(train);
    }
    boolean admitted(){
        return state.diagnostics!=null && state.diagnostics.optBoolean("ready")
            && (STUDIO || BuildConfig.DEBUG);
    }
    void copyOutput(){
        String text=state.lastText==null?"":state.lastText;
        if(text.isEmpty()){status.setText("No generated output to copy.");return;}
        android.content.ClipboardManager clipboard=getSystemService(android.content.ClipboardManager.class);
        if(clipboard==null){status.setText("Clipboard unavailable.");return;}
        clipboard.setPrimaryClip(ClipData.newPlainText("Hierarchos output",text));
        status.setText("Output copied to the clipboard.");
    }
    String checkpointKind(File dir){
        if(new File(dir,"adapter_model.safetensors").isFile())
            return "LoRA adapter + optimizer (exact LoRA resume; can run adapted inference)";
        if(new File(dir,"hierarchos_full_training.json").isFile())
            return "Full optimizer-state checkpoint (exact resume)";
        if(new File(dir,"model.safetensors").isFile())
            return "Weights-only full checkpoint (warm start; no exact resume)";
        return "Checkpoint";
    }
    String checkpointSummary(File dir){
        StringBuilder s=new StringBuilder(checkpointKind(dir));
        try{
            JSONObject meta=new JSONObject(new String(java.nio.file.Files.readAllBytes(new File(dir,"android.json").toPath()),java.nio.charset.StandardCharsets.UTF_8));
            s.append(" · step ").append(meta.optInt("optimizerStep",0));
            JSONArray losses=meta.optJSONArray("losses");
            if(losses!=null && losses.length()>0) s.append(" · loss ").append(String.format(Locale.ROOT,"%.5f",losses.optDouble(losses.length()-1)));
            JSONObject ds=meta.optJSONObject("dataset");
            if(ds!=null) s.append(" · ").append(ds.optLong("records",0)).append(" records");
        }catch(Exception ignored){}
        long bytes=0;
        File[] files=dir.listFiles();
        if(files!=null)for(File f:files)if(f.isFile())bytes+=f.length();
        s.append(" · ").append(String.format(Locale.ROOT,"%.2f MiB",bytes/1048576.));
        return s.toString();
    }
    String thermalName(int status){
        switch(status){
            case PowerManager.THERMAL_STATUS_NONE: return "none";
            case PowerManager.THERMAL_STATUS_LIGHT: return "light";
            case PowerManager.THERMAL_STATUS_MODERATE: return "moderate (training pauses safely)";
            case PowerManager.THERMAL_STATUS_SEVERE: return "severe (jobs stop)";
            case PowerManager.THERMAL_STATUS_CRITICAL: return "critical (jobs stop)";
            case PowerManager.THERMAL_STATUS_EMERGENCY: return "emergency (jobs stop)";
            case PowerManager.THERMAL_STATUS_SHUTDOWN: return "shutdown";
            default: return "status "+status;
        }
    }
    void training(LinearLayout p,JSONObject model){
        boolean coherent="coherent-v9".equals(model.optString("architecture"));
        if(!admitted()){
            String why=state.diagnostics==null
                ?"The device check has not finished yet. Open Device, then return to Training."
                :"This device cannot run jobs. Check the Device page for details.";
            text(p,why,15,GOLD,false);
            return;
        }
        JSONObject caps=state.knownCapabilities(model);
        if(caps==null){
            text(p,"Checking what this model supports…",15,MUTED,false);
            if(!state.busy())state.submit("Capabilities",()->state.refreshCapabilities(model));
            return;
        }
        state.synchronizeTrainingConfig(model,caps);
        JSONObject training=caps.optJSONObject("training");
        if(training==null || !training.optBoolean("available")){
            text(p,"Training is not available for this model"
                +(training==null?".":" ("+training.optString("reason","unsupported")+")."),15,GOLD,false);
            return;
        }
        JSONArray modes=training.optJSONArray("parameterModes");
        ArrayList<String> supported=new ArrayList<>();
        for(int i=0;modes!=null && i<modes.length();i++)supported.add(modes.optString(i));
        String objective=training.optJSONArray("objectives").optString(0);
        boolean pairs=objective.equals("seq2seq");
        String guide=pairs?"Use source and target text or source_ids and target_ids. Optional source_attention_mask, decoder_attention_mask and loss_mask. Decoder inputs shift automatically."
            :objective.equals("image_text")?"Supply normalized flat CHW pixel_values with text or input_ids. Image features are prepended unless explicit. Optional image_mask, attention_mask and loss_mask."
            :objective.equals("masked_lm")?"Use input_ids and labels. Set ignored labels to -100. Optional attention_mask. Text requires tokenizer mask_token metadata."
            :"Use text or input_ids for next-token training. For aligned targets use input_ids and target_ids with optional attention_mask and loss_mask.";
        if(STUDIO){
            text(p,"LoRA training saves a small adapter file and leaves the base model unchanged. Full training updates all weights and exports a standalone model. Both save checkpoints that you can resume later. Recommended: start with LoRA.",14,MUTED,false);
        }
        button(p,STUDIO?"Import dataset file":"Open UTF-8 dataset sample",v->startActivityForResult(
            new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType(STUDIO?"*/*":"text/*"),42));
        text(p,state.datasetPath.isEmpty()?"No dataset imported yet":state.dataset,14,state.datasetPath.isEmpty()?MUTED:MINT,false);
        if(STUDIO && !state.datasetPath.isEmpty())
            button(p,"Clear dataset",v->{state.deleteDataset();show(3);}).setEnabled(!state.busy());
        if(!STUDIO){
            EditText jsonField=field(p,"JSONL field",state.datasetField(),false);
            jsonField.addTextChangedListener(new android.text.TextWatcher(){
                public void beforeTextChanged(CharSequence s,int a,int b,int c){}
                public void onTextChanged(CharSequence s,int a,int b,int c){state.setDatasetField(s.toString());}
                public void afterTextChanged(android.text.Editable e){}
            });
        }
        String currentMode=state.trainingConfig.optString("mode","lora");
        if(STUDIO){
            text(p,"Training method",14,MINT,true);
            final boolean loraSupported=supported.contains("lora"), fullSupported=supported.isEmpty()||supported.contains("full");
            if(loraSupported)button(p,"LoRA (adapter)"+("lora".equals(currentMode)?"  ·  active":""),
                v->{state.setTrainingMode("lora");show(3);}).setEnabled(!state.busy() && !coherent);
            if(fullSupported)button(p,"Full training (all weights)"+("full".equals(currentMode)?"  ·  active":""),
                v->{state.setTrainingMode("full");show(3);}).setEnabled(!state.busy());
            text(p,"lora".equals(currentMode)
                ? "LoRA updates small adapter matrices. It uses less memory and saves a compact adapter that attaches to this base model for chat."
                : "Full training updates every weight. It uses more memory and exports a complete SafeTensors model. Exact resume needs a checkpoint with optimizer state.",
                13,MUTED,false);
            text(p,"Presets fill in the fields below. Recommended: LoRA rank 16. Balanced: LoRA rank 8. Low memory: LoRA rank 2 with a shorter sequence.",14,MUTED,false);
            final int contextForPreset=RuntimeState.generationLimit(model);
            button(p,"Recommended (LoRA rank 16)",v->{state.setTrainingPreset("recommended",16,Math.min(64,contextForPreset),1,"0.0001");show(3);}).setEnabled(!state.busy());
            button(p,"Balanced (LoRA rank 8)",v->{state.setTrainingPreset("balanced",8,Math.min(64,contextForPreset),1,"0.0001");show(3);}).setEnabled(!state.busy());
            button(p,"Low memory (LoRA rank 2)",v->{state.setTrainingPreset("low-memory",2,Math.min(36,contextForPreset),1,"0.0001");show(3);}).setEnabled(!state.busy());
        }
        final EditText[] sampleRef=new EditText[1];
        if(!STUDIO) sampleRef[0]=field(p,"Sample text (optional)","",false);
        EditText batch=field(p,"Batch size","1",true);
        batch.setEnabled(!coherent);
        EditText seq=field(p,pairs?"Target length":"Sequence length","4",true);
        EditText sourceSeq=pairs?field(p,"Source length","4",true):null;
        EditText count=field(p,coherent?"Microbatches (same sample)":"Steps","1",true);
        EditText rate=field(p,"Learning rate","0.0001",true);
        EditText rank=STUDIO && supported.contains("lora")?field(p,"LoRA rank","2",true):null;
        if(rank!=null) text(p,"LoRA alpha is set to twice the rank automatically.",13,MUTED,false);
        int contextLimit=STUDIO?RuntimeState.generationLimit(model):64;
        if(STUDIO) text(p,"Sequence length can be 1–"+contextLimit+" (the model context window). Short dataset rows are padded and masked.",13,MUTED,false);
        else text(p,guide+" Short rows are padded and masked. Sequence length may go up to "+contextLimit+" (model context). Validation shows the estimated resident training memory for these lengths.",14,MUTED,false);
        String id=model.optString("id");
        if(STUDIO){
            String problem=state.trainingConfigProblem(model);
            text(p,problem==null?"Saved configuration is valid for this model and will be restored after restart.":"Cannot start yet · "+problem,
                13,problem==null?MINT:GOLD,false);
            if(!state.trainingConfigNotice.isEmpty())text(p,state.trainingConfigNotice,12,GOLD,false);
            text(p,"Before you start  ·  model "+RuntimeState.modelDisplayName(model)
                +"  ·  dataset "+(state.datasetPath.isEmpty()?"sample text":state.datasetName)+" (field '"+state.datasetField()+"')"
                +"  ·  output folder "+(state.exportTree.isEmpty()?"not set (export after training)":state.exportTreeLabel())
                +"  ·  policy "+state.policyLabel(),13,MUTED,false);
        }
        ArrayList<String> actions=new ArrayList<>();
        if(coherent)actions.add("Full training");
        else{
            if(supported.isEmpty()||supported.contains("full"))actions.add(STUDIO?"Full training":"Full-parameter training");
            if(supported.contains("lora")){actions.add(STUDIO?"Train LoRA":"Rank-2 LoRA");actions.add("Resume latest LoRA");}
            if(STUDIO && training.optBoolean("fullResume",false) && (supported.isEmpty()||supported.contains("full")))
                actions.add("Resume full training");
        }
        if(STUDIO && !coherent)actions.add(0,"Validate dataset");
        if(STUDIO && training.optBoolean("fullResume"))
            button(p,"Import full checkpoint ZIP",v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE).setType("application/zip"),45)).setEnabled(!state.busy());
        for(String mode:actions){
            boolean resume=mode.startsWith("Resume"), lora=mode.toLowerCase(Locale.ROOT).contains("lora");
            String resumePref=resume?(lora?"resume:"+id:"resumeFull:"+id):"";
            button(p,mode,v->{
                try{
                    EditText sampleField=sampleRef[0];
                    String typed=sampleField==null?"":sampleField.getText().toString();
                    if(typed.trim().isEmpty() && state.datasetPath.isEmpty())
                        throw new IllegalArgumentException("Import a dataset or enter text");
                    int b=coherent?1:Integer.parseInt(batch.getText().toString());
                    int n=Integer.parseInt(seq.getText().toString()),steps=Integer.parseInt(count.getText().toString());
                    double lr=Double.parseDouble(rate.getText().toString());
                    int maxBatch=STUDIO?8:2, maxSteps=STUDIO?100000:4;
                    int maxSeq=coherent?128:contextLimit, maxRank=STUDIO?64:16;
                    if(b<1||b>maxBatch||n<1||n>maxSeq||steps<1||steps>maxSteps||!(lr>0 && lr<=0.01))
                        throw new IllegalArgumentException("Batch 1–"+maxBatch+", length 1–"+maxSeq+", steps 1–"+maxSteps+", rate (0, 0.01]");
                    if(state.busy())throw new IllegalStateException("Wait for the current task to finish.");
                    int r=lora && rank!=null?Integer.parseInt(rank.getText().toString()):2;
                    if(r<1||r>maxRank)throw new IllegalArgumentException("LoRA rank must be 1–"+maxRank);
                    int src=sourceSeq==null?n:Integer.parseInt(sourceSeq.getText().toString());
                    if(!mode.equals("Validate dataset"))state.setTrainingMode(lora?"lora":"full");
                    state.setTrainingValue("Steps",String.valueOf(steps));
                    String problem=state.trainingConfigProblem(model);
                    if(problem!=null)throw new IllegalArgumentException(problem);
                    state.submit(mode,()->state.train(model,typed,b,n,steps,lr,lora,resume,r,src,mode.equals("Validate dataset")));
                }catch(Exception ex){status.setText(ex.getMessage());}
            }).setEnabled(!resume || state.prefs.contains(resumePref));
        }
        if(!coherent && STUDIO)
            text(p,training.optBoolean("fullResume",false)
                ?"Resume restores weights, optimizer moments and dataset position. Choose the original dataset and settings; results can differ slightly across different GPUs."
                :"Full training on this model exports weights only, so exact resume is not available.",13,MUTED,false);
        if(STUDIO) text(p,"Validate dataset first to check records and the estimated memory use. Large datasets stream from private storage and are never truncated.",12,MUTED,false);
        String source=state.prefs.getString("checkpoint:"+id,"");
        if(!source.isEmpty() && STUDIO){
            String active=state.activeAdapter(model);
            text(p,active.isEmpty()
                ? "Latest checkpoint  ·  "+checkpointSummary(new File(source))
                : "Active chat adapter  ·  "+new File(active).getName()+" (base weights unchanged; unload it to return to the base model)",13,active.isEmpty()?MUTED:MINT,false);
        }
        if(!source.isEmpty())button(p,"Export latest checkpoint ZIP",v->{
            state.exportPath=source;
            startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("application/zip").putExtra(Intent.EXTRA_TITLE,"hierarchos-"+new File(source).getName()+".zip"),43);
        });
        removeAction(p,model,source,"Delete latest checkpoint…");
        if(STUDIO){
            LinearLayout out=panel("OUTPUT FOLDER   ·   SAFETENSORS");
            text(out,"Checkpoints are saved privately inside Studio first. Exporting copies the latest one into a new folder at the destination below. Existing models are never overwritten and every file is verified after writing.",14,MUTED,false);
            text(out,"Export formats: a LoRA adapter (adapter_model.safetensors and adapter_config.json) or a full SafeTensors model (model.safetensors with config.json and tokenizer files) plus the native continuation archive.",13,MUTED,false);
            text(out,"Destination  "+(state.exportTree.isEmpty()?"not selected":state.exportTreeLabel()),15,state.exportTree.isEmpty()?GOLD:MINT,false);
            button(out,"Choose output folder…",v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE),46)).setEnabled(!state.busy());
            if(!state.exportTree.isEmpty()){
                text(out,state.exportTreeUsable()?"Folder write access persisted":"Folder permission must be confirmed again",13,state.exportTreeUsable()?MINT:GOLD,false);
                final String src=source;
                final String adapterForExport=state.latestAdapter(model);
                button(out,"Export latest checkpoint to folder",v->state.submit("Export",()->state.exportToFolder(model))).setEnabled(!state.busy() && !src.isEmpty());
                button(out,"Export latest LoRA adapter to folder",v->state.submit("Export adapter",()->state.exportAdapterToFolder(model))).setEnabled(!state.busy() && !adapterForExport.isEmpty());
            }
        }
        String adapter=state.latestAdapter(model);
        if(!adapter.equals(source))removeAction(p,model,adapter,"Delete saved adapter…");
        String full=state.prefs.getString("resumeFull:"+id,"");
        if(!full.equals(source))removeAction(p,model,full,"Delete full checkpoint…");
        if(STUDIO){
            LinearLayout adv=panel("ADVANCED");
            text(adv,"Training objective: "+(pairs?"sequence to sequence":objective.equals("image_text")?"image and text":objective.equals("masked_lm")?"masked language modeling":"causal language modeling (next token)")
                +". Optimizer: AdamW (FP32). Dataset records stream from private storage with bounded memory; a single record is limited to "
                +(caps.optJSONObject("dataset")==null?0:caps.optJSONObject("dataset").optLong("recordLimitBytes")/1048576)
                +" MiB for tokenization. Training uses device memory and can heat the phone.",12,MUTED,false);
            if(!coherent){
                EditText jsonField=field(adv,"JSONL field",state.datasetField(),false);
                jsonField.addTextChangedListener(new android.text.TextWatcher(){
                    public void beforeTextChanged(CharSequence s,int a,int b,int c){}
                    public void onTextChanged(CharSequence s,int a,int b,int c){state.setDatasetField(s.toString());}
                    public void afterTextChanged(android.text.Editable e){}
                });
                sampleRef[0]=field(adv,"Sample text (optional)","",false);
                text(adv,"Sample text is used instead of a dataset file, for quick tests. Enter text or JSONL records; token IDs are also accepted.",12,MUTED,false);
            }
            text(adv,"Backend limits: AdamW FP32, alpha fixed at 2x rank, dropout 0, no weight-decay or gradient-clipping controls, epochs not supported (use steps). Options the trainer does not implement are not offered.",12,MUTED,false);
            text(adv,"Persisted training configuration  ·  "+state.trainingConfigSummary(),13,MUTED,false);
            button(adv,"Reset training settings to defaults",v->new android.app.AlertDialog.Builder(this)
                .setTitle("Reset training settings?")
                .setMessage("Rank, alpha, batch, sequence length, steps, learning rate, inline sample, mode and preset return to defaults. The selected model, dataset, output folder and saved checkpoints are kept.")
                .setNegativeButton("Cancel",null)
                .setPositiveButton("Reset",(d,w)->{state.resetTrainingDefaults(model);show(3);})
                .show()).setEnabled(!state.busy());
            text(adv,"Full training saves weights and, on supported architectures, AdamW moments, step counters and dataset position for exact resume. LoRA checkpoints save the adapter, AdamW state and portable identity. Resume continues from the latest checkpoint for this model and matching input. A LoRA adapter is not a full checkpoint; it attaches to inference or resumes LoRA training.",12,MUTED,false);
        }
    }
    void removeAction(LinearLayout panel,JSONObject model,String path,String label){
        if(!STUDIO || path.isEmpty())return;
        button(panel,label,v->new android.app.AlertDialog.Builder(this)
            .setTitle("Delete local checkpoint?")
            .setMessage(new File(path).getName()+" will be permanently removed, including any optimizer state. Exported ZIP files are kept.")
            .setNegativeButton("Keep",null)
            .setPositiveButton("Delete",(dialog,which)->state.submit("Delete checkpoint",()->state.deleteCheckpoint(model,path)))
            .show()).setEnabled(!state.busy());
    }
    void lab(boolean train){
        LinearLayout p=panel("DEBUG   /   FROZEN GPT-2 FIXTURE");
        text(p,train?"Separate test model · fixed tokens [1, 5, 9, 3, 7] · batch 1 · length 4":
            "Separate test model · integer IDs only · vocabulary 320 · length 8",14,MUTED,false);
        EditText prompt=train?null:field(p,"Fixture token IDs","1,5,9,3",false);
        EditText count=field(p,train?"Fixture steps (1–4)":"Fixture tokens (1–4)",train?"1":"3",true);
        EditText lr=train?field(p,"Fixture learning rate","0.0001",true):null;
        View.OnClickListener submit=v->{
            String tag=(String)v.getTag();
            String op=tag.equals("resume")?"lora":tag;
            try{
                JSONObject request=new JSONObject().put("sequence",train?4:8);
                int n=Integer.parseInt(count.getText().toString());
                if(n<1 || n>4) throw new IllegalArgumentException("Use 1 to 4");
                if(train){
                    request.put("ids",new JSONArray("[1,5,9,3,7]")).put("rank",2).put("steps",n)
                        .put("lr",Double.parseDouble(lr.getText().toString())).put("continue",tag.equals("resume"));
                }else{
                    JSONArray ids=new JSONArray();
                    for(String part:prompt.getText().toString().split(","))ids.put(Integer.parseInt(part.trim()));
                    request.put("ids",ids).put("newTokens",n);
                }
                state.submit("Fixture "+op,()->state.exercise(op,request));
            }catch(Exception ex){status.setText("Check the inputs · "+ex.getMessage());}
        };
        String[] actions=train?new String[]{"lora","resume","train"}:new String[]{"generate"};
        String[] labels=train?new String[]{"Start rank-2 LoRA","Resume latest saved LoRA","Train full fixture and reload"}:new String[]{"Stream test tokens"};
        for(int i=0;i<actions.length;i++){
            Button b=button(p,labels[i],submit);b.setTag(actions[i]);
            b.setEnabled(!state.busy() && state.diagnostics!=null && state.diagnostics.optBoolean("ready")
                && (!actions[i].equals("resume") || state.prefs.contains("adapter:"+state.build.optString("native"))));
        }
        for(String k:actions){
            String report=state.prefs.getString("summary:"+state.build.optString("native")+":"+k,"");
            if(!report.isEmpty())text(p,k+"\n"+report,15,INK,false);
        }
    }
    void diagnostics() throws Exception{
        LinearLayout p=panel("DEVICE");
        text(p,"Device  ·  "+Build.MODEL,18,INK,true);
        if(STUDIO){
            JSONArray devices=state.diagnostics==null?null:state.diagnostics.optJSONArray("devices");
            if(devices!=null)for(int i=0;i<devices.length();i++){
                JSONObject d=devices.getJSONObject(i);
                text(p,d.optString("name")+"  ·  "+(d.optBoolean("admitted")?"ready":"unavailable"),18,INK,true);
                text(p,d.optBoolean("admitted")?"Inference and training can run on this device.":"This device cannot run jobs.",14,d.optBoolean("admitted")?MINT:GOLD,false);
            }
            text(p,String.format(Locale.ROOT,"%.2f GiB memory available",state.memory().availMem/1073741824.),16,INK,false);
            android.os.PowerManager pm=getSystemService(android.os.PowerManager.class);
            android.os.BatteryManager bm=getSystemService(android.os.BatteryManager.class);
            int thermal=pm==null?0:pm.getCurrentThermalStatus();
            int battery=bm==null?-1:bm.getIntProperty(android.os.BatteryManager.BATTERY_PROPERTY_CAPACITY);
            text(p,"Thermal state  "+thermalName(thermal)+"  ·  battery "+battery+"%",14,MUTED,false);
            text(p,"Free app storage "+(getFilesDir().getUsableSpace()/Library.MB)+" MiB  ·  low-memory flag "+state.memory().lowMemory,14,MUTED,false);
            if(devices!=null && devices.length()>0){
                JSONObject d=devices.optJSONObject(0);
                if(d!=null) text(p,"Technical details  ·  API level "+Build.VERSION.SDK_INT+"  ·  Vulkan "+d.optInt("api")
                    +"  ·  driver 0x"+Long.toHexString(d.optLong("driver"))+"  ·  "+d.optString("policy"),12,MUTED,false);
            }
            button(p,"Refresh device",v->state.refresh()).setEnabled(!state.busy());
            return;
        }
        text(p,state.diagnostics==null?"No report yet":state.diagnostics.toString(2),14,MUTED,false).setTextIsSelectable(true);
        button(p,"Refresh device",v->state.refresh()).setEnabled(!state.busy());
        p=panel("BUILD IDENTITY");
        text(p,"Revision  "+state.build.getString("revision")+"\nNative SHA-256  "+state.build.getString("native"),14,INK,false).setTextIsSelectable(true);
        text(p,"Probe module  "+state.build.getJSONObject("probe").getString("module")+"\nLast completed pipeline  "+(state.lastTrace.isEmpty()?"None":state.lastTrace),14,MUTED,false);
    }
    void validation() throws Exception{
        LinearLayout p=panel("STRICT COMPARISON");
        text(p,"max_abs < 2e-7   ·   rtol = 0",18,INK,true);
        text(p,state.matrix.getInt("canonical")+" registered graphs  ·  "+state.matrix.getInt("aliases")+" aliases\n"
            +state.matrix.optInt("android_current_source_qualified_configurations")+" qualified configurations in this build’s bundled evidence. Earlier receipts are shown separately from model admission.",15,MUTED,false);
        if(BuildConfig.DEBUG){
            LinearLayout lab=panel("GPT-2   /   LOCAL REPLAY");
            text(lab,state.prefs.getString("probe:"+state.build.getString("native"),
                "Two frozen cases. The unfiltered padded comparison previously failed."),14,INK,false);
            button(lab,"Run bounded debug test",v->state.submit("GPT-2 validation",state::replay))
                .setEnabled(!state.busy() && state.diagnostics!=null && state.diagnostics.optBoolean("ready"));
        }
        p=panel("CURRENT-RUNTIME QUALIFICATION");
        JSONObject q=state.qualification();
        if("MISSING-MATRIX".equals(q.optString("state")) || "MALFORMED-MATRIX".equals(q.optString("state"))){
            text(p,"The bundled capability matrix is "+q.optString("state").toLowerCase(Locale.ROOT).replace('-',' ')
                +". No qualification can be shown.",15,GOLD,false);
        }else{
            text(p,q.optInt("currentQualified")+" qualified configurations   ·   build "+q.optString("build"),18,INK,true);
            JSONArray qualifiedNames=q.optJSONArray("architectures");
            StringBuilder list=new StringBuilder();
            for(int i=0;qualifiedNames!=null && i<qualifiedNames.length();i++){
                if(list.length()>0)list.append(" · ");
                list.append(qualifiedNames.optString(i));
            }
            text(p,"Qualified architectures  "+(list.length()==0?"none":list),14,INK,false);
            text(p,"Applicability  "+q.optString("applicability")
                +"\nInstalled revision  "+q.optString("installed")
                +"\nReceipt revision  "+q.optString("receiptRevision"),14,MUTED,false);
            JSONArray current=q.getJSONArray("rows");
            for(int i=0;i<current.length();i++){
                JSONObject row=current.getJSONObject(i);
                text(p,row.optString("configuration")+"   ·   "+row.optString("architecture")
                    +"\n"+row.optString("status")+"  ·  evidence "+row.optString("attribution",row.optString("receipt"))
                    +"\n"+row.optString("scope"),13,INK,false);
            }
            text(p,"Recorded elsewhere: "+q.optInt("historical")+" historical, "
                +q.optInt("recovered")+" recovered, "+q.optInt("partial")+" partial. "
                +"The "+q.optInt("registeredGraphs")+" registered graphs and "+q.optInt("aliases")
                +" aliases are not qualifications.",14,MUTED,false);
            text(p,"Applicability is a statement about the recorded build. A bundled matrix carries no "
                +"per-build native digest, so this package does not claim the installed binary is that build.",
                13,MUTED,false);
        }
        p=panel("ARCHITECTURE DETAIL");
        JSONArray rows=state.matrix.getJSONArray("records");
        ArrayList<String> names=new ArrayList<>();
        for(int i=0;i<rows.length();i++)names.add(rows.getJSONObject(i).getString("model_type"));
        Spinner spinner=new Spinner(this);
        spinner.setAdapter(new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,names));
        p.addView(spinner,new LinearLayout.LayoutParams(-1,dp(54)));
        TextView details=text(p,"",14,INK,false);
        spinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener(){
            public void onNothingSelected(AdapterView<?> a){}
            public void onItemSelected(AdapterView<?> a,View v,int pos,long id){
                JSONObject row=rows.optJSONObject(pos);
                StringBuilder s=new StringBuilder("Registry entry · "+row.optString("kind")+"  ·  "+row.optString("route")+"\n");
                JSONObject modes=row.optJSONObject("modes");
                for(Iterator<String> it=modes.keys();it.hasNext();){
                    String key=it.next();s.append("\n").append(key.replace('_',' ')).append("    ").append(modes.optString(key));
                }
                JSONArray ids=row.optJSONArray("android_receipts");
                if(ids.length()>0){
                    s.append("\n\nRecorded scope · ").append(row.optString("scope")).append("\n\nEvidence  ")
                        .append(state.matrix.optString("android_revision")).append("\n").append(ids);
                }else{
                    JSONArray recorded=state.receiptsFor(row.optString("model_type"));
                    if(recorded.length()==0) s.append("\n\nNo qualification receipt");
                    else{
                        s.append("\n\nRecorded configurations");
                        for(int i=0;i<recorded.length();i++){
                            JSONObject receipt=recorded.optJSONObject(i);
                            if(receipt==null)continue;
                            s.append("\n  ").append(receipt.optString("configuration"))
                             .append("  ·  ").append(receipt.optString("status"))
                             .append("  ·  ").append(receipt.optString("applicability"));
                        }
                    }
                }
                details.setText(s);
            }
        });
    }
    void settings(){
        if(STUDIO){
            LinearLayout about=panel("ABOUT");
            text(about,"Hierarchos Studio",18,INK,true);
            text(about,"Run and fine-tune AI models locally on this device. Powered by the Hierarchos-Native engine; no Python, CUDA or cloud service is used at runtime.",14,MUTED,false);
            text(about,"App version  ·  "+BuildConfig.VERSION_NAME,13,MUTED,false);
        }
        LinearLayout p=panel("RESOURCE LIMITS");
        if(STUDIO) {
            text(p,"Local compute (Vulkan 1.1+, FP32). Jobs stop safely when you leave Studio; memory is checked before each run.",15,INK,false);
            Switch stream=new Switch(this);
            stream.setText("Stream model weights from storage (slower, uses less memory)");
            stream.setMinHeight(dp(54));stream.setChecked(state.prefs.getBoolean("stream",false));
            stream.setOnCheckedChangeListener((v,on)->state.prefs.edit().putBoolean("stream",on).apply());
            p.addView(stream);
            text(p,"For chat only. Some architectures still need a full load in memory. Streaming can slow replies.",14,MUTED,false);
        } else text(p,"FP32 only  ·  1 GiB memory reserve\nStop before moderate thermal pressure",15,INK,false);
        if(STUDIO){
            LinearLayout perf=panel("PERFORMANCE   ·   THERMAL POLICY");
            text(perf,"Active policy  "+state.policyLabel(),15,MINT,false);
            text(perf,"Conservative pauses training at MODERATE thermal. Balanced (default) does the same with a 15 s cooldown. Performance continues through MODERATE unless you prefer charging. Advanced exposes manual controls. SEVERE-or-hotter thermal states and the battery reserve always stop the job. Android thermal protection and emergency handling are never disabled; a hotter phone, higher battery wear and throttling are the trade-offs of continuing through MODERATE.",14,MUTED,false);
            for(String mode:RuntimeState.PERF_MODES){
                button(perf,mode+(mode.equals(state.performanceMode())?"  ·  active":""),v->{state.setPerformanceMode(mode);show(tab);}).setEnabled(!state.busy());
            }
            Switch advPause=new Switch(this);advPause.setText("Advanced: pause at MODERATE thermal");advPause.setMinHeight(dp(54));
            advPause.setChecked(state.prefs.getBoolean("advPauseModerate",true));
            advPause.setOnCheckedChangeListener((v,on)->{state.prefs.edit().putBoolean("advPauseModerate",on).apply();state.version++;show(tab);});
            advPause.setEnabled("Advanced".equals(state.performanceMode()) && !state.busy());
            perf.addView(advPause);
            Switch charging=new Switch(this);charging.setText("Prefer charging (pause through MODERATE while discharging)");charging.setMinHeight(dp(54));
            charging.setChecked(state.preferCharging());
            charging.setOnCheckedChangeListener((v,on)->{state.prefs.edit().putBoolean("preferCharging",on).apply();state.version++;show(tab);});
            charging.setEnabled(("Performance".equals(state.performanceMode())||"Advanced".equals(state.performanceMode())) && !state.busy());
            perf.addView(charging);
            EditText reserve=field(perf,"Minimum battery reserve % (20–60)",String.valueOf(state.batteryReserve()),true);
            EditText cool=field(perf,"Cooldown seconds before auto-resume (5–120)",String.valueOf(state.cooldownSeconds()),true);
            button(perf,"Apply cooldown and battery reserve",v->{savePolicyFields(reserve,cool);show(tab);}).setEnabled(!state.busy());
            LinearLayout bg=panel("BACKGROUND BEHAVIOR");
            text(bg,"Training and generation run inside this app's process as native worker threads; Studio starts no child processes. When you leave Studio, jobs stop at the next safe optimizer boundary and a committed checkpoint is kept. After reopening, resume from the latest checkpoint. Uninterrupted background training is not supported on this build: keep Studio in the foreground while training.",14,MUTED,false);
            if(!state.prefs.getBoolean("devGuidanceDismissed",false)){
                LinearLayout dev=panel("ADVANCED SETUP   ·   OPTIONAL");
                text(dev,"Supported: Android 11 or newer (minSdk 30; tested on Android 17), 64-bit arm64, Vulkan 1.1+ compute. Close other apps to free memory before loading or training. Battery optimization can end background work, so keep Studio open while training. The developer option \"Disable child process restrictions\" is not needed and does not change Studio: training uses in-process JNI worker threads, not child processes. This app never changes system settings.",13,MUTED,false);
                button(dev,"Dismiss guidance",v->{state.prefs.edit().putBoolean("devGuidanceDismissed",true).apply();show(tab);});
            }
        } else {
            Switch power=new Switch(this);power.setText("Reserve 50% battery instead of 30%");
            power.setMinHeight(dp(54));power.setChecked(state.prefs.getInt("battery",30)==50);
            power.setOnCheckedChangeListener((v,on)->state.prefs.edit().putInt("battery",on?50:30).apply());
            p.addView(power);
        }
        p=panel("LOCAL DATA");
        text(p,STUDIO
            ?"Models, datasets, checkpoints and conversations live in private app storage. Nothing is sent anywhere; a network connection is used only when you start a Hugging Face download.\nPrompts are not saved in job history."
            :"App-private storage  ·  "+getFilesDir()+"\nPrompts stay out of job history. Models are downloaded only when you start a Hugging Face download.",14,MUTED,false);
        button(p,"Clear job history",v->{state.recent="";state.prefs.edit().remove("recent").apply();show(0);}).setEnabled(!state.busy());
        if(STUDIO){
            button(p,"Back up workspace with models",v->startBackup(true)).setEnabled(!state.busy());
            button(p,"Back up workspace without models",v->startBackup(false)).setEnabled(!state.busy());
            button(p,"Restore workspace backup",v->confirmRestore()).setEnabled(!state.busy());
        }
        if(STUDIO) button(p,"Release model",v->state.submit("Release",state::release)).setEnabled(!state.busy() && state.activeModel!=null);
        if(STUDIO) button(p,"Show welcome guide again",v->{state.prefs.edit().putBoolean("onboarded",false).apply();show(0);}).setEnabled(!state.busy());
        if(!STUDIO) button(p,"Deselect model",v->{state.prefs.edit().remove("selected").remove("modelId").remove("active").apply();state.activeModel=null;state.version++;show(0);});
    }
    void applyPreset(EditText batch,EditText seq,EditText rate,EditText rank,int r,int s,String b,String lr){
        try{
            batch.setText(b);seq.setText(String.valueOf(s));rate.setText(lr);
            if(rank!=null)rank.setText(String.valueOf(r));
            status.setText("Preset applied · rank "+r+" · sequence "+s+" · batch "+b+" · learning rate "+lr);
        }catch(Exception ex){status.setText("Preset failed · "+ex.getMessage());}
    }
    void startBackup(boolean includeModels){
        Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .setType("application/zip")
            .putExtra(Intent.EXTRA_TITLE,includeModels?"hierarchos-workspace-with-models.zip":"hierarchos-workspace-no-models.zip");
        startActivityForResult(intent,includeModels?47:49);
    }
    void confirmRestore(){
        new android.app.AlertDialog.Builder(this)
            .setTitle("Restore workspace backup")
            .setMessage("Restore verifies the backup schema and every SHA-256 before activation. Existing models, datasets, checkpoints or index files are never overwritten: restore requires an empty file workspace. Current app preferences are replaced by the backup, and the output-folder permission must be selected again. Continue?")
            .setNegativeButton("Cancel",null)
            .setPositiveButton("Choose backup",(dialog,which)->startActivityForResult(
                new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("application/zip"),48))
            .show();
    }
    void savePolicyFields(EditText reserve,EditText cool){
        try{
            int r=Integer.parseInt(reserve.getText().toString().trim());
            int c=Integer.parseInt(cool.getText().toString().trim());
            if(r<20||r>60||c<5||c>120)throw new IllegalArgumentException("battery reserve 20–60%, cooldown 5–120 s");
            state.prefs.edit().putInt("battery",r).putInt("cooldownSeconds",c).commit();
            state.version++;
            status.setText("Policy saved · "+state.policyLabel());
        }catch(Exception ex){status.setText("Policy not saved · "+ex.getMessage());}
    }
}
