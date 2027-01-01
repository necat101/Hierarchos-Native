package dev.hierarchos.unified;

import org.json.JSONObject;
import java.io.IOException;

final class Native {
    static { System.loadLibrary("hierarchos_android"); }
    private Native() {}
    private static native String run(String job);
    static final ThreadLocal<Long> job = new ThreadLocal<>();
    static native void cancel(long id);
    static native String progress();

    /**
     * Structured terminal outcome reported by the native job boundary. The
     * native typed stop marker is the only authority for classification;
     * human-readable error text is presentation data and is never parsed.
     *
     * Any missing, malformed, unknown or internally inconsistent outcome is
     * converted to a genuine failure (fail closed). An outcome that claims a
     * committed checkpoint must carry both its path and verified identity. An
     * uncommitted safe-boundary stop carries no checkpoint data.
     */
    static final class Outcome {
        static final String COMPLETED="completed", CANCELLED="cancelled", PAUSED="paused",
            STOPPED="stopped", FAILED="failed";
        static final String[] KEYS={"terminal_outcome","stop_reason","last_completed_step",
            "steps_completed","checkpoint_committed","checkpoint_path","checkpoint_identity",
            "continuation_permitted","paused","automatic_resume_permitted","genuine_failure"};
        final String terminalOutcome, stopReason, checkpointPath, checkpointIdentity;
        final long lastCompletedStep, stepsCompleted;
        final boolean checkpointCommitted, continuationPermitted, paused, automaticResumePermitted,
            genuineFailure;

        private Outcome(String terminalOutcome,String stopReason,long lastCompletedStep,long stepsCompleted,
                boolean checkpointCommitted,String checkpointPath,String checkpointIdentity,
                boolean continuationPermitted,boolean paused,boolean automaticResumePermitted,
                boolean genuineFailure){
            this.terminalOutcome=terminalOutcome; this.stopReason=stopReason;
            this.lastCompletedStep=lastCompletedStep; this.stepsCompleted=stepsCompleted;
            this.checkpointCommitted=checkpointCommitted; this.checkpointPath=checkpointPath;
            this.checkpointIdentity=checkpointIdentity; this.continuationPermitted=continuationPermitted;
            this.paused=paused; this.automaticResumePermitted=automaticResumePermitted;
            this.genuineFailure=genuineFailure;
        }

        /** Canonical genuine execution failure. */
        static Outcome failure(){ return new Outcome(FAILED,null,-1,-1,false,null,null,false,false,false,true); }

        /** Canonical controlled user cancellation without a checkpoint. */
        static Outcome userCancellation(){ return new Outcome(CANCELLED,"user_cancellation",-1,-1,false,null,null,false,false,false,false); }

        /** The authoritative wire outcome carries exactly these eleven keys. */
        private static boolean exactSchema(JSONObject o){
            if(o==null || o.length()!=KEYS.length) return false;
            java.util.Iterator<String> names=o.keys();
            while(names.hasNext()){
                String key=names.next();
                boolean known=false;
                for(String allowed:KEYS) if(allowed.equals(key)){ known=true; break; }
                if(!known) return false;
            }
            for(String key:KEYS) if(!o.has(key)) return false;
            return true;
        }

        private static Boolean bool(JSONObject o,String key){
            Object v=o.opt(key);
            return v instanceof Boolean ? (Boolean)v : null;
        }

        private static String optionalText(JSONObject o,String key){
            Object v=o.opt(key);
            if(v==null || v==JSONObject.NULL) return null;
            return v instanceof String ? (String)v : "\u0000invalid";
        }

        /** Absent/null is -1; any malformed, fractional, negative or out-of-range value is Long.MIN_VALUE. */
        private static long step(JSONObject o,String key){
            Object v=o.opt(key);
            if(v==null || v==JSONObject.NULL) return -1;
            if(!(v instanceof Integer) && !(v instanceof Long)) return Long.MIN_VALUE;
            long n=((Number)v).longValue();
            return n < 0 ? Long.MIN_VALUE : n;
        }

        /** Verified checkpoint identities are lowercase SHA-256 hex digests. */
        private static boolean verifiedIdentity(String value){
            if(value==null || value.length()!=64) return false;
            for(int i=0;i<64;i++){
                char c=value.charAt(i);
                if(!((c>='0'&&c<='9')||(c>='a'&&c<='f'))) return false;
            }
            return true;
        }

        /** True only for a coherent successful completion outcome with no stop data. */
        static boolean completed(JSONObject o){
            try{
                if(!exactSchema(o) || !COMPLETED.equals(o.opt("terminal_outcome"))) return false;
                if(o.opt("stop_reason")!=JSONObject.NULL) return false;
                Boolean genuine=bool(o,"genuine_failure");
                if(genuine==null || genuine) return false;
                for(String key: new String[]{"checkpoint_committed","continuation_permitted","paused","automatic_resume_permitted"}){
                    Boolean v=bool(o,key);
                    if(v==null || v) return false;
                }
                for(String key: new String[]{"checkpoint_path","checkpoint_identity","last_completed_step","steps_completed"}){
                    if(o.opt(key)!=JSONObject.NULL) return false;
                }
                return true;
            }catch(RuntimeException e){
                return false;
            }
        }

        /** Parse an error outcome. Returns a genuine failure for anything malformed. */
        static Outcome forError(JSONObject o){
            try{
                if(!exactSchema(o)) return failure();
                Object terminal=o.opt("terminal_outcome");
                if(!(terminal instanceof String)) return failure();
                String t=(String)terminal;
                // A response carrying an error cannot be a successful completion.
                if(!CANCELLED.equals(t) && !PAUSED.equals(t) && !STOPPED.equals(t) && !FAILED.equals(t))
                    return failure();
                Boolean genuine=bool(o,"genuine_failure");
                if(genuine==null) return failure();
                boolean gf=genuine;
                String reason=optionalText(o,"stop_reason");
                if("\u0000invalid".equals(reason)) return failure();
                Boolean committedRaw=bool(o,"checkpoint_committed");
                Boolean continuationRaw=bool(o,"continuation_permitted");
                Boolean pausedRaw=bool(o,"paused");
                Boolean resumeRaw=bool(o,"automatic_resume_permitted");
                if(committedRaw==null || continuationRaw==null || pausedRaw==null || resumeRaw==null)
                    return failure();
                boolean committed=committedRaw, continuation=continuationRaw;
                boolean paused=pausedRaw, autoResume=resumeRaw;
                long last=step(o,"last_completed_step"), steps=step(o,"steps_completed");
                if(last==Long.MIN_VALUE || steps==Long.MIN_VALUE) return failure();
                String path=optionalText(o,"checkpoint_path"), identity=optionalText(o,"checkpoint_identity");
                if("\u0000invalid".equals(path) || "\u0000invalid".equals(identity)) return failure();
                if(FAILED.equals(t)){
                    if(!gf || reason!=null || committed || continuation || paused || autoResume
                            || path!=null || identity!=null || last!=-1 || steps!=-1)
                        return failure();
                    return failure();
                }
                if(gf || reason==null) return failure();
                if(CANCELLED.equals(t)){
                    if(paused || autoResume) return failure();
                    if("safe_boundary_stop".equals(reason)){
                        if(last < 0 || steps < 0 || steps > last) return failure();
                        if(committed){
                            // A committed checkpoint needs an absolute private
                            // path and the verified 64-hex content identity.
                            if(path==null || !path.startsWith("/") || path.length()<2
                                    || !verifiedIdentity(identity))
                                return failure();
                        }else if(continuation || path!=null || identity!=null){
                            // An uncommitted safe-boundary stop never exposes a
                            // checkpoint path, identity or continuation.
                            return failure();
                        }
                    }else if("user_cancellation".equals(reason)
                            || "publication_cancellation".equals(reason)){
                        if(committed || continuation || path!=null || identity!=null
                                || last!=-1 || steps!=-1) return failure();
                    }else return failure();
                }else if(PAUSED.equals(t)){
                    if(!"thermal_pause".equals(reason) || !paused || !autoResume || committed
                            || continuation || path!=null || identity!=null || last!=-1 || steps!=-1)
                        return failure();
                }else if(STOPPED.equals(t)){
                    if(!"hard_stop".equals(reason) || paused || autoResume || committed
                            || continuation || path!=null || identity!=null || last!=-1 || steps!=-1)
                        return failure();
                }else return failure();
                if(continuation && !committed) return failure();
                return new Outcome(t,reason,last,steps,committed,path,identity,continuation,paused,
                    autoResume,false);
            }catch(RuntimeException e){
                return failure();
            }
        }
    }

    /** Typed stop raised by the native boundary, carrying the structured outcome. */
    static final class StopException extends IOException {
        final Outcome outcome;
        StopException(String message, Outcome outcome){
            super(message==null || message.isEmpty() ? "Native job stopped" : message);
            this.outcome=outcome;
        }
    }

    /**
     * Typed controlled cancellation raised by Java-owned work loops (local
     * download, import and export). It is not an execution failure and never
     * depends on message text; the message is presentation data only.
     */
    static final class CancelledException extends IOException {
        CancelledException(String message, Throwable cause){
            super(message==null || message.isEmpty() ? "Job stopped at a safe boundary" : message, cause);
        }
        Outcome outcome(){ return Outcome.userCancellation(); }
    }

    static IOException cancelled(String message){ return new CancelledException(message, null); }

    static IOException cancelled(String message, Throwable cause){
        return new CancelledException(message, cause);
    }

    /** True only for a controlled user cancellation, typed native or Java-owned. */
    static boolean isCancelled(Throwable failure){
        if(failure instanceof CancelledException) return true;
        if(failure instanceof StopException){
            Outcome o=((StopException)failure).outcome;
            return Outcome.CANCELLED.equals(o.terminalOutcome) && !o.genuineFailure;
        }
        return false;
    }

    static String raw(JSONObject request) throws Exception {
        if (job.get()!=null) request.put("jobId",job.get());
        String raw = run(request.toString());
        if (raw == null) throw new IOException("Native response unavailable");
        return raw;
    }

    /**
     * Raw request string entry used by the checks-harness request-admission
     * negative controls (malformed JSON and duplicate-key requests cannot be
     * represented as a JSONObject). Production callers use raw/call/checked.
     */
    static String rawText(String request) throws Exception {
        String raw = run(request);
        if (raw == null) throw new IOException("Native response unavailable");
        return raw;
    }

    static JSONObject call(JSONObject request) throws Exception {
        JSONObject reply=new JSONObject(raw(request));
        if(reply.has("error")){
            // Internal diagnostics only: keep the failing operation and raw
            // Vulkan result code in logcat. The UI receives the plain rewrite.
            try{
                android.util.Log.e("HierarchOS.Native","op="+request.optString("op","")
                    +" error="+reply.optString("error",""));
            }catch(RuntimeException ignored){}
        }
        return reply;
    }

    static StopException stop(JSONObject reply){
        return new StopException(reply.optString("error",""), Outcome.forError(reply.optJSONObject("outcome")));
    }

    /**
     * A success reply must carry a coherent completed outcome. Any missing or
     * contradictory outcome fails closed as a genuine failure.
     */
    static JSONObject requireCompleted(JSONObject reply) throws IOException {
        if (reply == null || !Outcome.completed(reply.optJSONObject("outcome")))
            throw new StopException("Native job returned no completed outcome", Outcome.failure());
        return reply;
    }

    static JSONObject checked(JSONObject request) throws Exception {
        JSONObject reply = call(request);
        if (reply.has("error")) throw stop(reply);
        return requireCompleted(reply);
    }
}
