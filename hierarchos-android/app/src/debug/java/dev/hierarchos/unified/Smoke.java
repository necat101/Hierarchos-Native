package dev.hierarchos.unified;

import org.json.JSONObject;

/** Debug ART smoke test. Runs from the test DEX on Android with a matching .so. */
public final class Smoke {
    public static void main(String[] args) throws Exception {
        if (args.length!=1) throw new IllegalArgumentException("Expected staged GPT-2 folder");
        Native.cancel(0);
        JSONObject report=new JSONObject();
        JSONObject bad=Native.call(new JSONObject().put("op","validate").put("model",args[0]+"/missing"));
        if(!bad.has("error")) throw new AssertionError("Accepted missing model");
        report.put("missing",bad.getString("error"));
        for(int i=0;i<2;i++) {
            JSONObject inventory=Native.checked(new JSONObject().put("op","inspect"));
            if(!inventory.getBoolean("ready")) throw new AssertionError("No Adreno");
            report.put("inventory",inventory);
        }
        JSONObject request=new JSONObject().put("op","forward").put("model",args[0]).put("batch",1)
                .put("sequence",2).put("ids",new org.json.JSONArray("[1,5]"))
                .put("mask",new org.json.JSONArray("[1,1]"));
        JSONObject run=Native.checked(request);
        if(run.getJSONObject("result").getJSONArray("logits_bits").length()!=640 ||
           run.getJSONObject("trace").getJSONArray("completed").length()==0)
            throw new AssertionError("No GPU output");
        report.put("forward",run);
        report.put("progress",Native.progress());
        Native.cancel(0);
        report.put("reopen",Native.checked(new JSONObject().put("op","inspect")).getBoolean("ready"));
        System.out.println(report);
    }
}
