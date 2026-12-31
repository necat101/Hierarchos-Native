"""Stage local Studio fixtures and retrieve the exact artifacts emitted on-device."""
import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("root",type=Path)
parser.add_argument("cases",nargs="+")
args=parser.parse_args()
root=args.root
adb=Path(os.environ["LOCALAPPDATA"])/"Android/Sdk/platform-tools/adb.exe"
pkg="dev.hierarchos.unified.studio"
cases={"bert":11,"albert":12,"bart":13,"t5":14,"switch_transformers":15,"llava":16}

def run(*cmd, **kw):
    return subprocess.run([str(adb),*cmd],stdout=subprocess.PIPE,check=True,**kw).stdout

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

def remote(path):
    return run("shell","run-as",pkg,"sha256sum",path).decode().split()[0]

def push(path,dest):
    with path.open("rb") as file:
        run("exec-in",f"run-as {pkg} sh -c 'cat > {dest}'",stdin=file)
    assert remote(dest)==digest(path), dest
    print("verified",dest,digest(path),flush=True)

def stage():
    for name,i in cases.items():
        folder=f"cache/samples/{i:012d}"
        run("shell","run-as",pkg,"mkdir","-p",folder)
        for member in ("config.json","tokenizer.json","tokenizer_config.json","model.safetensors"):
            push(root/"fixtures"/name/member,folder+"/"+member)
    for name in [*cases,"gpt2"]:
        push(root/"fixtures"/(name+".jsonl"),"cache/lxix-"+name+".jsonl")

def execute(name):
    evidence={}
    if name in ("gpt2","smol"):
        source=root/f"desktop-{name}.zip"
        push(source,"cache/"+source.name)
        evidence["desktop_sha256"]=digest(source)
    log=run("shell","am","instrument","-w","-r","-e","lxix",name,pkg+"/dev.hierarchos.unified.StudioCheck",timeout=1200)
    (root/f"device-{name}.log").write_bytes(log)
    print(log.decode(errors="replace")[-1700:],flush=True)
    if b"INSTRUMENTATION_CODE: -1" not in log or b"INSTRUMENTATION_RESULT: failure" in log:
        raise RuntimeError("Instrumentation failed: "+name)
    dest=root/f"phone-{name}.zip"
    src="cache/"+dest.name
    dest.write_bytes(run("exec-out","run-as",pkg,"cat",src))
    evidence["phone_sha256"]=digest(dest)
    assert remote(src)==digest(dest)
    with zipfile.ZipFile(dest) as archive:
        assert archive.testzip() is None
        if name=="smol":
            assert "adapter_identity.json" in archive.namelist()
        else:
            m=json.loads(archive.read("hierarchos_full_training.json"))
            assert m["optimizer_step"]==m["embedding_step"]==1
            assert m["dataset"]["cursor"]==1 and m["dataset"]["identity"]==digest(root/"fixtures"/(name+".jsonl"))
            assert set(m["tensors"]) >= {"w.embedding.weight","m.embedding.weight","v.embedding.weight"}
            for shard in m["shards"]:
                assert hashlib.sha256(archive.read(shard["file"])).hexdigest()==shard["sha256"]
            if b"INSTRUMENTATION_RESULT: dataset_import=" in log:
                src="cache/continued-"+name+".zip"
                next_path=root/("continued-"+name+".zip")
                next_path.write_bytes(run("exec-out","run-as",pkg,"cat",src))
                assert remote(src)==digest(next_path)
                with zipfile.ZipFile(next_path) as after:
                    n=json.loads(after.read("hierarchos_full_training.json"))
                    assert n["optimizer_step"]==2 and n["embedding_step"]==2
                    assert n["dataset"]["cursor"]==0 and n["dataset"]["epoch"]==1
                    def weights(z,meta):
                        data={}
                        for shard in meta["shards"]:
                            raw=z.read(shard["file"])
                            assert hashlib.sha256(raw).hexdigest()==shard["sha256"]
                            data[shard["file"]]=raw[shard["data_start"]:]
                        return {k:data[t["shard"]][t["offset"]:t["offset"]+t["bytes"]]
                                for k,t in meta["tensors"].items()}
                    first,second=weights(archive,m),weights(after,n)
                    for prefix in ("w.","m.","v."):
                        group=prefix+("vision." if name=="llava" else "")
                        changed=sum(first[k]!=second[k] for k in first if k.startswith(group))
                        assert changed,group
                        evidence[group+"changed"]=changed
            evidence["inventory"]=m["parameter_inventory_sha256"]
            evidence["tensors"]=m["tensor_count"]
    (root/f"identity-{name}.json").write_text(json.dumps(evidence,indent=2))
    print(name,evidence,flush=True)

_expected_model=os.environ.get("HIERARCHOS_DEVICE_MODEL","")
assert _expected_model,"set HIERARCHOS_DEVICE_MODEL to your device's ro.product.model"
assert run("shell","getprop","ro.product.model").strip().decode()==_expected_model
for case in args.cases:
    if case=="stage": stage()
    elif case in cases or case in ("gpt2","smol"): execute(case)
    else: raise ValueError(case)
