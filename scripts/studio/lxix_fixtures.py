"""Build compact local Studio smoke packages without downloading any weights."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers

cli = argparse.ArgumentParser()
cli.add_argument("root", type=Path)
cli.add_argument("tiny_gpt2", type=Path)
cli.add_argument("seq2seq", type=Path)
args = cli.parse_args()
rng = np.random.default_rng(428)

def package(name, config, tensors):
    folder = args.root / name
    folder.mkdir(parents=True, exist_ok=True)
    vocab = {"[UNK]": 0, "[MASK]": 1, "red": 2, "sky": 3, "blue": 4}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["[MASK]"])
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({"mask_token": "[MASK]"}))
    (folder / "config.json").write_text(json.dumps(config))
    save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})

def dataset(name, row, other=None):
    lines = [json.dumps(r, separators=(",", ":")) for r in [row, other or row]]
    (args.root / (name + ".jsonl")).write_bytes("\n".join(lines).encode())

def rand(*shape):
    return (rng.normal(size=shape) * .02).astype("float32")

args.root.mkdir(parents=True, exist_ok=True)
shutil.copytree(args.tiny_gpt2, args.root / "gpt2", dirs_exist_ok=True)
dataset("gpt2", {"input_ids":[1,2,3,4,5]}, {"input_ids":[6,7,8,9,10]})
dataset("smol", {"input_ids":[1,2,3,4,5]}, {"input_ids":[6,7,8,9,10]})
for name in ("bert", "albert"):
    albert = name == "albert"
    e = 8 if albert else 16
    cfg = dict(model_type=name, hidden_size=16, intermediate_size=28, vocab_size=37,
               max_position_embeddings=8, num_attention_heads=4, num_hidden_layers=2,
               type_vocab_size=2, hidden_dropout_prob=0., attention_probs_dropout_prob=0.,
               hidden_act="gelu", layer_norm_eps=1.e-12, position_embedding_type="absolute",
               pad_token_id=0, tie_word_embeddings=True, is_decoder=False, add_cross_attention=False)
    data = {}
    def linear(key, out=16, inp=16):
        data[key+".weight"] = rand(out,inp)
        data[key+".bias"] = rand(out)
    def norm(key, size=16):
        data[key+".weight"] = np.ones(size,dtype="float32")
        data[key+".bias"] = rand(size)
    for key, size in [("word",37),("position",8),("token_type",2)]:
        data[f"{name}.embeddings.{key}_embeddings.weight"] = rand(size,e)
    norm(name+".embeddings.LayerNorm",e)
    if albert:
        cfg.update(embedding_size=e, num_hidden_groups=1, inner_group_num=1)
        linear("albert.encoder.embedding_hidden_mapping_in",16,e)
        prefix = "albert.encoder.albert_layer_groups.0.albert_layers.0."
        for k in ("query","key","value","dense"):
            linear(prefix+"attention."+k)
        norm(prefix+"attention.LayerNorm")
        norm(prefix+"full_layer_layer_norm")
        linear(prefix+"ffn",28,16)
        linear(prefix+"ffn_output",16,28)
        linear("predictions.dense",e,16)
        norm("predictions.LayerNorm",e)
        data["predictions.bias"] = rand(37)
    else:
        for layer in range(2):
            prefix = f"bert.encoder.layer.{layer}."
            for k in ("query","key","value"):
                linear(prefix+"attention.self."+k)
            linear(prefix+"attention.output.dense")
            norm(prefix+"attention.output.LayerNorm")
            norm(prefix+"output.LayerNorm")
            linear(prefix+"intermediate.dense",28,16)
            linear(prefix+"output.dense",16,28)
        linear("cls.predictions.transform.dense")
        norm("cls.predictions.transform.LayerNorm")
        data["cls.predictions.bias"] = rand(37)
    package(name, cfg, data)
    dataset(name, {"input_ids":[2,1,3,0],"labels":[-100,4,-100,-100],"attention_mask":[1,1,1,0]}, {"text":"red sky blue"})

for name in ("bart","t5","switch_transformers"):
    folder = args.seq2seq / name / "unmasked/model/text"
    cfg = json.loads((folder/"config.json").read_bytes())
    cfg.setdefault("decoder_start_token_id",cfg["pad_token_id"])
    package(name,cfg,load_file(str(folder/"model.safetensors")))
    dataset(name, {"source_ids":[3,5,1],"source_attention_mask":[1,1,0],"target_ids":[7,8,9,2]},
                  {"source":"red sky","target":"blue sky"})
fixture = args.seq2seq / "bart/unmasked"
folder = fixture / "model/image"
cfg = json.loads((folder/"config.json").read_bytes())
cfg.update(model_type="llava", text_config=dict(model_type="llama",vocab_size=32,hidden_size=16,
    intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,
    max_position_embeddings=16,rms_norm_eps=1e-5,hidden_act="silu",tie_word_embeddings=False,
    attention_bias=False,attention_dropout=0.,rope_theta=10000.))
data = load_file(str(folder/"model.safetensors"))
base = "model.language_model."
data[base+"embed_tokens.weight"] = rand(32,16)
data["lm_head.weight"] = rand(32,16)
for k in ["norm","layers.0.input_layernorm","layers.0.post_attention_layernorm"]:
    data[base+k+".weight"] = np.ones(16,dtype="float32")
for k in "qkvo":
    data[base+f"layers.0.self_attn.{k}_proj.weight"] = rand(16,16)
for k in ["gate","up","down"]:
    data[base+f"layers.0.mlp.{k}_proj.weight"] = rand(16,32) if k=="down" else rand(32,16)
package("llava",cfg,data)
rgb = np.asarray(json.loads((fixture/"input.json").read_bytes())["rgb"],dtype=np.float32).reshape(-1,8,8,3)
def image(index):
    return dict(input_ids=[1,31,31,31,31,7,3,2],pixel_values=(rgb[index].transpose(2,0,1)/255).flatten().tolist())
dataset("llava",image(0),image(1))
