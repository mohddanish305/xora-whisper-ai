#!/usr/bin/env python3
"""Build training/convert_xora_to_onnx.ipynb for Colab.
Converts the fine-tuned Xora Whisper AI (HF transformers safetensors,
79.5 MB fp16) into sherpa-onnx ONNX files for the Flutter package:
  encoder.int8.onnx + decoder.int8.onnx + tokens.txt
Uses the official sherpa-onnx export script (scripts/whisper/export-onnx.py),
with the model's weights remapped from transformers key names to
openai-whisper key names first (the script only knows stock models).
Also smoke-tests the export on Hindi audio and reports file sizes
(and whether the total stays under the 100 MB limit).
Run on Colab (CPU is fine, ~10-15 min). Model source: Drive
MyDrive/voice_command_ai/model_whisper_tiny/whisper-tiny-hindi-final/
(or a local ./whisper-tiny-hindi-final/ folder).
"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells=[]
cells.append(md("""# Convert Xora Whisper AI → sherpa-onnx ONNX (Flutter ke liye)
**Xora Whisper AI** (fine-tuned whisper-tiny Hindi, 79.5 MB fp16) ko
**sherpa-onnx ONNX** files me convert karo, taaki Flutter package
(`XoraWhisperTranscriber`) use phone par fully offline chala sake.

Output (3 files):
- `encoder.int8.onnx`, `decoder.int8.onnx`, `tokens.txt`

Official script: https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/whisper/export-onnx.py
— wo sirf stock OpenAI models ko jaanta hai, isliye pehle hamare
fine-tuned model ke weights ko transformers key names se openai-whisper
key names me remap karte hain, phir script chalate hain.

Model source: Drive `MyDrive/voice_command_ai/model_whisper_tiny/whisper-tiny-hindi-final/`
(agar Drive me nahi hai to pehle Kaggle Output se Drive me copy karo).
Run: Colab, CPU kaafi hai, ~10-15 min.
"""))

cells.append(code("""# Step 1: Install + sherpa-onnx clone
!pip install -q torch openai-whisper onnxruntime onnx librosa soundfile safetensors datasets gtts
!git clone -q https://github.com/k2-fsa/sherpa-onnx/ 2>&1 | tail -2
print("installed + cloned")
"""))

cells.append(code("""# Step 2: Find the fine-tuned Xora model (Drive first, local folder second)
from google.colab import drive
drive.mount('/content/drive')
import os
candidates = [
    "/content/drive/MyDrive/voice_command_ai/model_whisper_tiny/whisper-tiny-hindi-final",
    "./whisper-tiny-hindi-final",
]
model_dir = None
for p in candidates:
    if os.path.exists(os.path.join(p, "model.safetensors")):
        model_dir = p
        break
print("model dir:", model_dir)
assert model_dir is not None, "STOP: fine-tuned model nahi mila — pehle Kaggle Version 5 Output (model_whisper_tiny/whisper-tiny-hindi-final/) ko Drive MyDrive/voice_command_ai/model_whisper_tiny/ me copy karo, phir dobara chalao."
print(sorted(os.listdir(model_dir)))
"""))

cells.append(code("""# Step 3: Remap HF transformers weights -> openai-whisper checkpoint (.pt)
# transformers keys: model.encoder.layers.0.self_attn.q_proj.weight ...
# openai-whisper keys: encoder.blocks.0.attn.query.weight ...
# Verification: remapped keys must EXACTLY equal stock tiny's keys.
import json, torch
from safetensors.torch import load_file

sd = load_file(os.path.join(model_dir, "model.safetensors"))
print("source tensors:", len(sd))
cfg = json.load(open(os.path.join(model_dir, "config.json")))
print("config: d_model", cfg["d_model"], "| enc layers", cfg["encoder_layers"],
      "| dec layers", cfg["decoder_layers"], "| vocab", cfg["vocab_size"])

def enc_block(i, kind):
    # kind: 'self' only (encoder has no cross-attention)
    return {
        f"model.encoder.layers.{i}.self_attn.q_proj.weight": f"encoder.blocks.{i}.attn.query.weight",
        f"model.encoder.layers.{i}.self_attn.q_proj.bias": f"encoder.blocks.{i}.attn.query.bias",
        f"model.encoder.layers.{i}.self_attn.k_proj.weight": f"encoder.blocks.{i}.attn.key.weight",
        f"model.encoder.layers.{i}.self_attn.k_proj.bias": f"encoder.blocks.{i}.attn.key.bias",
        f"model.encoder.layers.{i}.self_attn.v_proj.weight": f"encoder.blocks.{i}.attn.value.weight",
        f"model.encoder.layers.{i}.self_attn.v_proj.bias": f"encoder.blocks.{i}.attn.value.bias",
        f"model.encoder.layers.{i}.self_attn.out_proj.weight": f"encoder.blocks.{i}.attn.out.weight",
        f"model.encoder.layers.{i}.self_attn.out_proj.bias": f"encoder.blocks.{i}.attn.out.bias",
        f"model.encoder.layers.{i}.self_attn_layer_norm.weight": f"encoder.blocks.{i}.attn_ln.weight",
        f"model.encoder.layers.{i}.self_attn_layer_norm.bias": f"encoder.blocks.{i}.attn_ln.bias",
        f"model.encoder.layers.{i}.mlp.fc1.weight": f"encoder.blocks.{i}.mlp.0.weight",
        f"model.encoder.layers.{i}.mlp.fc1.bias": f"encoder.blocks.{i}.mlp.0.bias",
        f"model.encoder.layers.{i}.mlp.fc2.weight": f"encoder.blocks.{i}.mlp.2.weight",
        f"model.encoder.layers.{i}.mlp.fc2.bias": f"encoder.blocks.{i}.mlp.2.bias",
        f"model.encoder.layers.{i}.final_layer_norm.weight": f"encoder.blocks.{i}.mlp_ln.weight",
        f"model.encoder.layers.{i}.final_layer_norm.bias": f"encoder.blocks.{i}.mlp_ln.bias",
    }

def dec_block(i):
    m = {}
    for attn, prefix in [("self_attn", "attn"), ("encoder_attn", "cross_attn")]:
        for proj, name in [("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value"), ("out_proj", "out")]:
            m[f"model.decoder.layers.{i}.{attn}.{proj}.weight"] = f"decoder.blocks.{i}.{prefix}.{name}.weight"
            m[f"model.decoder.layers.{i}.{attn}.{proj}.bias"] = f"decoder.blocks.{i}.{prefix}.{name}.bias"
    m.update({
        f"model.decoder.layers.{i}.self_attn_layer_norm.weight": f"decoder.blocks.{i}.attn_ln.weight",
        f"model.decoder.layers.{i}.self_attn_layer_norm.bias": f"decoder.blocks.{i}.attn_ln.bias",
        f"model.decoder.layers.{i}.encoder_attn_layer_norm.weight": f"decoder.blocks.{i}.cross_attn_ln.weight",
        f"model.decoder.layers.{i}.encoder_attn_layer_norm.bias": f"decoder.blocks.{i}.cross_attn_ln.bias",
        f"model.decoder.layers.{i}.mlp.fc1.weight": f"decoder.blocks.{i}.mlp.0.weight",
        f"model.decoder.layers.{i}.mlp.fc1.bias": f"decoder.blocks.{i}.mlp.0.bias",
        f"model.decoder.layers.{i}.mlp.fc2.weight": f"decoder.blocks.{i}.mlp.2.weight",
        f"model.decoder.layers.{i}.mlp.fc2.bias": f"decoder.blocks.{i}.mlp.2.bias",
        f"model.decoder.layers.{i}.final_layer_norm.weight": f"decoder.blocks.{i}.mlp_ln.weight",
        f"model.decoder.layers.{i}.final_layer_norm.bias": f"decoder.blocks.{i}.mlp_ln.bias",
    })
    return m

mapping = {
    "model.encoder.conv1.weight": "encoder.conv1.weight",
    "model.encoder.conv1.bias": "encoder.conv1.bias",
    "model.encoder.conv2.weight": "encoder.conv2.weight",
    "model.encoder.conv2.bias": "encoder.conv2.bias",
    "model.encoder.embed_pos.weight": "encoder.positional_embedding",
    "model.encoder.layer_norm.weight": "encoder.ln_post.weight",
    "model.encoder.layer_norm.bias": "encoder.ln_post.bias",
    "model.decoder.embed_tokens.weight": "decoder.token_embedding.weight",
    "model.decoder.embed_positions.weight": "decoder.positional_embedding",
    "model.decoder.layer_norm.weight": "decoder.ln.weight",
    "model.decoder.layer_norm.bias": "decoder.ln.bias",
}
for i in range(cfg["encoder_layers"]):
    mapping.update(enc_block(i, "self"))
for i in range(cfg["decoder_layers"]):
    mapping.update(dec_block(i))

# proj_out is tied to token_embedding in Whisper — verify and skip it.
if "proj_out.weight" in sd:
    same = torch.equal(sd["proj_out.weight"].float(), sd["model.decoder.embed_tokens.weight"].float())
    print("proj_out tied to token_embedding:", same)
    assert same, "proj_out differs from token_embedding — remap needs a separate output weight; stop and check."
    del sd["proj_out.weight"]

new_sd = {}
missing = []
for src, dst in mapping.items():
    if src not in sd:
        missing.append(src)
    else:
        new_sd[dst] = sd[src].float()
print("mapped tensors:", len(new_sd), "| missing source keys:", missing)
assert not missing, f"missing keys: {missing}"
unused = [k for k in sd if k not in mapping]
print("unused source keys:", unused)
assert not unused, f"unused keys: {unused}"

# Strong check: keys must exactly match stock openai-whisper tiny.
import whisper
stock = whisper.load_model("tiny")
stock_keys = set(stock.state_dict().keys())
print("stock tiny keys:", len(stock_keys), "| remapped keys:", len(new_sd))
assert set(new_sd.keys()) == stock_keys, (
    "key mismatch! extra: " + str(sorted(set(new_sd) - stock_keys))[:500] +
    " | missing: " + str(sorted(stock_keys - set(new_sd)))[:500])
print("KEY CHECK PASSED — remap is exact.")

dims = {
    "n_mels": cfg["num_mel_bins"],
    "n_audio_ctx": cfg["max_source_positions"],
    "n_audio_state": cfg["d_model"],
    "n_audio_head": cfg["encoder_attention_heads"],
    "n_audio_layer": cfg["encoder_layers"],
    "n_vocab": cfg["vocab_size"],
    "n_text_ctx": cfg["max_target_positions"],
    "n_text_state": cfg["d_model"],
    "n_text_head": cfg["decoder_attention_heads"],
    "n_text_layer": cfg["decoder_layers"],
}
print("dims:", dims)
torch.save({"dims": dims, "model_state_dict": new_sd}, "xora-whisper.pt")
print("saved xora-whisper.pt:", os.path.getsize("xora-whisper.pt") / 1e6, "MB")
# Smoke test: load it back as an openai-whisper model.
m = whisper.load_model("xora-whisper.pt")
print("loaded back OK, params:", sum(p.numel() for p in m.parameters()))
"""))

cells.append(code("""# Step 4: Patch the sherpa-onnx export script for our custom model + run it
# The script only knows stock model names. Patch two places:
#  1. --model choices: add "xora"
#  2. load_model(): add a branch that loads ./xora-whisper.pt
import re
p = "sherpa-onnx/scripts/whisper/export-onnx.py"
src = open(p).read()
assert '"medium-aishell",' in src
src2 = src.replace('"medium-aishell",', '"medium-aishell",\\n    "xora",', 1)
assert '"xora",' in src2
old_branch = '    elif name == "medium-aishell":'
assert old_branch in src2
src2 = src2.replace(
    old_branch,
    '    elif name == "xora":\\n'
    '        return whisper.load_model("./xora-whisper.pt")\\n'
    '    elif name == "medium-aishell":',
    1)
assert 'whisper.load_model("./xora-whisper.pt")' in src2
open(p, "w").write(src2)
print("patched export-onnx.py for xora")
"""))

cells.append(code("""# Step 5: Export to ONNX (fp32 + int8) + tokens.txt
!cd sherpa-onnx/scripts/whisper && python3 ./export-onnx.py --model xora 2>&1 | tail -20
print("export done")
!ls -lh sherpa-onnx/scripts/whisper/xora-*
"""))

cells.append(code("""# Step 6: Rename to the names the Flutter package expects + report sizes
import shutil, os
src_dir = "sherpa-onnx/scripts/whisper"
out_dir = "xora_onnx"
os.makedirs(out_dir, exist_ok=True)
for src_name, dst_name in [
    ("xora-encoder.int8.onnx", "encoder.int8.onnx"),
    ("xora-decoder.int8.onnx", "decoder.int8.onnx"),
    ("xora-tokens.txt", "tokens.txt"),
]:
    shutil.copy(os.path.join(src_dir, src_name), os.path.join(out_dir, dst_name))
total = 0
for f in sorted(os.listdir(out_dir)):
    size = os.path.getsize(os.path.join(out_dir, f))
    total += size
    print(f, f"{size/1e6:.2f} MB")
print(f"TOTAL: {total/1e6:.2f} MB | under 100 MB: {total < 100*1e6}")
if total >= 100*1e6:
    print("NOTE: ONNX total is over 100 MB. The safetensors model itself is 79.5 MB; "
          "the ONNX decoder keeps a large fp32 embedding. Fallback: convert to GGUF "
          "(whisper.cpp convert-hf-to-gguf.py, Q8_0 ~44 MB) and use whisper_cpp_flutter_plus instead.")
"""))

cells.append(code("""# Step 7: Smoke test — transcribe Hindi audio with the exported ONNX files
# Uses sherpa-onnx's own test.py + a FLEURS Hindi test sample.
from datasets import load_dataset
import soundfile as sf
fleurs = load_dataset("google/fleurs", "hi_in")
sample = fleurs["test"][0]
sf.write("hindi_test.wav", sample["audio"]["array"], sample["audio"]["sampling_rate"])
print("REF:", sample["transcription"])
"""))

cells.append(code("""!pip install -q kaldi-native-fbank
!cd sherpa-onnx/scripts/whisper && python3 ./test.py --encoder ../../xora_onnx/encoder.int8.onnx --decoder ../../xora_onnx/decoder.int8.onnx --tokens ../../xora_onnx/tokens.txt ../../../hindi_test.wav
"""))

cells.append(code("""# Step 8: Save the ONNX files to Drive (so they survive runtime recycle)
import shutil, os
dest = "/content/drive/MyDrive/voice_command_ai/model_xora_onnx"
os.makedirs(dest, exist_ok=True)
for f in ["encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"]:
    shutil.copy(os.path.join("xora_onnx", f), os.path.join(dest, f))
    print("copied", f, os.path.getsize(os.path.join(dest, f)), "bytes")
print("Drive folder:", os.listdir(dest))
print("\\nNext: upload these 3 files to Hugging Face repo danishappdev/xora-whisper-ai-onnx,")
print("then the Flutter app downloads them with ModelDownloader.downloadXoraOnnx().")
print("Done — Xora Whisper AI converted to sherpa-onnx ONNX.")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/convert_xora_to_onnx.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/convert_xora_to_onnx.ipynb with {len(cells)} cells")
