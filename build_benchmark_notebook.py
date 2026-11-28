#!/usr/bin/env python3
"""Build benchmark_xora_whisper.ipynb for Kaggle.
FULL benchmark of the trained model — no retraining:
  Xora Whisper AI (fine-tuned whisper-tiny, from the Version 5 Output, attached as Kaggle input)
  vs base openai/whisper-tiny, on the FULL FLEURS hi_in test set (418 samples).
  Also reports the first-100-sample WER for direct comparison with Version 5 (64.7%).
  Metrics: WER + avg latency for both models.
Save results to /kaggle/working/benchmark_xora_whisper/benchmark_results.json
Run: new Kaggle notebook (import this .ipynb), attach Version 5 notebook Output as input,
Settings GPU T4 x2 + Internet ON, Save & Run All (~15-20 min).
"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells=[]
cells.append(md("""# Benchmark — Xora Whisper AI (fine-tuned whisper-tiny) — Kaggle
**No retraining** — ye notebook sirf benchmark karta hai:
- **Model:** fine-tuned whisper-tiny **"Xora Whisper AI"** (Version 5 Output se, Kaggle input ke roop me attach karo)
- **vs base:** openai/whisper-tiny
- **Test set:** FULL FLEURS hi_in test — **418 samples** (Version 5 me sirf 100 the)
- **Metrics:** WER + avg latency, dono models ke liye. Pehle 100 samples ka WER bhi alag se, taaki Version 5 ke 64.7% se seedha compare ho.
- **Save:** `benchmark_results.json` → `/kaggle/working/benchmark_xora_whisper/`
- Settings: GPU T4 x2, Internet ON. Run time ~15-20 min.
"""))

cells.append(code("""# Step 1: Install + GPU check
!pip install -q transformers torch torchaudio jiwer soundfile
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""))

cells.append(code("""# Step 2: Load FLEURS Hindi (hi_in) — full test set (418 samples)
from datasets import load_dataset
print("Loading FLEURS hi_in...")
fleurs = load_dataset("google/fleurs", "hi_in")
print("train:", len(fleurs["train"]), "| validation:", len(fleurs["validation"]), "| test:", len(fleurs["test"]))
print("example test:", fleurs["test"][0])
"""))

cells.append(code("""# Step 3: Find the fine-tuned model (Version 5 Output attached as Kaggle input)
# Kaggle input mounts at /kaggle/input/<slug>/ — Version 5 Output me model is jagah hai:
#   model_whisper_tiny/whisper-tiny-hindi-final/
# Kuch possible paths check karo; jo mile use karo. Na mile to saaf ruk jao.
import os, glob
candidates = [
    "/kaggle/input/notebookb2b6928100/model_whisper_tiny/whisper-tiny-hindi-final",
    "/kaggle/input/notebookb2b6928100/whisper-tiny-hindi-final",
    "./whisper-tiny-hindi-final",
]
found = None
for p in candidates:
    if os.path.exists(os.path.join(p, "model.safetensors")):
        found = p
        break
if found is None:
    # koi bhi attached input me dhoondo
    hits = glob.glob("/kaggle/input/**/whisper-tiny-hindi-final/model.safetensors", recursive=True)
    if hits:
        found = os.path.dirname(hits[0])
print("kaggle input contents:", os.listdir("/kaggle/input") if os.path.exists("/kaggle/input") else "NO /kaggle/input")
print("fine-tuned model path:", found)
assert found is not None, "STOP: fine-tuned model nahi mila — Version 5 notebook (notebookb2b6928100) ka Output is notebook me 'Add input' se attach karo, phir dobara chalao."
print("model files:", sorted(os.listdir(found)))
ft_model_path = found
"""))

cells.append(code("""# Step 4: FULL benchmark — 418 test samples, base vs fine-tuned (WER + latency)
# Wahi transcribe_with jo Version 5 me kaam kiya tha: 30s trim + per-sample try/except,
# taaki ek lamba/kharab sample poora benchmark na roke.
import jiwer, time
from transformers import pipeline

def transcribe_with(pipe, data):
    hyps, times = [], []
    skipped = 0
    for r in data:
        arr = r["audio"]["array"]
        sr = r["audio"]["sampling_rate"]
        max_len = sr * 30
        if len(arr) > max_len:
            arr = arr[:max_len]
        t0 = time.time()
        try:
            out = pipe({"array": arr, "sampling_rate": sr})
            hyps.append(out["text"].strip())
        except Exception as e:
            print("sample skipped (transcribe error):", type(e).__name__, str(e)[:120])
            hyps.append("")
            skipped += 1
        times.append(time.time()-t0)
    if skipped:
        print(f"transcribe skipped {skipped} samples (empty hyp used)")
    return hyps, times

test_all = fleurs["test"]
refs_all = [r["transcription"] for r in test_all]
print("test samples:", len(test_all))
device = 0 if torch.cuda.is_available() else -1

print("Evaluating BASE whisper-tiny (418 test samples)...")
base_pipe = pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device=device)
base_hyps, base_times = transcribe_with(base_pipe, test_all)
base_wer = jiwer.wer(refs_all, base_hyps)
base_wer_100 = jiwer.wer(refs_all[:100], base_hyps[:100])
base_lat = sum(base_times)/len(base_times)
print(f"BASE WER (418): {base_wer:.4f} ({base_wer*100:.1f}%) | first-100: {base_wer_100*100:.1f}% | avg latency: {base_lat:.2f}s")

print("Evaluating FINE-TUNED Xora Whisper AI (418 test samples)...")
ft_pipe = pipeline("automatic-speech-recognition", model=ft_model_path, device=device)
ft_hyps, ft_times = transcribe_with(ft_pipe, test_all)
ft_wer = jiwer.wer(refs_all, ft_hyps)
ft_wer_100 = jiwer.wer(refs_all[:100], ft_hyps[:100])
ft_lat = sum(ft_times)/len(ft_times)
print(f"FINE-TUNED WER (418): {ft_wer:.4f} ({ft_wer*100:.1f}%) | first-100: {ft_wer_100*100:.1f}% | avg latency: {ft_lat:.2f}s")
print(f"Improvement (418): {(base_wer-ft_wer)*100:.1f} points (base {base_wer*100:.1f}% -> fine-tuned {ft_wer*100:.1f}%)")
print("Version 5 reference (100 samples): base 273.0% -> fine-tuned 64.7%.")
print("Reference: fine-tuned whisper-SMALL was 31.1% WER (926 MB) — tiny is worse on WER but under 100 MB.")
for ref, b, f in list(zip(refs_all, base_hyps, ft_hyps))[:5]:
    print("REF :", ref)
    print("BASE:", b)
    print("FT  :", f)
    print()
"""))

cells.append(code("""# Step 5: Save benchmark results to /kaggle/working
import json, os
results = {
  "model": "Xora Whisper AI — openai/whisper-tiny fine-tuned on FLEURS hi_in (5 epochs, lr 1e-5, batch 8x2, fp16)",
  "n_test": len(refs_all),
  "base_wer": float(base_wer),
  "finetuned_wer": float(ft_wer),
  "base_wer_first100": float(base_wer_100),
  "finetuned_wer_first100": float(ft_wer_100),
  "base_latency_s": float(base_lat),
  "finetuned_latency_s": float(ft_lat),
  "improvement_points": float((base_wer-ft_wer)*100),
  "reference_version5_100samples": {"base_wer": 2.7296, "finetuned_wer": 0.6466},
  "reference_whisper_small_finetuned_wer": 0.3105,
  "model_size_mb": 79.485178,
}
out_dir = "/kaggle/working/benchmark_xora_whisper"
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "benchmark_results.json"), "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2, ensure_ascii=False))
print("\\nSaved to /kaggle/working/benchmark_xora_whisper/benchmark_results.json")
print("Done — Xora Whisper AI benchmarked on the full 418-sample FLEURS test set.")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/benchmark_xora_whisper.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/benchmark_xora_whisper.ipynb with {len(cells)} cells")
