#!/usr/bin/env python3
"""Build svarah_asr_test.ipynb for Google Colab"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells = []
cells.append(md("""# Svarah ASR Test — sunne wala part
**Goal:** Kaun sa ASR Indian-accented English / Hindi ko behtar samajhta hai?
Test set: ai4bharat/Svarah — 9.6 hours, 117 speakers, 65 districts, read + spontaneous speech.
Models to compare (same audio, same 50 samples):
- A: ai4bharat/indic-conformer-600m-multilingual (0.6B, Indic ASR)
- B: openai/whisper-large-v3-turbo (faster Whisper variant)

**Gated dataset note:** Svarah gated hai — HF dataset page par agree karna padta hai (share contact info). Agar load fail ho to notebook wahi error dikhayega aur fallback ke taur par google/fleurs Hindi (hi_in) se test karega. Koi file download nahi hoti, koi sign-in change nahi hota.
"""))

cells.append(code("""# Step 1: Install + T4 GPU
!pip install -q transformers datasets torch torchaudio jiwer librosa soundfile accelerate
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
"""))

cells.append(code("""# Step 2: Load Svarah (50 samples, streaming — poora 9.6h download nahi karna)
from datasets import load_dataset
import traceback

SAMPLES = 50
rows = []
try:
    ds = load_dataset("ai4bharat/Svarah", split="test", streaming=True)
    print("Svarah columns:", ds.features)
    for i, r in enumerate(ds):
        if i >= SAMPLES: break
        rows.append(r)
    print(f"loaded {len(rows)} Svarah samples")
    print("example keys:", rows[0].keys())
    print("example transcription:", rows[0].get("transcription") or rows[0].get("text") or rows[0].get("sentence"))
except Exception as e:
    print("SVARAH LOAD FAILED (likely gated):", type(e).__name__, str(e)[:500])
    print("Fallback: google/fleurs hi_in se test karenge. Svarah access ke liye HF page par agree karna hoga:")
    print("https://huggingface.co/datasets/ai4bharat/Svarah")
    traceback.print_exc()
    try:
        ds = load_dataset("google/fleurs", "hi_in", split="test", streaming=True)
        for i, r in enumerate(ds):
            if i >= SAMPLES: break
            rows.append(r)
        print(f"fallback FLEURS hi_in loaded {len(rows)} samples")
    except Exception as e2:
        print("Fallback bhi fail:", e2)
        raise
"""))

cells.append(code("""# Step 3: Normalise rows -> (audio array, sample_rate, reference text)
import numpy as np
def get_text(r):
    for k in ["transcription", "text", "sentence", "transcript"]:
        if k in r and r[k]:
            return str(r[k]).strip()
    return ""
def get_audio(r):
    a = r.get("audio")
    if isinstance(a, dict) and "array" in a:
        return np.array(a["array"], dtype=np.float32), int(a["sampling_rate"])
    return None, None

data = []
for r in rows:
    audio, sr = get_audio(r)
    txt = get_text(r)
    if audio is not None and txt:
        data.append((audio, sr, txt))
print(f"usable samples: {len(data)} / {len(rows)}")
for _, _, t in data[:5]:
    print("REF:", t)
"""))

cells.append(code("""# Step 4: ASR helper — transcribe + time it
import time
from transformers import pipeline

device = 0 if torch.cuda.is_available() else -1
print("device:", "cuda" if device == 0 else "cpu")

def test_model(model_id, lang=None):
    print(f"\\n=== Loading {model_id} ===")
    t0 = time.time()
    try:
        asr = pipeline("automatic-speech-recognition", model=model_id, device=device)
    except Exception as e:
        print(f"LOAD FAILED {model_id}: {e}")
        return None
    print(f"loaded in {time.time()-t0:.1f}s")
    hyps, times = [], []
    for audio, sr, ref in data:
        t0 = time.time()
        try:
            out = asr({"array": audio, "sampling_rate": sr})
            hyp = out["text"].strip() if isinstance(out, dict) else str(out).strip()
        except Exception as e:
            hyp = ""
            print("transcribe error:", e)
        times.append(time.time() - t0)
        hyps.append(hyp)
    return hyps, times

# Step 5: Run both models on the SAME audio
results = {}
for model_id in ["ai4bharat/indic-conformer-600m-multilingual", "openai/whisper-large-v3-turbo"]:
    r = test_model(model_id)
    if r:
        results[model_id] = r
        print(f"{model_id}: done, {len(r[0])} hyps")
"""))

cells.append(code("""# Step 6: Score — WER + latency, winner kaun?
import jiwer, json
refs = [t for _, _, t in data]
summary = {}
for model_id, (hyps, times) in results.items():
    wer = jiwer.wer(refs, hyps)
    avg_lat = sum(times) / max(len(times), 1)
    summary[model_id] = {"wer": float(wer), "avg_latency_s": float(avg_lat), "n": len(refs)}
    print(f"\\n{model_id}")
    print(f"  WER: {wer:.4f} ({wer*100:.1f}%)  |  avg latency: {avg_lat:.2f}s per utterance  |  n={len(refs)}")
    for ref, hyp in list(zip(refs, hyps))[:8]:
        print(f"  REF: {ref}")
        print(f"  HYP: {hyp}")
        print()
if summary:
    winner = min(summary, key=lambda k: summary[k]["wer"])
    print(f"WINNER (lowest WER): {winner}  WER={summary[winner]['wer']:.4f}")
    print("Note: WER ke saath latency bhi dekho — chhota/fast model jeet sakta hai agar WER close ho.")
    with open("svarah_asr_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("saved svarah_asr_results.json")
else:
    print("No model produced results — check load errors above.")
"""))

cells.append(code("""# Step 7: Hamare voice commands par kya hoga? (proxy check)
# Svarah ke samples hamare 16 intent commands jaise nahi hain, isliye ye WER ek proxy hai.
# Asli command test ke liye: Voice Assistant demo me bol ke dekho, ya apni awaaz record karke
# us audio ko upar wale pipeline se transcribe karo.
# Agla step (user ke approval se): winner ASR ko hamare AI ke listening part me use karna,
# aur Hinglish commands ke liye apna test set banana (Svarah me Hinglish code-switch nahi hai).
print("Done. Results in svarah_asr_results.json")
print("Next: winner ko hamare AI me lagana + Hinglish command test set banana.")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/svarah_asr_test.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/svarah_asr_test.ipynb with {len(cells)} cells")
