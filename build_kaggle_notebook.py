#!/usr/bin/env python3
"""Build training/train_whisper_tiny_kaggle.ipynb from the Colab tiny notebook.
Kaggle adaptations (copy-paste ready — user uploads this file to Kaggle):
- NO Google Drive: Kaggle has no Drive. Model + results save to /kaggle/working/
  (notebook output, up to 20 GB) — download from there after the run.
- Settings the user must turn ON in Kaggle: Accelerator = GPU T4 x2, Internet = ON
  (FLEURS dataset downloads from Hugging Face, needs internet).
- GPU: Kaggle free quota ~30 GPU-hours/week (T4 x2, 2x 16 GB), 12 h per session,
  resets Saturday 00:00 UTC. Phone verification needed once for a Kaggle account.
- End-to-end test (Tiny Intent v2) is OPTIONAL on Kaggle: it runs only if the user
  attaches the tiny-intent files as a Kaggle dataset/input; otherwise it skips
  gracefully and only Whisper results are reported.
- Everything else identical: 5 epochs, lr 1e-5, batch 8x2, fp16, FLEURS hi_in,
  fp16 save (~75 MB, under 100 MB), WER on 100 samples, 30-command e2e.
"""
import json

nb = json.load(open("training/train_whisper_tiny_finetune.ipynb"))

def src(cell): return "".join(cell["source"])
def set_src(cell, text): cell["source"] = text.splitlines(True)

# --- Cell 0: Kaggle header ---
set_src(nb["cells"][0], """# Whisper-TINY fine-tune (Hindi) — KAGGLE version
**Kaggle pe train karo — Colab ka GPU nahi mil raha, isliye Kaggle.**
- **Settings (zaroori):** Kaggle notebook khol ke right side Settings me jao — **Accelerator: GPU T4 x2** chuno, **Internet: ON** karo. Internet OFF hoga to FLEURS dataset download nahi hoga.
- **Free quota:** Kaggle free GPU ~30 hours/week (T4 x2, 2x 16 GB), ek session max 12 hours, quota Saturday 00:00 UTC ko reset hota hai. Account ke liye ek baar phone verification chahiye.
- **Run:** `Save & Run All` dabao — background me chalega, 5 epochs T4 pe ~15-25 min.
- **Save:** Model yahin save hoga — `/kaggle/working/model_whisper_tiny/` me. Run khatam hone ke baad Output se download kar lo (fp16, ~75 MB, 100 MB ke andar).
- **Model:** Whisper-tiny 39M params, 5 epochs, lr 1e-5, batch 8x2, fp16, FLEURS Hindi (hi_in). WER 100 test samples par. Reference: fine-tuned whisper-SMALL WER 31.1% tha (926 MB — bahut bada), tiny ka WER thoda zyada hoga par model 100 MB ke andar rahega.
- **End-to-end test (optional):** Tiny Intent v2 ONNX ke bina ye step skip ho jayega. Chalana ho to intent_model_int8.onnx + vocab.json + labels.json ko Kaggle dataset bana ke notebook me input ke tor par attach karo — cell 8 khud dhoond lega.
""")

for cell in nb["cells"]:
    s = src(cell)
    # --- Step 7 (Drive mount / Tiny Intent load): replace Drive with Kaggle input search ---
    if s.startswith("# Step 7: Load Tiny Intent v2 from Drive"):
        set_src(cell, """# Step 7: Tiny Intent v2 dhoondo (Kaggle input — OPTIONAL, skip ho jayega agar na mile)
# Kaggle me Drive nahi hota. Agar tumne intent_model_int8.onnx + vocab.json + labels.json
# ko Kaggle dataset bana ke attach kiya hai, to wo /kaggle/input/... me milega.
# Na mile to end-to-end test skip hoga — sirf Whisper ke results report honge.
import os, glob
candidates = []
for root in ["/kaggle/input", "/kaggle/working"]:
    for f in glob.glob(os.path.join(root, "**", "intent_model_int8.onnx"), recursive=True):
        candidates.append(os.path.dirname(f))
print("Tiny Intent v2 candidates:", candidates if candidates else "NOT FOUND (e2e test skip hoga)")
""")
    # --- Step 8 (e2e): base path from Drive -> first candidate dir ---
    if s.startswith("# Step 8: End-to-end test"):
        s = s.replace('base = "/content/drive/MyDrive/voice_command_ai/model_v2"',
                      'base = candidates[0] if candidates else "/kaggle/input/tiny-intent-v2"')
        s = s.replace('print("Tiny Intent ONNX not found in Drive — end-to-end test SKIPPED. Whisper fine-tune results still valid.")',
                      'print("Tiny Intent ONNX not found — end-to-end test SKIPPED. Whisper fine-tune results still valid. (E2E chalana ho to model_v2 ki 3 files ko Kaggle dataset bana ke attach karo.)")')
        s = s.replace('"skipped": "tiny intent onnx not in Drive"', '"skipped": "tiny intent onnx not attached as Kaggle input"')
        set_src(cell, s)
    # --- Step 9 (Drive save): replace with /kaggle/working ---
    if s.startswith("# Step 9: Save everything to Drive"):
        set_src(cell, """# Step 9: Save everything to /kaggle/working (Kaggle output — yahan se download karna)
# Kaggle me Drive nahi hota; /kaggle/working me jo save hoga wo notebook ke Output me aayega.
import json, shutil, os, subprocess
results = {
  "model": "openai/whisper-tiny fine-tuned on FLEURS hi_in (5 epochs, lr 1e-5, batch 8x2, fp16, saved fp16) — trained on Kaggle T4 x2",
  "model_size_mb": total/1e6 if 'total' in globals() else None,
  "under_100mb": bool(total < 100*1e6) if 'total' in globals() else None,
  "base_wer": float(base_wer) if 'base_wer' in globals() else None,
  "finetuned_wer": float(ft_wer) if 'ft_wer' in globals() else None,
  "base_latency_s": float(sum(base_times)/len(base_times)) if 'base_times' in globals() else None,
  "finetuned_latency_s": float(sum(ft_times)/len(ft_times)) if 'ft_times' in globals() else None,
  "n_test": 100,
  "reference_whisper_small_finetuned_wer": 0.3105,
  "reference_whisper_large_turbo_wer": 0.4403,
  "end_to_end": e2e if 'e2e' in globals() else None,
}
out_dir = "/kaggle/working/model_whisper_tiny"
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "whisper_tiny_finetune_results.json"), "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2, ensure_ascii=False))
print("Copying fine-tuned tiny model to", out_dir, "...")
r = subprocess.run(["cp", "-r", "./whisper-tiny-hindi-final", out_dir], capture_output=True, text=True)
print("copy rc:", r.returncode, r.stderr[:500] if r.stderr else "")
print("Output folder:", os.listdir(out_dir))
print("\\nDone. Download from Kaggle Output: model_whisper_tiny/whisper-tiny-hindi-final + whisper_tiny_finetune_results.json")
print("Under-100 MB model: Whisper-tiny (Hindi fine-tuned, fp16) + Tiny Intent v3 (~1 MB).")
""")

# Kaggle fix (2026-11-26 20:29–21:27 IST): datasets .map() deadlocks on Kaggle at
# Step 4 "Preparing train/val..." — num_proc=2 stuck 49 min at 0/2120, num_proc=1
# stuck 25+ min too, no error. Replace .map entirely with a plain Python loop.
PLAIN_LOOP = '''import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Kaggle: tokenizer fork deadlock se bachne ke liye
from datasets import Dataset

def prepare_all(split, name):
    # Kaggle fix: datasets .map() yahan atak jata hai (num_proc=2 par 49 min, num_proc=1 par 25+ min, 0/2120, koi error nahi)
    # — isliye seedha Python loop, koi .map/multiprocessing nahi.
    feats, labs = [], []
    for i, ex in enumerate(split):
        out = prepare(ex)
        feats.append(out["input_features"])
        labs.append(out["labels"])
        if (i + 1) % 500 == 0:
            print(f"{name}: {i+1}/{len(split)} prepared")
    return Dataset.from_dict({"input_features": feats, "labels": labs})

print("Preparing train/val...")
train_ds = prepare_all(fleurs["train"], "train")
val_ds = prepare_all(fleurs["validation"], "val")'''
for cell in nb["cells"]:
    s = src(cell)
    if 'fleurs["train"].map(prepare' in s:
        lines = s.splitlines(True)
        out = []
        for l in lines:
            if l.startswith('train_ds = fleurs'):
                out.append(PLAIN_LOOP + "\n")
            elif l.startswith('val_ds = fleurs'):
                continue
            else:
                out.append(l)
        set_src(cell, "".join(out))

# Kaggle fix v5 (2026-11-26 22:37 IST): Step 6 failed in v4 — one test sample is
# >30s audio and the pipeline raises ValueError (>3000 mel features), killing the
# whole run. Trim audio to 30s and wrap each sample in try/except.
OLD_FN = '''def transcribe_with(pipe, data):
    hyps, times = [], []
    for r in data:
        t0 = time.time()
        out = pipe({"array": r["audio"]["array"], "sampling_rate": r["audio"]["sampling_rate"]})
        hyps.append(out["text"].strip())
        times.append(time.time()-t0)
    return hyps, times'''
NEW_FN = '''def transcribe_with(pipe, data):
    # Kaggle fix (v4 failed here): ek test sample 30s se lamba tha aur pipeline ne
    # ValueError diya (>3000 mel features) — poora run ruk gaya. Ab audio ko 30s par
    # trim karte hain aur har sample ko try/except me chalate hain, taaki ek kharab
    # sample poora evaluation na roke.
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
    return hyps, times'''
for cell in nb["cells"]:
    s = src(cell)
    if OLD_FN in s:
        set_src(cell, s.replace(OLD_FN, NEW_FN))

# Safety: no functional Drive dependency must remain (the word "Drive" in an
# explanatory comment like "Kaggle me Drive nahi hota" is fine).
full = "".join(src(c) for c in nb["cells"])
assert "/content/drive" not in full, "Drive path left in Kaggle notebook!"
assert "google.colab" not in full, "google.colab left in Kaggle notebook!"
assert "drive.mount" not in full, "drive.mount left in Kaggle notebook!"
print("Drive dependencies removed: OK")

with open("training/train_whisper_tiny_kaggle.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/train_whisper_tiny_kaggle.ipynb with {len(nb['cells'])} cells")
