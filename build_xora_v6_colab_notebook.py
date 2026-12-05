#!/usr/bin/env python3
"""Build training/train_xora_v6_colab.ipynb — Xora Whisper AI v6 for Google Colab.

Same v6 recipe as the Kaggle notebook (build_xora_v6_notebook.py), adapted for
Colab: Drive save instead of /kaggle/working, single T4 GPU, Drive mounted
early (Step 1b) so an auth problem shows up BEFORE training, not after.

What v6 changes vs v5 (WER 68.1% full-418, 79.5 MB fp16):
- Continue fine-tuning FROM Xora v5 (mohddanish305/xora-whisper-ai on HF),
  not from base tiny — lower lr 5e-6, 6 epochs.
- MORE Hindi data: FLEURS hi_in train (2,120) + hi-asr-1k train (800 clips,
  Common Voice Hindi, CC0, verified loadable 2026-12-05). Total 2,920/epoch.
- Eval on the FULL FLEURS test set (418) so the number compares directly
  with the v5 benchmark (68.1%), plus first-100 for the v5 reference.
- Size: fp16 stays ~79.5 MB. The smaller model (int8 ONNX ~40 MB) comes
  in step 2 — the benchmark notebook converts + evaluates it. This notebook
  is train-only, on purpose.

Colab settings: Runtime -> Change runtime type -> Hardware accelerator T4 GPU.
Run: Runtime -> Run all. Save: Drive MyDrive/voice_command_ai/model_xora_v6/
(xora-v6-final + xora_v6_results.json).
"""
import json

cells = []

def md(source):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": source.splitlines(True)})

def code(source):
    cells.append({"cell_type": "code", "execution_count": None,
                  "metadata": {}, "outputs": [],
                  "source": source.splitlines(True)})

md("""# Xora Whisper AI v6 — better fine-tune + more Hindi data (COLAB)
**Goal: WER 68.1% (v5) se neeche, model fp16 ~79.5 MB, phir step 2 me int8 ONNX (~40 MB) + latest benchmark.**
- **Start:** Xora v5 (`mohddanish305/xora-whisper-ai`, HF, public) se continue — base tiny se nahi. Lower lr `5e-6`, 6 epochs.
- **Data (zyada):** FLEURS hi_in train (2,120) + **hi-asr-1k train (800 clips, Common Voice Hindi, CC0)** = 2,920/epoch. Common Voice 17 direct HF se ab nahi milta (Mozilla ne Oct 2025 me Data Collective me move kar diya) — hi-asr-1k verified loadable hai.
- **Eval:** FULL FLEURS test set (418 samples) — v5 benchmark (68.1%) se seedha compare hoga. First-100 WER bhi report hoga.
- **Settings (zaroori):** Runtime → Change runtime type → **Hardware accelerator: T4 GPU**. CPU par training bahut slow hoga.
- **Run:** Runtime → Run all — training ~1-2 ghante (6 epochs, 2,920 samples/epoch, T4), eval ~15 min.
- **Save:** Drive `MyDrive/voice_command_ai/model_xora_v6/` me — `xora-v6-final/` (fp16, ~79.5 MB) + `xora_v6_results.json`. Drive Step 1b me hi mount ho jata hai, taaki auth problem training se pehle dikh jaye.
- **Step 2 (is run ke baad):** benchmark notebook — v6 ko int8 ONNX me convert (~40 MB) + fp16 vs int8 WER, full 418. Wahi latest benchmark hoga.
""")

code("""# Step 1: Install + GPU check (T4 chahiye — CPU par training bahut slow hoga)
!pip install -q transformers datasets torch torchaudio jiwer soundfile accelerate evaluate huggingface_hub pandas numpy
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU — Runtime -> Change runtime type -> T4 GPU select karo, phir se run karo")
""")

code("""# Step 1b: Mount Google Drive EARLY (save yahin hoga — auth problem abhi dikh jaye)
from google.colab import drive
drive.mount('/content/drive')
import os
print("Drive mounted. voice_command_ai folder exists:",
      os.path.exists("/content/drive/MyDrive/voice_command_ai"))
""")

code("""# Step 2: Load data — FLEURS hi_in + hi-asr-1k (Common Voice Hindi, CC0)
# hi-asr-1k verified 2026-12-05: NOT gated, metadata.tsv columns file_name/text.
# CORRECT FOLDER: train/clips/ (9000 mp3, naam common_voice_hi_*.mp3) — metadata
# ke file_name se 9000/9000 match (verified 2026-12-05 16:30 IST). Pehle 800 rows
# use karte hain. train/audio/ (cv_*.mp3) GALAT hai — wo test/audio ki duplicate
# hain (train cv_000001 == test cv_000801, byte-identical) — kabhi use mat karo.
# load_dataset ka audiofolder train metadata.tsv ko reliably nahi padhta,
# isliye snapshot_download + manual loop (safe rasta).
from datasets import load_dataset
print("Loading FLEURS hi_in...")
fleurs = load_dataset("google/fleurs", "hi_in")
print(fleurs)
print("FLEURS train:", len(fleurs["train"]), "| validation:", len(fleurs["validation"]), "| test:", len(fleurs["test"]))

from huggingface_hub import snapshot_download
import os, pandas as pd, torchaudio, numpy as np
print("Downloading hi-asr-1k (Common Voice Hindi, train/clips 9000 + test/clips 1000 mp3s)...")
repo = snapshot_download(repo_id="dhruvkys/hi-asr-1k", repo_type="dataset")
meta = pd.read_csv(os.path.join(repo, "train", "metadata.tsv"), sep="\\t")
print("hi-asr-1k train metadata rows:", len(meta), "| columns:", list(meta.columns))
print(meta.head(2).to_dict("records"))
# FIX 2026-12-05 (v6 run 3 fail — Step 3b pairing 0.00): order-pairing GALAT tha.
# train/audio cv_*.mp3 test/audio ki duplicate hain, isliye row N -> cv_00000N
# galat text deta tha. SAHI pairing: metadata ka file_name (common_voice_hi_*.mp3)
# train/clips/ se match karta hai (9000/9000 verified) — naam se pair karo.
assert len(meta) >= 800, "metadata me 800 rows bhi nahi — run roko"
meta800 = meta.iloc[:800].reset_index(drop=True)
missing = [str(r["file_name"]).strip() for _, r in meta800.iterrows()
           if not os.path.exists(os.path.join(repo, "train", "clips", str(r["file_name"]).strip()))]
assert not missing, f"audio files missing in train/clips: {missing[:5]} ... total {len(missing)}"
print("name-pairing check: all 800 train/clips files present")

cv_rows = []
skipped = 0
for i, r in meta800.iterrows():
    fname = str(r["file_name"]).strip()  # metadata ka naam == train/clips/ ka file
    path = os.path.join(repo, "train", "clips", fname)
    text = str(r["text"]).strip()
    if not text or not os.path.exists(path):
        skipped += 1
        continue
    try:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != 16000:
            wav = torchaudio.transforms.Resample(sr, 16000)(wav)
        arr = wav.squeeze(0).numpy().astype(np.float32)
        if len(arr) == 0 or len(arr) > 16000 * 30:
            skipped += 1
            continue
        cv_rows.append({"audio": {"array": arr, "sampling_rate": 16000},
                        "transcription": text})
    except Exception as e:
        skipped += 1
        if skipped <= 3:
            print("cv skip:", fname, type(e).__name__, str(e)[:100])
print(f"hi-asr-1k train usable: {len(cv_rows)} clips (skipped {skipped})")
print("example cv row:", cv_rows[0]["transcription"] if cv_rows else "NONE")
assert len(cv_rows) >= 700, "hi-asr-1k train clips too few — data load failed, run roko aur batao"
""")

code("""# Step 3: Load Xora v5 from Hugging Face (continue fine-tuning from here)
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
MODEL_ID = "mohddanish305/xora-whisper-ai"
# NOTE 2026-12-05: v5 repo ki tokenizer.json purani transformers version se save
# hui thi — current tokenizers library use parse nahi kar paati (merges format
# + ek extra "retrieved_at" field; locally reproduce kiya: Tokenizer.from_file
# fail, base tiny ki file OK). Fine-tuning se tokenizer badalta nahi hai, aur
# v5 train hui thi base tiny ke tokenizer se hi — isliye processor base se lo.
# Model weights phir bhi v5 repo (MODEL_ID) se aate hain.
processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model.generation_config.language = "hindi"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
n_params = sum(p.numel() for p in model.parameters())
print("loaded", MODEL_ID, "| params:", n_params/1e6, "M")
print("fp16 size ~", n_params*2/1e6, "MB")
""")

code("""# Step 3b: Sanity check — kya name-pairing sahi hai?
# train/clips file ka transcript uski metadata row ke text se match karna chahiye.
# Pairing galat hui to 800 galat labels training kharab kar denge — isliye
# training se PEHLE 3 clips v5 model se transcribe karke check karo.
# v5 ka WER ~68% hai, isliye exact match nahi milega — word overlap dekho:
# sahi pairing me avg overlap ~0.3-0.5 hota hai, galat pairing me ~0.
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
               feature_extractor=processor.feature_extractor,
               device=0 if torch.cuda.is_available() else -1)
def _words(s):
    for ch in "\u0964.,!?;:'\\\"()":
        s = s.replace(ch, " ")
    return set(s.lower().split())
overlaps = []
for i in [0, 1, 2]:
    clip = cv_rows[i]
    text = clip["transcription"]
    out = asr({"array": clip["audio"]["array"], "sampling_rate": 16000})["text"]
    w_t, w_p = _words(out), _words(text)
    ov = len(w_t & w_p) / max(len(w_p), 1)
    overlaps.append(ov)
    print(f"clip {i+1}: paired text   = {text}")
    print(f"         v5 transcript = {out}")
    print(f"         word overlap  = {ov:.2f}")
avg_ov = sum(overlaps) / len(overlaps)
print("avg word overlap:", round(avg_ov, 2))
assert avg_ov >= 0.2, "PAIRING GALAT LAGTI HAI — v5 ke transcripts paired text se match nahi karte (avg overlap < 0.2). Run roko, pairing dobara check karo."
print("Pairing OK — training ke liye 800 clips sahi lagte hain.")
""")

code("""# Step 4: Prepare data + training setup (6 epochs, lr 5e-6 — continued from v5)
# FLEURS train 2,120 + hi-asr-1k train ~800 = ~2,920/epoch. load_best_model_at_end
# + WER metric best checkpoint rakhta hai, to 6 epochs se overfit ka risk kam hai.
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from dataclasses import dataclass
import torch

def prepare(batch):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

print("Preparing train/val...")
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # tokenizer fork deadlock se bachne ke liye
from datasets import Dataset, concatenate_datasets

def prepare_all(rows, name):
    # Plain Python loop, not datasets .map(): .map() yahan atak sakta hai
    # (Kaggle v5 me num_proc=2 par 49 min, num_proc=1 par 25+ min, 0/2120).
    # FIX 2026-12-05 (run 4 RAM crash at ~1000/2120): poori feats list ek saath
    # RAM me rakhne se Colab (12.67 GB) crash ho jata hai — har 500 samples par
    # Arrow Dataset banao aur list khaali karo (gc.collect ke saath), taaki
    # peak RAM ~500 samples tak simit rahe. Data aur recipe same hai.
    import gc
    chunks, feats, labs = [], [], []
    n = len(rows)
    for i, ex in enumerate(rows):
        out = prepare(ex)
        feats.append(out["input_features"])
        labs.append(out["labels"])
        if (i + 1) % 500 == 0 or i + 1 == n:
            chunks.append(Dataset.from_dict({"input_features": feats, "labels": labs}))
            print(f"{name}: {i+1}/{n} prepared")
            del feats, labs
            feats, labs = [], []
            gc.collect()
    return chunks[0] if len(chunks) == 1 else concatenate_datasets(chunks)

train_fleurs = prepare_all(fleurs["train"], "fleurs-train")
train_cv = prepare_all(cv_rows, "cv-train")
train_ds = concatenate_datasets([train_fleurs, train_cv]).shuffle(seed=42)
val_ds = prepare_all(fleurs["validation"], "val")
print("train prepared:", len(train_ds), "(fleurs", len(train_fleurs), "+ cv", len(train_cv), ") | val:", len(val_ds))

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: object
    def __call__(self, features):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
args = Seq2SeqTrainingArguments(
    output_dir="./xora-v6",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=5e-6,
    warmup_steps=50,
    num_train_epochs=6,
    gradient_checkpointing=True,
    fp16=True,
    eval_strategy="steps",
    eval_steps=200,
    save_steps=200,
    logging_steps=50,
    predict_with_generate=True,
    generation_max_length=225,
    report_to=[],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    save_total_limit=2,
)
print("training args ready — 6 epochs, batch 8 x grad_accum 2, lr 5e-6, fp16, continued from Xora v5")
""")

code("""# Step 5: WER metric + Train
import evaluate
metric = evaluate.load("wer")
def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
    compute_metrics=compute_metrics,
    processing_class=processor,
)
print("Starting v6 fine-tune (6 epochs, continued from Xora v5)...")
trainer.train()
print("Training done.")
# Save in fp16 so the model stays UNDER 100 MB (fp32 would be ~156 MB)
model.half()
trainer.save_model("./xora-v6-final")
processor.save_pretrained("./xora-v6-final")
print("saved ./xora-v6-final (fp16)")
""")

code("""# Step 5b: SIZE CHECK — total model must be UNDER 100 MB
import os
total = 0
for root, dirs, files in os.walk("./xora-v6-final"):
    for f in files:
        fp = os.path.join(root, f)
        total += os.path.getsize(fp)
        print(f, os.path.getsize(fp)/1e6, "MB")
print(f"TOTAL MODEL SIZE: {total/1e6:.1f} MB")
print("UNDER 100 MB:", total < 100*1e6)
""")

code("""# Step 6: WER before vs after — FULL 418 test samples, base tiny vs v6
# Full test set (418) taaki number v5 benchmark (68.1%) se seedha compare ho.
# First-100 WER bhi nikalte hain (v5 first-100 reference: 64.7%).
import jiwer, time
from transformers import pipeline

test_full = fleurs["test"]
refs = [r["transcription"] for r in test_full]
print("test samples:", len(test_full))
def transcribe_with(pipe, data):
    # Ek test sample 30s se lamba tha aur pipeline ne ValueError diya
    # (>3000 mel features) — v4 run isi par ruka tha. Ab audio ko 30s par
    # trim karte hain aur har sample ko try/except me chalate hain, taaki ek
    # kharab sample poora evaluation na roke.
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

device = 0 if torch.cuda.is_available() else -1
print("Evaluating BASE whisper-tiny (418 test samples)...")
base_pipe = pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device=device)
base_hyps, base_times = transcribe_with(base_pipe, test_full)
base_wer = jiwer.wer(refs, base_hyps)
base_wer_100 = jiwer.wer(refs[:100], base_hyps[:100])
print(f"BASE whisper-tiny WER full-418: {base_wer:.4f} ({base_wer*100:.1f}%) | first-100: {base_wer_100*100:.1f}% | avg latency: {sum(base_times)/len(base_times):.2f}s")

print("Evaluating XORA v6 (418 test samples)...")
ft_pipe = pipeline("automatic-speech-recognition", model="./xora-v6-final", device=device)
ft_hyps, ft_times = transcribe_with(ft_pipe, test_full)
ft_wer = jiwer.wer(refs, ft_hyps)
ft_wer_100 = jiwer.wer(refs[:100], ft_hyps[:100])
print(f"XORA v6 WER full-418: {ft_wer:.4f} ({ft_wer*100:.1f}%) | first-100: {ft_wer_100*100:.1f}% | avg latency: {sum(ft_times)/len(ft_times):.2f}s")
print(f"Improvement vs base: {(base_wer-ft_wer)*100:.1f} points (base {base_wer*100:.1f}% -> v6 {ft_wer*100:.1f}%)")
print("Reference v5: full-418 68.1%, first-100 64.7% — v6 ko inse neeche hona chahiye.")
for ref, b, f in list(zip(refs, base_hyps, ft_hyps))[:5]:
    print("REF :", ref)
    print("BASE:", b)
    print("V6  :", f)
    print()
""")

code("""# Step 7: Save everything to Drive (runtime recycle par model na khoye)
import json, os, subprocess
results = {
  "model": "Xora Whisper AI v6 — mohddanish305/xora-whisper-ai (v5) continued, FLEURS hi_in train 2120 + hi-asr-1k train ~800 (Common Voice Hindi, CC0), 6 epochs, lr 5e-6, batch 8x2, fp16, saved fp16 — trained on Colab T4",
  "model_size_mb": total/1e6 if 'total' in globals() else None,
  "under_100mb": bool(total < 100*1e6) if 'total' in globals() else None,
  "base_wer_full418": float(base_wer) if 'base_wer' in globals() else None,
  "v6_wer_full418": float(ft_wer) if 'ft_wer' in globals() else None,
  "base_wer_first100": float(base_wer_100) if 'base_wer_100' in globals() else None,
  "v6_wer_first100": float(ft_wer_100) if 'ft_wer_100' in globals() else None,
  "v5_reference_wer_full418": 0.681,
  "v5_reference_wer_first100": 0.647,
  "base_latency_s": float(sum(base_times)/len(base_times)) if 'base_times' in globals() else None,
  "v6_latency_s": float(sum(ft_times)/len(ft_times)) if 'ft_times' in globals() else None,
  "n_test": 418,
  "train_samples": len(train_ds) if 'train_ds' in globals() else None,
}
out_dir = "/content/drive/MyDrive/voice_command_ai/model_xora_v6"
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "xora_v6_results.json"), "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2, ensure_ascii=False))
print("Copying v6 model to Drive:", out_dir, "...")
r = subprocess.run(["cp", "-r", "./xora-v6-final", out_dir], capture_output=True, text=True)
print("copy rc:", r.returncode, r.stderr[:500] if r.stderr else "")
print("Drive folder:", os.listdir(out_dir))
print("\\nDone. Drive me: model_xora_v6/xora-v6-final + xora_v6_results.json")
print("Next step (step 2): benchmark notebook — v6 ko int8 ONNX me convert (~40 MB) + fp16 vs int8 WER, full 418.")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}},
      "nbformat": 4, "nbformat_minor": 4}

with open("training/train_xora_v6_colab.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/train_xora_v6_colab.ipynb with {len(cells)} cells")
