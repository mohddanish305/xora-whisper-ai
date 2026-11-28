#!/usr/bin/env python3
"""Build train_whisper_finetune_combined.ipynb for Google Colab.
Combined Tiny Intent Model: Whisper-small fine-tuned on FLEURS Hindi (hi_in)
+ Tiny Intent v2 (95.4% test accuracy, ONNX int8 1.07 MB) for end-to-end
voice command: audio -> Whisper transcript -> Tiny Intent -> action.
"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells=[]
cells.append(md("""# Combined Tiny Intent Model — Whisper (ASR) + Tiny Intent v2
**Plan (user approved):** Dono ko combine karke ek Tiny Intent Model banao.
- **Part 1 — Sunna (ASR):** Whisper-small ko FLEURS Hindi (hi_in) se fine-tune karo. Svarah gated hai, isliye FLEURS primary hai; agar Svarah load ho jaye to use bhi add karo.
- **Part 2 — Samajhna (Intent):** Tiny Intent v2 (test accuracy 95.4%, ONNX int8 1.07 MB, Drive me saved) ko Whisper ke transcript par chalao.
- **Part 3 — End-to-end test:** Hamare 30 command sentences ko gTTS se Hindi audio banao, fine-tuned Whisper se transcribe karo, Tiny Intent se intent nikalo, end-to-end accuracy nikalo.
- **Save:** Fine-tuned Whisper ko Drive `MyDrive/voice_command_ai/model_whisper_finetuned/` me save karo, taaki runtime recycle hone par na khoye. Results `whisper_finetune_results.json` me.
- **Base WER reference:** Whisper Large-Turbo ka FLEURS hi_in WER 44.03% tha (50 samples, 1.64s). Whisper-small ka base WER alag hoga — pehle base WER nikalo, phir fine-tuned WER, dono compare karo.
"""))

cells.append(code("""# Step 1: Install + GPU check
!pip install -q transformers datasets torch torchaudio jiwer librosa soundfile accelerate evaluate gtts onnxruntime numpy pandas
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
"""))

cells.append(code("""# Step 2: Load FLEURS Hindi (hi_in) — train/val/test
# Svarah gated hai, isliye FLEURS primary. Svarah try karo, fail ho to sirf FLEURS.
from datasets import load_dataset
print("Loading FLEURS hi_in...")
fleurs = load_dataset("google/fleurs", "hi_in")
print(fleurs)
print("train:", len(fleurs["train"]), "| validation:", len(fleurs["validation"]), "| test:", len(fleurs["test"]))
print("example train:", fleurs["train"][0])
# Svarah optional try (gated — fail hona normal hai, usse rukna nahi)
try:
    sv = load_dataset("ai4bharat/Svarah", split="test", streaming=True)
    print("Svarah accessible (streaming) — note: fine-tune me sirf FLEURS use kar rahe hain, Svarah sirf evaluation ke liye optional hai.")
except Exception as e:
    print("Svarah not accessible (gated, expected):", str(e)[:200])
    print("Proceeding with FLEURS Hindi only.")
"""))

cells.append(code("""# Step 3: Prepare data for Whisper fine-tune (whisper-small)
# Whisper-small: 244M params, T4 GPU par train ho jata hai. Large-Turbo fine-tune T4 par bahut bhaari hota.
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
MODEL_ID = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model.generation_config.language = "hindi"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
print("loaded", MODEL_ID, "| params:", sum(p.numel() for p in model.parameters())/1e6, "M")
print("processor sampling_rate:", processor.feature_extractor.sampling_rate)
"""))

cells.append(code("""# Step 4: Data collator + training setup (3 epochs, small but real)
# FLEURS hi_in train ~2.7k utterances — 3 epochs, batch 8, lr 1e-5, fp16.
# Time estimate on T4: roughly 30-60 min for 3 epochs. Agar time zyada lage to epochs 2 par rokna, 1 se kam nahi.
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from dataclasses import dataclass
import torch

def prepare(batch):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

print("Preparing train/val...")
train_ds = fleurs["train"].map(prepare, remove_columns=fleurs["train"].column_names, num_proc=2)
val_ds = fleurs["validation"].map(prepare, remove_columns=fleurs["validation"].column_names, num_proc=2)
print("train prepared:", len(train_ds), "| val:", len(val_ds))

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
    output_dir="./whisper-small-hindi",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    warmup_steps=100,
    num_train_epochs=3,
    gradient_checkpointing=True,
    fp16=True,
    evaluation_strategy="steps",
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
print("training args ready — 3 epochs, batch 8 x grad_accum 2, lr 1e-5, fp16")
"""))

cells.append(code("""# Step 5: WER metric + Train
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
    tokenizer=processor.feature_extractor,
)
print("Starting fine-tune (3 epochs)...")
trainer.train()
print("Training done.")
trainer.save_model("./whisper-small-hindi-final")
processor.save_pretrained("./whisper-small-hindi-final")
print("saved ./whisper-small-hindi-final")
"""))

cells.append(code("""# Step 6: WER before vs after — SAME 50 test samples, base vs fine-tuned
# Base WER: whisper-small (original) on 50 FLEURS test samples.
# Fine-tuned WER: hamara trained model on the SAME 50 samples.
# Reference: Whisper Large-Turbo ka WER 44.03% tha (alag model, 50 samples).
import jiwer, time
from transformers import pipeline

test50 = fleurs["test"].select(range(50))
refs = [r["transcription"] for r in test50]
def transcribe_with(pipe, data):
    hyps, times = [], []
    for r in data:
        t0 = time.time()
        out = pipe({"array": r["audio"]["array"], "sampling_rate": r["audio"]["sampling_rate"]})
        hyps.append(out["text"].strip())
        times.append(time.time()-t0)
    return hyps, times

device = 0 if torch.cuda.is_available() else -1
print("Evaluating BASE whisper-small (50 test samples)...")
base_pipe = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=device)
base_hyps, base_times = transcribe_with(base_pipe, test50)
base_wer = jiwer.wer(refs, base_hyps)
print(f"BASE whisper-small WER: {base_wer:.4f} ({base_wer*100:.1f}%) | avg latency: {sum(base_times)/len(base_times):.2f}s")

print("Evaluating FINE-TUNED whisper-small (50 test samples)...")
ft_pipe = pipeline("automatic-speech-recognition", model="./whisper-small-hindi-final", device=device)
ft_hyps, ft_times = transcribe_with(ft_pipe, test50)
ft_wer = jiwer.wer(refs, ft_hyps)
print(f"FINE-TUNED WER: {ft_wer:.4f} ({ft_wer*100:.1f}%) | avg latency: {sum(ft_times)/len(ft_times):.2f}s")
print(f"Improvement: {(base_wer-ft_wer)*100:.1f} points (base {base_wer*100:.1f}% -> fine-tuned {ft_wer*100:.1f}%)")
for ref, b, f in list(zip(refs, base_hyps, ft_hyps))[:5]:
    print("REF :", ref)
    print("BASE:", b)
    print("FT  :", f)
    print()
"""))

cells.append(code("""# Step 7: Load Tiny Intent v2 from Drive (ONNX) — combined pipeline
# Drive mount (pehle se mounted ho to dobara mount nahi hoga)
from google.colab import drive
try:
    drive.mount('/content/drive')
    print("Drive mounted")
except Exception as e:
    print("Drive mount:", e)
import os, json
base = "/content/drive/MyDrive/voice_command_ai/model_v2"
print("model_v2 exists:", os.path.exists(base))
print(os.listdir(base) if os.path.exists(base) else "NOT FOUND — Tiny Intent v2 Drive me nahi mila, end-to-end test skip hoga, sirf Whisper results report honge.")
"""))

cells.append(code("""# Step 8: End-to-end test — gTTS Hindi command audio -> Fine-tuned Whisper -> Tiny Intent v2
# Hamare 30 command sentences (test.csv se 30, har intent se ~2) ko gTTS (hi) se audio banao,
# fine-tuned Whisper se transcribe karo, Tiny Intent ONNX se intent nikalo.
# Agar Drive me Tiny Intent files nahi mile to ye cell skip hoga aur sirf Whisper WER report hoga.
import os, json, numpy as np, onnxruntime as ort
from gtts import gTTS
import io

COMMANDS = [
 ("kal subah 6 baje alarm laga do", "set_alarm"),
 ("alarm band kar do", "cancel_alarm"),
 ("10 minute ka timer lagao", "set_timer"),
 ("stopwatch chalu karo", "start_stopwatch"),
 ("stopwatch band karo", "stop_stopwatch"),
 ("abhi kitne baje hain", "get_time"),
 ("aaj kya date hai", "get_date"),
 ("mumbai me mausam kaisa hai", "get_weather"),
 ("youtube khol do", "open_app"),
 ("rahul ko call lagao", "make_call"),
 ("call utha lo", "answer_call"),
 ("call kaat do", "reject_call"),
 ("call end karo", "end_call"),
 ("call mute kar do", "mute_call"),
 ("call hold par rakho", "hold_call"),
 ("mujhe ek joke sunao", "unknown"),
 ("kal subah 7 baje alarm laga do", "set_alarm"),
 ("5 minute ka timer lagao", "set_timer"),
 ("delhi me mausam kaisa hai", "get_weather"),
 ("whatsapp khol do", "open_app"),
 ("abhi time kya hai", "get_time"),
 ("call attend karo", "answer_call"),
 ("phone kaat do", "end_call"),
 ("alarm laga do subah 5 baje", "set_alarm"),
 ("timer band karo", "set_timer"),
 ("aaj ka mausam batao", "get_weather"),
 ("instagram khol do", "open_app"),
 ("call reject kar do", "reject_call"),
 ("stopwatch roko", "stop_stopwatch"),
 ("kal ki date kya hai", "get_date"),
]

base = "/content/drive/MyDrive/voice_command_ai/model_v2"
e2e = {"total": len(COMMANDS), "correct": 0, "rows": []}
if os.path.exists(os.path.join(base, "intent_model_int8.onnx")):
    sess = ort.InferenceSession(os.path.join(base, "intent_model_int8.onnx"), providers=["CPUExecutionProvider"])
    labels = json.load(open(os.path.join(base, "labels.json")))
    vocab = json.load(open(os.path.join(base, "vocab.json")))
    print("Tiny Intent v2 loaded — labels:", len(labels), "| vocab:", len(vocab))
    def predict_intent(text):
        toks = [vocab.get(w, vocab.get("<unk>", 0)) for w in text.lower().split()]
        # vocab format: word->id (check keys)
        x = np.array([toks], dtype=np.int64)
        # ONNX input name from session
        inp = sess.get_inputs()[0].name
        out = sess.run(None, {inp: x})[0]
        idx = int(np.argmax(out, axis=-1)[0])
        return labels[idx] if isinstance(labels, list) else labels[str(idx)]
    ft_pipe = pipeline("automatic-speech-recognition", model="./whisper-small-hindi-final", device=device)
    for text, gold in COMMANDS:
        try:
            tts = gTTS(text=text, lang="hi")
            buf = io.BytesIO(); tts.write_to_fp(buf); buf.seek(0)
            # gTTS mp3 ko librosa se load karo 16kHz
            import librosa
            y, sr = librosa.load(buf, sr=16000, mono=True)
            out = ft_pipe({"array": y, "sampling_rate": 16000})
            hyp = out["text"].strip()
            pred = predict_intent(hyp)
            ok = (pred == gold)
            e2e["correct"] += int(ok)
            e2e["rows"].append({"command": text, "gold": gold, "transcript": hyp, "pred": pred, "correct": ok})
            print(f"{'OK ' if ok else 'MISS'} gold={gold} pred={pred} | transcript='{hyp}' | cmd='{text}'")
        except Exception as ex:
            print("E2E error for", text, ":", ex)
            e2e["rows"].append({"command": text, "gold": gold, "transcript": "", "pred": "", "correct": False})
    print(f"\\nEND-TO-END accuracy: {e2e['correct']}/{e2e['total']} = {e2e['correct']/e2e['total']*100:.1f}%")
else:
    print("Tiny Intent ONNX not found in Drive — end-to-end test SKIPPED. Whisper fine-tune results still valid.")
    e2e = {"total": 0, "correct": 0, "rows": [], "skipped": "tiny intent onnx not in Drive"}
"""))

cells.append(code("""# Step 9: Save everything to Drive (taaki runtime recycle par na khoye)
import json, shutil, os
results = {
  "model": "openai/whisper-small fine-tuned on FLEURS hi_in (3 epochs, lr 1e-5, batch 8x2, fp16)",
  "base_wer": float(base_wer) if 'base_wer' in globals() else None,
  "finetuned_wer": float(ft_wer) if 'ft_wer' in globals() else None,
  "base_latency_s": float(sum(base_times)/len(base_times)) if 'base_times' in globals() else None,
  "finetuned_latency_s": float(sum(ft_times)/len(ft_times)) if 'ft_times' in globals() else None,
  "n_test": 50,
  "reference_whisper_large_turbo_wer": 0.4403,
  "end_to_end": e2e if 'e2e' in globals() else None,
}
with open("whisper_finetune_results.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2, ensure_ascii=False))
# Save to Drive
os.makedirs("/content/drive/MyDrive/voice_command_ai/model_whisper_finetuned", exist_ok=True)
shutil.copy("whisper_finetune_results.json", "/content/drive/MyDrive/voice_command_ai/model_whisper_finetuned/whisper_finetune_results.json")
# Save fine-tuned model files to Drive (may be ~500MB fp32 — copy with progress, agar fail ho to sirf config + tokenizer save karo)
import subprocess
print("Copying fine-tuned model to Drive...")
r = subprocess.run(["cp", "-r", "./whisper-small-hindi-final", "/content/drive/MyDrive/voice_command_ai/model_whisper_finetuned/"], capture_output=True, text=True)
print("copy rc:", r.returncode, r.stderr[:500] if r.stderr else "")
print("Drive folder:", os.listdir("/content/drive/MyDrive/voice_command_ai/model_whisper_finetuned/"))
print("\\nDone. Combined model: Whisper-small (Hindi fine-tuned) + Tiny Intent v2 (95.4%).")
print("Next: Flutter/React package — Tiny Intent ONNX bundled (1.07 MB) + Whisper model download-on-first-run.")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/train_whisper_finetune_combined.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/train_whisper_finetune_combined.ipynb with {len(cells)} cells")
