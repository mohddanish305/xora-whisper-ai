#!/usr/bin/env python3
"""Build training/train_whisper_tiny_finetune.ipynb for Google Colab.
Whisper-TINY fine-tuned on FLEURS Hindi (hi_in) — the SMALL model path.

Why tiny: user rule 2026-11-26 — whole model must stay UNDER 100 MB.
- Whisper-small fine-tuned is ~926 MB — does NOT fit.
- Whisper-tiny: 39M params. fp32 would be ~156 MB (too big), fp16 ~78 MB (fits),
  int8 ~39 MB (fits easily). So the final model is saved in fp16 and size-checked.
- Tiny Intent v3 is ~1 MB. Total small app: tiny ASR (~78 MB fp16) + Tiny Intent (~1 MB)
  = ~79 MB — under 100 MB.
- Training is much faster than small (39M vs 244M params); CPU fallback is fine.

Same recipe as the small fine-tune (5 epochs, lr 1e-5, batch 8x2, fp16, FLEURS hi_in),
plus: fp16 save + size check, torchaudio instead of librosa (librosa broke on numba
in the small run), same 30-command end-to-end test for direct comparison with small (15/30).
"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells=[]
cells.append(md("""# Whisper-TINY fine-tune (Hindi) — the under-100 MB model
**User rule:** poora model 100 MB ke andar hona chahiye.
- Whisper-small fine-tuned ~926 MB — 100 MB ke andar NAHI aata, isliye bundle nahi hoga.
- Whisper-tiny: 39M params. fp16 me ~78 MB, int8 me ~39 MB — dono 100 MB ke andar.
- Tiny Intent v3 ~1 MB. Total: ~79 MB fp16 + 1 MB = under 100 MB.
- **Part 1 — Sunna:** Whisper-tiny ko FLEURS Hindi (hi_in) se fine-tune karo (5 epochs, lr 1e-5, batch 8x2, fp16). Svarah gated hai, isliye FLEURS primary. (User ne kaha aur acche se fine-tune karo — 3 se 5 epochs badhaye.)
- **Part 2 — Size check:** final model fp16 me save karo, total MB nikalo — 100 MB se kam hona chahiye.
- **Part 3 — WER:** base tiny vs fine-tuned tiny, SAME 50 FLEURS test samples. Reference: fine-tuned small WER 31.1%, base small 77.6%, Large-Turbo 44.03%.
- **Part 4 — End-to-end:** wahi 30 commands (small run wale) -> fine-tuned tiny -> Tiny Intent v2 ONNX. Small ka score 15/30 (50%) tha — tiny ka compare karo.
- **Save:** Drive `MyDrive/voice_command_ai/model_whisper_tiny/` me. Results `whisper_tiny_finetune_results.json` me.
"""))

cells.append(code("""# Step 1: Install + GPU check (T4 mile to achha, nahi to CPU bhi chalega — tiny chhota hai)
!pip install -q transformers datasets torch torchaudio jiwer soundfile accelerate evaluate gtts onnxruntime numpy pandas
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
"""))

cells.append(code("""# Step 2: Load FLEURS Hindi (hi_in) — train/val/test
# Svarah gated hai, isliye FLEURS primary.
from datasets import load_dataset
print("Loading FLEURS hi_in...")
fleurs = load_dataset("google/fleurs", "hi_in")
print(fleurs)
print("train:", len(fleurs["train"]), "| validation:", len(fleurs["validation"]), "| test:", len(fleurs["test"]))
print("example train:", fleurs["train"][0])
"""))

cells.append(code("""# Step 3: Load Whisper-TINY (39M params, ~75 MB fp16)
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
MODEL_ID = "openai/whisper-tiny"
processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model.generation_config.language = "hindi"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
n_params = sum(p.numel() for p in model.parameters())
print("loaded", MODEL_ID, "| params:", n_params/1e6, "M")
print("fp32 size would be ~", n_params*4/1e6, "MB | fp16 size ~", n_params*2/1e6, "MB (target: under 100 MB)")
print("processor sampling_rate:", processor.feature_extractor.sampling_rate)
"""))

cells.append(code("""# Step 4: Data collator + training setup (5 epochs — user ne kaha aur acche se fine-tune karo)
# FLEURS hi_in train ~2.1k utterances — 5 epochs, batch 8, lr 1e-5, fp16.
# Tiny chhota hai, T4 par ~15-25 min, CPU par bhi ho jayega (small se bahut tez).
# load_best_model_at_end + WER metric best checkpoint rakhta hai, to 5 epochs se overfit ka risk kam hai.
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
    output_dir="./whisper-tiny-hindi",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    warmup_steps=100,
    num_train_epochs=5,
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
print("training args ready — 5 epochs, batch 8 x grad_accum 2, lr 1e-5, fp16")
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
    processing_class=processor,
)
print("Starting fine-tune (5 epochs, whisper-tiny)...")
trainer.train()
print("Training done.")
# Save in fp16 so the model stays UNDER 100 MB (fp32 would be ~156 MB)
model.half()
trainer.save_model("./whisper-tiny-hindi-final")
processor.save_pretrained("./whisper-tiny-hindi-final")
print("saved ./whisper-tiny-hindi-final (fp16)")
"""))

cells.append(code("""# Step 5b: SIZE CHECK — total model must be UNDER 100 MB
import os
total = 0
for root, dirs, files in os.walk("./whisper-tiny-hindi-final"):
    for f in files:
        fp = os.path.join(root, f)
        total += os.path.getsize(fp)
        print(f, os.path.getsize(fp)/1e6, "MB")
print(f"TOTAL MODEL SIZE: {total/1e6:.1f} MB")
print("UNDER 100 MB:", total < 100*1e6)
"""))

cells.append(code("""# Step 6: WER before vs after — SAME 100 test samples, base tiny vs fine-tuned tiny
# 100 samples (50 se badhaye — zyada bharosemand WER) par evaluate karo.
import jiwer, time
from transformers import pipeline

test50 = fleurs["test"].select(range(100))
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
print("Evaluating BASE whisper-tiny (100 test samples)...")
base_pipe = pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device=device)
base_hyps, base_times = transcribe_with(base_pipe, test50)
base_wer = jiwer.wer(refs, base_hyps)
print(f"BASE whisper-tiny WER: {base_wer:.4f} ({base_wer*100:.1f}%) | avg latency: {sum(base_times)/len(base_times):.2f}s")

print("Evaluating FINE-TUNED whisper-tiny (100 test samples)...")
ft_pipe = pipeline("automatic-speech-recognition", model="./whisper-tiny-hindi-final", device=device)
ft_hyps, ft_times = transcribe_with(ft_pipe, test50)
ft_wer = jiwer.wer(refs, ft_hyps)
print(f"FINE-TUNED WER: {ft_wer:.4f} ({ft_wer*100:.1f}%) | avg latency: {sum(ft_times)/len(ft_times):.2f}s")
print(f"Improvement: {(base_wer-ft_wer)*100:.1f} points (base {base_wer*100:.1f}% -> fine-tuned {ft_wer*100:.1f}%)")
print("Reference: fine-tuned whisper-SMALL was 31.1% WER (926 MB). Tiny will be worse on WER but under 100 MB — that is the trade-off.")
for ref, b, f in list(zip(refs, base_hyps, ft_hyps))[:5]:
    print("REF :", ref)
    print("BASE:", b)
    print("FT  :", f)
    print()
"""))

cells.append(code("""# Step 7: Load Tiny Intent v2 from Drive (ONNX) — combined pipeline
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

cells.append(code("""# Step 8: End-to-end test — SAME 30 commands as the whisper-small run (for direct comparison)
# gTTS Hindi audio -> Fine-tuned Whisper-TINY -> Tiny Intent v2 ONNX.
# Small run scored 15/30 (50%). Tiny ka score compare karo.
# NOTE: librosa numba error deta hai is Colab image me, isliye torchaudio use karo (small run me bhi yahi fix laga tha).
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
        x = np.array([toks], dtype=np.int64)
        inp = sess.get_inputs()[0].name
        out = sess.run(None, {inp: x})[0]
        idx = int(np.argmax(out, axis=-1)[0])
        return labels[str(idx)] if isinstance(labels, dict) else labels[idx]
    ft_pipe = pipeline("automatic-speech-recognition", model="./whisper-tiny-hindi-final", device=device)
    import torchaudio
    for text, gold in COMMANDS:
        try:
            tts = gTTS(text=text, lang="hi")
            buf = io.BytesIO(); tts.write_to_fp(buf); buf.seek(0)
            y, sr = torchaudio.load(buf)
            if sr != 16000:
                y = torchaudio.functional.resample(y, sr, 16000)
            y = y.mean(dim=0).numpy()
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
    print(f"\\nEND-TO-END accuracy (tiny): {e2e['correct']}/{e2e['total']} = {e2e['correct']/e2e['total']*100:.1f}% (small was 15/30 = 50.0%)")
else:
    print("Tiny Intent ONNX not found in Drive — end-to-end test SKIPPED. Whisper fine-tune results still valid.")
    e2e = {"total": 0, "correct": 0, "rows": [], "skipped": "tiny intent onnx not in Drive"}
"""))

cells.append(code("""# Step 9: Save everything to Drive (taaki runtime recycle par na khoye)
import json, shutil, os, subprocess
results = {
  "model": "openai/whisper-tiny fine-tuned on FLEURS hi_in (5 epochs, lr 1e-5, batch 8x2, fp16, saved fp16)",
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
with open("whisper_tiny_finetune_results.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2, ensure_ascii=False))
os.makedirs("/content/drive/MyDrive/voice_command_ai/model_whisper_tiny", exist_ok=True)
shutil.copy("whisper_tiny_finetune_results.json", "/content/drive/MyDrive/voice_command_ai/model_whisper_tiny/whisper_tiny_finetune_results.json")
print("Copying fine-tuned tiny model to Drive...")
r = subprocess.run(["cp", "-r", "./whisper-tiny-hindi-final", "/content/drive/MyDrive/voice_command_ai/model_whisper_tiny/"], capture_output=True, text=True)
print("copy rc:", r.returncode, r.stderr[:500] if r.stderr else "")
print("Drive folder:", os.listdir("/content/drive/MyDrive/voice_command_ai/model_whisper_tiny/"))
print("\\nDone. Under-100 MB model: Whisper-tiny (Hindi fine-tuned, fp16) + Tiny Intent v3 (~1 MB).")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/train_whisper_tiny_finetune.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/train_whisper_tiny_finetune.ipynb with {len(cells)} cells")
