#!/usr/bin/env python3
"""Build test_e2e_tiny_v3.ipynb for Google Colab.
60-command end-to-end re-test — the REAL check of the v3 fix:
  gTTS Hindi audio -> fine-tuned Whisper-tiny "Xora Whisper AI" (Drive model_whisper_tiny/whisper-tiny-hindi-final)
  -> Tiny Intent v3 ONNX (Drive model_v3/intent_model_int8.onnx).
60 commands, same per-intent distribution as the 24/60 (40%) v2+small test so the
numbers compare fairly: set_alarm 6, cancel_alarm 3, set_timer 6, start_stopwatch 3,
stop_stopwatch 3, get_time 4, get_date 5, get_weather 5, open_app 5, make_call 3,
answer_call 4, reject_call 3, end_call 3, mute_call 2, hold_call 2, unknown 3.
Extra focus on the old weak areas: alarm numbers in Hindi words, date vs time,
call reject/end/mute/hold, unknown/small-talk.
Save results to Drive MyDrive/voice_command_ai/e2e_tiny_v3_results.json
NOTE: the Whisper-tiny model must first be in Drive at
MyDrive/voice_command_ai/model_whisper_tiny/whisper-tiny-hindi-final
(downloaded from the Kaggle Version 5 Output). If it is missing, Step 2 stops
with a clear message instead of crashing.
"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells=[]
cells.append(md("""# 60-Command End-to-End Re-Test — Xora Whisper AI (tiny) + Tiny Intent v3
Yehi asli check hai v3 fix ka:
- **ASR:** fine-tuned Whisper-tiny **"Xora Whisper AI"** (Drive `model_whisper_tiny/whisper-tiny-hindi-final`, 79.5 MB, WER 64.7% on 100 FLEURS samples)
- **Intent:** Tiny Intent **v3** ONNX (Drive `model_v3/intent_model_int8.onnx`, clean test 96.2%, 1.10 MB)
- **60 commands**, wahi per-intent distribution jo pichhle test me thi (v2 + fine-tuned small = **24/60 = 40.0%**), taaki number seedha compare ho.
- Weak areas par extra focus: Hindi words me alarm numbers, date vs time, call reject/end/mute/hold, unknown.
- **Save:** results `e2e_tiny_v3_results.json` Drive `MyDrive/voice_command_ai/` me.
- Pehle `model_whisper_tiny/` ko Kaggle Output se Drive me copy karna zaroori hai — nahi to Step 2 ruk jayega aur saaf batayega.
"""))

cells.append(code("""# Step 1: Install + device check (CPU is fine for tiny inference)
!pip install -q transformers torch torchaudio jiwer soundfile onnxruntime numpy pandas gtts librosa
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
"""))

cells.append(code("""# Step 2: Mount Drive + check BOTH models exist (clear stop if tiny is missing)
from google.colab import drive
drive.mount('/content/drive')
import os
whisper_path = "/content/drive/MyDrive/voice_command_ai/model_whisper_tiny/whisper-tiny-hindi-final"
intent_base = "/content/drive/MyDrive/voice_command_ai/model_v3"
intent_path = os.path.join(intent_base, "intent_model_int8.onnx")
print("Whisper-tiny (Xora) exists:", os.path.exists(whisper_path))
if os.path.exists(whisper_path):
    print("  files:", sorted(os.listdir(whisper_path)))
print("Tiny Intent v3 ONNX exists:", os.path.exists(intent_path))
print("v3 vocab exists:", os.path.exists(os.path.join(intent_base, "vocab.json")))
print("v3 labels exists:", os.path.exists(os.path.join(intent_base, "labels.json")))
assert os.path.exists(whisper_path), "STOP: Whisper-tiny model Drive me nahi mila — pehle Kaggle Version 5 Output se model_whisper_tiny/whisper-tiny-hindi-final ko Drive MyDrive/voice_command_ai/ me copy karo."
assert os.path.exists(intent_path), "STOP: Tiny Intent v3 ONNX Drive me nahi mila — Drive MyDrive/voice_command_ai/model_v3/ check karo."
print("Both models found — proceeding.")
"""))

cells.append(code("""# Step 3: Load fine-tuned Whisper-tiny + Tiny Intent v3 ONNX
from transformers import pipeline
import json, numpy as np, onnxruntime as ort
device = 0 if torch.cuda.is_available() else -1
print("Loading Xora Whisper AI (fine-tuned whisper-tiny) from Drive...")
asr = pipeline("automatic-speech-recognition", model=whisper_path, device=device)
print("Whisper-tiny loaded.")
sess = ort.InferenceSession(intent_path, providers=["CPUExecutionProvider"])
labels = json.load(open(os.path.join(intent_base, "labels.json")))
vocab = json.load(open(os.path.join(intent_base, "vocab.json")))
print("Tiny Intent v3 loaded — labels:", labels)
print("v3 vocab size:", len(vocab))
def predict_intent(text):
    toks = [vocab.get(w, vocab.get("<unk>", 1)) for w in text.lower().split()]
    x = np.array([(toks + [0]*32)[:32]], dtype=np.int64)  # fixed 32-token input, pad with 0
    inp = sess.get_inputs()[0].name
    out = sess.run(None, {inp: x})[0]
    return labels[int(np.argmax(out, axis=-1)[0])]
print("sanity:", predict_intent("kal subah 6 baje alarm laga do"))
"""))

cells.append(code("""# Step 4: 60-command end-to-end test (same distribution as the 24/60 test)
from gtts import gTTS
import io, librosa
COMMANDS = [
 # set_alarm x6 — Hindi-word numbers included (old weak area)
 ("kal subah 6 baje alarm laga do", "set_alarm"),
 ("kal subah chhe baje alarm laga do", "set_alarm"),
 ("subah paanch baje alarm laga do", "set_alarm"),
 ("kal subah 7 baje alarm laga do", "set_alarm"),
 ("raat 10 baje ka alarm laga do", "set_alarm"),
 ("subah saade aath baje alarm laga do", "set_alarm"),
 # cancel_alarm x3
 ("alarm band kar do", "cancel_alarm"),
 ("kal ka alarm cancel kar do", "cancel_alarm"),
 ("alarm hata do", "cancel_alarm"),
 # set_timer x6
 ("10 minute ka timer lagao", "set_timer"),
 ("5 minute ka timer lagao", "set_timer"),
 ("das minute ka timer lagao", "set_timer"),
 ("15 minute ka timer set karo", "set_timer"),
 ("ek ghante ka timer lagao", "set_timer"),
 ("timer band kar do", "set_timer"),
 # start_stopwatch x3
 ("stopwatch chalu karo", "start_stopwatch"),
 ("stopwatch start karo", "start_stopwatch"),
 ("stopwatch shuru karo", "start_stopwatch"),
 # stop_stopwatch x3
 ("stopwatch band karo", "stop_stopwatch"),
 ("stopwatch rok do", "stop_stopwatch"),
 ("stopwatch stop karo", "stop_stopwatch"),
 # get_time x4
 ("abhi kitne baje hain", "get_time"),
 ("abhi time kya hai", "get_time"),
 ("samay kya hua hai", "get_time"),
 ("abhi kitna time hua", "get_time"),
 # get_date x5 — date vs time confusion (old weak area)
 ("aaj kya date hai", "get_date"),
 ("kal ki date kya hai", "get_date"),
 ("aaj ka din kaun sa hai", "get_date"),
 ("aaj tareekh kya hai", "get_date"),
 ("aaj kaun sa din hai", "get_date"),
 # get_weather x5
 ("mumbai me mausam kaisa hai", "get_weather"),
 ("delhi me mausam kaisa hai", "get_weather"),
 ("aaj ka mausam batao", "get_weather"),
 ("baarish hogi kya aaj", "get_weather"),
 ("kal mausam kaisa rahega", "get_weather"),
 # open_app x5
 ("youtube khol do", "open_app"),
 ("whatsapp khol do", "open_app"),
 ("instagram khol do", "open_app"),
 ("camera khol do", "open_app"),
 ("settings khol do", "open_app"),
 # make_call x3
 ("rahul ko call lagao", "make_call"),
 ("mummy ko phone lagao", "make_call"),
 ("faiz mamu ko call karo", "make_call"),
 # answer_call x4
 ("call utha lo", "answer_call"),
 ("call attend karo", "answer_call"),
 ("phone utha lo", "answer_call"),
 ("call le lo", "answer_call"),
 # reject_call x3
 ("call kaat do", "reject_call"),
 ("call reject kar do", "reject_call"),
 ("call mat uthao", "reject_call"),
 # end_call x3
 ("call end karo", "end_call"),
 ("phone kaat do", "end_call"),
 ("call band karo", "end_call"),
 # mute_call x2
 ("call mute kar do", "mute_call"),
 ("phone mute kar do", "mute_call"),
 # hold_call x2
 ("call hold par rakho", "hold_call"),
 ("call ko hold karo", "hold_call"),
 # unknown x3 — small talk / out of scope (old weak area: wrongly fired answer_call)
 ("mujhe ek joke sunao", "unknown"),
 ("tum kaun ho", "unknown"),
 ("aaj mood achha hai", "unknown"),
]
print("total commands:", len(COMMANDS))
correct = 0
rows = []
for text, gold in COMMANDS:
    try:
        tts = gTTS(text=text, lang="hi")
        buf = io.BytesIO(); tts.write_to_fp(buf); buf.seek(0)
        y, sr = librosa.load(buf, sr=16000, mono=True)
        hyp = asr({"array": y, "sampling_rate": 16000})["text"].strip()
        pred = predict_intent(hyp)
        ok = (pred == gold)
        correct += int(ok)
        rows.append({"command": text, "gold": gold, "transcript": hyp, "pred": pred, "correct": ok})
        print(f"{'OK  ' if ok else 'MISS'} gold={gold:12s} pred={pred:12s} | transcript='{hyp}' | cmd='{text}'")
    except Exception as ex:
        print("ERROR", text, ex)
        rows.append({"command": text, "gold": gold, "transcript": "", "pred": "", "correct": False})
print(f"\\nEND-TO-END: {correct}/{len(COMMANDS)} = {correct/len(COMMANDS)*100:.1f}%  (last time v2 + fine-tuned small = 24/60 = 40.0%)")
"""))

cells.append(code("""# Step 5: Per-intent breakdown + save results to Drive
import json, os, shutil
from collections import defaultdict
tot = defaultdict(int); cor = defaultdict(int)
for r in rows:
    tot[r["gold"]] += 1
    cor[r["gold"]] += int(r["correct"])
print("PER-INTENT (vs last time v2+small):")
for intent in sorted(tot):
    print(f"  {intent:15s} {cor[intent]}/{tot[intent]}")
results = {
  "model": "Xora Whisper AI (fine-tuned whisper-tiny, 79.5 MB) + Tiny Intent v3 ONNX (1.10 MB)",
  "total": len(rows), "correct": correct,
  "accuracy": correct/len(rows) if rows else 0,
  "last_time": "24/60 = 40.0% (v2 + fine-tuned whisper-small)",
  "per_intent": {k: {"correct": cor[k], "total": tot[k]} for k in sorted(tot)},
  "rows": rows,
}
with open("e2e_tiny_v3_results.json","w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
os.makedirs("/content/drive/MyDrive/voice_command_ai/", exist_ok=True)
shutil.copy("e2e_tiny_v3_results.json", "/content/drive/MyDrive/voice_command_ai/e2e_tiny_v3_results.json")
print(json.dumps({k: v for k, v in results.items() if k != "rows"}, indent=2, ensure_ascii=False))
print("\\nSaved to Drive: MyDrive/voice_command_ai/e2e_tiny_v3_results.json")
print("Done — Xora Whisper AI + Tiny Intent v3 tested end-to-end on Colab.")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/test_e2e_tiny_v3.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/test_e2e_tiny_v3.ipynb with {len(cells)} cells")
