---
library_name: onnx
tags:
  - voice-commands
  - intent-classification
  - onnx
  - hindi
  - hinglish
language:
  - hi
  - en
pipeline_tag: text-classification
license: mit
---

# 🧠 Tiny Intent v3 — tiny on-device voice-command classifier (ONNX int8)

A tiny CNN that reads one text sentence (from the phone's speech-to-text) and returns one of **16 intents** with a confidence score. **1.14M params, 1.10 MB int8 ONNX** — runs fully offline on a phone.

Example:

- Input: `kal subah 6 baje alarm laga do`
- Output: `set_alarm` (confidence ~0.99)

The model only decides the **intent**. Slots (time, contact name, app name, city, duration) are extracted with simple rules / regex in the app code, not by the model.

Companion models: [Xora Whisper AI](https://huggingface.co/mohddanish305/xora-whisper-ai) (listening, fine-tuned Whisper-tiny Hindi) · Dataset: [voice-command-intents-hindi-hinglish-english](https://huggingface.co/datasets/mohddanish305/voice-command-intents-hindi-hinglish-english) · Code: [voice-command-ai on GitHub](GITHUB_REPO_URL_HERE) · Flutter package: [flutter_voice_intent v0.2.0](https://pub.dev/packages/flutter_voice_intent).

## Intents (16)

| Group | Intents |
| --- | --- |
| 📞 Calls | answer_call, reject_call, end_call, mute_call, hold_call, make_call |
| ⏰ Clock | set_alarm, cancel_alarm, set_timer, start_stopwatch, stop_stopwatch |
| ℹ️ Info | get_time, get_date, get_weather |
| 📱 Apps | open_app |
| ❓ Fallback | unknown |

Full id → name map is in `labels.json` (alphabetical order):
0 answer_call, 1 cancel_alarm, 2 end_call, 3 get_date, 4 get_time,
5 get_weather, 6 hold_call, 7 make_call, 8 mute_call, 9 open_app,
10 reject_call, 11 set_alarm, 12 set_timer, 13 start_stopwatch,
14 stop_stopwatch, 15 unknown.

Languages: Hindi in Devanagari, Hinglish in Roman script, and English.

## 📁 Files in this repo

| File | Size | Note |
| --- | --- | --- |
| `intent_model_int8.onnx` | 1.10 MB | **The model to use** (int8 quantized) — ⏳ pending, still only in Drive `model_v3/` |
| `vocab.json` | 9,530 bytes | Word vocab, 608 words |
| `labels.json` | 308 bytes | Intent id → name map |
| `config.json` | | Labels, max_len, model info |

> Source of the ONNX file: Google Drive `MyDrive/voice_command_ai/model_v3/` (trained 26 Nov 2026).

## 🚀 How to use

### Python (onnxruntime)

```python
import json, re
import numpy as np
import onnxruntime as ort

# Word-level tokenizer — must match training exactly.
# Lowercase, keep Devanagari + [a-z0-9], max_len 32, <pad>=0, <unk>=1.
vocab = json.load(open("vocab.json", encoding="utf-8"))
labels = json.load(open("labels.json", encoding="utf-8"))

def encode(text):
    words = re.findall(r"[\u0900-\u097f]+|[a-z0-9]+", str(text).lower())
    ids = [vocab.get(w, 1) for w in words][:32]
    ids += [0] * (32 - len(ids))
    return ids

sess = ort.InferenceSession("intent_model_int8.onnx",
                            providers=["CPUExecutionProvider"])

def understand(text):
    x = np.array([encode(text)], dtype=np.int64)
    logits = sess.run(None, {"input": x})[0][0]
    probs = np.exp(logits) / np.exp(logits).sum()
    i = int(probs.argmax())
    return {"intent": labels[str(i)], "confidence": float(probs[i])}

print(understand("kal subah 6 baje alarm laga do"))
print(understand("call utha lo yaar"))
print(understand("mujhe ek joke sunao"))  # -> unknown
```

### Fallback rule

If confidence is below **0.70**, or the intent is `unknown`, do **not** run a device action. Send the sentence to a free cloud AI (Gemini or Groq) instead.

### Flutter / React

The same ONNX file runs in both — see the [Flutter package](https://pub.dev/packages/flutter_voice_intent). Device actions are Android-first; iOS does not allow third-party apps to answer or control calls.

## 📊 Metrics (v3 — honest numbers)

| | |
| --- | --- |
| Model | Tiny CNN, trained from scratch |
| Parameters | 1,143,824 (1.14M) |
| Test accuracy | **96.2%** on test.csv (476 rows, unchanged test set) |
| ONNX test accuracy | **96.2%** — identical to PyTorch, export is correct |
| ONNX int8 size | **1.10 MB** |
| Vocab | 608 words |
| Training | Google Colab CPU, 2026-11-26, 20 epochs, ~208 s |
| History | v1: 88.4% → v2: 95.4% → **v3: 96.2%** |

Per-intent F1 (clean test): get_date 0.958, reject_call 0.921, end_call 0.912, mute_call 1.000, hold_call 1.000, cancel_alarm 0.981, set_alarm 1.000, open_app 0.925, unknown 0.935. Macro F1 0.965.

## Training data

- **v3:** 2,629 train rows + 228 val + 476 test. Train/test overlap: **0**. Duplicates: **0**.
- 16 intents, Hindi Devanagari, Hinglish Roman, English.
- Templates (random names, times, cities, apps) + handwritten sentences + noisy Whisper transcripts.
- **230 handwritten sentences are in test.csv only** — they never appear in training, so the score is honest.
- Dataset card and files: [voice-command-intents-hindi-hinglish-english](https://huggingface.co/datasets/mohddanish305/voice-command-intents-hindi-hinglish-english).

## ⚠️ Limitations

- Confusable intent families: calls (answer / reject / end / make / mute / hold), alarms (set / cancel), timer vs stopwatch — they share many words.
- No open-ended chat or general questions — use the cloud fallback.
- Slot extraction is rule-based in the app, not done by this model.
- Short commands and typos from speech-to-text can still confuse it.

## 📝 License

MIT. Copyright 2026 Mohd Danish.
