# 🎙️ Voice Command AI — Xora Whisper AI + Tiny Intent

[![pub.dev](https://img.shields.io/pub/v/flutter_voice_intent.svg)](https://pub.dev/packages/flutter_voice_intent)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Flutter](https://img.shields.io/badge/Flutter-3.50-blue.svg)](https://flutter.dev)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Xora%20Whisper%20AI-yellow.svg)](https://huggingface.co/mohddanish305/xora-whisper-ai)

**Your own offline voice assistant — listen, understand, speak. Everything on the phone, no internet needed.**

> 🎤 *"Kal subah 6 baje alarm laga do"* → alarm set. *"Mummy ko call karo"* → calling. *"Mausam kaisa hai?"* → answered, out loud.

Works in Hindi (Devanagari), Hinglish (Roman script) and English.

---

## 🧩 How it works

| Step | What | Model | Result |
| --- | --- | --- | --- |
| **1. Listen** 👂 | Speech → text | **Xora Whisper AI v6** (fine-tuned Whisper-tiny, Hindi) | WER **62.8%** (base tiny: 261.7%) |
| **2. Understand** 🧠 | Text → intent + slots | **Tiny Intent v3** (CNN, ONNX int8) | **96.2%** test accuracy |
| **3. Act** ⚡ | Alarm, timer, call, open app | App code (regex slots) | On-device |
| **4. Speak** 🔊 | Spoken reply | Male/female Indian-accent TTS | On-device |

**Fallback rule:** if confidence is below 0.70 or the intent is `unknown`, no device action runs — send it to a cloud AI (Gemini/Groq) instead.

---

## 📊 Benchmark — Xora Whisper AI vs base whisper-tiny

![Xora Whisper AI benchmark](docs/benchmark_xora_whisper.png)

*FLEURS Hindi (hi_in) test set, v6 benchmark 8 Dec 2026 (Colab T4). Full benchmark notebook: [`training/benchmark_xora_whisper.ipynb`](training/benchmark_xora_whisper.ipynb).*

| Test | Base whisper-tiny | **Xora Whisper AI v6** | Improvement |
| --- | --- | --- | --- |
| WER, full test (418 samples) | 261.7% | **62.8%** | **198.9 points** |
| WER, first 100 samples | 273.0% | **61.4%** | 211.6 points |
| Avg latency | 1.09 s/sample | **0.87 s/sample** | 20% faster |
| Model size (fp16 + tokenizer) | ~75 MB | **79.5 MB** | Under the 100 MB limit ✅ |

> ⚠️ **Honest caveat:** 62.8% WER is still far behind the fine-tuned Whisper-small's 31.1% — but that model is 926 MB and does not fit the 100 MB limit. That is the under-100 MB trade-off. On short voice commands, real-world accuracy is better than on FLEURS read speech.

### Tiny Intent v3 — the understanding model

| | |
| --- | --- |
| Architecture | Tiny CNN, from scratch (1.14M params) |
| Test accuracy | **96.2%** (476 rows, unchanged test set — v2: 95.4%, v1: 88.4%) |
| ONNX int8 size | **1.10 MB** · vocab 608 words |
| Weak intents fixed | get_date F1 0.958, reject_call 0.921, end_call 0.912, mute_call 1.000, hold_call 1.000 |
| Training | Colab CPU, 20 epochs, ~208 s |

### End-to-end (full pipeline) — still pending

| Test | Score | Note |
| --- | --- | --- |
| 60 spoken Hindi commands (v2 + Whisper-small) | **24/60 (40%)** | Mistakes on alarms with English numbers, dates heard as time, end/mute/hold heard as answer_call |
| 60-command re-test (v3 + Xora) | ⏳ pending | Notebook ready: `training/test_e2e_tiny_v3.ipynb` — Xora model is now in Drive (`model_whisper_tiny/`), run it in Colab |

---

## 🚀 Quickstart

### In a Flutter app (2 minutes)

```yaml
# pubspec.yaml
dependencies:
  flutter_voice_intent: ^0.2.0
```

```dart
import 'package:flutter_voice_intent/flutter_voice_intent.dart';

final classifier = await TinyIntentClassifier.loadFromAssets();
final assistant = VoiceAssistant(
  classifier: classifier,
  actions: MyDeviceActions(), // implement DeviceActions in your app
  voice: VoiceChoice(gender: VoiceGender.female, language: 'hi-IN'),
);

// Mic button:
final exchange = await assistant.listenAndHandle();
// Type box:
final exchange2 = await assistant.handleText('kal subah 6 baje alarm laga do');
// Read a document photo aloud:
final text = await assistant.readDocumentAloud(imagePath);
// Describe a photo (in Hindi):
final desc = await assistant.describeImageAloud(imagePath);
```

📦 Package: [pub.dev/packages/flutter_voice_intent](https://pub.dev/packages/flutter_voice_intent) · Example app: [`packages/flutter_voice_intent/example/`](packages/flutter_voice_intent/example/)

> **Note:** `intent_model_int8.onnx` (1.10 MB) is **not** bundled in the package — copy it from Drive (`MyDrive/voice_command_ai/model_v3/`) into `assets/`. `TinyIntentClassifier.loadFromAssets()` gives a clear error if the file is missing.

### ONNX model in Python

```python
import json, re
import numpy as np
import onnxruntime as ort

# Tokenizer — must match the training notebook exactly.
# Lowercase, keep Devanagari + [a-z0-9], max_len 32, <pad>=0, <unk>=1.
vocab = json.load(open("packages/flutter_voice_intent/assets/vocab.json", encoding="utf-8"))
labels = json.load(open("packages/flutter_voice_intent/assets/labels.json", encoding="utf-8"))

def encode(text):
    ids = [vocab.get(w, 1) for w in re.findall(r"[\u0900-\u097f]+|[a-z0-9]+", text.lower())][:32]
    return ids + [0] * (32 - len(ids))

sess = ort.InferenceSession("model_v3/intent_model_int8.onnx",
                            providers=["CPUExecutionProvider"])

def understand(text):
    x = np.array([encode(text)], dtype=np.int64)
    logits = sess.run(None, {"input": x})[0][0]
    probs = np.exp(logits) / np.exp(logits).sum()
    i = int(probs.argmax())
    return {"intent": labels[str(i)], "confidence": float(probs[i])}

print(understand("kal subah 6 baje alarm laga do"))
print(understand("mujhe ek joke sunao"))  # -> unknown, use the cloud fallback
```

### Train it yourself (free, Colab / Kaggle)

| Notebook | What it does |
| --- | --- |
| `training/train_tiny_intent_v3.ipynb` | Trains Tiny Intent v3 (CPU, ~4 min) |
| `training/train_whisper_tiny_kaggle.ipynb` | Fine-tunes Xora Whisper AI (Kaggle T4 x2, ~40 min) |
| `training/benchmark_xora_whisper.ipynb` | Full 418-sample benchmark, no retraining |
| `training/test_e2e_tiny_v3.ipynb` | 60-command end-to-end test (Xora + Tiny Intent v3) |
| `training/convert_xora_to_onnx.ipynb` | Xora safetensors → ONNX (sherpa-onnx, on-device) |

---

## 🗂️ Repo structure

```
xora-whisper-ai/
├── README.md                  # this file
├── LICENSE                    # MIT, © 2026 Mohd Danish
├── data/
│   ├── train_v3.csv           # 2,629 rows (train, v3 — latest)
│   ├── train_v2.csv           # 2,316 rows
│   ├── train.csv / val.csv / test.csv / full.csv   # v1 (2,594 rows)
│   ├── noisy_test_v3.csv      # 57 noisy Whisper transcripts
│   └── intents.json           # 16 intents
├── training/                  # Colab / Kaggle notebooks (see the table above)
├── docs/
│   └── benchmark_xora_whisper.png   # benchmark chart
├── packages/
│   ├── flutter_voice_intent/  # Flutter package v0.2.0 (pub.dev live ✅)
│   └── react-voice-intent/    # React package v0.1.0 (v3 update pending)
├── huggingface/
│   ├── model/                 # Xora model card + config
│   ├── dataset/               # dataset card
│   └── UPLOAD_STEPS.md
├── github/
│   └── PUSH_STEPS.md
├── chat_replies.py            # small-talk replies in Hinglish
├── image_reader.py            # OCR + image describe (Tesseract + BLIP)
├── test_model.py              # test Tiny Intent on a PC
└── generate_dataset.py / generate_v2_additions.py / generate_v3_additions.py
```

## 🎯 16 Intents

| Group | Intents |
| --- | --- |
| 📞 Calls | answer_call, reject_call, end_call, mute_call, hold_call, make_call (slot: contact) |
| ⏰ Clock | set_alarm (time, day), cancel_alarm, set_timer (duration), start_stopwatch, stop_stopwatch |
| ℹ️ Info | get_time, get_date, get_weather (city) |
| 📱 Apps | open_app (app_name) |
| ❓ Fallback | unknown (anything else — send to cloud AI) |

Languages: Hindi Devanagari, Hinglish Roman, English. Example: `कॉल उठा लो` / `call utha lo yaar` / `pick up the call`.

## 📦 Dataset

- **v3:** 2,629 train rows + 228 val + 476 test. Train/test overlap: **0**. Duplicates: **0**.
- The test set holds 230 handwritten sentences that never appear in training — that is why the score is honest.
- Templates (random names, times, cities, apps) + handwritten sentences + noisy Whisper transcripts.
- Regenerate: `python3 generate_dataset.py` (v1) · for v3 see `generate_v3_additions.py`.
- Hugging Face dataset: `mohddanish305/voice-command-intents-hindi-hinglish-english`

## 📏 Size rule — under 100 MB

The whole model must stay **under 100 MB** (the user's rule). Tiny Intent v3: 1.10 MB. Xora Whisper AI: 79.5 MB. Together ~81 MB — inside the limit ✅. Whisper-small (926 MB) is not bundled for this reason.

## 🔗 Links

| | |
| --- | --- |
| 📦 Flutter package | [pub.dev/packages/flutter_voice_intent](https://pub.dev/packages/flutter_voice_intent) |
| 🤗 Xora Whisper AI (HF) | [mohddanish305/xora-whisper-ai](https://huggingface.co/mohddanish305/xora-whisper-ai) — live, 6 files, 79.5 MB |
| 🤗 Xora ONNX (HF) | `mohddanish305/xora-whisper-ai-onnx` (conversion pending) |
| 📊 Xora Whisper AI (Kaggle) | [mohddanish305/xora-whisper-ai](https://www.kaggle.com/models/mohddanish305/xora-whisper-ai) — live, public, MIT, 6 files |
| 🤗 Dataset (HF) | `mohddanish305/voice-command-intents-hindi-hinglish-english` |
| 💬 Voice Assistant demo | Web demo (Space: `voice-assistant`) — mic button, Hindi/Hinglish/English |

## 📝 License

MIT — see [LICENSE](LICENSE). Copyright 2026 Mohd Danish.
