# 🎙️ Voice Command AI — Xora Whisper AI + Tiny Intent

[![pub.dev](https://img.shields.io/pub/v/flutter_voice_intent.svg)](https://pub.dev/packages/flutter_voice_intent)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Flutter](https://img.shields.io/badge/Flutter-3.50-blue.svg)](https://flutter.dev)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Xora%20Whisper%20AI-yellow.svg)](https://huggingface.co/HF_USERNAME_HERE/xora-whisper-ai)

**Apna khud ka offline voice assistant — sunna, samajhna, bolna. Sab kuch phone par, bina internet ke.**

> 🎤 *"Kal subah 6 baje alarm laga do"* → alarm lag gaya. *"Mummy ko call karo"* → call. *"Mausam kaisa hai?"* → jawab, awaaz mein.

Hindi (Devanagari), Hinglish (Roman) aur English — teeno chalte hain.

---

## 🧩 Kaise kaam karta hai

| Step | Kya | Model | Result |
| --- | --- | --- | --- |
| **1. Sunna** 👂 | Awaaz → text | **Xora Whisper AI** (fine-tuned Whisper-tiny, Hindi) | WER **68.1%** (base tiny: 261.7%) |
| **2. Samajhna** 🧠 | Text → intent + slots | **Tiny Intent v3** (CNN, ONNX int8) | **96.2%** test accuracy |
| **3. Karna** ⚡ | Alarm, timer, call, app kholo | App code (regex slots) | On-device |
| **4. Bolna** 🔊 | Jawab, awaaz mein | Male/female Indian-accent TTS | On-device |

**Fallback rule:** confidence < 0.70 ho ya intent `unknown` ho, to koi device action nahi — cloud AI (Gemini/Groq) ko bhejo.

---

## 📊 Benchmark — Xora Whisper AI vs base whisper-tiny

![Xora Whisper AI benchmark](docs/benchmark_xora_whisper.png)

*FLEURS Hindi (hi_in) test set, Kaggle T4 x2 GPU, 28 Nov 2026. Full benchmark notebook: [`training/benchmark_xora_whisper.ipynb`](training/benchmark_xora_whisper.ipynb).*

| Test | Base whisper-tiny | **Xora Whisper AI** | Improvement |
| --- | --- | --- | --- |
| WER, full test (418 samples) | 261.7% | **68.1%** | **193.5 points** |
| WER, first 100 samples | 273.0% | **64.7%** | 208.3 points |
| Avg latency | 1.09 s/sample | **0.77 s/sample** | 29% faster |
| Model size (fp16 + tokenizer) | ~75 MB | **79.5 MB** | Under the 100 MB limit ✅ |

> ⚠️ **Honest caveat:** 68.1% WER, fine-tuned Whisper-small ke 31.1% se abhi bhi bahut peeche hai — lekin wo 926 MB ka hai aur 100 MB ki limit mein nahi aata. Yehi under-100 MB trade-off hai. Chhote voice commands par real-world accuracy FLEURS read-speech se behtar hoti hai.

### Tiny Intent v3 — samajhne wala model

| | |
| --- | --- |
| Architecture | Tiny CNN, from scratch (1.14M params) |
| Test accuracy | **96.2%** (476 rows, unchanged test set — v2: 95.4%, v1: 88.4%) |
| ONNX int8 size | **1.10 MB** · vocab 608 words |
| Weak intents fixed | get_date F1 0.958, reject_call 0.921, end_call 0.912, mute_call 1.000, hold_call 1.000 |
| Training | Colab CPU, 20 epochs, ~208 s |

### End-to-end (poora pipeline) — abhi pending

| Test | Score | Note |
| --- | --- | --- |
| 60 spoken Hindi commands (v2 + Whisper-small) | **24/60 (40%)** | Alarm (English numbers), date→time, end/mute/hold→answer_call galtiyan |
| 60-command re-test (v3 + Xora) | ⏳ pending | Notebook ready: `training/test_e2e_tiny_v3.ipynb` — pehle Xora model ko Kaggle se Drive mein lana hai |

---

## 🚀 Quickstart

### Flutter app mein (2 minute)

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
// Document photo padhke sunao:
final text = await assistant.readDocumentAloud(imagePath);
// Photo describe karo (Hindi mein):
final desc = await assistant.describeImageAloud(imagePath);
```

📦 Package: [pub.dev/packages/flutter_voice_intent](https://pub.dev/packages/flutter_voice_intent) · Example app: [`packages/flutter_voice_intent/example/`](packages/flutter_voice_intent/example/)

> **Note:** `intent_model_int8.onnx` (1.10 MB) package mein bundled **nahi** hai — Drive (`MyDrive/voice_command_ai/model_v3/`) se copy karke `assets/` mein daalo. `TinyIntentClassifier.loadFromAssets()` missing file par saaf error batata hai.

### Python mein ONNX model

```python
import json, re
import numpy as np
import onnxruntime as ort

# Tokenizer — training notebook se exact match hona chahiye.
# Lowercase, Devanagari + [a-z0-9] rakho, max_len 32, <pad>=0, <unk>=1.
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
print(understand("mujhe ek joke sunao"))  # -> unknown, cloud fallback use karo
```

### Khud train karo (free, Colab / Kaggle)

| Notebook | Kya karta hai |
| --- | --- |
| `training/train_tiny_intent_v3.ipynb` | Tiny Intent v3 train karta hai (CPU, ~4 min) |
| `training/train_whisper_tiny_kaggle.ipynb` | Xora Whisper AI fine-tune karta hai (Kaggle T4 x2, ~40 min) |
| `training/benchmark_xora_whisper.ipynb` | Full 418-sample benchmark, no retraining |
| `training/test_e2e_tiny_v3.ipynb` | 60-command end-to-end test (Xora + Tiny Intent v3) |
| `training/convert_xora_to_onnx.ipynb` | Xora safetensors → ONNX (sherpa-onnx, on-device) |

---

## 🗂️ Repo structure

```
voice_command_ai/
├── README.md                  # ye file
├── LICENSE                    # MIT, © 2026 Danish Sheikh
├── data/
│   ├── train_v3.csv           # 2,629 rows (train, v3 — latest)
│   ├── train_v2.csv           # 2,316 rows
│   ├── train.csv / val.csv / test.csv / full.csv   # v1 (2,594 rows)
│   ├── noisy_test_v3.csv      # 57 noisy Whisper transcripts
│   └── intents.json           # 16 intents
├── training/                  # Colab / Kaggle notebooks (upar table dekho)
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
├── chat_replies.py            # chhoti baat-cheet ke Hinglish replies
├── image_reader.py            # OCR + image describe (Tesseract + BLIP)
├── test_model.py              # Tiny Intent ko PC par test karo
└── generate_dataset.py / generate_v2_additions.py / generate_v3_additions.py
```

## 🎯 16 Intents

| Group | Intents |
| --- | --- |
| 📞 Calls | answer_call, reject_call, end_call, mute_call, hold_call, make_call (slot: contact) |
| ⏰ Clock | set_alarm (time, day), cancel_alarm, set_timer (duration), start_stopwatch, stop_stopwatch |
| ℹ️ Info | get_time, get_date, get_weather (city) |
| 📱 Apps | open_app (app_name) |
| ❓ Fallback | unknown (kuch aur — cloud AI ko bhejo) |

Languages: Hindi Devanagari, Hinglish Roman, English. Example: `कॉल उठा लो` / `call utha lo yaar` / `pick up the call`.

## 📦 Dataset

- **v3:** 2,629 train rows + 228 val + 476 test. Train/test overlap: **0**. Duplicates: **0**.
- Test set mein 230 handwritten sentences hain jo train mein kabhi nahi aaye — isliye score honest hai.
- Templates (random names, times, cities, apps) + handwritten sentences + Whisper ki noisy transcripts.
- Regenerate: `python3 generate_dataset.py` (v1) · v3 ke liye `generate_v3_additions.py` dekho.
- Hugging Face dataset: `HF_USERNAME_HERE/voice-command-intents-hindi-hinglish-english`

## 📏 Size rule — 100 MB se neeche

Poora model **100 MB ke andar** hona chahiye (user ka rule). Tiny Intent v3: 1.10 MB. Xora Whisper AI: 79.5 MB. Dono milke ~81 MB — limit ke andar ✅. Whisper-small (926 MB) isliye bundle nahi hota.

## 🔗 Links

| | |
| --- | --- |
| 📦 Flutter package | [pub.dev/packages/flutter_voice_intent](https://pub.dev/packages/flutter_voice_intent) |
| 🤗 Xora Whisper AI (HF) | `HF_USERNAME_HERE/xora-whisper-ai` (upload pending — model abhi Kaggle Output mein hai) |
| 🤗 Xora ONNX (HF) | `HF_USERNAME_HERE/xora-whisper-ai-onnx` (conversion pending) |
| 🤗 Dataset (HF) | `HF_USERNAME_HERE/voice-command-intents-hindi-hinglish-english` |
| 💬 Voice Assistant demo | Web demo (Space: `voice-assistant`) — mic button, Hindi/Hinglish/English |

## 📝 License

MIT — see [LICENSE](LICENSE). Copyright 2026 Danish Sheikh.
