---
library_name: transformers
license: mit
language:
  - hi
  - en
pipeline_tag: automatic-speech-recognition
tags:
  - whisper
  - hindi
  - hinglish
  - automatic-speech-recognition
  - fine-tuned
  - on-device
  - voice-commands
base_model: openai/whisper-tiny
---

# 🎙️ Xora Whisper AI — fine-tuned Whisper-tiny for Hindi voice commands

**Xora Whisper AI** is `openai/whisper-tiny` fine-tuned on Hindi speech (FLEURS `hi_in`), built for an offline, on-device voice-command assistant on phones. It listens in Hindi / Hinglish / English and feeds a tiny intent classifier ([Tiny Intent v3](https://huggingface.co/mohddanish305/tiny-intent-v3-onnx), 96.2% test accuracy) that understands 16 daily voice commands — calls, alarm, timer, weather, apps.

Made by Mohd Danish. Part of the [xora-whisper-ai](https://github.com/mohddanish305/xora-whisper-ai) project · Flutter package: [flutter_voice_intent v0.2.2](https://pub.dev/packages/flutter_voice_intent).

## 📊 Benchmark

![Xora Whisper AI benchmark](benchmark_xora_whisper.png)

*FLEURS Hindi (hi_in) test set, v6 benchmark 8 Dec 2026 (Colab T4).*

| Test | Base whisper-tiny | **Xora Whisper AI v6** | Improvement |
| --- | --- | --- | --- |
| WER, full test (418 samples) | 261.7% | **62.8%** | **198.9 points** |
| WER, first 100 samples | 273.0% | **61.4%** | 211.6 points |
| Avg latency | 1.09 s/sample | **0.87 s/sample** | 20% faster |
| Model size (fp16 + tokenizer) | ~75 MB | **79.5 MB** | Under the 100 MB limit ✅ |

> ⚠️ **Honest caveat:** 62.8% WER is still far behind fine-tuned Whisper-small's 31.1% — but that model is 926 MB and does not fit the 100 MB on-device limit. This is the under-100 MB trade-off. On short voice commands, real-world accuracy is better than on FLEURS read speech.

## 🚀 How to use

### Hugging Face Transformers (server / Python)

```python
from transformers import pipeline

asr = pipeline(
    "automatic-speech-recognition",
    model="mohddanish305/xora-whisper-ai",
)
print(asr("audio.wav", generate_kwargs={"language": "hi", "task": "transcribe"}))
```

### On-device in Flutter (sherpa-onnx, offline)

Convert first with the notebook in the GitHub repo (`training/convert_xora_to_onnx.ipynb`) — it produces `encoder.int8.onnx`, `decoder.int8.onnx`, `tokens.txt`. Upload those to `mohddanish305/xora-whisper-ai-onnx`, then:

```dart
final dir = await ModelDownloader().downloadXoraOnnx();
final xora = await XoraWhisperTranscriber.create(modelDir: dir.path);
final assistant = VoiceAssistant(classifier: classifier, whisper: xora, ...);
```

See the [Flutter package](https://pub.dev/packages/flutter_voice_intent) for the full example.

## 🧪 Training

| | |
| --- | --- |
| Base model | Xora Whisper AI v5 (continued fine-tune) |
| Data | FLEURS `hi_in` train 2,120 + hi-asr-1k train 800 = 2,920 samples/epoch |
| Epochs | 6 (1,098 steps) · lr 5e-6 · batch 8 × grad-accum 2 · fp16 |
| Hardware | Colab T4 GPU, ~59 min training (8 Dec 2026) |
| Validation WER | 62.09% (step 1,098) |
| Test WER | **61.4%** (first 100) · **62.8%** (full 418) |
| Notebook | `training/train_xora_v6_colab.ipynb` in the GitHub repo |

## 📁 Files in this repo

All 6 model files are live in this repo (79.5 MB total, fp16). There is no `preprocessor_config.json` — the Kaggle training output never produced one, and `processor_config.json` covers the processor config for Whisper.

| File | Size | Note |
| --- | --- | --- |
| `model.safetensors` | 75.54 MB | Fine-tuned weights (fp16) |
| `tokenizer.json` | 3.93 MB | Tokenizer |
| `config.json` | 2.21 KB | Whisper-tiny config |
| `generation_config.json` | 4.46 KB | Generation config |
| `processor_config.json` | 409 B | Processor config |
| `tokenizer_config.json` | 2.11 KB | Tokenizer config |
| `benchmark_xora_whisper.png` | | Benchmark chart |
| `README.md` | | This model card |

## ⚠️ Limitations

- Hindi read speech (FLEURS) is harder than short commands — expect better accuracy on real commands than the 62.8% number suggests, and worse on long, noisy, or heavily accented speech.
- No language detection tuning — use it with `language="hi"`.
- This repo is the **fp16 safetensors** model. For on-device ONNX, use `xora-whisper-ai-onnx`.

## 📝 License

MIT. Copyright 2026 Mohd Danish.
