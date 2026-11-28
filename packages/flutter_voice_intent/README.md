# flutter_voice_intent

Offline on-device voice commands for Flutter: **listen** (Xora Whisper
AI, fine-tuned Whisper-tiny Hindi) → **understand** (Tiny Intent v3,
96.2% test accuracy) → **act** (alarms, timers, apps) → **speak**
(male/female Indian-accent TTS). Plus **read a document aloud** (ML Kit
OCR) and **describe a picture** (BLIP caption → Hindi).

Built for Danish Sheikh's combined Tiny Intent Model.

## Verified numbers (do not change without re-measuring)

| Part | Model | Result |
|---|---|---|
| Understanding | Tiny Intent v3 CNN (1.14M params, ONNX int8 1.10 MB) | **96.2% test accuracy** (476 rows, unchanged test set — beats v2's 95.4%) |
| Listening | Xora Whisper AI — fine-tuned Whisper-tiny, full 418-sample FLEURS hi_in test | **WER 68.1%** vs base whisper-tiny **261.7%** (193.5-point improvement); avg latency **0.77 s** |
| Listening (old) | Whisper-small fine-tuned on FLEURS Hindi | **WER 31.1%** vs base Whisper-small **77.6%** — but 926 MB, does not fit the 100 MB limit |
| End-to-end | Whisper-small → Tiny Intent v2, 60 spoken Hindi commands | **24/60 (40%)** — correct on weather/time/timer/apps/calls; wrong on alarms with English numbers, dates heard as time, end/mute/hold calls heard as answer. The re-test with Xora + Tiny Intent v3 is still pending. |

Honest caveat: Xora's 68.1% WER is much worse than the fine-tuned
Whisper-small's 31.1%. That is the under-100 MB trade-off — Xora is
79.5 MB total, the small model is 926 MB. On short voice commands the
real-world accuracy is better than on FLEURS read speech.

![Xora Whisper AI benchmark](https://raw.githubusercontent.com/GITHUB_USERNAME_HERE/voice_command_ai/main/docs/benchmark_xora_whisper.png)

## Install

```yaml
dependencies:
  flutter_voice_intent: ^0.2.0
```

## Setup — model files

1. **Tiny Intent (bundled, ~10 KB):** `assets/vocab.json` and
   `assets/labels.json` are already in this package (v3: 608 words,
   9,530 bytes — rebuilt from `data/train_v3.csv` with the training
   notebook's exact algorithm; see `assets/README_ASSETS.md`).
2. **Tiny Intent ONNX (copy it):** download
   `intent_model_int8.onnx` (1.10 MB) from Drive
   (`MyDrive/voice_command_ai/model_v3/`) into `assets/` and uncomment
   it in `pubspec.yaml`. Without it,
   `TinyIntentClassifier.loadFromAssets()` throws a clear error telling
   you exactly what to copy.
3. **Xora Whisper AI — on-device (recommended):** run the conversion
   notebook `training/convert_xora_to_onnx.ipynb` (Colab/Kaggle) on the
   fine-tuned safetensors model — it produces `encoder.int8.onnx`,
   `decoder.int8.onnx` and `tokens.txt`. Upload those 3 files to
   Hugging Face (`mohddanish305/xora-whisper-ai-onnx`), then in your app:
   ```dart
   final dir = await ModelDownloader().downloadXoraOnnx();
   final xora = await XoraWhisperTranscriber.create(modelDir: dir.path);
   ```
   Pass `xora` as `VoiceAssistant(whisper: xora, ...)`. Fully offline,
   Android + iOS.
4. **Xora Whisper AI — via Hugging Face API (no conversion):** upload
   the 7 safetensors files (`Drive` has them only on Kaggle Output so
   far — `model_whisper_tiny/whisper-tiny-hindi-final/`, 79.5 MB) to
   Hugging Face (`mohddanish305/xora-whisper-ai`), then:
   ```dart
   WhisperTranscriber(modelId: 'mohddanish305/xora-whisper-ai')
   ```
   Needs internet; the model runs server-side. Until the repo exists,
   the default is the base `openai/whisper-small`.
5. **No Whisper yet:** the app uses the phone's on-device speech
   recognition (`DeviceSpeechTranscriber`, hi-IN) — it works today with
   no download.
6. **BLIP captioning (API today, on-device later):** `ImageDescriber`
   calls `Salesforce/blip-image-captioning-base` via HF Inference and
   translates the caption to Hindi. `ModelDownloader.downloadBlipOnnx()`
   caches the Xenova quantised ONNX files for future on-device decoding.

## Quick start

```dart
import 'package:flutter_voice_intent/flutter_voice_intent.dart';

final classifier = await TinyIntentClassifier.loadFromAssets();

// On-device Xora (after step 3 above), or HF API, or none:
final xoraDir = await ModelDownloader().downloadXoraOnnx();
final xora = await XoraWhisperTranscriber.create(modelDir: xoraDir.path);

final assistant = VoiceAssistant(
  classifier: classifier,
  actions: MyDeviceActions(), // implement DeviceActions in your app
  voice: VoiceChoice(gender: VoiceGender.female, language: 'hi-IN'),
  whisper: xora, // or WhisperTranscriber(modelId: 'mohddanish305/xora-whisper-ai')
);

// Mic button (on-device speech recognition):
final exchange = await assistant.listenAndHandle();
// Recorded WAV audio through Xora:
final exchange2 = await assistant.handleAudio(wavBytes);
// Type box:
final exchange3 = await assistant.handleText('kal subah 6 baje alarm laga do');
// Document photo:
final text = await assistant.readDocumentAloud(imagePath);
// Any photo:
final desc = await assistant.describeImageAloud(imagePath);
// Speak any text, male/female Indian voice:
await assistant.speak('Namaste, main sun raha hun.');
```

## The fallback rule (important)

If the intent is `unknown` or confidence is below **0.70**, the assistant
does **not** run a device action — it asks the user to repeat, and your app
should send the text to a cloud fallback (Gemini/Groq). This is the same
rule as the training notebook and the Python demo.

## Limits (honest)

- **Calls:** the app cannot answer, reject or cut a real phone call.
  Call intents only get a voice reply (same limit as the web demo).
- **Male/female voice:** depends on the voices installed on the device.
  If the phone has no gendered hi-IN/en-IN voice, the package pitch-shifts
  the best Indian voice instead (female 1.2, male 0.8) and the example app
  says so in the UI.
- **Xora on-device:** needs the ONNX conversion first (step 3 above).
  Android + iOS only (sherpa-onnx). Until then use the HF API path or
  on-device speech recognition.
- **OCR:** clean printed Hindi/English reads well; handwriting, skew and
  low light will drop accuracy. The example app shows a "retake photo"
  hint when OCR returns very little text.
- **Image description:** BLIP captions in English, then translated to
  Hindi — the translation is literal and can lose nuance.

## Example app

See `example/` — mic button, type box, image upload (OCR + describe),
male/female voice toggle, Xora status line, and a history list with
intent tags.

## Checks (what was actually verified on 2026-11-28)

- **Tiny Intent v3 vocab:** rebuilt from `data/train_v3.csv` with the
  training notebook's exact algorithm — 608 words, 9,530 bytes, exactly
  the Drive `model_v3/` copy's size.
- **sherpa-onnx API:** verified against the pub.dev docs —
  `OfflineRecognizer`, `OfflineWhisperModelConfig(encoder, decoder,
  language, task)`, `OfflineModelConfig(whisper, tokens, modelType:
  'whisper', numThreads)`, `initBindings()`, `createStream()` /
  `acceptWaveform(samples:, sampleRate:)` / `decode()` /
  `getResult(stream).text`.
- **`flutter analyze` was run on 28 Nov 2026** (Flutter 3.50.1): 0 errors, 1 harmless info (example app's `material.dart` import is deprecated in favour of `material_ui`). `flutter pub publish --dry-run`: 0 warnings.
- The ONNX Runtime calls were verified against the real `onnxruntime`
  1.4.1 package source (downloaded from pub.dev): `OrtEnv.instance.init()`,
  `OrtSession.fromBuffer`, `OrtValueTensor.createTensorWithDataList`,
  `session.run(OrtRunOptions(), inputs)`, output `.value` as nested lists.
- The ML Kit enum spelling was verified the same way:
  `TextRecognitionScript.devanagiri` (not `devanagari`).
