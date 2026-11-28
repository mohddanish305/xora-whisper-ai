# Packages — the combined Tiny Intent Model

One model, two packages. Both implement the same pipeline the user
approved on 2026-11-26: **listen → understand → act → speak**, plus
**read a document aloud** and **describe a picture aloud**.

```
audio (mic / WAV)
  -> Xora Whisper AI, fine-tuned Whisper-tiny Hindi (79.5 MB) [listening]
  -> Tiny Intent v3 CNN (ONNX int8)              [understanding]
  -> slots (regex) -> device action              [acting]
  -> flutter_tts / speechSynthesis, hi-IN/en-IN, male/female [speaking]

image -> ML Kit / Tesseract.js OCR -> text -> TTS   [read aloud]
image -> BLIP caption -> Hindi -> TTS               [describe aloud]
```

## Verified numbers (measured, do not change without re-measuring)

| Part | Model | Result |
|---|---|---|
| Understanding | Tiny Intent v3 CNN, 1.14M params, ONNX int8 1.10 MB | **96.2% test accuracy** (476 rows, unchanged test set — beats v2's 95.4%) |
| Listening | Xora Whisper AI — fine-tuned Whisper-tiny, full 418-sample FLEURS hi_in test (Kaggle benchmark, 2026-11-28) | **WER 68.1%** vs base whisper-tiny **261.7%** (193.5-point improvement); avg latency **0.77 s**; total size **79.5 MB** (under 100 MB) |
| Listening (old) | Whisper-small fine-tuned on FLEURS Hindi (3 epochs) | **WER 31.1%** vs base Whisper-small **77.6%** — but 926 MB, does not fit the 100 MB limit |
| End-to-end | Whisper-small → Tiny Intent v2, 60 spoken Hindi commands | **24/60 (40%)** — correct: weather/time/timer/apps/calls. Wrong: alarms with English numbers, dates heard as time, end/mute/hold calls heard as answer. The re-test with Xora + Tiny Intent v3 is still pending. |
| OCR | Tesseract 5.3.4 `hin+eng`, clean Hindi+English test image | 3 of 4 lines exact ("123" read as "23") |
| Caption | BLIP `Salesforce/blip-image-captioning-base`, dog photo | "a dog sitting in a field of flowers" → Hindi "एक कुत्ता फूल के मैदान में बैठा है" |

## Packages

| Package | Stack | Entry point |
|---|---|---|
| `flutter_voice_intent/` | Flutter/Dart, `onnxruntime` 1.4.1, `sherpa_onnx` 2.0.2 | `lib/flutter_voice_intent.dart` — `VoiceAssistant`, `TinyIntentClassifier`, `XoraWhisperTranscriber`, `WhisperTranscriber`, `DocumentReader`, `ImageDescriber`, `VoiceChoice` |
| `react-voice-intent/` | React + TypeScript, `onnxruntime-web` 1.31.1 | `src/index.ts` — `useVoiceIntent`, `TinyIntentClassifier`, `transcribeWithWhisper`, `readDocument`, `describeImageHindi` |

Each package has its own README (setup, limits) and a working example
app (mic button, type box, image upload, male/female voice toggle,
history list with intent tags).

## What is bundled vs downloaded

| File | Size | Bundled? | Where |
|---|---|---|---|
| Tiny Intent `vocab.json` | 9,530 bytes (v3, 608 words) | ✅ bundled in the Flutter package | Rebuilt 2026-11-28 from `data/train_v3.csv` with the notebook's exact algorithm; byte size exactly matches the Drive `model_v3/` copy. React package still ships the v2 vocab (476 words) — update it with the v3 ONNX together. |
| Tiny Intent `labels.json` | 308 bytes | ✅ bundled in both packages | From `data/intents.json`; byte size exactly matches the Drive copy |
| Tiny Intent `intent_model_int8.onnx` | ~1,100,000 bytes (1.10 MB, v3) | ❌ **copy it yourself** | Drive `MyDrive/voice_command_ai/model_v3/` → Flutter `assets/` / React `public/models/` (see each package's assets README) |
| Xora Whisper AI | 79.5 MB fp16 (7 files) | ❌ download on first run | Kaggle Output `model_whisper_tiny/whisper-tiny-hindi-final/` → upload to Hugging Face (`mohddanish305/xora-whisper-ai`), then `ModelDownloader.downloadXora()` fetches it. Fallback: base `openai/whisper-small` via HF API |
| Xora sherpa-onnx export | `encoder.int8.onnx` + `decoder.int8.onnx` + `tokens.txt` | ❌ download on first run | Produced by `training/convert_xora_to_onnx.ipynb` → upload to Hugging Face (`mohddanish305/xora-whisper-ai-onnx`), then `ModelDownloader.downloadXoraOnnx()` fetches it for `XoraWhisperTranscriber` |
| BLIP captioning | ~945 MB fp32 (Python) / ~100-200 MB int8 (Xenova ONNX) | ❌ API or download on first run | Flutter: HF Inference API today; Xenova ONNX cached by `ModelDownloader` for future on-device use. React: Xenova BLIP runs in-browser via `@xenova/transformers` (download on first use) |
| OCR | ~15 MB language data | ❌ on-device engine / CDN | Flutter: Google ML Kit (on-device). React: Tesseract.js (downloads `hin+eng` data on first use) |
| TTS voices | device voices | ❌ device-provided | `flutter_tts` / `speechSynthesis`, hi-IN / en-IN, male/female choice (pitch fallback when the device has no gendered voice) |

## What still needs the user

1. **Copy `intent_model_int8.onnx` (v3) from Drive** into both packages
   (Flutter `assets/`, React `public/models/`) and uncomment it in
   `pubspec.yaml`. The packages refuse to run the classifier without it
   and say exactly what to copy. Diff `vocab.json` / `labels.json`
   against the Drive copies before publishing — they were rebuilt
   locally and verified by byte size, but Drive is the source of truth.
   (React's `vocab.json` still needs the v3 update — do it together
   with its ONNX copy.)
2. **Upload Xora Whisper AI to Hugging Face**
   (`mohddanish305/xora-whisper-ai` — the 7 safetensors files, currently
   only in the Kaggle Version 5 Output) and run the conversion notebook
   `training/convert_xora_to_onnx.ipynb`, then upload its 3 ONNX files
   to `mohddanish305/xora-whisper-ai-onnx`. Until then both packages use
   on-device speech recognition (Flutter `speech_to_text`, React Web
   Speech API) as the listening fallback — it works today with no
   download. The old 926 MB Whisper-small model is retired (it never
   fit the 100 MB limit).
3. **Run the remaining checks:** React is fully verified — `tsc
   --noEmit` passes with zero errors (package + example), `npm run
   build` emits `dist/`, and the Vite example builds in ~6s. For
   Flutter, the SDK is being installed on the build machine now — run
   `flutter analyze` + `flutter test` + `flutter pub publish --dry-run`
   before publishing. The Dart ONNX Runtime calls were verified against
   the real `onnxruntime` 1.4.1 package source, the sherpa-onnx API
   against the pub.dev docs, and the ML Kit enum spelling
   (`devanagiri`) was verified the same way.
4. **Next model round (optional, not blocking):** the end-to-end 24/60
   shows the remaining weakness is call verbs (answer vs end) and
   English-spoken numbers in alarms — the 60-command re-test with Xora
   + Tiny Intent v3 is the real check for that.

## Limits (both packages)

- No real call control: call intents only get a voice reply.
- Male/female voice depends on the voices installed on the device /
  browser; pitch fallback is used otherwise (and the UI says so).
- Whisper needs internet (HF Inference API) unless self-hosted.
- OCR: clean print reads well; handwriting/skew/low light drops accuracy.
- BLIP captions in English first, then translated to Hindi — the
  translation is literal and can lose nuance.
