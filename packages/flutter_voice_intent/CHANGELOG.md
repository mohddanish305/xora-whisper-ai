# Changelog

## 0.2.4 — 2026-12-19

- **Formatting fix:** ran `dart format` on the package (7 files) after a
  pub.dev re-analysis flagged formatting issues in
  `document_reader.dart` / `image_describer.dart` and dropped the score
  to 150/160. No logic changes — this restores the full 160/160.

## 0.2.3 — 2026-12-12

- **Xora Whisper AI v6** — continued fine-tune from v5 (FLEURS Hindi
  2,120 + hi-asr-1k 800, 6 epochs, lr 5e-6). Full 418-sample WER
  **62.8%** (v5 was 68.1%, base whisper-tiny 261.7%); first-100 WER
  61.4%; avg latency 0.87 s. Model files (79.5 MB fp16) now live on
  GitHub and Kaggle (v6) as well as Hugging Face.
- **Xora v6 ONNX (int8, sherpa-onnx)** — new repo
  `mohddanish305/xora-whisper-ai-onnx`: encoder + decoder + tokens,
  **63.41 MB total** (decoder token embedding shrunk fp32→fp16).
  Verified: the shrunk decoder loads and transcribes the same as the
  original 89.62 MB decoder.
- End-to-end quick check (2026-12-09, 5 spoken Hindi commands, Xora v6
  + Tiny Intent v3): **4/5 (80%)** — alarm, timer, time, weather
  correct; "call kaat do" misheard as answer_call. (Full 60-command
  re-test still pending.)
- README: install snippet now `^0.2.3`; benchmark and end-to-end
  numbers updated to v6.

## 0.2.2 — 2026-12-05

- **pub.dev score fixes (140 → 160 points):** shortened the package
  description to 121 characters (was 323, over the 180-character limit),
  and fixed the doc-comment lint in `slot_extractor.dart` (angle
  brackets `<name>` → `[name]`).
- Homepage/repository already point at `mohddanish305/xora-whisper-ai`
  (the 0.2.1 fixes, which were retracted — this version restores them).
- README: install snippet now `^0.2.2`; step 4 corrected — the 6
  safetensors files are already live on Hugging Face, not "only on
  Kaggle Output".

## 0.2.1 — 2026-11-28

- Fixed the `WhisperTranscriber` example: the Hugging Face model id is
  `mohddanish305/xora-whisper-ai` (the published 0.2.0 README showed the
  wrong `danishappdev` username, a repo that does not exist).
- Fixed `homepage` / `repository` in pubspec.yaml: the GitHub repo is
  `mohddanish305/xora-whisper-ai` (renamed from `voice_command_ai`).
- Fixed the benchmark chart link in the README (real repo URL).
- Corrected the README note: `flutter analyze` was run on 28 Nov 2026
  with 0 errors.

## 0.2.0 — 2026-11-28

- **Xora Whisper AI** — the user's own fine-tuned Whisper-tiny Hindi
  (79.5 MB, WER 68.1% on the full 418-sample FLEURS test, 0.77 s
  latency). New `XoraWhisperTranscriber` runs it fully on-device via
  sherpa-onnx (`encoder.int8.onnx` + `decoder.int8.onnx` +
  `tokens.txt`); new `ModelDownloader.downloadXora()` /
  `downloadXoraOnnx()` fetch the model files on first run.
- **Tiny Intent v3** (96.2% test accuracy, beats v2's 95.4%):
  `vocab.json` rebuilt from `train_v3.csv` (608 words, 9,530 bytes);
  ONNX now comes from Drive `model_v3/`.
- `WhisperTranscriber` now points at the Xora Hugging Face repo
  (`mohddanish305/xora-whisper-ai`) once uploaded; the 926 MB
  Whisper-small path is removed (it never fit the 100 MB limit).
- Conversion notebook `training/convert_xora_to_onnx.ipynb` produces
  the sherpa-onnx files from the fine-tuned safetensors model.

## 0.1.0 — 2026-11-26

- Initial release.
- Tiny Intent v2 classifier (ONNX int8, 95.4% test accuracy) with the
  exact training tokenizer (32-token int64 input).
- Whisper transcription via Hugging Face Inference (fine-tuned
  Whisper-small Hindi, WER 31.1%) + on-device speech fallback.
- VoiceAssistant with 16 intents, regex slots, device-actions interface,
  and the 0.70-confidence fallback rule.
- Male/female Indian-accent TTS via `flutter_tts` (hi-IN / en-IN).
- DocumentReader (ML Kit OCR, Devanagari + Latin) and ImageDescriber
  (BLIP caption → Hindi).
- Example app: mic, type box, image upload, voice toggle, history.
