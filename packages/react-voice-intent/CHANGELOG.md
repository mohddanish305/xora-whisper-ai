# Changelog

## 0.1.0 — 2026-11-26

- Initial release.
- Tiny Intent v2 classifier via `onnxruntime-web` (95.4% test accuracy),
  same tokenizer as training (32-token int64 input).
- `useVoiceIntent` hook: Web Speech API mic, intent + regex slots,
  device-actions interface, 0.70-confidence fallback rule.
- Whisper transcription via Hugging Face Inference (fine-tuned
  Whisper-small Hindi, WER 31.1%).
- Male/female Indian-accent speech via `speechSynthesis` (hi-IN / en-IN).
- `readDocument` (Tesseract.js OCR, hin+eng) and `describeImageHindi`
  (Xenova BLIP in-browser + Hindi translation).
- Vite example app: mic, type box, image upload, voice toggle, history.
