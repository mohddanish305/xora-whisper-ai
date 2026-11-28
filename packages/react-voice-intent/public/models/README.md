# Model files for the React demo

## Already here (verified)

- `vocab.json` (6,958 bytes) — rebuilt from `data/train_v2.csv` with the
  training notebook's exact tokenizer; byte size exactly matches the Drive
  copy in `model_v2/`.
- `labels.json` (308 bytes) — id→intent map from `data/intents.json`;
  byte size exactly matches the Drive copy.

## Missing — copy it before running the demo

- `intent_model_int8.onnx` (1,120,978 bytes, 1.07 MB) — Google Drive:
  `MyDrive/voice_command_ai/model_v2/intent_model_int8.onnx`.
  Copy it into this folder. Without it, `TinyIntentClassifier.create()`
  fails with a 404 and the demo shows the missing-model message.
  Do NOT use `intent_model.onnx` (4 KB) on its own — without its
  `.onnx.data` sidecar it is unusable.
