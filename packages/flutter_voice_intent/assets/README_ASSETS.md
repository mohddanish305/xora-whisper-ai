# Model assets — what is here, what is missing

## Already in this folder (verified)

| File | Size | Verified how |
|---|---|---|
| `vocab.json` | 9,530 bytes | Rebuilt 2026-11-28 from `data/train_v3.csv` with the training notebook's exact tokenizer (`Counter.most_common`, regex Devanagari + `[a-z0-9]`, `<pad>`=0, `<unk>`=1). 608 unique words — matches the trained v3 vocab size. Byte size is **exactly** the Drive copy's size (9,530 bytes, verified in the Drive listing of `model_v3/`). |
| `labels.json` | 308 bytes | Taken from `data/intents.json` — the same id→intent map as `huggingface/model/config.json`. Byte size **exactly** matches the Drive copy (308 bytes). Unchanged from v2 (same 16 intents, same order). |

## Missing — copy it before publishing

| File | Size | Where to get it |
|---|---|---|
| `intent_model_int8.onnx` | 1,100,000 bytes approx (1.10 MB) | Google Drive: `MyDrive/voice_command_ai/model_v3/intent_model_int8.onnx` |

Steps:

1. Download `intent_model_int8.onnx` from Drive into this `assets/` folder.
2. Uncomment the `- assets/intent_model_int8.onnx` line in `pubspec.yaml`.
3. Sanity check: `ls -lh` should show ~1.10 MB, and the file must start
   with the ONNX magic bytes. Do NOT use `intent_model.onnx` (4 KB) on its
   own — without its `.onnx.data` sidecar it is unusable.
4. Before publishing, diff `vocab.json` / `labels.json` against the Drive
   copies. They were rebuilt/derived locally and verified by byte size,
   but the Drive files are the source of truth.

## NOT bundled (downloaded on first run — see `ModelDownloader`)

- Xora Whisper AI — 79.5 MB fp16, Kaggle Output
  `model_whisper_tiny/whisper-tiny-hindi-final/`. Upload to Hugging
  Face (`mohddanish305/xora-whisper-ai`) first, then
  `ModelDownloader.downloadXora()` fetches it.
- Xora sherpa-onnx export — `encoder.int8.onnx`, `decoder.int8.onnx`,
  `tokens.txt`. Produced by `training/convert_xora_to_onnx.ipynb`,
  uploaded to Hugging Face (`mohddanish305/xora-whisper-ai-onnx`),
  fetched by `ModelDownloader.downloadXoraOnnx()`.
- Xenova BLIP ONNX (quantised encoder + decoder) — ~100-200 MB, downloaded
  by `ModelDownloader.downloadBlipOnnx()` for future on-device captioning.
