# Hugging Face pe upload kaise karein — UPLOAD_STEPS.md

Three repos: **2 model repos + 1 dataset repo**. Sab public, sab free.

## Repos (username: `mohddanish305` — asli username se replace karo)

| Repo | Folder (is project mein) | Status |
| --- | --- | --- |
| `mohddanish305/xora-whisper-ai` | `huggingface/model/` | ⏳ Model files abhi Kaggle Output mein hain — pehle Drive mein lao |
| `mohddanish305/tiny-intent-v3-onnx` | `huggingface/tiny-intent/` | ⏳ `intent_model_int8.onnx` abhi Drive (`model_v3/`) mein hai |
| `mohddanish305/voice-command-intents-hindi-hinglish-english` | `huggingface/dataset/` | ✅ Ready — CSVs + card yahin hain |

## Pehle: token banao

1. huggingface.co pe login karo → Settings → Access Tokens → `New token`.
2. Type: **Write**. Naam: `voice-command-ai-upload`.
3. Token copy karo — ye `huggingface-cli login` mein paste hoga (ya `HF_TOKEN` env var).

## Upload — CLI se (fast)

```bash
pip install huggingface_hub
huggingface-cli login
# Token paste karo (write permission wala).

# Dataset (ready — abhi kar sakte ho)
huggingface-cli upload mohddanish305/voice-command-intents-hindi-hinglish-english \
  huggingface/dataset/ . --repo-type dataset

# Tiny Intent v3 (jab intent_model_int8.onnx Drive se aa jaye,
# use huggingface/tiny-intent/ mein copy karo, phir:)
huggingface-cli upload mohddanish305/tiny-intent-v3-onnx \
  huggingface/tiny-intent/ .

# Xora Whisper AI (jab 7 safetensors files Kaggle se aa jayein,
# use huggingface/model/ mein copy karo, phir:)
huggingface-cli upload mohddanish305/xora-whisper-ai \
  huggingface/model/ .
```

Repo pehli baar upload karte time HF use khud bana leta hai (public, MIT license — card ke frontmatter se).

## Upload — Website se (agar CLI na chale)

1. huggingface.co → profile → `New Model` / `New Dataset`.
2. Naam upar wali table se lo. License: MIT. Visibility: Public.
3. `Files and versions` tab → `Add file` → `Upload files` → folder ki files upload karo.
4. Commit message, jaise `v0.2.0: Xora Whisper AI + Tiny Intent v3`.

## Files kahan se aayengi

- **Tiny Intent ONNX** (`intent_model_int8.onnx`, 1.10 MB): Google Drive `MyDrive/voice_command_ai/model_v3/` — Drive yahan connected nahi hai, isliye file ko Drive se download karke `huggingface/tiny-intent/` mein rakhna hai.
- **Xora safetensors** (7 files, 79.5 MB): Kaggle notebook Version 5 Output (`model_whisper_tiny/whisper-tiny-hindi-final/`) — wahan se download karke `huggingface/model/` mein rakhna hai. `config.json` bhi usi folder se aayega (yahan ka purana TinyCNN `config.json` hata diya gaya hai).
- **Benchmark chart**: `docs/benchmark_xora_whisper.png` — `huggingface/model/` mein copy ho chuka hai.

## Baad me update kaise karein

- Nayi files se purani replace karo, README mein numbers update karo (guess mat karo — measured numbers likho), dobara upload karo, commit message mein version likho.
