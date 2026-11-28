# Hugging Face pe upload kaise karein — UPLOAD_STEPS.md

Two repos banao: ek Model repo, ek Dataset repo. Dono public,
dono free.

## Pehle: model files ready karo

`huggingface/model/` folder me ye 3 files honi chahiye
(see `COPY_MODEL_FILES_HERE.txt`):
- `intent_model_int8.onnx` (1.03 MB)
- `vocab.json`
- `labels.json`

`README.md` (model card) aur `config.json` pehle se is folder me hain.
Upload karne se pehle, `README.md` me `GITHUB_REPO_URL_HERE` ki
jagah apne GitHub repo ka asli link daal do.

Dataset ke liye: `huggingface/dataset/` me `README.md` (dataset card)
hai. Uske saath `train.csv`, `val.csv`, `test.csv`, `full.csv`
upload karne hain — ye files `data/` folder me hain, unhe yahan
copy karo (ya upload karte time `data/` se select karo).

## Option A — Website se upload (sabse easy)

### Model repo

1. huggingface.co pe jao, login karo.
2. Top right profile > `New Model`.
3. Model name: `tiny-intent-onnx`
   (agar ye naam liya hua ho, to apna username + `-v1` jod do,
   jaise `tiny-intent-onnx-v1`).
4. License: MIT. Visibility: Public.
5. `Create model` dabao.
6. `Files and versions` tab > `Add file` > `Upload files`.
7. Upload karo: `README.md`, `config.json`,
   `intent_model_int8.onnx`, `vocab.json`, `labels.json`.
8. Commit message likho, jaise `v1: Tiny CNN, test 88.4%`, aur
   `Commit changes` dabao.
9. Model ka URL copy karo — ye `HF_MODEL_URL_HERE` ki jagah
   GitHub README me daalna hai.

### Dataset repo

1. Profile > `New Dataset`.
2. Dataset name: `voice-command-intents-hindi-hinglish-english`
3. License: MIT. Visibility: Public.
4. `Create dataset` dabao.
5. `Files and versions` > `Add file` > `Upload files`.
6. Upload karo: `README.md`, `train.csv`, `val.csv`,
   `test.csv`, `full.csv`.
7. Commit karo.

## Option B — huggingface_hub CLI se (fast, baar-baar ke liye)

```bash
pip install huggingface_hub
huggingface-cli login
# Token maangega — Hugging Face site pe Settings > Access Tokens
# se ek token banao (write permission wala), wahan paste karo.

# Model upload
huggingface-cli upload <tumhara-username>/tiny-intent-onnx \
  huggingface/model/ .

# Dataset upload
huggingface-cli upload <tumhara-username>/voice-command-intents-hindi-hinglish-english \
  huggingface/dataset/ train.csv val.csv test.csv full.csv \
  --repo-type dataset
```

`<tumhara-username>` ki jagah apna Hugging Face username likho.
CLI se upload karne se pehle dataset CSVs ko
`huggingface/dataset/` me copy kar lena.

## Baad me update kaise karein (v2 model)

Jab v2 model train ho jaye:
1. Nayi `intent_model_int8.onnx`, `vocab.json`, `labels.json`
   se purani files replace karo.
2. `README.md` aur `config.json` me accuracy update karo
   (v1: 88.4% — v2 ka number likhna, guess mat karna).
3. Dobara upload karo, commit message me `v2` likho.
