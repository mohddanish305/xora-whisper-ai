#!/usr/bin/env python3
"""Build train_tiny_intent.ipynb for Google Colab"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells = []

cells.append(md("""# Train the Tiny Intent Model — 1 to 5M params
**Goal:** 16 intents, 95%+ accuracy on test.csv, model 2-5 MB after int8.

**Plan: Start Tiny, Grow Only If Needed**
- Tiny CNN (this notebook) → if ≥95% and `unknown` doesn't fire wrong actions → STOP, ship it.
- If <95% → go to MiniLM (20-30M, 15-30 MB).
- DistilBERT multilingual = ~135 MB after int8 → **SKIP**, pub.dev limit is 100 MB.

**Files needed in Colab:** `data/train.csv`, `data/val.csv`, `data/test.csv` — upload the `data/` folder from this repo, or mount Drive.
"""))

cells.append(code("""# Step 1: Colab Setup — T4 GPU (Runtime > Change runtime type > T4 GPU)
# Tiny model also trains fine on CPU, ~5 min on GPU.
!pip install -q torch scikit-learn pandas onnx onnxruntime onnxscript
!mkdir -p data model
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
"""))

cells.append(code("""# Optional: mount Drive so files survive a closed session
# If you uploaded data/ manually, skip this cell.
# from google.colab import drive
# drive.mount('/content/drive')
# # then: !cp -r /content/drive/MyDrive/voice_command_ai/data ./data
import os
print(os.listdir("data"))
"""))

cells.append(code("""# Step 2: Load dataset
import pandas as pd, json
train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/val.csv")
test = pd.read_csv("data/test.csv")
print(f"train={len(train)} val={len(val)} test={len(test)}")
print(train['intent'].value_counts())
print(test['intent'].value_counts())
print(train.head())
with open("data/intents.json") as f:
    meta = json.load(f)
INTENTS = meta["intents"]
print("intents:", INTENTS)
"""))

cells.append(code("""# Step 3: Tokenizer — simple word-level vocab (no HuggingFace download needed)
# This is why Tiny is fast: no 500MB tokenizer, just words seen in training.
from collections import Counter
import re

MAX_LEN = 32
def tokenize(text):
    text = str(text).lower()
    # keep Devanagari + latin + digits, split on whitespace/punct
    return re.findall(r"[\\u0900-\\u097f]+|[a-z0-9]+", text)

counter = Counter()
for t in train["text"]:
    counter.update(tokenize(t))
print("unique words:", len(counter))
print(counter.most_common(20))

vocab = {"<pad>": 0, "<unk>": 1}
for w, c in counter.most_common(2000):
    if c >= 1:
        vocab[w] = len(vocab)
print("vocab size:", len(vocab))
label2id = {l:i for i,l in enumerate(INTENTS)}
id2label = {i:l for l,i in label2id.items()}

def encode(text):
    ids = [vocab.get(w, 1) for w in tokenize(text)][:MAX_LEN]
    ids += [0] * (MAX_LEN - len(ids))
    return ids
"""))

cells.append(code("""# Step 4: PyTorch Dataset + DataLoader
import torch
from torch.utils.data import Dataset, DataLoader

class IntentDataset(Dataset):
    def __init__(self, df):
        self.x = [encode(t) for t in df["text"]]
        self.y = [label2id[i] for i in df["intent"]]
    def __len__(self): return len(self.x)
    def __getitem__(self, idx):
        return torch.tensor(self.x[idx], dtype=torch.long), torch.tensor(self.y[idx], dtype=torch.long)

train_ds, val_ds, test_ds = IntentDataset(train), IntentDataset(val), IntentDataset(test)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=64)
test_dl = DataLoader(test_ds, batch_size=64)
print("batches:", len(train_dl))
"""))

cells.append(code("""# Step 5: Tiny CNN model — ~1.2M params, 2-5 MB after int8
import torch.nn as nn
import torch.nn.functional as F

class TinyCNN(nn.Module):
    def __init__(self, vocab_size, n_labels, emb_dim=256, num_filters=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, num_filters, k) for k in [3, 4, 5]
        ])
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(num_filters * 3, 256)
        self.fc2 = nn.Linear(256, n_labels)
    def forward(self, x):
        # x: [B, L] -> emb: [B, L, D] -> [B, D, L]
        e = self.emb(x).transpose(1, 2)
        outs = []
        for conv in self.convs:
            c = F.relu(conv(e))              # [B, F, L-k+1]
            p = F.max_pool1d(c, c.size(2)).squeeze(2)  # [B, F]
            outs.append(p)
        h = torch.cat(outs, dim=1)
        h = self.dropout(F.relu(self.fc1(h)))
        return self.fc2(h)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyCNN(len(vocab), len(INTENTS)).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"params: {n_params:,}  ({n_params/1e6:.2f}M)  device: {device}")
assert 500_000 < n_params < 5_000_000, "should be in Tiny range"
"""))

cells.append(code("""# Step 6: Train — ~5 min on T4, 20 epochs
import torch.optim as optim
from sklearn.metrics import accuracy_score

opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()
EPOCHS = 20

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    # val accuracy
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            p = model(xb.to(device)).argmax(1).cpu().tolist()
            preds += p; gold += yb.tolist()
    acc = accuracy_score(gold, preds)
    print(f"epoch {epoch+1:02d}/{EPOCHS}  loss={total_loss/len(train_dl):.4f}  val_acc={acc:.4f}")
"""))

cells.append(code("""# Step 7: Evaluate on TEST — this is the real score
# NOTE: test.csv has 230 handwritten sentences that NEVER appear in train.
# So this score is honest, not inflated by templates.
from sklearn.metrics import classification_report, confusion_matrix

model.eval()
preds, gold = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        p = model(xb.to(device)).argmax(1).cpu().tolist()
        preds += p; gold += yb.tolist()
acc = accuracy_score(gold, preds)
print(f"TEST ACCURACY: {acc:.4f}  ({acc*100:.1f}%)")
print(classification_report(gold, preds, target_names=INTENTS, digits=3))
print("confusion (rows=true, cols=pred):")
print(confusion_matrix(gold, preds))

# Decision rule from the guide
if acc >= 0.95:
    print("✅ PASS — >=95%. STOP HERE. Ship Tiny CNN. Do NOT go to MiniLM/DistilBERT.")
else:
    print("❌ BELOW 95% — check the confused intents above, add 20-30 real sentences for those intents, retrain. Only then try MiniLM.")
"""))

cells.append(code("""# Step 8: Check unknown safety — unknown must NOT fire an action
# Quick manual check
def predict(text):
    model.eval()
    with torch.no_grad():
        x = torch.tensor([encode(text)], dtype=torch.long).to(device)
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]
        i = int(prob.argmax())
        return id2label[i], float(prob[i])

for s in ["kal subah 6 baje alarm laga do", "set a timer for 10 minutes",
          "call utha lo yaar", "mujhe ek joke sunao", "who won the match",
          "Rahul ko call lagao", "WhatsApp kholo", "mausam kaisa hai"]:
    intent, conf = predict(s)
    print(f"{conf:.2f}  {intent:15s}  | {s}")
    if intent == "unknown" or conf < 0.7:
        print("   -> fallback to Gemini/Groq cloud (do NOT run a device action)")
"""))

cells.append(code("""# Step 9: Save model + vocab + labels
import json, os
os.makedirs("model", exist_ok=True)
torch.save(model.state_dict(), "model/tiny_intent.pt")
with open("model/vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)
with open("model/labels.json", "w", encoding="utf-8") as f:
    json.dump(id2label, f, ensure_ascii=False)
print("saved: model/tiny_intent.pt, vocab.json, labels.json")
"""))

cells.append(code("""# Step 10: Export to ONNX + quantize to int8
model.eval()
dummy = torch.randint(0, len(vocab), (1, MAX_LEN), dtype=torch.long).to(device)
# ONNX needs CPU model for export in Colab (simplest)
model_cpu = TinyCNN(len(vocab), len(INTENTS))
model_cpu.load_state_dict(torch.load("model/tiny_intent.pt", map_location="cpu"))
model_cpu.eval()
torch.onnx.export(model_cpu, torch.randint(0, len(vocab), (1, MAX_LEN)),
                  "model/intent_model.onnx",
                  input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=14)
print("exported model/intent_model.onnx")

from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(model_input="model/intent_model.onnx",
                 model_output="model/intent_model_int8.onnx",
                 weight_type=QuantType.QInt8)
import os
for p in ["model/intent_model.onnx", "model/intent_model_int8.onnx"]:
    print(p, f"{os.path.getsize(p)/1024/1024:.2f} MB")
print("pub.dev limit is 100 MB — int8 file must be well under it (target 2-5 MB).")
"""))

cells.append(code("""# Step 11: Test the ONNX model in Python — must match PyTorch predictions
import onnxruntime as ort, numpy as np
sess = ort.InferenceSession("model/intent_model_int8.onnx", providers=["CPUExecutionProvider"])
def predict_onnx(text):
    x = np.array([encode(text)], dtype=np.int64)
    logits = sess.run(None, {"input": x})[0][0]
    probs = np.exp(logits) / np.exp(logits).sum()
    i = int(probs.argmax())
    return id2label[i], float(probs[i])

for s in ["kal subah 6 baje alarm laga do", "call utha lo yaar", "mujhe ek joke sunao", "10 minute ka timer lagao"]:
    print(predict_onnx(s), "|", s)

# Full test accuracy with ONNX
preds = [predict_onnx(t)[0] for t in test["text"]]
acc_onnx = accuracy_score(test["intent"].tolist(), preds)
print(f"ONNX TEST ACCURACY: {acc_onnx:.4f}")
print("If ONNX accuracy ~= PyTorch accuracy, export is correct. Copy these 3 files to your packages:")
print("  model/intent_model_int8.onnx  -> rename to intent_model.onnx")
print("  model/vocab.json  (use as tokenizer.json in Flutter/React)")
print("  model/labels.json")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/train_tiny_intent.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/train_tiny_intent.ipynb with {len(cells)} cells")
