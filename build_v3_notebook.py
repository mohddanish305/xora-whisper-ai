#!/usr/bin/env python3
"""Build training/train_tiny_intent_v3.ipynb from v2 notebook.
Changes vs v2:
- train file: data/train_v3.csv (2,629 rows = v2 2,316 + 313 noisy/weak-area additions)
- test.csv UNCHANGED (476 rows) for honest clean-text comparison; v2 was 95.4%
- NEW: noisy test evaluation on data/noisy_test_v3.csv (57 Whisper transcripts from 60-command test)
- NEW: Drive save cell to MyDrive/voice_command_ai/model_v3/ (10 files, same layout as model_v2/)
- Title updated to v3, decision rule: PASS if clean test >=95% AND noisy test improves vs v2
"""
import json

nb = json.load(open("training/train_tiny_intent.ipynb"))

def src(cell): return "".join(cell["source"])
def set_src(cell, text): cell["source"] = text.splitlines(True)

# Cell 0: title
set_src(nb["cells"][0], """# Train the Tiny Intent Model v3 — noisy Whisper transcripts + weak intents
**Goal:** 16 intents, clean test.csv >=95% (v2 was 95.4%) AND noisy Whisper transcripts much better than v2.
**Why v3:** 60-command Colab end-to-end test was 24/60 (40%). Whisper transcripts are noisy (alarm -> अलाम, band -> बैट, numbers as English words सिक्स/टेन/फाइव), date always predicted as time, reject/end/mute/hold all predicted as answer_call, open_app predicted answer_call.
**v3 data:** train_v3.csv = 2,629 rows (train_v2 2,316 + 313 new: noisy forms, date vs time, call verbs, alarm numbers, unknown, open_app). test.csv UNCHANGED (476 rows). Noisy test: data/noisy_test_v3.csv (57 Whisper transcripts).
**Files needed in Colab:** data/train_v3.csv, data/val.csv, data/test.csv, data/noisy_test_v3.csv, data/intents.json — upload the data/ folder, or mount Drive.
""")

# Cell 3: load train_v3.csv
c3 = nb["cells"][3]
s = src(c3).replace('pd.read_csv("data/train.csv")', 'pd.read_csv("data/train_v3.csv")')
s = s.replace('print(f"train={len(train)} val={len(val)} test={len(test)}")',
              'print(f"train={len(train)} val={len(val)} test={len(test)} (train is v3: 2,629 rows)")')
set_src(c3, s)

# Insert noisy-test cell after cell 8 (test evaluation). Find index of cell 8 by its first line.
idx8 = None
for i, c in enumerate(nb["cells"]):
    if src(c).startswith("# Step 7: Evaluate on TEST"):
        idx8 = i; break
assert idx8 is not None, "Step 7 cell not found"
noisy_cell = {
 "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
 "source": """# Step 7b: Evaluate on NOISY Whisper transcripts — the real end-to-end gap
# data/noisy_test_v3.csv: 57 Whisper transcripts from the 60-command Colab test.
# v2 model scored ~40% end-to-end on those; v3 should be much better here.
# Clean test.csv accuracy must NOT drop below 95% at the same time.
import pandas as pd
noisy = pd.read_csv("data/noisy_test_v3.csv")
print(f"noisy test: {len(noisy)} rows")
from sklearn.metrics import accuracy_score, classification_report
preds_noisy = [predict_onnx(t)[0] if 'predict_onnx' in dir() else None for t in noisy["text"]]
# predict_onnx is defined in Step 11 (ONNX cell) — if not yet run, use PyTorch predict() instead
if preds_noisy[0] is None:
    preds_noisy = [predict(t)[0] for t in noisy["text"]]
acc_noisy = accuracy_score(noisy["intent"].tolist(), preds_noisy)
print(f"NOISY TEST ACCURACY: {acc_noisy:.4f}  ({acc_noisy*100:.1f}%)")
print(classification_report(noisy["intent"].tolist(), preds_noisy, target_names=INTENTS, digits=3, zero_division=0))
for t, g, p in zip(noisy["text"], noisy["intent"], preds_noisy):
    mark = "OK  " if g == p else "MISS"
    print(f"{mark} gold={g:15s} pred={p:15s} | {t}")
""".splitlines(True)
}
# Note: predict_onnx is defined later; the cell handles fallback to predict(). Insert after idx8.
nb["cells"].insert(idx8+1, noisy_cell)

# Add Drive save cell at end
drive_cell = {
 "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
 "source": """# Step 12: Save v3 to Drive (so it survives runtime recycle — v1 was lost this way)
from google.colab import drive
drive.mount('/content/drive')
import shutil, os
dest = "/content/drive/MyDrive/voice_command_ai/model_v3"
os.makedirs(dest, exist_ok=True)
# Save all v3 files: model + vocab + labels + ONNX + data (same layout as model_v2/)
for f in ["model/tiny_intent.pt", "model/vocab.json", "model/labels.json",
          "model/intent_model.onnx", "model/intent_model.onnx.data", "model/intent_model_int8.onnx"]:
    if os.path.exists(f):
        shutil.copy(f, os.path.join(dest, os.path.basename(f)))
        print("copied", f)
for f in ["data/train_v3.csv", "data/train_v3_additions.csv", "data/val.csv", "data/test.csv",
          "data/noisy_test_v3.csv", "data/intents.json"]:
    if os.path.exists(f):
        shutil.copy(f, os.path.join(dest, os.path.basename(f)))
        print("copied", f)
print("Drive folder:", os.listdir(dest))
for f in sorted(os.listdir(dest)):
    print(f, os.path.getsize(os.path.join(dest, f)), "bytes")
print("v3 saved to Drive. Do NOT close the runtime before checking this list.")
""".splitlines(True)
}
nb["cells"].append(drive_cell)

with open("training/train_tiny_intent_v3.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/train_tiny_intent_v3.ipynb with {len(nb['cells'])} cells")
