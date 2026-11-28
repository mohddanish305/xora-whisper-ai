#!/usr/bin/env python3
"""Build test_combined_package.ipynb for Google Colab.
Test the combined Tiny Intent Model HERE on Colab (user request):
- Part A: End-to-end voice commands — gTTS Hindi audio -> fine-tuned Whisper (Drive) -> Tiny Intent v2 ONNX (Drive). 30 commands, with extra weak-area commands: alarm numbers in Hindi words, date vs time, call reject/end/mute/hold.
- Part B: OCR — render a Hindi+English text image with PIL, Tesseract hin+eng OCR, report exact text.
- Part C: Image describe — download one real photo (Pexels dog in park, same as image_reader test), BLIP caption + Hindi translation, report exact caption.
Save results to Drive MyDrive/voice_command_ai/package_test_results.json
"""
import json

def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(True)}
def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src.splitlines(True)}

cells=[]
cells.append(md("""# Test Combined Package HERE on Colab
User wants to test the combined Tiny Intent Model here on Colab (not on their PC/phone).
- **Part A — Voice commands:** gTTS Hindi audio -> fine-tuned Whisper (Drive `model_whisper_finetuned/whisper-small-hindi-final`) -> Tiny Intent v2 ONNX (Drive `model_v2/intent_model_int8.onnx`). 30 commands, extra focus on the weak areas from last time: alarm numbers in Hindi words, date vs time, call reject/end/mute/hold.
- **Part B — OCR:** PIL se Hindi+English text image banao, Tesseract `hin+eng` se padho, exact text report karo.
- **Part C — Image describe:** Ek real photo (Pexels dog in park) download karo, BLIP caption + Hindi translation, exact caption report karo.
- **Save:** Results `package_test_results.json` ko Drive `MyDrive/voice_command_ai/` me save karo.
- Last time end-to-end was 15/30 (50%). Is baar dekhna hai kitna sudhra.
"""))

cells.append(code("""# Step 1: Install + GPU check
!pip install -q transformers torch torchaudio jiwer librosa soundfile onnxruntime numpy pandas gtts pillow requests
!apt-get update -qq && apt-get install -y -qq tesseract-ocr tesseract-ocr-hin > /dev/null 2>&1
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
print("tesseract check:")
!tesseract --version | head -2
"""))

cells.append(code("""# Step 2: Mount Drive + check models exist
from google.colab import drive
drive.mount('/content/drive')
import os
whisper_path = "/content/drive/MyDrive/voice_command_ai/model_whisper_finetuned/whisper-small-hindi-final"
intent_path = "/content/drive/MyDrive/voice_command_ai/model_v2/intent_model_int8.onnx"
print("Whisper fine-tuned exists:", os.path.exists(whisper_path), os.listdir(whisper_path) if os.path.exists(whisper_path) else "")
print("Tiny Intent ONNX exists:", os.path.exists(intent_path))
print("vocab exists:", os.path.exists("/content/drive/MyDrive/voice_command_ai/model_v2/vocab.json"))
print("labels exists:", os.path.exists("/content/drive/MyDrive/voice_command_ai/model_v2/labels.json"))
"""))

cells.append(code("""# Step 3: Load fine-tuned Whisper + Tiny Intent v2 ONNX
from transformers import pipeline
import json, numpy as np, onnxruntime as ort
device = 0 if torch.cuda.is_available() else -1
print("Loading fine-tuned Whisper from Drive...")
asr = pipeline("automatic-speech-recognition", model=whisper_path, device=device)
print("Whisper loaded.")
base = "/content/drive/MyDrive/voice_command_ai/model_v2"
sess = ort.InferenceSession(os.path.join(base, "intent_model_int8.onnx"), providers=["CPUExecutionProvider"])
labels = json.load(open(os.path.join(base, "labels.json")))
vocab = json.load(open(os.path.join(base, "vocab.json")))
print("Tiny Intent loaded — labels:", labels)
print("vocab size:", len(vocab))
def predict_intent(text):
    toks = [vocab.get(w, vocab.get("<unk>", 1)) for w in text.lower().split()]
    x = np.array([(toks + [0]*32)[:32]], dtype=np.int64)  # fixed 32-token input, pad with 0
    inp = sess.get_inputs()[0].name
    out = sess.run(None, {inp: x})[0]
    return labels[int(np.argmax(out, axis=-1)[0])]
print("sanity:", predict_intent("kal subah 6 baje alarm laga do"))
"""))

cells.append(code("""# Step 4: Part A — End-to-end voice test (30 commands, weak areas included)
from gtts import gTTS
import io, librosa
COMMANDS = [
 ("kal subah 6 baje alarm laga do", "set_alarm"),
 ("kal subah chhe baje alarm laga do", "set_alarm"),
 ("subah paanch baje alarm laga do", "set_alarm"),
 ("alarm band kar do", "cancel_alarm"),
 ("10 minute ka timer lagao", "set_timer"),
 ("5 minute ka timer lagao", "set_timer"),
 ("stopwatch chalu karo", "start_stopwatch"),
 ("stopwatch band karo", "stop_stopwatch"),
 ("abhi kitne baje hain", "get_time"),
 ("aaj kya date hai", "get_date"),
 ("kal ki date kya hai", "get_date"),
 ("aaj ka din kaun sa hai", "get_date"),
 ("mumbai me mausam kaisa hai", "get_weather"),
 ("delhi me mausam kaisa hai", "get_weather"),
 ("youtube khol do", "open_app"),
 ("whatsapp khol do", "open_app"),
 ("rahul ko call lagao", "make_call"),
 ("call utha lo", "answer_call"),
 ("call attend karo", "answer_call"),
 ("call kaat do", "reject_call"),
 ("call reject kar do", "reject_call"),
 ("call end karo", "end_call"),
 ("phone kaat do", "end_call"),
 ("call mute kar do", "mute_call"),
 ("call hold par rakho", "hold_call"),
 ("mujhe ek joke sunao", "unknown"),
 ("kal subah 7 baje alarm laga do", "set_alarm"),
 ("aaj ka mausam batao", "get_weather"),
 ("instagram khol do", "open_app"),
 ("abhi time kya hai", "get_time"),
]
correct = 0
rows = []
for text, gold in COMMANDS:
    try:
        tts = gTTS(text=text, lang="hi")
        buf = io.BytesIO(); tts.write_to_fp(buf); buf.seek(0)
        y, sr = librosa.load(buf, sr=16000, mono=True)
        hyp = asr({"array": y, "sampling_rate": 16000})["text"].strip()
        pred = predict_intent(hyp)
        ok = (pred == gold)
        correct += int(ok)
        rows.append({"command": text, "gold": gold, "transcript": hyp, "pred": pred, "correct": ok})
        print(f"{'OK  ' if ok else 'MISS'} gold={gold:12s} pred={pred:12s} | transcript='{hyp}' | cmd='{text}'")
    except Exception as ex:
        print("ERROR", text, ex)
        rows.append({"command": text, "gold": gold, "transcript": "", "pred": "", "correct": False})
print(f"\\nPART A — End-to-end: {correct}/{len(COMMANDS)} = {correct/len(COMMANDS)*100:.1f}% (last time 15/30 = 50.0%)")
"""))

cells.append(code("""# Step 5: Part B — OCR test (Hindi+English text image)
from PIL import Image, ImageDraw, ImageFont
import pytesseract, os
# Hindi font dhoondo (Noto Sans Devanagari agar ho, warna default)
import subprocess
fonts = subprocess.run(["fc-list", ":lang=hi", "file"], capture_output=True, text=True).stdout.strip().split("\\n")
print("Hindi fonts found:", fonts[:3])
# Text image banao
img = Image.new("RGB", (900, 300), "white")
d = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype(fonts[0].split(":")[0], 36) if fonts and fonts[0] else ImageFont.load_default()
except Exception as e:
    print("font load:", e); font = ImageFont.load_default()
lines = ["नमस्ते, मेरा नाम दानिश है", "Hello, my name is Danish", "कल सुबह 6 बजे अलार्म लगा दो", "Voice Assistant Test 123"]
y = 20
for line in lines:
    d.text((20, y), line, fill="black", font=font); y += 65
img.save("test_ocr.png")
print("saved test_ocr.png")
ocr_text = pytesseract.image_to_string(Image.open("test_ocr.png"), lang="hin+eng")
print("OCR OUTPUT:")
print(ocr_text)
print("EXPECTED:")
print("\\n".join(lines))
"""))

cells.append(code("""# Step 6: Part C — Image describe test (real photo + BLIP + Hindi)
import requests
url = "https://images.pexels.com/photos/1108099/pexels-photo-1108099.jpeg?auto=compress&cs=tinysrgb&w=800"
print("Downloading test photo...")
r = requests.get(url, timeout=60)
open("test_dog.jpg","wb").write(r.content)
print("downloaded", len(r.content), "bytes")
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
print("Loading BLIP (Salesforce/blip-image-captioning-base)...")
proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
img = Image.open("test_dog.jpg").convert("RGB")
inputs = proc(img, return_tensors="pt")
out = blip.generate(**inputs, max_length=30)
caption_en = proc.decode(out[0], skip_special_tokens=True)
print("CAPTION (English):", caption_en)
# Hindi translation (MarianMT)
try:
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
    mt = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
    batch = tok([caption_en], return_tensors="pt", padding=True)
    gen = mt.generate(**batch)
    caption_hi = tok.batch_decode(gen, skip_special_tokens=True)[0]
    print("CAPTION (Hindi):", caption_hi)
except Exception as e:
    print("Hindi translation failed:", e)
    caption_hi = ""
"""))

cells.append(code("""# Step 7: Save results to Drive
import json, os
results = {
  "part_a_end_to_end": {"total": len(rows), "correct": correct, "accuracy": correct/len(rows) if rows else 0, "rows": rows, "last_time": "15/30 = 50.0%"},
  "part_b_ocr": {"expected": lines if 'lines' in globals() else [], "output": ocr_text if 'ocr_text' in globals() else ""},
  "part_c_caption_en": caption_en if 'caption_en' in globals() else "",
  "part_c_caption_hi": caption_hi if 'caption_hi' in globals() else "",
}
with open("package_test_results.json","w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
os.makedirs("/content/drive/MyDrive/voice_command_ai/", exist_ok=True)
import shutil
shutil.copy("package_test_results.json", "/content/drive/MyDrive/voice_command_ai/package_test_results.json")
print(json.dumps(results, indent=2, ensure_ascii=False))
print("\\nSaved to Drive: MyDrive/voice_command_ai/package_test_results.json")
print("Done — combined package tested HERE on Colab.")
"""))

nb = {
 "cells": cells,
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.10.0"}},
 "nbformat": 4, "nbformat_minor": 5
}
with open("training/test_combined_package.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/test_combined_package.ipynb with {len(cells)} cells")
