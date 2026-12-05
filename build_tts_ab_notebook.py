#!/usr/bin/env python3
"""Build training/tts_ab_colab.ipynb — TTS A/B test on Google Colab (T4).

Why Colab: the HF serverless Inference API does not serve either model
(inference: None), the official Parler-TTS Space is PAUSED, and the official
IndicF5 Space errors on every /synthesize_speech call (verified 2026-12-05).
So both models run directly on the Colab T4 GPU here.

IMPORTANT — GATED MODELS: both ai4bharat/indic-parler-tts and
ai4bharat/IndicF5 are gated ("auto"): the user must accept the terms on
each model page (Hugging Face, account mohddanish305) BEFORE this run, or
the downloads fail with 401. Each model load is wrapped in try/except so
one gated model does not kill the other sample; the failure message tells
the user exactly which page to accept terms on.

Test sentence (same for both, a realistic assistant reply, Devanagari):
  "नमस्ते! मैं Xora हूँ, आपका voice assistant। कल सुबह छह बजे का alarm लगा दिया है।"
- Parler-TTS: voice description (warm natural male, Indian accent, Hindi).
- IndicF5: zero-shot clone of the saved reference voice
  (Drive tts_ab/indicf5_ref_example2.wav, Marathi male, 5.99s) + its transcript.
  NOTE: IndicF5 clones ANY voice from a 5-10s clean clip + transcript — if the
  user later sends his own recording, swap ref_audio_path/ref_text.

Outputs: Drive MyDrive/voice_command_ai/tts_ab/ — parler_sample.wav,
indicf5_sample.wav, tts_ab_results.json. Male voices only in this run;
female samples follow once the user picks a winning model.
"""
import json

cells = []

def md(source):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": source.splitlines(True)})

def code(source):
    cells.append({"cell_type": "code", "execution_count": None,
                  "metadata": {}, "outputs": [],
                  "source": source.splitlines(True)})

md("""# TTS A/B test — IndicF5 vs Indic Parler-TTS (COLAB, T4)
**Kyun Colab:** HF ka free Inference API in dono models ko serve nahi karta, official Parler-TTS demo PAUSED hai, aur official IndicF5 demo har call par error deta hai (sab 2026-12-05 ko verify kiya). Isliye dono models seedha Colab ke T4 GPU par chalenge.

**Zaroori — GATED MODELS:** dono models gated hain ("auto"): run se pehle user ko Hugging Face par in dono pages par terms accept karne honge (account mohddanish305):
- https://huggingface.co/ai4bharat/indic-parler-tts
- https://huggingface.co/ai4bharat/IndicF5
Accept nahi kiya to download 401 dega — notebook me har model alag try/except me hai, to ek fail ho to dusra sample phir bhi banega, aur fail wale ka message batayega kis page par accept karna hai.

**Test sentence (dono me same):** "नमस्ते! मैं Xora हूँ, आपका voice assistant। कल सुबह छह बजे का alarm लगा दिया है।"
- **Parler-TTS:** voice description se — warm natural male, Indian accent, Hindi.
- **IndicF5:** reference awaaz ki clone — Drive `tts_ab/indicf5_ref_example2.wav` (Marathi male, 5.99s) + uska transcript.
- **Output:** Drive `MyDrive/voice_command_ai/tts_ab/` — `parler_sample.wav`, `indicf5_sample.wav`, `tts_ab_results.json`. Is run me male awaaz hai; female samples winner chunne ke baad.
""")

code("""# Step 1: Install + GPU check (T4 chahiye)
!pip install -q transformers torch torchaudio soundfile accelerate parler-tts
!pip install -q git+https://github.com/ai4bharat/IndicF5.git
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU — Runtime -> Change runtime type -> T4 GPU select karo, phir se run karo")
""")

code("""# Step 1b: Mount Drive + reference voice lao (IndicF5 ke liye)
from google.colab import drive
drive.mount('/content/drive')
import os, shutil
REF_SRC = "/content/drive/MyDrive/voice_command_ai/tts_ab/indicf5_ref_example2.wav"
REF_LOCAL = "./indicf5_ref.wav"
# Space example 2 ki awaaz (Marathi male, 5.99s) + uska transcript — subagent ne 2026-12-05 ko save kiya tha.
REF_TEXT = "दिगंतराव्दारे अंतराळ कक्षेतला कचरा चिन्हित करण्यासाठी प्रयत्न केले जात आहे।"
print("ref voice in Drive:", os.path.exists(REF_SRC))
if os.path.exists(REF_SRC):
    shutil.copy(REF_SRC, REF_LOCAL)
    print("copied to", REF_LOCAL, os.path.getsize(REF_LOCAL), "bytes")
else:
    print("WARNING: ref voice Drive me nahi mila — IndicF5 step skip hoga, Parler phir bhi chalega")

TEXT = "नमस्ते! मैं Xora हूँ, आपका voice assistant। कल सुबह छह बजे का alarm लगा दिया है।"
OUT_DIR = "/content/drive/MyDrive/voice_command_ai/tts_ab"
os.makedirs(OUT_DIR, exist_ok=True)
print("test sentence:", TEXT)
print("output dir:", OUT_DIR)
""")

code("""# Step 2: Indic Parler-TTS — description wali male Hindi awaaz
# Gated model: pehle https://huggingface.co/ai4bharat/indic-parler-tts par terms accept karo.
import os, torch, soundfile as sf
parler_ok = False
parler_err = ""
try:
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading ai4bharat/indic-parler-tts on", device, "...")
    p_model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts").to(device)
    p_tok = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
    description = "A warm, natural male voice, Indian accent, speaking Hindi at a moderate pace, clear and friendly, like a helpful voice assistant."
    input_ids = p_tok(description, return_tensors="pt").input_ids.to(device)
    prompt_ids = p_tok(TEXT, return_tensors="pt").input_ids.to(device)
    print("Generating Parler sample...")
    gen = p_model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids)
    audio = gen.cpu().numpy().squeeze()
    sr = p_model.config.sampling_rate
    out = os.path.join(OUT_DIR, "parler_sample.wav")
    sf.write(out, audio, sr)
    print("saved", out, "| samples:", len(audio), "| sr:", sr, "| duration:", round(len(audio)/sr, 2), "s")
    parler_ok = True
except Exception as e:
    parler_err = type(e).__name__ + ": " + str(e)[:300]
    print("PARLER FAILED:", parler_err)
    print("Agar 401/GatedRepoError hai to https://huggingface.co/ai4bharat/indic-parler-tts kholo aur terms accept karo (Agree and access repository), phir dobara chalao.")
""")

code("""# Step 3: IndicF5 — reference awaaz ki clone (zero-shot)
# Gated model: pehle https://huggingface.co/ai4bharat/IndicF5 par terms accept karo.
# Usage README se: AutoModel.from_pretrained(repo, trust_remote_code=True),
# phir model(text, ref_audio_path=..., ref_text=...), output 24 kHz.
import os, numpy as np, soundfile as sf
indicf5_ok = False
indicf5_err = ""
if not os.path.exists(REF_LOCAL):
    indicf5_err = "ref voice file missing — Step 1b dekho"
    print("INDICF5 SKIPPED:", indicf5_err)
else:
    try:
        from transformers import AutoModel
        print("Loading ai4bharat/IndicF5 (trust_remote_code=True)...")
        f_model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)
        print("Generating IndicF5 sample (cloning ref voice)...")
        audio = f_model(TEXT, ref_audio_path=REF_LOCAL, ref_text=REF_TEXT)
        audio = np.array(audio)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        out = os.path.join(OUT_DIR, "indicf5_sample.wav")
        sf.write(out, audio.astype(np.float32), samplerate=24000)
        print("saved", out, "| samples:", len(audio), "| sr: 24000 | duration:", round(len(audio)/24000, 2), "s")
        indicf5_ok = True
    except Exception as e:
        indicf5_err = type(e).__name__ + ": " + str(e)[:300]
        print("INDICF5 FAILED:", indicf5_err)
        print("Agar 401/GatedRepoError hai to https://huggingface.co/ai4bharat/IndicF5 kholo aur terms accept karo (Agree and access repository), phir dobara chalao.")
""")

code("""# Step 4: Verify + summary (Drive me save)
import json, os, soundfile as sf
results = {
  "test_sentence": TEXT,
  "parler": {"ok": parler_ok, "error": parler_err if not parler_ok else ""},
  "indicf5": {"ok": indicf5_ok, "error": indicf5_err if not indicf5_ok else ""},
}
for name in ["parler_sample.wav", "indicf5_sample.wav"]:
    p = os.path.join(OUT_DIR, name)
    if os.path.exists(p):
        info = sf.info(p)
        results[name.replace(".wav", "")]["file"] = name
        results[name.replace(".wav", "")]["seconds"] = round(info.duration, 2)
        results[name.replace(".wav", "")]["samplerate"] = info.samplerate
        print(name, os.path.getsize(p), "bytes |", round(info.duration, 2), "s |", info.samplerate, "Hz")
    else:
        print(name, "MISSING")
with open(os.path.join(OUT_DIR, "tts_ab_results.json"), "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2, ensure_ascii=False))
print("\\nDone. Drive tts_ab/ me jo wav bane hain unhe sunke batao kaunsi awaaz achhi lagi — Parler ya IndicF5.")
print("Note: IndicF5 kisi bhi awaaz ko clone kar sakta hai — apni recording (5-10s clean Hindi + transcript) doge to wahi awaaz me bolega.")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}},
      "nbformat": 4, "nbformat_minor": 4}

with open("training/tts_ab_colab.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote training/tts_ab_colab.ipynb with {len(cells)} cells")
