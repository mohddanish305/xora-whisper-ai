# image_reader — Document OCR + Image Describe (Tiny Intent Model)

Adds two skills to the user's combined Tiny Intent Model: **read a document
out loud** and **tell the user what is in a picture**. Built and tested on
2026-11-26 on this Linux VM.

## What it does

| Feature | Input | Output |
|---|---|---|
| `read_document()` | Photo/screenshot of a document or any text image | Extracted text (Hindi Devanagari + English) |
| `describe_image()` | Any photo/image | One English caption, e.g. "a dog sitting in a field of flowers" |
| `describe_image_hindi()` | Any photo/image | Same caption translated to Hindi (Devanagari) |
| `speak_text()` | Any text | An `.mp3` spoken in Hindi (`hi`) or English (`en`) via gTTS |

Pipeline the assistant will use: **image in → OCR or BLIP caption → (Hindi
translation) → TTS speaks it**. On the phone the same text goes to Flutter
TTS instead of gTTS.

## Files

- `image_reader.py` — the module + CLI (see below).
- `test_images/hindi_english_text.png` — test image 1: Hindi + English text
  rendered with PIL + Noto Sans Devanagari (font file
  `test_images/NotoSansDevanagari.ttf`, downloaded from google/fonts).
- `test_images/dog_in_park.jpg` — test image 2: real Pexels photo, a dog
  sitting in grass with white wildflowers
  (https://www.pexels.com/photo/dog-sitting-on-grass-16230553/).

## Test results (2026-11-26, this VM)

**OCR — Tesseract 5.3.4, languages `hin+eng`, PSM 6. Input image text:**

> नमस्ते, मेरा नाम दानिश है
> Hello, my name is Danish
> कल सुबह 6 बजे अलार्म लगा दो
> Voice Assistant Test 123

**Exact OCR output:**

```
नमस्ते, मेरा नाम दानिश है
Hello, my name is Danish
कल सुबह 6 बजे अलार्म लगा दो
Voice Assistant Test 23
```

3 of 4 lines perfect. One error: `123` read as `23` (the `1` was dropped).
Hindi Devanagari reads cleanly; English reads cleanly. Real phone photos
(skew, shadows, handwriting) will be worse than this clean render — for the
app, add a "tap to retake / brighter photo" hint when OCR returns very
little text.

**Caption — BLIP (`Salesforce/blip-image-captioning-base`), photo of a dog
in a park. Exact output:**

```
a dog sitting in a field of flowers
```

Correct: the photo is a dog sitting in grass with small white wildflowers.

**Caption in Hindi — `describe-hi` (BLIP + MarianMT `opus-mt-en-hi`).
Exact output:**

```
एक कुत्ता फूल के मैदान में बैठा है
```

Correct Hindi translation of the caption ("a dog is sitting in a field of
flowers"). First run took 9m30s wall-clock (only ~26 s CPU — the rest was
HF Hub slowness over the egress proxy); once cached, `HF_HUB_OFFLINE=1`
runs the same describe in ~20 s. Note: the translator needs the
`sentencepiece` package — without it the module falls back to the English
caption and says so (this happened on the first attempt).

**Speech — gTTS Hindi.** `speak_text("नमस्ते, मेरा नाम दानिश है", lang="hi")`
saved a valid 23 KB MP3 (MPEG Layer III, 24 kHz, mono). Verified with
`file`. Needs internet (Google TTS API).

## How to run

```bash
# 1. System deps (Ubuntu/Debian)
sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-eng

# 2. Python deps (system python; VM is PEP 668 externally-managed)
pip install --break-system-packages pytesseract gtts transformers sentencepiece torch
# torch: CPU wheel — pip install --break-system-packages \
#   --index-url https://download.pytorch.org/whl/cpu torch
# sentencepiece is REQUIRED for the MarianMT Hindi translator; without it
# describe-hi silently falls back to the English caption.

# 3. CLI
python3 image_reader.py --image test_images/hindi_english_text.png --mode ocr
python3 image_reader.py --image test_images/dog_in_park.jpg --mode describe
python3 image_reader.py --image test_images/dog_in_park.jpg --mode describe-hi
python3 image_reader.py --image test_images/hindi_english_text.png --mode both
python3 image_reader.py --text "नमस्ते, मेरा नाम दानिश है" --mode speak --out out.mp3
```

## Models used (all public, none gated, no HF token needed)

| Model | Size | Used for | Source |
|---|---|---|---|
| Tesseract 5.3.4 + `hin`/`eng` traineddata | ~15 MB + language data | OCR (Hindi + English) | apt (`tesseract-ocr`, `tesseract-ocr-hin`) |
| `Salesforce/blip-image-captioning-base` | ~945 MB on disk (fp32) | Image caption (English) | Hugging Face |
| `Helsinki-NLP/opus-mt-en-hi` | ~300 MB | English caption → Hindi | Hugging Face |
| gTTS | API (no local model) | Text → speech MP3 | Google TTS |

Total local download: ~1.3 GB (BLIP + translator + torch CPU ~190 MB).

## VM quirks found while testing (important)

1. **Service restart rolled back apt installs.** Mid-task the runtime
   restarted; `/usr/bin/tesseract` and the `pytesseract`/`gtts` pip
   installs vanished, while `~/workspace` files survived. The runtime's
   os-intent replay then re-installed tesseract automatically. If OCR
   suddenly reports "engine: NONE", re-run the apt + pip install steps.
2. **NO_PROXY bracketed IPv6 breaks Hugging Face downloads.**
   The VM sets `NO_PROXY` with entries like `[::1]` and
   `[fd8b:...::1]`; `huggingface_hub` (httpx) fails with
   `InvalidURL: Invalid port: ':1]'` and no model downloads. Fix (already
   baked into `image_reader.py` as `_sanitize_no_proxy()`): strip bracketed
   entries, i.e. run with `NO_PROXY=localhost,127.0.0.1`. Same fix the
   ClipKontrast server uses.
3. **transformers 5.x removed the `image-to-text` and `translation`
   pipeline tasks.** The module therefore uses model classes directly
   (`BlipProcessor`/`BlipForConditionalGeneration`,
   `MarianMTModel`/`MarianTokenizer`) instead of `pipeline()`.
4. **BLIP cold start is slow on this VM.** First caption took ~5 min
   wall-clock (only ~20 s CPU — the rest was HF Hub checks over the egress
   proxy). After the model is cached, set `HF_HUB_OFFLINE=1` to skip Hub
   checks and load from cache. On the phone this does not apply (models
   ship in the app / download once).

## Known limitations

- **Hindi OCR accuracy:** clean printed Hindi reads well (see test), but
  handwriting, stylised fonts, skew and low light will drop accuracy.
  Tesseract `hin` is a legacy LSTM model, not a modern handwriting model.
- **Caption language is English at the source.** BLIP only writes English
  captions; Hindi comes from a separate MarianMT translation step, verified
  working ("एक कुत्ता फूल के मैदान में बैठा है"), but translation is
  literal and can lose nuance. A native Hindi caption model would be
  better; none in the trending list was a ready-made Hinglish captioner.
- **Latency:** BLIP inference on CPU is seconds per image once loaded, but
  the first run on this VM took 5–9.5 min wall-clock (HF Hub checks over
  the egress proxy; CPU time was only ~20–26 s). With models cached and
  `HF_HUB_OFFLINE=1` the same describe runs in ~20 s. For the app, keep
  the model warm or run captioning server-side.
- **gTTS needs internet.** Offline speech on the phone must use the
  device TTS engine, not gTTS.

## Wiring into the Flutter package next

- **OCR on-device:** do NOT ship Tesseract in Flutter. Use Google ML Kit
  Text Recognition (`google_mlkit_text_recognition`) — it recognises
  Devanagari + Latin on-device, free, no server. The Python Tesseract
  prototype is only for testing the flow; the phone uses ML Kit with the
  same `hin+eng` expectation.
- **Caption on-device:** BLIP fp32 (~945 MB) is too big to bundle. Options:
  (a) run BLIP server-side (Colab / small GPU API) and call it from the
  app; (b) use an ONNX-quantised BLIP (`Xenova/blip-image-captioning-base`,
  ~100–200 MB int8) with `onnxruntime` in Flutter; (c) use the phone's
  built-in image description only if the OS offers it. Recommended: (b)
  for offline, (a) as fallback.
- **Read-aloud:** Flutter `flutter_tts` with `hi-IN` / `en-IN` voices —
  same voices the Voice Assistant web demo already uses (male/female,
  Indian accent). The spoken text is the OCR text or the Hindi caption.
- **Combined flow in the app:** camera/gallery pick → if the image has
  text, OCR first and read it; else (or on user tap "yeh kya hai?") BLIP
  caption → Hindi → speak. The intent model then routes follow-ups
  ("phir se sunao", "aur detail me batao") like any other command.
