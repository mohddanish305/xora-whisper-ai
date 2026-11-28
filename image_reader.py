#!/usr/bin/env python3
"""image_reader.py — Document OCR + Image describe for the combined Tiny Intent Model.

Two features for the user's voice assistant:
  1. read_document(image_path) — OCR: extract text from a document / text image
     (Hindi Devanagari + English) and return it as plain text, so the assistant
     can read it aloud.
  2. describe_image(image_path) — Vision: describe in words what is in any
     image, so the assistant can tell the user what it sees.

OCR engine actually used on this VM (tested 2026-11-26):
  Tesseract 5.3.4 (binary installed via apt) + pytesseract, languages hin+eng.
  Why Tesseract and not the others:
    - EasyOCR: needs torch + ~100 MB of detection/recognition models and is
      much slower on CPU; not installed, not needed — Tesseract already reads
      our Hindi+English test image almost perfectly.
    - TrOCR (microsoft/trocr-base-printed): HF transformer, English printed
      text only, no Hindi support — kept as a documented fallback, not used.
  Tesseract is also the right on-device choice for the Flutter package
  (Google ML Kit Text Recognition / tesseract via native code), so the
  prototype and the phone app use the same approach.

Caption model: Salesforce/blip-image-captioning-base (0.25B params, ~450 MB
weights, BlipProcessor + BlipForConditionalGeneration, CPU). BLIP writes its
caption in English. describe_image() therefore returns the English caption;
describe_image_hindi() translates it to Hindi with Helsinki-NLP/opus-mt-en-hi
(MarianMT, ~300 MB) when that model loads, otherwise it returns the English
caption and the CLI says so plainly.
No gated HF model/dataset is used and no HF token is needed.

speak_text() uses gTTS (Google Text-to-Speech, needs internet) to save an
.mp3 — the read-aloud step. On the phone the same text goes to the Flutter
TTS engine instead (see image_reader_README.md).

CLI:
  python3 image_reader.py --image test_images/hindi_english_text.png --mode ocr
  python3 image_reader.py --image test_images/dog_in_park.jpg --mode describe
  python3 image_reader.py --image test_images/dog_in_park.jpg --mode describe-hi
  python3 image_reader.py --text "नमस्ते, मेरा नाम दानिश है" --mode speak --out out.mp3
  python3 image_reader.py --image <path> --mode both        # ocr + describe
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys


def _sanitize_no_proxy() -> None:
    """VM quirk (seen 2026-11-26): the runtime sets NO_PROXY with bracketed
    IPv6 entries (e.g. ``[::1]``, ``[fd8b:...::1]``). huggingface_hub uses
    httpx, which fails to parse those (``InvalidURL: Invalid port: ':1]'``)
    and every HF model download fails. The established workaround — also used
    for the ClipKontrast server — is NO_PROXY=localhost,127.0.0.1. Strip the
    bracketed entries before any HF import so downloads work."""
    for key in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(key)
        if not val:
            continue
        kept = [p for p in val.split(",") if "[" not in p and "]" not in p]
        os.environ[key] = ",".join(kept) if kept else "localhost,127.0.0.1"

# ---------------------------------------------------------------- OCR
# Engine detection: Tesseract first (tested working), EasyOCR second,
# TrOCR third. The module records which engine was actually picked.

def _detect_ocr_engine() -> str | None:
    """Return 'tesseract' | 'easyocr' | 'trocr' | None."""
    if shutil.which("tesseract"):
        try:
            import pytesseract  # noqa: F401
            return "tesseract"
        except ImportError:
            pass
    try:
        import easyocr  # noqa: F401
        return "easyocr"
    except ImportError:
        pass
    try:
        import transformers  # noqa: F401
        return "trocr"
    except ImportError:
        pass
    return None


OCR_ENGINE = _detect_ocr_engine()

# Tesseract config: PSM 6 = assume a uniform block of text (documents).
_TESS_CONFIG = "--psm 6"


def read_document(image_path: str, lang: str = "hin+eng") -> str:
    """OCR a document / text image. Returns extracted text (Hindi + English).

    Raises FileNotFoundError if the image does not exist, RuntimeError if no
    OCR engine is available.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if OCR_ENGINE == "tesseract":
        import pytesseract
        from PIL import Image
        text = pytesseract.image_to_string(Image.open(image_path), lang=lang,
                                           config=_TESS_CONFIG)
        return _clean_text(text)
    if OCR_ENGINE == "easyocr":
        import easyocr
        reader = easyocr.Reader(["hi", "en"], gpu=False, verbose=False)
        result = reader.readtext(image_path, detail=0, paragraph=True)
        return _clean_text("\n".join(result))
    if OCR_ENGINE == "trocr":
        # Fallback only: TrOCR reads English printed text, NOT Hindi.
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from PIL import Image
        processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
        model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
        image = Image.open(image_path).convert("RGB")
        pixels = processor(images=image, return_tensors="pt").pixel_values
        ids = model.generate(pixels)
        return _clean_text(processor.batch_decode(ids, skip_special_tokens=True)[0])
    raise RuntimeError(
        "No OCR engine available. Install tesseract (apt install tesseract-ocr "
        "tesseract-ocr-hin) + pytesseract, or easyocr, or transformers for TrOCR."
    )


def _clean_text(text: str) -> str:
    """Collapse blank lines / extra spaces, keep line breaks between lines."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


# ---------------------------------------------------------------- Caption (BLIP)
# NOTE: transformers 5.x removed the "image-to-text" pipeline task, so BLIP
# is loaded with its model classes directly (BlipProcessor +
# BlipForConditionalGeneration) — version-stable and the same code the
# official BLIP examples use.
_BLIP = {"model": None, "processor": None, "tried": False}


def _load_blip():
    """Lazy-load BLIP (processor + model, CPU). Returns (processor, model) or None."""
    if _BLIP["model"] is not None:
        return _BLIP["processor"], _BLIP["model"]
    if _BLIP["tried"]:
        return None
    _BLIP["tried"] = True
    try:
        _sanitize_no_proxy()  # bracketed IPv6 in NO_PROXY breaks httpx/HF
        from transformers import BlipForConditionalGeneration, BlipProcessor
        _BLIP["processor"] = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        _BLIP["model"] = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
    except Exception as exc:  # noqa: BLE001 — report, don't crash the module
        print(f"[image_reader] BLIP load failed: {exc}", file=sys.stderr)
        _BLIP["processor"] = _BLIP["model"] = None
    if _BLIP["model"] is None:
        return None
    return _BLIP["processor"], _BLIP["model"]


def describe_image(image_path: str) -> str:
    """Describe an image in English (BLIP caption). Returns one sentence.

    Raises FileNotFoundError if the image does not exist, RuntimeError if the
    caption model cannot be loaded.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    loaded = _load_blip()
    if loaded is None:
        raise RuntimeError(
            "BLIP caption model could not be loaded (check internet / "
            "transformers + torch install). No description was invented."
        )
    processor, model = loaded
    from PIL import Image
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    out_ids = model.generate(**inputs, max_length=50)
    caption = processor.decode(out_ids[0], skip_special_tokens=True).strip()
    return caption


# ---------------------------------------------------------------- Hindi translation (MarianMT)
# NOTE: transformers 5.x also removed the "translation" pipeline task, so the
# Helsinki opus-mt-en-hi model is used via MarianMTModel + MarianTokenizer.
_MT = {"model": None, "tokenizer": None, "tried": False}


def _load_translator():
    if _MT["model"] is not None:
        return _MT["tokenizer"], _MT["model"]
    if _MT["tried"]:
        return None
    _MT["tried"] = True
    try:
        _sanitize_no_proxy()  # bracketed IPv6 in NO_PROXY breaks httpx/HF
        from transformers import MarianMTModel, MarianTokenizer
        _MT["tokenizer"] = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
        _MT["model"] = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
    except Exception as exc:  # noqa: BLE001
        print(f"[image_reader] Hindi translator load failed: {exc}", file=sys.stderr)
        _MT["tokenizer"] = _MT["model"] = None
    if _MT["model"] is None:
        return None
    return _MT["tokenizer"], _MT["model"]


def translate_to_hindi(text: str) -> str | None:
    """Translate English -> Hindi (Devanagari). Returns None if unavailable."""
    loaded = _load_translator()
    if loaded is None:
        return None
    tokenizer, model = loaded
    batch = tokenizer([text], return_tensors="pt", padding=True)
    gen = model.generate(**batch, max_length=128)
    return tokenizer.decode(gen[0], skip_special_tokens=True).strip()


def describe_image_hindi(image_path: str) -> str:
    """Describe an image in Hindi. Falls back to the English caption (and says
    so on stderr) if the translator cannot load — never invents a description."""
    caption_en = describe_image(image_path)
    hindi = translate_to_hindi(caption_en)
    if hindi is None:
        print("[image_reader] Hindi translator unavailable — "
              "returning English caption.", file=sys.stderr)
        return caption_en
    return hindi


# ---------------------------------------------------------------- Speak (gTTS)
def speak_text(text: str, lang: str = "hi", out_path: str | None = None) -> str:
    """Save spoken audio of `text` as an .mp3 (gTTS, needs internet).
    Returns the output file path. Default: <first-8-chars-safe>.mp3 in cwd,
    or out_path if given."""
    if not text or not text.strip():
        raise ValueError("speak_text: empty text, nothing to speak")
    from gtts import gTTS
    if out_path is None:
        safe = "".join(c for c in text.strip()[:12] if c.isalnum() or c in (" ", "_")).strip().replace(" ", "_")
        out_path = (safe or "speech") + ".mp3"
    gTTS(text=text, lang=lang).save(out_path)
    return out_path


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OCR a document image, or describe an image, for the Tiny Intent voice assistant."
    )
    parser.add_argument("--image", help="Path to an image file")
    parser.add_argument("--text", help="Text to speak (for --mode speak)")
    parser.add_argument("--mode", choices=["ocr", "describe", "describe-hi", "both", "speak"],
                        default="ocr", help="What to do")
    parser.add_argument("--lang", default="hin+eng",
                        help="Tesseract languages, e.g. hin+eng (OCR only)")
    parser.add_argument("--speak-lang", default="hi",
                        help="gTTS language for --mode speak (hi/en)")
    parser.add_argument("--out", help="Output .mp3 path for --mode speak")
    args = parser.parse_args(argv)

    print(f"[image_reader] OCR engine: {OCR_ENGINE or 'NONE'}")
    if args.mode in ("ocr", "both"):
        if not args.image:
            parser.error("--mode ocr/both needs --image")
        text = read_document(args.image, lang=args.lang)
        print("--- OCR TEXT ---")
        print(text)
    if args.mode in ("describe", "describe-hi", "both"):
        if not args.image:
            parser.error("--mode describe needs --image")
        if args.mode == "describe-hi":
            print("--- IMAGE DESCRIPTION (Hindi) ---")
            print(describe_image_hindi(args.image))
        else:
            print("--- IMAGE DESCRIPTION (English) ---")
            print(describe_image(args.image))
    if args.mode == "speak":
        if not args.text and not args.image:
            parser.error("--mode speak needs --text (or --image with OCR first)")
        text = args.text
        if text is None:
            text = read_document(args.image, lang=args.lang)
            print("--- OCR TEXT (to speak) ---")
            print(text)
        path = speak_text(text, lang=args.speak_lang, out_path=args.out)
        print(f"--- SPEECH SAVED: {path} ---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
