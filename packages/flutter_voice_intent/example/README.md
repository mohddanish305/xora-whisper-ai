# Example — Tiny Intent Voice Assistant demo

Mic button, type box, document OCR ("Document padho"), image describe
("Yeh kya hai?"), male/female voice toggle, and a history list with
intent tags + confidence.

## Run

```bash
# 1. Copy the ONNX model into the package assets first (see
#    ../assets/README_ASSETS.md) — without it the app shows the
#    missing-model error on startup.
# 2. Then:
flutter run
```

## What is real here, what is demo

- Real: alarm list, timer countdown, stopwatch, clock, weather
  (Open-Meteo, no key), intent + slots + spoken replies.
- Demo only: "open app" just shows a message — a real app launches the
  app/URL here. Calls only get a voice reply (an app cannot answer or
  cut a real phone call).
