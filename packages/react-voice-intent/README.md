# react-voice-intent

Offline voice commands for React: **listen** (Whisper Hindi, fine-tuned)
→ **understand** (Tiny Intent v2, 95.4% test accuracy, ONNX in the
browser) → **act** (alarms, timers, apps) → **speak** (male/female
Indian-accent TTS). Plus **read a document aloud** (Tesseract.js OCR)
and **describe a picture** (Xenova BLIP, in-browser).

Built for Danish Sheikh's combined Tiny Intent Model.

## Verified numbers (do not change without re-measuring)

| Part | Model | Result |
|---|---|---|
| Understanding | Tiny Intent v2 CNN (1.11M params, ONNX int8 1.07 MB) | **95.4% test accuracy** (476 rows, unchanged test set) |
| Listening | Whisper-small fine-tuned on FLEURS Hindi | **WER 31.1%** vs base Whisper-small **77.6%** (46.6-point improvement) |
| End-to-end | Whisper → Tiny Intent, 30 spoken Hindi commands | **15/30 (50%)** — correct on weather/time/timer/apps/calls; wrong on alarms with English numbers, dates heard as time, end/mute/hold calls heard as answer |

## Install

```bash
npm install react-voice-intent
```

## Setup — model files

1. **Tiny Intent (bundled, ~8 KB):** `vocab.json` and `labels.json` are
   in `public/models/` (verified byte-for-byte against the Drive copies).
2. **Tiny Intent ONNX (copy it):** download `intent_model_int8.onnx`
   (1.07 MB) from Drive (`MyDrive/voice_command_ai/model_v2/`) into your
   app's `public/models/` folder. Without it, `TinyIntentClassifier`
   fails to load. See `public/models/README.md`.
3. **Whisper (API, ~926 MB server-side):** upload the fine-tuned model
   (`Drive: model_whisper_finetuned/whisper-small-hindi-final/`) to
   Hugging Face, then pass its repo id to `transcribeWithWhisper()`.
   Until then the hook uses the browser's Web Speech API (hi-IN) — it
   works today with no download.
4. **BLIP captioning (in-browser, download on first use):** the Xenova
   quantised BLIP model (~100-200 MB int8) downloads from Hugging Face
   on first use and is cached by the browser afterwards.

## Quick start

```tsx
import { useEffect, useState } from 'react';
import {
  TinyIntentClassifier,
  useVoiceIntent,
  type DeviceActions,
} from 'react-voice-intent';

const actions: DeviceActions = {
  setAlarm: (time, day) => { /* your alarm code */ },
  cancelAlarm: () => {},
  setTimer: (minutes) => {},
  startStopwatch: () => {},
  stopStopwatch: () => {},
  openApp: (app) => { window.open(`https://${app}.com`, '_blank'); },
  currentTime: () => new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' }),
  currentDate: () => new Date().toLocaleDateString('en-IN'),
  getWeather: async () => 'Delhi me abhi 24 degree hai.',
};

function App() {
  const [classifier, setClassifier] = useState<TinyIntentClassifier | null>(null);
  useEffect(() => {
    TinyIntentClassifier.create({ modelUrl: '/models/intent_model_int8.onnx' })
      .then(setClassifier)
      .catch(console.error);
  }, []);
  const assistant = useVoiceIntent({
    classifier: classifier!, // render only after load in real code
    actions,
    voice: { gender: 'female', language: 'hi-IN' },
  });
  // assistant.listen() — mic button
  // assistant.handleText('kal subah 6 baje alarm laga do') — type box
  // assistant.history — list with intent tags
  return null;
}
```

See `example/` for a complete Vite demo (mic, type box, image upload,
male/female toggle, history).

## The fallback rule (important)

If the intent is `unknown` or confidence is below **0.70**, the assistant
does **not** run a device action — it asks the user to repeat, and your app
should send the text to a cloud fallback (Gemini/Groq). Same rule as the
training notebook and the Flutter package.

## Limits (honest)

- **Calls:** a web app cannot answer, reject or cut a real phone call.
  Call intents only get a voice reply.
- **Male/female voice:** depends on the voices installed in the browser.
  Chrome ships several Indian voices; other browsers may have only one.
  When no gendered voice is found, the package pitch-shifts (female 1.2,
  male 0.8) and `speak()` reports `voiceFound: false` so the UI can say so.
- **Whisper:** needs internet (HF Inference API). Web Speech API is the
  offline fallback.
- **OCR:** clean printed Hindi/English reads well; handwriting, skew and
  low light will drop accuracy.
- **Image description:** BLIP captions in English, then translated to
  Hindi — the translation is literal and can lose nuance.

## Build

```bash
npm install
npm run typecheck   # tsc --noEmit
npm run build       # tsc -> dist/
```
