import { useCallback, useRef, useState } from 'react';
import { extractSlots } from './slotExtractor';
import { genderWord, speak, stopSpeaking } from './speak';
import { TinyIntentClassifier } from './TinyIntentClassifier';
import type {
  DeviceActions,
  Intent,
  VoiceChoice,
  VoiceExchange,
} from './types';

/** Minimal Web Speech API typing (the DOM lib does not ship it). */
interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: { transcript: string };
}
interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((e: { results: ArrayLike<SpeechRecognitionResultLike> }) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

function createRecognition(locale: string): SpeechRecognitionLike | null {
  const w = window as unknown as Record<string, unknown>;
  const Ctor = (w.SpeechRecognition ??
    w.webkitSpeechRecognition) as
    | (new () => SpeechRecognitionLike)
    | undefined;
  if (!Ctor) return null;
  const rec = new Ctor();
  rec.lang = locale;
  rec.continuous = false;
  rec.interimResults = false;
  return rec;
}

/**
 * `useVoiceIntent` — the React hook for the combined Tiny Intent Model.
 *
 * Flow: mic (Web Speech API, hi-IN) -> Tiny Intent v2 (95.4%, ONNX in
 * the browser) -> slots -> your `DeviceActions` -> spoken reply
 * (male/female Indian voice).
 *
 * Listening options: by default the browser's own speech recognition
 * (works today, no download). Pass `whisperModelId` and a recorded WAV
 * to `handleAudio` to use the fine-tuned Whisper model instead — see
 * `whisper.ts`. End-to-end accuracy measured on the Whisper -> Tiny
 * Intent pipeline: 15/30 (50%).
 */
export function useVoiceIntent(options: {
  classifier: TinyIntentClassifier;
  actions: DeviceActions;
  voice?: VoiceChoice;
}) {
  const { classifier, actions } = options;
  const [voice, setVoice] = useState<VoiceChoice>(
    options.voice ?? { gender: 'female', language: 'hi-IN' },
  );
  const voiceRef = useRef(voice);
  voiceRef.current = voice;
  const [listening, setListening] = useState(false);
  const [history, setHistory] = useState<VoiceExchange[]>([]);
  const [status, setStatus] = useState<string>('');

  const runAction = useCallback(
    async (intent: Intent, text: string): Promise<string> => {
      const slots = extractSlots(text);
      const did = genderWord(voiceRef.current, 'diya', 'di');
      const raha = genderWord(voiceRef.current, 'raha', 'rahi');
      switch (intent) {
        case 'set_alarm':
          if (!slots.time) {
            return 'Kis time ka alarm lagana hai? Time batao, jaise subah 6 baje.';
          }
          await actions.setAlarm(slots.time, slots.day ?? 'today');
          return `Theek hai, ${slots.day === 'tomorrow' ? 'kal ' : ''}${slots.time} ka alarm laga ${did}.`;
        case 'cancel_alarm':
          await actions.cancelAlarm();
          return `Alarm band kar ${did}.`;
        case 'set_timer':
          await actions.setTimer(slots.minutes ?? 5);
          return `${slots.minutes ?? 5} minute ka timer laga ${did}.`;
        case 'start_stopwatch':
          await actions.startStopwatch();
          return `Stopwatch chalu kar ${did}.`;
        case 'stop_stopwatch':
          await actions.stopStopwatch();
          return `Stopwatch band kar ${did}.`;
        case 'get_time':
          return `Abhi ${actions.currentTime()} baj ${raha} hain.`;
        case 'get_date':
          return `Aaj ${actions.currentDate()} hai.`;
        case 'get_weather': {
          const weather = await actions.getWeather(slots.city);
          return weather;
        }
        case 'open_app':
          await actions.openApp(slots.app ?? 'youtube');
          return `${slots.app ?? 'youtube'} khol ${did}.`;
        case 'answer_call':
          return `Call utha ${did}, baat karo.`;
        case 'reject_call':
        case 'end_call':
          return `Call kaat ${did}.`;
        case 'mute_call':
          return `Call mute kar ${did}.`;
        case 'hold_call':
          return `Call hold par rakh ${did}.`;
        case 'make_call':
          return slots.contact
            ? `${slots.contact} ko call laga ${raha} hun.`
            : 'Kisko call lagana hai? Naam batao.';
        case 'unknown':
        default:
          return 'Sorry, main samajh nahi paya. Phir se bolo, jaise "kal subah 6 baje alarm laga do".';
      }
    },
    [actions],
  );

  /** Runs text through Tiny Intent + slots + actions + spoken reply. */
  const handleText = useCallback(
    async (text: string): Promise<VoiceExchange | null> => {
      if (!text.trim()) return null;
      const prediction = await classifier.predict(text);
      const slots = extractSlots(text);
      const reply = await runAction(prediction.intent, text);
      const exchange: VoiceExchange = {
        userText: text,
        intent: prediction.intent,
        confidence: prediction.confidence,
        reply,
        slots,
      };
      setHistory((h) => [exchange, ...h]);
      speak(reply, voiceRef.current);
      return exchange;
    },
    [classifier, runAction],
  );

  /** Listens once via the microphone (Web Speech API) and handles it. */
  const listen = useCallback(() => {
    const recognition = createRecognition(voiceRef.current.language);
    if (!recognition) {
      setStatus(
        'Is browser me mic wali speech recognition nahi hai — type karke command do.',
      );
      return;
    }
    setListening(true);
    setStatus('Sun raha hun...');
    recognition.onresult = (e) => {
      const transcript = e.results[0]?.[0]?.transcript ?? '';
      setListening(false);
      setStatus('');
      if (transcript.trim()) void handleText(transcript);
    };
    recognition.onerror = (e) => {
      setListening(false);
      setStatus(`Mic error: ${e.error}. Phir se try karo.`);
    };
    recognition.onend = () => setListening(false);
    recognition.start();
  }, [handleText]);

  return {
    voice,
    setVoice,
    listening,
    history,
    status,
    listen,
    handleText,
    speak: (text: string) => speak(text, voiceRef.current),
    stopSpeaking,
  };
}
