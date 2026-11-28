import { useEffect, useRef, useState } from 'react';
import {
  TinyIntentClassifier,
  describeImageHindi,
  readDocument,
  speak,
  useVoiceIntent,
  type DeviceActions,
  type VoiceGender,
} from 'react-voice-intent';

/** Demo actions: alarms in memory, timer countdown, clock, weather via
 *  Open-Meteo. "Open app" opens the website in a new tab (a web app
 *  cannot launch native apps). Calls only get a voice reply. */
const demoActions: DeviceActions = {
  setAlarm: (time, day) => {
    console.log('alarm set:', time, day);
  },
  cancelAlarm: () => {},
  setTimer: (minutes) => {
    console.log('timer:', minutes, 'min');
  },
  startStopwatch: () => {},
  stopStopwatch: () => {},
  openApp: (app) => {
    window.open(`https://${app}.com`, '_blank');
  },
  currentTime: () =>
    new Date().toLocaleTimeString('en-IN', {
      hour: '2-digit',
      minute: '2-digit',
    }),
  currentDate: () => new Date().toLocaleDateString('en-IN'),
  getWeather: async () => {
    try {
      const res = await fetch(
        'https://api.open-meteo.com/v1/forecast?latitude=28.61&longitude=77.20&current=temperature_2m',
      );
      const json = (await res.json()) as {
        current: { temperature_2m: number };
      };
      return `Delhi me abhi ${json.current.temperature_2m} degree hai.`;
    } catch {
      return 'Mausam nahi mil paya, internet check karo.';
    }
  },
};

export default function App() {
  const [classifier, setClassifier] =
    useState<TinyIntentClassifier | null>(null);
  const [loadError, setLoadError] = useState<string>('');
  const [gender, setGender] = useState<VoiceGender>('female');
  const [voiceNote, setVoiceNote] = useState<string>('');
  const [imageStatus, setImageStatus] = useState<string>('');
  const [busy, setBusy] = useState(false);
  const [typed, setTyped] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);
  const describeRef = useRef(false);

  useEffect(() => {
    TinyIntentClassifier.create({
      modelUrl: '/models/intent_model_int8.onnx',
    })
      .then(setClassifier)
      .catch((e: unknown) =>
        setLoadError(
          `Model load nahi hua: ${e instanceof Error ? e.message : String(e)}. ` +
            'public/models/ me intent_model_int8.onnx copy karo (README dekho).',
        ),
      );
  }, []);

  const assistant = useVoiceIntent({
    // Rendered only after the classifier loads (see below).
    classifier: classifier as TinyIntentClassifier,
    actions: demoActions,
    voice: { gender, language: 'hi-IN' },
  });

  if (!classifier) {
    return (
      <main style={{ padding: 24, fontFamily: 'sans-serif' }}>
        <h1>Tiny Intent Voice Assistant</h1>
        <p>{loadError || 'Model load ho raha hai...'}</p>
      </main>
    );
  }

  const onVoiceChange = (g: VoiceGender) => {
    setGender(g);
    const info = speak(
      g === 'female' ? 'Namaste, main sun rahi hun.' : 'Namaste, main sun raha hun.',
      { gender: g, language: 'hi-IN' },
    );
    setVoiceNote(
      info.voiceFound
        ? `Awaaz: ${info.voiceName}`
        : 'Is browser me gender wali awaaz nahi mili — pitch se adjust kiya hai.',
    );
  };

  const onImage = async (file: File, describe: boolean) => {
    setBusy(true);
    setImageStatus(describe ? 'Photo dekh raha hun...' : 'Document padh raha hun...');
    try {
      if (describe) {
        const { text, translated } = await describeImageHindi(file);
        setImageStatus(
          `Photo: ${text}${translated ? '' : ' (Hindi translation nahi hua — English caption)'}`,
        );
        speak(text, { gender, language: 'hi-IN' });
      } else {
        const text = await readDocument(file);
        if (!text.trim()) {
          setImageStatus(
            'Photo me koi text nahi mila — saaf photo lo, roshni achhi rakho.',
          );
        } else {
          setImageStatus(`Document: ${text}`);
          speak(text, { gender, language: 'hi-IN' });
        }
      }
    } catch (e) {
      setImageStatus(`Error: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <main style={{ padding: 24, fontFamily: 'sans-serif', maxWidth: 640 }}>
      <h1>Tiny Intent Voice Assistant</h1>
      <p>{assistant.status || 'Taiyaar hai — mic dabao ya type karo.'}</p>

      <div>
        <button onClick={() => onVoiceChange('female')} disabled={busy}>
          Female
        </button>{' '}
        <button onClick={() => onVoiceChange('male')} disabled={busy}>
          Male
        </button>{' '}
        <span>{voiceNote}</span>
      </div>

      <div style={{ marginTop: 12 }}>
        <input
          value={typed}
          onChange={(e) => setTyped(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              void assistant.handleText(typed);
              setTyped('');
            }
          }}
          placeholder="Command type karo..."
          style={{ width: '70%', padding: 8 }}
        />{' '}
        <button
          onClick={() => assistant.listen()}
          disabled={busy || assistant.listening}
        >
          🎤 {assistant.listening ? 'Sun raha hun...' : 'Bolo'}
        </button>
      </div>

      <div style={{ marginTop: 12 }}>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          style={{ display: 'none' }}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void onImage(f, describeRef.current);
            e.target.value = '';
          }}
        />
        <button
          disabled={busy}
          onClick={() => {
            describeRef.current = false;
            fileRef.current?.click();
          }}
        >
          📄 Document padho
        </button>{' '}
        <button
          disabled={busy}
          onClick={() => {
            describeRef.current = true;
            fileRef.current?.click();
          }}
        >
          🖼️ Yeh kya hai?
        </button>
      </div>
      {busy && <p>Kaam ho raha hai...</p>}
      {imageStatus && <p>{imageStatus}</p>}

      <h2>History</h2>
      <ul>
        {assistant.history.map((e, i) => (
          <li key={i}>
            <b>{e.userText}</b> → {e.reply}{' '}
            <small>
              ({e.intent} {(e.confidence * 100).toFixed(0)}%)
            </small>
          </li>
        ))}
      </ul>
    </main>
  );
}
