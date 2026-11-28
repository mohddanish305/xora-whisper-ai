import { stopSpeaking } from './speak';
import { TinyIntentClassifier } from './TinyIntentClassifier';
import type { DeviceActions, VoiceChoice, VoiceExchange } from './types';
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
export declare function useVoiceIntent(options: {
    classifier: TinyIntentClassifier;
    actions: DeviceActions;
    voice?: VoiceChoice;
}): {
    voice: VoiceChoice;
    setVoice: import("react").Dispatch<import("react").SetStateAction<VoiceChoice>>;
    listening: boolean;
    history: VoiceExchange[];
    status: string;
    listen: () => void;
    handleText: (text: string) => Promise<VoiceExchange | null>;
    speak: (text: string) => {
        voiceName: string | null;
        voiceFound: boolean;
    };
    stopSpeaking: typeof stopSpeaking;
};
//# sourceMappingURL=useVoiceIntent.d.ts.map