import type { VoiceChoice } from './types';
export declare function pickVoice(choice: VoiceChoice): {
    voice: SpeechSynthesisVoice | null;
    voiceFound: boolean;
};
export declare function speak(text: string, choice: VoiceChoice): {
    voiceName: string | null;
    voiceFound: boolean;
};
export declare function stopSpeaking(): void;
/** Gender-aware Hindi verb ending, e.g. "sun raha" / "sun rahi". */
export declare function genderWord(choice: VoiceChoice, male: string, female: string): string;
//# sourceMappingURL=speak.d.ts.map