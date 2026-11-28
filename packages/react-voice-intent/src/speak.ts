import type { VoiceChoice } from './types';

/**
 * Speaks text with the browser speechSynthesis voices, male/female
 * Indian accent (hi-IN / en-IN) — the same approach as the Voice
 * Assistant web demo.
 *
 * A true male/female pair is NOT guaranteed in every browser: Chrome
 * ships several Indian voices, other browsers may have only one. This
 * code picks a voice whose name hints at the chosen gender (e.g. Heera /
 * Veena / Neerja for female, Prabhat / Ravi / Rishi for male) and, when
 * none is found, falls back to a pitch shift (female 1.2, male 0.8) and
 * reports `voiceFound: false` so the UI can say so honestly.
 */
const FEMALE_HINTS = [
  'female',
  'woman',
  'heera',
  'veena',
  'neerja',
  'aishwarya',
  'samantha',
];
const MALE_HINTS = [
  'male',
  'man',
  'prabhat',
  'ravi',
  'rishi',
  'arjun',
  'daniel',
];

export function pickVoice(choice: VoiceChoice): {
  voice: SpeechSynthesisVoice | null;
  voiceFound: boolean;
} {
  if (!('speechSynthesis' in window)) return { voice: null, voiceFound: false };
  const voices = window.speechSynthesis.getVoices();
  const langPrefix = choice.language.slice(0, 2).toLowerCase();
  const hints = choice.gender === 'female' ? FEMALE_HINTS : MALE_HINTS;
  let fallback: SpeechSynthesisVoice | null = null;
  for (const v of voices) {
    if (!v.lang.toLowerCase().startsWith(langPrefix)) continue;
    fallback ??= v;
    const name = v.name.toLowerCase();
    if (hints.some((h) => name.includes(h))) {
      return { voice: v, voiceFound: true };
    }
  }
  return { voice: fallback, voiceFound: false };
}

export function speak(
  text: string,
  choice: VoiceChoice,
): { voiceName: string | null; voiceFound: boolean } {
  if (!('speechSynthesis' in window)) {
    throw new Error('speechSynthesis is not available in this browser.');
  }
  window.speechSynthesis.cancel();
  const { voice, voiceFound } = pickVoice(choice);
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = choice.language;
  utterance.rate = 1.0;
  utterance.pitch = voiceFound ? 1.0 : choice.gender === 'female' ? 1.2 : 0.8;
  if (voice) utterance.voice = voice;
  window.speechSynthesis.speak(utterance);
  return { voiceName: voice?.name ?? null, voiceFound };
}

export function stopSpeaking(): void {
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
}

/** Gender-aware Hindi verb ending, e.g. "sun raha" / "sun rahi". */
export function genderWord(
  choice: VoiceChoice,
  male: string,
  female: string,
): string {
  return choice.gender === 'male' ? male : female;
}
