/**
 * Listens via the fine-tuned Whisper-small Hindi model.
 *
 * The 926 MB model cannot run in the browser, so transcription goes
 * through the Hugging Face Inference API (server-side). Set `modelId`
 * to the uploaded fine-tuned repo (`danishappdev/whisper-small-hindi`)
 * once it is on Hugging Face; until then it falls back to the base
 * `openai/whisper-small`. Needs internet; no token is needed for a
 * public model (a token raises the rate limit).
 *
 * Offline fallback in the browser is the Web Speech API — see
 * `useVoiceIntent.ts`, which uses it by default.
 */
export declare function transcribeWithWhisper(audio: Blob, options?: {
    modelId?: string;
    hfToken?: string;
}): Promise<string>;
//# sourceMappingURL=whisper.d.ts.map