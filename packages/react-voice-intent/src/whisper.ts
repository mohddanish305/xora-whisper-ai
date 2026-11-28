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
export async function transcribeWithWhisper(
  audio: Blob,
  options: { modelId?: string; hfToken?: string } = {},
): Promise<string> {
  const modelId = options.modelId ?? 'openai/whisper-small';
  const headers: Record<string, string> = {
    'Content-Type': 'audio/wav',
  };
  if (options.hfToken) headers.Authorization = `Bearer ${options.hfToken}`;
  const res = await fetch(
    `https://router.huggingface.co/hf-inference/models/${modelId}`,
    { method: 'POST', headers, body: audio },
  );
  if (!res.ok) {
    throw new Error(
      `Whisper transcription failed: HTTP ${res.status} — ${await res.text()}`,
    );
  }
  const json = (await res.json()) as { text?: string };
  return (json.text ?? '').trim();
}
