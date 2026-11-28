/**
 * The exact tokenizer from the Tiny Intent v2 training notebook.
 * Lowercase, word-level, regex Devanagari + [a-z0-9], <pad> = 0,
 * <unk> = 1, fixed input length 32.
 */
export const MAX_LEN = 32;

const TOKEN_RE = /[\u0900-\u097f]+|[a-z0-9]+/g;

export function tokenize(text: string): string[] {
  return text.toLowerCase().match(TOKEN_RE) ?? [];
}

export function encode(
  text: string,
  vocab: Record<string, number>,
): bigint[] {
  const ids = tokenize(text)
    .map((w) => vocab[w] ?? 1)
    .slice(0, MAX_LEN);
  while (ids.length < MAX_LEN) ids.push(0);
  return ids.map(BigInt);
}
