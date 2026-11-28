/**
 * The exact tokenizer from the Tiny Intent v2 training notebook.
 * Lowercase, word-level, regex Devanagari + [a-z0-9], <pad> = 0,
 * <unk> = 1, fixed input length 32.
 */
export declare const MAX_LEN = 32;
export declare function tokenize(text: string): string[];
export declare function encode(text: string, vocab: Record<string, number>): bigint[];
//# sourceMappingURL=tokenizer.d.ts.map