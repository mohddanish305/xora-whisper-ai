/** Describes an image in English (BLIP caption). */
export declare function describeImage(image: string | Blob | File): Promise<string>;
/**
 * Describes an image in Hindi. Returns `{ text, translated }` —
 * `translated` is false when the Hindi translation failed and the
 * English caption is returned instead.
 */
export declare function describeImageHindi(image: string | Blob | File, options?: {
    hfToken?: string;
}): Promise<{
    text: string;
    translated: boolean;
}>;
//# sourceMappingURL=imageDescriber.d.ts.map