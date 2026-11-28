import { pipeline } from '@xenova/transformers';
let captionerPromise = null;
function getCaptioner() {
    if (!captionerPromise) {
        captionerPromise = pipeline('image-to-text', 'Xenova/blip-image-captioning-base');
    }
    return captionerPromise;
}
/** Describes an image in English (BLIP caption). */
export async function describeImage(image) {
    const captioner = await getCaptioner();
    const out = await captioner(image);
    const caption = out[0]?.generated_text?.trim() ?? '';
    if (!caption)
        throw new Error('BLIP returned an empty caption.');
    return caption;
}
async function translateToHindi(text, hfToken) {
    try {
        const res = await fetch('https://router.huggingface.co/hf-inference/models/Helsinki-NLP/opus-mt-en-hi', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                ...(hfToken ? { Authorization: `Bearer ${hfToken}` } : {}),
            },
            body: JSON.stringify({ inputs: text }),
        });
        if (!res.ok)
            return null;
        const json = (await res.json());
        return json[0]?.translation_text?.trim() ?? null;
    }
    catch {
        return null;
    }
}
/**
 * Describes an image in Hindi. Returns `{ text, translated }` —
 * `translated` is false when the Hindi translation failed and the
 * English caption is returned instead.
 */
export async function describeImageHindi(image, options = {}) {
    const captionEn = await describeImage(image);
    const hindi = await translateToHindi(captionEn, options.hfToken);
    if (hindi)
        return { text: hindi, translated: true };
    return { text: captionEn, translated: false };
}
//# sourceMappingURL=imageDescriber.js.map