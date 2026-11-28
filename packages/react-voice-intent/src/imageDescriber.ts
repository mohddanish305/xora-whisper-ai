import { pipeline } from '@xenova/transformers';

/**
 * Describes what is in a picture, in Hindi — fully in the browser.
 *
 * Uses Xenova's quantised BLIP (`Xenova/blip-image-captioning-base`),
 * downloaded on first use from Hugging Face (~100-200 MB int8, cached
 * by the browser afterwards) and run with ONNX Runtime Web. This is the
 * browser equivalent of the Python prototype (`image_reader.py`), which
 * used `Salesforce/blip-image-captioning-base` and correctly captioned a
 * dog photo as "a dog sitting in a field of flowers".
 *
 * BLIP captions in English; the caption is then translated to Hindi.
 * Translation uses the Hugging Face Inference API
 * (`Helsinki-NLP/opus-mt-en-hi`, the same model the prototype used —
 * verified: "एक कुत्ता फूल के मैदान में बैठा है"). When translation
 * fails, the English caption is returned and the caller is told so —
 * a description is never invented.
 */
type ImageToTextPipeline = (
  image: string | Blob,
) => Promise<Array<{ generated_text: string }>>;

let captionerPromise: Promise<ImageToTextPipeline> | null = null;

function getCaptioner(): Promise<ImageToTextPipeline> {
  if (!captionerPromise) {
    captionerPromise = pipeline(
      'image-to-text',
      'Xenova/blip-image-captioning-base',
    ) as Promise<ImageToTextPipeline>;
  }
  return captionerPromise;
}

/** Describes an image in English (BLIP caption). */
export async function describeImage(
  image: string | Blob | File,
): Promise<string> {
  const captioner = await getCaptioner();
  const out = await captioner(image);
  const caption = out[0]?.generated_text?.trim() ?? '';
  if (!caption) throw new Error('BLIP returned an empty caption.');
  return caption;
}

async function translateToHindi(
  text: string,
  hfToken?: string,
): Promise<string | null> {
  try {
    const res = await fetch(
      'https://router.huggingface.co/hf-inference/models/Helsinki-NLP/opus-mt-en-hi',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(hfToken ? { Authorization: `Bearer ${hfToken}` } : {}),
        },
        body: JSON.stringify({ inputs: text }),
      },
    );
    if (!res.ok) return null;
    const json = (await res.json()) as Array<{ translation_text?: string }>;
    return json[0]?.translation_text?.trim() ?? null;
  } catch {
    return null;
  }
}

/**
 * Describes an image in Hindi. Returns `{ text, translated }` —
 * `translated` is false when the Hindi translation failed and the
 * English caption is returned instead.
 */
export async function describeImageHindi(
  image: string | Blob | File,
  options: { hfToken?: string } = {},
): Promise<{ text: string; translated: boolean }> {
  const captionEn = await describeImage(image);
  const hindi = await translateToHindi(captionEn, options.hfToken);
  if (hindi) return { text: hindi, translated: true };
  return { text: captionEn, translated: false };
}
