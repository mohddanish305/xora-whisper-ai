import Tesseract from 'tesseract.js';
/**
 * Reads a document / text image aloud (in the browser).
 *
 * OCR via Tesseract.js, languages `hin+eng` — the browser equivalent of
 * the Python prototype (`image_reader.py`), which used Tesseract 5.3.4
 * `hin+eng` and read a clean Hindi+English test image almost perfectly
 * (3 of 4 lines exact; "123" read as "23"). Real phone photos (skew,
 * shadows, handwriting) will be worse — show a "retake / brighter
 * photo" hint when this returns very little text.
 *
 * The first call downloads the OCR language data (~15 MB) from a CDN;
 * later calls are cached by the browser.
 */
export async function readDocument(image, langs = 'hin+eng') {
    const result = await Tesseract.recognize(image, langs);
    const text = result.data.text ?? '';
    return text
        .split('\n')
        .map((line) => line.trim())
        .filter((line) => line.length > 0)
        .join('\n');
}
//# sourceMappingURL=documentReader.js.map