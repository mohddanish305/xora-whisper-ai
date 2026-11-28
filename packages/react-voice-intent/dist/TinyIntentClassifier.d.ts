import type { IntentPrediction } from './types';
/**
 * Tiny Intent v2 in the browser — a 1.11M-parameter CNN exported to
 * ONNX int8 (1.07 MB). Test accuracy 95.4% (476 rows, unchanged test set).
 *
 * The model file is NOT in this repo: copy `intent_model_int8.onnx`
 * (Drive: MyDrive/voice_command_ai/model_v2/, 1,120,978 bytes) into your
 * app's public folder (e.g. `public/models/intent_model_int8.onnx`) and
 * pass its URL as `modelUrl`. `vocab.json` and `labels.json` ARE in the
 * package under `public/models/` — rebuilt/derived from the training data
 * and verified byte-for-byte against the Drive copies (vocab.json 6,958
 * bytes, labels.json 308 bytes).
 *
 * `onnxruntime-web` loads its WASM runtime from a CDN by default; see
 * [create] for the `wasmPaths` setting.
 */
export declare class TinyIntentClassifier {
    private readonly session;
    private readonly vocab;
    private readonly labels;
    private constructor();
    /**
     * @param modelUrl URL of intent_model_int8.onnx (same-origin or CORS-enabled).
     * @param vocabUrl URL of vocab.json (default: bundled public/models/vocab.json).
     * @param labelsUrl URL of labels.json.
     */
    static create(options: {
        modelUrl: string;
        vocabUrl?: string;
        labelsUrl?: string;
    }): Promise<TinyIntentClassifier>;
    /** Predicts the intent of `text`. Runs fully in the browser, ~1 ms. */
    predict(text: string): Promise<IntentPrediction>;
}
//# sourceMappingURL=TinyIntentClassifier.d.ts.map