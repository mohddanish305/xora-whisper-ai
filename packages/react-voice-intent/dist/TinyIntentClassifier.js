import * as ort from 'onnxruntime-web';
import { encode } from './tokenizer';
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
export class TinyIntentClassifier {
    session;
    vocab;
    labels;
    constructor(session, vocab, labels) {
        this.session = session;
        this.vocab = vocab;
        this.labels = labels;
    }
    /**
     * @param modelUrl URL of intent_model_int8.onnx (same-origin or CORS-enabled).
     * @param vocabUrl URL of vocab.json (default: bundled public/models/vocab.json).
     * @param labelsUrl URL of labels.json.
     */
    static async create(options) {
        // WASM runtime files (ort-wasm-simd-threaded etc.) from the CDN.
        // Pin the version to the installed onnxruntime-web version.
        ort.env.wasm.wasmPaths =
            'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
        const [session, vocab, labels] = await Promise.all([
            ort.InferenceSession.create(options.modelUrl, {
                executionProviders: ['wasm'],
            }),
            fetch(options.vocabUrl ?? '/models/vocab.json').then((r) => {
                if (!r.ok)
                    throw new Error(`vocab.json not found (${r.status})`);
                return r.json();
            }),
            fetch(options.labelsUrl ?? '/models/labels.json').then((r) => {
                if (!r.ok)
                    throw new Error(`labels.json not found (${r.status})`);
                return r.json();
            }),
        ]);
        return new TinyIntentClassifier(session, vocab, labels);
    }
    /** Predicts the intent of `text`. Runs fully in the browser, ~1 ms. */
    async predict(text) {
        const ids = encode(text, this.vocab);
        const input = new ort.Tensor('int64', BigInt64Array.from(ids), [1, 32]);
        const results = await this.session.run({ input });
        const logits = results.logits.data;
        const maxLogit = Math.max(...logits);
        const exps = Array.from(logits, (l) => Math.exp(l - maxLogit));
        const sum = exps.reduce((a, b) => a + b, 0);
        let best = 0;
        let bestProb = 0;
        for (let i = 0; i < exps.length; i++) {
            const p = exps[i] / sum;
            if (p > bestProb) {
                bestProb = p;
                best = i;
            }
        }
        const intent = (this.labels[String(best)] ?? 'unknown');
        return {
            intent,
            confidence: bestProb,
            isActionable: bestProb >= 0.7 && intent !== 'unknown',
        };
    }
}
//# sourceMappingURL=TinyIntentClassifier.js.map