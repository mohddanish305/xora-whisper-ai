import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:onnxruntime/onnxruntime.dart';

/// The 16 intents of the Tiny Intent Model v3.
const List<String> kIntents = <String>[
  'answer_call',
  'cancel_alarm',
  'end_call',
  'get_date',
  'get_time',
  'get_weather',
  'hold_call',
  'make_call',
  'mute_call',
  'open_app',
  'reject_call',
  'set_alarm',
  'set_timer',
  'start_stopwatch',
  'stop_stopwatch',
  'unknown',
];

/// Result of one intent prediction.
class IntentPrediction {
  const IntentPrediction({required this.intent, required this.confidence});

  /// Intent name, e.g. `set_alarm`.
  final String intent;

  /// Softmax probability of the winning intent, 0.0 – 1.0.
  final double confidence;

  /// The fallback rule from the training notebook: below 0.70 confidence,
  /// or `unknown`, never run a device action — send to a cloud fallback.
  bool get isActionable => confidence >= 0.70 && intent != 'unknown';
}

/// Tiny Intent v3 — a 1.14M-parameter CNN exported to ONNX int8 (1.10 MB).
///
/// Test accuracy 96.2% (476 rows, unchanged test set, v3 — beats v2's
/// 95.4%). Tokenizer is the exact one from training: lowercase,
/// word-level, regex `[\u0900-\u097F]+|[a-z0-9]+`, `<pad>` = 0,
/// `<unk>` = 1, fixed input length 32, int64 tensor named `input`,
/// output `logits`.
///
/// The ONNX file itself is NOT bundled in git (see
/// `assets/README_ASSETS.md`): copy `intent_model_int8.onnx` from
/// Google Drive (`MyDrive/voice_command_ai/model_v3/`) into `assets/`
/// and uncomment it in `pubspec.yaml`. `vocab.json` and `labels.json`
/// ARE bundled — they were rebuilt from the training data with the
/// notebook's exact algorithm and verified against the Drive copies
/// (vocab.json 9,530 bytes, 608 words; labels.json 308 bytes).
class TinyIntentClassifier {
  TinyIntentClassifier._({
    required OrtSession session,
    required Map<String, int> vocab,
    required Map<int, String> labels,
  })  : _session = session,
        _vocab = vocab,
        _labels = labels;

  static const int maxLen = 32;
  static const String _inputName = 'input';
  static const String _outputName = 'logits';

  final OrtSession _session;
  final Map<String, int> _vocab;
  final Map<int, String> _labels;

  bool _disposed = false;

  /// Loads vocab + labels from assets and the ONNX model from [modelBytes].
  ///
  /// Pass the model bytes from `rootBundle.load('assets/intent_model_int8.onnx')`
  /// (see [loadFromAssets]), or load them from a downloaded file.
  static Future<TinyIntentClassifier> load({
    required Uint8List modelBytes,
    AssetBundle? bundle,
  }) async {
    final assets = bundle ?? rootBundle;
    final vocabJson = await assets.loadString('assets/vocab.json');
    final labelsJson = await assets.loadString('assets/labels.json');
    final vocab = (jsonDecode(vocabJson) as Map<String, dynamic>).map(
      (k, v) => MapEntry(k, (v as num).toInt()),
    );
    final labels = (jsonDecode(labelsJson) as Map<String, dynamic>).map(
      (k, v) => MapEntry(int.parse(k), v as String),
    );

    OrtEnv.instance.init();
    final session = OrtSession.fromBuffer(modelBytes, OrtSessionOptions());
    return TinyIntentClassifier._(
      session: session,
      vocab: vocab,
      labels: labels,
    );
  }

  /// Convenience loader that reads the model from the app assets.
  /// Throws a clear error if the model file was not copied into assets yet.
  static Future<TinyIntentClassifier> loadFromAssets({
    AssetBundle? bundle,
  }) async {
    final assets = bundle ?? rootBundle;
    late final ByteData data;
    try {
      data = await assets.load('assets/intent_model_int8.onnx');
    } on FlutterError {
      throw StateError(
        'intent_model_int8.onnx is missing from assets. Copy it from '
        'Google Drive (MyDrive/voice_command_ai/model_v3/) into '
        'flutter_voice_intent/assets/ and uncomment it in pubspec.yaml. '
        'See assets/README_ASSETS.md.',
      );
    }
    return load(modelBytes: data.buffer.asUint8List(), bundle: assets);
  }

  /// Same tokenizer as the training notebook.
  static List<String> tokenize(String text) {
    return RegExp(r'[\u0900-\u097F]+|[a-z0-9]+')
        .allMatches(text.toLowerCase())
        .map((m) => m.group(0)!)
        .toList();
  }

  List<int> _encode(String text) {
    final ids = tokenize(text).map((w) => _vocab[w] ?? 1).take(maxLen).toList();
    while (ids.length < maxLen) {
      ids.add(0);
    }
    return ids;
  }

  /// Predicts the intent of [text]. Runs fully on-device, ~1 ms.
  IntentPrediction predict(String text) {
    if (_disposed) throw StateError('TinyIntentClassifier is disposed');
    final ids = _encode(text);
    final input = OrtValueTensor.createTensorWithDataList(
      Int64List.fromList(ids),
      <int>[1, maxLen],
    );
    final outputs = _session.run(
      OrtRunOptions(),
      <String, OrtValue>{_inputName: input},
      <String>[_outputName],
    );
    final tensor = outputs[0]! as OrtValueTensor;
    // Output shape is [1, 16] float32, returned as List<List<double>>.
    final rows = tensor.value as List;
    final logits = (rows.first as List)
        .map((v) => (v as num).toDouble())
        .toList(growable: false);
    final maxLogit = logits.reduce(math.max);
    final exps = logits.map((l) => math.exp(l - maxLogit)).toList();
    final sum = exps.reduce((a, b) => a + b);
    var best = 0;
    var bestProb = 0.0;
    for (var i = 0; i < exps.length; i++) {
      final p = exps[i] / sum;
      if (p > bestProb) {
        bestProb = p;
        best = i;
      }
    }
    return IntentPrediction(
      intent: _labels[best] ?? 'unknown',
      confidence: bestProb,
    );
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _session.release();
  }
}
