import 'dart:io';
import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;

import 'whisper_transcriber.dart';

/// Xora Whisper AI — the user's own fine-tuned Whisper-tiny for Hindi.
///
/// Trained on Kaggle (GPU T4 x2, 5 epochs, FLEURS hi_in, lr 1e-5,
/// batch 8x2, fp16) from `openai/whisper-tiny` (39M params).
///
/// Measured on Kaggle, full 418-sample FLEURS hi_in test set
/// (benchmark notebook `benchmark-xora-whisper`, 2026-11-28):
/// - base whisper-tiny WER **261.7%**, fine-tuned **68.1%**
///   (first 100 samples: 273.0% -> 64.7%, matching Version 5)
/// - avg latency **0.77 s** per sample (base: 1.09 s)
/// - total fp16 size **79.5 MB** — under the 100 MB limit.
///
/// Honest caveat: 68.1% WER is much worse than the fine-tuned
/// Whisper-small's 31.1% (926 MB). That is the under-100 MB trade-off.
/// On short voice commands the real-world accuracy is better than on
/// FLEURS read speech — the 60-command end-to-end test is the real check.
class XoraModel {
  const XoraModel._();

  /// Display name of the model.
  static const String name = 'Xora Whisper AI';

  /// Hugging Face repo id for the fine-tuned model (upload first —
  /// see `ModelDownloader.downloadXora`). Until it exists, the
  /// Hugging Face Inference API path uses the base model instead.
  static const String hfRepoId = 'mohddanish305/xora-whisper-ai';

  /// Hugging Face repo id for the sherpa-onnx ONNX export
  /// (encoder/decoder + tokens.txt). Produced by the conversion
  /// notebook `training/convert_xora_to_onnx.ipynb`.
  static const String hfOnnxRepoId = 'mohddanish305/xora-whisper-ai-onnx';

  /// Base URL for the safetensors model files on Hugging Face.
  static const String hfBaseUrl =
      'https://huggingface.co/$hfRepoId/resolve/main/';

  /// Base URL for the sherpa-onnx ONNX files on Hugging Face.
  static const String hfOnnxBaseUrl =
      'https://huggingface.co/$hfOnnxRepoId/resolve/main/';

  /// Total fp16 size in MB (model.safetensors 75.54 MB + tokenizer
  /// 3.93 MB + small configs). Verified on Kaggle, 2026-11-28.
  static const double sizeMb = 79.5;

  /// The 7 files of the fine-tuned model (Kaggle Output
  /// `model_whisper_tiny/whisper-tiny-hindi-final/`).
  static const List<String> files = <String>[
    'config.json',
    'generation_config.json',
    'model.safetensors',
    'preprocessor_config.json',
    'processor_config.json',
    'tokenizer.json',
    'tokenizer_config.json',
  ];

  /// The 3 files of the sherpa-onnx ONNX export (int8).
  /// Produced by `training/convert_xora_to_onnx.ipynb`.
  static const List<String> onnxFiles = <String>[
    'encoder.int8.onnx',
    'decoder.int8.onnx',
    'tokens.txt',
  ];

  /// Measured benchmark numbers (full 418-sample FLEURS test).
  static const double werPercent = 68.1;
  static const double baseWerPercent = 261.7;
  static const double latencySeconds = 0.77;
}

/// On-device transcription with Xora Whisper AI via sherpa-onnx.
///
/// Loads the ONNX export (`encoder.int8.onnx`, `decoder.int8.onnx`,
/// `tokens.txt` — see [XoraModel.onnxFiles]) from a local directory
/// (downloaded by [ModelDownloader.downloadXoraOnnx]) and transcribes
/// fully offline on the phone. Android and iOS.
///
/// This implements [Transcriber], so it plugs straight into
/// [VoiceAssistant] as the `whisper` argument:
///
/// ```dart
/// final xora = await XoraWhisperTranscriber.create(modelDir: dir.path);
/// final assistant = VoiceAssistant(
///   classifier: classifier,
///   actions: MyDeviceActions(),
///   whisper: xora,
/// );
/// final exchange = await assistant.handleAudio(wavBytes);
/// ```
///
/// The ONNX files do NOT exist yet — run the conversion notebook
/// `training/convert_xora_to_onnx.ipynb` (Colab/Kaggle) on the
/// fine-tuned safetensors model first, then upload the 3 files to
/// Hugging Face (`mohddanish305/xora-whisper-ai-onnx`) so
/// [ModelDownloader.downloadXoraOnnx] can fetch them. Until then,
/// use [WhisperTranscriber] (Hugging Face Inference API) or the
/// phone's built-in speech recognition as the listening path.
class XoraWhisperTranscriber implements Transcriber {
  XoraWhisperTranscriber._(this._recognizer);

  final sherpa.OfflineRecognizer _recognizer;

  static bool _bindingsInitialized = false;

  /// Creates the transcriber from a directory holding the 3 ONNX
  /// files ([XoraModel.onnxFiles]). [language] is the Whisper
  /// language code — `'hi'` for Hindi.
  ///
  /// Throws [StateError] with a clear message when a file is missing.
  static Future<XoraWhisperTranscriber> create({
    required String modelDir,
    String language = 'hi',
    int numThreads = 2,
  }) async {
    final encoder = '$modelDir/encoder.int8.onnx';
    final decoder = '$modelDir/decoder.int8.onnx';
    final tokens = '$modelDir/tokens.txt';
    for (final entry in <String, String>{
      'encoder.int8.onnx': encoder,
      'decoder.int8.onnx': decoder,
      'tokens.txt': tokens,
    }.entries) {
      if (!await File(entry.value).exists()) {
        throw StateError(
          'Xora ONNX file missing: ${entry.key} not found in $modelDir. '
          'Run training/convert_xora_to_onnx.ipynb first, then '
          'ModelDownloader.downloadXoraOnnx().',
        );
      }
    }
    if (!_bindingsInitialized) {
      sherpa.initBindings();
      _bindingsInitialized = true;
    }
    final whisper = sherpa.OfflineWhisperModelConfig(
      encoder: encoder,
      decoder: decoder,
      language: language,
      task: 'transcribe',
    );
    final model = sherpa.OfflineModelConfig(
      whisper: whisper,
      tokens: tokens,
      modelType: 'whisper',
      numThreads: numThreads,
    );
    final recognizer = sherpa.OfflineRecognizer(
      sherpa.OfflineRecognizerConfig(model: model),
    );
    return XoraWhisperTranscriber._(recognizer);
  }

  /// Transcribes 16 kHz mono WAV [audio] bytes to text, fully on-device.
  ///
  /// The audio must be a 16-bit PCM WAV file (the format
  /// `WhisperTranscriber` and the example app's recorder produce).
  /// Longer than 30 s is trimmed to 30 s, matching Whisper's limit.
  @override
  Future<String> transcribe(Uint8List audio) async {
    final samples = _decodeWav16kMono(audio);
    final stream = _recognizer.createStream();
    try {
      stream.acceptWaveform(samples: samples, sampleRate: 16000);
      _recognizer.decode(stream);
      return _recognizer.getResult(stream).text.trim();
    } finally {
      stream.free();
    }
  }

  /// Frees the native recognizer. Call when the transcriber is no
  /// longer needed (e.g. in your app's `dispose()`).
  void dispose() => _recognizer.free();

  /// Decodes a 16-bit PCM mono WAV file to float samples in [-1, 1],
  /// trimmed to 30 seconds at 16 kHz. Throws [FormatException] for
  /// anything that is not 16-bit PCM mono WAV.
  static Float32List _decodeWav16kMono(Uint8List bytes) {
    if (bytes.length < 44 ||
        String.fromCharCodes(bytes.sublist(0, 4)) != 'RIFF' ||
        String.fromCharCodes(bytes.sublist(8, 12)) != 'WAVE') {
      throw const FormatException(
        'Audio must be a WAV file (16 kHz mono 16-bit PCM).',
      );
    }
    // Find the fmt and data chunks (skip any extra chunks).
    var offset = 12;
    var audioFormat = -1;
    var numChannels = -1;
    var sampleRate = -1;
    var bitsPerSample = -1;
    var dataOffset = -1;
    var dataLength = 0;
    while (offset + 8 <= bytes.length) {
      final id = String.fromCharCodes(bytes.sublist(offset, offset + 4));
      final size = ByteData.view(
        bytes.buffer,
        bytes.offsetInBytes + offset + 4,
        4,
      ).getUint32(0, Endian.little);
      if (id == 'fmt ') {
        final fmt = ByteData.view(
          bytes.buffer,
          bytes.offsetInBytes + offset + 8,
          16,
        );
        audioFormat = fmt.getUint16(0, Endian.little);
        numChannels = fmt.getUint16(2, Endian.little);
        sampleRate = fmt.getUint32(4, Endian.little);
        bitsPerSample = fmt.getUint16(14, Endian.little);
      } else if (id == 'data') {
        dataOffset = offset + 8;
        dataLength = size;
        break;
      }
      offset += 8 + size + (size % 2);
    }
    if (audioFormat != 1 ||
        numChannels != 1 ||
        sampleRate != 16000 ||
        bitsPerSample != 16 ||
        dataOffset < 0) {
      throw const FormatException(
        'Audio must be 16 kHz mono 16-bit PCM WAV '
        '(format=1, channels=1, sampleRate=16000, bits=16).',
      );
    }
    final sampleCount = dataLength ~/ 2;
    const maxSamples = 16000 * 30;
    final take = sampleCount > maxSamples ? maxSamples : sampleCount;
    final data = ByteData.view(
      bytes.buffer,
      bytes.offsetInBytes + dataOffset,
      take * 2,
    );
    final out = Float32List(take);
    for (var i = 0; i < take; i++) {
      out[i] = data.getInt16(i * 2, Endian.little) / 32768.0;
    }
    return out;
  }
}
