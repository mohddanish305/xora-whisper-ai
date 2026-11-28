import 'dart:io';

import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import 'xora_whisper.dart';

/// Downloads large models on first run instead of bundling them.
///
/// Bundled (in `assets/`, ~10 KB total):
/// - `vocab.json`, `labels.json` — the Tiny Intent v3 tokenizer +
///   labels (608 words).
///
/// Downloaded on first run (NOT bundled — too big for a pub.dev
/// package, and they change when the model is retrained):
/// - **Xora Whisper AI** (fine-tuned Whisper-tiny Hindi, **79.5 MB**
///   fp16) — the 7 safetensors files from Hugging Face
///   (`mohddanish305/xora-whisper-ai`). Set [xoraModelUrl] to the repo
///   URL once the folder is uploaded (see the top-level
///   `packages/README.md`).
/// - **Xora ONNX export** (`encoder.int8.onnx`, `decoder.int8.onnx`,
///   `tokens.txt`) — the sherpa-onnx files that
///   [XoraWhisperTranscriber] runs on-device. Produced by the
///   conversion notebook `training/convert_xora_to_onnx.ipynb`, then
///   uploaded to Hugging Face (`mohddanish305/xora-whisper-ai-onnx`).
///   Set [xoraOnnxUrl] to that repo URL.
/// - Xenova BLIP captioning ONNX (quantised encoder + decoder),
///   ~100-200 MB, cached for future on-device image description. The
///   current [ImageDescriber] uses the Hugging Face Inference API
///   instead; these files are downloaded now so the on-device decoder
///   can be wired later without another download step.
///
/// All downloads are resumable in the simple sense that a failed
/// download leaves no partial file behind (the temp file is deleted
/// on error).
class ModelDownloader {
  ModelDownloader({
    this.xoraModelUrl = XoraModel.hfBaseUrl,
    this.xoraOnnxUrl = XoraModel.hfOnnxBaseUrl,
    this.blipModelUrl = _kBlipXenova,
  });

  /// Base URL for the Xora Whisper AI safetensors files. Until the
  /// model is uploaded to Hugging Face, [downloadXora] throws a clear
  /// error instead of downloading from a dead link.
  final String xoraModelUrl;

  /// Base URL for the Xora sherpa-onnx ONNX files. Until the
  /// conversion notebook has run and the files are uploaded,
  /// [downloadXoraOnnx] throws a clear error instead of downloading
  /// from a dead link.
  final String xoraOnnxUrl;

  /// Base URL for the Xenova BLIP ONNX files.
  final String blipModelUrl;

  static const String _kBlipXenova =
      'https://huggingface.co/Xenova/blip-image-captioning-base/resolve/main/onnx/';

  Future<Directory> get _modelsDir async {
    final docs = await getApplicationDocumentsDirectory();
    final dir = Directory('${docs.path}/voice_intent_models');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  /// Downloads the Xora Whisper AI safetensors files (79.5 MB) into
  /// the app's documents directory. Returns the directory holding
  /// the model. Throws [StateError] while the model is not uploaded
  /// to Hugging Face yet.
  Future<Directory> downloadXora({
    void Function(int received, int? total)? onProgress,
  }) async {
    final dir = Directory('${(await _modelsDir).path}/xora-whisper-ai');
    if (!await dir.exists()) await dir.create(recursive: true);
    for (final file in XoraModel.files) {
      final target = File('${dir.path}/$file');
      if (await target.exists()) continue;
      await _download('$xoraModelUrl$file', target, onProgress);
    }
    return dir;
  }

  /// Returns the Xora ONNX directory if all 3 files are already
  /// downloaded, otherwise `null` (nothing is downloaded here — use
  /// [downloadXoraOnnx] for that).
  Future<Directory?> xoraOnnxDirIfDownloaded() async {
    final dir = Directory('${(await _modelsDir).path}/xora-whisper-onnx');
    for (final file in XoraModel.onnxFiles) {
      if (!await File('${dir.path}/$file').exists()) return null;
    }
    return dir;
  }

  /// Downloads the Xora sherpa-onnx ONNX files (encoder/decoder +
  /// tokens.txt) into the app's documents directory. Returns the
  /// directory holding them — pass it to
  /// `XoraWhisperTranscriber.create(modelDir: dir.path)`.
  /// Throws [StateError] while the conversion has not run or the
  /// files are not uploaded to Hugging Face yet.
  Future<Directory> downloadXoraOnnx({
    void Function(int received, int? total)? onProgress,
  }) async {
    final dir = Directory('${(await _modelsDir).path}/xora-whisper-onnx');
    if (!await dir.exists()) await dir.create(recursive: true);
    for (final file in XoraModel.onnxFiles) {
      final target = File('${dir.path}/$file');
      if (await target.exists()) continue;
      await _download('$xoraOnnxUrl$file', target, onProgress);
    }
    return dir;
  }

  /// Downloads the Xenova BLIP quantised ONNX files (encoder + decoder)
  /// for future on-device image description. Returns the directory.
  /// The current ImageDescriber uses the HF Inference API; these files
  /// are cached here so the on-device path needs no re-download later.
  Future<Directory> downloadBlipOnnx({
    void Function(int received, int? total)? onProgress,
  }) async {
    final dir = Directory('${(await _modelsDir).path}/blip-onnx');
    if (!await dir.exists()) await dir.create(recursive: true);
    const files = <String>[
      'encoder_model_quantized.onnx',
      'decoder_model_merged_quantized.onnx',
    ];
    for (final file in files) {
      final target = File('${dir.path}/$file');
      if (await target.exists()) continue;
      await _download('$blipModelUrl$file', target, onProgress);
    }
    return dir;
  }

  Future<void> _download(
    String url,
    File target,
    void Function(int, int?)? onProgress,
  ) async {
    final tmp = File('${target.path}.part');
    try {
      final request = await http.Client().send(
        http.Request('GET', Uri.parse(url)),
      );
      if (request.statusCode != 200) {
        throw HttpException(
          'Download failed: HTTP ${request.statusCode} for $url',
        );
      }
      final sink = tmp.openWrite();
      var received = 0;
      await for (final chunk in request.stream) {
        received += chunk.length;
        sink.add(chunk);
        onProgress?.call(received, request.contentLength);
      }
      await sink.close();
      await tmp.rename(target.path);
    } catch (_) {
      if (await tmp.exists()) await tmp.delete();
      rethrow;
    }
  }
}
