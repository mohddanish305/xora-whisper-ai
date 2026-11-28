import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:speech_to_text/speech_to_text.dart';

/// Listens to the user and returns text.
///
/// Three implementations, in priority order:
///
/// 1. [XoraWhisperTranscriber] — Xora Whisper AI (fine-tuned
///    Whisper-tiny Hindi, 79.5 MB) running fully on-device via
///    sherpa-onnx. The best option once the ONNX export exists (see
///    `training/convert_xora_to_onnx.ipynb`).
///
/// 2. [WhisperTranscriber] — sends 16 kHz mono WAV audio to the
///    fine-tuned model via the Hugging Face Inference API (the model
///    runs server-side). Set [modelId] to the uploaded repo id, e.g.
///    `mohddanish305/xora-whisper-ai`. Falls back to base
///    `openai/whisper-small` when the fine-tuned repo is not set yet.
///    Needs internet; no HF token is needed for a public model, but a
///    token is accepted for higher rate limits.
///
/// 3. [DeviceSpeechTranscriber] — the phone's built-in speech recognizer
///    (`speech_to_text`, hi-IN). Fully on-device/offline on most phones.
///    This is the default in [VoiceAssistant]: it works today, with no
///    server and no download, while Xora is the higher-accuracy
///    option when the user enables it.
abstract class Transcriber {
  /// Transcribes 16 kHz mono WAV [audio] bytes to text.
  Future<String> transcribe(Uint8List audio);
}

class WhisperTranscriber implements Transcriber {
  WhisperTranscriber({this.modelId = 'openai/whisper-small', this.hfToken});

  /// Hugging Face repo id. Default is the base model; change to the
  /// fine-tuned repo (`mohddanish305/xora-whisper-ai`) once uploaded.
  final String modelId;

  /// Optional Hugging Face token (higher rate limits). Never hard-code
  /// a real token in the app — pass it from secure storage.
  final String? hfToken;

  @override
  Future<String> transcribe(Uint8List audio) async {
    final headers = <String, String>{
      'Content-Type': 'audio/wav',
      if (hfToken != null && hfToken!.isNotEmpty)
        'Authorization': 'Bearer $hfToken',
    };
    final res = await http
        .post(
          Uri.parse(
            'https://router.huggingface.co/hf-inference/models/$modelId',
          ),
          headers: headers,
          body: audio,
        )
        .timeout(const Duration(seconds: 60));
    if (res.statusCode != 200) {
      throw HttpException(
        'Whisper transcription failed: HTTP ${res.statusCode} — ${res.body}',
      );
    }
    final json = jsonDecode(res.body) as Map<String, dynamic>;
    return (json['text'] as String? ?? '').trim();
  }
}

/// On-device speech recognition via the `speech_to_text` plugin.
/// Listens through the microphone and returns the recognised text.
/// This is NOT [Transcriber.transcribe] (it needs live mic input, not
/// a WAV byte buffer) — see [listenOnce].
class DeviceSpeechTranscriber {
  DeviceSpeechTranscriber({this.localeId = 'hi-IN'});

  /// 'hi-IN' by default; use 'en-IN' for Indian English.
  final String localeId;

  final SpeechToText _speech = SpeechToText();

  Future<bool> get isAvailable async {
    final ok = await _speech.initialize();
    return ok && _speech.isAvailable;
  }

  /// Listens once until the user stops speaking (or [timeout] elapses)
  /// and returns the recognised text, or an empty string on failure.
  Future<String> listenOnce({
    Duration timeout = const Duration(seconds: 10),
  }) async {
    if (!await isAvailable) return '';
    var result = '';
    await _speech.listen(
      listenOptions: SpeechListenOptions(
        localeId: localeId,
        listenFor: timeout,
        pauseFor: const Duration(seconds: 2),
      ),
      onResult: (r) {
        if (r.recognizedWords.isNotEmpty) result = r.recognizedWords;
      },
    );
    // Wait until listening stops.
    while (_speech.isListening) {
      await Future<void>.delayed(const Duration(milliseconds: 200));
    }
    return result.trim();
  }

  Future<void> stop() => _speech.stop();
}
