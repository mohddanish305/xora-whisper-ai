import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

/// Describes what is in a picture, in Hindi.
///
/// How it works: the image is sent to the BLIP image-captioning model
/// (`Salesforce/blip-image-captioning-base`, the same model the Python
/// prototype `image_reader.py` used — it correctly captioned a dog photo
/// as "a dog sitting in a field of flowers"). The English caption is then
/// translated to Hindi with `Helsinki-NLP/opus-mt-en-hi` (the prototype
/// verified: "एक कुत्ता फूल के मैदान में बैठा है"). Both calls go through
/// the Hugging Face Inference API, so no 945 MB model is bundled in the
/// app and no model runs on the phone.
///
/// On-device alternative (not wired yet): [ModelDownloader.downloadBlipOnnx]
/// caches the Xenova quantised BLIP ONNX encoder/decoder (~100-200 MB)
/// in the app directory. Wiring full on-device BLIP decoding (encoder
/// session + greedy decoder loop + WordPiece tokenizer) is the next step
/// after this release — the API path below works today and is what the
/// example app uses.
class ImageDescriber {
  ImageDescriber({this.hfToken});

  /// Optional Hugging Face token (higher rate limits). Never hard-code
  /// a real token in the app — pass it from secure storage.
  final String? hfToken;

  Map<String, String> get _headers => <String, String>{
        if (hfToken != null && hfToken!.isNotEmpty)
          'Authorization': 'Bearer $hfToken',
      };

  Future<String> _hfInference(String model, List<int> bytes) async {
    final res = await http
        .post(
          Uri.parse('https://router.huggingface.co/hf-inference/models/$model'),
          headers: _headers,
          body: bytes,
        )
        .timeout(const Duration(seconds: 60));
    if (res.statusCode != 200) {
      throw HttpException(
        'Image description failed ($model): HTTP ${res.statusCode} — ${res.body}',
      );
    }
    final json = jsonDecode(res.body);
    if (json is List && json.isNotEmpty) {
      return (json.first['generated_text'] as String? ?? '').trim();
    }
    if (json is Map<String, dynamic>) {
      return (json['generated_text'] as String? ?? '').trim();
    }
    return '';
  }

  /// Describes [imagePath] in English (BLIP caption).
  Future<String> describeImage(String imagePath) async {
    final bytes = await File(imagePath).readAsBytes();
    final caption = await _hfInference(
      'Salesforce/blip-image-captioning-base',
      bytes,
    );
    if (caption.isEmpty) {
      throw const FormatException('BLIP returned an empty caption.');
    }
    return caption;
  }

  /// Describes [imagePath] in Hindi (BLIP caption -> MarianMT Hindi).
  /// Falls back to the English caption when translation fails —
  /// it never invents a description.
  Future<String> describeImageHindi(String imagePath) async {
    final captionEn = await describeImage(imagePath);
    try {
      final res = await http
          .post(
            Uri.parse(
              'https://router.huggingface.co/hf-inference/models/'
              'Helsinki-NLP/opus-mt-en-hi',
            ),
            headers: <String, String>{
              ..._headers,
              'Content-Type': 'application/json',
            },
            body: jsonEncode(<String, String>{'inputs': captionEn}),
          )
          .timeout(const Duration(seconds: 60));
      if (res.statusCode == 200) {
        final json = jsonDecode(res.body);
        if (json is List && json.isNotEmpty) {
          final hindi =
              (json.first['translation_text'] as String? ?? '').trim();
          if (hindi.isNotEmpty) return hindi;
        }
      }
    } catch (_) {
      // Fall through to the English caption.
    }
    return captionEn;
  }
}
