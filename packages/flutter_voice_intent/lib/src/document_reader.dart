import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

/// Reads a document / text image aloud.
///
/// On-device OCR via Google ML Kit Text Recognition — it recognises
/// Devanagari + Latin on-device, free, no server. This is the phone
/// equivalent of the Python prototype (`image_reader.py`), which used
/// Tesseract 5.3.4 `hin+eng` and read a clean Hindi+English test image
/// almost perfectly (3 of 4 lines exact; "123" read as "23").
/// Real phone photos (skew, shadows, handwriting) will be worse —
/// the caller should show a "retake / brighter photo" hint when
/// [readDocument] returns very little text.
class DocumentReader {
  DocumentReader({
    TextRecognitionScript script = TextRecognitionScript.devanagiri,
  }) : _script = script;

  final TextRecognitionScript _script;

  /// Extracts text from [imagePath] (Hindi + English).
  /// Returns plain text, lines joined with `\n`. Empty string when
  /// no text was found.
  Future<String> readDocument(String imagePath) async {
    final recognizer = TextRecognizer(script: _script);
    try {
      final inputImage = InputImage.fromFilePath(imagePath);
      final result = await recognizer.processImage(inputImage);
      return _clean(result.text);
    } finally {
      await recognizer.close();
    }
  }

  /// Extracts text with the Latin script recognizer instead
  /// (use when the image is English-only and Devanagari gives nothing).
  Future<String> readDocumentLatin(String imagePath) async {
    final recognizer = TextRecognizer(script: TextRecognitionScript.latin);
    try {
      final result = await recognizer.processImage(
        InputImage.fromFilePath(imagePath),
      );
      return _clean(result.text);
    } finally {
      await recognizer.close();
    }
  }

  static String _clean(String text) {
    final lines = text
        .split('\n')
        .map((l) => l.trim())
        .where((l) => l.isNotEmpty);
    return lines.join('\n');
  }
}
