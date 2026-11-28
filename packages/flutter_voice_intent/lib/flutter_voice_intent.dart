/// flutter_voice_intent — offline on-device voice commands.
///
/// Pipeline: audio -> Xora Whisper AI (Hindi, fine-tuned) -> Tiny
/// Intent v3 (96.2% test accuracy) -> device action + spoken reply
/// (hi-IN / en-IN, male or female voice). Images go through OCR (read
/// aloud) or BLIP captioning (describe aloud).
library;

export 'src/document_reader.dart';
export 'src/image_describer.dart';
export 'src/model_downloader.dart';
export 'src/slot_extractor.dart';
export 'src/tiny_intent_classifier.dart';
export 'src/voice_assistant.dart';
export 'src/voice_choice.dart';
export 'src/whisper_transcriber.dart';
export 'src/xora_whisper.dart';
