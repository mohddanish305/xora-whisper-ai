import 'dart:typed_data';

import 'package:flutter_tts/flutter_tts.dart';

import 'document_reader.dart';
import 'image_describer.dart';
import 'slot_extractor.dart';
import 'tiny_intent_classifier.dart';
import 'voice_choice.dart';
import 'whisper_transcriber.dart';

/// One exchange with the assistant, for the history list.
class VoiceExchange {
  VoiceExchange({
    required this.userText,
    required this.intent,
    required this.confidence,
    required this.reply,
    this.slots = const Slots(),
  });

  final String userText;
  final String intent;
  final double confidence;
  final String reply;
  final Slots slots;
}

/// What the assistant should do with an intent.
/// The host app implements this: real alarm/timer/app actions live in
/// the app, not in the package. Call control is intentionally NOT here —
/// a browser/app cannot answer or cut a real phone call; the assistant
/// only replies by voice for call intents (same limit as the web demo).
abstract class DeviceActions {
  Future<void> setAlarm({required String time, String day = 'today'});
  Future<void> cancelAlarm();
  Future<void> setTimer(int minutes);
  Future<void> startStopwatch();
  Future<void> stopStopwatch();
  Future<void> openApp(String app);
  String get currentTime;
  String get currentDate;
  Future<String> getWeather(String? city);
}

/// The combined Tiny Intent Model as one object.
///
/// Flow: audio -> Xora Whisper AI (or HF Whisper / on-device speech)
///     -> text -> Tiny Intent v3 (96.2%) -> slots -> [DeviceActions]
///     + voice reply.
///
/// End-to-end accuracy measured on this pipeline (Colab, 2026-11-26):
/// 24/60 (40%) with fine-tuned Whisper-small + Tiny Intent v2 — wrong
/// on alarms with English numbers, dates heard as time, and end/mute/
/// hold calls heard as answer. The 60-command re-test with Xora
/// Whisper AI + Tiny Intent v3 is still pending; see the top-level
/// `packages/README.md`.
class VoiceAssistant {
  VoiceAssistant({
    required TinyIntentClassifier classifier,
    required DeviceActions actions,
    VoiceChoice? voice,
    Transcriber? whisper,
  })  : _classifier = classifier,
        _actions = actions,
        _voice = voice ?? VoiceChoice(),
        _whisper = whisper,
        _tts = FlutterTts();

  final TinyIntentClassifier _classifier;
  final DeviceActions _actions;
  final VoiceChoice _voice;
  final Transcriber? _whisper;
  final FlutterTts _tts;
  final DeviceSpeechTranscriber _deviceSpeech = DeviceSpeechTranscriber();

  VoiceChoice get voice => _voice;
  final List<VoiceExchange> history = <VoiceExchange>[];

  /// Applies the current [VoiceChoice] to the TTS engine.
  /// Returns the voice name actually selected, or `null` when the
  /// device has no gendered Indian voice and pitch-shifting is used.
  Future<String?> applyVoice() => _voice.applyTo(_tts);

  /// Speaks [text] with the chosen male/female Indian voice.
  Future<void> speak(String text) async {
    await _voice.applyTo(_tts);
    await _tts.speak(text);
  }

  Future<void> stopSpeaking() => _tts.stop();

  /// Listens once via the microphone (on-device speech recognition),
  /// then handles the recognised text. Returns the exchange, or null
  /// if nothing was heard.
  Future<VoiceExchange?> listenAndHandle() async {
    final text = await _deviceSpeech.listenOnce();
    if (text.isEmpty) return null;
    return handleText(text);
  }

  /// Transcribes WAV [audio] with Whisper (when configured) and handles it.
  Future<VoiceExchange?> handleAudio(List<int> audio) async {
    if (_whisper == null) {
      throw StateError(
        'No Whisper transcriber configured. Pass a WhisperTranscriber '
        'to VoiceAssistant, or use listenAndHandle() for on-device speech.',
      );
    }
    final text = await _whisper.transcribe(Uint8List.fromList(audio));
    if (text.isEmpty) return null;
    return handleText(text);
  }

  /// Runs text through Tiny Intent + slots + actions + spoken reply.
  Future<VoiceExchange> handleText(String text) async {
    final prediction = _classifier.predict(text);
    final slots = SlotExtractor.extract(text);
    final reply = await _runAction(prediction.intent, slots);
    final exchange = VoiceExchange(
      userText: text,
      intent: prediction.intent,
      confidence: prediction.confidence,
      reply: reply,
      slots: slots,
    );
    history.insert(0, exchange);
    await speak(reply);
    return exchange;
  }

  /// Runs the device action for an intent and returns the spoken reply.
  /// Gender-aware replies: "laga diya" (male) / "laga di" (female).
  Future<String> _runAction(String intent, Slots slots) async {
    final did = _voice.genderWord('diya', 'di');
    final raha = _voice.genderWord('raha', 'rahi');
    switch (intent) {
      case 'set_alarm':
        if (slots.time == null) {
          return 'Kis time ka alarm lagana hai? Time batao, jaise subah 6 baje.';
        }
        await _actions.setAlarm(time: slots.time!, day: slots.day ?? 'today');
        return 'Theek hai, ${slots.day == 'tomorrow' ? 'kal ' : ''}'
            '${slots.time} ka alarm laga $did.';
      case 'cancel_alarm':
        await _actions.cancelAlarm();
        return 'Alarm band kar $did.';
      case 'set_timer':
        final minutes = slots.minutes ?? 5;
        await _actions.setTimer(minutes);
        return '$minutes minute ka timer laga $did.';
      case 'start_stopwatch':
        await _actions.startStopwatch();
        return 'Stopwatch chalu kar $did.';
      case 'stop_stopwatch':
        await _actions.stopStopwatch();
        return 'Stopwatch band kar $did.';
      case 'get_time':
        return 'Abhi ${_actions.currentTime} baj $raha hain.';
      case 'get_date':
        return 'Aaj ${_actions.currentDate} hai.';
      case 'get_weather':
        final weather = await _actions.getWeather(slots.city);
        return weather;
      case 'open_app':
        final app = slots.app ?? 'youtube';
        await _actions.openApp(app);
        return '$app khol $did.';
      case 'answer_call':
        return 'Call utha $did, baat karo.';
      case 'reject_call':
      case 'end_call':
        return 'Call kaat $did.';
      case 'mute_call':
        return 'Call mute kar $did.';
      case 'hold_call':
        return 'Call hold par rakh $did.';
      case 'make_call':
        return slots.contact != null
            ? '${slots.contact} ko call laga $raha hun.'
            : 'Kisko call lagana hai? Naam batao.';
      case 'unknown':
      default:
        return 'Sorry, main samajh nahi paya. Phir se bolo, jaise '
            '"kal subah 6 baje alarm laga do".';
    }
  }

  /// Reads a document image aloud: OCR -> text -> speak.
  /// Returns the extracted text.
  Future<String> readDocumentAloud(String imagePath) async {
    final reader = DocumentReader();
    final text = await reader.readDocument(imagePath);
    if (text.trim().isEmpty) {
      const reply =
          'Is photo me koi text nahi mila. Saaf photo lo, roshni achhi rakho.';
      await speak(reply);
      return '';
    }
    await speak(text);
    return text;
  }

  /// Describes an image aloud: BLIP caption -> Hindi -> speak.
  /// Returns the Hindi description.
  Future<String> describeImageAloud(
    String imagePath, {
    ImageDescriber? describer,
  }) async {
    final d = describer ?? ImageDescriber();
    final hindi = await d.describeImageHindi(imagePath);
    await speak(hindi);
    return hindi;
  }

  void dispose() {
    _classifier.dispose();
    _tts.stop();
  }
}
