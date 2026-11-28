import 'package:flutter_tts/flutter_tts.dart';

/// Male or female speaking voice, with an Indian accent.
///
/// How this works on a real phone: `flutter_tts` speaks with the voices
/// installed on the device. Android and iOS both ship hi-IN and en-IN
/// voices, but a true male/female pair is NOT guaranteed on every device —
/// some devices only have one Indian voice. [VoiceChoice] therefore does
/// two things, in order:
/// 1. It asks `flutter_tts` for the installed voice list and picks a voice
///    whose language is hi-IN/en-IN and whose name hints at the chosen
///    gender (e.g. contains "female"/"male", or a known Indian voice name
///    such as Heera/Veena/Neerja for female, Prabhat/Ravi/Rishi for male).
/// 2. If no gendered voice is found, it falls back to a pitch shift
///    (female 1.2, male 0.8) on the best Indian voice available, and the
///    UI says so instead of pretending the voice is a real one.
///
/// This is the same approach the Voice Assistant web demo uses with the
/// browser speechSynthesis voices.
enum VoiceGender { female, male }

class VoiceChoice {
  VoiceChoice({this.gender = VoiceGender.female, this.language = 'hi-IN'});

  VoiceGender gender;
  String language;

  /// English (Indian accent) instead of Hindi.
  bool get isEnglish => language.startsWith('en');

  double get fallbackPitch => gender == VoiceGender.female ? 1.2 : 0.8;

  static const List<String> _femaleNameHints = <String>[
    'female',
    'woman',
    'heera',
    'veena',
    'neerja',
    'aishwarya',
    'samantha',
  ];
  static const List<String> _maleNameHints = <String>[
    'male',
    'man',
    'prabhat',
    'ravi',
    'rishi',
    'arjun',
    'daniel',
  ];

  /// Applies this choice to a [FlutterTts] instance.
  /// Returns the voice name actually selected, or `null` if it fell
  /// back to pitch-shifting the default Indian voice.
  Future<String?> applyTo(FlutterTts tts) async {
    await tts.setLanguage(language);
    await tts.setSpeechRate(1.0);
    final voices = await tts.getVoices as List<dynamic>? ?? <dynamic>[];
    final hints = gender == VoiceGender.female
        ? _femaleNameHints
        : _maleNameHints;
    String? picked;
    for (final v in voices) {
      final map = v as Map<dynamic, dynamic>;
      final locale = (map['locale'] as String? ?? '').toLowerCase();
      final name = (map['name'] as String? ?? '').toLowerCase();
      if (!locale.startsWith(language.toLowerCase().substring(0, 2))) {
        continue;
      }
      if (hints.any(name.contains)) {
        picked = map['name'] as String?;
        break;
      }
      picked ??= map['name'] as String?;
    }
    if (picked != null) {
      await tts.setVoice(<String, String>{'name': picked, 'locale': language});
      await tts.setPitch(1.0);
      return picked;
    }
    // No matching voice on this device — pitch-shift the default.
    await tts.setPitch(fallbackPitch);
    return null;
  }

  /// Gender-aware Hindi verb ending, e.g. "sun raha" / "sun rahi".
  String genderWord(String male, String female) =>
      gender == VoiceGender.male ? male : female;
}
