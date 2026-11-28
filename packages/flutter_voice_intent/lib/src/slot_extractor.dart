/// Regex slot extraction for the 16 intents.
///
/// This mirrors the slot logic of the Python demo (`voice_assistant.py`):
/// times like "6 baje" / "6:00", durations like "10 minute",
/// day words like "kal" (tomorrow), and app/contact names.
/// It is deliberately simple and deterministic — the neural model only
/// predicts the intent; slots come from these patterns.
class Slots {
  const Slots({
    this.time,
    this.day,
    this.minutes,
    this.app,
    this.contact,
    this.city,
  });

  /// "HH:MM" 24-hour string, e.g. "06:00".
  final String? time;

  /// "today" or "tomorrow".
  final String? day;

  /// Duration in minutes for timers.
  final int? minutes;

  /// App name for `open_app`, e.g. "youtube".
  final String? app;

  /// Contact name for call intents.
  final String? contact;

  /// City name for `get_weather`, e.g. "mumbai".
  final String? city;

  Map<String, String> toJson() {
    final out = <String, String>{};
    if (time != null) out['time'] = time!;
    if (day != null) out['day'] = day!;
    if (minutes != null) out['minutes'] = minutes.toString();
    if (app != null) out['app'] = app!;
    if (contact != null) out['contact'] = contact!;
    if (city != null) out['city'] = city!;
    return out;
  }
}

class SlotExtractor {
  static const List<String> knownApps = <String>[
    'youtube',
    'whatsapp',
    'instagram',
    'facebook',
    'gmail',
    'maps',
    'chrome',
    'camera',
    'gallery',
    'spotify',
    'telegram',
    'settings',
  ];

  static const List<String> knownCities = <String>[
    'mumbai',
    'delhi',
    'kolkata',
    'chennai',
    'bangalore',
    'bengaluru',
    'hyderabad',
    'pune',
    'jaipur',
    'lucknow',
    'patna',
    'bhopal',
    'indore',
    'ahmedabad',
    'surat',
    'kanpur',
    'nagpur',
    'goa',
    'shimla',
    'dehradun',
    'chandigarh',
    'amritsar',
    'varanasi',
    'agra',
    'meerut',
  ];

  static Slots extract(String text) {
    final lower = text.toLowerCase();
    return Slots(
      time: _extractTime(lower),
      day: _extractDay(lower),
      minutes: _extractMinutes(lower),
      app: _extractApp(lower),
      contact: _extractContact(text),
      city: _extractCity(lower),
    );
  }

  /// "mumbai me mausam" / "delhi me thand" -> "mumbai" / "delhi".
  static String? _extractCity(String lower) {
    final m = RegExp(
      r'([a-z\u0900-\u097f]+)\s+me\s+(mausam|thand|garmi|barish)',
    ).firstMatch(lower);
    if (m != null) return m.group(1);
    for (final city in knownCities) {
      if (lower.contains(city)) return city;
    }
    return null;
  }

  /// "6 baje", "subah 6 baje", "6:30", "6 30" -> "06:00" / "06:30".
  /// "subah" (morning) and "shaam" (evening) shift the hour.
  static String? _extractTime(String lower) {
    final m = RegExp(r'(\d{1,2})(?::|\s+)?(\d{2})?\s*(baje)?')
        .firstMatch(lower);
    if (m == null) return null;
    var hour = int.parse(m.group(1)!);
    final minute = m.group(2) != null ? int.parse(m.group(2)!) : 0;
    if (hour > 23 || minute > 59) return null;
    if (lower.contains('shaam') ||
        lower.contains('raat') ||
        lower.contains('evening') ||
        lower.contains('pm')) {
      if (hour < 12) hour += 12;
    }
    if (hour == 12 && (lower.contains('subah') || lower.contains('morning'))) {
      hour = 0;
    }
    return '${hour.toString().padLeft(2, '0')}:${minute.toString().padLeft(2, '0')}';
  }

  static String? _extractDay(String lower) {
    if (lower.contains('kal') || lower.contains('tomorrow')) {
      return 'tomorrow';
    }
    if (lower.contains('aaj') || lower.contains('today')) return 'today';
    return null;
  }

  /// "10 minute", "10 min", "5 minute ka timer" -> 10 / 5.
  static int? _extractMinutes(String lower) {
    final m = RegExp(r'(\d+)\s*(minute|min|mint)').firstMatch(lower);
    if (m == null) return null;
    return int.parse(m.group(1)!);
  }

  static String? _extractApp(String lower) {
    for (final app in knownApps) {
      if (lower.contains(app)) return app;
    }
    // "X khol do" — take the word before "khol".
    final m = RegExp(r'([a-z]+)\s+khol').firstMatch(lower);
    return m?.group(1);
  }

  /// "<name> ko call lagao" / "call <name> se" -> name.
  static String? _extractContact(String text) {
    final m = RegExp(
      r'([A-Za-z\u0900-\u097F]+)\s+ko\s+call',
      caseSensitive: false,
    ).firstMatch(text);
    return m?.group(1);
  }
}
