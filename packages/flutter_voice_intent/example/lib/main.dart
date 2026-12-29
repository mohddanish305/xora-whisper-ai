import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_voice_intent/flutter_voice_intent.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

void main() => runApp(const VoiceIntentDemoApp());

class VoiceIntentDemoApp extends StatelessWidget {
  const VoiceIntentDemoApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Tiny Intent Voice Assistant',
      theme: ThemeData(useMaterial3: true, colorSchemeSeed: Colors.deepPurple),
      home: const DemoPage(),
    );
  }
}

/// Demo implementation of [DeviceActions].
///
/// Real in this demo: alarm list, timer countdown, stopwatch, clock,
/// weather via Open-Meteo. NOT real: opening apps (shows a message —
/// a real app would launch the app here) and calls (voice reply only;
/// an app cannot answer or cut a real phone call).
class DemoActions implements DeviceActions {
  final List<String> alarms = <String>[];
  Timer? _timer;
  int timerSecondsLeft = 0;
  final Stopwatch _stopwatch = Stopwatch();

  @override
  Future<void> setAlarm({required String time, String day = 'today'}) async {
    alarms.add('$time (${day == 'tomorrow' ? 'kal' : 'aaj'})');
  }

  @override
  Future<void> cancelAlarm() async {
    if (alarms.isNotEmpty) alarms.removeLast();
  }

  @override
  Future<void> setTimer(int minutes) async {
    _timer?.cancel();
    timerSecondsLeft = minutes * 60;
    _timer = Timer.periodic(const Duration(seconds: 1), (t) {
      timerSecondsLeft--;
      if (timerSecondsLeft <= 0) t.cancel();
    });
  }

  @override
  Future<void> startStopwatch() async => _stopwatch.start();

  @override
  Future<void> stopStopwatch() async => _stopwatch.stop();

  @override
  Future<void> openApp(String app) async {
    // Demo only: a real app launches the app / URL here.
  }

  String _two(int n) => n.toString().padLeft(2, '0');

  @override
  String get currentTime {
    final now = DateTime.now();
    return '${_two(now.hour)}:${_two(now.minute)}';
  }

  @override
  String get currentDate {
    final now = DateTime.now();
    return '${now.day}/${now.month}/${now.year}';
  }

  @override
  Future<String> getWeather(String? city) async {
    // Open-Meteo, no API key. Default: Delhi.
    final url = Uri.parse(
      'https://api.open-meteo.com/v1/forecast?latitude=28.61&longitude=77.20'
      '&current=temperature_2m,weather_code',
    );
    try {
      final res = await http.get(url).timeout(const Duration(seconds: 10));
      final json = jsonDecode(res.body) as Map<String, dynamic>;
      final temp = (json['current'] as Map)['temperature_2m'];
      return 'Delhi me abhi $temp degree hai.';
    } catch (_) {
      return 'Mausam nahi mil paya, internet check karo.';
    }
  }
}

class DemoPage extends StatefulWidget {
  const DemoPage({super.key});

  @override
  State<DemoPage> createState() => _DemoPageState();
}

class _DemoPageState extends State<DemoPage> {
  VoiceAssistant? _assistant;
  String _status = 'Model load ho raha hai...';
  String? _voiceNote;
  final _textController = TextEditingController();
  final _picker = ImagePicker();
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    _initAssistant();
  }

  Future<void> _initAssistant() async {
    try {
      final classifier = await TinyIntentClassifier.loadFromAssets();
      // Xora on-device, if its ONNX files were already downloaded
      // (ModelDownloader.downloadXoraOnnx). Otherwise the assistant
      // uses the phone's on-device speech recognition.
      Transcriber? xora;
      var xoraNote =
          'Xora on-device nahi hai — phone ki speech recognition use ho rahi hai.';
      try {
        final dir = await ModelDownloader().xoraOnnxDirIfDownloaded();
        if (dir != null) {
          xora = await XoraWhisperTranscriber.create(modelDir: dir.path);
          xoraNote = 'Xora Whisper AI on-device taiyaar hai (79.5 MB).';
        }
      } catch (e) {
        xoraNote = 'Xora load nahi hua: $e';
      }
      final assistant = VoiceAssistant(
        classifier: classifier,
        actions: DemoActions(),
        voice: VoiceChoice(gender: VoiceGender.female, language: 'hi-IN'),
        whisper: xora,
      );
      if (!mounted) return;
      setState(() {
        _assistant = assistant;
        _status = 'Taiyaar hai — mic dabao ya type karo.\n$xoraNote';
      });
    } on StateError catch (e) {
      if (!mounted) return;
      setState(() => _status = e.message);
    }
  }

  Future<void> _handleText(String text) async {
    if (_assistant == null || text.trim().isEmpty) return;
    setState(() => _busy = true);
    await _assistant!.handleText(text);
    if (mounted) setState(() => _busy = false);
  }

  Future<void> _listen() async {
    if (_assistant == null) return;
    setState(() => _busy = true);
    await _assistant!.listenAndHandle();
    if (mounted) setState(() => _busy = false);
  }

  Future<void> _pickImage({required bool describe}) async {
    if (_assistant == null) return;
    final picked = await _picker.pickImage(source: ImageSource.gallery);
    if (picked == null) return;
    setState(() => _busy = true);
    try {
      if (describe) {
        final desc = await _assistant!.describeImageAloud(picked.path);
        if (mounted) setState(() => _status = 'Photo: $desc');
      } else {
        final text = await _assistant!.readDocumentAloud(picked.path);
        if (mounted) {
          setState(
            () => _status = text.isEmpty
                ? 'Photo me koi text nahi mila — saaf photo lo, roshni achhi rakho.'
                : 'Document padh diya: $text',
          );
        }
      }
    } catch (e) {
      if (mounted) setState(() => _status = 'Error: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _setVoice(VoiceGender gender) async {
    if (_assistant == null) return;
    _assistant!.voice.gender = gender;
    // Apply once so the next reply uses the new voice.
    final picked = await _assistant!.applyVoice();
    if (!mounted) return;
    setState(() {
      _voiceNote = picked == null
          ? 'Is phone par gender wali awaaz nahi mili — pitch se adjust kiya hai.'
          : 'Awaaz: $picked';
    });
  }

  @override
  Widget build(BuildContext context) {
    final assistant = _assistant;
    return Scaffold(
      appBar: AppBar(title: const Text('Xora Voice Assistant')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            Text(_status),
            if (_voiceNote != null) Text(_voiceNote!),
            const SizedBox(height: 12),
            // Male / female voice toggle.
            SegmentedButton<VoiceGender>(
              segments: const [
                ButtonSegment(value: VoiceGender.female, label: Text('Female')),
                ButtonSegment(value: VoiceGender.male, label: Text('Male')),
              ],
              selected: <VoiceGender>{
                assistant?.voice.gender ?? VoiceGender.female,
              },
              onSelectionChanged: (s) => _setVoice(s.first),
            ),
            const SizedBox(height: 12),
            // Mic + type box.
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _textController,
                    decoration: const InputDecoration(
                      hintText: 'Command type karo...',
                      border: OutlineInputBorder(),
                    ),
                    onSubmitted: (t) {
                      _handleText(t);
                      _textController.clear();
                    },
                  ),
                ),
                const SizedBox(width: 8),
                IconButton.filled(
                  icon: const Icon(Icons.mic),
                  onPressed: _busy ? null : _listen,
                  tooltip: 'Bolo',
                ),
              ],
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    icon: const Icon(Icons.document_scanner),
                    label: const Text('Document padho'),
                    onPressed: _busy ? null : () => _pickImage(describe: false),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: OutlinedButton.icon(
                    icon: const Icon(Icons.image),
                    label: const Text('Yeh kya hai?'),
                    onPressed: _busy ? null : () => _pickImage(describe: true),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            if (_busy) const LinearProgressIndicator(),
            const SizedBox(height: 8),
            const Align(
              alignment: Alignment.centerLeft,
              child: Text(
                'History',
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
            ),
            Expanded(
              child: ListView.builder(
                itemCount: assistant?.history.length ?? 0,
                itemBuilder: (context, i) {
                  final e = assistant!.history[i];
                  return ListTile(
                    title: Text(e.userText),
                    subtitle: Text(e.reply),
                    trailing: Chip(
                      label: Text(
                        '${e.intent} ${(e.confidence * 100).toStringAsFixed(0)}%',
                      ),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    _assistant?.dispose();
    _textController.dispose();
    super.dispose();
  }
}
