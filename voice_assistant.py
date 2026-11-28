#!/usr/bin/env python3
"""
Voice Assistant — bol ke command do, awaaz me jawab pao.
Uses the v2 Tiny Intent Model (ONNX int8, 95.4% test accuracy).

Flow:  Mic -> Speech-to-Text -> ONNX intent + slots -> Hinglish reply -> Text-to-Speech

Setup (PC):
  pip install onnxruntime numpy SpeechRecognition gTTS playsound PyAudio
  # Mic ke liye PyAudio chahiye. Agar mic nahi hai, to --text se type karke test karo.
  # Model files Drive se download karo (MyDrive/voice_command_ai/model_v2/):
  #   intent_model_int8.onnx, vocab.json, labels.json
  #   In 3 files ko is script ke saath ek hi folder me rakho.

Run:
  python3 voice_assistant.py            # mic se suno, bol ke jawab do
  python3 voice_assistant.py --text "kal subah 6 baje alarm laga do"
  python3 voice_assistant.py --once     # ek baar mic, phir band

Agar mic kaam na kare: Chrome me Voice Assistant demo (Space) kholo —
wahan browser ka mic + awaaz use hoti hai, kuch install nahi karna.
"""
import argparse, json, re, sys, os
import numpy as np

MAX_LEN = 32

def tokenize(text):
    return re.findall(r"[\u0900-\u097f]+|[a-z0-9]+", str(text).lower())

# --- slot nikalna (regex, model se nahi) ---
def extract_slots(text, intent):
    t = text.lower()
    slots = {}
    m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", t)
    if intent in ("set_alarm",) and m:
        h = int(m.group(1)); mi = int(m.group(2) or 0)
        if m.group(3) == "pm" and h < 12: h += 12
        if m.group(3) == "am" and h == 12: h = 0
        slots["time"] = f"{h:02d}:{mi:02d}"
    if "kal" in t or "tomorrow" in t: slots["day"] = "tomorrow"
    m2 = re.search(r"(\d+)\s*(minute|min|मिनट)", t)
    if intent == "set_timer" and m2: slots["duration"] = f"{m2.group(1)} minutes"
    for name in ["rahul","priya","mom","papa","amit","sneha","rohan","mummy"]:
        if name in t: slots["contact"] = name.title()
    for app in ["whatsapp","youtube","camera","settings","maps","chrome","instagram","gmail"]:
        if app in t: slots["app"] = app.title()
    for city in ["delhi","mumbai","pune","hyderabad","bangalore"]:
        if city in t: slots["city"] = city.title()
    return slots

# --- har intent ka Hinglish voice reply ---
def make_reply(intent, slots):
    r = {
        "answer_call": "Theek hai, call utha raha hun.",
        "reject_call": "Theek hai, call kaat di.",
        "end_call": "Theek hai, call band kar di.",
        "mute_call": "Theek hai, call mute kar di.",
        "hold_call": "Theek hai, call hold pe rakh di.",
        "make_call": f"Theek hai, {slots.get('contact','')} ko call laga raha hun.",
        "set_alarm": f"Theek hai, {slots.get('day','aaj')} {slots.get('time','subah')} baje ka alarm laga diya.",
        "cancel_alarm": "Theek hai, alarm cancel kar diya.",
        "set_timer": f"Theek hai, {slots.get('duration','')} ka timer laga diya.",
        "start_stopwatch": "Theek hai, stopwatch chalu kar di.",
        "stop_stopwatch": "Theek hai, stopwatch band kar di.",
        "get_time": "Abhi ka time main bata raha hun.",
        "get_date": "Aaj ki date main bata raha hun.",
        "get_weather": f"Theek hai, {slots.get('city','aaj')} ka mausam bata raha hun.",
        "open_app": f"Theek hai, {slots.get('app','')} khol raha hun.",
        "unknown": "Sorry, main ye samajh nahi paya. Phir se bolo.",
    }
    return r.get(intent, "Sorry, main ye samajh nahi paya.")

def speak(text, lang="hi"):
    """Bol ke jawab do — gTTS se. Agar gTTS na ho, to sirf print karo."""
    print(f"Assistant (voice): {text}")
    try:
        from gtts import gTTS
        from playsound import playsound
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            path = f.name
        gTTS(text=text, lang=lang, slow=False).save(path)
        playsound(path)
        os.remove(path)
    except Exception as e:
        print(f"(voice nahi baja — gTTS/playsound chahiye: {e})")

class VoiceAssistant:
    def __init__(self, model="intent_model_int8.onnx", vocab="vocab.json", labels="labels.json"):
        import onnxruntime as ort
        self.vocab = json.load(open(vocab, encoding="utf-8"))
        raw = json.load(open(labels, encoding="utf-8"))
        self.id2label = {int(k): v for k, v in raw.items()}
        self.sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        print(f"Model loaded: {model} | vocab={len(self.vocab)}")

    def predict(self, text):
        ids = [self.vocab.get(w, 1) for w in tokenize(text)][:MAX_LEN]
        ids += [0] * (MAX_LEN - len(ids))
        logits = self.sess.run(None, {"input": np.array([ids], dtype=np.int64)})[0][0]
        p = np.exp(logits - logits.max()); p = p / p.sum()
        i = int(p.argmax())
        return self.id2label[i], float(p[i])

    def handle(self, text):
        print(f"\nTumne bola: {text}")
        intent, conf = self.predict(text)
        print(f"Intent: {intent}  (confidence {conf:.2f})")
        if intent == "unknown" or conf < 0.7:
            reply = "Sorry, main ye samajh nahi paya. Phir se bolo, jaise alarm lagao ya call karo."
        else:
            slots = extract_slots(text, intent)
            reply = make_reply(intent, slots)
            if intent == "get_time":
                import datetime; reply = f"Abhi {datetime.datetime.now().strftime('%I:%M %p')} baje hain."
            if intent == "get_date":
                import datetime; reply = f"Aaj {datetime.datetime.now().strftime('%d %B %Y')} hai."
        speak(reply)
        return intent, conf, reply

    def listen_once(self):
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.Microphone() as src:
            print("Bolo... (sun raha hun)")
            r.adjust_for_ambient_noise(src, duration=0.5)
            audio = r.listen(src, timeout=10, phrase_time_limit=8)
        try:
            text = r.recognize_google(audio, language="hi-IN")
            return text
        except Exception:
            try:
                return r.recognize_google(audio, language="en-IN")
            except Exception as e:
                print(f"Sun nahi paya: {e}")
                return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intent_model_int8.onnx")
    ap.add_argument("--vocab", default="vocab.json")
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--text", default=None)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    va = VoiceAssistant(args.model, args.vocab, args.labels)
    if args.text:
        va.handle(args.text); return
    print("Voice Assistant chalu hai. Bol ke command do. Band karne ke liye Ctrl+C dabao.")
    while True:
        try:
            text = va.listen_once()
        except KeyboardInterrupt:
            print("\nBand kar raha hun. Bye!")
            break
        if text:
            va.handle(text)
        if args.once:
            break

if __name__ == "__main__":
    main()
