#!/usr/bin/env python3
"""
Test the v2 Tiny Intent Model (ONNX int8, 95.4% test accuracy).
Works in Colab AND on your own PC.

1) Colab me test (sabse easy, download ki zaroorat nahi):
   - Notebook me Step 8 wala predict() cell hi use karo.
   - Ya is file ko Colab me upload karo, model files wahi session me hain.

2) Apne PC pe test:
   - Drive se download karo (MyDrive/voice_command_ai/model_v2/ se):
       intent_model_int8.onnx, vocab.json, labels.json
   - In 3 files ko is file ke saath ek hi folder me rakho,
     ya --model / --vocab / --labels se path do.
   - Install:  pip install onnxruntime numpy pandas
   - Run:  python3 test_model.py
           python3 test_model.py --csv data/test.csv
           python3 test_model.py --text "kal subah 6 baje alarm laga do"

Fallback rule (notebook jaisa hi):
  confidence < 0.70 ya intent == unknown  ->  device action MAT chalao,
  Gemini/Groq cloud fallback ko bhejo.
"""
import argparse, json, re, sys
import numpy as np

MAX_LEN = 32

def tokenize(text):
    text = str(text).lower()
    return re.findall(r"[\u0900-\u097f]+|[a-z0-9]+", text)

class IntentModel:
    def __init__(self, model_path, vocab_path, labels_path):
        import onnxruntime as ort
        with open(vocab_path, encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(labels_path, encoding="utf-8") as f:
            raw = json.load(f)
        self.id2label = {int(k): v for k, v in raw.items()}
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        print(f"loaded: {model_path} | vocab={len(self.vocab)} | intents={len(self.id2label)}")

    def encode(self, text):
        ids = [self.vocab.get(w, 1) for w in tokenize(text)][:MAX_LEN]
        ids += [0] * (MAX_LEN - len(ids))
        return np.array([ids], dtype=np.int64)

    def predict(self, text):
        logits = self.sess.run(None, {"input": self.encode(text)})[0][0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        i = int(probs.argmax())
        return self.id2label[i], float(probs[i])

# 30 test sentences — aasan + mushkil (v2 me jo confuse hue the wo bhi)
QUICK_TESTS = [
    ("kal subah 6 baje alarm laga do", "set_alarm"),
    ("set a timer for 10 minutes", "set_timer"),
    ("call utha lo yaar", "answer_call"),
    ("Rahul ko call lagao", "make_call"),
    ("WhatsApp kholo", "open_app"),
    ("mausam kaisa hai", "get_weather"),
    ("abhi kitne baje hain", "get_time"),
    ("aaj kya date hai", "get_date"),
    ("alarm band karo", "cancel_alarm"),
    ("call kaat do", "reject_call"),
    ("call band karo", "end_call"),
    ("mute karo", "mute_call"),
    ("call hold karo", "hold_call"),
    ("stopwatch chalu karo", "start_stopwatch"),
    ("stopwatch band karo", "stop_stopwatch"),
    ("mujhe ek joke sunao", "unknown"),
    ("who won the match", "unknown"),
    # mushkil wale — v2 me confuse hue the
    ("haan bol do phone pe", "answer_call"),
    ("call attend karo", "answer_call"),
    ("कॉल मत उठाओ", "reject_call"),
    ("youtube khol do jaldi", "open_app"),
    ("gmail khol do jaldi", "open_app"),
    ("rohan se phone pe baat karo", "make_call"),
    ("mumbai me thand kaisi hai", "get_weather"),
    ("kolkata me thand kaisi hai", "get_weather"),
    ("10 minute ka timer lagao", "set_timer"),
    ("5 baje alarm laga do", "set_alarm"),
    ("phone utha lo", "answer_call"),
    ("is number ki call mat uthao", "reject_call"),
    ("biryani kaise banate hain", "unknown"),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intent_model_int8.onnx")
    ap.add_argument("--vocab", default="vocab.json")
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--csv", default=None, help="test.csv jaisi file: text,intent")
    ap.add_argument("--text", default=None, help="ek sentence test karo")
    ap.add_argument("--interactive", action="store_true", help="ek-ek karke sentence type karo")
    args = ap.parse_args()

    m = IntentModel(args.model, args.vocab, args.labels)

    if args.text:
        intent, conf = m.predict(args.text)
        print(f"{conf:.2f}  {intent}  | {args.text}")
        if intent == "unknown" or conf < 0.7:
            print("-> fallback: Gemini/Groq ko bhejo, device action mat chalao")
        return

    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        correct = 0
        wrong = []
        for _, row in df.iterrows():
            pred, conf = m.predict(row["text"])
            if pred == row["intent"]:
                correct += 1
            else:
                wrong.append((row["text"], row["intent"], pred, conf))
        print(f"\nCSV accuracy: {correct}/{len(df)} = {correct/len(df):.4f} ({correct/len(df)*100:.1f}%)")
        print(f"wrong: {len(wrong)}")
        for t, gold, pred, conf in wrong[:20]:
            print(f"  {conf:.2f}  true={gold} pred={pred} | {t}")
        return

    if args.interactive:
        print("\nType a sentence (khali line = band karo):")
        while True:
            try:
                s = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not s:
                break
            intent, conf = m.predict(s)
            print(f"  {conf:.2f}  {intent}")
            if intent == "unknown" or conf < 0.7:
                print("  -> fallback: Gemini/Groq ko bhejo")
        return

    # default: quick 30-sentence test
    correct = 0
    print("\nQuick test (30 sentences):")
    for text, gold in QUICK_TESTS:
        pred, conf = m.predict(text)
        ok = "OK " if pred == gold else "WRONG"
        if pred == gold:
            correct += 1
        print(f"  {ok} {conf:.2f}  true={gold:15s} pred={pred:15s} | {text}")
    print(f"\nQuick test score: {correct}/{len(QUICK_TESTS)} = {correct/len(QUICK_TESTS)*100:.1f}%")
    print("Note: asli score test.csv (476 rows) pe 95.4% hai — ye 30 sirf quick check hai.")

if __name__ == "__main__":
    main()
