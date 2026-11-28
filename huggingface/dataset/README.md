---
task_categories:
  - text-classification
language:
  - hi
  - en
license: mit
---

# 🗣️ voice-command-intents-hindi-hinglish-english

Daily voice-command sentences in Hindi (Devanagari), Hinglish (Roman script) and English, labelled with 1 of 16 intents. Built for training a tiny on-device intent classifier ([Tiny Intent v3](https://huggingface.co/HF_USERNAME_HERE/tiny-intent-v3-onnx) — 1.14M params, ONNX int8 1.10 MB, **96.2% test accuracy**).

Model trained on this data: Tiny Intent v3 · Code & notebooks: [voice-command-ai on GitHub](GITHUB_REPO_URL_HERE) · Flutter package: [flutter_voice_intent v0.2.0](https://pub.dev/packages/flutter_voice_intent).

## Splits (v3 — latest)

| Split | Rows | File |
| --- | --- | --- |
| train | 2,629 | train_v3.csv |
| validation | 228 | val.csv |
| test | 476 | test.csv |
| **total** | **3,333** | full_v3.csv |

Train/test overlap: **0**. Duplicates: **0**.

## Columns

| Column | Type | Description |
| --- | --- | --- |
| text | string | The spoken command as text |
| intent | string | One of the 16 intent names below |

## Intents (16)

| Intent | Total rows (all splits) |
| --- | --- |
| answer_call | 224 |
| reject_call | 219 |
| end_call | 211 |
| mute_call | 207 |
| hold_call | 203 |
| make_call | 217 |
| set_alarm | 221 |
| cancel_alarm | 202 |
| set_timer | 214 |
| start_stopwatch | 180 |
| stop_stopwatch | 187 |
| get_time | 195 |
| get_date | 201 |
| get_weather | 199 |
| open_app | 215 |
| unknown | 238 |

Groups: calls (answer / reject / end / mute / hold / make), clock (set_alarm / cancel_alarm / set_timer / start_stopwatch / stop_stopwatch), info (get_time / get_date / get_weather), apps (open_app), fallback (unknown).

## Examples

```csv
text,intent
call utha lo,answer_call
कॉल काट दो,reject_call
kal subah 6 baje alarm laga do,set_alarm
10 minute ka timer lagao,set_timer
WhatsApp kholo,open_app
mujhe ek joke sunao,unknown
```

## How it was built

- **v1 (25 Nov 2026):** templates with random slot values — names (Rahul, Priya, Mom, Papa, Amit...), times (5, 6, 6:30, 7:15...), minutes (1, 5, 10, 15, 30...), cities (Delhi, Mumbai, Hyderabad, Pune...), apps (WhatsApp, YouTube, Camera, Maps, Chrome...). 1,890 train rows.
- **v2 (25 Nov 2026):** +426 sentences for the confused intents (call / alarm / timer families). Test accuracy 88.4% → **95.4%**.
- **v3 (26 Nov 2026):** +313 sentences built from real noisy Whisper transcripts — typos and speech-to-text mistakes (`alarm` → `alaram`, `call` → `coll`), random prefixes/suffixes (`yaar`, `please`, `ek kaam karo`, `jaldi`, `abhi`). Test accuracy **96.2%**.
- Plus handwritten sentences that are **not** from templates, in Hindi, Hinglish and English.
- **230 handwritten sentences are kept in test.csv only** — they never appear in training. That is why the test score is honest.
- Split: stratified ~80% train / 10% val / 10% test per intent, plus the extra test-only handwritten sentences.
- Regenerate: `generate_dataset.py` (v1) · `generate_v2_additions.py` · `generate_v3_additions.py` in the GitHub repo.

## Usage

```python
import pandas as pd
train = pd.read_csv("train_v3.csv")
test = pd.read_csv("test.csv")
print(train["intent"].value_counts())
print(test.head())
```

## Limitations

- Template sentences repeat patterns, so a model can look better on validation than on real, unseen phrasing. The test-only handwritten sentences are there to catch this.
- The call / alarm / timer intent families share many words (`call`, `alarm`, `band karo`, `chalu karo`) and are the most confused.
- No slot labels in this dataset — slots (time, contact, app) are extracted with rules/regex in the app, not from this data.

## License

MIT. Copyright 2026 Danish Sheikh.
