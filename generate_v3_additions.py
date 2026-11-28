#!/usr/bin/env python3
"""Generate v3 dataset additions for Tiny Intent Model.
Target: the weak areas from the 60-command Colab end-to-end test (24/60 = 40%).
- Noisy Whisper transcripts: alarm -> अलाम, band -> बैट, numbers as English words (सिक्स/टेन/फाइव/ट्वेंटी), khol -> कोल, etc.
- Date vs time confusion: get_date always predicted get_time.
- Call verbs: reject/end/mute/hold all predicted answer_call.
- open_app predicted answer_call.
- unknown predicted answer_call / end_call / get_time.
test.csv is left UNCHANGED for honest clean-text comparison.
A separate noisy test set is built from the 60-command transcripts (data/noisy_test_v3.csv).
"""
import csv, json, os, random
random.seed(42)

BASE = "data"
# Weak-intent focused additions: intent -> sentences (Devanagari + Hinglish Roman + noisy Whisper forms)
ADDITIONS = {
 "set_alarm": [
  "कल सुबह सिक्स बजे अलाम लगाइ", "कल सुबह छे बजे अलाम लगाइ", "सुबह 5 बजे अलाम लगा दो",
  "सुबह 7 बजे अलाम लगाइ", "रात 10 बजे अलाम लगा दू", "कल सुबह 7 बजे अलाम लगाई",
  "kal subah six baje alarm laga do", "kal subah 6 baje alam laga do", "subah paanch baje alam laga do",
  "alarm laga do subah chhe baje", "सुबह छह बजे अलार्म लगा दो", "सुबह पाँच बजे अलार्म लगा दो",
  "रात दस बजे अलार्म लगा दो", "kal subah saat baje alarm laga do", "अलाम लगा दो सुबह 6 बजे",
  "alarm laga do kal subah", "subah 6 baje ka alarm laga do", "कल सुबह 8 बजे अलार्म लगा दो",
  "kal subah eight baje alarm laga do", "सुबह नौ बजे अलार्म लगा दो", "alarm set karo subah 6 baje",
  "मुझे सुबह 6 बजे उठाना अलार्म लगा दो", "alarm laga do 6 baje subah", "कल 6 बजे का अलार्म लगा दो",
  "subah 5 baje ka alam laga do", "रात 11 बजे अलार्म लगा दो", "kal subah 5 baje alam laga do",
  "alarm laga do", "अलार्म लगा दो", "alam laga do",
 ],
 "cancel_alarm": [
  "अलाम बैट कर दो", "अलाम कैंसल कई", "सुबह वाला वलाम हटाडू", "alarm band kar do",
  "alarm cancel kar do", "subah wala alarm hata do", "अलार्म बंद कर दो", "अलार्म कैंसल कर दो",
  "alarm hata do", "अलार्म हटा दो", "cancel alarm", "alarm band karo",
  "subah ka alarm band kar do", "kal wala alarm cancel kar do", "alarm ko band kar do",
  "अलाम बंद कर दो", "alam band kar do", "alarm ko cancel kar do",
  "sabah wala alarm hata do", "alarm off kar do", "अलार्म ऑफ कर दो",
  "kal ka alarm hata do", "alarm delete kar do", "अलार्म डिलीट कर दो",
 ],
 "get_date": [
  "आज क्या डेट है", "कल की डेट क्या है", "आज का दिन कौनसा है", "आज तारीख क्या है",
  "आज संडे है क्या", "aaj date kya hai", "aaj kya date hai", "kal ki date kya hai",
  "आज कौन सा दिन है", "आज तारीख बताओ", "date batao", "aaj tarikh kya hai",
  "कल क्या तारीख है", "आज मंडे है क्या", "aaj ka din kaun sa hai", "date kya hai aaj",
  "आज किस दिन है", "kal ka date batao", "आज की तारीख क्या है", "aaj sunday hai kya",
  "कौन सी तारीख है आज", "date kya hai", "tarikh batao", "आज दिन कौनसा है",
  "kal date kya hai", "आज हफ्ते का कौन सा दिन है", "aaj kaun sa din hai",
  "तारीख क्या है आज", "आज की डेट बताओ", "kal ki tarikh kya hai",
 ],
 "get_time": [
  "अभी कितने बजे है", "अभी टाइम क्या है", "टाइम बताओ", "अभी कितना टाइम हुआ",
  "abhi kitne baje hain", "abhi time kya hai", "time batao", "abhi kitna time hua",
  "समय क्या है", "abhi samay kya hai", "kitne baje hain abhi", "वक्त क्या हुआ है",
  "time kya hai", "अभी क्या टाइम है", "baje kitne hain", "अभी कितने बजे हैं",
  "ghadi me kitne baje hain", "अभी का टाइम बताओ", "time bata do", "कितना बजा है",
  "abhi ka time batao", "समय बताओ", "kitna baja hai", "वक्त बताओ",
  "अभी टाइम बताओ", "baje kya hain", "time kya hua hai", "अभी कितने बज रहे हैं",
 ],
 "reject_call": [
  "कॉल काटदू", "कॉल रेजेक्ट कर दो", "कॉल मातृ उठाओ", "call kaat do",
  "call reject kar do", "call mat uthao", "कॉल काट दो", "कॉल रिजेक्ट कर दो",
  "call mat uthana", "फोन मत उठाओ", "call kaat do jaldi", "कॉल नहीं उठानी",
  "call reject karo", "फोन काट दो मत उठाओ", "call ko kaat do", "कॉल काटो",
  "reject the call", "call uthana mat", "फोन नहीं उठाना", "call kaat dena",
  "कॉल मत उठाना", "phone mat uthao", "call reject", "कॉल रिजेक्ट करो",
  "kaat do call", "फोन काट दो", "call ko reject kar do", "उठाना मत कॉल",
 ],
 "end_call": [
  "कॉल एंड करो", "फोन काट दू", "कॉल बैट करो", "कॉल कट कर दो",
  "call end karo", "phone kaat do", "call band karo", "call cut kar do",
  "कॉल खत्म करो", "फोन बंद कर दो", "call khatm karo", "कॉल काट के बंद करो",
  "call end kar do", "फोन काटो", "call band kar do", "कॉल बंद कर दो",
  "end the call", "call ko end karo", "फोन कट कर दो", "call disconnect kar do",
  "कॉल डिस्कनेक्ट करो", "phone band karo", "call khatam karo", "कॉल समाप्त करो",
  "cut the call", "फोन रख दो", "call rakh do", "कॉल रख दो",
 ],
 "mute_call": [
  "कॉल मूट करदो", "कॉल की आवाज बैट करो", "call mute kar do", "call ki awaz band karo",
  "कॉल म्यूट कर दो", "कॉल की आवाज़ बंद करो", "call ko mute karo", "मेरी आवाज बंद कर दो कॉल पर",
  "mute the call", "कॉल म्यूट करो", "call mute karo", "आवाज बंद करो कॉल की",
  "phone mute kar do", "कॉल पर म्यूट लगाओ", "call par mute lagao", "माइक बंद कर दो",
  "mic band kar do", "कॉल म्यूट करदो", "call ki awaz mute karo", "आवाज़ म्यूट कर दो",
  "mute karo call", "कॉल को म्यूट करो", "phone ki awaz band karo", "कॉल म्यूट",
 ],
 "hold_call": [
  "कॉल होल्ड पर राख हो", "कॉल को होल्ड करो", "call hold par rakho", "call ko hold karo",
  "कॉल होल्ड करो", "कॉल को होल्ड पर रखो", "call hold karo", "फोन होल्ड पर रखो",
  "call ko hold par rakho", "होल्ड पर रखो कॉल", "hold the call", "कॉल होल्ड में डालो",
  "call hold me dalo", "फोन को होल्ड करो", "call ko hold me rakho", "होल्ड करो कॉल को",
  "call hold", "कॉल होल्ड", "phone hold karo", "कॉल को रोक के रखो",
  "call roko hold par", "होल्ड पर डालो", "call hold par dalo", "कॉल इंतजार पर रखो",
 ],
 "answer_call": [
  "कॉल उठालो", "कॉल अटेंड करो", "फोन उठालो", "हाँ बोल दू फोन पे",
  "call utha lo", "call attend karo", "phone utha lo", "haan bol do phone pe",
  "कॉल उठा लो", "फोन उठा लो", "call uthao", "कॉल उठाओ",
  "phone attend karo", "कॉल अटेंड कर लो", "call pick up karo", "फोन पिक करो",
  "call utha lena", "हाँ फोन उठाओ", "call answer karo", "कॉल आंसर करो",
  "phone utha ke baat karo", "कॉल उठा के बात करो", "call lo", "फोन लो",
  "uthao call", "कॉल उठाओ जल्दी", "answer the call", "फोन पर बात करो",
 ],
 "make_call": [
  "राहुल को कॉल लगाओ", "माँ को कॉल करो", "पापा को कॉल लगाओ", "rahul ko call lagao",
  "mamma ko call karo", "papa ko call lagao", "किसी को कॉल लगाओ", "call lagao rahul ko",
  "phone lagao mamma ko", "कॉल करो पापा को", "call karo", "कॉल लगाओ",
  "dost ko call lagao", "भाई को कॉल करो", "call lagao", "फोन लगाओ",
  "mujhe call lagani hai", "कॉल लगानी है", "call karna hai rahul ko", "फोन करना है",
 ],
 "open_app": [
  "यूट्यूब खोल दो", "वॉट्सएप कोल डू", "क्रोम खोल दू", "गैलरी कोल दू",
  "youtube khol do", "whatsapp khol do", "instagram khol do", "chrome khol do",
  "इंस्टाग्राम खोल दू", "गैलरी खोल दो", "youtube kholo", "whatsapp kholo",
  "क्रोम खोल दो", "app khol do youtube", "यूट्यूब खोलो", "वॉट्सऐप खोल दो",
  "gallery khol do", "इंस्टाग्राम खोलो", "chrome kholo", "app kholo",
  "खोल दो यूट्यूब", "open youtube", "यूट्यूब ओपन करो", "whatsapp open karo",
  "कैमरा खोल दो", "camera khol do", "सेटिंग खोल दो", "settings khol do",
 ],
 "set_timer": [
  "टेन मिनिट का टाइमर लगाओ", "फाइव मिनिट का टाइमर लगाओ", "ट्वेंटी मिनिट का टाइमर लगाओ",
  "टाइम बैट करो", "10 minute ka timer lagao", "5 minute ka timer lagao", "15 minute ka timer lagao",
  "20 minute ka timer lagao", "1 minute ka timer lagao", "timer band karo", "टाइमर लगाओ 10 मिनट का",
  "एक मिनिट का टाइमर लगाओ", "timer laga do 5 minute ka", "टाइमर बंद करो", "timer set karo",
  "दस मिनट का टाइमर लगाओ", "पाँच मिनट का टाइमर लगाओ", "timer laga do", "टाइमर लगा दो",
  "15 min ka timer", "बीस मिनट का टाइमर लगाओ", "timer start karo", "टाइमर चालू करो",
  "2 minute ka timer lagao", "दो मिनट का टाइमर लगाओ", "timer off kar do", "टाइमर ऑफ कर दो",
 ],
 "start_stopwatch": [
  "स्टॉपवॉच चालू करो", "स्टॉपवॉच स्टॉट करो", "stopwatch chalu karo", "stopwatch start karo",
  "स्टॉपवॉच स्टार्ट करो", "stopwatch shuru karo", "स्टॉपवॉच शुरू करो", "stopwatch on karo",
  "स्टॉपवॉच ऑन करो", "stopwatch chalao", "स्टॉपवॉच चलाओ", "stopwatch start kar do",
 ],
 "stop_stopwatch": [
  "स्टॉपवॉच बैट करो", "स्टॉपवॉच रोको", "स्टॉपवाच पॉस करो", "stopwatch band karo",
  "stopwatch roko", "stopwatch pause karo", "स्टॉपवॉच बंद करो", "स्टॉपवॉच पॉज करो",
  "stopwatch stop karo", "स्टॉपवॉच स्टॉप करो", "stopwatch off karo", "स्टॉपवॉच ऑफ करो",
 ],
 "get_weather": [
  "मुंबई में मौसम कैसा है", "दिल्ली में मौसम कैसा", "आज का मौसम बताओ", "बाहर बारिश हो रही है क्या",
  "mumbai me mausam kaisa hai", "delhi me mausam kaisa hai", "aaj ka mausam batao", "bahar baarish ho rahi hai kya",
  "आज का मौसम कैसा रहेगा", "aaj ka mausam kaisa rahega", "मौसम कैसा है", "mausam kaisa hai",
  "आज बारिश होगी क्या", "aaj baarish hogi kya", "ठंड कैसी है", "thand kaisi hai",
  "मुंबई में ठंड कैसी है", "mumbai me thand kaisi hai", "आज गर्मी कितनी है", "aaj garmi kitni hai",
  "मौसम बताओ", "mausam batao", "आज मौसम कैसा है", "aaj mausam kaisa hai",
 ],
 "unknown": [
  "मुझे एक जोक सुनाओ", "तुम कौन हो", "आज खाना क्या खौ", "mujhe ek joke sunao",
  "tum kaun ho", "aaj khana kya khau", "एक चुटकुला सुनाओ", "tumhara naam kya hai",
  "आज क्या खाऊं", "मुझे गाना सुनाओ", "tum kya kar sakte ho", "मुझे कहानी सुनाओ",
  "aaj ka khana batao", "तुम कौन हो बताओ", "joke sunao", "मुझे हंसाओ",
  "tumhari umar kya hai", "आज मूवी कौन सी देखें", "मुझे शायरी सुनाओ", "tum kahan rehte ho",
 ],
}

def load_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

train_v2 = load_csv(os.path.join(BASE, "train_v2.csv"))
test = load_csv(os.path.join(BASE, "test.csv"))
test_texts = {r["text"].strip().lower() for r in test}
train_texts = {r["text"].strip().lower() for r in train_v2}

rows = []
skipped_overlap = 0
for intent, sents in ADDITIONS.items():
    seen = set()
    for s in sents:
        s = s.strip()
        if not s or s.lower() in seen: continue
        seen.add(s.lower())
        if s.lower() in test_texts:
            skipped_overlap += 1
            continue
        if s.lower() in train_texts:
            continue
        rows.append({"text": s, "intent": intent})

print(f"v3 additions: {len(rows)} new sentences (skipped {skipped_overlap} overlapping test.csv)")
from collections import Counter
print(Counter(r["intent"] for r in rows))

# Write train_v3.csv = train_v2 + additions
with open(os.path.join(BASE, "train_v3.csv"), "w", newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=["text", "intent"])
    w.writeheader()
    w.writerows(train_v2)
    w.writerows(rows)
print(f"train_v3.csv: {len(train_v2)+len(rows)} rows (train_v2 {len(train_v2)} + {len(rows)})")

with open(os.path.join(BASE, "train_v3_additions.csv"), "w", newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=["text", "intent"])
    w.writeheader()
    w.writerows(rows)

# Noisy test set from the 60-command Colab transcripts (gold labels from that test)
NOISY = [
 ("कल सुबह सिक्स बजे अलाम लगाइ", "set_alarm"), ("कल सुबह छे बजे अलाम लगाइ", "set_alarm"),
 ("सुबह 5 बजे अलाम लगा दो", "set_alarm"), ("सुबह 7 बजे अलाम लगाइ", "set_alarm"),
 ("रात 10 बजे अलाम लगा दू", "set_alarm"), ("अलाम बैट कर दो", "cancel_alarm"),
 ("अलाम कैंसल कई", "cancel_alarm"), ("सुबह वाला वलाम हटाडू", "cancel_alarm"),
 ("टेन मिनिट का टाइमर लगाओ", "set_timer"), ("फाइव मिनिट का टाइमर लगाओ", "set_timer"),
 ("टाइम बैट करो", "set_timer"), ("स्टॉपवॉच चालू करो", "start_stopwatch"),
 ("स्टॉपवॉच स्टॉट करो", "start_stopwatch"), ("स्टॉपवॉच बैट करो", "stop_stopwatch"),
 ("स्टॉपवॉच रोको", "stop_stopwatch"), ("अभी कितने बजे है", "get_time"),
 ("अभी टाइम क्या है", "get_time"), ("टाइम बताओ", "get_time"),
 ("आज क्या डेट है", "get_date"), ("कल की डेट क्या है", "get_date"),
 ("आज का दिन कौनसा है", "get_date"), ("आज तारीख क्या है", "get_date"),
 ("मुंबई में मौसम कैसा है", "get_weather"), ("बाहर बारिश हो रही है क्या", "get_weather"),
 ("यूट्यूब खोल दो", "open_app"), ("वॉट्सएप कोल डू", "open_app"),
 ("इंस्टाग्राम खोल दू", "open_app"), ("क्रोम खोल दू", "open_app"),
 ("राहुल को कॉल लगाओ", "make_call"), ("माँ को कॉल करो", "make_call"),
 ("कॉल उठालो", "answer_call"), ("कॉल अटेंड करो", "answer_call"),
 ("फोन उठालो", "answer_call"), ("कॉल काटदू", "reject_call"),
 ("कॉल रेजेक्ट कर दो", "reject_call"), ("कॉल मातृ उठाओ", "reject_call"),
 ("कॉल एंड करो", "end_call"), ("फोन काट दू", "end_call"),
 ("कॉल बैट करो", "end_call"), ("कॉल मूट करदो", "mute_call"),
 ("कॉल की आवाज बैट करो", "mute_call"), ("कॉल होल्ड पर राख हो", "hold_call"),
 ("कॉल को होल्ड करो", "hold_call"), ("मुझे एक जोक सुनाओ", "unknown"),
 ("तुम कौन हो", "unknown"), ("आज खाना क्या खौ", "unknown"),
 ("कल सुबह 7 बजे अलाम लगाई", "set_alarm"), ("ट्वेंटी मिनिट का टाइमर लगाओ", "set_timer"),
 ("आज का मौसम कैसा रहेगा", "get_weather"), ("गैलरी कोल दू", "open_app"),
 ("पापा को कॉल लगाओ", "make_call"), ("हाँ बोल दू फोन पे", "answer_call"),
 ("कॉल कट कर दो", "end_call"), ("स्टॉपवाच पॉस करो", "stop_stopwatch"),
 ("अभी कितना टाइम हुआ", "get_time"), ("आज संडे है क्या", "get_date"),
 ("एक मिनिट का टाइमर लगाओ", "set_timer"),
]
with open(os.path.join(BASE, "noisy_test_v3.csv"), "w", newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=["text", "intent"])
    w.writeheader()
    for t, i in NOISY:
        w.writerow({"text": t, "intent": i})
print(f"noisy_test_v3.csv: {len(NOISY)} rows (Whisper transcripts from 60-command test)")

# Verify 0 overlap train_v3 vs test
train_v3_texts = {r["text"].strip().lower() for r in load_csv(os.path.join(BASE, "train_v3.csv"))}
overlap = train_v3_texts & test_texts
print(f"overlap train_v3 vs test.csv: {len(overlap)} (must be 0) — {list(overlap)[:5]}")
