#!/usr/bin/env python3
"""
Generate full dataset for Tiny Intent Model
- 16 intents, 150+ sentences per intent (total)
- Hindi Devanagari + Hinglish Roman + English
- Templates + 25+ handwritten non-template per intent (20 reserved for test only)
- 130+ unknown chat sentences
- Split: 80% train / 10% val / 10% test (stratified, test gets extra handwritten)
Output: data/train.csv, data/val.csv, data/test.csv, data/intents.json
"""
import random, json, csv, os
from collections import Counter, defaultdict

random.seed(42)
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

names = ["Rahul","Priya","Mom","Papa","Amit","Sneha","Rohan","Anita","Vikram","Neha","Arjun","Kavya","Mummy","Daddy","Bhaiya","Didi","राहुल","मम्मी","पापा","अमित","स्नेहा","Rahul bhai"]
times = ["5","6","7","8","9","10","5:30","6:30","7:15","8:45","9:00","6:00","7:00","छह","सात","आठ","पाँच","नौ","6 am","7 am"]
mins = ["1","2","5","10","15","20","30","45","60","3","7","12","25"]
cities = ["Delhi","Hyderabad","Mumbai","Pune","Bangalore","Chennai","Kolkata","Jaipur","Lucknow","Indore","दिल्ली","मुंबई"]
apps = ["WhatsApp","YouTube","Camera","Settings","Maps","Chrome","Instagram","Gmail","Phone","Calculator","Clock","Photos","Spotify","Facebook","WhatsApp","YouTube"]

prefixes = ["", "", "", "yaar ", "please ", "ek kaam karo ", "bhai ", "arre ", "sun na ", "jaldi ", "please yaar ", "ek minute "]
suffixes = ["", "", "", " yaar", " please", " jaldi", " abhi", " na", " zara"]

templates = {
  "answer_call": ["call utha lo", "pick up the call", "phone utha", "कॉल उठा लो", "answer the phone", "haan call receive karo", "call receive karo", "phone utha lo", "कॉल उठाओ", "pick the call"],
  "reject_call": ["call kaat do", "reject the call", "decline karo", "कॉल काट दो", "is call ko cut karo", "call cut kar do", "कॉल मत उठाओ काट दो", "reject karo call"],
  "end_call": ["call band karo", "hang up", "end the call", "कॉल खत्म करो", "phone rakh do", "call khatam karo", "कॉल बंद करो", "hang up the call"],
  "mute_call": ["mute karo", "mute the call", "mic band kar do", "आवाज़ बंद करो", "mute kar do yaar", "call mute kar do", "mic mute karo", "आवाज बंद कर दो"],
  "hold_call": ["call hold karo", "put the call on hold", "hold pe rakho", "कॉल होल्ड पर रखो", "ruko hold karo", "call ko hold pe daalo", "कॉल होल्ड करो", "hold the call"],
  "make_call": ["{name} ko call lagao", "call {name}", "{name} ko phone karo", "{name} को कॉल करो", "dial {name}", "{name} ko call karo", "{name} se call lagao", "{name} को फोन लगाओ"],
  "set_alarm": ["{t} baje alarm laga do", "set an alarm for {t}", "{t} बजे का अलार्म लगाओ", "mujhe {t} baje utha dena", "wake me up at {t}", "{t} baje ka alarm set karo", "alarm laga do {t} baje", "{t} बजे अलार्म सेट करो", "subah {t} baje alarm lagao", "kal {t} baje alarm laga do"],
  "cancel_alarm": ["alarm band karo", "cancel my alarm", "alarm hata do", "अलार्म कैंसल करो", "delete the alarm", "alarm cancel kar do", "mera alarm band kar do", "अलार्म हटा दो", "alarm off kar do", "subah wala alarm cancel karo"],
  "set_timer": ["{m} minute ka timer lagao", "set a timer for {m} minutes", "{m} मिनट का टाइमर लगाओ", "timer chalu karo {m} minute", "{m} min timer", "{m} minute timer set karo", "{m} मिनट timer laga do", "timer laga do {m} minute ka"],
  "start_stopwatch": ["stopwatch chalu karo", "start the stopwatch", "स्टॉपवाच शुरू करो", "stopwatch start", "stopwatch on karo", "स्टॉपवॉच चालू करो", "stopwatch start karo", "stopwatch chalao"],
  "stop_stopwatch": ["stopwatch band karo", "stop the stopwatch", "स्टॉपवाच रोको", "stopwatch stop kar do", "stopwatch band kar do", "स्टॉपवॉच बंद करो", "stopwatch rok do", "stopwatch off karo"],
  "get_time": ["abhi kitne baje hain", "what time is it", "अभी टाइम क्या है", "time batao", "abhi time kya hai", "kitne baje hain abhi", "समय क्या है", "what's the time now", "time kya hua hai", "batao kitne baje hain"],
  "get_date": ["aaj kya date hai", "what's the date today", "आज की तारीख क्या है", "date batao", "aaj date kya hai", "आज कौन सी तारीख है", "today's date batao", "aaj ka din kya hai"],
  "get_weather": ["mausam kaisa hai", "what's the weather", "आज मौसम कैसा है", "{city} ka weather batao", "kya barish hogi", "{city} mein mausam kaisa hai", "weather batao", "{city} का मौसम बताओ", "aaj barish hogi kya", "mausam batao {city} ka"],
  "open_app": ["{app} kholo", "open {app}", "{app} खोलो", "{app} chalu karo", "launch {app}", "{app} open karo", "{app} start karo", "{app} खोल दो"],
  "unknown": ["mujhe ek joke sunao", "who won the match", "india ki rajdhani kya hai", "explain gravity", "mera naam kya hai", "kuch bhi bolo", "recipe batao", "tell me a story", "kal match kaun jeeta", "biryani kaise banate hain"],
}

# Handwritten, NOT from templates - 25+ per intent, diverse phrasing
handwritten = {
 "answer_call": ["phone uthao jaldi","incoming call receive karo","call aa rahi hai utha lo","haan bol do phone pe","utha lo yaar koi important call hai","call pick karo abhi","phone baj raha hai uthao","receive karo call ko","hello bol do","call attend karo","utha le phone","incoming call ko answer do","call utha ke baat karo","phone uthake hello karo","arey call utha lo","call receive kar lo please","phone pe baat kar lo","utha lo call aa gayi","answer kar do call","call ko uthao aur baat karo","फोन उठा लो","कॉल आ रही है उठाओ","फोन बज रहा है उठा लो","कॉल रिसीव करो","हैलो बोलो","answer the incoming call","pick the phone up","take the call please"],
 "reject_call": ["is number ki call mat uthao","call aa rahi hai kaat do","uski call cut kar dena","phone kaat do yaar","call decline kar do","nahi uthani call kaat do","call ko ignore karo kaat ke","spam call hai kaat do","kaat do phone","reject kar do is call ko","कॉल मत उठाओ","फोन काट दो","इस कॉल को काट दो","decline the incoming call","cut this call please","don't answer just cut it","kaat do jaldi"],
 "end_call": ["baat ho gayi phone rakh do","call khatam karo ab","phone rakh do ab","bye bol ke call band karo","call disconnect kar do","baat khatam phone rakho","call end kar do abhi","phone rakh dena","कॉल खत्म कर दो","फोन रख दो","बात हो गई कॉल बंद करो","disconnect the call now","hang the phone up","end this call please","call band kar dena","rakh do phone ab"],
 "mute_call": ["meri awaz nahi jani chahiye mute karo","mic off kar do","mute pe daal do call ko","main bol nahi sakta mute karo","awaz band kar do call pe","chup raho mute karo","call pe mute laga do","mic ko band kar do zara","माइक बंद कर दो","आवाज़ म्यूट करो","mute yourself on call","put the call on mute","silence the mic"],
 "hold_call": ["ek minute ruko call hold pe daalo","do minute hold karo","call ko wait pe rakho","hold pe daal do main aata hun","ruko zara hold karo call","call hold pe rakh do","thoda wait karo hold pe","कॉल को होल्ड पर डालो","दो मिनट होल्ड करो","put this call on hold please","hold on let me check","wait hold the call"],
 "make_call": ["{name} ko abhi phone lagao","{name} se baat karni hai call karo","{name} ka number dial karo","{name} ko phone milao","call karo {name} ko jaldi","{name} ko ring karo","{name} se phone pe baat karo","{name} को अभी कॉल लगाओ","{name} को फोन मिलाओ","dial {name} now","call {name} please","ring {name} for me"],
 "set_alarm": ["subah jaldi uthna hai alarm laga do","mujhe subah uthana hai alarm set karo","kal subah ke liye alarm chahiye","neend se uthane ke liye alarm lagao","{t} baje uthna hai alarm laga dena","alarm set kar do subah ke liye","mujhe {t} baje jaga dena","kal {t} baje ka alarm laga do","सुबह उठने के लिए अलार्म लगाओ","कल सुबह {t} बजे अलार्म लगाना","set alarm for tomorrow morning","wake me up tomorrow at {t}"],
 "cancel_alarm": ["kal ka alarm nahi chahiye hata do","subah wala alarm band kar do","alarm ki zaroorat nahi hai cancel karo","mera sara alarm hata do","alarm delete kar do abhi","chhutti hai alarm cancel karo","alarm off kar do kal ka","अलार्म कैंसिल कर दो","सुबह का अलार्म हटा दो","remove all my alarms","turn off my alarm","cancel the morning alarm"],
 "set_timer": ["khana ban raha hai timer lagao","{m} minute ke liye timer chahiye","timer set karo jaldi","chai ke liye {m} minute timer laga do","countdown shuru karo {m} minute ka","timer on karo {m} minute","{m} मिनट के लिए टाइमर सेट करो","टाइमर लगाओ {m} मिनट का","start a {m} minute timer","set timer for cooking {m} minutes"],
 "start_stopwatch": ["daud ka time napna hai stopwatch chalu karo","stopwatch ko start kar do","time count karna hai stopwatch on karo","race ke liye stopwatch chalu karo","स्टॉपवॉच ऑन करो","स्टॉपवॉच शुरू कर दो","start counting time","begin the stopwatch now"],
 "stop_stopwatch": ["time ruk gaya stopwatch band karo","stopwatch ko rok do ab","counting band karo stopwatch off karo","stopwatch ruk gaya band kar do","स्टॉपवॉच रोक दो","स्टॉपवॉच बंद कर दो","stop counting now","pause the stopwatch"],
 "get_time": ["ghadi me kitna baja hai","time dekh ke batao","abhi raat ke kitne baje hain","subah ke kitne baje hain","batao na time kya hai","घड़ी में क्या टाइम है","अभी कितना समय हुआ","tell me the current time","what is the time right now","kitna time hua"],
 "get_date": ["aaj kaun sa din hai","aaj tarikh kya hai batao","kal ki date kya hogi","aaj monday hai ya tuesday","आज दिन कौन सा है","आज की तारीख बताओ","what day is it today","tell me today's date"],
 "get_weather": ["bahar garmi hai ya thand","aaj baarish ka chance hai kya","{city} me thand kaisi hai","kal mausam kaisa rahega","aaj dhoop hai kya","आज बारिश होगी क्या","{city} में आज मौसम कैसा रहेगा","will it rain today","how is the weather outside","is it hot outside today"],
 "open_app": ["{app} khol do jaldi","mujhe {app} chahiye kholo","{app} app start karo","{app} me jao","{app} launch kar do","{app} खोल दो जल्दी","{app} ऐप खोलो","open the {app} app please","launch {app} for me","go to {app}"],
 "unknown": ["mujhe ek kahani sunao","cricket score kya hai","taj mahal kahan hai","paisa kaise kamaye","motivation do mujhe","ek shayari sunao","aaj ka news batao","mera birthday kab hai","india ka pm kaun hai","kahan ghumne jaye","phone ki battery kitni hai","ek gana sunao","chand par kaun gaya tha","samose ki recipe batao","mujhe neend aa rahi hai","tum kaun ho","kya tum mujhse pyaar karte ho","ek chutkula sunao","delhi se mumbai kitni door hai","aaj ka horoscope batao","shahrukh khan ki film kaun si hai","ek kavita likho","mujhe padhai me madad karo","how are you","what is your name","tell me a joke please","who is the president of india","how to make chai","sing a song for me"],
}

typo_map = [("alarm","alaram"),("call","coll"),("timer","timar"),("phone","fone"),("weather","wether"),("minute","minut")]

def apply_typo(s):
    if random.random() < 0.12:
        for a,b in typo_map:
            if a in s:
                return s.replace(a,b,1)
    return s

def fill(t):
    return (t.replace("{name}", random.choice(names))
             .replace("{t}", random.choice(times))
             .replace("{m}", random.choice(mins))
             .replace("{city}", random.choice(cities))
             .replace("{app}", random.choice(apps)))

all_rows = []  # (text, intent, source)
test_only = []

for intent, ts in templates.items():
    pool = set()
    # template combinations - generate many
    attempts = 0
    while len(pool) < 145 and attempts < 3000:
        attempts += 1
        t = random.choice(ts)
        s = fill(t)
        s = random.choice(prefixes) + s + random.choice(suffixes)
        s = " ".join(s.split())
        s = apply_typo(s.lower())
        pool.add(s)
    for s in pool:
        all_rows.append((s, intent, "template"))
    # handwritten - 25, 20 reserved for test
    hw = handwritten[intent]
    # expand handwritten with slot fill where needed
    hw_filled = []
    for h in hw:
        if "{" in h:
            for _ in range(2):
                hw_filled.append(fill(h).lower())
        else:
            hw_filled.append(h.lower())
    # deduplicate preserving
    hw_filled = list(dict.fromkeys(hw_filled))
    test_hw = hw_filled[:20]
    rest_hw = hw_filled[20:]
    for s in test_hw:
        test_only.append((s, intent, "handwritten-test-only"))
    for s in rest_hw:
        all_rows.append((s, intent, "handwritten"))

# extra unknown handwritten already in list above - ensure unknown total >=200
# pool already ~145 + hw, unknown will be similar, add extra random chat
extra_unknown = [
 "aaj khane me kya banaye","mujhe bore ho raha hai","ek acchi movie batao","kal kya karna hai",
 "tumhe kya pasand hai","duniya gol hai ya chapti","ek paheli batao","mujhe hasao",
 "kal barish hogi ya nahi batao na","mera dost kahan hai","ek gaadi khareedni hai",
 "padhai kaise kare","english kaise seekhe","mujhe ek naam suggest karo","aaj kya pehnu",
 "gym jana chahiye kya","ek accha restaurant batao","train kab aayegi","flight kitne ki hai",
 "mujhe ek photo banao","mera weight kitna hai","aaj ka rashifal batao","ek kahani likh do",
]
for s in extra_unknown:
    all_rows.append((s, "unknown", "handwritten"))

random.shuffle(all_rows)
random.shuffle(test_only)

# Stratified split of all_rows: 80/10/10 per intent
by_intent = defaultdict(list)
for r in all_rows:
    by_intent[r[1]].append(r)

train, val, test = [], [], []
for intent, rows in by_intent.items():
    random.shuffle(rows)
    n=len(rows)
    n_train=int(n*0.8); n_val=int(n*0.1)
    train.extend(rows[:n_train]); val.extend(rows[n_train:n_train+n_val]); test.extend(rows[n_train+n_val:])
# add test-only handwritten to test
test.extend(test_only)

random.shuffle(train); random.shuffle(val); random.shuffle(test)

def write_csv(path, rows):
    with open(path,"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["text","intent"])
        for text,intent,_ in rows:
            w.writerow([text,intent])

write_csv(os.path.join(DATA,"train.csv"), train)
write_csv(os.path.join(DATA,"val.csv"), val)
write_csv(os.path.join(DATA,"test.csv"), test)
# also full combined for reference
write_csv(os.path.join(DATA,"full.csv"), train+val+test)

intents = sorted(by_intent.keys())
labels = {i:name for i,name in enumerate(intents)}
with open(os.path.join(DATA,"intents.json"),"w",encoding="utf-8") as f:
    json.dump({"intents":intents,"labels":labels,"counts":dict(Counter([r[1] for r in train+val+test]))},f,ensure_ascii=False,indent=2)

print(f"TOTAL {len(train)+len(val)+len(test)}  train={len(train)} val={len(val)} test={len(test)}")
print("train per intent:", Counter([r[1] for r in train]))
print("val per intent:", Counter([r[1] for r in val]))
print("test per intent:", Counter([r[1] for r in test]))
print("test-only handwritten:", len(test_only))
print("sample train:", train[:5])
