#!/usr/bin/env python3
"""Conversational layer for the voice-command AI — small, no big LLM.

Idea (user's words): jaise main Muse se baat kar raha hun, waise hi model bhi
mujhse thoda bahut baat kare. High-level training nahi — daily use ke liye kaafi.
Tap mic -> suno -> bol ke jawab do, jaise Muse se baat hoti hai.

Design: Tiny Intent v3 stays the brain for COMMANDS (1 MB, on-device).
This file is the mouth for SMALL TALK: keyword-matched Hinglish replies,
varied so it doesn't sound like a robot repeating one line.
If nothing matches, it answers like a friend who didn't quite hear —
not a dead "unknown" error.

Usage:
    from chat_replies import chat_reply, is_small_talk
    reply = chat_reply("tum kaun ho", gender="female")
    # -> "Main tumhara apna voice assistant hun..."
Gender: "female" (default) or "male" — only changes dunga/dungi style lines.
"""
import random
import re

def _matches(text, keyword):
    """Whole-word/phrase match, so 'hi' does not fire inside 'nahi'."""
    return re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text) is not None

# Each entry: (keywords to match in lowercased text, [possible replies])
# Replies are short, warm, Hinglish — like chatting, not like a manual.
SMALL_TALK = [
    (["namaste", "namaskar", "hello", "hi", "hey", "hii", "salaam", "salam", "good morning", "good evening", "ram ram"],
     ["Namaste! Kya haal hai? Batao, kya karun tumhare liye?",
      "Hello! Main sun raha hun, bolo kya chahiye?",
      "Arre, aa gaye! Bolo, kya kaam hai?"]),
    (["kaise ho", "kya haal", "kaise hai", "how are you", "kaisa hai", "hal kya hai"],
     ["Main bilkul theek hun, tum batao kaisa chal raha hai?",
      "Main to mast hun! Tum sunao, sab theek?",
      "Bilkul badhiya! Tumhara din kaisa ja raha hai?"]),
    (["tum kaun ho", "tumhara naam", "tumhara name", "who are you", "aap kaun", "tum kya ho", "tera naam"],
     ["Main tumhara apna voice assistant hun — chhota sa, par tumhare kaam ka. Alarm, timer, call, mausam — jo bolo, kar dunga.",
      "Main Danish ka personal voice assistant hun. Bolo, kya karun?",
      "Main tumhari madad ke liye bana hun — bas bolo, main sun raha hun."]),
    (["joke", "chutkula", "hasao", "hansi", "funny"],
     ["Ek suno — teacher ne pucha, homework kyun nahi kiya? Baccha bola, sir, Google bhi thak gaya tha!",
      "Ek joke suno — ek aadmi doctor ke paas gaya, bola mujhe bhoolne ki bimari hai. Doctor bola, kab se? Aadmi bola, kab se kya?",
      "Arre, ek aur — Pappu bola, main kal exam me fail ho gaya. Dost bola, koi baat nahi, kal phir se fail ho jana!"]),
    (["shukriya", "dhanyavad", "thank", "thanks", "shukran"],
     ["Koi baat nahi, ye to mera kaam hai!",
      "Arre, isme kya — tum khush to main khush!",
      "Welcome! Aur kuch chahiye to bas bol dena."]),
    (["bye", "alvida", "good night", "goodnight", "chalo", "phir milte", "tata"],
     ["Bye! Phir milte hain, kuch chahiye ho to bula lena.",
      "Theek hai, main yahin hun — jab bulaoge, aa jaunga.",
      "Good night! Aaram se so jana."]),
    (["khana", "bhook", "kya khau", "khana kya", "lunch", "dinner"],
     ["Aaj kuch halka kha lo — daal chawal ya khichdi, pet bhi khush, mood bhi!",
      "Bhook lagi hai to kuch garam kha lo — main to bas salah de sakta hun, khana tumhe hi khana hai!",
      "Aaj biryani ka mood hai? Ya ghar ka simple khana? Jo bhi khao, maza lo!"]),
    (["bore", "mood kharab", "udaas", "tension", "pareshan"],
     ["Arre, bore mat ho — ek gaana sun lo ya bahar thodi der ghoom aao, mood fresh ho jayega.",
      "Koi baat nahi, kabhi kabhi aisa hota hai. Ek cup chai pi lo, sab theek ho jayega.",
      "Main hun na — bolo, kya karun? Joke sunau ya timer laga ke break le lo?"]),
    (["tum kya kar", "kya kar sakte", "madad", "help", "kya kya kar"],
     ["Main alarm laga sakta hun, timer, stopwatch, time-date-mausam bata sakta hun, app khol sakta hun, aur call lagane me madad kar sakta hun. Bas bolo!",
      "Tum mujhse alarm, timer, mausam, time, app kholna — ye sab karwa sakte ho. Aur haan, baat bhi kar sakte ho!"]),
    (["tum acche", "tum best", "good job", "shabash", "wah"],
     ["Arre, shukriya! Tumhare munh se sunke aur achha laga.",
      "Thank you! Main to bas tumhare liye hi bana hun."]),
    (["kya kar rahe", "kya kar raha", "what are you doing"],
     ["Bas tumhara intezar kar raha tha — bolo, kya karun?",
      "Tumhare liye ready hun, bolo kya chahiye?"]),
    (["i love you", "pyaar", "tumse pyaar"],
     ["Arre, ye to badi baat hai! Main to tumhara assistant hun, par tumhari baat sunke achha laga."]),
    (["kaisa din", "din kaisa", "aaj ka din"],
     ["Din to tumhare haath me hai — main bas itna kahunga, aaj kuch achha hoga!",
      "Aaj ka din tumhara hai, jo karna hai kar lo — main saath hun!"]),
]

# Fallback: when nothing matches and intent is unknown — talk like a friend, not an error.
FALLBACKS = [
    "Samajh nahi aaya, phir se bolo? Main sun raha hun.",
    "Hmm, ye wali baat meri samajh me nahi aayi — ek baar aur bolo, thoda aaram se.",
    "Arre, ye main nahi kar sakta abhi — alarm, timer, mausam, time ya call bolo, wo kar dunga.",
    "Kuch samajh nahi aaya… tum dobara bolo, main dhyaan se sununga.",
]

def _norm(text):
    return " " + str(text).lower().strip() + " "

def is_small_talk(text):
    """True if the text is chat, not a device command."""
    t = _norm(text)
    return any(_matches(t, kw) for kws, _ in SMALL_TALK for kw in kws)

def chat_reply(text, gender="female"):
    """Return a Hinglish conversational reply, or None if not small talk.
    gender: 'female' or 'male' — changes dunga/dungi in the who-are-you lines.
    """
    t = _norm(text)
    for keywords, replies in SMALL_TALK:
        if any(_matches(t, kw) for kw in keywords):
            r = random.choice(replies)
            if gender == "male":
                r = r.replace("kar dungi", "kar dunga").replace("aa jaungi", "aa jaunga").replace("sun rahi", "sun raha")
            else:
                r = r.replace("kar dunga", "kar dungi").replace("aa jaunga", "aa jaungi").replace("sun raha hun", "sun rahi hun")
            return r
    return None

def fallback_reply():
    """Friendly 'didn't catch that' reply — never a dead error."""
    return random.choice(FALLBACKS)

def reply_for(text, intent=None, gender="female"):
    """One entry point for the app:
    - small talk -> chatty reply
    - unknown / low confidence -> friendly fallback
    - real command intent -> None (the command handler speaks instead)
    Commands win over small talk: 'kal subah 6 baje alarm laga do' is a
    command, not a greeting, even though it contains 'subah'.
    """
    if intent not in (None, "unknown"):
        return None
    r = chat_reply(text, gender=gender)
    if r:
        return r
    if intent in (None, "unknown"):
        return fallback_reply()
    return None

if __name__ == "__main__":
    tests = [
        "namaste", "tum kaise ho", "tum kaun ho", "mujhe ek joke sunao",
        "shukriya", "bye", "aaj khana kya khau", "bore ho raha hun",
        "tum kya kar sakte ho", "tum acche ho", "kuch samajh nahi aaya wala text xyz",
    ]
    for t in tests:
        print(f"{t!r:45s} -> {reply_for(t, intent='unknown')}")
