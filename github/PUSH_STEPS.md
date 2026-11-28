# GitHub pe push kaise karein — PUSH_STEPS.md

Simple steps, Hinglish me. Pehle GitHub account me login raho.

## 1. GitHub pe naya repo banao

1. github.com pe jao > top right `+` > `New repository`.
2. Repository name: `voice_command_ai`
3. Description: `Tiny offline voice-command model (Hindi / Hinglish / English) — Tiny CNN, ONNX int8, Flutter + React`
4. Public select karo.
5. `Add a README file` ko **tick mat karo** — README humare paas pehle se hai.
6. `Create repository` dabao. Tumhe ek khali repo milega.

## 2. Apne computer / VM pe push karo

Terminal me, `voice_command_ai` folder ke andar:

```bash
cd voice_command_ai
git init
git add .
git status
# Check karo: train.csv, notebook, README, LICENSE sab dikhne chahiye.
# model/intent_model_int8.onnx tabhi dikhega jab wo Colab se aa gaya ho.
# Agar model abhi nahi aaya, to wo baad me alag commit me aayega — theek hai.
git commit -m "v1: Tiny CNN intent model, dataset (2594 sentences), Colab notebook"
git branch -M main
git remote add origin https://github.com/<tumhara-username>/voice_command_ai.git
git push -u origin main
```

`<tumhara-username>` ki jagah apna GitHub username likho.

## 3. Baad me update kaise karein

Jab v2 model ya nayi files aayein:

```bash
git add .
git commit -m "v2: retrained Tiny CNN, accuracy update"
git push
```

## 4. Check karo

github.com pe repo kholo — README, `data/`, `training/` sab dikhna chahiye.
Repo ka link README me aur Hugging Face model card me daal dena.
