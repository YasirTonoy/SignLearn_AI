# SignLearn AI

AI-Powered Sign Language Learning Assistant — a bilingual (Bangla & English) webcam translator supporting **17 built-in static signs**, **7 built-in movement signs** (`HELP`, `THANK_YOU`, `PLEASE`, `SORRY`, `WAVE_HELLO`, `COME_HERE`, `STOP_SHAKING`), custom sign training, **Kaggle dataset import**, an **Ultron-style voice engine**, and a **Streamlit Studio dashboard**.

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --timeout 180 --retries 10
```

## Live Translator (Static + Movement Signs + Ultron Voice)

```powershell
python main.py practice
```

- Displays meanings in **English and Bangla** on a `1040×560` dark-glass HUD and speaks the English meaning in an **Ultron** robotic voice.
- Controls: `V` toggles Ultron voice, `C` clears recent translations, `Q` or `Esc` quits.
- Optional flags: `--builtin`, `--no-voice`, `--standard-voice`, `--target <SIGN>`.

## Import a Kaggle Dataset

Option A — Unzip any Kaggle dataset (ASL Alphabet, BDSL49, etc.) into `dataset/raw/<folder>` and run:

```powershell
python main.py import-kaggle dataset/raw/<folder> --max-per-class 150
python main.py train
```

Option B — Download directly by Kaggle slug (requires `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`):

```powershell
python main.py import-kaggle grassknoted/asl-alphabet --max-per-class 100
python main.py train
```

## Teach Custom Static or Movement Signs

Static sign:
```powershell
python main.py collect GOOD_MORNING --en "Good morning" --bn "শুভ সকাল"
python main.py train
```

Movement sign (`20`-frame sequence):
```powershell
python main.py collect-motion HELP --en "Help" --bn "সাহায্য করুন"
python main.py train-motion
```

## Dashboard

```powershell
streamlit run dashboard/app.py
```
