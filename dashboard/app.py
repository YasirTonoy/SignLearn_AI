import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dynamic_signs import get_motion_sample_counts
from src.gesture_recognition import get_sample_counts
from src.progress_tracker import load_progress_history
from utils.config import MODEL_FILE, MODEL_METADATA_FILE, MOTION_MODEL_FILE
from utils.data_utils import ensure_project_directories, load_lesson_config

SIGN_GESTURE_TIPS = {
    "HELLO": "Static: All 5 fingers open and spread",
    "YES": "Static: Thumb pointing straight up, other fingers curled",
    "NO": "Static: Thumb pointing down, other fingers curled",
    "PEACE": "Static: Index and middle fingers raised in a V",
    "TOGETHER": "Static: Index and middle fingers raised together (U)",
    "ONE": "Static: Only index finger pointing up",
    "THREE": "Static: Thumb, index, and middle fingers extended",
    "WATER": "Static: Index, middle, and ring fingers extended (W)",
    "FOUR": "Static: Four fingers up with thumb tucked",
    "WAIT": "Static: Closed fist",
    "OK": "Static: Thumb & index tips touching in a circle, 3 fingers up",
    "PINCH": "Static: Thumb & index pinched together, other fingers curled",
    "CALL_ME": "Static: Thumb and pinky extended (Shaka / Y)",
    "I_LOVE_YOU": "Static: Thumb, index, and pinky extended",
    "STRONG": "Static: Index and pinky extended, thumb tucked",
    "L_SIGN": "Static: Thumb and index extended at 90 degrees (L)",
    "ME_I": "Static: Only pinky finger extended (I)",
    "HELP": "Movement: Closed fist or thumbs-up lifting sharply upward",
    "THANK_YOU": "Movement: Open flat hand sweeping smoothly downward",
    "PLEASE": "Movement: Open hand moving in a circular chest motion",
    "SORRY": "Movement: Closed fist moving in a circular motion",
    "WAVE_HELLO": "Movement: Open hand waving left and right",
    "COME_HERE": "Movement: Hand bobbing up and down repeatedly",
    "STOP_SHAKING": "Movement: Pointing/two fingers shaking left and right",
}


def _load_model_metadata(root):
    path = Path(root) / MODEL_METADATA_FILE
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _inject_styles():
    st.markdown(
        """
        <style>
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f3d3e 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 14px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.2rem;
            color: #f8fafc;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            font-size: 0.98rem;
            color: #cbd5e1;
            margin: 0;
        }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.35);
            margin-right: 0.45rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="SignLearn AI Studio",
        page_icon="🤟",
        layout="wide",
    )
    ensure_project_directories(ROOT)
    _inject_styles()

    lesson_cfg = load_lesson_config(ROOT)
    language = lesson_cfg.get("language", "BdSL + ASL (Bangla & English)")
    meanings = lesson_cfg.get("meanings", {})
    counts = get_sample_counts(ROOT)
    motion_counts = get_motion_sample_counts(ROOT)
    history = load_progress_history(ROOT)
    model_path = ROOT / MODEL_FILE
    motion_model_path = ROOT / MOTION_MODEL_FILE
    model_ready = model_path.exists() and model_path.stat().st_size > 0
    motion_ready = motion_model_path.exists() and motion_model_path.stat().st_size > 0
    metadata = _load_model_metadata(ROOT)

    st.markdown(
        f"""
        <div class="hero-box">
            <div style="margin-bottom: 0.5rem;">
                <span class="pill">BILINGUAL: BANGLA & ENGLISH</span>
                <span class="pill">ULTRON VOICE READY</span>
                <span class="pill">17 STATIC + 7 MOVEMENT SIGNS</span>
            </div>
            <div class="hero-title">SignLearn AI — Sign Language Learning Studio</div>
            <p class="hero-sub">Active Language Profile: <strong>{language}</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_attempts = len(history) if history is not None else 0
    if history is not None and total_attempts > 0:
        correct_count = int(
            history["correct"].astype(str).str.lower().isin(["true", "1"]).sum()
        )
        practice_acc = f"{(correct_count / total_attempts):.1%}"
    else:
        practice_acc = "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Active Engine",
        "Custom + Motion" if model_ready else "Built-in Static + Motion",
    )
    c2.metric("Dictionary Signs", len(meanings))
    c3.metric(
        "Collected Samples",
        (sum(counts.values()) if counts else 0)
        + (sum(motion_counts.values()) if motion_counts else 0),
    )
    c4.metric("Practice Accuracy", practice_acc)

    tab_dict, tab_data, tab_hist, tab_cli = st.tabs(
        [
            "Sign Dictionary (Bangla & English)",
            "Model, Kaggle & Datasets",
            "Practice History",
            "Quick Commands",
        ]
    )

    with tab_dict:
        st.subheader("Supported Static & Movement Signs")
        query = st.text_input(
            "Filter signs by label, English, Bangla, or type (Static / Movement)",
            placeholder="e.g. Help, সাহায্য, Movement, Hello, হ্যালো...",
        )
        rows = []
        for label, vals in meanings.items():
            if label in {"Open_Palm", "Thumb_Up", "Thumb_Down", "Victory", "Pointing_Up", "Closed_Fist", "ILoveYou"}:
                continue
            en_val = vals.get("en", label)
            bn_val = vals.get("bn", "")
            tip = SIGN_GESTURE_TIPS.get(label, "Custom sign")
            if query:
                q = query.strip().lower()
                if (
                    q not in label.lower()
                    and q not in en_val.lower()
                    and q not in bn_val.lower()
                    and q not in tip.lower()
                ):
                    continue
            rows.append(
                {
                    "Sign Code": label,
                    "English Meaning": en_val,
                    "Bangla Meaning (বাংলা)": bn_val,
                    "Type & How to Sign": tip,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tab_data:
        st.subheader("Models & Collected Datasets")
        m1, m2, m3 = st.columns(3)
        m1.metric("Static Model", "Trained" if model_ready else "Built-in active")
        m2.metric("Motion Model", "Trained" if motion_ready else "Built-in active")
        m3.metric(
            "Static Test Accuracy",
            f"{metadata.get('accuracy', 0.0):.1%}" if metadata else "N/A",
        )

        if counts:
            st.markdown("#### Static Landmark Samples (`landmarks.csv`)")
            counts_df = pd.DataFrame(
                [{"Label": k, "Samples": v} for k, v in counts.items()]
            )
            left, right = st.columns([2, 1])
            with left:
                st.bar_chart(counts_df.set_index("Label"))
            with right:
                st.dataframe(counts_df, width="stretch", hide_index=True)

        if motion_counts:
            st.markdown("#### Movement Sequence Samples (`motion_sequences.csv`)")
            m_df = pd.DataFrame(
                [{"Label": k, "Sequences": v} for k, v in motion_counts.items()]
            )
            st.dataframe(m_df, width="stretch", hide_index=True)

        if not counts and not motion_counts:
            st.info(
                "No custom dataset collected yet. Built-in 17 static + 7 movement signs "
                "work immediately with `python main.py practice`."
            )

    with tab_hist:
        st.subheader("Logged Practice Attempts")
        if history is not None and total_attempts > 0:
            st.dataframe(
                history.iloc[::-1].reset_index(drop=True),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info(
                "No logged practice attempts yet. Run `python main.py practice --target HELP` "
                "and press `R` to record attempts."
            )

    with tab_cli:
        st.subheader("Run Commands (PowerShell)")
        st.code(
            ".\\.venv\\Scripts\\Activate.ps1\n\n"
            "# 1. Live bilingual translator (17 static + 7 movement signs, Ultron voice)\n"
            "python main.py practice\n\n"
            "# 2. Import a Kaggle dataset (needs ~/.kaggle/kaggle.json) OR local folder in dataset/raw/\n"
            "python main.py import-kaggle grassknoted/asl-alphabet --max-per-class 100\n"
            "python main.py import-kaggle dataset/raw/my_bdsl_folder --max-per-class 150\n"
            "python main.py train\n\n"
            "# 3. Teach custom movement signs\n"
            "python main.py collect-motion HELP --en \"Help\" --bn \"সাহায্য করুন\"\n"
            "python main.py train-motion\n",
            language="powershell",
        )


if __name__ == "__main__":
    main()
