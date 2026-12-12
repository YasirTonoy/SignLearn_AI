import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2

from src.camera import Camera
from src.dynamic_signs import (
    DynamicSignTracker,
    collect_motion_sample,
    get_motion_sample_counts,
    load_motion_model,
    train_motion_model,
)
from src.gesture_comparison import compare_gesture
from src.gesture_recognition import (
    collect_sample,
    get_sample_counts,
    load_model,
    predict_builtin_gesture,
    predict_gesture,
    train_model,
)
from src.hand_detection import HandDetector
from src.kaggle_importer import import_kaggle_dataset
from src.landmark_extraction import extract_features, render_hud_frame
from src.progress_tracker import record_attempt
from src.speech import SpeechEngine
from utils.config import CONFIDENCE_THRESHOLD, MOTION_SEQ_LEN
from utils.data_utils import (
    ensure_project_directories,
    load_lesson_config,
    lookup_sign_meaning,
    save_sign_meaning,
)

ROOT = Path(__file__).resolve().parent
WINDOW_NAME = "SignLearn AI"
STABILITY_FRAMES = 4
SPEAK_COOLDOWN_SEC = 3.2


def _configure_console_utf8():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _build_motion_frame_entry(results, features, static_label="None"):
    lm = results.hand_landmarks[0]
    wrist = lm[0]
    mid_mcp = lm[9]
    palm = max(math.hypot(wrist.x - mid_mcp.x, wrist.y - mid_mcp.y), 1e-4)
    return {
        "wrist_x": float(wrist.x),
        "wrist_y": float(wrist.y),
        "palm_size": float(palm),
        "static": static_label,
        "features": features,
    }


def run_camera(
    mode,
    label=None,
    target=None,
    use_builtin=False,
    voice_enabled=True,
    ultron_voice=True,
):
    """Run the live webcam HUD for collection, motion collection, or bilingual practice."""
    ensure_project_directories(ROOT)
    lesson_cfg = load_lesson_config(ROOT)
    meanings = lesson_cfg.get("meanings", {})

    model = None if use_builtin else load_model(ROOT)
    motion_model = load_motion_model(ROOT)
    builtin_mode = mode == "practice" and (use_builtin or model is None)

    camera = Camera()
    if not camera.is_opened():
        print("Could not access webcam.")
        camera.release()
        return

    try:
        detector = HandDetector(
            root=ROOT,
            use_gesture_recognizer=builtin_mode,
        )
    except Exception as exc:
        camera.release()
        print(f"Could not initialize hand detector: {exc}")
        return

    speaker = SpeechEngine(
        enabled=(mode == "practice" and voice_enabled),
        ultron_mode=ultron_voice,
    )
    motion_tracker = DynamicSignTracker(window_size=MOTION_SEQ_LEN)

    if mode == "collect":
        saved_for_label = get_sample_counts(ROOT).get(label, 0)
    elif mode == "collect-motion":
        saved_for_label = get_motion_sample_counts(ROOT).get(label, 0)
    else:
        saved_for_label = 0

    recording_motion = False
    recorded_frames = []

    stable_label = None
    stable_count = 0
    last_spoken_label = None
    last_spoken_time = 0.0
    recent_history = deque(maxlen=4)

    if mode == "practice":
        mode_tag = "STATIC + MOTION" if builtin_mode else "CUSTOM + MOTION"
        print(
            f"SignLearn AI started ({mode_tag} | Ultron Voice: {'ON' if speaker.enabled else 'OFF'})"
        )
    elif mode == "collect-motion":
        mode_tag = f"MOTION COLLECT: {label}"
        print(
            f"Motion sequence collection started for '{label}'! "
            f"(Press S to capture {MOTION_SEQ_LEN}-frame movement, Q to quit)"
        )
    else:
        mode_tag = f"COLLECT: {label}"
        print(f"Collection started for '{label}'! (S: Save, Q: Quit)")

    try:
        while True:
            success, frame = camera.get_frame()
            if not success or frame is None:
                break

            frame, results = detector.detect(frame)
            features = extract_features(results)
            hand_detected = features is not None
            last_comparison = None

            if mode == "collect":
                meaning = lookup_sign_meaning(label, meanings)
                hud = render_hud_frame(
                    frame,
                    mode_label=f"COLLECT ({saved_for_label} SAVED)",
                    english_text=f"{label}: {meaning['en']}",
                    bangla_text=meaning["bn"],
                    sign_code=label,
                    confidence=1.0 if hand_detected else 0.0,
                    hand_detected=hand_detected,
                    voice_enabled=False,
                    recent_items=[f"Saved samples for {label}: {saved_for_label}"],
                    controls_hint="S: Save Sample   Q / Esc: Quit",
                    accent_bgr=(115, 225, 55) if hand_detected else (70, 175, 245),
                )
            elif mode == "collect-motion":
                meaning = lookup_sign_meaning(label, meanings)
                if recording_motion:
                    if hand_detected:
                        recorded_frames.append(
                            _build_motion_frame_entry(results, features)
                        )
                    if len(recorded_frames) >= MOTION_SEQ_LEN:
                        collect_motion_sample(recorded_frames, label, ROOT)
                        saved_for_label += 1
                        print(
                            f"Motion sequence saved: {label} (total: {saved_for_label})"
                        )
                        recording_motion = False
                        recorded_frames = []

                progress = (
                    len(recorded_frames) / MOTION_SEQ_LEN
                    if recording_motion
                    else (1.0 if hand_detected else 0.0)
                )
                status_msg = (
                    f"Recording {len(recorded_frames)}/{MOTION_SEQ_LEN}..."
                    if recording_motion
                    else f"{label}: {meaning['en']}"
                )
                hud = render_hud_frame(
                    frame,
                    mode_label=f"MOTION ({saved_for_label} SAVED)",
                    english_text=status_msg,
                    bangla_text=meaning["bn"],
                    sign_code=label,
                    confidence=progress,
                    hand_detected=hand_detected,
                    voice_enabled=False,
                    recent_items=[f"Saved sequences for {label}: {saved_for_label}"],
                    controls_hint="S: Record Motion   Q / Esc: Quit",
                    accent_bgr=(80, 140, 255) if recording_motion else (115, 225, 55),
                )
            elif hand_detected:
                if builtin_mode:
                    static_pred, static_conf = predict_builtin_gesture(results)
                else:
                    static_pred, static_conf = predict_gesture(
                        features, ROOT, model=model
                    )

                motion_pred, motion_conf = motion_tracker.update(
                    results,
                    features,
                    static_pred,
                    motion_model=motion_model,
                )

                if motion_pred is not None:
                    prediction, confidence, is_motion = motion_pred, motion_conf, True
                else:
                    prediction, confidence, is_motion = static_pred, static_conf, False

                if target:
                    last_comparison = compare_gesture(
                        prediction, target, confidence
                    )
                    target_meaning = lookup_sign_meaning(target, meanings)
                    pred_meaning = lookup_sign_meaning(prediction, meanings)
                    accent = (
                        (115, 225, 55)
                        if last_comparison["is_match"]
                        else (70, 185, 245)
                    )
                    status_en = (
                        f"Correct! {target_meaning['en']}"
                        if last_comparison["is_match"]
                        else f"Target: {target_meaning['en']} (Saw {pred_meaning['en']})"
                    )
                    hud = render_hud_frame(
                        frame,
                        mode_label=f"TARGET: {target}",
                        english_text=status_en,
                        bangla_text=target_meaning["bn"],
                        sign_code=f"{prediction} [MOTION]" if is_motion else prediction,
                        confidence=confidence,
                        hand_detected=True,
                        voice_enabled=speaker.enabled,
                        recent_items=list(recent_history),
                        controls_hint="R: Record Attempt   V: Voice   Q: Quit",
                        accent_bgr=accent,
                    )
                else:
                    if prediction in ("None", "No model"):
                        en_text = (
                            "Train a model first"
                            if prediction == "No model"
                            else "Hold or move hand sign..."
                        )
                        bn_text = (
                            "প্রথমে মডেল ট্রেইন করুন"
                            if prediction == "No model"
                            else "স্থির বা চলমান ইশারা দেখান"
                        )
                        accent = (70, 185, 245)
                        sign_badge = ""
                    else:
                        meaning = lookup_sign_meaning(prediction, meanings)
                        en_text = meaning["en"]
                        bn_text = meaning["bn"]
                        sign_badge = (
                            f"{prediction} [MOTION]" if is_motion else prediction
                        )
                        accent = (
                            (235, 195, 65)
                            if is_motion
                            else (
                                (115, 225, 55)
                                if confidence >= CONFIDENCE_THRESHOLD
                                else (70, 185, 245)
                            )
                        )

                    hud = render_hud_frame(
                        frame,
                        mode_label=mode_tag,
                        english_text=en_text,
                        bangla_text=bn_text,
                        sign_code=sign_badge,
                        confidence=confidence,
                        hand_detected=True,
                        voice_enabled=speaker.enabled,
                        recent_items=list(recent_history),
                        controls_hint="V: Ultron Voice   C: Clear   Q: Quit",
                        accent_bgr=accent,
                    )

                    if (
                        prediction not in ("None", "No model")
                        and confidence >= CONFIDENCE_THRESHOLD
                    ):
                        if is_motion:
                            stable_label = prediction
                            stable_count = STABILITY_FRAMES
                        elif prediction == stable_label:
                            stable_count += 1
                        else:
                            stable_label = prediction
                            stable_count = 1

                        now = time.monotonic()
                        if stable_count >= STABILITY_FRAMES and (
                            prediction != last_spoken_label
                            or (now - last_spoken_time) >= SPEAK_COOLDOWN_SEC
                        ):
                            meaning = lookup_sign_meaning(prediction, meanings)
                            tag = "MOTION" if is_motion else "STATIC"
                            print(
                                f"[{tag}] {prediction} ({confidence:.0%}) -> "
                                f"EN: {meaning['en']} | BN: {meaning['bn']}"
                            )
                            speaker.speak(meaning["en"])
                            entry = f"{meaning['en']} ({meaning['bn']})"
                            if not recent_history or recent_history[0] != entry:
                                recent_history.appendleft(entry)
                            last_spoken_label = prediction
                            last_spoken_time = now
                    else:
                        stable_label = None
                        stable_count = 0
            else:
                motion_tracker.update(results, None, "None", motion_model=motion_model)
                stable_label = None
                stable_count = 0
                if target:
                    target_meaning = lookup_sign_meaning(target, meanings)
                    hud = render_hud_frame(
                        frame,
                        mode_label=f"TARGET: {target}",
                        english_text=f"Show sign: {target_meaning['en']}",
                        bangla_text=target_meaning["bn"],
                        sign_code=target,
                        confidence=0.0,
                        hand_detected=False,
                        voice_enabled=speaker.enabled,
                        recent_items=list(recent_history),
                        controls_hint="R: Record Attempt   V: Voice   Q: Quit",
                        accent_bgr=(70, 185, 245),
                    )
                else:
                    hud = render_hud_frame(
                        frame,
                        mode_label=mode_tag,
                        english_text="Show your hand gesture",
                        bangla_text="ক্যামেরার সামনে ইশারা দেখান",
                        sign_code="",
                        confidence=0.0,
                        hand_detected=False,
                        voice_enabled=speaker.enabled,
                        recent_items=list(recent_history),
                        controls_hint="V: Ultron Voice   C: Clear   Q: Quit",
                        accent_bgr=(215, 165, 55),
                    )

            cv2.imshow(WINDOW_NAME, hud)
            key = cv2.waitKey(1) & 0xFF

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            if mode == "collect" and key in (ord("s"), ord("S")):
                if hand_detected:
                    collect_sample(features, label, ROOT)
                    saved_for_label += 1
                    print(f"Sample saved: {label} (total: {saved_for_label})")
                else:
                    print("No hand detected.")

            if mode == "collect-motion" and key in (ord("s"), ord("S")):
                if hand_detected and not recording_motion:
                    recording_motion = True
                    recorded_frames = []
                    print(f"Recording motion for {label}...")
                elif not hand_detected:
                    print("Show your hand before pressing S.")

            if mode == "practice" and key in (ord("v"), ord("V")):
                state = speaker.toggle()
                print(f"Ultron Voice output: {'ON' if state else 'OFF'}")

            if mode == "practice" and key in (ord("c"), ord("C")):
                recent_history.clear()

            if (
                mode == "practice"
                and target
                and key in (ord("r"), ord("R"))
                and last_comparison is not None
                and last_comparison["has_model"]
            ):
                record_attempt(
                    ROOT,
                    last_comparison["target"],
                    last_comparison["predicted"],
                    last_comparison["is_match"],
                )
                status = "correct" if last_comparison["is_match"] else "incorrect"
                print(
                    f"Attempt recorded: target={last_comparison['target']}, "
                    f"predicted={last_comparison['predicted']} ({status})"
                )

            if key in (ord("q"), ord("Q"), 27):
                break

    finally:
        speaker.close()
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


def main():
    _configure_console_utf8()
    ensure_project_directories(ROOT)

    parser = argparse.ArgumentParser(
        description="SignLearn AI - Bilingual (Bangla & English) Sign Language Assistant"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="Collect static webcam sign samples")
    collect.add_argument("label", help="Sign label to record (e.g. HELLO or A)")
    collect.add_argument("--en", help="Optional English meaning for this sign")
    collect.add_argument("--bn", help="Optional Bangla meaning for this sign")

    sub.add_parser("train", help="Train the custom static gesture classifier")

    collect_m = sub.add_parser(
        "collect-motion", help="Collect dynamic movement sign sequences"
    )
    collect_m.add_argument("label", help="Movement sign label (e.g. HELP)")
    collect_m.add_argument("--en", help="Optional English meaning")
    collect_m.add_argument("--bn", help="Optional Bangla meaning")

    sub.add_parser(
        "train-motion", help="Train the custom movement sign classifier"
    )

    imp = sub.add_parser(
        "import-kaggle",
        help="Import a Kaggle dataset (slug or local folder/CSV in dataset/raw/)",
    )
    imp.add_argument(
        "source",
        help="Kaggle dataset slug (owner/dataset) or local folder/CSV path",
    )
    imp.add_argument(
        "--max-per-class",
        type=int,
        default=150,
        help="Maximum samples to import per sign label (default: 150)",
    )
    imp.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing dataset/collected/landmarks.csv before importing",
    )

    practice = sub.add_parser("practice", help="Run live sign recognition HUD")
    practice.add_argument(
        "--target",
        help="Optional target sign label to compare against and log attempts",
    )
    practice.add_argument(
        "--builtin",
        action="store_true",
        help="Use built-in 17 static + 7 movement signs even if custom model exists",
    )
    practice.add_argument(
        "--no-voice",
        action="store_true",
        help="Disable spoken voice output",
    )
    practice.add_argument(
        "--standard-voice",
        action="store_true",
        help="Use standard TTS instead of Ultron voice DSP",
    )

    args = parser.parse_args()

    if args.command in ("collect", "collect-motion"):
        clean_label = args.label.strip().upper()
        if not clean_label:
            parser.error("Label cannot be empty.")
        if args.en or args.bn:
            save_sign_meaning(ROOT, clean_label, english=args.en, bangla=args.bn)
        run_camera(args.command, label=clean_label)

    elif args.command == "train":
        train_model(ROOT)

    elif args.command == "train-motion":
        train_motion_model(ROOT)

    elif args.command == "import-kaggle":
        try:
            summary = import_kaggle_dataset(
                args.source,
                ROOT,
                max_per_class=args.max_per_class,
                replace=args.replace,
            )
            print(
                f"Imported {summary['total_imported']} samples across "
                f"{len(summary['classes'])} classes. Run `python main.py train` next!"
            )
        except Exception as exc:
            print(f"Import failed: {exc}")
            sys.exit(1)

    elif args.command == "practice":
        target = args.target.strip().upper() if args.target else None
        run_camera(
            "practice",
            target=target,
            use_builtin=args.builtin,
            voice_enabled=not args.no_voice,
            ultron_voice=not args.standard_voice,
        )


if __name__ == "__main__":
    main()
