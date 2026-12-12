from utils.config import CONFIDENCE_THRESHOLD
from utils.data_utils import lookup_sign_meaning


def prediction_message(
    label,
    confidence,
    min_confidence=CONFIDENCE_THRESHOLD,
):
    """Format a live recognition message for display on the camera frame."""
    if label == "No model":
        return "Train a model first"

    if label == "None":
        return "Show a clear hand gesture"

    if confidence < min_confidence:
        return f"Uncertain: {label} ({confidence:.0%})"

    return f"Prediction: {label} ({confidence:.0%})"


def bilingual_meaning_lines(
    label,
    confidence,
    meanings=None,
    min_confidence=CONFIDENCE_THRESHOLD,
):
    """Return (primary_line, secondary_line, spoken_phrase) in English & Bangla."""
    if label == "No model":
        return "Train a model first", "প্রথমে মডেল ট্রেইন করুন", None

    if label == "None":
        return (
            "Hand detected — show a sign",
            "হাত দেখা গেছে — পরিচিত ইশারা দেখান",
            None,
        )

    meaning = lookup_sign_meaning(label, meanings)
    en_text = meaning["en"]
    bn_text = meaning["bn"]

    if confidence < min_confidence:
        return (
            f"Uncertain: {en_text} ({confidence:.0%})",
            f"সম্ভাব্য: {bn_text} [{label}]",
            None,
        )

    return (
        f"Meaning: {en_text} ({confidence:.0%})",
        f"অর্থ: {bn_text} [{label}]",
        en_text,
    )


def target_feedback_message(comparison):
    """Format feedback comparing the predicted gesture to a target sign."""
    if not comparison["has_model"]:
        return "Train a model first"

    target = comparison["target"]
    predicted = comparison["predicted"]
    confidence = comparison["confidence"]

    if comparison["is_match"]:
        return f"Target {target}: Correct! ({confidence:.0%})"

    if not comparison["confident"]:
        return f"Target {target}: Hold steady ({predicted} {confidence:.0%})"

    return f"Target {target}: Saw {predicted} ({confidence:.0%})"
