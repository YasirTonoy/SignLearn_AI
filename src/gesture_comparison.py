from utils.config import CONFIDENCE_THRESHOLD


def compare_gesture(
    predicted_label,
    target_label,
    confidence=1.0,
    min_confidence=CONFIDENCE_THRESHOLD,
):
    """Compare a predicted gesture against a target sign label."""
    target = str(target_label).strip().upper()
    predicted = str(predicted_label).strip().upper()
    score = float(confidence)

    has_model = predicted_label != "No model"
    confident = has_model and score >= min_confidence
    is_match = has_model and confident and predicted == target

    return {
        "target": target,
        "predicted": str(predicted_label),
        "confidence": score,
        "has_model": has_model,
        "confident": confident,
        "is_match": is_match,
    }
