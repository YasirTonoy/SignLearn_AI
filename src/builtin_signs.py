import math
import numpy as np


def _dist(p1, p2):
    return float(math.hypot(p1.x - p2.x, p1.y - p2.y))


def _cos_angle(a, b, c):
    """Cosine of angle at point b formed by segments b->a and b->c."""
    v1x, v1y = a.x - b.x, a.y - b.y
    v2x, v2y = c.x - b.x, c.y - b.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


def _finger_extended(lm, mcp_idx, pip_idx, dip_idx, tip_idx):
    """Return True when a non-thumb finger is clearly extended."""
    wrist = lm[0]
    d_tip = _dist(wrist, lm[tip_idx])
    d_pip = _dist(wrist, lm[pip_idx])
    d_mcp = _dist(wrist, lm[mcp_idx])
    straightness = -_cos_angle(lm[mcp_idx], lm[pip_idx], lm[tip_idx])
    return d_tip > d_pip * 1.08 and d_tip > d_mcp * 1.25 and straightness > 0.55


def _thumb_extended(lm, palm_size):
    """Return True when thumb is extended away from the palm."""
    d_pinky_mcp = _dist(lm[4], lm[17])
    d_index_mcp = _dist(lm[4], lm[5])
    straightness = -_cos_angle(lm[2], lm[3], lm[4])
    return (
        d_pinky_mcp > palm_size * 1.02
        and d_index_mcp > palm_size * 0.52
        and straightness > 0.45
    )


def classify_builtin_sign(results):
    """Classify 17+ static hand signs from MediaPipe hand landmarks & gestures.

    Returns (label, confidence) where label matches lessons/lesson_data.json.
    """
    hand_landmarks = getattr(results, "hand_landmarks", None)
    if not hand_landmarks or len(hand_landmarks[0]) != 21:
        return "None", 0.0

    lm = hand_landmarks[0]
    palm_size = max(_dist(lm[0], lm[9]), 1e-4)

    # Check MediaPipe's trained GestureRecognizer output when available
    mp_name, mp_score = "None", 0.0
    gestures = getattr(results, "gestures", None)
    if gestures and gestures[0]:
        top = gestures[0][0]
        cand = getattr(top, "category_name", "") or ""
        if cand and cand != "None":
            mp_name = cand
            mp_score = float(getattr(top, "score", 0.0))

    thumb = _thumb_extended(lm, palm_size)
    index = _finger_extended(lm, 5, 6, 7, 8)
    middle = _finger_extended(lm, 9, 10, 11, 12)
    ring = _finger_extended(lm, 13, 14, 15, 16)
    pinky = _finger_extended(lm, 17, 18, 19, 20)

    pinch_dist = _dist(lm[4], lm[8]) / palm_size
    index_middle_gap = _dist(lm[8], lm[12]) / palm_size

    # 1. OK / Fine (thumb + index form circle, middle + ring + pinky extended)
    if pinch_dist < 0.42 and middle and ring and pinky:
        return "OK", 0.90

    # 2. Pinch / Small (thumb + index touching, ring + pinky curled)
    if pinch_dist < 0.36 and not ring and not pinky:
        return "PINCH", 0.85

    # 3. Trust high-confidence MediaPipe Thumb_Up / Thumb_Down / ILoveYou
    if mp_name == "Thumb_Up" and mp_score >= 0.65:
        return "YES", min(0.98, max(0.80, mp_score))
    if mp_name == "Thumb_Down" and mp_score >= 0.65:
        return "NO", min(0.98, max(0.80, mp_score))
    if mp_name == "ILoveYou" and mp_score >= 0.65:
        return "I_LOVE_YOU", min(0.98, max(0.82, mp_score))

    pattern = (thumb, index, middle, ring, pinky)

    # 4. Thumb only (up vs down)
    if pattern == (True, False, False, False, False):
        dy = (lm[4].y - lm[2].y) / palm_size
        if dy < -0.18:
            return "YES", 0.88
        if dy > 0.18:
            return "NO", 0.88

    # 5. Call Me / Same (thumb + pinky)
    if pattern == (True, False, False, False, True):
        return "CALL_ME", 0.90

    # 6. I Love You (thumb + index + pinky)
    if pattern == (True, True, False, False, True):
        return "I_LOVE_YOU", 0.90

    # 7. Strong / Courage (index + pinky, thumb tucked)
    if pattern == (False, True, False, False, True):
        return "STRONG", 0.88

    # 8. Peace / Two vs Together / Letter U (index + middle)
    if pattern == (False, True, True, False, False):
        if index_middle_gap >= 0.40:
            score = max(0.86, mp_score if mp_name == "Victory" else 0.86)
            return "PEACE", min(0.98, score)
        return "TOGETHER", 0.86

    # 9. Three (ASL 3: thumb + index + middle)
    if pattern == (True, True, True, False, False):
        return "THREE", 0.86

    # 10. Water / W (index + middle + ring)
    if pattern == (False, True, True, True, False):
        return "WATER", 0.88

    # 11. Four (index + middle + ring + pinky)
    if pattern == (False, True, True, True, True):
        return "FOUR", 0.89

    # 12. Hello / Five / Stop (all 5 fingers open)
    if pattern == (True, True, True, True, True):
        score = max(0.88, mp_score if mp_name == "Open_Palm" else 0.88)
        return "HELLO", min(0.98, score)

    # 13. Letter L / Left (thumb + index)
    if pattern == (True, True, False, False, False):
        return "L_SIGN", 0.87

    # 14. One / Look (only index)
    if pattern == (False, True, False, False, False):
        score = max(0.87, mp_score if mp_name == "Pointing_Up" else 0.87)
        return "ONE", min(0.98, score)

    # 15. Me / I (only pinky)
    if pattern == (False, False, False, False, True):
        return "ME_I", 0.86

    # 16. Wait / Hold (closed fist)
    if pattern == (False, False, False, False, False):
        score = max(0.84, mp_score if mp_name == "Closed_Fist" else 0.84)
        return "WAIT", min(0.96, score)

    # 17. Fallback to MediaPipe's top gesture if it has good confidence
    fallback_map = {
        "Open_Palm": "HELLO",
        "Victory": "PEACE",
        "Pointing_Up": "ONE",
        "Closed_Fist": "WAIT",
    }
    if mp_name in fallback_map and mp_score >= 0.60:
        return fallback_map[mp_name], mp_score

    return "None", 0.0
