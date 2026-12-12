import os
import cv2
import numpy as np

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _gdi32 = ctypes.windll.gdi32
    _user32 = ctypes.windll.user32

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]
else:
    _gdi32 = None
    _user32 = None


def _get_first_hand_landmarks(results):
    """Extract the 21-landmark list from MediaPipe Tasks or legacy results."""
    if results is None:
        return None

    hand_landmarks = getattr(results, "hand_landmarks", None)
    if hand_landmarks:
        return hand_landmarks[0]

    multi_hand_landmarks = getattr(results, "multi_hand_landmarks", None)
    if multi_hand_landmarks:
        return multi_hand_landmarks[0].landmark

    return None


def extract_features(results):
    """Convert 21 hand landmarks into 63 wrist-normalized numeric features."""
    landmarks = _get_first_hand_landmarks(results)
    if not landmarks or len(landmarks) != 21:
        return None

    points = np.array(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=np.float32,
    )

    # Normalize x, y coordinates relative to the wrist (landmark 0)
    points[:, :2] -= points[0, :2]

    scale = np.max(np.abs(points[:, :2]))
    if scale > 0:
        points[:, :2] /= scale

    return points.flatten()


def _draw_text_items_windows(canvas_bgr, items):
    """Batch-render shaped Unicode text items onto a BGR canvas using Windows GDI."""
    h, w = canvas_bgr.shape[:2]
    bgra = np.ascontiguousarray(
        np.dstack([canvas_bgr, np.full((h, w), 255, dtype=np.uint8)])
    )

    hdc_screen = _user32.GetDC(0)
    hdc = _gdi32.CreateCompatibleDC(hdc_screen)
    bmi = _BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    bmi.biWidth = w
    bmi.biHeight = -h
    bmi.biPlanes = 1
    bmi.biBitCount = 32

    bits = ctypes.c_void_p()
    hbm = _gdi32.CreateDIBSection(
        hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0
    )
    old_bm = _gdi32.SelectObject(hdc, hbm)
    ctypes.memmove(bits, bgra.ctypes.data, bgra.nbytes)
    _gdi32.SetBkMode(hdc, 1)

    font_cache = {}
    try:
        for text, rect_coords, color_bgr, size, bold in items:
            key = (size, bold)
            hfont = font_cache.get(key)
            if hfont is None:
                weight = 700 if bold else 400
                hfont = _gdi32.CreateFontW(
                    -size, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 5, 0, "Nirmala UI"
                )
                font_cache[key] = hfont

            _gdi32.SelectObject(hdc, hfont)
            b, g, r = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))
            _gdi32.SetTextColor(hdc, (b << 16) | (g << 8) | r)
            x1, y1, x2, y2 = rect_coords
            rc = _RECT(x1, y1, x2, y2)
            _user32.DrawTextW(hdc, str(text), -1, ctypes.byref(rc), 0x8820)
    finally:
        for hfont in font_cache.values():
            _gdi32.DeleteObject(hfont)

    out = np.frombuffer(
        (ctypes.c_ubyte * bgra.nbytes).from_address(bits.value),
        dtype=np.uint8,
    ).reshape((h, w, 4))
    canvas_bgr[:, :, :] = out[:, :, :3]

    _gdi32.SelectObject(hdc, old_bm)
    _gdi32.DeleteObject(hbm)
    _gdi32.DeleteDC(hdc)
    _user32.ReleaseDC(0, hdc_screen)


def draw_status(
    frame,
    message,
    position=(15, 12),
    color=(0, 255, 0),
    subtitle=None,
):
    """Render a compact status banner directly onto a camera frame."""
    lines = [(str(message), (position[0], position[1], frame.shape[1] - 12, 80), color, 22, True)]
    if subtitle:
        lines.append((str(subtitle), (position[0], position[1] + 28, frame.shape[1] - 12, 90), (220, 225, 235), 18, False))

    banner_height = min(frame.shape[0], 20 + len(lines) * 34)
    overlay = frame[:banner_height, :].copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], banner_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame[:banner_height, :], 0.25, 0, frame[:banner_height, :])

    if _gdi32 is not None and _user32 is not None:
        _draw_text_items_windows(frame[:banner_height, :], lines)
    else:
        for idx, (text, rect, col, _, _) in enumerate(lines):
            cv2.putText(
                frame,
                text[:70],
                (rect[0], rect[1] + 22 + idx * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                col,
                2,
                cv2.LINE_AA,
            )


def _draw_corner_reticle(canvas, x1, y1, x2, y2, color=(235, 185, 40), length=22):
    """Draw sleek HUD corner brackets around the webcam viewport."""
    corners = [
        ((x1, y1), (x1 + length, y1), (x1, y1 + length)),
        ((x2, y1), (x2 - length, y1), (x2, y1 + length)),
        ((x1, y2), (x1 + length, y2), (x1, y2 - length)),
        ((x2, y2), (x2 - length, y2), (x2, y2 - length)),
    ]
    for origin, horiz, vert in corners:
        cv2.line(canvas, origin, horiz, color, 2, cv2.LINE_AA)
        cv2.line(canvas, origin, vert, color, 2, cv2.LINE_AA)


def render_hud_frame(
    camera_frame,
    mode_label,
    english_text,
    bangla_text,
    sign_code="",
    confidence=0.0,
    hand_detected=False,
    voice_enabled=True,
    recent_items=None,
    controls_hint="V: Ultron Voice   C: Clear   Q: Quit",
    accent_bgr=(115, 225, 55),
):
    """Compose a professional 1040x560 dark-slate HUD combining webcam & bilingual panel."""
    canvas_w, canvas_h = 1040, 560
    canvas = np.full((canvas_h, canvas_w, 3), (26, 19, 15), dtype=np.uint8)

    # Top header bar
    cv2.rectangle(canvas, (0, 0), (canvas_w, 48), (38, 27, 21), -1)
    cv2.line(canvas, (0, 48), (canvas_w, 48), (72, 55, 42), 1)

    # Place resized camera viewport on left
    cam_x, cam_y, cam_w, cam_h = 20, 64, 640, 468
    resized = cv2.resize(camera_frame, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)
    canvas[cam_y : cam_y + cam_h, cam_x : cam_x + cam_w] = resized
    cv2.rectangle(canvas, (cam_x, cam_y), (cam_x + cam_w, cam_y + cam_h), (70, 56, 44), 1)
    reticle_color = (120, 230, 80) if hand_detected else (215, 165, 55)
    _draw_corner_reticle(canvas, cam_x, cam_y, cam_x + cam_w, cam_y + cam_h, color=reticle_color)

    # Right sidebar container
    panel_x, panel_y, panel_w, panel_h = 680, 64, 340, 468
    cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (36, 26, 20), -1)
    cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (75, 58, 45), 1)

    # Meaning card inside right sidebar
    card_x1, card_y1 = panel_x + 16, panel_y + 16
    card_x2, card_y2 = panel_x + panel_w - 16, panel_y + 236
    cv2.rectangle(canvas, (card_x1, card_y1), (card_x2, card_y2), (48, 34, 26), -1)
    cv2.rectangle(canvas, (card_x1, card_y1), (card_x2, card_y2), accent_bgr, 1)

    # Confidence progress bar
    bar_x1, bar_y1 = card_x1 + 14, card_y2 - 26
    bar_x2, bar_y2 = card_x2 - 14, card_y2 - 14
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (28, 22, 18), -1)
    fill_w = int((bar_x2 - bar_x1) * max(0.0, min(1.0, float(confidence))))
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), accent_bgr, -1)

    # Voice status card
    voice_y1, voice_y2 = card_y2 + 14, card_y2 + 68
    cv2.rectangle(canvas, (card_x1, voice_y1), (card_x2, voice_y2), (44, 32, 24), -1)
    cv2.rectangle(canvas, (card_x1, voice_y1), (card_x2, voice_y2), (75, 58, 45), 1)
    dot_color = (90, 225, 110) if voice_enabled else (80, 90, 225)
    cv2.circle(canvas, (card_x1 + 18, (voice_y1 + voice_y2) // 2), 6, dot_color, -1)

    # Recent signs card
    rec_y1, rec_y2 = voice_y2 + 14, panel_y + panel_h - 46
    cv2.rectangle(canvas, (card_x1, rec_y1), (card_x2, rec_y2), (40, 29, 22), -1)
    cv2.rectangle(canvas, (card_x1, rec_y1), (card_x2, rec_y2), (68, 53, 42), 1)

    # Hand status dot in header
    cv2.circle(canvas, (canvas_w - 170, 24), 5, (90, 230, 120) if hand_detected else (90, 175, 245), -1)

    conf_pct = f"{confidence:.0%}" if confidence > 0 else "--"
    badge = f"SIGN: {sign_code}  •  {conf_pct}" if sign_code else f"CONFIDENCE: {conf_pct}"
    voice_label = "ULTRON VOICE: ACTIVE" if voice_enabled else "ULTRON VOICE: MUTED"
    hand_status = "HAND LOCKED" if hand_detected else "SCANNING HAND"

    text_items = [
        ("SIGNLEARN AI  •  BILINGUAL SIGN TRANSLATOR", (20, 11, 640, 42), (245, 245, 250), 20, True),
        (mode_label, (660, 13, 850, 42), (235, 190, 90), 15, True),
        (hand_status, (canvas_w - 156, 13, canvas_w - 16, 42), (215, 225, 235), 15, True),
        ("ENGLISH MEANING", (card_x1 + 14, card_y1 + 12, card_x2 - 14, card_y1 + 32), (170, 160, 150), 13, True),
        (english_text, (card_x1 + 14, card_y1 + 34, card_x2 - 14, card_y1 + 74), (255, 255, 255), 24, True),
        ("BANGLA MEANING (বাংলা অর্থ)", (card_x1 + 14, card_y1 + 86, card_x2 - 14, card_y1 + 108), (170, 160, 150), 13, True),
        (bangla_text, (card_x1 + 14, card_y1 + 110, card_x2 - 14, card_y1 + 152), (140, 240, 190), 24, True),
        (badge, (card_x1 + 14, card_y1 + 162, card_x2 - 14, card_y1 + 186), accent_bgr, 14, True),
        (voice_label, (card_x1 + 34, voice_y1 + 16, card_x2 - 14, voice_y2 - 10), (235, 240, 245), 16, True),
        ("RECENT TRANSLATIONS", (card_x1 + 14, rec_y1 + 10, card_x2 - 14, rec_y1 + 30), (170, 160, 150), 13, True),
        (controls_hint, (card_x1, panel_y + panel_h - 32, card_x2, panel_y + panel_h - 6), (175, 180, 190), 14, False),
    ]

    history = recent_items or []
    if not history:
        text_items.append(
            ("Show a hand sign to begin...", (card_x1 + 14, rec_y1 + 38, card_x2 - 14, rec_y2 - 10), (135, 140, 150), 15, False)
        )
    else:
        for idx, item in enumerate(history[:4]):
            y_pos = rec_y1 + 36 + idx * 24
            text_items.append(
                (f"• {item}", (card_x1 + 14, y_pos, card_x2 - 14, y_pos + 22), (220, 225, 232), 14, False)
            )

    if _gdi32 is not None and _user32 is not None:
        _draw_text_items_windows(canvas, text_items)
    else:
        for text, rect, col, size, _ in text_items:
            cv2.putText(
                canvas,
                str(text)[:40],
                (rect[0], rect[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 if size >= 20 else 0.45,
                col,
                1,
                cv2.LINE_AA,
            )

    return canvas
