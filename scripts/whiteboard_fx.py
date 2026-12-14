"""
Whiteboard Explainer FX Engine (inspired by GitHub lemomo-ai/lemo-opuscar).
Provides hand-drawn marker strokes, floating marker nib, multiply highlighter sweeps,
spring-animated callout badges, smooth ease-in-out camera pan/zoom, subtle dry-erase
whiteboard sheen, crisp teaching subtitles, and offline marker/pop foley SFX.
"""

import math
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"

# Curated dry-erase marker palette (BGR for OpenCV, RGB for PIL)
PALETTE_RGB = {
    "red": (220, 42, 42),
    "blue": (24, 100, 210),
    "green": (16, 148, 102),
    "orange": (225, 128, 15),
    "purple": (118, 72, 198),
    "dark": (34, 42, 56),
    "yellow_hl": (255, 234, 92),
    "mint_hl": (126, 240, 195),
    "pink_hl": (255, 178, 196),
}


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold and os.path.exists(FONT_BOLD) else FONT_REG
    return ImageFont.truetype(path, size)


# ---------------------------------------------------------------------------
# Camera Pan / Zoom + Whiteboard Gloss Sheen
# ---------------------------------------------------------------------------

def apply_camera(frame_bgr: np.ndarray, zoom: float = 1.0, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Smoothly zoom and pan into normalized focus (cx, cy)."""
    if zoom <= 1.0005:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    crop_w = w / zoom
    crop_h = h / zoom
    x0 = cx * w - crop_w / 2.0
    y0 = cy * h - crop_h / 2.0
    x0 = max(0.0, min(w - crop_w, x0))
    y0 = max(0.0, min(h - crop_h, y0))
    x1, y1 = int(round(x0)), int(round(y0))
    x2, y2 = int(round(x0 + crop_w)), int(round(y0 + crop_h))
    cropped = frame_bgr[y1:y2, x1:x2]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_whiteboard_sheen(frame_bgr: np.ndarray, t_sec: float) -> np.ndarray:
    """Subtle drifting diagonal glossy dry-erase window reflection (lemo-opuscar signature)."""
    h, w = frame_bgr.shape[:2]
    # Compute on low-res grid for speed, then upscale
    sw, sh = 192, 108
    xs = np.linspace(0, 1, sw, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, sh, dtype=np.float32)[:, None]
    phase = (t_sec * 0.06) % 1.6 - 0.3
    diag = (xs * 0.8 + ys * 0.45) - phase
    sheen = np.exp(-((diag - 0.35) ** 2) / 0.018) * 10.0  # gentle +10 brightness sheen
    sheen_full = cv2.resize(sheen, (w, h), interpolation=cv2.INTER_LINEAR)
    out = frame_bgr.astype(np.float32) + sheen_full[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Hand-Drawn Stroke Geometry Generators
# ---------------------------------------------------------------------------

def _jitter(idx: int, total: int, amp: float, seed: int) -> tuple[float, float]:
    t = idx / max(1, total)
    dx = amp * (math.sin(t * 17.3 + seed * 1.7) * 0.6 + math.cos(t * 31.1 + seed * 3.1) * 0.4)
    dy = amp * (math.cos(t * 19.7 + seed * 2.3) * 0.6 + math.sin(t * 29.3 + seed * 4.1) * 0.4)
    return dx, dy


def gen_circle_points(x0, y0, x1, y1, n=90, seed=1) -> list[tuple[float, float]]:
    """Hand-drawn dry-erase ellipse with slight natural overshoot."""
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx, ry = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    pts = []
    # Start near top-left, sweep 385 degrees for authentic marker overlap
    start_ang = -math.pi * 0.65
    sweep = math.pi * 2.12
    for i in range(n):
        u = i / (n - 1)
        ang = start_ang + sweep * u
        # Slight spiral inward on overshoot
        rad_scale = 1.0 + 0.03 * math.sin(u * math.pi * 3 + seed) - 0.035 * max(0.0, u - 0.85) * 5
        jx, jy = _jitter(i, n, amp=2.2, seed=seed)
        px = cx + rx * rad_scale * math.cos(ang) + jx
        py = cy + ry * rad_scale * math.sin(ang) + jy
        pts.append((px, py))
    return pts


def gen_box_points(x0, y0, x1, y1, n_edge=28, seed=2) -> list[tuple[float, float]]:
    """Hand-drawn rounded marker rectangle with subtle wobble."""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0 + 6, y0 - 2)]
    pts = []
    idx = 0
    total = n_edge * 4
    for seg in range(4):
        ax, ay = corners[seg]
        bx, by = corners[seg + 1]
        for i in range(n_edge):
            u = i / n_edge
            jx, jy = _jitter(idx, total, amp=1.8, seed=seed + seg)
            px = ax + (bx - ax) * u + jx
            py = ay + (by - ay) * u + jy
            pts.append((px, py))
            idx += 1
    pts.append(corners[-1])
    return pts


def gen_underline_points(x0, y, x1, n=60, wave=True, seed=3) -> list[tuple[float, float]]:
    pts = []
    for i in range(n):
        u = i / (n - 1)
        px = x0 + (x1 - x0) * u
        arch = -3.0 * math.sin(u * math.pi)
        w = 3.2 * math.sin(u * math.pi * 8.0) if wave else 0.0
        _, jy = _jitter(i, n, amp=1.2, seed=seed)
        pts.append((px, y + arch + w + jy))
    return pts


def gen_arrow_points(x0, y0, x1, y1, curve=0.18, n=50, seed=4):
    """Curved hand-drawn arrow shaft + two arrowhead wings."""
    mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    dx, dy = x1 - x0, y1 - y0
    # Perpendicular offset for nice organic curve
    cx = mx - dy * curve
    cy = my + dx * curve
    shaft = []
    for i in range(n):
        u = i / (n - 1)
        px = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * cx + u ** 2 * x1
        py = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * cy + u ** 2 * y1
        jx, jy = _jitter(i, n, amp=1.2, seed=seed)
        shaft.append((px + jx, py + jy))
    # Arrowhead angle from last tangent
    tx = x1 - shaft[-4][0]
    ty = y1 - shaft[-4][1]
    ang = math.atan2(ty, tx)
    head_len = 22.0
    wing1 = [(x1, y1), (x1 - head_len * math.cos(ang - 0.45), y1 - head_len * math.sin(ang - 0.45))]
    wing2 = [(x1, y1), (x1 - head_len * math.cos(ang + 0.45), y1 - head_len * math.sin(ang + 0.45))]
    return shaft, wing1, wing2


def gen_check_points(cx, cy, size=26, seed=5) -> list[tuple[float, float]]:
    """Hand-drawn checkmark."""
    p0 = (cx - size * 0.45, cy - size * 0.05)
    p1 = (cx - size * 0.08, cy + size * 0.38)
    p2 = (cx + size * 0.55, cy - size * 0.45)
    pts = []
    for i in range(12):
        u = i / 11
        pts.append((p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u))
    for i in range(1, 20):
        u = i / 19
        pts.append((p1[0] + (p2[0] - p1[0]) * u, p1[1] + (p2[1] - p1[1]) * u))
    return pts


# ---------------------------------------------------------------------------
# Drawing Primitives on RGBA Overlay + Floating Marker Nib
# ---------------------------------------------------------------------------

def draw_marker_polyline(
    frame_bgr: np.ndarray,
    pts: list[tuple[float, float]],
    progress: float,
    color_name: str = "red",
    thickness: int = 6,
    show_nib: bool = True,
):
    if progress <= 0.0 or len(pts) < 2:
        return
    p = ease_out_cubic(min(1.0, progress))
    count = max(2, int(round(p * len(pts))))
    sub = pts[:count]
    arr = np.array(sub, dtype=np.int32).reshape((-1, 1, 2))

    rgb = PALETTE_RGB.get(color_name, (220, 42, 42))
    bgr = (rgb[2], rgb[1], rgb[0])

    # Subtle drop shadow for dry-erase depth
    shadow_arr = arr.copy()
    shadow_arr[:, :, 0] += 3
    shadow_arr[:, :, 1] += 4
    overlay = frame_bgr.copy()
    cv2.polylines(overlay, [shadow_arr], False, (30, 35, 45), thickness + 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.22, frame_bgr, 0.78, 0, frame_bgr)

    # Main marker stroke
    cv2.polylines(frame_bgr, [arr], False, bgr, thickness, cv2.LINE_AA)

    # Floating dry-erase marker nib while actively drawing (No Hands style!)
    if show_nib and 0.02 < progress < 0.98:
        tip_x, tip_y = int(sub[-1][0]), int(sub[-1][1])
        # Draw angled marker tip (45 deg up-right)
        body_x, body_y = tip_x + 42, tip_y - 58
        # Soft nib shadow
        cv2.line(frame_bgr, (tip_x + 8, tip_y + 10), (body_x + 12, body_y + 14), (60, 65, 75), 14, cv2.LINE_AA)
        # Colored tip cone
        cv2.line(frame_bgr, (tip_x, tip_y), (tip_x + 12, tip_y - 16), bgr, 7, cv2.LINE_AA)
        # White barrel with color band
        cv2.line(frame_bgr, (tip_x + 12, tip_y - 16), (body_x, body_y), (242, 244, 248), 15, cv2.LINE_AA)
        cv2.line(frame_bgr, (tip_x + 12, tip_y - 16), (body_x, body_y), (185, 192, 204), 2, cv2.LINE_AA)
        cv2.line(frame_bgr, (tip_x + 20, tip_y - 27), (tip_x + 28, tip_y - 38), bgr, 15, cv2.LINE_AA)


def draw_highlighter_rect(
    frame_bgr: np.ndarray,
    x0: int, y0: int, x1: int, y1: int,
    progress: float,
    color_name: str = "yellow_hl",
    alpha: float = 0.42,
):
    """Multiply-like warm fluorescent highlighter sweep across text."""
    if progress <= 0.0:
        return
    p = ease_out_cubic(min(1.0, progress))
    cur_x1 = int(round(x0 + (x1 - x0) * p))
    if cur_x1 <= x0 + 2:
        return
    h, w = frame_bgr.shape[:2]
    rx0, ry0 = max(0, x0), max(0, y0)
    rx1, ry1 = min(w, cur_x1), min(h, y1)
    if rx1 <= rx0 or ry1 <= ry0:
        return

    rgb = PALETTE_RGB.get(color_name, (255, 234, 92))
    bgr = np.array([rgb[2], rgb[1], rgb[0]], dtype=np.float32)

    roi = frame_bgr[ry0:ry1, rx0:rx1].astype(np.float32)
    # Multiply blend preserves dark text crispness while tinting white/light areas brightly
    mult = (roi * (bgr / 255.0))
    blended = roi * (1.0 - alpha) + mult * alpha
    # Slightly brighten midtones for lively highlighter glow
    blended = np.clip(blended * 1.03, 0, 255).astype(np.uint8)
    frame_bgr[ry0:ry1, rx0:rx1] = blended


def draw_callout_badge(
    pil_img: Image.Image,
    text: str,
    x: int,
    y: int,
    progress: float,
    color_name: str = "red",
    font_size: int = 26,
    anchor: str = "tl",
):
    """Spring-animated whiteboard callout pill with accent bar and drop shadow."""
    if progress <= 0.0:
        return
    scale = ease_out_back(min(1.0, progress))
    alpha = int(255 * min(1.0, progress * 2.5))
    font = get_font(font_size, bold=True)

    dummy = ImageDraw.Draw(pil_img)
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 20, 11
    bw = tw + pad_x * 2 + 10
    bh = th + pad_y * 2

    # Position adjustment by anchor
    if anchor == "tr":
        bx = x - bw
        by = y
    elif anchor == "center":
        bx = x - bw // 2
        by = y - bh // 2
    elif anchor == "bc":
        bx = x - bw // 2
        by = y - bh
    else:
        bx, by = x, y

    # Subtle spring pop offset
    by = int(by + (1.0 - scale) * 14)

    accent = PALETTE_RGB.get(color_name, (220, 42, 42))
    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # Soft shadow
    d.rounded_rectangle(
        [bx + 4, by + 6, bx + bw + 4, by + bh + 6],
        radius=12,
        fill=(15, 23, 42, int(alpha * 0.24)),
    )
    # Warm whiteboard card fill
    d.rounded_rectangle(
        [bx, by, bx + bw, by + bh],
        radius=12,
        fill=(255, 254, 250, int(alpha * 0.96)),
        outline=(*accent, alpha),
        width=3,
    )
    # Left accent stripe
    d.rounded_rectangle(
        [bx + 6, by + 7, bx + 13, by + bh - 7],
        radius=3,
        fill=(*accent, alpha),
    )
    # Text
    d.text((bx + 22, by + pad_y - 2), text, font=font, fill=(24, 32, 48, alpha))
    pil_img.alpha_composite(layer)


def draw_step_pill(pil_img: Image.Image, step_text: str, color_name: str = "blue"):
    """Top-right persistent clean chapter badge during screen-recording demos."""
    font = get_font(22, bold=True)
    dummy = ImageDraw.Draw(pil_img)
    bbox = dummy.textbbox((0, 0), step_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw, bh = tw + 34, th + 18
    bx = pil_img.width - bw - 28
    by = 98
    accent = PALETTE_RGB.get(color_name, (24, 100, 210))

    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([bx + 2, by + 4, bx + bw + 2, by + bh + 4], radius=bh // 2, fill=(15, 23, 42, 55))
    d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh // 2, fill=(*accent, 235))
    d.text((bx + 17, by + 7), step_text, font=font, fill=(255, 255, 255, 255))
    pil_img.alpha_composite(layer)


def draw_subtitle(pil_img: Image.Image, text: str, font_size: int = 46):
    """Crisp, large frosted-glass teaching subtitle at bottom center (above taskbar)."""
    if not text:
        return
    font = get_font(font_size, bold=True)
    dummy = ImageDraw.Draw(pil_img)

    # Auto-wrap cleanly if a single line exceeds 86% of frame width
    max_w = int(pil_img.width * 0.86)
    bbox_full = dummy.textbbox((0, 0), text, font=font)
    if (bbox_full[2] - bbox_full[0]) > max_w and len(text) > 16:
        mid = len(text) // 2
        # Prefer splitting on punctuation or space near mid
        split_pos = mid
        for off in range(0, 7):
            for cand in (mid + off, mid - off):
                if 4 < cand < len(text) - 4 and text[cand] in "，。、；：！？ ":
                    split_pos = cand + 1
                    break
            else:
                continue
            break
        lines = [text[:split_pos].strip(), text[split_pos:].strip()]
    else:
        lines = [text]

    line_sizes = []
    for ln in lines:
        b = dummy.textbbox((0, 0), ln, font=font)
        line_sizes.append((b[2] - b[0], b[3] - b[1]))
    tw = max(w for w, _ in line_sizes)
    line_gap = 10
    th = sum(h for _, h in line_sizes) + line_gap * (len(lines) - 1)

    pad_x, pad_y = 32, 14
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    bx = (pil_img.width - bw) // 2
    by = pil_img.height - bh - 54  # cleanly above Windows taskbar

    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle(
        [bx, by, bx + bw, by + bh],
        radius=16,
        fill=(14, 20, 34, 212),
    )
    cur_y = by + pad_y - 4
    for ln, (lw, lh) in zip(lines, line_sizes):
        lx = bx + (bw - lw) // 2
        d.text((lx, cur_y), ln, font=font, fill=(255, 255, 255, 255))
        cur_y += lh + line_gap
    pil_img.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Offline Foley Sound Effects (Marker Swoosh + Soft Badge Pop)
# ---------------------------------------------------------------------------

def synth_marker_swoosh(sr: int = 48000, dur: float = 0.36) -> np.ndarray:
    """Soft dry-erase marker stroke sound using filtered noise."""
    n = int(sr * dur)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
    # Simple moving-difference bandpass to emphasize 1.2kHz-3.5kHz felt friction
    hp = np.diff(noise, prepend=0.0)
    kernel = np.ones(11, dtype=np.float32) / 11.0
    bp = np.convolve(hp, kernel, mode="same")
    t = np.linspace(0, 1, n, dtype=np.float32)
    env = np.maximum(0.0, np.sin(t * np.pi)) ** 1.4
    sig = bp * env
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.14  # subtle -17dB peak
    return np.stack([sig, sig], axis=1)


def synth_badge_pop(sr: int = 48000, dur: float = 0.14) -> np.ndarray:
    """Warm, gentle marimba-like pop when a teaching badge appears."""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    freq = 620.0 + 260.0 * np.exp(-t * 28.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-t * 26.0) * np.minimum(1.0, t / 0.008)
    sig = np.sin(phase) * env
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.12  # subtle -18dB peak
    return np.stack([sig, sig], axis=1)


def mix_foley_into_audio(base_wav: np.ndarray, sr: int, events: list[tuple[float, str]]) -> np.ndarray:
    """Overlay marker/pop SFX at specified timestamps (in seconds) onto stereo float32 audio."""
    out = base_wav.astype(np.float32).copy()
    swoosh = synth_marker_swoosh(sr)
    pop = synth_badge_pop(sr)
    for t_sec, kind in events:
        sfx = swoosh if kind == "stroke" else pop
        i0 = int(round(t_sec * sr))
        i1 = min(len(out), i0 + len(sfx))
        if i0 >= 0 and i1 > i0:
            out[i0:i1] += sfx[: i1 - i0] * 32767.0
    return np.clip(out, -32768, 32767).astype(np.int16)
