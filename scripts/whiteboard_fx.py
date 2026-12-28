"""
Whiteboard Explainer FX Engine (inspired by GitHub lemomo-ai/lemo-opuscar).
Provides hand-drawn marker strokes, floating marker nib, multiply highlighter sweeps,
spring-animated callout badges, smooth ease-in-out camera pan/zoom, soft breathing
spotlight dimming, concentric click ripples, top segmented MOOC progress bar,
safe-positioned glassmorphic step pills, semantic keyword-highlighted subtitles,
step-by-step hand-drawn whiteboard outro summaries, subtle dry-erase whiteboard sheen,
and offline marker/pop/click/whoosh foley SFX.
"""

from functools import lru_cache
import math
import os
import re
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter


FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_MONO = r"C:\Windows\Fonts\consolab.ttf"
if not os.path.exists(FONT_MONO):
    FONT_MONO = r"C:\Windows\Fonts\consola.ttf"

# Curated dry-erase marker & UI palette (RGB for PIL; convert to BGR for OpenCV)
PALETTE_RGB = {
    "red": (220, 42, 42),
    "blue": (24, 100, 210),
    "green": (16, 148, 102),
    "orange": (225, 128, 15),
    "purple": (118, 72, 198),
    "dark": (34, 42, 56),
    "cyan": (56, 189, 248),
    "gold": (253, 224, 71),
    "mint": (74, 222, 128),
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


@lru_cache(maxsize=64)
def get_font(size: int, bold: bool = True, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono and os.path.exists(FONT_MONO):
        return ImageFont.truetype(FONT_MONO, size)
    path = FONT_BOLD if bold and os.path.exists(FONT_BOLD) else FONT_REG
    return ImageFont.truetype(path, size)


# ---------------------------------------------------------------------------
# Camera Pan / Zoom + Soft Breathing Spotlight + Whiteboard Gloss Sheen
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


@lru_cache(maxsize=48)
def _build_spotlight_mask(w: int, h: int, x0: int, y0: int, x1: int, y1: int, radius: int, feather: int) -> np.ndarray:
    """Build cached [0..1] float32 periphery dimming mask for a spotlight focus rect."""
    mask_pil = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(mask_pil)
    d.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=0)
    if feather > 0:
        mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=feather))
    return (np.array(mask_pil, dtype=np.float32) / 255.0)[:, :, None]


def apply_spotlight(
    frame_bgr: np.ndarray,
    focus_rect: tuple[int, int, int, int],
    dim_alpha: float = 0.38,
    radius: int = 14,
    feather: int = 12,
) -> np.ndarray:
    """Softly dim periphery outside focus_rect (supports smooth animated dim_alpha at <2ms/frame)."""
    if dim_alpha <= 0.002:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in focus_rect]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return frame_bgr
    base_mask = _build_spotlight_mask(w, h, x0, y0, x1, y1, int(radius), int(feather))
    alpha = base_mask * float(max(0.0, min(0.85, dim_alpha)))
    # Deep cool navy tint (BGR for RGB(10, 18, 34))
    tint = np.array([34.0, 18.0, 10.0], dtype=np.float32)
    out = frame_bgr.astype(np.float32) * (1.0 - alpha) + tint * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_whiteboard_sheen(frame_bgr: np.ndarray, t_sec: float) -> np.ndarray:
    """Subtle drifting diagonal glossy dry-erase window reflection (lemo-opuscar signature)."""
    h, w = frame_bgr.shape[:2]
    sw, sh = 192, 108
    xs = np.linspace(0, 1, sw, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, sh, dtype=np.float32)[:, None]
    phase = (t_sec * 0.06) % 1.6 - 0.3
    diag = (xs * 0.8 + ys * 0.45) - phase
    sheen = np.exp(-((diag - 0.35) ** 2) / 0.018) * 10.0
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
    start_ang = -math.pi * 0.65
    sweep = math.pi * 2.12
    for i in range(n):
        u = i / (n - 1)
        ang = start_ang + sweep * u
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
    cx = mx - dy * curve
    cy = my + dx * curve
    shaft = []
    for i in range(n):
        u = i / (n - 1)
        px = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * cx + u ** 2 * x1
        py = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * cy + u ** 2 * y1
        jx, jy = _jitter(i, n, amp=1.2, seed=seed)
        shaft.append((px + jx, py + jy))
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
# Drawing Primitives on BGR / RGBA Overlay + Floating Marker Nib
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

    shadow_arr = arr.copy()
    shadow_arr[:, :, 0] += 3
    shadow_arr[:, :, 1] += 4
    overlay = frame_bgr.copy()
    cv2.polylines(overlay, [shadow_arr], False, (30, 35, 45), thickness + 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.22, frame_bgr, 0.78, 0, frame_bgr)

    cv2.polylines(frame_bgr, [arr], False, bgr, thickness, cv2.LINE_AA)

    if show_nib and 0.02 < progress < 0.98:
        tip_x, tip_y = int(sub[-1][0]), int(sub[-1][1])
        body_x, body_y = tip_x + 42, tip_y - 58
        cv2.line(frame_bgr, (tip_x + 8, tip_y + 10), (body_x + 12, body_y + 14), (60, 65, 75), 14, cv2.LINE_AA)
        cv2.line(frame_bgr, (tip_x, tip_y), (tip_x + 12, tip_y - 16), bgr, 7, cv2.LINE_AA)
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
    mult = (roi * (bgr / 255.0))
    blended = roi * (1.0 - alpha) + mult * alpha
    blended = np.clip(blended * 1.03, 0, 255).astype(np.uint8)
    frame_bgr[ry0:ry1, rx0:rx1] = blended


def draw_click_ripple(
    pil_img: Image.Image,
    cx: int,
    cy: int,
    progress: float,
    color_name: str = "red",
    max_radius: int = 56,
):
    """Concentric glowing click ripple expanding smoothly from (cx, cy) over progress in [0..1]."""
    if progress <= 0.0 or progress >= 1.0:
        return
    p = ease_out_cubic(progress)
    fade = max(0.0, 1.0 - progress) ** 1.15
    rgb = PALETTE_RGB.get(color_name, (220, 42, 42))

    r_outer = int(round(12 + p * max_radius))
    r_inner = int(round(6 + p * (max_radius * 0.52)))
    a_outer = int(round(235 * fade))
    a_fill = int(round(56 * fade))
    a_dot = int(round(240 * max(0.0, 1.0 - progress * 1.45)))

    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=(*rgb, a_fill), outline=(*rgb, a_outer), width=4)
    d.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], outline=(255, 255, 255, int(a_outer * 0.92)), width=3)
    if a_dot > 6:
        d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(*rgb, a_dot), outline=(255, 255, 255, a_dot), width=2)
    pil_img.alpha_composite(layer)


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

    by = int(by + (1.0 - scale) * 14)

    accent = PALETTE_RGB.get(color_name, (220, 42, 42))
    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    d.rounded_rectangle([bx + 4, by + 6, bx + bw + 4, by + bh + 6], radius=12, fill=(15, 23, 42, int(alpha * 0.24)))
    d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=12, fill=(255, 254, 250, int(alpha * 0.96)), outline=(*accent, alpha), width=3)
    d.rounded_rectangle([bx + 6, by + 7, bx + 13, by + bh - 7], radius=3, fill=(*accent, alpha))
    d.text((bx + 22, by + pad_y - 2), text, font=font, fill=(24, 32, 48, alpha))
    pil_img.alpha_composite(layer)


def draw_progress_bar(
    pil_img: Image.Image,
    segment_weights: list[float],
    active_idx: int,
    active_frac: float,
    color_name: str = "blue",
    bar_h: int = 7,
):
    """Sleek segmented MOOC chapter progress bar pinned along the top edge."""
    if not segment_weights:
        return
    w = pil_img.width
    accent = PALETTE_RGB.get(color_name, (24, 100, 210))
    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    d.rectangle([0, 0, w, bar_h], fill=(15, 23, 42, 115))
    n = len(segment_weights)
    gap = 4
    total_w = max(1e-6, sum(segment_weights))
    avail = w - gap * max(0, n - 1)

    cur_x = 0.0
    for i, wt in enumerate(segment_weights):
        seg_w = avail * (wt / total_w)
        x0 = int(round(cur_x))
        x1 = int(round(cur_x + seg_w))
        if i < active_idx:
            d.rectangle([x0, 0, x1, bar_h], fill=(56, 189, 248, 245))
        elif i == active_idx:
            fill_x = int(round(x0 + (x1 - x0) * max(0.0, min(1.0, active_frac))))
            d.rectangle([x0, 0, x1, bar_h], fill=(255, 255, 255, 68))
            if fill_x > x0:
                d.rectangle([x0, 0, fill_x, bar_h], fill=(*accent, 255))
                d.rectangle([max(x0, fill_x - 10), 0, fill_x, bar_h], fill=(125, 211, 252, 255))
        else:
            d.rectangle([x0, 0, x1, bar_h], fill=(255, 255, 255, 52))
        cur_x += seg_w + gap
    pil_img.alpha_composite(layer)


def draw_step_pill(
    pil_img: Image.Image,
    step_text: str,
    color_name: str = "blue",
    pos: str = "tr",
    y: int | None = None,
    style: str = "glass",
):
    """Persistent chapter badge with position avoidance ('tl' avoids Edge download dropdown, 'tr' default)."""
    font = get_font(21, bold=True)
    dummy = ImageDraw.Draw(pil_img)
    bbox = dummy.textbbox((0, 0), step_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    accent = PALETTE_RGB.get(color_name, (24, 100, 210))

    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    if style == "glass":
        bw, bh = tw + 46, th + 18
        bx = 28 if pos == "tl" else (pil_img.width - bw - 28)
        by = 22 if y is None else int(y)
        d.rounded_rectangle([bx + 2, by + 5, bx + bw + 2, by + bh + 5], radius=bh // 2, fill=(10, 18, 34, 75))
        d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh // 2, fill=(15, 23, 42, 218), outline=(255, 255, 255, 50), width=1)
        d.ellipse([bx + 15, by + bh // 2 - 5, bx + 25, by + bh // 2 + 5], fill=(*accent, 255))
        d.text((bx + 34, by + 7), step_text, font=font, fill=(248, 250, 252, 255))
    else:
        bw, bh = tw + 34, th + 18
        bx = 28 if pos == "tl" else (pil_img.width - bw - 28)
        by = 98 if y is None else int(y)
        d.rounded_rectangle([bx + 2, by + 4, bx + bw + 2, by + bh + 4], radius=bh // 2, fill=(15, 23, 42, 55))
        d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh // 2, fill=(*accent, 235))
        d.text((bx + 17, by + 7), step_text, font=font, fill=(255, 255, 255, 255))

    pil_img.alpha_composite(layer)


def _split_colored_runs(line: str, highlights: list[tuple[str, tuple[int, int, int]]]) -> list[tuple[str, tuple[int, int, int]]]:
    """Split a single subtitle line into colored runs matching longest highlights first (non-overlapping)."""
    WHITE = (255, 255, 255)
    if not highlights:
        return [(line, WHITE)]
    n = len(line)
    colors = [WHITE] * n
    # Sort longer keywords first so e.g. 'conda info --envs' beats 'conda'
    ordered = sorted(highlights, key=lambda x: len(x[0]), reverse=True)
    occupied = [False] * n
    for kw, rgb in ordered:
        if not kw:
            continue
        start = 0
        while True:
            idx = line.find(kw, start)
            if idx == -1:
                break
            end = idx + len(kw)
            if not any(occupied[idx:end]):
                for k in range(idx, end):
                    colors[k] = rgb
                    occupied[k] = True
            start = idx + 1
    runs = []
    cur_txt = []
    cur_col = colors[0] if n else WHITE
    for ch, col in zip(line, colors):
        if col == cur_col:
            cur_txt.append(ch)
        else:
            runs.append(("".join(cur_txt), cur_col))
            cur_txt = [ch]
            cur_col = col
    if cur_txt:
        runs.append(("".join(cur_txt), cur_col))
    return runs


def draw_subtitle(
    pil_img: Image.Image,
    text: str,
    font_size: int = 46,
    highlights: list | None = None,
    alpha_scale: float = 1.0,
    y_offset: int = 0,
):
    """Crisp, large frosted-glass teaching subtitle with optional semantic keyword coloring & soft fade."""
    if not text or alpha_scale <= 0.02:
        return
    alpha_scale = max(0.0, min(1.0, float(alpha_scale)))
    font = get_font(font_size, bold=True)
    dummy = ImageDraw.Draw(pil_img)

    # Normalize highlight specs into [(word, rgb), ...]
    hl_specs: list[tuple[str, tuple[int, int, int]]] = []
    if highlights:
        for h in highlights:
            if isinstance(h, dict):
                w_str = h.get("word", "")
                c_name = h.get("color", "cyan")
            elif isinstance(h, (list, tuple)) and len(h) >= 2:
                w_str, c_name = h[0], h[1]
            else:
                continue
            rgb = PALETTE_RGB.get(c_name, (56, 189, 248)) if isinstance(c_name, str) else tuple(c_name)
            if w_str:
                hl_specs.append((w_str, rgb))

    max_w = int(pil_img.width * 0.86)
    bbox_full = dummy.textbbox((0, 0), text, font=font)
    if (bbox_full[2] - bbox_full[0]) > max_w and len(text) > 16:
        mid = len(text) // 2
        split_pos = None
        is_ascii_word = lambda c: c.isascii() and (c.isalnum() or c in "_.-/\\")

        def _safe_split(pos: int) -> bool:
            if not (4 < pos < len(text) - 4):
                return False
            # Never break in the middle of an ASCII token/path (e.g. PyCharm, python.exe, --envs)
            if is_ascii_word(text[pos - 1]) and is_ascii_word(text[pos]):
                return False
            return True

        # Pass 1: prefer breaking right after punctuation or space
        for off in range(0, min(12, mid - 3)):
            for cand in (mid + off, mid - off):
                if 4 < cand < len(text) - 4 and text[cand] in "，。、；：！？ " and _safe_split(cand + 1):
                    split_pos = cand + 1
                    break
            if split_pos is not None:
                break

        # Pass 2: prefer breaking cleanly before natural Chinese connectors
        if split_pos is None:
            for off in range(0, min(10, mid - 3)):
                for cand in (mid + off, mid - off):
                    if _safe_split(cand) and text[cand] in "和与并在为到后中把将":
                        split_pos = cand
                        break
                if split_pos is not None:
                    break

        # Pass 3: nearest ASCII-word-safe position to mid
        if split_pos is None:
            for off in range(0, min(12, mid - 2)):
                for cand in (mid + off, mid - off):
                    if _safe_split(cand):
                        split_pos = cand
                        break
                if split_pos is not None:
                    break
            if split_pos is None:
                split_pos = mid

        lines = [text[:split_pos].strip(), text[split_pos:].strip()]
    else:
        lines = [text]

    line_sizes = []
    for ln in lines:
        w_ln = int(math.ceil(dummy.textlength(ln, font=font)))
        b = dummy.textbbox((0, 0), ln, font=font)
        line_sizes.append((w_ln, b[3] - b[1]))
    tw = max(w for w, _ in line_sizes)
    line_gap = 10
    th = sum(h for _, h in line_sizes) + line_gap * (len(lines) - 1)

    pad_x, pad_y = 34, 15
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    bx = (pil_img.width - bw) // 2
    by = pil_img.height - bh - 54 + int(y_offset)

    layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([bx + 2, by + 6, bx + bw + 2, by + bh + 6], radius=18, fill=(0, 0, 0, int(round(92 * alpha_scale))))
    d.rounded_rectangle(
        [bx, by, bx + bw, by + bh],
        radius=18,
        fill=(14, 21, 37, int(round(224 * alpha_scale))),
        outline=(255, 255, 255, int(round(44 * alpha_scale))),
        width=2,
    )
    txt_a = int(round(255 * alpha_scale))
    cur_y = by + pad_y - 4
    for ln, (lw, lh) in zip(lines, line_sizes):
        lx = float(bx + (bw - lw) // 2)
        for seg_txt, seg_rgb in _split_colored_runs(ln, hl_specs):
            d.text((lx, cur_y), seg_txt, font=font, fill=(*seg_rgb, txt_a))
            lx += dummy.textlength(seg_txt, font=font)
        cur_y += lh + line_gap
    pil_img.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Airy Hand-Drawn Whiteboard Outro Summary Renderer (Step-by-Step Progressive)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _outro_whiteboard_base(W: int, H: int, tag_txt: str, title_txt: str) -> np.ndarray:
    """Cached clean micro-dot whiteboard base + header for outro_sketch blocks."""
    pil = Image.new("RGBA", (W, H), (250, 251, 253, 255))
    bg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(bg)
    for x in range(48, W - 32, 48):
        for y in range(48, H - 32, 48):
            d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(203, 213, 225, 120))
    if tag_txt:
        f_tag = get_font(22, bold=True)
        bb = d.textbbox((0, 0), tag_txt, font=f_tag)
        tw = bb[2] - bb[0]
        d.rounded_rectangle([120, 68, 120 + tw + 40, 110], radius=21, fill=(239, 246, 255, 255), outline=(0, 102, 204, 140), width=2)
        d.text((140, 76), tag_txt, font=f_tag, fill=(0, 102, 204, 255))
    if title_txt:
        d.text((120, 134), title_txt, font=get_font(54, bold=True), fill=(22, 34, 56, 255))
    pil.alpha_composite(bg)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGBA2BGR)


def build_outro_sketch_layout(cfg_blk: dict, W: int = 1920, H: int = 1080) -> dict:
    """Precompute geometry, polylines, and relative foley times for a step-by-step whiteboard outro."""
    steps_raw = cfg_blk.get("steps", [])
    n = max(1, len(steps_raw))
    margin_x = 120 if n <= 3 else 70
    arrow_gap = 92 if n <= 3 else 56
    card_w = int((W - 2 * margin_x - arrow_gap * (n - 1)) / n)
    card_y = 290
    card_h = 450

    default_colors = ["blue", "green", "purple", "orange"]
    default_hls = ["yellow_hl", "mint_hl", "pink_hl", "yellow_hl"]

    # Allocate progressive timeline in [0.04 .. 0.78] across N steps & N-1 arrows (locks 1:1 with 3-step + outro speech)
    span_total = 0.74
    arrow_frac = 0.05 if n > 1 else 0.0
    step_frac = (span_total - arrow_frac * (n - 1)) / n

    steps = []
    arrows = []
    foley_rel = [(0.01, "stroke")]

    cur_r = 0.04
    for i, raw in enumerate(steps_raw):
        sx = margin_x + i * (card_w + arrow_gap)
        col = raw.get("color", default_colors[i % len(default_colors)])
        hl_col = raw.get("hl_color", default_hls[i % len(default_hls)])
        t0 = cur_r
        t1 = cur_r + step_frac
        seed = 910 + i * 11
        st = {
            "num": str(raw.get("num", i + 1)),
            "color": col,
            "hl_color": hl_col,
            "x": sx,
            "y": card_y,
            "w": card_w,
            "h": card_h,
            "title": raw.get("title", ""),
            "bullets": raw.get("bullets", []),
            "cmd": raw.get("cmd", ""),
            "t0": t0,
            "t1": t1,
            "circle_pts": gen_circle_points(sx + 24, card_y + 30, sx + 98, card_y + 104, seed=seed),
            "box_pts": gen_box_points(sx, card_y, sx + card_w, card_y + card_h, seed=seed + 1),
            "check_pts": gen_check_points(sx + card_w - 42, card_y + 48, size=32, seed=seed + 2),
        }
        steps.append(st)
        foley_rel.append((t0, "stroke"))
        foley_rel.append((t0 + step_frac * 0.80, "pop"))
        cur_r = t1
        if i < n - 1:
            a_t0 = cur_r
            a_t1 = cur_r + arrow_frac
            ax0 = sx + card_w + 8
            ax1 = sx + card_w + arrow_gap - 8
            ay = card_y + 205
            arrows.append({
                "t0": a_t0,
                "t1": a_t1,
                "color": col,
                "parts": gen_arrow_points(ax0, ay, ax1, ay, curve=-0.22, seed=960 + i),
            })
            foley_rel.append((a_t0, "stroke"))
            cur_r = a_t1

    # Header underline width matched cleanly to title text
    title_txt = cfg_blk.get("title", "本节核心要点总结")
    dummy_img = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy_img)
    title_w = int(d.textlength(title_txt, font=get_font(54, bold=True)))
    hdr_ul_pts = gen_underline_points(122, 214, min(W - 120, 122 + int(title_w * 0.72)), seed=901)

    next_title = cfg_blk.get("next_title", "")
    next_ul_pts = None
    if next_title:
        nt_w = int(d.textlength(next_title, font=get_font(28, bold=True)))
        next_ul_pts = gen_underline_points(330, 862, min(W - 120, 330 + nt_w), seed=999)
        foley_rel.append((0.81, "stroke"))

    return {
        "tag": cfg_blk.get("tag", "本节白板速记"),
        "title": title_txt,
        "hdr_ul_pts": hdr_ul_pts,
        "steps": steps,
        "arrows": arrows,
        "next_label": cfg_blk.get("next_label", "下一节预告"),
        "next_title": next_title,
        "next_ul_pts": next_ul_pts,
        "foley_rel": foley_rel,
    }


def render_outro_sketch_frame(layout: dict, progress: float, t_sec: float, W: int = 1920, H: int = 1080) -> np.ndarray:
    """Render one 1080p BGR frame of the step-by-step hand-drawn whiteboard outro summary."""
    progress = max(0.0, min(1.0, float(progress)))
    frame = _outro_whiteboard_base(W, H, layout["tag"], layout["title"]).copy()
    frame = apply_whiteboard_sheen(frame, t_sec)

    # Header wavy orange underline
    p_hdr = max(0.0, min(1.0, (progress - 0.01) / 0.09))
    if p_hdr > 0:
        draw_marker_polyline(frame, layout["hdr_ul_pts"], p_hdr, color_name="orange", thickness=6, show_nib=(p_hdr < 0.98))

    # Highlighter sweeps behind step titles
    for st in layout["steps"]:
        span = max(1e-4, st["t1"] - st["t0"])
        local_p = max(0.0, min(1.0, (progress - st["t0"]) / span))
        if local_p <= 0:
            continue
        p_hl = max(0.0, min(1.0, (local_p - 0.30) / 0.28))
        if p_hl > 0:
            x, y, w = st["x"], st["y"], st["w"]
            draw_highlighter_rect(frame, x + 106, y + 48, x + w - 58, y + 92, p_hl, color_name=st["hl_color"], alpha=0.45)

    # Progressive step text & monospace command pills
    pil_txt = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
    txt_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_layer)

    f_num = get_font(40, bold=True)
    f_stitle = get_font(33 if len(layout["steps"]) <= 3 else 27, bold=True)
    f_bul = get_font(25 if len(layout["steps"]) <= 3 else 21, bold=False)
    f_mono = get_font(20 if len(layout["steps"]) <= 3 else 17, bold=False, mono=True)

    for st in layout["steps"]:
        span = max(1e-4, st["t1"] - st["t0"])
        local_p = max(0.0, min(1.0, (progress - st["t0"]) / span))
        if local_p <= 0:
            continue
        x, y = st["x"], st["y"]
        accent = PALETTE_RGB.get(st["color"], (24, 100, 210))

        a_num = int(255 * min(1.0, local_p / 0.22))
        td.text((x + 48, y + 42), st["num"], font=f_num, fill=(*accent, a_num))

        a_title = int(255 * max(0.0, min(1.0, (local_p - 0.14) / 0.20)))
        if a_title > 0:
            td.text((x + 114, y + 47), st["title"], font=f_stitle, fill=(22, 34, 56, a_title))

        for bi, btxt in enumerate(st["bullets"]):
            b_start = 0.26 + bi * 0.14
            a_b = int(255 * max(0.0, min(1.0, (local_p - b_start) / 0.14)))
            if a_b > 0:
                by = y + 148 + bi * 64
                td.ellipse([x + 36, by + 11, x + 48, by + 23], fill=(*accent, a_b))
                td.text((x + 62, by), btxt, font=f_bul, fill=(51, 65, 85, a_b))

        if st["cmd"]:
            a_cmd = int(255 * max(0.0, min(1.0, (local_p - 0.70) / 0.16)))
            if a_cmd > 0:
                bb = td.textbbox((0, 0), st["cmd"], font=f_mono)
                cw = (bb[2] - bb[0]) + 28
                cy = y + 360
                td.rounded_rectangle([x + 34, cy, x + 34 + cw, cy + 42], radius=8, fill=(241, 245, 249, a_cmd), outline=(*accent, int(a_cmd * 0.65)), width=2)
                td.text((x + 48, cy + 9), st["cmd"], font=f_mono, fill=(15, 23, 42, a_cmd))

    # Next-lesson footer (timed cleanly to final preview sentence ~80%-94%)
    p_next = max(0.0, min(1.0, (progress - 0.80) / 0.14)) if layout["next_title"] else 0.0
    if p_next > 0:
        a_n = int(255 * ease_out_cubic(p_next))
        td.text((130, 818), f"{layout['next_label']}  →", font=get_font(26, bold=True), fill=(220, 42, 42, a_n))
        td.text((330, 816), layout["next_title"], font=get_font(28, bold=True), fill=(22, 34, 56, a_n))

    pil_txt.alpha_composite(txt_layer)
    frame = cv2.cvtColor(np.array(pil_txt), cv2.COLOR_RGBA2BGR)

    # Dry-erase marker strokes on top (with authentic floating marker nib!)
    for st in layout["steps"]:
        span = max(1e-4, st["t1"] - st["t0"])
        local_p = max(0.0, min(1.0, (progress - st["t0"]) / span))
        if local_p <= 0:
            continue
        p_cir = max(0.0, min(1.0, local_p / 0.28))
        draw_marker_polyline(frame, st["circle_pts"], p_cir, color_name=st["color"], thickness=5, show_nib=(p_cir < 0.98))

        p_box = max(0.0, min(1.0, (local_p - 0.18) / 0.48))
        if p_box > 0:
            draw_marker_polyline(frame, st["box_pts"], p_box, color_name=st["color"], thickness=4, show_nib=(p_box < 0.98))

        p_chk = max(0.0, min(1.0, (local_p - 0.80) / 0.20))
        if p_chk > 0:
            draw_marker_polyline(frame, st["check_pts"], p_chk, color_name="green", thickness=6, show_nib=(p_chk < 0.98))

    for arr in layout["arrows"]:
        span = max(1e-4, arr["t1"] - arr["t0"])
        p_arr = max(0.0, min(1.0, (progress - arr["t0"]) / span))
        if p_arr > 0:
            shaft, w1, w2 = arr["parts"]
            draw_marker_polyline(frame, shaft, min(1.0, p_arr * 1.25), color_name=arr["color"], thickness=5, show_nib=(p_arr < 0.95))
            if p_arr > 0.72:
                hp = (p_arr - 0.72) / 0.28
                draw_marker_polyline(frame, w1, hp, color_name=arr["color"], thickness=5, show_nib=False)
                draw_marker_polyline(frame, w2, hp, color_name=arr["color"], thickness=5, show_nib=False)

    if p_next > 0.35 and layout["next_ul_pts"]:
        p_nu = min(1.0, (p_next - 0.35) / 0.65)
        draw_marker_polyline(frame, layout["next_ul_pts"], p_nu, color_name="red", thickness=5, show_nib=(p_nu < 0.98))

    return frame


# ---------------------------------------------------------------------------
# Offline Foley Sound Effects (Marker Swoosh + Badge Pop + Mouse Click + Micro-Whoosh)
# ---------------------------------------------------------------------------

def synth_marker_swoosh(sr: int = 48000, dur: float = 0.36) -> np.ndarray:
    """Soft dry-erase marker stroke sound using filtered noise."""
    n = int(sr * dur)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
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


def synth_click_sfx(sr: int = 48000, dur: float = 0.055) -> np.ndarray:
    """Crisp, understated soft UI mouse-click transient (-20dB peak)."""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    rng = np.random.default_rng(7)
    burst = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 165.0)
    tone = np.sin(2.0 * np.pi * 1850.0 * t) * np.exp(-t * 140.0) + 0.55 * np.sin(2.0 * np.pi * 920.0 * t) * np.exp(-t * 95.0)
    sig = (0.45 * burst + 0.55 * tone) * np.minimum(1.0, t / 0.002)
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.10  # subtle -20dB peak
    return np.stack([sig, sig], axis=1)


def synth_whoosh_sfx(sr: int = 48000, dur: float = 0.28) -> np.ndarray:
    """Ultra-soft airy transition micro-whoosh (-22dB peak)."""
    n = int(sr * dur)
    rng = np.random.default_rng(19)
    noise = rng.standard_normal(n).astype(np.float32)
    # Smooth low-pass moving average for airy silk texture
    k = np.hanning(31).astype(np.float32)
    k /= np.sum(k)
    lp = np.convolve(noise, k, mode="same")
    lp = np.convolve(lp, k, mode="same")
    t = np.linspace(0, 1, n, dtype=np.float32)
    env = np.maximum(0.0, np.sin(t * np.pi)) ** 1.8
    sig = lp * env
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.075  # ultra-subtle -22.5dB peak
    return np.stack([sig, sig], axis=1)


def synth_focus_in_chime(sr: int = 48000) -> np.ndarray:
    """Warm, classy dual-note glass/marimba notification cue when a focus card glides in (-14dB)."""
    dur = 0.28
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    s1 = (np.sin(2.0 * np.pi * 784.0 * t) + 0.28 * np.sin(2.0 * np.pi * 1568.0 * t)) * np.exp(-t * 22.0) * np.minimum(1.0, t / 0.006)
    t2 = np.maximum(0.0, t - 0.055)
    m2 = (t >= 0.055).astype(np.float32)
    s2 = m2 * (np.sin(2.0 * np.pi * 1046.5 * t2) + 0.22 * np.sin(2.0 * np.pi * 2093.0 * t2)) * np.exp(-t2 * 18.0) * np.minimum(1.0, t2 / 0.006)
    sig = 0.65 * s1 + 0.85 * s2
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.16
    return np.stack([sig, sig], axis=1)


def synth_focus_out_soft(sr: int = 48000) -> np.ndarray:
    """Ultra-soft airy release breath when a focus card glides out (-23dB)."""
    dur = 0.20
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    freq = 680.0 - 220.0 * (t / dur)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = (np.maximum(0.0, np.sin(np.pi * (t / dur))) ** 1.6) * np.exp(-t * 8.0)
    sig = np.sin(phase) * env
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.065
    return np.stack([sig, sig], axis=1)


def synth_radar_ping(sr: int = 48000) -> np.ndarray:
    """Subtle clean sonar lock ping (-17dB)."""
    dur = 0.22
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    sig = (np.sin(2.0 * np.pi * 1318.5 * t) + 0.2 * np.sin(2.0 * np.pi * 2637.0 * t)) * np.exp(-t * 20.0) * np.minimum(1.0, t / 0.004)
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.12
    return np.stack([sig, sig], axis=1)


def synth_verdict_chime(sr: int = 48000, rising: bool = True) -> np.ndarray:
    """Crisp resonant verdict/convergence chime (-14.5dB)."""
    dur = 0.34
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    freqs = (523.25, 659.25, 1046.5) if rising else (587.33, 880.0, 1174.66)
    sig = np.zeros(n, dtype=np.float32)
    for idx, f in enumerate(freqs):
        dt = idx * 0.04
        tt = np.maximum(0.0, t - dt)
        mm = (t >= dt).astype(np.float32)
        sig += mm * np.sin(2.0 * np.pi * f * tt) * np.exp(-tt * 15.0) * np.minimum(1.0, tt / 0.005)
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.15
    return np.stack([sig, sig], axis=1)


def mix_foley_into_audio(base_wav: np.ndarray, sr: int, events: list[tuple[float, str]]) -> np.ndarray:
    """Overlay marker/pop/click/whoosh/focus/verdict SFX at specified timestamps (in seconds) onto stereo audio."""
    out = base_wav.astype(np.float32).copy()
    bank = {
        "stroke": synth_marker_swoosh(sr),
        "pop": synth_badge_pop(sr),
        "click": synth_click_sfx(sr),
        "whoosh": synth_whoosh_sfx(sr),
        "focus_in": synth_focus_in_chime(sr),
        "focus_out": synth_focus_out_soft(sr),
        "radar": synth_radar_ping(sr),
        "verdict_red": synth_verdict_chime(sr, rising=False),
        "verdict_blue": synth_verdict_chime(sr, rising=True),
    }
    for t_sec, kind in events:
        sfx = bank.get(kind, bank["stroke"])
        i0 = int(round(t_sec * sr))
        i1 = min(len(out), i0 + len(sfx))
        if i0 >= 0 and i1 > i0:
            out[i0:i1] += sfx[: i1 - i0] * 32767.0
    return np.clip(out, -32768, 32767).astype(np.int16)
