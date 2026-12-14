"""
1080p PyCharm / VS Code Dark Pro Syntax-Highlighted Code Explainer Renderer (v2 Auto-Scroll).
- Reads full verbatim Python files directly from disk (code_file) or explicit code_lines.
- Smoothly auto-scrolls the 18-line viewport to keep the actively explained code block centered,
  with a sleek right-side scrollbar indicator.
- Full Python syntax coloring + non-ASCII Chinese/punctuation font handling (ord(ch) > 127).
- Dynamic line-range spotlighting + glowing accent bar + floating whiteboard explanation card.
"""

import os
import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from whiteboard_fx import PALETTE_RGB, draw_callout_badge, ease_in_out, get_font


MONO_BOLD = r"C:\Windows\Fonts\consolab.ttf"
CN_REG = r"C:\Windows\Fonts\msyh.ttc"
CN_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

PY_KEYWORDS = {
    "import", "from", "as", "def", "return", "if", "elif", "else", "for", "in",
    "while", "not", "and", "or", "None", "True", "False", "with", "try", "except",
    "class", "pass", "break", "continue", "lambda", "is",
}

SYNTAX_COLORS = {
    "kw": (199, 146, 234),      # violet
    "str": (166, 226, 46),      # mint green
    "num": (247, 140, 108),     # amber
    "comment": (116, 152, 104), # muted green
    "func": (130, 170, 255),    # sky blue
    "plain": (226, 232, 240),   # crisp white-gray
}

TOKEN_RE = re.compile(
    r"(#[^\n]*)"                                      # comment
    r"|(\"\"\"|'''|r?f?\"[^\"]*\"|r?f?'[^']*')"       # triple quotes or string
    r"|((?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_]))"  # number (works next to CJK)
    r"|((?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_]))"  # identifier / keyword
    r"|([^\s#\"'A-Za-z0-9_]+|\s+|.)"                  # punctuation / spaces / catch-all
)


def _mono(size: int):
    p = MONO_BOLD if os.path.exists(MONO_BOLD) else CN_BOLD
    return ImageFont.truetype(p, size)


def _cn(size: int):
    return ImageFont.truetype(CN_REG if os.path.exists(CN_REG) else CN_BOLD, size)


def build_code_backdrop(W: int = 1920, H: int = 1080, filename: str = "script.py") -> Image.Image:
    bg = Image.new("RGBA", (W, H), (244, 247, 252, 255))
    d = ImageDraw.Draw(bg)
    for gx in range(48, W, 56):
        for gy in range(48, H, 56):
            d.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=(214, 222, 234, 255))

    wx0, wy0, wx1, wy1 = 76, 86, W - 76, H - 146
    d.rounded_rectangle([wx0 + 10, wy0 + 14, wx1 + 10, wy1 + 14], radius=16, fill=(15, 23, 42, 48))
    d.rounded_rectangle([wx0, wy0, wx1, wy1], radius=16, fill=(22, 27, 38, 255), outline=(55, 65, 81, 255), width=2)
    # IDE Title Bar
    d.rounded_rectangle([wx0, wy0, wx1, wy0 + 54], radius=16, fill=(31, 41, 55, 255))
    d.rectangle([wx0, wy0 + 36, wx1, wy0 + 54], fill=(31, 41, 55, 255))
    d.ellipse([wx0 + 22, wy0 + 18, wx0 + 38, wy0 + 34], fill=(239, 68, 68, 255))
    d.ellipse([wx0 + 48, wy0 + 18, wx0 + 64, wy0 + 34], fill=(245, 158, 11, 255))
    d.ellipse([wx0 + 74, wy0 + 18, wx0 + 90, wy0 + 34], fill=(34, 197, 94, 255))

    # Active File Tab
    tf = get_font(21, bold=True)
    tb = d.textbbox((0, 0), filename, font=tf)
    tw = tb[2] - tb[0]
    d.rounded_rectangle([wx0 + 118, wy0 + 9, wx0 + 158 + tw, wy0 + 54], radius=10, fill=(22, 27, 38, 255))
    d.rectangle([wx0 + 118, wy0 + 40, wx0 + 158 + tw, wy0 + 54], fill=(22, 27, 38, 255))
    d.rectangle([wx0 + 122, wy0 + 9, wx0 + 154 + tw, wy0 + 13], fill=(56, 189, 248, 255))
    d.text((wx0 + 138, wy0 + 18), filename, font=tf, fill=(241, 245, 249, 255))

    # Gutter divider
    d.line([(wx0 + 82, wy0 + 54), (wx0 + 82, wy1 - 6)], fill=(45, 55, 72, 255), width=2)
    return bg


def _draw_syntax_line(d: ImageDraw.ImageDraw, x0: int, y: int, text: str, f_mono, f_cn, alpha: int = 255, max_x: int = 1810):
    cx = x0
    for m in TOKEN_RE.finditer(text):
        tok = m.group(0)
        if m.group(1):
            col = SYNTAX_COLORS["comment"]
        elif m.group(2):
            col = SYNTAX_COLORS["str"]
        elif m.group(3):
            col = SYNTAX_COLORS["num"]
        elif m.group(4):
            if tok in PY_KEYWORDS:
                col = SYNTAX_COLORS["kw"]
            elif m.end() < len(text) and text[m.end()] == "(":
                col = SYNTAX_COLORS["func"]
            else:
                col = SYNTAX_COLORS["plain"]
        else:
            col = SYNTAX_COLORS["plain"]

        has_cn = any(ord(ch) > 127 for ch in tok)
        fnt = f_cn if has_cn else f_mono
        if alpha < 255:
            scale = alpha / 255.0
            rgb = (
                int(22 + (col[0] - 22) * scale),
                int(27 + (col[1] - 27) * scale),
                int(38 + (col[2] - 38) * scale),
            )
        else:
            rgb = col
        if cx > max_x:
            break
        d.text((cx, y), tok, font=fnt, fill=(*rgb, 255))
        bb = d.textbbox((cx, y), tok, font=fnt)
        cx = bb[2]


def _compute_scroll_line(highlights: list[dict], r: float, total_lines: int, start_lineno: int, visible_lines: int) -> float:
    """Smoothly interpolate top visible 1-based line number so active highlight stays centered."""
    max_top = max(start_lineno, start_lineno + total_lines - visible_lines)
    if not highlights:
        return float(start_lineno)

    def target_top_for(hl):
        mid = (hl["lines"][0] + hl["lines"][1]) / 2.0
        t = mid - visible_lines * 0.45
        return max(float(start_lineno), min(float(max_top), t))

    # Find active or nearest highlight and smoothly ease during first 0.06 of each highlight transition
    cur_idx = 0
    for idx, hl in enumerate(highlights):
        if r >= hl["r0"]:
            cur_idx = idx
    cur_hl = highlights[cur_idx]
    cur_target = target_top_for(cur_hl)
    if cur_idx > 0:
        prev_target = target_top_for(highlights[cur_idx - 1])
        trans = min(1.0, max(0.0, (r - cur_hl["r0"]) / 0.055))
        return prev_target + (cur_target - prev_target) * ease_in_out(trans)
    return cur_target


def render_code_frame(
    backdrop: Image.Image,
    code_lines: list[str],
    start_lineno: int,
    highlights: list[dict],
    t_local: float,
    block_dur: float,
) -> np.ndarray:
    """Render full verbatim code with smooth auto-scroll, spotlight band, scrollbar, and callout card."""
    img = backdrop.copy()
    d = ImageDraw.Draw(img)
    r = t_local / max(0.1, block_dur)

    active_hl = None
    for hl in highlights:
        if hl["r0"] <= r <= hl["r1"]:
            active_hl = hl
            break

    n_lines = len(code_lines)
    visible_lines = 19
    line_h = 39
    font_sz = 22
    f_mono = _mono(font_sz)
    f_cn = _cn(font_sz - 1)
    f_ln = _mono(font_sz - 2)

    y_top = 158
    y_bot = img.height - 158
    wx0, wx1 = 76, img.width - 76

    scroll_line = _compute_scroll_line(highlights, r, n_lines, start_lineno, visible_lines)

    # Render code onto a clipped viewport layer so smooth fractional scrolling never bleeds into header/footer
    vp_h = y_bot - y_top
    vp = Image.new("RGBA", (img.width, vp_h), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vp)

    # Highlight band in viewport coordinates
    if active_hl is not None:
        hl_s, hl_e = active_hl["lines"]
        acc_rgb = PALETTE_RGB.get(active_hl.get("color", "blue"), (56, 189, 248))
        by0 = int(round((hl_s - scroll_line) * line_h)) - 4
        by1 = int(round((hl_e - scroll_line + 1) * line_h)) + 2
        by0_c, by1_c = max(0, by0), min(vp_h, by1)
        if by1_c > by0_c:
            vd.rectangle([wx0 + 83, by0_c, wx1 - 16, by1_c], fill=(*acc_rgb, 44))
            vd.rectangle([wx0 + 83, by0_c, wx0 + 90, by1_c], fill=(*acc_rgb, 245))

    # Draw visible lines inside viewport
    first_idx = max(0, int(scroll_line - start_lineno) - 1)
    last_idx = min(n_lines, first_idx + visible_lines + 3)
    for i in range(first_idx, last_idx):
        lineno = start_lineno + i
        y = int(round((lineno - scroll_line) * line_h))
        if y < -line_h or y > vp_h:
            continue
        is_focused = True
        if active_hl is not None:
            is_focused = active_hl["lines"][0] <= lineno <= active_hl["lines"][1]
        alpha = 255 if is_focused else 115

        ln_str = f"{lineno:3d}"
        ln_col = (148, 163, 184) if is_focused else (71, 85, 105)
        vd.text((wx0 + 18, y + 2), ln_str, font=f_ln, fill=(*ln_col, 255))
        _draw_syntax_line(vd, wx0 + 100, y, code_lines[i], f_mono, f_cn, alpha=alpha, max_x=wx1 - 24)

    img.alpha_composite(vp, dest=(0, y_top))

    # Sleek scrollbar on right edge if file has more lines than viewport
    if n_lines > visible_lines:
        d = ImageDraw.Draw(img)
        sb_x = wx1 - 12
        track_h = vp_h - 16
        thumb_h = max(36, int(track_h * (visible_lines / n_lines)))
        max_scroll = max(1.0, float(n_lines - visible_lines))
        frac = max(0.0, min(1.0, (scroll_line - start_lineno) / max_scroll))
        thumb_y = y_top + 8 + int((track_h - thumb_h) * frac)
        d.rounded_rectangle([sb_x, y_top + 8, sb_x + 6, y_top + 8 + track_h], radius=3, fill=(38, 48, 66, 255))
        d.rounded_rectangle([sb_x, thumb_y, sb_x + 6, thumb_y + thumb_h], radius=3, fill=(100, 116, 139, 255))

    # Floating explanation callout card on the right side
    if active_hl is not None and active_hl.get("note"):
        prog = min(1.0, (r - active_hl["r0"]) / 0.05)
        hl_s, hl_e = active_hl["lines"]
        mid_y = y_top + int(round(((hl_s + hl_e) / 2.0 - scroll_line) * line_h))
        mid_y = max(180, min(790, mid_y))
        draw_callout_badge(
            img, active_hl["note"], wx1 - 28, mid_y, prog,
            color_name=active_hl.get("color", "orange"),
            font_size=24, anchor="tr",
        )

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGR)
