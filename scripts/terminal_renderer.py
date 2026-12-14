"""
1080p Studio-Grade Animated Terminal Renderer (v2 with Exact textbbox Match Highlighting).
- Renders a crisp modern dark terminal window on a whiteboard dot-grid studio backdrop.
- Supports match_highlights: automatically measures the EXACT pixel bounding box of any
  target substring via Pillow textbbox() and draws hand-drawn marker box + callout badge
  with +-0px precision (zero manual coordinate guessing!).
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from whiteboard_fx import (
    draw_callout_badge,
    draw_marker_polyline,
    gen_box_points,
)


MONO_FONT = r"C:\Windows\Fonts\consolab.ttf"
CN_FONT = r"C:\Windows\Fonts\msyhbd.ttc"

TERM_COLORS = {
    "default": (226, 232, 240),
    "prompt": (96, 185, 255),
    "cmd": (255, 255, 255),
    "green": (74, 222, 128),
    "cyan": (56, 217, 245),
    "yellow": (250, 204, 21),
    "gray": (148, 163, 184),
    "red": (248, 113, 113),
}


def _load_font(size: int, is_cn: bool = False):
    if is_cn and os.path.exists(CN_FONT):
        return ImageFont.truetype(CN_FONT, size)
    if os.path.exists(MONO_FONT):
        return ImageFont.truetype(MONO_FONT, size)
    return ImageFont.truetype(CN_FONT, size)


def build_terminal_backdrop(W: int = 1920, H: int = 1080, title: str = "Anaconda Prompt") -> Image.Image:
    bg = Image.new("RGBA", (W, H), (244, 247, 252, 255))
    d = ImageDraw.Draw(bg)
    for gx in range(40, W, 48):
        for gy in range(40, H, 48):
            d.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=(214, 222, 234, 255))

    wx0, wy0, wx1, wy1 = 96, 92, W - 96, H - 150
    d.rounded_rectangle([wx0 + 10, wy0 + 14, wx1 + 10, wy1 + 14], radius=18, fill=(15, 23, 42, 48))
    d.rounded_rectangle([wx0, wy0, wx1, wy1], radius=18, fill=(17, 24, 39, 255), outline=(51, 65, 85, 255), width=2)
    d.rounded_rectangle([wx0, wy0, wx1, wy0 + 56], radius=18, fill=(30, 41, 59, 255))
    d.rectangle([wx0, wy0 + 36, wx1, wy0 + 56], fill=(30, 41, 59, 255))
    d.ellipse([wx0 + 24, wy0 + 19, wx0 + 42, wy0 + 37], fill=(239, 68, 68, 255))
    d.ellipse([wx0 + 54, wy0 + 19, wx0 + 72, wy0 + 37], fill=(245, 158, 11, 255))
    d.ellipse([wx0 + 84, wy0 + 19, wx0 + 102, wy0 + 37], fill=(34, 197, 94, 255))

    tfont = _load_font(22, is_cn=True)
    d.text((wx0 + 128, wy0 + 14), title, font=tfont, fill=(203, 213, 225, 255))
    return bg


def render_terminal_frame(
    backdrop: Image.Image,
    events: list[dict],
    t_local: float,
    block_dur: float,
    match_highlights: list[dict] | None = None,
    font_size: int = 24,
    line_h: int = 42,
    project_tree: dict | None = None,
) -> np.ndarray:
    """Render terminal lines up to t_local + optional PyCharm project tree sidebar + exact match highlights."""
    img = backdrop.copy()
    d = ImageDraw.Draw(img)

    font_mono = _load_font(font_size + 2, is_cn=False)
    font_cn = _load_font(font_size, is_cn=True)

    r = t_local / max(0.1, block_dur)
    x_left = 136
    tree_box_coords = None
    tree_box_prog = 0.0
    tree_box_note = None

    if project_tree:
        # Left PyCharm Project Explorer panel (mirrors Word 图 4-14)
        wx0, wy0, wy1 = 96, 148, img.height - 150
        panel_w = 528
        d.rectangle([wx0 + 2, wy0, wx0 + panel_w, wy1 - 2], fill=(248, 250, 252, 255))
        d.line([(wx0 + panel_w, wy0), (wx0 + panel_w, wy1 - 2)], fill=(203, 213, 225, 255), width=2)

        f_hdr = _load_font(20, is_cn=True)
        f_sub = _load_font(17, is_cn=True)
        f_item = _load_font(19, is_cn=True)
        d.text((wx0 + 20, wy0 + 14), project_tree.get("header", "项目  nanyue_heritage"), font=f_hdr, fill=(15, 23, 42, 255))
        d.text((wx0 + 20, wy0 + 44), project_tree.get("root_path", r"D:\nanyue_heritage"), font=f_sub, fill=(100, 116, 139, 255))
        d.line([(wx0 + 14, wy0 + 72), (wx0 + panel_w - 14, wy0 + 72)], fill=(226, 232, 240, 255), width=1)

        ty = wy0 + 86
        hl_top = None
        hl_bot = None
        for node in project_tree.get("items", []):
            if r < node.get("r", 0.0):
                continue
            indent = int(node.get("indent", 0)) * 24
            kind = node.get("kind", "file")
            label = node["name"]
            nx = wx0 + 24 + indent
            # Small crisp icon
            if kind == "folder":
                d.rounded_rectangle([nx, ty + 4, nx + 18, ty + 18], radius=3, fill=(245, 158, 11, 255))
                d.rectangle([nx, ty + 2, nx + 9, ty + 6], fill=(217, 119, 6, 255))
                col = (15, 23, 42, 255)
            elif kind == "db":
                d.ellipse([nx + 1, ty + 3, nx + 17, ty + 9], fill=(16, 185, 129, 255))
                d.rectangle([nx + 1, ty + 6, nx + 17, ty + 17], fill=(16, 185, 129, 255))
                d.ellipse([nx + 1, ty + 14, nx + 17, ty + 20], fill=(5, 150, 105, 255))
                col = (5, 122, 85, 255)
            elif kind == "py":
                d.rounded_rectangle([nx + 1, ty + 3, nx + 17, ty + 19], radius=3, fill=(59, 130, 246, 255))
                col = (30, 41, 59, 255)
            else:
                d.rounded_rectangle([nx + 1, ty + 3, nx + 17, ty + 19], radius=3, fill=(148, 163, 184, 255))
                col = (51, 65, 85, 255)

            d.text((nx + 26, ty), label, font=f_item, fill=col)
            if node.get("highlight_group"):
                if hl_top is None:
                    hl_top = ty - 8
                hl_bot = ty + 32
            ty += 38

        hl_r0 = project_tree.get("highlight_r0", 0.55)
        if hl_top is not None and r >= hl_r0:
            tree_box_coords = (wx0 + 14, hl_top, wx0 + panel_w - 14, hl_bot)
            tree_box_prog = (t_local - hl_r0 * block_dur) / 0.55
            tree_box_note = project_tree.get("highlight_note")

        x_left = wx0 + panel_w + 30

    y_cur = 180
    max_y = img.height - 172

    rendered = []
    for ev in events:
        ev_t = ev["r"] * block_dur
        if t_local < ev_t:
            break
        if ev["type"] == "cmd":
            prompt = ev.get("prompt", "> ")
            full_cmd = ev["text"]
            type_dur = float(ev.get("type_dur", 1.5))
            elapsed = t_local - ev_t
            if elapsed < type_dur:
                n_chars = max(1, int(len(full_cmd) * (elapsed / max(0.05, type_dur))))
                shown = full_cmd[:n_chars]
                typing = True
            else:
                shown = full_cmd
                typing = False
            rendered.append(("cmd", prompt, shown, typing))
        else:
            col = ev.get("color", "default")
            for ln in ev["text"].split("\n"):
                rendered.append(("out", "", ln, col))

    max_lines = max(1, (max_y - y_cur) // line_h)
    if len(rendered) > max_lines:
        rendered = rendered[-max_lines:]

    # Track exact rendered line texts & bounding boxes for pixel-accurate match highlighting
    drawn_lines = []  # (full_text, y, font_used, x_start)
    blink_on = (int(t_local * 2.5) % 2) == 0

    for idx, item in enumerate(rendered):
        kind = item[0]
        if kind == "cmd":
            _, prompt, shown, typing = item
            d.text((x_left, y_cur), prompt, font=font_mono, fill=TERM_COLORS["prompt"])
            pb = d.textbbox((x_left, y_cur), prompt, font=font_mono)
            cx = pb[2]
            d.text((cx, y_cur), shown, font=font_mono, fill=TERM_COLORS["cmd"])
            cb = d.textbbox((cx, y_cur), shown, font=font_mono)
            drawn_lines.append((shown, y_cur, font_mono, cx))
            if typing or (idx == len(rendered) - 1 and blink_on):
                d.rectangle([cb[2] + 3, y_cur + 4, cb[2] + 17, y_cur + 30], fill=(226, 232, 240, 230))
        else:
            _, _, ln, col = item
            has_cn = any(ord(ch) > 127 for ch in ln)
            fnt = font_cn if has_cn else font_mono
            rgb = TERM_COLORS.get(col, TERM_COLORS["default"])
            d.text((x_left, y_cur), ln, font=fnt, fill=rgb)
            drawn_lines.append((ln, y_cur, fnt, x_left))
        y_cur += line_h

    # Resolve exact pixel boxes for active match_highlights
    active_boxes = []
    if match_highlights:
        for h_idx, mh in enumerate(match_highlights):
            if mh["r0"] <= r <= mh["r1"]:
                target = mh["match"]
                for txt, ly, fnt, lx in drawn_lines:
                    pos = txt.find(target)
                    if pos != -1:
                        prefix = txt[:pos]
                        pre_w = 0
                        if prefix:
                            pb = d.textbbox((0, 0), prefix, font=fnt)
                            pre_w = pb[2] - pb[0]
                        tb = d.textbbox((lx + pre_w, ly), target, font=fnt)
                        bx0, by0, bx1, by1 = tb[0] - 10, tb[1] - 6, tb[2] + 10, tb[3] + 8
                        prog = (t_local - mh["r0"] * block_dur) / max(0.1, mh.get("draw", 0.5))
                        active_boxes.append((mh, bx0, by0, bx1, by1, prog, 700 + h_idx))
                        break

    # Draw callout badges first on PIL image (if any)
    badge_fs = min(24, max(18, font_size + 2))
    for mh, bx0, by0, bx1, by1, prog, _ in active_boxes:
        if mh.get("note"):
            # Smart placement: right of box if room, else aligned right edge above box
            if bx1 + 420 < img.width - 100:
                draw_callout_badge(img, mh["note"], bx1 + 22, by0 - 5, prog, color_name=mh.get("color", "red"), font_size=badge_fs, anchor="tl")
            else:
                draw_callout_badge(img, mh["note"], img.width - 115, max(165, by0 - 54), prog, color_name=mh.get("color", "red"), font_size=badge_fs, anchor="tr")

    if tree_box_coords and tree_box_note:
        tx0, ty0, tx1, ty1 = tree_box_coords
        draw_callout_badge(img, tree_box_note, tx0 + 6, img.height - 216, tree_box_prog, color_name="red", font_size=21, anchor="tl")

    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGR)

    # Draw exact hand-drawn marker boxes on OpenCV frame
    if tree_box_coords:
        tx0, ty0, tx1, ty1 = tree_box_coords
        tpts = gen_box_points(tx0, ty0, tx1, ty1, seed=808)
        draw_marker_polyline(frame, tpts, tree_box_prog, color_name="red", thickness=5, show_nib=True)

    for mh, bx0, by0, bx1, by1, prog, seed in active_boxes:
        pts = gen_box_points(bx0, by0, bx1, by1, seed=seed)
        draw_marker_polyline(frame, pts, prog, color_name=mh.get("color", "red"), thickness=5, show_nib=True)

    return frame
