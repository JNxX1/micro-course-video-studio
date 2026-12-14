"""
lemo-opuscar style 1080p Whiteboard Animated Diagram for Git 4 Zones:
Working Dir -> Staging Area -> Local Repo <-> Gitee Remote (JINxXG/LLM-demo).
Draws hand-drawn dry-erase boxes, curved arrows, command pills, and text live stroke-by-stroke!
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from whiteboard_fx import (
    PALETTE_RGB,
    apply_whiteboard_sheen,
    draw_callout_badge,
    draw_marker_polyline,
    ease_out_cubic,
    gen_arrow_points,
    gen_box_points,
    gen_underline_points,
    get_font,
)


def build_whiteboard_canvas(W: int = 1920, H: int = 1080) -> np.ndarray:
    """Warm glossy dry-erase whiteboard base with faint dot grid and top title."""
    img = Image.new("RGBA", (W, H), (251, 252, 255, 255))
    d = ImageDraw.Draw(img)
    # Faint dot grid
    for gx in range(48, W, 56):
        for gy in range(48, H, 56):
            d.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=(220, 227, 238, 255))

    # Top title banner
    f_title = get_font(46, bold=True)
    f_sub = get_font(26, bold=False)
    d.text((110, 68), "Git 核心工作流：四大区域与云端同步闭环", font=f_title, fill=(24, 34, 52, 255))
    d.text((112, 132), "15 秒看懂 add / commit / push / pull 的底层数据流向", font=f_sub, fill=(92, 106, 128, 255))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGR)


# Precompute 4 zone cards & arrows
ZONES = [
    {
        "r0": 0.05, "title": "1. 工作区", "sub": "Working Dir", "desc": "本地文件夹\nD:\\test-git\\test.txt",
        "box": (95, 360, 445, 650), "color": "blue", "fill": (239, 246, 255), "seed": 301,
    },
    {
        "r0": 0.25, "title": "2. 暂存区", "sub": "Staging Area", "desc": "待提交清单\n精准挑选改动",
        "box": (535, 360, 885, 650), "color": "orange", "fill": (255, 247, 237), "seed": 302,
    },
    {
        "r0": 0.45, "title": "3. 本地仓库", "sub": "Local Repo (.git)", "desc": "完整版本历史\n随时可回退存档",
        "box": (975, 360, 1325, 650), "color": "green", "fill": (236, 253, 245), "seed": 303,
    },
    {
        "r0": 0.65, "title": "4. Gitee 远程库", "sub": "Remote (origin)", "desc": "云端备份与协作\nJINxXG/LLM-demo",
        "box": (1415, 360, 1825, 650), "color": "purple", "fill": (245, 243, 255), "seed": 304,
    },
]

ARROWS = [
    {"r0": 0.20, "coords": (448, 480, 532, 480), "curve": -0.25, "color": "orange", "label": "git add", "lx": 490, "ly": 305},
    {"r0": 0.40, "coords": (888, 480, 972, 480), "curve": -0.25, "color": "green",  "label": "git commit -m", "lx": 930, "ly": 305},
    {"r0": 0.60, "coords": (1328, 465, 1412, 465), "curve": -0.25, "color": "purple", "label": "git push", "lx": 1370, "ly": 305},
    {"r0": 0.78, "coords": (1620, 668, 270, 668), "curve": -0.11, "color": "red",    "label": "git pull（拉取团队最新代码到本地）", "lx": 945, "ly": 825},
]

_TITLE_UL = gen_underline_points(110, 124, 960, seed=300)
_ZONE_PTS = [gen_box_points(*z["box"], seed=z["seed"]) for z in ZONES]
_ARROW_PARTS = [gen_arrow_points(*a["coords"], curve=a["curve"], seed=310 + i) for i, a in enumerate(ARROWS)]


def render_git_diagram_frame(base_bgr: np.ndarray, t_local: float, block_dur: float) -> np.ndarray:
    frame = apply_whiteboard_sheen(base_bgr.copy(), t_local)
    r = t_local / max(0.1, block_dur)

    # Underline title at start
    draw_marker_polyline(frame, _TITLE_UL, min(1.0, r / 0.08), color_name="orange", thickness=6, show_nib=True)

    # Draw visible zone fills + text via PIL first, then hand-drawn marker borders on top
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
    d = ImageDraw.Draw(pil_img)
    f_h = get_font(34, bold=True)
    f_sub = get_font(22, bold=True)
    f_desc = get_font(24, bold=False)

    for z in ZONES:
        if r >= z["r0"]:
            alpha = int(255 * ease_out_cubic(min(1.0, (r - z["r0"]) / 0.08)))
            x0, y0, x1, y1 = z["box"]
            cx = (x0 + x1) // 2
            rgb_acc = PALETTE_RGB[z["color"]]
            fill_rgb = z["fill"]

            layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            ld.rounded_rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], radius=16, fill=(*fill_rgb, int(alpha * 0.92)))
            # Title centered
            tb = ld.textbbox((0, 0), z["title"], font=f_h)
            ld.text((cx - (tb[2] - tb[0]) // 2, y0 + 34), z["title"], font=f_h, fill=(*rgb_acc, alpha))
            # Sub centered
            sb = ld.textbbox((0, 0), z["sub"], font=f_sub)
            ld.text((cx - (sb[2] - sb[0]) // 2, y0 + 88), z["sub"], font=f_sub, fill=(100, 116, 139, alpha))
            # Divider line
            ld.line([(x0 + 36, y0 + 132), (x1 - 36, y0 + 132)], fill=(*rgb_acc, int(alpha * 0.4)), width=2)
            # Multi-line desc
            dy = y0 + 158
            for ln in z["desc"].split("\n"):
                db = ld.textbbox((0, 0), ln, font=f_desc)
                ld.text((cx - (db[2] - db[0]) // 2, dy), ln, font=f_desc, fill=(30, 41, 59, alpha))
                dy += 40
            pil_img.alpha_composite(layer)

    # Draw command pills above/below arrows
    for a in ARROWS:
        if r >= a["r0"] + 0.03:
            p = min(1.0, (r - (a["r0"] + 0.03)) / 0.06)
            draw_callout_badge(
                pil_img, a["label"], a["lx"], a["ly"], p,
                color_name=a["color"], font_size=24, anchor="center",
            )

    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGR)

    # Draw hand-drawn marker borders & animated arrows on top
    for z, pts in zip(ZONES, _ZONE_PTS):
        if r >= z["r0"]:
            p = min(1.0, (r - z["r0"]) / 0.10)
            draw_marker_polyline(frame, pts, p, color_name=z["color"], thickness=6, show_nib=True)

    for a, (shaft, w1, w2) in zip(ARROWS, _ARROW_PARTS):
        if r >= a["r0"]:
            p = min(1.0, (r - a["r0"]) / 0.10)
            draw_marker_polyline(frame, shaft, min(1.0, p * 1.25), color_name=a["color"], thickness=6, show_nib=True)
            if p > 0.72:
                hp = (p - 0.72) / 0.28
                draw_marker_polyline(frame, w1, hp, color_name=a["color"], thickness=6, show_nib=False)
                draw_marker_polyline(frame, w2, hp, color_name=a["color"], thickness=6, show_nib=False)

    return frame
