"""
v2 Micro-Course Composer (Upgraded Premium Edition):
- True 1.0x sync lock (prevents at_src_t click-drift when narration slightly exceeds clip tail)
- Soft 0.30s block crossfade transitions + subtle micro-whoosh & click/marker Foley SFX
- Smooth breathing Spotlight dimming (ease-in-out + ROI-aware gentle fade-out)
- Concentric Click Ripples synced with subtle mouse-click SFX
- Top segmented MOOC progress bar + safe-positioned glassmorphic step pills (tl/tr)
- 46px frosted-glass subtitles with semantic keyword color highlighting & soft fade
- Step-by-step hand-drawn whiteboard Outro Summary blocks (kind: 'outro_sketch')
- Explicit [ROI-KILLED] logging so silent annotation dismissals never go unnoticed
"""

import argparse
import json
import os
import re
import subprocess
import cv2
import numpy as np
from PIL import Image
from scipy.io import wavfile
import imageio_ffmpeg

from whiteboard_fx import (
    apply_spotlight,
    apply_whiteboard_sheen,
    build_outro_sketch_layout,
    draw_callout_badge,
    draw_click_ripple,
    draw_highlighter_rect,
    draw_marker_polyline,
    draw_progress_bar,
    draw_step_pill,
    draw_subtitle,
    ease_in_out,
    gen_arrow_points,
    gen_box_points,
    gen_check_points,
    gen_circle_points,
    gen_underline_points,
    mix_foley_into_audio,
    render_outro_sketch_frame,
)


def parse_srt(srt_path: str) -> list[tuple[float, float, str]]:
    with open(srt_path, "r", encoding="utf-8") as f:
        raw = f.read()
    blocks = re.split(r"\n\s*\n", raw.strip())
    cues = []
    time_re = re.compile(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)")
    for b in blocks:
        lines = [l.strip() for l in b.splitlines() if l.strip()]
        if len(lines) < 3:
            continue
        m = time_re.search(lines[1])
        if not m:
            continue
        vals = [int(x) for x in m.groups()]
        t0 = vals[0] * 3600 + vals[1] * 60 + vals[2] + vals[3] / 1000.0
        t1 = vals[4] * 3600 + vals[5] * 60 + vals[6] + vals[7] / 1000.0
        cues.append((t0, t1, " ".join(lines[2:])))
    return cues


def build_block_annotations(cfg: dict, manifest_blocks: list[dict], W: int, H: int):
    """Convert relative ratios (r0, r1) OR exact source timestamps (src_t0, src_t1) into absolute timestamps."""
    abs_annots = []
    foley_events = []
    outro_layouts = {}
    default_sync = cfg.get("sync_mode", "true_1x")
    transition_dur = float(cfg.get("transition_dur", 0.30))

    for b_idx, (cb, mb) in enumerate(zip(cfg["blocks"], manifest_blocks)):
        b0, b1 = mb["start"], mb["end"]
        bdur = max(0.1, b1 - b0)
        kind = cb.get("kind", "ppt")
        is_video = kind == "video"
        sync_mode = cb.get("sync_mode", default_sync)
        src_s = float(cb.get("src_start", 0.0))
        src_e = float(cb.get("src_end", 1.0))
        src_dur = max(0.1, src_e - src_s)

        if b_idx > 0 and transition_dur > 0.05:
            foley_events.append((max(0.0, b0 - 0.04), "whoosh"))

        if kind == "outro_sketch":
            layout = build_outro_sketch_layout(cb, W=W, H=H)
            outro_layouts[cb["id"]] = layout
            for rel_r, f_kind in layout["foley_rel"]:
                foley_events.append((b0 + rel_r * bdur, f_kind))

        for idx, a in enumerate(cb.get("annotations", [])):
            item = dict(a)
            item["uid"] = f"{cb['id']}_{idx}"
            item["block_id"] = cb["id"]
            item["is_video"] = is_video
            if is_video and "src_t0" in a:
                st0 = float(a["src_t0"])
                st1 = float(a.get("src_t1", st0 + float(a.get("draw", 0.65))))
                if sync_mode == "true_1x":
                    item["start"] = b0 + max(0.0, st0 - src_s)
                    if st1 >= src_e - 0.15:
                        item["end"] = b1
                    else:
                        item["end"] = min(b1, b0 + max(0.0, st1 - src_s))
                else:
                    r0 = max(0.0, min(1.0, (st0 - src_s) / src_dur))
                    r1 = max(0.0, min(1.0, (st1 - src_s) / src_dur))
                    item["start"] = b0 + r0 * bdur
                    item["end"] = b0 + r1 * bdur
            else:
                r0 = float(a.get("r0", 0.0))
                r1 = float(a.get("r1", 1.0))
                item["start"] = b0 + r0 * bdur
                item["end"] = b0 + r1 * bdur

            typ = item["type"]
            seed = item.get("seed", 1)
            if typ == "circle":
                x0, y0, x1, y1 = item["coords"]
                item["pts"] = gen_circle_points(x0, y0, x1, y1, seed=seed)
            elif typ == "box":
                x0, y0, x1, y1 = item["coords"]
                item["pts"] = gen_box_points(x0, y0, x1, y1, seed=seed)
            elif typ == "underline":
                x0, y, x1 = item["coords"]
                item["pts"] = gen_underline_points(x0, y, x1, seed=seed)
            elif typ == "arrow":
                x0, y0, x1, y1 = item["coords"]
                item["arrow_parts"] = gen_arrow_points(x0, y0, x1, y1, seed=seed)
            elif typ == "check":
                cx, cy = item["coords"]
                item["pts"] = gen_check_points(cx, cy, size=item.get("size", 28), seed=seed)

            abs_annots.append(item)
            if typ == "callout":
                foley_events.append((item["start"], "pop"))
            elif typ == "ripple":
                foley_events.append((item["start"], "click"))
            elif typ != "spotlight":
                foley_events.append((item["start"], "stroke"))

    return abs_annots, foley_events, outro_layouts


def compose_v2(script_json: str, manifest_json: str, out_mp4: str, dump_frames_dir: str | None = None):
    with open(script_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(manifest_json, "r", encoding="utf-8") as f:
        man = json.load(f)

    fps = int(cfg.get("fps", 30))
    W = int(cfg.get("width", 1920))
    H = int(cfg.get("height", 1080))
    sub_size = int(cfg.get("subtitle_font_size", 46))
    total_dur = float(man["total_duration"])
    default_sync = cfg.get("sync_mode", "true_1x")
    transition_dur = float(cfg.get("transition_dur", 0.30))
    show_progress_bar = bool(cfg.get("show_progress_bar", False))
    pill_style = cfg.get("step_pill_style", "glass" if show_progress_bar else "solid")
    global_sub_hl = cfg.get("subtitle_highlights", [])
    block_weights = [max(1.0, float(mb["duration"])) for mb in man["blocks"]]

    # Load PPT slides safely & detect anim_html blocks for lazy Chrome CDP startup
    slides = {}
    has_anim_html = False
    for blk in cfg["blocks"]:
        if blk.get("kind") == "ppt":
            name = blk["slide"]
            if name not in slides:
                path = os.path.join(cfg["ppt_dir"], name)
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Missing PPT PNG: {path}")
                if img.shape[1] != W or img.shape[0] != H:
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                slides[name] = img
        elif blk.get("kind") == "anim_html":
            has_anim_html = True

    cues = parse_srt(man["srt_path"])
    annots, foley_events, outro_layouts = build_block_annotations(cfg, man["blocks"], W, H)
    for cb, mb in zip(cfg["blocks"], man["blocks"]):
        b0, bdur = mb["start"], max(0.1, mb["duration"])
        for sm in cb.get("sfx_marks", []):
            foley_events.append((b0 + float(sm["r"]) * bdur, sm.get("kind", "focus_in")))

    anim_sess = None
    if has_anim_html:
        from anim_renderer import AnimSession
        anim_sess = AnimSession(width=W, height=H)
        anim_sess.start()

    # Mix subtle whiteboard / click / whoosh foley SFX into cloned narration
    sr, base_audio = wavfile.read(man["narration_wav"])
    mixed_audio = mix_foley_into_audio(base_audio, sr, foley_events)
    work_dir = os.path.dirname(man["narration_wav"])
    mixed_wav = os.path.join(work_dir, "narration_v2_mixed.wav")
    wavfile.write(mixed_wav, sr, mixed_audio)

    # Open source screen recording(s) — supports per-block source_video override!
    caps = {}
    def _get_cap(vpath: str):
        if vpath not in caps:
            c = cv2.VideoCapture(vpath)
            caps[vpath] = [c, c.get(cv2.CAP_PROP_FPS) or 60.0, -1, np.zeros((H, W, 3), dtype=np.uint8)]
        return caps[vpath]
    if cfg.get("source_video"):
        _get_cap(cfg["source_video"])

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-i", mixed_wav,
        "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if dump_frames_dir:
        os.makedirs(dump_frames_dir, exist_ok=True)
    n_blks = len(man["blocks"])
    sample_idxs = sorted(set(min(n_blks - 1, int(round(i * (n_blks - 1) / max(1, min(7, n_blks) - 1)))) for i in range(min(8, n_blks))))
    dump_marks = {
        round(man["blocks"][idx]["start"] + man["blocks"][idx]["duration"] * 0.72, 1)
        for idx in sample_idxs
    }
    privacy_blurs = cfg.get("privacy_blurs", [])
    dumped = set()

    # ROI Scene-Change Guard state
    roi_anchors = {}
    killed_uids = set()
    killed_groups = set()
    # Spotlight gentle fade-out tracker when dismissed early by ROI guard: uid -> (kill_t, start_alpha)
    spotlight_early_fade = {}

    # Crossfade transition state (pre-subtitle frames so subtitles stay crisp across cuts)
    prev_blk_idx = -1
    transition_start_t = -99.0
    outgoing_frame = None
    last_frame_pre_sub = None

    total_frames = int(round(total_dur * fps))
    print(f"Rendering v2 1080p ({default_sync}, xfade={transition_dur:.2f}s): {total_frames} frames ({total_dur:.2f}s @ {fps}fps) -> {out_mp4}")

    try:
        for f_idx in range(total_frames):
            t = f_idx / fps

            # Locate active block
            act_idx = len(cfg["blocks"]) - 1
            cb_act = cfg["blocks"][-1]
            mb_act = man["blocks"][-1]
            for bi, (cb, mb) in enumerate(zip(cfg["blocks"], man["blocks"])):
                if mb["start"] <= t < mb["end"]:
                    act_idx, cb_act, mb_act = bi, cb, mb
                    break

            if act_idx != prev_blk_idx:
                if prev_blk_idx >= 0 and last_frame_pre_sub is not None and transition_dur > 0.05:
                    prev_cb = cfg["blocks"][prev_blk_idx]
                    same_anim = (
                        cb_act.get("kind") == "anim_html"
                        and prev_cb.get("kind") == "anim_html"
                        and cb_act.get("html") == prev_cb.get("html")
                    )
                    if not same_anim:
                        outgoing_frame = last_frame_pre_sub.copy()
                        transition_start_t = t
                prev_blk_idx = act_idx

            kind = cb_act.get("kind", "ppt")
            t_orig = 0.0

            # 1. Base frame (PPT, anim_html, Outro Sketch, or 1.0x time-synced screen recording)
            if kind == "ppt":
                frame = apply_whiteboard_sheen(slides[cb_act["slide"]].copy(), t)
            elif kind == "anim_html":
                hpath = cb_act["html"]
                if not os.path.isabs(hpath):
                    hpath = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(script_json)), hpath))
                rel_p = max(0.0, min(1.0, (t - mb_act["start"]) / max(0.05, mb_act["duration"])))
                frame = anim_sess.render_frame(
                    hpath,
                    stage=int(cb_act.get("stage", 0)),
                    stage_progress=rel_p,
                    global_t=t,
                    theme=cb_act.get("theme", "dark"),
                    state=cb_act.get("state"),
                )
            elif kind == "outro_sketch":
                rel_p = (t - mb_act["start"]) / max(0.1, mb_act["duration"])
                frame = render_outro_sketch_frame(outro_layouts[cb_act["id"]], rel_p, t, W=W, H=H)
            else:
                vpath = cb_act.get("source_video", cfg["source_video"])
                st = _get_cap(vpath)
                cap_cur, src_fps, last_src_idx, cached_src = st
                sync_mode = cb_act.get("sync_mode", default_sync)
                if sync_mode == "true_1x":
                    t_orig = min(float(cb_act["src_end"]), float(cb_act["src_start"]) + max(0.0, t - mb_act["start"]))
                else:
                    u = (t - mb_act["start"]) / max(1e-4, mb_act["duration"])
                    u = max(0.0, min(1.0, u))
                    t_orig = float(cb_act["src_start"]) + u * (float(cb_act["src_end"]) - float(cb_act["src_start"]))

                target_idx = int(round(t_orig * src_fps))
                if target_idx != last_src_idx:
                    if 0 < target_idx - last_src_idx <= 6:
                        for _ in range(target_idx - last_src_idx):
                            ok, frm = cap_cur.read()
                            if ok:
                                cached_src = frm
                    else:
                        cap_cur.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                        ok, frm = cap_cur.read()
                        if ok:
                            cached_src = frm
                    st[2] = target_idx
                    st[3] = cached_src
                if cached_src.shape[1] != W or cached_src.shape[0] != H:
                    frame = cv2.resize(cached_src, (W, H), interpolation=cv2.INTER_LANCZOS4)
                    frame = cv2.addWeighted(frame, 1.18, cv2.GaussianBlur(frame, (0, 0), 1.0), -0.18, 0)
                else:
                    frame = cached_src.copy()
                for bx0, by0, bx1, by1 in privacy_blurs:
                    roi = frame[by0:by1, bx0:bx1]
                    if roi.size > 0:
                        frame[by0:by1, bx0:bx1] = cv2.GaussianBlur(roi, (35, 35), 18)

            # 2A. Smooth Breathing Spotlights (applied BEFORE strokes so marker annotations pop vividly!)
            clean_base = frame.copy() if kind == "video" else None
            for a in annots:
                if a["type"] != "spotlight" or a["block_id"] != cb_act["id"]:
                    continue
                uid = a["uid"]
                grp = a.get("group")
                fade_in = float(a.get("fade_in", 0.55))
                fade_out = float(a.get("fade_out", 0.45))
                target_dim = float(a.get("dim_alpha", 0.38))

                # Handle smooth early fade-out if dismissed by ROI/group
                if uid in spotlight_early_fade:
                    kt, start_a = spotlight_early_fade[uid]
                    dt_k = t - kt
                    if dt_k < 0.35:
                        cur_a = start_a * (1.0 - ease_in_out(dt_k / 0.35))
                        frame = apply_spotlight(frame, tuple(a["coords"]), dim_alpha=cur_a, radius=a.get("radius", 14), feather=a.get("feather", 12))
                    continue

                if a["start"] <= t <= a["end"]:
                    t_in = min(1.0, (t - a["start"]) / max(0.05, fade_in))
                    t_out = min(1.0, (a["end"] - t) / max(0.05, fade_out))
                    cur_a = target_dim * ease_in_out(min(t_in, t_out))

                    # Optional ROI stability guard (higher default threshold 26.0 so clicks inside dialog don't kill it)
                    if clean_base is not None:
                        if grp and grp in killed_groups:
                            spotlight_early_fade[uid] = (t, cur_a)
                            continue
                        if a.get("roi_guard", True):
                            rx0, ry0, rx1, ry1 = [int(v) for v in a["coords"]]
                            rx0, ry0 = max(0, rx0), max(0, ry0)
                            rx1, ry1 = min(W, rx1), min(H, ry1)
                            if rx1 > rx0 + 10 and ry1 > ry0 + 10:
                                patch = cv2.resize(clean_base[ry0:ry1, rx0:rx1], (48, 24)).astype(np.float32)
                                if uid not in roi_anchors:
                                    roi_anchors[uid] = patch
                                else:
                                    diff = float(np.mean(np.abs(patch - roi_anchors[uid])))
                                    thresh = float(a.get("roi_thresh", 26.0))
                                    if diff > thresh:
                                        print(f"  [ROI-KILLED] spotlight uid={uid} grp={grp} at t={t:.2f}s (src_t={t_orig:.2f}s) diff={diff:.1f} > {thresh:.1f}")
                                        spotlight_early_fade[uid] = (t, cur_a)
                                        continue

                    frame = apply_spotlight(
                        frame,
                        tuple(a["coords"]),
                        dim_alpha=cur_a,
                        radius=a.get("radius", 14),
                        feather=a.get("feather", 12),
                    )

            # 2B. Vector strokes, highlighters, callouts & click ripples
            pil_callouts = []
            pil_ripples = []
            for a in annots:
                typ = a["type"]
                if typ == "spotlight":
                    continue
                if a["start"] <= t <= a["end"]:
                    uid = a["uid"]
                    grp = a.get("group")
                    if uid in killed_uids or (grp and grp in killed_groups):
                        continue
                    # Auto ROI guard on video blocks
                    if clean_base is not None and typ in ("circle", "box", "highlighter") and "coords" in a:
                        rx0, ry0, rx1, ry1 = [int(v) for v in a["coords"]]
                        rx0, ry0 = max(0, rx0), max(0, ry0)
                        rx1, ry1 = min(W, rx1), min(H, ry1)
                        if rx1 > rx0 + 10 and ry1 > ry0 + 10:
                            patch = cv2.resize(clean_base[ry0:ry1, rx0:rx1], (48, 24)).astype(np.float32)
                            if uid not in roi_anchors:
                                roi_anchors[uid] = patch
                            else:
                                diff = float(np.mean(np.abs(patch - roi_anchors[uid])))
                                thresh = float(a.get("roi_thresh", 14.0))
                                if diff > thresh:
                                    print(f"  [ROI-KILLED] {typ} uid={uid} grp={grp} at t={t:.2f}s (src_t={t_orig:.2f}s) diff={diff:.1f} > {thresh:.1f}")
                                    killed_uids.add(uid)
                                    if grp:
                                        killed_groups.add(grp)
                                    continue

                    prog = (t - a["start"]) / max(0.05, float(a.get("draw", 0.5 if typ != "ripple" else 0.65)))
                    if typ in ("circle", "box", "underline", "check"):
                        draw_marker_polyline(
                            frame, a["pts"], prog,
                            color_name=a.get("color", "red"),
                            thickness=a.get("thickness", 6),
                            show_nib=True,
                        )
                    elif typ == "arrow":
                        shaft, w1, w2 = a["arrow_parts"]
                        draw_marker_polyline(frame, shaft, min(1.0, prog * 1.25), color_name=a.get("color", "red"), thickness=a.get("thickness", 5), show_nib=True)
                        if prog > 0.72:
                            hp = (prog - 0.72) / 0.28
                            draw_marker_polyline(frame, w1, hp, color_name=a.get("color", "red"), thickness=a.get("thickness", 5), show_nib=False)
                            draw_marker_polyline(frame, w2, hp, color_name=a.get("color", "red"), thickness=a.get("thickness", 5), show_nib=False)
                    elif typ == "highlighter":
                        x0, y0, x1, y1 = a["coords"]
                        draw_highlighter_rect(frame, x0, y0, x1, y1, prog, color_name=a.get("color", "yellow_hl"))
                    elif typ == "callout":
                        pil_callouts.append((a, prog))
                    elif typ == "ripple":
                        if 0.0 < prog < 1.0:
                            pil_ripples.append((a, prog))

            # 3. Single-pass PIL overlay optimization (avoid double 1080p BGR<->RGBA conversion when not crossfading!)
            active_pill = cb_act.get("step_pill")
            active_sub = ""
            sub_alpha = 1.0
            for s0, s1, txt in cues:
                if s0 <= t <= s1:
                    active_sub = txt
                    if (s1 - s0) > 0.35:
                        fi = min(1.0, (t - s0) / 0.12)
                        fo = min(1.0, (s1 - t) / 0.10)
                        sub_alpha = ease_in_out(min(fi, fo))
                    break

            in_xfade = outgoing_frame is not None and (t - transition_start_t) < transition_dur
            need_pre_sub_pil = bool(pil_callouts or pil_ripples or active_pill or show_progress_bar)
            blk_hl = cb_act.get("subtitle_highlights", [])
            hl_combined = (global_sub_hl + blk_hl) if blk_hl else global_sub_hl

            # Cache last_frame_pre_sub ONLY right near block end (within 0.25s of mb_act["end"]) to skip ~98% of frame copies!
            near_block_end = (mb_act["end"] - t) <= 0.25

            if not in_xfade and not near_block_end:
                # Fast single PIL pass for 95%+ of all frames!
                if need_pre_sub_pil or active_sub:
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
                    for a, prog in pil_ripples:
                        cx, cy = [int(v) for v in a["coords"]]
                        draw_click_ripple(pil_img, cx, cy, prog, color_name=a.get("color", "red"), max_radius=int(a.get("radius", 56)))
                    for a, prog in pil_callouts:
                        draw_callout_badge(
                            pil_img, a["text"], a["x"], a["y"], prog,
                            color_name=a.get("color", "red"),
                            font_size=a.get("font_size", 28),
                            anchor=a.get("anchor", "tl"),
                        )
                    if show_progress_bar:
                        blk_frac = (t - mb_act["start"]) / max(1e-4, mb_act["duration"])
                        pill_col = active_pill.get("color", "blue") if active_pill else "blue"
                        draw_progress_bar(pil_img, block_weights, act_idx, blk_frac, color_name=pill_col)
                    if active_pill:
                        draw_step_pill(
                            pil_img,
                            active_pill["text"],
                            color_name=active_pill.get("color", "blue"),
                            pos=active_pill.get("pos", "tr"),
                            y=active_pill.get("y", None),
                            style=active_pill.get("style", pill_style),
                        )
                    if active_sub:
                        draw_subtitle(pil_img, active_sub, font_size=sub_size, highlights=hl_combined or None, alpha_scale=sub_alpha, y_offset=int(cb_act.get("subtitle_y_offset", 0)))
                    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGR)
                outgoing_frame = None
            else:
                # Boundary / crossfade pass: separate pre-subtitle frame cleanly
                if need_pre_sub_pil:
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
                    for a, prog in pil_ripples:
                        cx, cy = [int(v) for v in a["coords"]]
                        draw_click_ripple(pil_img, cx, cy, prog, color_name=a.get("color", "red"), max_radius=int(a.get("radius", 56)))
                    for a, prog in pil_callouts:
                        draw_callout_badge(
                            pil_img, a["text"], a["x"], a["y"], prog,
                            color_name=a.get("color", "red"),
                            font_size=a.get("font_size", 28),
                            anchor=a.get("anchor", "tl"),
                        )
                    if show_progress_bar:
                        blk_frac = (t - mb_act["start"]) / max(1e-4, mb_act["duration"])
                        pill_col = active_pill.get("color", "blue") if active_pill else "blue"
                        draw_progress_bar(pil_img, block_weights, act_idx, blk_frac, color_name=pill_col)
                    if active_pill:
                        draw_step_pill(
                            pil_img,
                            active_pill["text"],
                            color_name=active_pill.get("color", "blue"),
                            pos=active_pill.get("pos", "tr"),
                            y=active_pill.get("y", None),
                            style=active_pill.get("style", pill_style),
                        )
                    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGR)

                if near_block_end:
                    last_frame_pre_sub = frame.copy()
                if in_xfade:
                    xf_alpha = ease_in_out((t - transition_start_t) / transition_dur)
                    frame = cv2.addWeighted(outgoing_frame, 1.0 - xf_alpha, frame, xf_alpha, 0)
                else:
                    outgoing_frame = None

                if active_sub:
                    pil_sub = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
                    draw_subtitle(pil_sub, active_sub, font_size=sub_size, highlights=hl_combined or None, alpha_scale=sub_alpha, y_offset=int(cb_act.get("subtitle_y_offset", 0)))
                    frame = cv2.cvtColor(np.array(pil_sub), cv2.COLOR_RGBA2BGR)

            # Gentle 0.9s fade-out at end
            if t > total_dur - 0.9:
                fade = max(0.0, (total_dur - t) / 0.9)
                frame = (frame.astype(np.float32) * fade).astype(np.uint8)

            if dump_frames_dir:
                for m in dump_marks:
                    if m not in dumped and abs(t - m) < (1.0 / fps):
                        out_jpg = os.path.join(dump_frames_dir, f"v2_check_{m:05.1f}s.jpg")
                        cv2.imencode(".jpg", frame)[1].tofile(out_jpg)
                        dumped.add(m)

            proc.stdin.write(frame.tobytes())
            if (f_idx + 1) % (fps * 15) == 0:
                print(f"  Progress: {f_idx + 1}/{total_frames} frames ({100*(f_idx+1)/total_frames:.1f}%)", flush=True)
    finally:
        if anim_sess is not None:
            anim_sess.close()
        proc.stdin.close()
        proc.wait()
        for st in caps.values():
            st[0].release()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg exited with code {proc.returncode}")
    print(f"Finished v2 rendering -> {out_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", default="./script.json")
    parser.add_argument("--manifest", default="./work/blocks_manifest.json")
    parser.add_argument("--out", default="./output_1080p.mp4")
    parser.add_argument("--dump-frames", default=None)
    args = parser.parse_args()
    compose_v2(args.script, args.manifest, args.out, args.dump_frames)
