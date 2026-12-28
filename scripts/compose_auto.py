"""
Universal Fully-Automated 1080p Whiteboard Micro-Course Composer.
Supports mixing:
  - PPT slides (with subtle dry-erase whiteboard sheen)
  - Flagship Algorithm & Principle Animations (`kind: "anim_html"`, Chrome CDP + AnimKit)
  - 1080p Animated Terminal live-demos & Code Explainers & Git Diagrams
  - Classic hand-drawn whiteboard step-by-step outro summary (`kind: "outro_sketch"`)
  - lemo-opuscar hand-drawn whiteboard annotations + floating nib + pure teaching Foley SFX (no BGM)
  - 0.30s soft cross-dissolve transitions + keyword-highlighted balanced teaching subtitles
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
    apply_whiteboard_sheen,
    build_outro_sketch_layout,
    draw_callout_badge,
    draw_highlighter_rect,
    draw_marker_polyline,
    draw_progress_bar,
    draw_step_pill,
    draw_subtitle,
    gen_arrow_points,
    gen_box_points,
    gen_check_points,
    gen_circle_points,
    gen_underline_points,
    mix_foley_into_audio,
    render_outro_sketch_frame,
)
from terminal_renderer import build_terminal_backdrop, render_terminal_frame
from git_diagram_renderer import build_whiteboard_canvas, render_git_diagram_frame
from code_renderer import build_code_backdrop, render_code_frame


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


def _resolve_path(script_json: str, path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(script_json)), path))


def build_annotations(cfg_blocks: list[dict], manifest_blocks: list[dict], W: int, H: int, transition_dur: float):
    abs_annots = []
    foley_events = []
    outro_layouts = {}

    for bi, (cb, mb) in enumerate(zip(cfg_blocks, manifest_blocks)):
        b0, b1 = mb["start"], mb["end"]
        bdur = max(0.1, b1 - b0)
        kind = cb.get("kind", "ppt")

        # Add gentle transition whoosh when switching visual domains (skip between same-HTML anim stages)
        if bi > 0 and transition_dur > 0.05:
            prev_cb = cfg_blocks[bi - 1]
            same_anim = (
                kind == "anim_html"
                and prev_cb.get("kind") == "anim_html"
                and cb.get("html") == prev_cb.get("html")
            )
            if not same_anim:
                foley_events.append((max(0.0, b0 - 0.06), "whoosh"))

        if kind == "outro_sketch":
            layout = build_outro_sketch_layout(cb, W=W, H=H)
            outro_layouts[cb["id"]] = layout
            for rel_t, fk in layout.get("foley_rel", []):
                foley_events.append((b0 + rel_t * bdur, fk))

        for sm in cb.get("sfx_marks", []):
            foley_events.append((b0 + float(sm["r"]) * bdur, sm.get("kind", "focus_in")))

        for a in cb.get("annotations", []):
            item = dict(a)
            item["start"] = b0 + a["r0"] * bdur
            item["end"] = b0 + a["r1"] * bdur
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
            foley_events.append((item["start"], "pop" if typ == "callout" else "stroke"))
    return abs_annots, foley_events, outro_layouts


def compose_auto(script_json: str, manifest_json: str, out_mp4: str, dump_frames_dir: str | None = None):
    with open(script_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(manifest_json, "r", encoding="utf-8") as f:
        man = json.load(f)

    fps = int(cfg.get("fps", 30))
    W = int(cfg.get("width", 1920))
    H = int(cfg.get("height", 1080))
    sub_size = int(cfg.get("subtitle_font_size", 42))
    sub_y_offset = int(cfg.get("subtitle_y_offset", 18))
    transition_dur = float(cfg.get("transition_dur", 0.30))
    show_progress = bool(cfg.get("show_progress_bar", False))
    global_highlights = cfg.get("subtitle_highlights", [])
    total_dur = float(man["total_duration"])

    # Preload PPT slides, terminal backdrops, code backdrops, & git diagram canvas
    slides = {}
    term_backdrops = {}
    code_backdrops = {}
    code_file_cache = {}
    git_canvas = None
    has_anim_html = False
    for blk in cfg["blocks"]:
        kind = blk.get("kind", "ppt")
        if kind == "ppt":
            name = blk["slide"]
            if name not in slides:
                path = os.path.join(cfg["ppt_dir"], name)
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Missing PPT PNG: {path}")
                if img.shape[1] != W or img.shape[0] != H:
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                slides[name] = img
        elif kind == "terminal":
            term_backdrops[blk["id"]] = build_terminal_backdrop(W, H, title=blk.get("window_title", "Terminal"))
        elif kind == "code":
            code_backdrops[blk["id"]] = build_code_backdrop(W, H, filename=blk.get("filename", "script.py"))
            if "code_file" in blk:
                with open(blk["code_file"], "r", encoding="utf-8") as cf:
                    all_lns = [l.rstrip("\r\n") for l in cf.readlines()]
                s_ln = int(blk.get("start_lineno", 1))
                e_ln = int(blk.get("end_lineno", len(all_lns)))
                code_file_cache[blk["id"]] = all_lns[s_ln - 1 : e_ln]
        elif kind == "git_diagram":
            git_canvas = build_whiteboard_canvas(W, H)
        elif kind == "anim_html":
            has_anim_html = True

    cues = parse_srt(man["srt_path"])
    annots, foley_events, outro_layouts = build_annotations(cfg["blocks"], man["blocks"], W, H, transition_dur)

    # Mix subtle pure-teaching Foley SFX into cloned narration
    sr, base_audio = wavfile.read(man["narration_wav"])
    mixed_audio = mix_foley_into_audio(base_audio, sr, foley_events)
    work_dir = os.path.dirname(man["narration_wav"])
    mixed_wav = os.path.join(work_dir, "narration_mixed.wav")
    wavfile.write(mixed_wav, sr, mixed_audio)

    # Lazy-start Chrome CDP AnimSession ONLY when script contains anim_html blocks
    anim_sess = None
    if has_anim_html:
        from anim_renderer import AnimSession
        anim_sess = AnimSession(width=W, height=H)
        anim_sess.start()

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
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-shortest",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if dump_frames_dir:
        os.makedirs(dump_frames_dir, exist_ok=True)
    dump_marks = {
        round(mb["start"] + mb["duration"] * 0.72, 1)
        for mb in man["blocks"]
    }
    dumped = set()

    seg_weights = [max(0.1, float(mb["duration"])) for mb in man["blocks"]]
    prev_blk_idx = -1
    transition_start_t = -99.0
    outgoing_frame = None
    last_frame_pre_sub = None

    total_frames = int(round(total_dur * fps))
    print(f"Rendering AUTO 1080p (anim_html={has_anim_html}, xfade={transition_dur:.2f}s): {total_frames} frames ({total_dur:.2f}s @ {fps}fps) -> {out_mp4}")

    try:
        for f_idx in range(total_frames):
            t = f_idx / fps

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
            rel_p = max(0.0, min(1.0, (t - mb_act["start"]) / max(0.05, mb_act["duration"])))

            # 1. Base frame
            if kind == "ppt":
                frame = apply_whiteboard_sheen(slides[cb_act["slide"]].copy(), t)
            elif kind == "anim_html":
                html_fp = _resolve_path(script_json, cb_act["html"])
                stg = int(cb_act.get("stage", 0))
                frame = anim_sess.render_frame(
                    html_fp,
                    stage=stg,
                    stage_progress=rel_p,
                    global_t=t,
                    theme=cb_act.get("theme", "dark"),
                    state=cb_act.get("state"),
                )
            elif kind == "outro_sketch":
                frame = render_outro_sketch_frame(outro_layouts[cb_act["id"]], rel_p, t, W=W, H=H)
            elif kind == "terminal":
                t_local = t - mb_act["start"]
                frame = render_terminal_frame(
                    term_backdrops[cb_act["id"]],
                    cb_act["terminal_events"],
                    t_local,
                    mb_act["duration"],
                    match_highlights=cb_act.get("match_highlights"),
                    font_size=int(cb_act.get("font_size", 24)),
                    line_h=int(cb_act.get("line_h", 42)),
                    project_tree=cb_act.get("project_tree"),
                )
            elif kind == "code":
                t_local = t - mb_act["start"]
                c_lines = code_file_cache.get(cb_act["id"], cb_act.get("code_lines", []))
                frame = render_code_frame(
                    code_backdrops[cb_act["id"]],
                    c_lines,
                    cb_act.get("start_lineno", 1),
                    cb_act.get("highlights", []),
                    t_local,
                    mb_act["duration"],
                )
            elif kind == "git_diagram":
                t_local = t - mb_act["start"]
                frame = render_git_diagram_frame(git_canvas, t_local, mb_act["duration"])
            else:
                frame = np.zeros((H, W, 3), dtype=np.uint8)

            # 2. Whiteboard vector strokes & highlighters
            pil_callouts = []
            for a in annots:
                if a["start"] <= t <= a["end"]:
                    prog = (t - a["start"]) / max(0.05, a.get("draw", 0.5))
                    typ = a["type"]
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

            # 2B. Soft 0.30s cross-dissolve between distinct visual domains
            last_frame_pre_sub = frame.copy()
            if outgoing_frame is not None and (t - transition_start_t) < transition_dur:
                alpha_xf = max(0.0, min(1.0, (t - transition_start_t) / max(0.05, transition_dur)))
                frame = cv2.addWeighted(outgoing_frame, 1.0 - alpha_xf, frame, alpha_xf, 0.0)
            elif outgoing_frame is not None:
                outgoing_frame = None

            # 3. PIL overlays: Callouts + Optional Progress Bar + Step Pill + Balanced Keyword-Highlighted Subtitles
            active_pill = cb_act.get("step_pill")
            active_sub = ""
            sub_alpha = 1.0
            for s0, s1, txt in cues:
                if s0 <= t <= s1:
                    active_sub = txt
                    sub_alpha = min(1.0, (t - s0) / 0.11, (s1 - t) / 0.09)
                    break

            blk_hls = global_highlights + cb_act.get("subtitle_highlights", [])
            if pil_callouts or active_pill or active_sub or show_progress:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
                if show_progress and kind != "anim_html":
                    draw_progress_bar(pil_img, seg_weights, act_idx, rel_p)
                for a, prog in pil_callouts:
                    draw_callout_badge(
                        pil_img, a["text"], a["x"], a["y"], prog,
                        color_name=a.get("color", "red"),
                        font_size=a.get("font_size", 27),
                        anchor=a.get("anchor", "tl"),
                    )
                if active_pill:
                    draw_step_pill(pil_img, active_pill)
                if active_sub:
                    draw_subtitle(
                        pil_img,
                        active_sub,
                        font_size=sub_size,
                        highlights=blk_hls,
                        alpha_scale=max(0.0, sub_alpha),
                        y_offset=sub_y_offset,
                    )
                frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGR)

            if dump_frames_dir:
                rt = round(t, 1)
                if rt in dump_marks and rt not in dumped:
                    dumped.add(rt)
                    cv2.imwrite(os.path.join(dump_frames_dir, f"frame_{rt:05.1f}s.png"), frame)

            proc.stdin.write(frame.tobytes())
            if (f_idx + 1) % 150 == 0 or f_idx == total_frames - 1:
                print(f"  Progress: {f_idx+1}/{total_frames} ({100*(f_idx+1)/total_frames:.1f}%)", flush=True)
    finally:
        if anim_sess is not None:
            anim_sess.close()
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed with code {proc.returncode}")
    print(f"DONE! High-res AUTO 1080p MP4 saved to: {out_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump-frames", default=None)
    args = parser.parse_args()
    compose_auto(args.script, args.manifest, args.out, dump_frames_dir=args.dump_frames)
