"""
Universal Fully-Automated 1080p Whiteboard Micro-Course Composer.
Supports mixing:
  - PPT slides (with subtle dry-erase whiteboard sheen)
  - 1080p Animated Terminal live-demos (zero manual screen-recording needed!)
  - Real screen-recording clips (optional, with ROI scene-change guard)
  - lemo-opuscar hand-drawn whiteboard annotations + floating nib + marker/pop foley SFX
  - Fixed 1.0x camera + 46px crisp zero-typo teaching subtitles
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
    draw_callout_badge,
    draw_highlighter_rect,
    draw_marker_polyline,
    draw_step_pill,
    draw_subtitle,
    gen_arrow_points,
    gen_box_points,
    gen_check_points,
    gen_circle_points,
    gen_underline_points,
    mix_foley_into_audio,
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


def build_annotations(cfg_blocks: list[dict], manifest_blocks: list[dict]):
    abs_annots = []
    foley_events = []
    for cb, mb in zip(cfg_blocks, manifest_blocks):
        b0, b1 = mb["start"], mb["end"]
        bdur = max(0.1, b1 - b0)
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
    return abs_annots, foley_events


def compose_auto(script_json: str, manifest_json: str, out_mp4: str, dump_frames_dir: str | None = None):
    with open(script_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(manifest_json, "r", encoding="utf-8") as f:
        man = json.load(f)

    fps = int(cfg.get("fps", 30))
    W = int(cfg.get("width", 1920))
    H = int(cfg.get("height", 1080))
    sub_size = int(cfg.get("subtitle_font_size", 46))
    total_dur = float(man["total_duration"])

    # Preload PPT slides, terminal backdrops, code backdrops (+ real .py files), & whiteboard diagram canvas
    slides = {}
    term_backdrops = {}
    code_backdrops = {}
    code_file_cache = {}
    git_canvas = None
    for blk in cfg["blocks"]:
        if blk["kind"] == "ppt":
            name = blk["slide"]
            if name not in slides:
                path = os.path.join(cfg["ppt_dir"], name)
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Missing PPT PNG: {path}")
                if img.shape[1] != W or img.shape[0] != H:
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                slides[name] = img
        elif blk["kind"] == "terminal":
            term_backdrops[blk["id"]] = build_terminal_backdrop(W, H, title=blk.get("window_title", "Terminal"))
        elif blk["kind"] == "code":
            code_backdrops[blk["id"]] = build_code_backdrop(W, H, filename=blk.get("filename", "script.py"))
            if "code_file" in blk:
                with open(blk["code_file"], "r", encoding="utf-8") as cf:
                    all_lns = [l.rstrip("\r\n") for l in cf.readlines()]
                s_ln = int(blk.get("start_lineno", 1))
                e_ln = int(blk.get("end_lineno", len(all_lns)))
                code_file_cache[blk["id"]] = all_lns[s_ln - 1 : e_ln]
        elif blk["kind"] == "git_diagram":
            git_canvas = build_whiteboard_canvas(W, H)

    cues = parse_srt(man["srt_path"])
    annots, foley_events = build_annotations(cfg["blocks"], man["blocks"])

    # Mix whiteboard foley SFX into cloned narration
    sr, base_audio = wavfile.read(man["narration_wav"])
    mixed_audio = mix_foley_into_audio(base_audio, sr, foley_events)
    work_dir = os.path.dirname(man["narration_wav"])
    mixed_wav = os.path.join(work_dir, "narration_mixed.wav")
    wavfile.write(mixed_wav, sr, mixed_audio)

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
    # Dump 1 verification frame per key block (P39 table, Terminal 1, Terminal 2, Terminal 3, P42 outro)
    dump_marks = set()
    for idx in [2, 4, 6, 7, 8]:
        if idx < len(man["blocks"]):
            mb = man["blocks"][idx]
            dump_marks.add(round(mb["start"] + mb["duration"] * 0.80, 1))
    dumped = set()

    total_frames = int(round(total_dur * fps))
    print(f"Rendering AUTO 1080p: {total_frames} frames ({total_dur:.2f}s @ {fps}fps) -> {out_mp4}")

    try:
        for f_idx in range(total_frames):
            t = f_idx / fps

            cb_act = cfg["blocks"][-1]
            mb_act = man["blocks"][-1]
            for cb, mb in zip(cfg["blocks"], man["blocks"]):
                if mb["start"] <= t < mb["end"]:
                    cb_act, mb_act = cb, mb
                    break

            # 1. Base frame (PPT, Animated 1080p Terminal, Code Explainer, or Git Diagram)
            if cb_act["kind"] == "ppt":
                frame = apply_whiteboard_sheen(slides[cb_act["slide"]].copy(), t)
            elif cb_act["kind"] == "terminal":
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
            elif cb_act["kind"] == "code":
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
            elif cb_act["kind"] == "git_diagram":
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

            # 3. PIL overlays: Callouts + Step Pill + 46px Large Teaching Subtitle
            active_pill = cb_act.get("step_pill")
            active_sub = ""
            for s0, s1, txt in cues:
                if s0 <= t <= s1:
                    active_sub = txt
                    break

            if pil_callouts or active_pill or active_sub:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
                for a, prog in pil_callouts:
                    draw_callout_badge(
                        pil_img, a["text"], a["x"], a["y"], prog,
                        color_name=a.get("color", "red"),
                        font_size=a.get("font_size", 27),
                        anchor=a.get("anchor", "tl"),
                    )
                if active_pill:
                    draw_step_pill(pil_img, active_pill["text"], color_name=active_pill.get("color", "blue"))
                if active_sub:
                    draw_subtitle(pil_img, active_sub, font_size=sub_size)
                frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGR)

            if t > total_dur - 0.9:
                fade = max(0.0, (total_dur - t) / 0.9)
                frame = (frame.astype(np.float32) * fade).astype(np.uint8)

            if dump_frames_dir:
                for m in dump_marks:
                    if m not in dumped and abs(t - m) < (1.0 / fps):
                        out_jpg = os.path.join(dump_frames_dir, f"t2_1_check_{m:05.1f}s.jpg")
                        cv2.imencode(".jpg", frame)[1].tofile(out_jpg)
                        dumped.add(m)

            proc.stdin.write(frame.tobytes())
            if (f_idx + 1) % (fps * 15) == 0:
                print(f"  Progress: {f_idx + 1}/{total_frames} frames ({100*(f_idx+1)/total_frames:.1f}%)")
    finally:
        proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg exited with code {proc.returncode}")
    print(f"Finished AUTO 1080p rendering -> {out_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump-frames", default=None)
    args = parser.parse_args()
    compose_auto(args.script, args.manifest, args.out, args.dump_frames)
