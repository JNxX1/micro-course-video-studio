"""
v2 Micro-Course Composer:
- Fixed 1.0x camera (no pan/zoom cropping)
- 46px large crisp teaching subtitles (0 typos, 0 filler '一个')
- 14-block cloned-voice narration with automatic PPT duration adaptation & smooth screen-recording sync
- lemo-opuscar whiteboard hand-drawn annotations + subtle marker/pop foley SFX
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


def build_block_annotations(cfg_blocks: list[dict], manifest_blocks: list[dict]):
    """Convert relative block annotation ratios (r0, r1) OR exact source timestamps (src_t0, src_t1) into absolute timestamps."""
    abs_annots = []
    foley_events = []
    for cb, mb in zip(cfg_blocks, manifest_blocks):
        b0, b1 = mb["start"], mb["end"]
        bdur = max(0.1, b1 - b0)
        is_video = cb.get("kind") == "video"
        src_s = cb.get("src_start", 0.0)
        src_e = cb.get("src_end", 1.0)
        src_dur = max(0.1, src_e - src_s)

        for idx, a in enumerate(cb.get("annotations", [])):
            item = dict(a)
            item["uid"] = f"{cb['id']}_{idx}"
            item["is_video"] = is_video
            if is_video and "src_t0" in a and "src_t1" in a:
                r0 = max(0.0, min(1.0, (a["src_t0"] - src_s) / src_dur))
                r1 = max(0.0, min(1.0, (a["src_t1"] - src_s) / src_dur))
                item["start"] = b0 + r0 * bdur
                item["end"] = b0 + r1 * bdur
            else:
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

    # Load PPT slides safely (Unicode path safe)
    slides = {}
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

    cues = parse_srt(man["srt_path"])
    annots, foley_events = build_block_annotations(cfg["blocks"], man["blocks"])

    # Mix subtle whiteboard foley SFX into cloned narration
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
    # Pick up to 6 spread-out verification timestamps safely for any block count
    n_blks = len(man["blocks"])
    sample_idxs = sorted(set(min(n_blks - 1, int(round(i * (n_blks - 1) / 5))) for i in range(min(6, n_blks))))
    dump_marks = {
        round(man["blocks"][idx]["start"] + man["blocks"][idx]["duration"] * 0.72, 1)
        for idx in sample_idxs
    }
    privacy_blurs = cfg.get("privacy_blurs", [])
    dumped = set()

    # ROI Scene-Change Guard state: prevents spatial annotations from lingering after page scroll / tab switch
    roi_anchors = {}
    killed_uids = set()
    killed_groups = set()

    total_frames = int(round(total_dur * fps))
    print(f"Rendering v2 FIXED-CAMERA 1080p: {total_frames} frames ({total_dur:.2f}s @ {fps}fps) -> {out_mp4}")

    try:
        for f_idx in range(total_frames):
            t = f_idx / fps

            # Locate active block
            cb_act = cfg["blocks"][-1]
            mb_act = man["blocks"][-1]
            for cb, mb in zip(cfg["blocks"], man["blocks"]):
                if mb["start"] <= t < mb["end"]:
                    cb_act, mb_act = cb, mb
                    break

            # 1. Base frame (PPT or time-synced screen recording — FIXED 1.0x CAMERA!)
            if cb_act["kind"] == "ppt":
                frame = apply_whiteboard_sheen(slides[cb_act["slide"]].copy(), t)
            else:
                vpath = cb_act.get("source_video", cfg["source_video"])
                st = _get_cap(vpath)
                cap_cur, src_fps, last_src_idx, cached_src = st
                u = (t - mb_act["start"]) / max(1e-4, mb_act["duration"])
                u = max(0.0, min(1.0, u))
                t_orig = cb_act["src_start"] + u * (cb_act["src_end"] - cb_act["src_start"])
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

            # 2. Vector strokes & highlighters (with automatic ROI scene-change guard!)
            clean_base = frame.copy() if cb_act["kind"] == "video" else None
            pil_callouts = []
            for a in annots:
                if a["start"] <= t <= a["end"]:
                    uid = a["uid"]
                    grp = a.get("group")
                    if uid in killed_uids or (grp and grp in killed_groups):
                        continue
                    typ = a["type"]
                    # Auto ROI guard on video blocks: if underlying screen scrolls/switches tab, auto-dismiss!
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
                                if diff > 14.0:
                                    killed_uids.add(uid)
                                    if grp:
                                        killed_groups.add(grp)
                                    continue

                    prog = (t - a["start"]) / max(0.05, a.get("draw", 0.5))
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
                        font_size=a.get("font_size", 28),
                        anchor=a.get("anchor", "tl"),
                    )
                if active_pill:
                    draw_step_pill(pil_img, active_pill["text"], color_name=active_pill.get("color", "blue"))
                if active_sub:
                    draw_subtitle(pil_img, active_sub, font_size=sub_size)
                frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGR)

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
                print(f"  Progress: {f_idx + 1}/{total_frames} frames ({100*(f_idx+1)/total_frames:.1f}%)")
    finally:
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
