"""
Video inspection helper for Micro-Course Video Studio.
Supports 3 modes so any AI agent can inspect raw recordings & verify finished MP4s in one command:
  1. grid   : Sample frames every N seconds into 4x4 timestamped contact sheets (for cutting alt-tabs).
  2. ruler  : Dump 1920x1080 frames with a 100px coordinate grid (for measuring exact highlight & blur boxes).
  3. verify : Print MP4 metadata (WxH, fps, duration, MB) and extract clean verification frames.
"""

import argparse
import os
import cv2
import numpy as np


def _save_jpg(path: str, img: np.ndarray, quality: int = 90):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])[1].tofile(path)


def run_grid(video: str, out_dir: str, step: float):
    cap = cv2.VideoCapture(video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = fc / fps
    print(f"Video: {w}x{h} @ {fps:.2f}fps, {fc} frames, {dur:.2f}s ({dur/60:.2f} min)")

    tiles = []
    for t in np.arange(0, dur, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if not ok:
            continue
        sm = cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA)
        lbl = f"{int(t//60):02d}:{int(t%60):02d} ({int(t)}s)"
        cv2.rectangle(sm, (4, 4), (195, 34), (0, 0, 0), -1)
        cv2.putText(sm, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        tiles.append(sm)
    cap.release()

    for gi in range(0, len(tiles), 16):
        chunk = tiles[gi:gi + 16]
        while len(chunk) < 16:
            chunk.append(np.zeros((270, 480, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(chunk[r * 4:(r + 1) * 4]) for r in range(4)])
        p = os.path.join(out_dir, f"grid_{gi // 16 + 1}.jpg")
        _save_jpg(p, grid, quality=88)
        print("Saved:", p)


def run_frames(video: str, out_dir: str, times: list[float], draw_ruler: bool):
    cap = cv2.VideoCapture(video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sz = os.path.getsize(video) / (1024 * 1024)
    print(f"MP4: {w}x{h} @ {fps:.2f}fps, {fc} frames ({fc/fps:.2f}s), {sz:.2f} MB")

    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if not ok:
            continue
        img = cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA) if (f.shape[1] != 1920 or f.shape[0] != 1080) else f
        if draw_ruler:
            for x in range(100, 1920, 100):
                cv2.line(img, (x, 0), (x, 1080), (200, 200, 255), 1)
                cv2.putText(img, str(x), (x + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1)
            for y in range(100, 1080, 100):
                cv2.line(img, (0, y), (1920, y), (200, 200, 255), 1)
                cv2.putText(img, str(y), (6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1)
            p = os.path.join(out_dir, f"ruler_{t:06.1f}s.jpg")
        else:
            p = os.path.join(out_dir, f"verify_{t:06.1f}s.jpg")
        _save_jpg(p, img, quality=90)
        print("Saved:", p)
    cap.release()


def main():
    parser = argparse.ArgumentParser(description="Inspect raw recordings or verify rendered MP4s")
    parser.add_argument("--mode", choices=["grid", "ruler", "verify"], required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--step", type=float, default=5.0, help="Seconds between tiles in grid mode")
    parser.add_argument("--times", default="", help="Comma-separated timestamps in seconds for ruler/verify mode")
    args = parser.parse_args()

    if args.mode == "grid":
        run_grid(args.video, args.out, args.step)
    else:
        times = [float(x.strip()) for x in args.times.split(",") if x.strip()]
        run_frames(args.video, args.out, times, draw_ruler=(args.mode == "ruler"))


if __name__ == "__main__":
    main()
