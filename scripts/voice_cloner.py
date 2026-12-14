"""
Local Zero-Shot Voice Cloner using GitHub SWivid/F5-TTS (F5TTS_v1_Base).
1. Extracts & enhances a clean 8-9s reference vocal clip from the user's original MP4
   using FFmpeg broadcast denoising + presence clarity boost + loudness normalization.
2. Synthesizes studio-clear, fluent, zero-filler Chinese+English lecture audio in the
   user's own voice for either:
   - --sample-only : quick 15s audition clip (voice_sample_15s.wav)
   - full mode     : all 14 blocks + combined 48kHz stereo WAV + exact zero-typo SRT.
"""

import argparse
import json
import os
import subprocess
import numpy as np
import soundfile as sf
from scipy.io import wavfile
import imageio_ffmpeg


WORK_DIR = "./work"


def extract_clean_reference(source_video: str, start_s: float, end_s: float, out_wav: str):
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # Broadcast vocal cleanup: highpass rumble removal + spectral denoise + subtle clarity EQ + loudness norm
    af = (
        "highpass=f=85,"
        "afftdn=nf=-25,"
        "equalizer=f=3200:t=q:w=1.2:g=3,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start_s:.3f}",
        "-to", f"{end_s:.3f}",
        "-i", source_video,
        "-vn", "-ac", "1", "-ar", "24000",
        "-af", af,
        out_wav,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Extracted denoised reference voice ({end_s - start_s:.2f}s) -> {out_wav}")


def normalize_to_48k_stereo(in_wav: str, out_wav: str):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    af = "highpass=f=75,loudnorm=I=-16:TP=-1.5:LRA=11"
    subprocess.run(
        [ffmpeg, "-y", "-i", in_wav, "-ac", "2", "-ar", "48000", "-af", af, out_wav],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def trim_silence(wav: np.ndarray, sr: int, top_db: float = 38.0, pad_ms: float = 60.0) -> np.ndarray:
    """Trim excessive leading/trailing silence while keeping natural breathing room."""
    amp = np.abs(wav)
    peak = float(np.max(amp)) + 1e-8
    thresh = peak * (10.0 ** (-top_db / 20.0))
    idx = np.where(amp > thresh)[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_ms / 1000.0)
    i0 = max(0, int(idx[0]) - pad)
    i1 = min(len(wav), int(idx[-1]) + pad)
    return wav[i0:i1]


def fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def run_cloner(
    script_json: str,
    sample_only: bool = False,
    speed: float = 0.86,
    work_dir: str = WORK_DIR,
    reuse_ref: str | None = None,
    sent_pause: float = 0.55,
    sec_pause_sec: float = 0.85,
):
    os.makedirs(work_dir, exist_ok=True)
    with open(script_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if reuse_ref and os.path.exists(reuse_ref):
        ref_wav = reuse_ref
        print(f"Reusing cached denoised reference voice -> {ref_wav}")
    else:
        ref_wav = os.path.join(work_dir, "ref_voice_clean.wav")
        extract_clean_reference(
            cfg["source_video"],
            cfg["ref_clip"]["start"],
            cfg["ref_clip"]["end"],
            ref_wav,
        )
    ref_text = cfg["ref_clip"]["text"]

    # Ensure pydub / f5-tts can find bundled ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    os.environ["PATH"] = os.path.dirname(ffmpeg_exe) + os.pathsep + os.environ.get("PATH", "")
    import pydub
    pydub.AudioSegment.converter = ffmpeg_exe

    # Stub training-only optional imports so pure inference stays lean
    import sys, types, importlib.machinery
    for opt_mod in ("wandb", "datasets", "bitsandbytes", "gradio"):
        if opt_mod not in sys.modules:
            m = types.ModuleType(opt_mod)
            m.__spec__ = importlib.machinery.ModuleSpec(opt_mod, None)
            m.Dataset = object
            m.load_dataset = None
            m.load_from_disk = None
            sys.modules[opt_mod] = m

    # Import F5TTS API and load 100% offline from local downloaded models
    from f5_tts.api import F5TTS
    models_root = os.environ.get("MCVS_MODELS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
    print("Loading F5TTS_v1_Base offline on CUDA...")
    f5 = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=os.path.join(models_root, "f5tts", "model_1250000.safetensors"),
        vocab_file=os.path.join(models_root, "f5tts", "vocab.txt"),
        vocoder_local_path=os.path.join(models_root, "vocos"),
        device="cuda",
    )

    if sample_only:
        sample_lines = cfg["blocks"][0]["lines"] + cfg["blocks"][1]["lines"][:1]
        sample_text = "".join(sample_lines)
        raw_out = os.path.join(WORK_DIR, "voice_sample_15s_raw.wav")
        final_out = os.path.join(work_dir, "voice_preview_15s.wav")
        print(f"Synthesizing 15s audition sample: {sample_text}")
        wav, sr, _ = f5.infer(
            ref_file=ref_wav,
            ref_text=ref_text,
            gen_text=sample_text,
            speed=speed,
            remove_silence=False,
        )
        wav = trim_silence(wav, sr)
        sf.write(raw_out, wav, sr)
        normalize_to_48k_stereo(raw_out, final_out)
        print(f"Audition sample ready ({len(wav)/sr:.2f}s) -> {final_out}")
        return

    # Full synthesis for all blocks
    blocks_dir = os.path.join(work_dir, "blocks")
    os.makedirs(blocks_dir, exist_ok=True)

    manifest_blocks = []
    srt_cues = []
    srt_idx = 1
    cur_t = 0.0
    all_chunks_24k = []
    target_sr = 24000

    for b_idx, blk in enumerate(cfg["blocks"]):
        bid = blk["id"]
        lines = blk["lines"]
        blk_start = cur_t
        blk_wavs = []

        # Compute per-line audio first
        line_items = []
        has_at_src = False
        for l_idx, item in enumerate(lines):
            if isinstance(item, dict):
                display_line = item["text"]
                spoken_line = item.get("spoken", display_line)
                at_src = item.get("at_src_t", None)
                if at_src is not None:
                    has_at_src = True
            else:
                display_line = item
                spoken_line = item
                at_src = None
            print(f"[{b_idx+1:02d}/{len(cfg['blocks'])}] {bid} line {l_idx+1}/{len(lines)}: {spoken_line[:40]}...")
            wav, sr, _ = f5.infer(
                ref_file=ref_wav,
                ref_text=ref_text,
                gen_text=spoken_line,
                speed=speed,
                nfe_step=40,
                cfg_strength=2.2,
                remove_silence=False,
            )
            target_sr = sr
            wav = trim_silence(wav, sr, pad_ms=90.0)
            line_items.append((display_line, wav, len(wav) / sr, at_src))

        # For real-time screen-recording video blocks, NEVER compress video faster than 1.0x!
        speech_sum = sum(x[2] for x in line_items)
        min_natural = speech_sum + sent_pause * max(0, len(line_items) - 1) + sec_pause_sec
        target_blk_dur = min_natural
        src_s_blk = float(blk.get("src_start", 0.0))
        if blk.get("kind") == "video" and "src_start" in blk and "src_end" in blk:
            src_dur = float(blk["src_end"]) - src_s_blk
            if src_dur > min_natural:
                target_blk_dur = src_dur

        if has_at_src and blk.get("kind") == "video":
            # Exact per-line source-timestamp cue placement!
            rel_t = 0.0
            for l_idx, (display_line, wav, dur, at_src) in enumerate(line_items):
                if at_src is not None:
                    want_rel = max(rel_t + (0.25 if l_idx > 0 else 0.0), float(at_src) - src_s_blk)
                else:
                    want_rel = rel_t + (sent_pause if l_idx > 0 else 0.0)
                if want_rel > rel_t + 0.02:
                    pad_wav = np.zeros(int(round(target_sr * (want_rel - rel_t))), dtype=np.float32)
                    blk_wavs.append(pad_wav)
                    cur_t += len(pad_wav) / target_sr
                    rel_t += len(pad_wav) / target_sr

                parts = []
                buf = ""
                for ch in display_line:
                    buf += ch
                    if ch in "，。；：！？" and len(buf) >= 10:
                        parts.append(buf.strip("，。；："))
                        buf = ""
                if buf.strip():
                    parts.append(buf.strip("，。；："))
                if not parts:
                    parts = [display_line]
                total_chars = max(1, sum(len(p) for p in parts))
                sub_t = cur_t
                for p in parts:
                    p_dur = dur * (len(p) / total_chars)
                    srt_cues.append((srt_idx, sub_t, sub_t + p_dur, p))
                    srt_idx += 1
                    sub_t += p_dur

                blk_wavs.append(wav)
                cur_t += dur
                rel_t += dur

            rem = max(sec_pause_sec, target_blk_dur - rel_t)
            tail_wav = np.zeros(int(round(target_sr * rem)), dtype=np.float32)
            blk_wavs.append(tail_wav)
            cur_t += len(tail_wav) / target_sr
        else:
            extra_pad = max(0.0, target_blk_dur - min_natural)
            n_gaps = len(line_items) + 1
            extra_per_gap = extra_pad / n_gaps

            if extra_per_gap > 0.05:
                lead = np.zeros(int(round(target_sr * extra_per_gap)), dtype=np.float32)
                blk_wavs.append(lead)
                cur_t += len(lead) / target_sr

            for l_idx, (display_line, wav, dur, _) in enumerate(line_items):
                parts = []
                buf = ""
                for ch in display_line:
                    buf += ch
                    if ch in "，。；：！？" and len(buf) >= 10:
                        parts.append(buf.strip("，。；："))
                        buf = ""
                if buf.strip():
                    parts.append(buf.strip("，。；："))
                if not parts:
                    parts = [display_line]

                total_chars = max(1, sum(len(p) for p in parts))
                sub_t = cur_t
                for p in parts:
                    p_dur = dur * (len(p) / total_chars)
                    srt_cues.append((srt_idx, sub_t, sub_t + p_dur, p))
                    srt_idx += 1
                    sub_t += p_dur

                blk_wavs.append(wav)
                cur_t += dur
                if l_idx < len(line_items) - 1:
                    gap_s = sent_pause + extra_per_gap
                    pause = np.zeros(int(round(target_sr * gap_s)), dtype=np.float32)
                    blk_wavs.append(pause)
                    cur_t += len(pause) / target_sr

            tail_s = sec_pause_sec + extra_per_gap
            sec_pause = np.zeros(int(round(target_sr * tail_s)), dtype=np.float32)
            blk_wavs.append(sec_pause)
            cur_t += len(sec_pause) / target_sr

        blk_audio = np.concatenate(blk_wavs, axis=0)
        sf.write(os.path.join(blocks_dir, f"{bid}.wav"), blk_audio, target_sr)
        all_chunks_24k.append(blk_audio)

        manifest_blocks.append({
            "id": bid,
            "start": round(blk_start, 4),
            "end": round(cur_t, 4),
            "duration": round(cur_t - blk_start, 4),
        })

    # Combine full audio & normalize to 48kHz stereo
    full_24k = np.concatenate(all_chunks_24k, axis=0)
    raw_full = os.path.join(work_dir, "narration_v2_24k.wav")
    norm_full = os.path.join(work_dir, "narration_v2_48k.wav")
    sf.write(raw_full, full_24k, target_sr)
    normalize_to_48k_stereo(raw_full, norm_full)

    # Save SRT & manifest
    srt_path = os.path.join(work_dir, "subtitles_v2.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, s0, s1, txt in srt_cues:
            f.write(f"{i}\n{fmt_srt_time(s0)} --> {fmt_srt_time(s1)}\n{txt}\n\n")

    manifest_path = os.path.join(work_dir, "blocks_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_duration": round(cur_t, 4),
            "narration_wav": norm_full,
            "srt_path": srt_path,
            "blocks": manifest_blocks,
        }, f, ensure_ascii=False, indent=2)

    print(f"\nALL 14 BLOCKS SYNTHESIZED! Total duration: {cur_t:.2f}s")
    print(f"Audio: {norm_full}")
    print(f"SRT:   {srt_path} ({len(srt_cues)} cues)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", default="./script.json")
    parser.add_argument("--work-dir", default=WORK_DIR)
    parser.add_argument("--reuse-ref", default=None)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--speed", type=float, default=0.86)
    parser.add_argument("--sent-pause", type=float, default=0.55)
    parser.add_argument("--sec-pause", type=float, default=0.85)
    args = parser.parse_args()
    run_cloner(
        args.script,
        sample_only=args.sample_only,
        speed=args.speed,
        work_dir=args.work_dir,
        reuse_ref=args.reuse_ref,
        sent_pause=args.sent_pause,
        sec_pause_sec=args.sec_pause,
    )
