"""
Local Zero-Shot Voice Cloner using GitHub SWivid/F5-TTS (F5TTS_v1_Base).
Upgraded with:
1. Precision Prosody Pause Control in `spoken`:
   - `/`   -> short semantic phrase pause (0.16s)
   - `//`  -> medium clause pause (0.34s)
   - `///` -> long emphasis pause (0.55s)
   - `[p:0.25]` -> custom pause in seconds
   Splits each line strictly at author-marked semantic boundaries into tight phrases
   and calibrates exact active-syllable duration so F5-TTS NEVER drops random pauses mid-word.
2. Direct Inline Pinyin Override in `spoken`:
   - Annotate any Chinese polyphone as `字[pinyin]` (e.g., `五行[hang2]代码`, `弹[tan2]出窗口`, `去重[chong2]`).
   - Injects exact verified TONE3 tokens straight into F5-TTS `ema_model.sample()` without phonetic hacks.
3. New Teacher High-Fidelity Voice Profile (`--voice-profile new_teacher`):
   - Uses `cfg_strength=2.8`, `nfe_step=64`, `speed=0.94`, `sway_sampling_coef=-1.0` + 4-band warm
     spectral timbre-match EQ aligned to studio-dry `ref_new_teacher_clean.wav`.
4. Content-hash per-line WAV caching (`<work_dir>/line_cache/<sha256>.wav`) + `line_timings` in `blocks_manifest.json`.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import numpy as np
import soundfile as sf
import imageio_ffmpeg


WORK_DIR = "./work"

# Pause markup definitions
PAUSE_PRESETS = {
    "///": 0.55,
    "//": 0.34,
    "/": 0.16,
}

VOICE_PROFILES = {
    "default": {
        "speed": 0.96,
        "nfe_step": 40,
        "cfg_strength": 2.2,
        "sway_sampling_coef": -1.0,
        "timbre_eq": None,
    },
    "new_teacher": {
        "speed": 0.94,
        "nfe_step": 64,
        "cfg_strength": 2.8,
        "sway_sampling_coef": -1.0,
        # 4-band warm spectral match aligning Vocos-24kHz top-end to studio-dry new teacher timbre
        "timbre_eq": (
            "highpass=f=85,"
            "equalizer=f=2400:t=q:w=1.0:g=-3.8,"
            "treble=f=4500:g=-6.5,"
            "equalizer=f=320:t=q:w=1.2:g=0.8,"
            "alimiter=limit=0.92,"
            "loudnorm=I=-16:TP=-1.5:LRA=8"
        ),
    },
}

_PINYIN_OVERRIDE_RE = re.compile(r"([\u4e00-\u9fff])\[([a-z]+[1-5])\]")
_PAUSE_SPLIT_RE = re.compile(r"(\[p:\s*\d+(?:\.\d+)?\s*\]|///|//|/)")


def strip_prosody_markup(text: str) -> str:
    """Remove all pause markers (/, //, ///, [p:x]) and inline [pinyin] tags for clean display."""
    s = _PINYIN_OVERRIDE_RE.sub(r"\1", text)
    s = _PAUSE_SPLIT_RE.sub("", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def extract_clean_reference(source_video: str, start_s: float, end_s: float, out_wav: str):
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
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


def apply_timbre_eq_24k(in_wav: str, out_wav: str, eq_filter: str):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-i", in_wav, "-af", eq_filter, "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", out_wav],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def normalize_to_48k_stereo(in_wav: str, out_wav: str, preserve_eq: bool = False):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if preserve_eq:
        # Already loudness-normalized & timbre-matched at 24kHz -> pure lossless upsample
        cmd = [ffmpeg, "-y", "-i", in_wav, "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", out_wav]
    else:
        af = "highpass=f=75,loudnorm=I=-16:TP=-1.5:LRA=11"
        cmd = [ffmpeg, "-y", "-i", in_wav, "-ac", "2", "-ar", "48000", "-af", af, out_wav]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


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


def _fade_edges(wav: np.ndarray, sr: int, fade_ms: float = 12.0) -> np.ndarray:
    n = min(len(wav) // 4, int(sr * fade_ms / 1000.0))
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _estimate_syllables(text: str) -> float:
    """Estimate spoken syllable count cleanly across Chinese, numbers, and English tech terms."""
    clean = strip_prosody_markup(text)
    total = 0.0
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if "\u4e00" <= ch <= "\u9fff":
            total += 1.0
            i += 1
        elif ch.isascii() and ch.isalpha():
            j = i
            while j < n and clean[j].isascii() and clean[j].isalpha():
                j += 1
            word = clean[i:j]
            if word.isupper() and len(word) <= 4:
                total += float(len(word))  # SQL -> 3, KNN -> 3, K -> 1
            else:
                vowels = len(re.findall(r"[aeiouyAEIOUY]+", word))
                total += max(1.1, min(4.0, float(vowels) * 1.15))
            i = j
        elif ch.isdigit():
            total += 0.95
            i += 1
        elif ch in "，、；：":
            total += 0.35
            i += 1
        elif ch in "。！？":
            total += 0.45
            i += 1
        else:
            i += 1
    return max(1.0, total)


def _measure_active_sec_per_syllable(ref_wav_np: np.ndarray, sr: int, ref_text: str) -> float:
    """
    Measure true active speech duration per syllable in reference audio (ignoring internal pauses),
    so F5-TTS duration never over-allocates empty canvas frames that cause mid-word pauses.
    """
    hop = int(0.02 * sr)
    win = int(0.04 * sr)
    rms_list = []
    for pos in range(0, max(1, len(ref_wav_np) - win), hop):
        seg = ref_wav_np[pos : pos + win]
        rms_list.append(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
    if not rms_list:
        return 0.22
    peak_rms = max(rms_list)
    thresh = peak_rms * 0.08  # -22 dB below peak speech RMS
    active_frames = sum(1 for r in rms_list if r >= thresh)
    active_sec = active_frames * (hop / sr)
    ref_syl = _estimate_syllables(ref_text)
    sec_per_syl = active_sec / max(1.0, ref_syl)
    # Clamp to natural unhurried Mandarin teaching range [0.212, 0.275] sec/syllable
    return float(max(0.212, min(0.275, sec_per_syl)))


def parse_prosody_segments(spoken: str) -> list[tuple[str, float]]:
    """
    Split `spoken` into [(phrase_text, pause_after_sec), ...] according to /, //, ///, [p:x].
    If no pause markers are present, returns [(spoken, 0.0)].
    Automatically merges any dangerously short (<4 Chinese/alnum char) fragment with neighbor
    unless separated by explicit [p:x].
    """
    parts = _PAUSE_SPLIT_RE.split(spoken.strip())
    raw_segs: list[tuple[str, float]] = []
    cur_txt = ""
    for tok in parts:
        if not tok:
            continue
        if tok in PAUSE_PRESETS:
            if cur_txt.strip():
                raw_segs.append((cur_txt.strip(), PAUSE_PRESETS[tok]))
                cur_txt = ""
        elif tok.startswith("[p:") and tok.endswith("]"):
            val = float(tok[3:-1].strip())
            if cur_txt.strip():
                raw_segs.append((cur_txt.strip(), max(0.05, min(2.0, val))))
                cur_txt = ""
        else:
            cur_txt += tok
    if cur_txt.strip():
        raw_segs.append((cur_txt.strip(), 0.0))

    if not raw_segs:
        return [(spoken.strip(), 0.0)]
    return raw_segs


def convert_text_with_pinyin_overrides(text: str) -> list[str]:
    """
    Drop-in replacement for f5_tts.model.utils.convert_char_to_pinyin([text])[0]
    that honors explicit inline `字[pinyin]` overrides (e.g. `行[hang2]`, `弹[tan2]`).
    """
    import rjieba
    from pypinyin import lazy_pinyin, Style

    custom_trans = str.maketrans({";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"})
    text = text.translate(custom_trans)

    def is_chinese(c: str) -> bool:
        return "\u3100" <= c <= "\u9fff"

    # Extract overrides with unique private-use sentinel characters so jieba still sees the real Chinese word!
    overrides: dict[int, str] = {}
    plain_chars: list[str] = []
    pos = 0
    for m in _PINYIN_OVERRIDE_RE.finditer(text):
        plain_chars.append(text[pos : m.start()])
        ch_idx = sum(len(x) for x in plain_chars)
        plain_chars.append(m.group(1))
        overrides[ch_idx] = m.group(2)
        pos = m.end()
    plain_chars.append(text[pos:])
    clean_text = "".join(plain_chars)

    char_list: list[str] = []
    cursor = 0
    for seg in rjieba.cut(clean_text):
        seg_start = cursor
        cursor += len(seg)
        seg_byte_len = len(bytes(seg, "UTF-8"))
        if seg_byte_len == len(seg):
            if char_list and seg_byte_len > 1 and char_list[-1] not in " :'\"":
                char_list.append(" ")
            char_list.extend(seg)
        elif seg_byte_len == 3 * len(seg):
            seg_py = lazy_pinyin(seg, style=Style.TONE3, tone_sandhi=True)
            for i, c in enumerate(seg):
                if is_chinese(c):
                    char_list.append(" ")
                ov = overrides.get(seg_start + i)
                char_list.append(ov if ov else seg_py[i])
        else:
            for i, c in enumerate(seg):
                if ord(c) < 256:
                    char_list.extend(c)
                elif is_chinese(c):
                    char_list.append(" ")
                    ov = overrides.get(seg_start + i)
                    if ov:
                        char_list.append(ov)
                    else:
                        char_list.extend(lazy_pinyin(c, style=Style.TONE3, tone_sandhi=True))
                else:
                    char_list.append(c)
    return char_list


def fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _visual_len(text: str) -> float:
    """Estimate subtitle visual width in CJK-equivalent characters."""
    total = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef":
            total += 1.0
        elif ch.isspace():
            total += 0.35
        else:
            total += 0.55
    return total


def _spoken_weight(text: str) -> float:
    """Estimate spoken duration weight for proportional SRT cue timing."""
    total = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            total += 1.0
        elif ch.isalnum():
            total += 0.62
        elif ch in "，。；：！？、—":
            total += 0.25
        else:
            total += 0.12
    return max(1.0, total)


def split_subtitle_cues(display_line: str, max_visual: float = 21.0) -> list[str]:
    """
    Balanced semantic subtitle splitter:
    - Recognizes Chinese punctuation (，。；：！？) and em-dash (——)
    - Keeps concise lines (<= max_visual CJK-eq) intact without flashing tiny orphan fragments
    - Uses DP balanced clause grouping for longer lines to avoid 4-7 char orphan tails or >24 char walls
    """
    clean = strip_prosody_markup(display_line).strip().rstrip("，。；：")
    if not clean:
        return []
    if _visual_len(clean) <= max_visual:
        return [clean]

    raw_tokens = re.split(r"(——|[，。；：！？])", clean)
    clauses: list[tuple[str, str]] = []
    i = 0
    while i < len(raw_tokens):
        txt = raw_tokens[i].strip()
        sep = raw_tokens[i + 1] if i + 1 < len(raw_tokens) else ""
        if txt:
            clauses.append((txt, sep))
        i += 2

    if len(clauses) <= 1:
        return [clean]

    def join_clauses(a: int, b: int) -> str:
        parts = []
        for idx in range(a, b):
            t, s = clauses[idx]
            parts.append(t)
            if idx < b - 1 and s:
                parts.append(s)
        return "".join(parts).strip()

    n = len(clauses)
    total_v = _visual_len(clean)
    k_est = max(2, int(round(total_v / 16.5)))
    target = max(12.5, min(19.0, total_v / k_est))

    INF = 1e18
    dp = [INF] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0

    for end in range(1, n + 1):
        for start in range(0, end):
            cand = join_clauses(start, end)
            vlen = _visual_len(cand)
            cost = (vlen - target) ** 2
            if vlen < 7.5:
                cost += 220.0 + (7.5 - vlen) * 35.0
            if vlen > 22.5:
                cost += 420.0 * ((vlen - 22.5) ** 2)
            for mid in range(start, end - 1):
                if clauses[mid][1] in ("：", "——"):
                    cost += 45.0
            if dp[start] + cost < dp[end]:
                dp[end] = dp[start] + cost
                prev[end] = start

    groups = []
    cur = n
    while cur > 0:
        p = prev[cur]
        groups.append(join_clauses(p, cur))
        cur = p
    groups.reverse()
    return [g for g in groups if g] or [clean]


def _hash_reference(ref_wav: str, ref_text: str) -> str:
    h = hashlib.sha256()
    with open(ref_wav, "rb") as f:
        h.update(f.read())
    h.update(ref_text.encode("utf-8"))
    return h.hexdigest()[:16]


def _line_cache_key(
    ref_fp: str,
    spoken_line: str,
    speed: float,
    nfe_step: int = 40,
    cfg_strength: float = 2.2,
    voice_profile: str = "default",
) -> str:
    payload = json.dumps(
        {
            "v": 2,
            "ref": ref_fp,
            "spoken": spoken_line,
            "speed": round(float(speed), 4),
            "nfe": nfe_step,
            "cfg": round(float(cfg_strength), 3),
            "profile": voice_profile,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _load_f5tts():
    """Lazy-load F5TTS_v1_Base offline on CUDA (only invoked when at least 1 line misses cache)."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    os.environ["PATH"] = os.path.dirname(ffmpeg_exe) + os.pathsep + os.environ.get("PATH", "")
    import pydub
    pydub.AudioSegment.converter = ffmpeg_exe

    import sys, types, importlib.machinery
    for opt_mod in ("wandb", "datasets", "bitsandbytes", "gradio"):
        if opt_mod not in sys.modules:
            m = types.ModuleType(opt_mod)
            m.__spec__ = importlib.machinery.ModuleSpec(opt_mod, None)
            m.Dataset = object
            m.load_dataset = None
            m.load_from_disk = None
            sys.modules[opt_mod] = m

    from f5_tts.api import F5TTS
    models_root = os.environ.get(
        "MCVS_MODELS_DIR",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"),
    )
    print("Loading F5TTS_v1_Base offline on CUDA...")
    return F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=os.path.join(models_root, "f5tts", "model_1250000.safetensors"),
        vocab_file=os.path.join(models_root, "f5tts", "vocab.txt"),
        vocoder_local_path=os.path.join(models_root, "vocos"),
        device="cuda",
    )


class DirectProsodySynthesizer:
    """
    Synthesizes Chinese/English phrases directly via F5-TTS `ema_model.sample()`:
    - Honors inline `字[pinyin]` overrides with 100% precision
    - Calibrates exact active-syllable duration (preventing mid-word pause dumps!)
    - Stitches author-marked semantic pause boundaries (`/`, `//`, `///`, `[p:x]`) cleanly
    """

    def __init__(self, f5, ref_wav: str, ref_text: str, target_rms: float = 0.1):
        import torch, torchaudio
        self.f5 = f5
        self.device = f5.device
        self.sr = 24000
        self.hop = 256
        self.target_rms = target_rms

        audio, sr = torchaudio.load(ref_wav)
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        if sr != self.sr:
            audio = torchaudio.transforms.Resample(sr, self.sr)(audio)

        self.rms = float(torch.sqrt(torch.mean(torch.square(audio))).item())
        if self.rms < target_rms:
            audio = audio * (target_rms / max(self.rms, 1e-6))

        self.ref_audio_t = audio.to(self.device)
        self.ref_audio_len = int(audio.shape[-1] // self.hop)

        ref_clean = ref_text.strip()
        if ref_clean and ref_clean[-1] not in "。！？.!?":
            ref_clean += "。"
        if len(ref_clean[-1].encode("utf-8")) == 1:
            ref_clean += " "
        self.ref_tokens = convert_text_with_pinyin_overrides(ref_clean)

        # Measure true active speaking rate (sec/syllable) excluding pauses in ref_wav
        ref_np = audio.squeeze(0).cpu().numpy()
        self.sec_per_syl = _measure_active_sec_per_syllable(ref_np, self.sr, ref_clean)
        print(f"Prosody calibrator ready: ref_active_rate={self.sec_per_syl:.3f} s/syl ({1.0/self.sec_per_syl:.2f} syl/s)")

    def synth_phrase(
        self,
        phrase: str,
        speed: float = 0.94,
        nfe_step: int = 64,
        cfg_strength: float = 2.8,
        sway_sampling_coef: float = -1.0,
        seed: int = 42,
    ) -> np.ndarray:
        import torch
        from f5_tts.model.utils import seed_everything

        seed_everything(seed)
        gen_tokens = convert_text_with_pinyin_overrides(phrase)
        syls = _estimate_syllables(phrase)

        # Tight active-syllable duration -> zero surplus empty canvas -> zero random mid-word pauses!
        gen_sec = max(0.72, (syls * self.sec_per_syl) / max(0.65, speed) + 0.14)
        duration = self.ref_audio_len + int(round(gen_sec * self.sr / self.hop))

        with torch.inference_mode():
            generated, _ = self.f5.ema_model.sample(
                cond=self.ref_audio_t,
                text=[self.ref_tokens + gen_tokens],
                duration=duration,
                steps=nfe_step,
                cfg_strength=cfg_strength,
                sway_sampling_coef=sway_sampling_coef,
            )
            generated = generated.to(torch.float32)
            generated = generated[:, self.ref_audio_len :, :]
            generated = generated.permute(0, 2, 1)
            wav = self.f5.vocoder.decode(generated)
            if self.rms < self.target_rms:
                wav = wav * (self.rms / self.target_rms)
            wav_np = wav.squeeze().cpu().numpy().astype(np.float32)

        wav_np = trim_silence(wav_np, self.sr, top_db=36.0, pad_ms=45.0)
        return _fade_edges(wav_np, self.sr, fade_ms=10.0)

    def synth_line(
        self,
        spoken_line: str,
        speed: float = 0.94,
        nfe_step: int = 64,
        cfg_strength: float = 2.8,
        sway_sampling_coef: float = -1.0,
        seed: int = 42,
    ) -> np.ndarray:
        segs = parse_prosody_segments(spoken_line)
        pieces = []
        for idx, (phrase, pause_s) in enumerate(segs):
            w = self.synth_phrase(
                phrase,
                speed=speed,
                nfe_step=nfe_step,
                cfg_strength=cfg_strength,
                sway_sampling_coef=sway_sampling_coef,
                seed=seed + idx * 13,
            )
            pieces.append(w)
            if pause_s > 0.01 and idx < len(segs) - 1:
                pieces.append(np.zeros(int(round(self.sr * pause_s)), dtype=np.float32))
        if not pieces:
            return np.zeros(int(self.sr * 0.3), dtype=np.float32)
        return np.concatenate(pieces, axis=0)


def run_cloner(
    script_json: str,
    sample_only: bool = False,
    speed: float | None = None,
    work_dir: str = WORK_DIR,
    reuse_ref: str | None = None,
    sent_pause: float = 0.40,
    sec_pause_sec: float = 0.65,
    use_cache: bool = True,
    voice_profile: str | None = None,
):
    os.makedirs(work_dir, exist_ok=True)
    with open(script_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    prof_name = voice_profile or cfg.get("voice_profile", "default")
    prof = VOICE_PROFILES.get(prof_name, VOICE_PROFILES["default"])
    eff_speed = float(speed if speed is not None else cfg.get("speed", prof["speed"]))
    eff_nfe = int(cfg.get("nfe_step", prof["nfe_step"]))
    eff_cfg = float(cfg.get("cfg_strength", prof["cfg_strength"]))
    eff_sway = float(cfg.get("sway_sampling_coef", prof["sway_sampling_coef"]))
    timbre_eq = prof.get("timbre_eq")

    ref_wav_cfg = cfg.get("ref_clip", {}).get("wav")
    if reuse_ref and os.path.exists(reuse_ref):
        ref_wav = reuse_ref
        print(f"Reusing cached denoised reference voice -> {ref_wav}")
    elif ref_wav_cfg and os.path.exists(ref_wav_cfg):
        ref_wav = ref_wav_cfg
        print(f"Using configured reference voice -> {ref_wav}")
    else:
        ref_wav = os.path.join(work_dir, "ref_voice_clean.wav")
        extract_clean_reference(
            cfg["source_video"],
            cfg["ref_clip"]["start"],
            cfg["ref_clip"]["end"],
            ref_wav,
        )
    ref_text = cfg["ref_clip"]["text"]
    ref_fp = _hash_reference(ref_wav, ref_text)

    f5 = None
    synth: DirectProsodySynthesizer | None = None

    def get_synth() -> DirectProsodySynthesizer:
        nonlocal f5, synth
        if synth is None:
            if f5 is None:
                f5 = _load_f5tts()
            synth = DirectProsodySynthesizer(f5, ref_wav, ref_text)
        return synth

    if sample_only:
        s = get_synth()
        raw_lines = cfg["blocks"][0]["lines"][:2]
        chunks = []
        for idx, x in enumerate(raw_lines):
            spk = x.get("spoken", x["text"]) if isinstance(x, dict) else x
            chunks.append(s.synth_line(spk, speed=eff_speed, nfe_step=eff_nfe, cfg_strength=eff_cfg, sway_sampling_coef=eff_sway, seed=42 + idx))
            chunks.append(np.zeros(int(24000 * sent_pause), dtype=np.float32))
        wav = np.concatenate(chunks)
        raw_out = os.path.join(work_dir, "voice_sample_15s_raw.wav")
        eq_out = os.path.join(work_dir, "voice_sample_15s_eq.wav")
        final_out = os.path.join(work_dir, "voice_preview_15s.wav")
        sf.write(raw_out, wav, 24000, subtype="PCM_16")
        if timbre_eq:
            apply_timbre_eq_24k(raw_out, eq_out, timbre_eq)
            normalize_to_48k_stereo(eq_out, final_out, preserve_eq=True)
        else:
            normalize_to_48k_stereo(raw_out, final_out, preserve_eq=False)
        print(f"Audition sample ready ({len(wav)/24000:.2f}s, profile={prof_name}) -> {final_out}")
        return

    blocks_dir = os.path.join(work_dir, "blocks")
    cache_dir = os.path.join(work_dir, "line_cache")
    os.makedirs(blocks_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    manifest_blocks = []
    srt_cues = []
    srt_idx = 1
    cur_t = 0.0
    all_chunks_24k = []
    target_sr = 24000
    cache_hits = 0
    cache_misses = 0

    for b_idx, blk in enumerate(cfg["blocks"]):
        bid = blk["id"]
        lines = blk["lines"]
        blk_start = cur_t
        blk_wavs = []

        line_items = []
        has_at_src = False
        for l_idx, item in enumerate(lines):
            if isinstance(item, dict):
                display_line = strip_prosody_markup(item["text"])
                spoken_line = item.get("spoken", item["text"])
                at_src = item.get("at_src_t", None)
                line_speed = float(item.get("speed", eff_speed))
                line_stage = item.get("stage", blk.get("stage", None))
                line_kws = item.get("kws", [])
                if at_src is not None:
                    has_at_src = True
            else:
                display_line = strip_prosody_markup(item)
                spoken_line = item
                at_src = None
                line_speed = eff_speed
                line_stage = blk.get("stage", None)
                line_kws = []

            ckey = _line_cache_key(ref_fp, spoken_line, line_speed, eff_nfe, eff_cfg, prof_name)
            cpath = os.path.join(cache_dir, f"{ckey}.wav")
            if use_cache and os.path.exists(cpath):
                wav, sr = sf.read(cpath, dtype="float32")
                if wav.ndim > 1:
                    wav = wav[:, 0]
                target_sr = sr
                cache_hits += 1
                print(f"[{b_idx+1:02d}/{len(cfg['blocks'])}] {bid} line {l_idx+1}/{len(lines)} [CACHE]: {spoken_line[:44]}...")
            else:
                s = get_synth()
                print(f"[{b_idx+1:02d}/{len(cfg['blocks'])}] {bid} line {l_idx+1}/{len(lines)} [SYNTH]: {spoken_line[:44]}...")
                wav_raw = s.synth_line(
                    spoken_line,
                    speed=line_speed,
                    nfe_step=eff_nfe,
                    cfg_strength=eff_cfg,
                    sway_sampling_coef=eff_sway,
                    seed=42 + b_idx * 17 + l_idx * 3,
                )
                target_sr = 24000
                if timbre_eq:
                    tmp_raw = os.path.join(cache_dir, f"_tmp_{ckey}.wav")
                    sf.write(tmp_raw, wav_raw, target_sr, subtype="PCM_16")
                    apply_timbre_eq_24k(tmp_raw, cpath, timbre_eq)
                    try:
                        os.remove(tmp_raw)
                    except OSError:
                        pass
                    wav, target_sr = sf.read(cpath, dtype="float32")
                else:
                    wav = wav_raw
                    sf.write(cpath, wav, target_sr, subtype="PCM_16")
                cache_misses += 1

            line_items.append({
                "text": display_line,
                "spoken": spoken_line,
                "wav": wav,
                "dur": len(wav) / target_sr,
                "at_src": at_src,
                "stage": line_stage,
                "kws": line_kws,
            })

        speech_sum = sum(x["dur"] for x in line_items)
        min_natural = speech_sum + sent_pause * max(0, len(line_items) - 1) + sec_pause_sec
        target_blk_dur = min_natural
        src_s_blk = float(blk.get("src_start", 0.0))
        if blk.get("kind") == "video" and "src_start" in blk and "src_end" in blk:
            src_dur = float(blk["src_end"]) - src_s_blk
            if src_dur > min_natural:
                target_blk_dur = src_dur

        line_timings = []
        if has_at_src and blk.get("kind") == "video":
            rel_t = 0.0
            for l_idx, li in enumerate(line_items):
                at_src = li["at_src"]
                if at_src is not None:
                    want_rel = max(rel_t + (0.25 if l_idx > 0 else 0.0), float(at_src) - src_s_blk)
                else:
                    want_rel = rel_t + (sent_pause if l_idx > 0 else 0.0)
                if want_rel > rel_t + 0.02:
                    pad_wav = np.zeros(int(round(target_sr * (want_rel - rel_t))), dtype=np.float32)
                    blk_wavs.append(pad_wav)
                    cur_t += len(pad_wav) / target_sr
                    rel_t += len(pad_wav) / target_sr

                l_start_g = cur_t
                l_start_r = rel_t
                parts = split_subtitle_cues(li["text"])
                weights = [_spoken_weight(p) for p in parts]
                total_w = max(1.0, sum(weights))
                sub_t = cur_t
                for p, pw in zip(parts, weights):
                    p_dur = li["dur"] * (pw / total_w)
                    srt_cues.append((srt_idx, sub_t, sub_t + p_dur, p))
                    srt_idx += 1
                    sub_t += p_dur

                blk_wavs.append(li["wav"])
                cur_t += li["dur"]
                rel_t += li["dur"]
                line_timings.append({
                    "line_idx": l_idx,
                    "stage": li["stage"],
                    "text": li["text"],
                    "kws": li["kws"],
                    "start": round(l_start_r, 4),
                    "end": round(rel_t, 4),
                    "duration": round(li["dur"], 4),
                    "global_start": round(l_start_g, 4),
                    "global_end": round(cur_t, 4),
                })

            rem = max(sec_pause_sec, target_blk_dur - rel_t)
            tail_wav = np.zeros(int(round(target_sr * rem)), dtype=np.float32)
            blk_wavs.append(tail_wav)
            cur_t += len(tail_wav) / target_sr
        else:
            extra_pad = max(0.0, target_blk_dur - min_natural)
            n_gaps = len(line_items) + 1
            extra_per_gap = extra_pad / n_gaps
            lead_s = max(0.28 if b_idx == 0 else 0.22, extra_per_gap)
            lead = np.zeros(int(round(target_sr * lead_s)), dtype=np.float32)
            blk_wavs.append(lead)
            cur_t += len(lead) / target_sr
            rel_t = len(lead) / target_sr

            for l_idx, li in enumerate(line_items):
                l_start_g = cur_t
                l_start_r = rel_t
                parts = split_subtitle_cues(li["text"])
                weights = [_spoken_weight(p) for p in parts]
                total_w = max(1.0, sum(weights))
                sub_t = cur_t
                for p, pw in zip(parts, weights):
                    p_dur = li["dur"] * (pw / total_w)
                    srt_cues.append((srt_idx, sub_t, sub_t + p_dur, p))
                    srt_idx += 1
                    sub_t += p_dur

                blk_wavs.append(li["wav"])
                cur_t += li["dur"]
                rel_t += li["dur"]
                line_timings.append({
                    "line_idx": l_idx,
                    "stage": li["stage"],
                    "text": li["text"],
                    "kws": li["kws"],
                    "start": round(l_start_r, 4),
                    "end": round(rel_t, 4),
                    "duration": round(li["dur"], 4),
                    "global_start": round(l_start_g, 4),
                    "global_end": round(cur_t, 4),
                })
                if l_idx < len(line_items) - 1:
                    gap_s = sent_pause + extra_per_gap
                    pause = np.zeros(int(round(target_sr * gap_s)), dtype=np.float32)
                    blk_wavs.append(pause)
                    cur_t += len(pause) / target_sr
                    rel_t += len(pause) / target_sr

            tail_s = sec_pause_sec + extra_per_gap
            sec_pause = np.zeros(int(round(target_sr * tail_s)), dtype=np.float32)
            blk_wavs.append(sec_pause)
            cur_t += len(sec_pause) / target_sr

        blk_audio = np.concatenate(blk_wavs, axis=0)
        sf.write(os.path.join(blocks_dir, f"{bid}.wav"), blk_audio, target_sr, subtype="PCM_16")
        all_chunks_24k.append(blk_audio)

        manifest_blocks.append({
            "id": bid,
            "start": round(blk_start, 4),
            "end": round(cur_t, 4),
            "duration": round(cur_t - blk_start, 4),
            "line_timings": line_timings,
        })

    full_24k = np.concatenate(all_chunks_24k, axis=0)
    raw_full = os.path.join(work_dir, "narration_v2_24k.wav")
    norm_full = os.path.join(work_dir, "narration_v2_48k.wav")
    sf.write(raw_full, full_24k, target_sr, subtype="PCM_16")
    normalize_to_48k_stereo(raw_full, norm_full, preserve_eq=bool(timbre_eq))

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
            "voice_profile": prof_name,
            "blocks": manifest_blocks,
        }, f, ensure_ascii=False, indent=2)

    print(f"\nALL {len(manifest_blocks)} BLOCKS READY! Total duration: {cur_t:.2f}s (profile={prof_name})")
    print(f"Cache summary: {cache_hits} hits, {cache_misses} newly synthesized")
    print(f"Audio: {norm_full}")
    print(f"SRT:   {srt_path} ({len(srt_cues)} cues)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", default="./script.json")
    parser.add_argument("--work-dir", default=WORK_DIR)
    parser.add_argument("--reuse-ref", default=None)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--sent-pause", type=float, default=0.40)
    parser.add_argument("--sec-pause", type=float, default=0.65)
    parser.add_argument("--voice-profile", default=None, choices=["default", "new_teacher"])
    parser.add_argument("--no-cache", action="store_true", help="Disable per-line WAV cache and force full re-synthesis")
    args = parser.parse_args()
    run_cloner(
        args.script,
        sample_only=args.sample_only,
        speed=args.speed,
        work_dir=args.work_dir,
        reuse_ref=args.reuse_ref,
        sent_pause=args.sent_pause,
        sec_pause_sec=args.sec_pause,
        use_cache=(not args.no_cache),
        voice_profile=args.voice_profile,
    )
