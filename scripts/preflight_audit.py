"""
Pre-Render Preflight Audit Tool for Micro-Course Video Studio.
Catches the 5 highest-frequency production defects BEFORE wasting GPU TTS or render time:
  1. Polyphone scan (pypinyin TONE3) — specifically flags known F5-TTS traps like 弹窗/弹出(dan4), 行, 重, 为
  2. English short-word & CLI flag traps in spoken (bin, Git, Gitee, WSL, LLM, Deep, ARM64, Close, --flag)
  3. Subtitle leakage guard (ensures display 'text' never exposes 'spoken' phonetic hacks like 坛窗/宾目录/航/崇)
  4. Audio-video sync & at_src_t timing validator (when --manifest is provided)
  5. Source-video ROI stability dry-run (samples actual frames to warn before compose_v2's diff > 14.0 kills a box!)
"""

import argparse
import json
import os
import re
import sys
import cv2
import numpy as np

try:
    from pypinyin import pinyin, Style
    HAS_PYPINYIN = True
except ImportError:
    HAS_PYPINYIN = False


# High-risk Chinese polyphones frequently misread by F5-TTS
POLY_WATCH = set("弹行重为长调切着差参露模")
# Known bad pinyin readings in instructional IT contexts
BAD_POLY_PATTERNS = [
    (r"弹[窗出]", "dan4", "弹窗/弹出易误读为4声 dàn，spoken 建议改用「坛窗/坛出」或「打开/出现」"),
    (r"(这一行|行首|逐行|每行|代码行)", "xing2", "表行列的「行」易误读为 xíng，spoken 建议改写为「航」"),
    (r"(去重|重叠|重复)", "zhong4", "表重复的「重」易误读为 zhòng，spoken 建议改写为「崇」"),
    (r"(整合为|跃升为|切换为|改为)", "wei4", "「为」易误读为4声 wèi，spoken 建议改写为「成为/换成」"),
]

# Risky short English words & CLI flags in spoken
RISKY_EN_WORDS = {
    "bin": "易读成「贝/bēi」，建议改用「宾目录」或「执行目录」",
    "git": "偶发读成 G-A-T，建议听审确认或改用「版本控制工具」",
    "gitee": "易读成 get tee，建议改用「码云平台」",
    "wsl": "易吞字母，建议改用「Linux 子系统」",
    "llm": "易乱读，建议改用「大模型」",
    "deep": "易读成「低皮」，建议改用「已有虚拟环境」",
    "arm64": "易吞音，建议改用「A R M 六十四」或「芯片架构」",
    "amd64": "建议改用「A M D 六十四」",
    "close": "易错读，建议改用「关闭按钮」",
}

# Phonetic hacks that MUST NEVER leak into visible display 'text'
SUBTITLE_LEAK_HACKS = [
    "坛窗", "坛出", "宾目录", "双杠", "去崇", "崇叠", "崇复", "这一航", "航首", "逐航", "工敷", "公夫",
]


def audit_script(script_path: str, manifest_path: str | None = None, check_roi: bool = True) -> int:
    with open(script_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    fails = []
    warns = []

    print(f"=== PREFLIGHT AUDIT: {os.path.basename(script_path)} ===")

    # 1. Text / Spoken / Polyphone / English Trap / Subtitle Hygiene Audit
    print("\n[1/4] Polyphone, English-Term & Subtitle Hygiene Check")
    for blk in cfg.get("blocks", []):
        bid = blk["id"]
        for i, item in enumerate(blk.get("lines", [])):
            text = item["text"] if isinstance(item, dict) else item
            spoken = item.get("spoken", text) if isinstance(item, dict) else item

            # Hard FAIL: phonetic hack leaked into visible subtitle text
            for hack in SUBTITLE_LEAK_HACKS:
                if hack in text:
                    fails.append(f"[SUBTITLE-LEAK] {bid}#{i}: 字幕 text 含口播同音字「{hack}」 -> {text}")

            # Hard FAIL: raw CLI flags (--xxx or -x) inside spoken
            flag_m = re.findall(r"(?:^|\s)(--[A-Za-z0-9_-]+|-[A-Za-z]\b)", spoken)
            if flag_m:
                fails.append(f"[CLI-FLAG] {bid}#{i}: spoken 含未转写命令行参数 {flag_m}（易读成减号），请改为「双杠/杠」")

            # WARN: risky short English acronyms in spoken
            en_tokens = re.findall(r"[A-Za-z0-9_]+", spoken)
            for tok in en_tokens:
                low = tok.lower()
                if low in RISKY_EN_WORDS:
                    warns.append(f"[EN-TRAP] {bid}#{i}: spoken 含「{tok}」({RISKY_EN_WORDS[low]})")

            # WARN: long spoken sentence or 4+ digit numbers
            cn_len = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", spoken))
            if cn_len > 45:
                warns.append(f"[LONG-LINE] {bid}#{i}: spoken 偏长({cn_len}字 > 45)，建议拆分防 F5-TTS 口吃")
            if re.search(r"\d{4,}", spoken):
                warns.append(f"[BIG-NUM] {bid}#{i}: spoken 含4位以上数字，注意拆短句或中文读法防口吃 -> {spoken}")

            # Polyphone check with pypinyin
            if HAS_PYPINYIN:
                for pat, bad_py, hint in BAD_POLY_PATTERNS:
                    for m in re.finditer(pat, spoken):
                        seg = m.group(0)
                        pys = [p[0] for p in pinyin(seg, style=Style.TONE3)]
                        if bad_py in pys or "弹窗" in seg or "弹出" in seg:
                            fails.append(f"[POLYPHONE] {bid}#{i}: spoken 含「{seg}」({pys}) -> {hint}")

    # 2. Structural & Timeline Bounds Check
    print("[2/4] Block & Annotation Bounds Check")
    for blk in cfg.get("blocks", []):
        bid = blk["id"]
        if blk.get("kind") == "video":
            ss, se = float(blk["src_start"]), float(blk["src_end"])
            if se <= ss:
                fails.append(f"[VIDEO-BOUNDS] {bid}: src_end({se}) <= src_start({ss})")
            for i, item in enumerate(blk.get("lines", [])):
                if isinstance(item, dict) and item.get("at_src_t") is not None:
                    at = float(item["at_src_t"])
                    if at < ss - 0.1 or at > se:
                        fails.append(f"[AT-SRC-OOB] {bid}#{i}: at_src_t={at} 超出 [{ss}, {se}]")
            for ai, a in enumerate(blk.get("annotations", [])):
                if "src_t0" in a and "src_t1" in a:
                    if float(a["src_t1"]) < float(a["src_t0"]):
                        fails.append(f"[ANNOT-TIME] {bid} annot#{ai}: src_t1 < src_t0")

    # 3. Audio-Video Sync Check (if manifest exists)
    if manifest_path and os.path.exists(manifest_path):
        print("[3/4] Audio-Video Sync Check (Manifest)")
        with open(manifest_path, "r", encoding="utf-8") as f:
            man = json.load(f)
        for cb, mb in zip(cfg.get("blocks", []), man.get("blocks", [])):
            if cb.get("kind") != "video":
                continue
            sdur = float(cb["src_end"]) - float(cb["src_start"])
            bdur = float(mb["duration"])
            over = bdur - sdur
            status = "OK" if over <= 1.2 else "WARN"
            print(f"  [{cb['id']}] sdur={sdur:5.2f}s | bdur={bdur:5.2f}s | tail_hold={over:+5.2f}s ({status})")
            if over > 1.8:
                warns.append(f"[SYNC-HOLD] {cb['id']}: 配音比视频长 {over:.2f}s，尾部静帧偏久，建议精简口播或适当延长 src_end")
    else:
        print("[3/4] Audio-Video Sync Check skipped (no --manifest provided yet)")

    # 4. Pre-Render ROI Stability Dry-Run on actual source video(s)
    if check_roi:
        print("[4/4] Source-Video ROI Stability Dry-Run")
        caps = {}
        W = int(cfg.get("width", 1920))
        H = int(cfg.get("height", 1080))
        try:
            for blk in cfg.get("blocks", []):
                if blk.get("kind") != "video":
                    continue
                vpath = blk.get("source_video", cfg.get("source_video"))
                if not vpath or not os.path.exists(vpath):
                    warns.append(f"[ROI-SKIP] {blk['id']}: 找不到源视频 {vpath}")
                    continue
                if vpath not in caps:
                    c = cv2.VideoCapture(vpath)
                    caps[vpath] = (c, c.get(cv2.CAP_PROP_FPS) or 30.0)
                cap, fps = caps[vpath]
                ss, se = float(blk["src_start"]), float(blk["src_end"])

                for ai, a in enumerate(blk.get("annotations", [])):
                    typ = a.get("type")
                    if typ not in ("box", "circle", "highlighter", "spotlight") or "coords" not in a or "src_t0" not in a:
                        continue
                    if typ == "spotlight" and not a.get("roi_guard", True):
                        continue
                    t0 = max(ss, float(a["src_t0"]))
                    t1 = min(se, float(a.get("src_t1", se)))
                    if t1 <= t0 + 0.3:
                        continue
                    rx0, ry0, rx1, ry1 = [int(v) for v in a["coords"]]
                    rx0, ry0 = max(0, rx0), max(0, ry0)
                    rx1, ry1 = min(W, rx1), min(H, ry1)
                    if rx1 <= rx0 + 10 or ry1 <= ry0 + 10:
                        continue

                    thresh = float(a.get("roi_thresh", 26.0 if typ == "spotlight" else 14.0))
                    anchor = None
                    max_diff = 0.0
                    kill_t = None
                    sample_ts = np.arange(t0, t1 + 0.01, 0.5)
                    for st in sample_ts:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(st * fps)))
                        ok, frm = cap.read()
                        if not ok:
                            continue
                        if frm.shape[1] != W or frm.shape[0] != H:
                            frm = cv2.resize(frm, (W, H), interpolation=cv2.INTER_AREA)
                        patch = cv2.resize(frm[ry0:ry1, rx0:rx1], (48, 24)).astype(np.float32)
                        if anchor is None:
                            anchor = patch
                        else:
                            d = float(np.mean(np.abs(patch - anchor)))
                            if d > max_diff:
                                max_diff = d
                            if d > thresh and kill_t is None:
                                kill_t = st
                    if kill_t is not None:
                        warns.append(
                            f"[ROI-SHIFT] {blk['id']}#{ai}({typ}, grp={a.get('group')}): "
                            f"src_t={kill_t:.1f}s 处帧差 diff={max_diff:.1f} > {thresh:.1f}，渲染时将被提前消隐（请检查是否弹窗切换/滚屏或调后 src_t0）"
                        )
        finally:
            for c, _ in caps.values():
                c.release()
    else:
        print("[4/4] ROI Stability Dry-Run skipped (--no-roi)")

    # Print Summary
    print("\n================ AUDIT SUMMARY ================")
    if fails:
        print(f"FAILS ({len(fails)}):")
        for msg in fails:
            print("  [FAIL]", msg)
    if warns:
        print(f"WARNINGS ({len(warns)}):")
        for msg in warns:
            print("  [WARN]", msg)
    if not fails and not warns:
        print("100% CLEAN PASS! Zero fails, zero warnings.")
    elif not fails:
        print(f"PASS WITH {len(warns)} WARNING(S) — review warnings above before rendering.")
    else:
        print(f"BLOCKED: Fix {len(fails)} FAIL(s) before TTS / rendering!")
    return 1 if fails else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preflight Audit for Micro-Course Video Studio scripts")
    parser.add_argument("--script", required=True, help="Path to course script JSON")
    parser.add_argument("--manifest", default=None, help="Optional blocks_manifest.json for sync check")
    parser.add_argument("--no-roi", action="store_true", help="Skip source video ROI stability dry-run")
    args = parser.parse_args()
    sys.exit(audit_script(args.script, args.manifest, check_roi=(not args.no_roi)))
