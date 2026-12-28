---
name: micro-course-video-studio
description: >-
  End-to-end automated 1080p whiteboard-explainer micro-course video production pipeline.
  Use when the user asks to create, polish, dub, or automate teaching/micro-course videos
  from PPTX slides, Word task docs, Python code/terminal runs, or silent screen recordings
  using local Qwen3-TTS voice cloning and hand-drawn whiteboard annotations.
---

# Micro-Course Video Studio · 全自动精品白板微课流水线

本 Skill 为**跨 AI 通用、自包含便携版**（内置完整脚本于 `./scripts/`），支持在 Windows 10/11 + NVIDIA GPU 环境下零猜测复现 1080p 精品教学微课。

## 0. 入口自动分流逻辑（拿到用户请求先按此判定）
直接根据**用户本次提供的素材**判定分支：
1. **用户提供了原始录屏视频**（单段或多段均可）：
   - **默认以录屏为主线全自动精修（`compose_v2.py`）**：先调用 `inspect_video.py --mode grid` 看清录屏内容 → **重点以 1s 粒度排查每段下载/操作尾段**，彻底剔除切屏、看文档、UAC 黑屏、报错页、个人隐私页及「点击下载后又点取消(`×`/已取消)」片段 → **双核对教材 Word 与实录真实点击**后编写口播与脚本 → 用 `--mode ruler` 实测白板框选、聚光与点击波纹坐标 → 经 `preflight_audit.py` 体检后配音渲染。
   - **人声兜底**：优先复用已有降噪干声 `ref_voice_clean.wav`；无缓存时若录屏含清晰原声则截取 8–10 秒降噪；仅完全无参考音色时向用户索要 8–10 秒干声。
2. **用户未提供录屏**（仅提供 PPT / Word / 代码或数据文件，或讲解抽象算法/机器学习原理）：
   - **算法/深度学习/机器学习原理讲解** → 走 **`kind: "anim_html"` 宽屏圆角原理动画引擎**（清爽极简白板大背景 + `1480×824` 暗夜圆角展示窗 + `scripts/anim_kit.js` + 放大版无斜纹动效重点卡片 + `outro_sketch` 白板三步速记），先跑 `anim_renderer.py --stills` 3 秒全阶段视觉自检再合片。
   - **纯命令行 / Python / Git 类** → 本机建隔离环境真跑代码采集真实输出，走 `compose_auto.py` 零录屏全自动出片（支持与 `anim_html` 无缝混排）。
   - **需扫码 / 网页登录或图形向导类** → 为用户输出「2 分钟静音无字幕录屏清单」，待录完后按分支 1 全自动精修。

## 1. 环境与输入检查（启动前必做）
1. **核对核心输入**：PPT 课件（确认章封面页、步骤页、总结页）、任务文档（`.docx`/`.md`，严格核对步骤与原文，若实录操作与教材有细微差异须先与用户对齐）、8–10 秒人声干声及逐字稿。
2. **Python 环境确认**：
   - **配音环境**：具备 `torch>=2.6`、`qwen_tts`、`pypinyin`、`scipy`、`soundfile`、`imageio_ffmpeg`；
   - **渲染环境**：具备 `cv2`、`PIL`、`numpy`、`scipy`、`imageio_ffmpeg`（若系统默认 `python` 缺依赖，务必显式使用对应 Conda 环境解释器）。
3. **首次部署离线语音模型（`Qwen3-TTS-12Hz-0.6B-Base`，仅 2.34 GB）**：
   ```bash
   pip install qwen-tts
   # 从 ModelScope / HuggingFace 下载 Qwen/Qwen3-TTS-12Hz-0.6B-Base 到本地目录，并通过环境变量指定：
   # $env:MCVS_QWEN3_MODEL_DIR = "<local_dir>/Qwen3-TTS-12Hz-0.6B-Base"
   ```

---

## 2. 标准 6 步执行命令清单

### Step 1：导出 PPT 为 1920×1080 PNG
```bash
python ./scripts/export_ppt.py <slides.pptx> <out_ppt_dir> 1,2,3,4
```

### Step 2：分析录屏（仅录屏课需要）
1. 全景扫描剔除无关画面与取消操作：
   ```bash
   python ./scripts/inspect_video.py --mode grid --video <raw.mp4> --out <scan_dir> --step 5
   ```
   （**铁律**：涉及软件下载或弹窗收尾的片段，须额外对最后 10–15 秒做 1s 粒度抽检，绝不剪入「点取消(`×`/已取消)」「报错页」「UAC 黑屏」或「桌面/文档泄漏」。）
2. 抽取带 100px 网格的 1920×1080 参考图实测坐标：
   ```bash
   python ./scripts/inspect_video.py --mode ruler --video <raw.mp4> --out <coord_dir> --times 25,60,120
   ```

### Step 3：编写课程脚本 JSON 并执行渲染前一键体检（Preflight Audit）
编写 JSON 后**先运行体检**（拦截多音字、停顿粒度、拼音 vocab 合法性、字幕泄漏与源视频 ROI 漂移）：
```bash
python ./scripts/preflight_audit.py --script <course.json>
```
若包含 `anim_html` 动画块，先用 3 秒静态帧 CLI 做渲染前视觉自检：
```bash
python ./scripts/anim_renderer.py --html <scene.html> --stages 0,1,2,3,4 --progress 0.72 --out <stills_dir>
```
确认 `0 FAIL` 且全部关键帧零重叠后再进入配音。

### Step 4：本地克隆配音（默认 `Qwen3-TTS-12Hz-0.6B-Base` + 两阶段多音字自动判音映射 + 单句缓存）
```bash
python ./scripts/voice_cloner.py \
  --engine qwen3 \
  --script <course.json> \
  --work-dir <work_dir> \
  --reuse-ref <clean_9s_voice.wav>
```
- **Qwen3-TTS 两阶段多音字自动判音映射（默认引擎 `--engine qwen3`）**：
  - 原生具备 **99.5% 音色还原度**与**真人级自然呼吸停顿**（无需人工 EQ，不出现词内错停）；
  - **阶段 1（语境自动判音）**：优先读取 `spoken` 中的显式 `字[pinyin]` 标注（如 `五行[hang2]代码`、`弹[tan2]出窗口`、`去重[chong2]`），同时内置 80+ 计算机/机器学习高频多音词库自动消歧（如 `五行/去重/弹出/作为/调节/调用/奇数`）；
  - **阶段 2（单音同音字无痕映射）**：仅在送入 Qwen3-TTS 的内部文本中将易错多音字映射为同声调单音汉字（如 `行(hang2)→航`、`重(chong2)→崇`、`弹(tan2)→谈`、`奇(ji1)→基`），**画面字幕 `text` 与 `.srt` 100% 保持规范原字**；
  - **录棚级黑背景降噪防割裂（`denoise_studio_floor`）**：内置 `115 Hz` 低切 + 自适应 STFT 维纳底噪抑制 + `35ms` 余弦平滑淡入淡出，彻底消除神经网络克隆声音“一说话带微弱房间底噪、句间停顿骤断”的噪声门呼吸割裂感；
  - 复用 `create_voice_clone_prompt` 单次编码参考声纹，按 `(engine, ref, spoken)` 哈希缓存每句 `.wav` 于 `<work_dir>/line_cache/`；严禁并发启动两个 GPU 配音进程。
- **配音后双检查**：
  1. 跑带 `--manifest` 的同步体检：`python ./scripts/preflight_audit.py --script <course.json> --manifest <work_dir>/blocks_manifest.json --no-roi`；
  2. 对新增/修改块的 `<work_dir>/blocks/<block_id>.wav` 直接调用音频读取工具实听，确认零多音字、零重字吞音后再渲染。

### Step 5：渲染 1080p 30fps 高清成片（CRF 14）
- **零录屏代码/终端课**：
  ```bash
  python ./scripts/compose_auto.py \
    --script <course.json> --manifest <work_dir>/blocks_manifest.json \
    --out <output_1080p.mp4> --dump-frames <verify_dir>
  ```
- **静音录屏课（精品版）**（内置真 `1.0x` 音画锁步、0.3s 块间柔和叠化转场、缓动聚光、点击波纹+轻音效、顶部进度条、关键词高亮字幕、清爽白板手绘结尾、`[ROI-KILLED]` 日志告警与 `privacy_blurs`）：
  ```bash
  python ./scripts/compose_v2.py \
    --script <course.json> --manifest <work_dir>/blocks_manifest.json \
    --out <output_1080p.mp4> --dump-frames <verify_dir>
  ```

### Step 6：强制多智能体音画双复查（交付前必做）
从最终 `.mp4` 直接抽取关键帧 `.png` 与重点音轨 `.wav`，并行派发独立的 **Visual QA** 与 **Audio QA** 智能体分别出具 PASS/FAIL 表，全部 **100% PASS** 方可交付。

---

## 3. 脚本 JSON 速查表（Schema Cheatsheet）

### 顶层字段
- `fps`: `30` | `width`: `1920` | `height`: `1080` | `subtitle_font_size`: `46`
- `ppt_dir` | `ref_clip`: `{"text": "..."}` | `source_video`（单个 `video` block 可覆盖）| `privacy_blurs`: `[[x0,y0,x1,y1], ...]`
- **精品质感可选字段（`compose_v2.py`）**：
  - `sync_mode`: `"true_1x"`（默认，真 1.0× 原速防 `at_src_t` 漂移）| `"stretch"`
  - `transition_dur`: `0.30`（块间柔和叠化时长秒数，配极轻微风转场声；设 `0` 关闭）
  - `show_progress_bar`: `true`（顶部 7px 分段式章节进度条）
  - `step_pill_style`: `"glass"`（磨砂玻璃圆点胶囊）| `"solid"`
  - `subtitle_highlights`: `[["Conda", "gold"], ["python.exe", "cyan"], ...]`（字幕语义关键词高亮，支持 `cyan`/`gold`/`mint`/`orange`）

### Block 类型（`blocks[]`）
1. **`kind: "ppt"`**：`slide`, `step_pill`（支持 `"pos": "tl"|"tr"` 与 `"y"` 防遮挡）, `lines`, `annotations`
2. **`kind: "video"`**（`compose_v2.py`）：`src_start`, `src_end`, 可选 `source_video`; 每条 `lines[]` 支持 `"at_src_t"` 锚定口播与可选 `"speed"` 微调；`annotations[]` 支持 `"src_t0"` / `"src_t1"` 与 `"group"` 绑定消隐
3. **`kind: "outro_sketch"`**（`compose_v2.py` 清爽白板手绘结尾）：`tag`, `title`, `steps: [{"num":"1","color":"blue","hl_color":"yellow_hl","title":"...","bullets":[...],"cmd":"..."}]`, `next_label`, `next_title`, `lines`（随结尾口播一步一步手绘画出，自带悬浮笔尖与笔触音效）
4. **`kind: "anim_html"`**（`compose_auto.py` / `compose_v2.py` 宽屏圆角算法原理动画）：`html`（引入 `/kit/anim_kit.js` 并暴露 `window.renderAt(stage, stageProgress, globalT, state)`）, `stage`, `theme`(`"dark"`|` "light"`), `sfx_marks: [{"r": 0.24, "kind": "focus_in"}, {"r": 0.94, "kind": "focus_out"}]`（支持 `focus_in` / `focus_out` / `radar` / `verdict_red` / `verdict_blue`）
5. **`kind: "code"` / `"terminal"` / `"git_diagram"`**（`compose_auto.py`）：完整读盘源码滚动、`match_highlights` ±0px 自动测框、Git 四区白板动画

### 标注类型与合法颜色（`annotations[]`）
- **颜色**：`red` | `blue` | `green` | `orange` | `purple` | `cyan` | `gold` | `yellow_hl` | `mint_hl` | `pink_hl`
- **类型**：
  - `spotlight`：`coords: [x0, y0, x1, y1]`, `dim_alpha`(默认 `0.38`), `fade_in`(`0.55`), `fade_out`(`0.45`), `radius`(`14`), `feather`(`12`), `roi_thresh`(`26.0`) — 缓慢柔和聚光，紧贴弹窗/目标区
  - `ripple`：`coords: [cx, cy]`, `draw`(`0.65`), `color`(`"red"`), `radius`(`56`) — 点击扩散波纹 + 极轻鼠标点击声
  - `box` / `circle` / `highlighter`：`coords: [x0, y0, x1, y1]`
  - `underline`：`coords: [x0, y, x1]` | `arrow`: `[x0, y0, x1, y1]` | `check`: `[cx, cy]`
  - `callout`：`text`, `x`, `y`, `anchor`（`tl` | `tr` | `bl` | `br` | `bc` | `center`）

---

## 4. 不可违背的质量铁律与验收门禁
1. **真 1.0× 镜头 + 1080p CRF 14 + 纯净教学声场**：禁止破坏上下文的平移裁切；默认不加 BGM 保持纯净专业教学声场；逐句用 `at_src_t` 锚定点击，避免「话说完了还没点」。
2. **口播字幕分离与 Qwen3-TTS 防错铁律（`text` vs `spoken`）**：
   - 字幕 `text` 永远保持教材规范用字，严禁泄漏 `/`, `//`, `[hang2]`, `[p:0.3]` 或同音替换字；`spoken` 统一使用 `/`、`//`、`///` 或 `[p:秒]` 控制停顿，并用 `字[pinyin]`（如 `弹[tan2]窗`、`行[hang2]`、`重[chong2]`、`为[wei2]`、`奇[ji1]数`）显式指定多音字，由 `Qwen3PolyphoneResolver` 自动判音并在内部 TTS 文本无痕映射，详见 [避坑与双检手册](./references/qa_and_pitfalls.md)。
   - 必须先过 `preflight_audit.py` 并实听修改块 `.wav` 后再渲染。
3. **录屏纯净度与教材双核对**：写文案前同时核对 Word 文档与真实录屏点击，绝不编造未执行的操作；严禁剪入桌面、Word、录屏浮窗、UAC 黑屏、报错页、个人邮箱手机号或「点下载后又点取消」画面。
4. **标注坐标防偏移与防孤立**：面板拖拽/下拉展开/弹窗切换后，必须将 `src_t0` 设在画面彻底稳定之后；同组 `box`+`check`+`callout` 必须共用 `"group"`，渲染日志出现非预期 `[ROI-KILLED]` 须及时排查修复；换 PPT 页必清空重测旧坐标。
5. **Windows PowerShell 5.1 & 强制双智体验收**：PowerShell 禁用 `&&`/`||`（改用 `;` + `$LASTEXITCODE`）；OpenCV 读写中文路径一律用 `np.fromfile` / `imencode(...).tofile(...)`；交付前必经独立 Visual QA + Audio QA **100% PASS**。
