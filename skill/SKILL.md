---
name: micro-course-video-studio
description: >-
  End-to-end automated 1080p whiteboard-explainer micro-course video production pipeline.
  Use when the user asks to create, polish, dub, or automate teaching/micro-course videos
  from PPTX slides, Word task docs, Python code/terminal runs, or silent screen recordings
  using local F5-TTS voice cloning and hand-drawn whiteboard annotations.
---

# Micro-Course Video Studio · 全自动白板微课生产流水线

本 Skill 为**跨 AI 通用、自包含便携版**（内置完整脚本于 `./scripts/`），任何支持终端与图像查看的 AI Agent 在 Windows 10/11 + NVIDIA GPU 环境下均可零猜测复现。

## 0. 入口自动分流逻辑（拿到用户请求先按此判定）
不要靠扫描文件夹里有哪些后缀去盲猜课程类型，直接看**用户本次提供了什么素材**：
1. **用户提供了原始录屏视频**（无论录的是网页、桌面软件还是 IDE 写代码，单段或多段均可）：
   - **默认以录屏为主线全自动精修（`compose_v2.py`）**：先立即调用 `inspect_video.py --mode grid` 看清录屏内容 → 自动识别并剔除全部切屏/看文档/无效停顿 → 对照 PPT/Word 补齐开场、过渡与小结 → 用 `--mode ruler` 实测白板划重点与隐私打码坐标 → 自动克隆配音并渲染。
   - **人声兜底**：优先复用已有降噪干声 `ref_voice_clean.wav`；若无缓存但录屏自带清晰原声，可从中截取 8–10 秒降噪作为参考音色；仅在完全无参考音色时向用户索要 8–10 秒干声。
2. **用户未提供录屏**（只提供了 PPT / Word / 代码或数据文件）：
   - 阅读任务文档判断能否在本机直接跑通：
     - **纯命令行 / Python / Git 类** → 本机建隔离 Conda 环境真跑代码、采集真实输出与目录树，走 `compose_auto.py` **零录屏全自动出片**。
     - **需扫码 / 网页登录的外部软件或平台** → 直接为用户输出一份「2 分钟静音无字幕录屏清单 + 严格对齐 PPT/Word 原文的复制提示词」，待用户录完后再按分支 1 全自动剪辑配音。

## 1. 环境与输入检查（启动前必做）
1. **核对核心输入**：
   - **PPT 课件（`.pptx`）**：确定本节对应的起止页码（导入页、步骤页、总结页）。
   - **任务文档（`.docx` / `.md`）**：严格对齐文档的测试题、提示词原文、代码文件与预期输出，**不得擅自改写教材原句**。
   - **8–10 秒人声干声（`.wav`）** + 对应准确逐字稿（用于 `ref_clip.text`）。
2. **首次部署离线语音模型**：
   ```bash
   python ./scripts/setup_models.py --models-dir ./models
   ```
   （`voice_cloner.py` 自动从 `./models` 或环境变量 `MCVS_MODELS_DIR` 读取 `f5tts/` 与 `vocos/`。）

---

## 2. 标准 5 步执行命令清单

### Step 1：导出 PPT 为 1920×1080 PNG
```bash
python ./scripts/export_ppt.py <slides.pptx> <out_ppt_dir> 1,2,3,4
```

### Step 2：分析录屏（仅录屏课需要）
1. 生成 4×4 时间戳全景图，用图像查看工具找出所有纯净操作区间、剔除全部切屏/看文档片段：
   ```bash
   python ./scripts/inspect_video.py --mode grid --video <raw.mp4> --out <scan_dir> --step 5
   ```
2. 抽取关键时刻带 100px 坐标网格的 1920×1080 参考图，读取白板框选与隐私打码精确坐标：
   ```bash
   python ./scripts/inspect_video.py --mode ruler --video <raw.mp4> --out <coord_dir> --times 25,60,120
   ```

### Step 3：编写课程脚本 JSON（严格遵循下方 Schema）
- 参考示例：`../examples/example_code_course.json`（代码/终端课）与 `../examples/example_screen_course.json`（录屏课）。

### Step 4：本地克隆配音（1.0x 正常自然语速 + 合成前/后语音门禁）
1. **合成前扫描 `spoken`**：全局排查中文多音字（`行→航`、`重→崇`、`为→成为`）、轻声易吞音长词（改用非轻声同音字）与 >45 字大数字长句（拆短句），字幕 `text` 保持规范原字；详见 [避坑与双检手册](./references/qa_and_pitfalls.md)。
2. **执行克隆配音**：
```bash
python ./scripts/voice_cloner.py \
  --script <course.json> \
  --work-dir <work_dir> \
  --reuse-ref <clean_9s_voice.wav> \
  --speed 1.0 --sent-pause 0.45 --sec-pause 0.75
```
（默认 `1.0` 贴近日常自然说话语速；如需偏稳重或加快节奏，可按需微调 `--speed`；严禁同时启动两个 GPU F5-TTS 进程。）
输出 `<work_dir>/blocks_manifest.json`、`<work_dir>/narration_v2_48k.wav` 和 `<work_dir>/subtitles_v2.srt`。
3. **渲染前先听审 `.wav`**：对新增/修改块的 `<work_dir>/blocks/<block_id>.wav` 直接调用音频读取工具实听，确认零吞音、零重字口吃、多音字与停顿准确后再进入 Step 5 渲染。

### Step 5：渲染 1080p 30fps 高清成片（CRF 14）并执行多智能体双复查
- **零录屏代码/终端课**（内置 `libx264 -preset medium -crf 14 -movflags +faststart` 与 `d.textlength` ±0px 精准测框）：
  ```bash
  python ./scripts/compose_auto.py \
    --script <course.json> --manifest <work_dir>/blocks_manifest.json \
    --out <output_1080p.mp4> --dump-frames <verify_dir>
  ```
- **静音录屏课**（内置 CRF 14 + `INTER_LANCZOS4` 轻锐化、多段 `source_video`、ROI 滚动自动消隐、`privacy_blurs`）：
  ```bash
  python ./scripts/compose_v2.py \
    --script <course.json> --manifest <work_dir>/blocks_manifest.json \
    --out <output_1080p.mp4> --dump-frames <verify_dir>
  ```
- **自定义抽帧复查**：
  ```bash
  python ./scripts/inspect_video.py --mode verify --video <output_1080p.mp4> --out <verify_dir> --times 15,65,140
  ```
- **强制多智能体音画双复查（交付前必做）**：从最终 `.mp4` 直接抽取关键帧 `.png` 与重点音轨 `.wav`，并行派发独立的 **Visual QA（视觉复查）** 与 **Audio QA（实听+ASR复查）** 智能体分别出具 PASS/FAIL 表，全部 **100% PASS** 方可交付。

---

## 3. 脚本 JSON 速查表（Schema Cheatsheet）

### 顶层字段
- `fps`: `30` | `width`: `1920` | `height`: `1080` | `subtitle_font_size`: `46`
- `ppt_dir`: PPT PNG 目录路径
- `ref_clip`: `{"text": "8-10秒参考干声的准确逐字稿"}`
- `source_video`（仅 `compose_v2.py`）：默认源录屏路径（单个 `video` block 也可用 `"source_video"` 覆盖实现多视频无缝拼接）
- `privacy_blurs`（可选，仅 `compose_v2.py`）：`[[x0, y0, x1, y1], ...]`（1920×1080 像素坐标，对手机号、账号、姓名、头像自动高斯模糊）

### Block 类型（`blocks[]`）
1. **`kind: "ppt"`**：`slide` (`"slide_01.png"`), `step_pill`, `lines`, `annotations`
2. **`kind: "video"`**（`compose_v2.py`）：`src_start`, `src_end`（源视频秒数，自动 1.0x 原速对齐），可选 `source_video` 覆盖；每条 `lines[]` 支持 `"at_src_t"` 精确锚定口播时机；`annotations[]` 支持 `"src_t0"` / `"src_t1"` 与 `"group"`（触发 ROI 场景变化自动消隐）
3. **`kind: "code"`**（`compose_auto.py`）：`filename`, `code_file`（直接读取磁盘完整 `.py`，严禁删减函数；或 `code_lines`）, `start_lineno`, `end_lineno`, `highlights`: `[{"r0":0.0, "r1":0.5, "lines":[10,25], "color":"blue", "note":"..."}]`
4. **`kind: "terminal"`**（`compose_auto.py`）：`window_title`, 可选 `font_size`(默认24) / `line_h`(默认42), `terminal_events`: `[{"r":0.02, "type":"cmd"|"output", "prompt":"> ", "text":"...", "type_dur":1.2, "color":"cyan"}]`, `match_highlights`: `[{"r0":0.4, "r1":0.99, "match":"目标子串", "color":"red", "note":"..."}]`（基于 `d.textlength` 精确进位宽自动测框 ±0px），可选 `project_tree`（左侧 PyCharm 目录树分屏）
5. **`kind: "git_diagram"`**（`compose_auto.py`）：白板手绘 Git 四区流转动画

### 通用枚举值
- **合法颜色名（`color`）**：`red` | `blue` | `green` | `orange` | `purple` | `yellow_hl`（荧光笔专用）
- **合法标注类型（`annotations[].type`）**：
  - `box` / `circle` / `highlighter`：`coords: [x0, y0, x1, y1]`
  - `underline`：`coords: [x0, y, x1]`
  - `arrow`：`coords: [x0, y0, x1, y1]`
  - `check`：`coords: [cx, cy]`
  - `callout`：`text`, `x`, `y`, `anchor`（合法值：`tl` | `tr` | `bl` | `br` | `bc` | `center`）
- **相对进度 vs 源视频时间**：PPT/代码/终端块用 `r0`/`r1`（`0.0..1.0`）；录屏块优先用 `src_t0`/`src_t1`（源视频秒数）

---

## 4. 不可违背的质量铁律与双智能体验收门禁
1. **固定 1.0x 镜头 + 1080p CRF 14 高清 + 46px 加粗大字幕**：禁止平移放大裁切；录屏必须 1.0x 原速并逐句用 `at_src_t` 锚定声画同步。
2. **口播分离与 F5-TTS 防错铁律（`text` vs `spoken`）**：
   - CLI 参数 `-n` 读 `杠 n`（非 `减 n`）、`--global` 读 `双杠 global`；英文转自然中文读法。
   - **多音字全局扫描**：表行列的 `行`（`行首`/`这一行`/`逐行`）在 `spoken` 中写 `航`；表重复的 `重`（`去重`/`重叠`/`重复`）写 `崇`；`跃升为` 写 `跃升成为`；字幕 `text` 保持规范原字。
   - **轻声吞音防呆**：`工夫`/`功夫` 在长词组中轻声 `夫` 易被吞音，须改为非轻声同音字（如 `工敷`/`公夫`），且**必须先单独合成试听 `.wav` 确认后再整片重渲**。
   - **防口吃与词内断句**：单条 `spoken` 控制在 25–40 字（大数字单独拆短句防 `三千千` 类口吃），长名词短语用逗号/短词明确边界（如 `优化版提示词`、`少样本示例，与防幻觉规则`）。
3. **禁止编造、禁止删减、换页清旧框**：代码必须读原文件完整滚动；终端输出必须来自本机真实运行；终端划重点必须用 `match_highlights` 严禁手猜坐标；**替换新 PPT 页时必须先看图并重写/清空旧 `annotations`**。
4. **Windows 与 GPU 兼容**：OpenCV 读写中文路径必须用 `np.fromfile` + `cv2.imdecode` / `cv2.imencode(...).tofile(...)`；PowerShell 5.1 禁用 `&&`/`||`（用 `;` + `$LASTEXITCODE`），复杂 Python 逻辑写 `.py` 文件执行避免吞引号；严禁并发跑两个 GPU F5-TTS 进程或随意升级 Conda 环境包。
5. **强制音画双智能体验收门禁（禁止“改完即宣称通过”）**：
   - 交付前必须从最终 `.mp4` 抽帧与抽音轨，并行调用独立的 **Visual QA**（查框选/字幕/打码/零切屏）与 **Audio QA**（实听 `.wav` 查发音/吞音/口吃/停顿）双智能体核验，全部 **100% PASS** 才可交付。
   - 完整避坑对照表与双智能体复查 Prompt 模板见 [references/qa_and_pitfalls.md](./references/qa_and_pitfalls.md)。
