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

### Step 4：本地克隆配音（1.0x 正常自然语速）
```bash
python ./scripts/voice_cloner.py \
  --script <course.json> \
  --work-dir <work_dir> \
  --reuse-ref <clean_9s_voice.wav> \
  --speed 1.0 --sent-pause 0.45 --sec-pause 0.75
```
（默认 `1.0` 贴近日常自然说话语速；如需偏稳重或加快节奏，可按需微调 `--speed`。）
输出 `<work_dir>/blocks_manifest.json`、`<work_dir>/narration_v2_48k.wav` 和 `<work_dir>/subtitles_v2.srt`。

### Step 5：渲染 1080p 30fps 成片并抽帧验收
- **零录屏代码/终端课**：
  ```bash
  python ./scripts/compose_auto.py \
    --script <course.json> --manifest <work_dir>/blocks_manifest.json \
    --out <output_1080p.mp4> --dump-frames <verify_dir>
  ```
- **静音录屏课**（支持多段 `source_video`、ROI 滚动自动消隐、`privacy_blurs`）：
  ```bash
  python ./scripts/compose_v2.py \
    --script <course.json> --manifest <work_dir>/blocks_manifest.json \
    --out <output_1080p.mp4> --dump-frames <verify_dir>
  ```
- **自定义抽帧复查**：
  ```bash
  python ./scripts/inspect_video.py --mode verify --video <output_1080p.mp4> --out <verify_dir> --times 15,65,140
  ```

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
4. **`kind: "terminal"`**（`compose_auto.py`）：`window_title`, 可选 `font_size`(默认24) / `line_h`(默认42), `terminal_events`: `[{"r":0.02, "type":"cmd"|"output", "prompt":"> ", "text":"...", "type_dur":1.2, "color":"cyan"}]`, `match_highlights`: `[{"r0":0.4, "r1":0.99, "match":"目标子串", "color":"red", "note":"..."}]`（基于 `textbbox` 自动测框 ±0px），可选 `project_tree`（左侧 PyCharm 目录树分屏）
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

## 4. 不可违背的质量铁律与视觉验收门禁
1. **固定 1.0x 镜头 + 46px 加粗大字幕**：禁止平移放大裁切；录屏必须 1.0x 原速。
2. **口播分离（`text` vs `spoken`）**：CLI 参数 `-n` 读 `杠 n`、`--global` 读 `双杠 global`；英文转自然中文读法；口播文案自然顺畅、无语病，避免高频口癖与无意义填充词堆砌。
3. **禁止编造与禁止删减**：代码必须读原文件完整滚动；终端输出必须来自本机真实运行；终端划重点必须用 `match_highlights`，严禁手猜坐标。
4. **Windows 兼容**：OpenCV 读写中文路径必须用 `np.fromfile` + `cv2.imdecode` / `cv2.imencode(...).tofile(...)`；PowerShell 5.1 禁止 `&&` / `||`。
5. **强制视觉验收门禁**：渲染前对新排版画面做 2 秒单帧预渲染确认无遮挡/无乱码；成片完成后必须抽取关键帧，**用你的图像查看能力逐帧肉眼核验**（框选精准、中文标点/数字零丢失、隐私区已打码、零切屏残留），全部通过才可交付。
