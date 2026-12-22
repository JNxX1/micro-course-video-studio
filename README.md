# Micro-Course Video Studio · 全自动白板微课视频生产流水线

> 用 **PPT + Word 任务文档 + 8~10 秒人声样本**（以及按需 2 分钟静音操作录屏），全自动生成 **1080p 30fps 讲师音色配音 + 白板手绘划重点 + 完整源码滚动精讲 + 真实终端实跑 + 46px 大字幕 + 自动隐私打码** 的专业教学微课视频。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![F5-TTS](https://img.shields.io/badge/Voice-F5--TTS%20Offline-orange.svg)](https://github.com/SWivid/F5-TTS)

---

## 效果展示（均由本仓库引擎 1080p 实渲染）

### 1. 完整源码自动滚动精讲 + 聚光灯 + 白板说明标签 + 46px 大字幕
![完整源码自动滚动精讲](./docs/images/demo_code_scroll.jpg)

### 2. PyCharm 项目目录树分屏 + 实时终端动画 + `d.textlength()` 零偏移划重点
![目录树分屏与零偏移划重点](./docs/images/demo_terminal_tree.jpg)

### 3. `lemo-opuscar` 风格手绘白板原理动画 + 浮动白板笔尖
![白板手绘原理动画](./docs/images/demo_git_whiteboard.jpg)

---

## 核心特性

- **8–10 秒零样本本地语音克隆（完全离线）**：基于 `SWivid/F5-TTS (F5TTS_v1_Base)` + `Vocos`，支持 `spoken` / `text` 字幕口播分离（如 `-n` 自动读作“杠 n”，彻底消除英文绕口与冗余口头禅），一次降噪缓存后可跨课程永久复用。
- **`lemo-opuscar` 白板讲解视觉引擎**：干擦白板柔和光泽、手绘红/蓝/绿/橙/紫画笔框/圆/下划线/箭头、动态浮动笔尖、荧光笔叠加、步骤胶囊、46px 磨砂底栏大字幕及 `-18dB` 离线白板笔音效。
- **两条全自动产线，覆盖全部教学场景（统一 1080p CRF 14 高清标准）**：
  - **零录屏产线（`compose_auto.py`）**：适合命令行、Git、Python 编程类课程——直接读取磁盘完整 `.py` 源码平滑自动滚动（CJK 标点与数字零乱码）、PyCharm 风格动画终端 + 左侧项目目录树分屏 + `d.textlength()` 精确进位宽自动测框（`match_highlights` ±0px 零偏移）。
  - **静音录屏产线（`compose_v2.py`）**：适合需扫码/登录的桌面或网页软件（如 DeepSeek、豆包、腾讯 ima）——支持多段录屏无缝拼接、`INTER_LANCZOS4` 轻锐化缩放、自动剔除切屏片段、固定 `1.0x` 原速演示、`at_src_t` 精准口播对齐、**ROI 场景变化自动消隐守护**以及 `privacy_blurs` 自动隐私打码。
- **原生附带 AI Agent Skill 与双智能体 QA 门禁**：内置 [`skill/SKILL.md`](./skill/SKILL.md) 及实战避坑手册 [`skill/references/qa_and_pitfalls.md`](./skill/references/qa_and_pitfalls.md)（含 F5-TTS 多音字/轻声吞音速查与 Visual + Audio 双智能体复查流程），可一键导入 Antigravity 等 AI 智能体全自动驱动。

---

## 整体流水线架构

```mermaid
flowchart LR
    A["极简输入<br/>PPTX + Word + 9秒干声<br/>(+按需静音录屏)"] --> B["export_ppt.py<br/>导出 1080p 课件底图"]
    A --> C["voice_cloner.py<br/>F5-TTS 本地克隆配音<br/>+ spoken/text 分离"]
    B --> D{"课程类型分流"}
    C --> D
    D -->|"命令行 / 代码课<br/>(0 录屏)"| E["compose_auto.py<br/>完整源码滚动 + 终端动画<br/>+ match_highlights 零偏移"]
    D -->|"登录类软件课<br/>(静音录屏)"| F["compose_v2.py<br/>1.0x原速 + ROI防错位<br/>+ privacy_blurs 隐私打码"]
    E --> G["1080p 30fps 精修微课 MP4<br/>+ 关键帧视觉验收"]
    F --> G
```

---

## 你只需要准备什么？（极简素材清单）

| 序号 | 素材 | 要求 | 说明 |
| :---: | :--- | :--- | :--- |
| 1 | **PPT 课件** | `.pptx` | 用于自动导出 1920×1080 底图与知识小结 |
| 2 | **任务文档** | `.docx` / `.md` | 课程步骤、代码文件或测试提示词原文 |
| 3 | **讲师干声** | **8–10 秒** `.wav` | 清晰无伴奏人声，一次缓存永久复用 |
| 4 | **实操素材** | 二选一 | **代码/终端课**：无需录屏；**登录类软件课**：录 2–3 分钟静音无字幕 1080p/2K 操作录屏（允许切屏看文档） |

---

## 三步快速上手

### 第一步：安装环境与离线语音模型
建议使用 Python 3.10 + NVIDIA GPU（支持 CUDA）：

```bash
conda create -n mcvs python=3.10 -y
conda activate mcvs
# 安装带 CUDA 的 PyTorch（请按本机显卡驱动选择对应 CUDA 版本）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 一键从 ModelScope 高速下载 F5TTS_v1_Base + Vocos 离线模型到 ./models/
python scripts/setup_models.py --models-dir ./models
```

### 第二步：导出 PPT 并编写课程脚本 JSON
```bash
# 导出指定页码的 PPT 为 1920x1080 PNG（Windows 需安装 PowerPoint）
python scripts/export_ppt.py ./slides.pptx ./assets/ppt 1,2,3,4
```
参考 [`examples/example_code_course.json`](./examples/example_code_course.json)（零录屏代码/终端课）或 [`examples/example_screen_course.json`](./examples/example_screen_course.json)（静音录屏课）编写课程脚本 `my_course.json`。

### 第三步：一键配音与渲染 1080p 成片
```bash
# 1. 本地克隆配音（1.0x 自然说话语速，可按需调整 --speed）
python scripts/voice_cloner.py \
  --script ./my_course.json \
  --work-dir ./work_demo \
  --reuse-ref ./my_voice_9s.wav \
  --speed 1.0 --sent-pause 0.45 --sec-pause 0.75

# 2A. 零录屏代码/终端课合成
python scripts/compose_auto.py \
  --script ./my_course.json \
  --manifest ./work_demo/blocks_manifest.json \
  --out ./output_code_1080p.mp4 \
  --dump-frames ./verify_frames

# 2B. 静音录屏课合成（支持多视频拼接 + ROI 防滞留 + 隐私打码）
python scripts/compose_v2.py \
  --script ./my_course.json \
  --manifest ./work_demo/blocks_manifest.json \
  --out ./output_screen_1080p.mp4 \
  --dump-frames ./verify_frames
```

---

## 作为 AI Agent Skill 一键集成

将本仓库的 `skill/SKILL.md`、`skill/references/` 与 `scripts/` 目录一起复制到你的全局或项目 Skill 目录：
- **全局目录**：`~/.gemini/config/skills/micro-course-video-studio/`
- **项目目录**：`<your-workspace>/.agents/skills/micro-course-video-studio/`

随后只需把 PPT、Word 和人声样本放进工作区，直接对 AI Agent 说：
> “请使用 `micro-course-video-studio` 技能，把这节微课全自动制作成 1080p 白板讲解视频。”

---

## 仓库目录结构

```text
micro-course-video-studio/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── setup_models.py          # 一键从 ModelScope 下载离线 F5-TTS 与 Vocos
│   ├── export_ppt.py            # PPTX -> 1080p PNG 导出器
│   ├── inspect_video.py         # 4x4 切屏全景图 / 100px 坐标网格 / 成片抽帧验收工具
│   ├── voice_cloner.py          # 本地 F5-TTS 零样本语音克隆与时间轴对齐
│   ├── whiteboard_fx.py         # 白板手绘动画、笔尖、荧光笔、46px 字幕与音效引擎
│   ├── code_renderer.py         # 完整源码自动滚动 + CJK 安全词法高亮
│   ├── terminal_renderer.py     # 动画终端 + PyCharm 目录树分屏 + textbbox 零偏移划重点
│   ├── git_diagram_renderer.py  # 白板手绘 Git 四区原理动画
│   ├── compose_auto.py          # 纯代码/终端类微课合成器
│   └── compose_v2.py            # 静音录屏类微课合成器（多源视频 + ROI 守护 + 隐私打码）
├── examples/
│   ├── example_code_course.json
│   └── example_screen_course.json
└── skill/
    └── SKILL.md                 # 可直接导入 Antigravity 的 Agent Skill 说明书
```

---

## 致谢与参考

- 语音克隆引擎：[SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) & [charactr/vocos](https://github.com/gemelo-ai/vocos)
- 白板手绘讲解视觉灵感：[lemomo-ai/lemo-opuscar](https://github.com/lemomo-ai/lemo-opuscar)

## License

本项目采用 [MIT License](./LICENSE) 开源。使用者需自行确保所克隆人声获得讲师本人授权，并遵守课件素材版权规范。
