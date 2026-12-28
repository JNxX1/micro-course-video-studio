# Micro-Course Video Studio · 全自动精品白板微课生产流水线

> 用 **PPT + Word 任务文档 + 8~10 秒人声样本**（以及按需 2 分钟静音操作录屏），全自动生成 **1080p 30fps CRF 14 讲师音色配音 + 缓慢聚光与点击波纹 + 白板手绘划重点 + 清爽白板手绘结尾 + 完整源码滚动 + 真实终端实跑 + 关键词高亮大字幕 + 自动隐私打码** 的精品教学微课视频。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Qwen3-TTS](https://img.shields.io/badge/Voice-Qwen3--TTS%200.6B%20Offline-orange.svg)](https://github.com/QwenLM/Qwen3-TTS)

---

## 效果展示（均由本仓库引擎 1080p 实渲染）

### 1. 完整源码自动滚动精讲 + 聚光灯 + 白板说明标签 + 46px 大字幕
![完整源码自动滚动精讲](./docs/images/demo_code_scroll.jpg)

### 2. PyCharm 项目目录树分屏 + 实时终端动画 + `d.textlength()` 零偏移划重点
![目录树分屏与零偏移划重点](./docs/images/demo_terminal_tree.jpg)

### 3. `lemo-opuscar` 风格手绘白板原理动画 + 浮动白板笔尖
![白板手绘原理动画](./docs/images/demo_git_whiteboard.jpg)

### 4. 清爽白板手绘风结尾总结（随口播 1:1 逐步绘出 + 悬浮笔尖 + 高亮关键词字幕）
![清爽白板手绘风结尾总结](./docs/images/demo_outro_whiteboard.jpg)

### 5. 宽屏暗夜圆角算法原理动画：KNN 矢量决策边界 + 放大版无斜纹动效重点提示卡
![KNN 矢量决策边界与动效重点提示](./docs/images/demo_knn_anim.jpg)

### 6. 宽屏暗夜圆角算法原理动画：线性回归最小二乘误差面积 + 梯度下降损失谷底寻优
![线性回归梯度下降动态拟合](./docs/images/demo_lr_anim.jpg)

---

## 核心特性

- **本地高保真声音克隆 + 两阶段多音字自动判音映射 + 录棚级黑背景降噪（`voice_cloner.py`）**：
  - 默认搭载 **`Qwen3-TTS-12Hz-0.6B-Base`**（仅 `2.34 GB`、99.5% 音色还原度、真人级自然呼吸停顿，复用 `create_voice_clone_prompt` 单次声纹编码与 `<work_dir>/line_cache/<sha256>.wav` 单句哈希缓存）；
  - **两阶段多音字自动判音映射（`Qwen3PolyphoneResolver`）**：阶段 1 优先读取显式 `字[pinyin]` 并结合 80+ 计算机/机器学习高频多音词库自动语境判音（`五行/去重/弹出/作为/调节/调用/奇数` 等，零误伤 `运行/权重/为了`）；阶段 2 仅在送入 TTS 的内部文本无痕映射为同声调单音汉字（如 `行→航`、`重→崇`、`弹→谈`、`奇→基`），**画面字幕 `text` 与 `.srt` 100% 保持原字不泄漏**；
  - **录棚级黑背景降噪防割裂（`denoise_studio_floor`）**：内置 `115 Hz` 低切 + 自适应 STFT 维纳底噪抑制 + `35ms` 余弦淡入淡出，彻底消除“一说话带微弱房间底噪、句间停顿骤断”的噪声门呼吸感。
- **宽屏暗夜圆角算法原理动画引擎（`kind: "anim_html"` · `anim_renderer.py` + `anim_kit.js`）**：
  - 零 Node.js / Manim / LaTeX 重依赖，纯 Python + Windows 原生 Chrome/Edge CDP 确定性帧锁渲染，内置 3 秒 `--stills` 渲染前视觉自检；
  - 统一招牌视觉标准：极简白板大背景 + `1480×824` 暗夜圆角展示窗 + 1:1 全宽舞台 + 矢量 Marching Squares 平滑边界 + 放大版无斜纹动效重点卡片（入场弹性滑入+光波扩散+双音提示音，出场柔和滑出）+ `0.30s` 叠化衔接白板手绘速记结尾。
- **渲染前一键体检工具（`preflight_audit.py`）**：在耗费 GPU 配音/渲染前自动拦截 5 类高频缺陷——`pypinyin` 中文多音字（如 `弹窗`/`行`/`重`/`为`）、短英文词与 CLI 符号陷阱、字幕防泄露同音字、`bdur/sdur` 同步偏移以及源视频真实 ROI 帧差稳定性预演。
- **精品微课白板视觉 & 纯净教学声场引擎（`whiteboard_fx.py`）**：
  - 缓慢柔和聚光（`spotlight`，0.5s 缓入缓出呼吸感压暗，紧贴弹窗节奏、无放大镜遮挡）；
  - 点击光环波纹（`ripple` + `-20dB` 极轻鼠标点击声）、0.3s 柔和块间叠化转场（+ 极轻转场微风声）；
  - 顶部 7px 分段式章节进度条、防遮挡磨砂玻璃胶囊（`step_pill.pos: "tl"|"tr"`）；
  - 46px 磨砂玻璃关键词高亮字幕（青/金色语义着色 + 0.12s 微淡入淡出）；
  - **清爽白板手绘风结尾（`kind: "outro_sketch"`）**：随结尾口播 1:1 逐步手绘画出核心步骤、荧光笔、绿色对勾与下节预告；
  - 保持无 BGM 纯净专业教学声场，仅辅以轻柔画笔/弹出/点击/微风音效。
- **两条全自动产线，覆盖全部教学场景（统一 1080p CRF 14 高清标准）**：
  - **零录屏产线（`compose_auto.py`）**：适合命令行、Git、Python 编程类课程——直接读取磁盘完整 `.py` 源码平滑自动滚动（CJK 标点与数字零乱码）、PyCharm 风格动画终端 + 左侧项目目录树分屏 + `d.textlength()` ±0px 自动测框。
  - **静音录屏产线（`compose_v2.py`）**：适合桌面软件、IDE 或网页平台——支持多段录屏无缝拼接、**真 `1.0x` 音画锁步**（彻底消除 `at_src_t` 漂移）、`INTER_LANCZOS4` 轻锐化缩放、ROI 场景变化自动消隐 + `[ROI-KILLED]` 日志告警以及 `privacy_blurs` 自动隐私打码。
- **原生附带 AI Agent Skill 与双智能体 QA 门禁**：内置 [`skill/SKILL.md`](./skill/SKILL.md) 及实战避坑手册 [`skill/references/qa_and_pitfalls.md`](./skill/references/qa_and_pitfalls.md)（沉淀 10 集实战排障经验与 Visual + Audio 双智能体复查模板），可一键导入 Antigravity 等 AI 智能体全自动驱动。

---

## 整体流水线架构

```mermaid
flowchart LR
    A["极简输入<br/>PPTX + Word + 9秒干声<br/>(+按需静音录屏)"] --> B["export_ppt.py / inspect_video.py<br/>导出课件 & 排查录屏实测坐标"]
    B --> P["preflight_audit.py<br/>多音字 / 英文陷阱 / 同步 / ROI 一键体检"]
    P --> C["voice_cloner.py<br/>Qwen3-TTS 本地克隆 + 两阶段多音字判音<br/>+ 维纳黑背景降噪 + 单句缓存"]
    C --> D{"课程类型分流"}
    D -->|"命令行 / 代码课<br/>(0 录屏)"| E["compose_auto.py<br/>完整源码滚动 + 终端动画<br/>+ match_highlights 零偏移"]
    D -->|"软件 / IDE 实操课<br/>(静音录屏)"| F["compose_v2.py<br/>真1.0x锁步 + 缓动聚光 + 波纹<br/>+ 叠化转场 + 白板手绘结尾"]
    E --> G["1080p 30fps CRF 14 精品微课<br/>+ Visual & Audio 双智体 100% PASS"]
    F --> G
```

---

## 你只需要准备什么？（极简素材清单）

| 序号 | 素材 | 要求 | 说明 |
| :---: | :--- | :--- | :--- |
| 1 | **PPT 课件** | `.pptx` | 用于自动导出 1920×1080 章封面与知识点底图 |
| 2 | **任务文档** | `.docx` / `.md` | 课程步骤、代码文件或测试提示词原文 |
| 3 | **讲师干声** | **8–10 秒** `.wav` | 清晰无伴奏人声，一次缓存永久复用 |
| 4 | **实操素材** | 二选一 | **代码/终端课**：无需录屏；**软件/IDE 实操课**：录 2–3 分钟静音无字幕 1080p/2K 操作录屏 |

---

## 四步快速上手

### 第一步：安装环境与离线语音模型
建议使用 Python 3.10 + NVIDIA GPU（支持 CUDA）：

```bash
conda create -n mcvs python=3.10 -y
conda activate mcvs
# 安装带 CUDA 的 PyTorch（请按本机显卡驱动选择对应 CUDA 版本）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 安装 Qwen3-TTS 推理包并下载 Qwen3-TTS-12Hz-0.6B-Base（仅 2.34 GB）到本地目录
pip install qwen-tts
# 设置离线模型路径环境变量（例：D:\mcvs_tts_models\Qwen3-TTS-12Hz-0.6B-Base）
export MCVS_QWEN3_MODEL_DIR="./models/Qwen3-TTS-12Hz-0.6B-Base"
```

### 第二步：导出 PPT、分析录屏并编写课程脚本 JSON
```bash
# 导出指定页码的 PPT 为 1920x1080 PNG（Windows 需安装 PowerPoint）
python scripts/export_ppt.py ./slides.pptx ./assets/ppt 1,2,3,4
```
参考 [`examples/example_code_course.json`](./examples/example_code_course.json) 或 [`examples/example_screen_course.json`](./examples/example_screen_course.json) 编写课程脚本 `my_course.json`。

### 第三步：渲染前一键体检 + 本地缓存配音
```bash
# 1. 渲染前一键体检（拦截多音字、短英文误读、字幕泄露与 ROI 漂移）
python scripts/preflight_audit.py --script ./my_course.json

# 2. 本地克隆配音（默认 Qwen3-TTS + 两阶段多音字自动判音 + 维纳黑背景降噪 + 单句缓存）
python scripts/voice_cloner.py \
  --engine qwen3 \
  --script ./my_course.json \
  --work-dir ./work_demo \
  --reuse-ref ./my_voice_9s.wav

# 3. 核对音画同步
python scripts/preflight_audit.py --script ./my_course.json --manifest ./work_demo/blocks_manifest.json --no-roi
```

### 第四步：一键渲染 1080p CRF 14 精品成片
```bash
# A. 零录屏代码/终端课合成
python scripts/compose_auto.py \
  --script ./my_course.json \
  --manifest ./work_demo/blocks_manifest.json \
  --out ./output_code_1080p.mp4 \
  --dump-frames ./verify_frames

# B. 静音录屏精品课合成（真 1.0x 锁步 + 聚光 + 波纹 + 转场 + 白板手绘结尾）
python scripts/compose_v2.py \
  --script ./my_course.json \
  --manifest ./work_demo/blocks_manifest.json \
  --out ./output_screen_1080p.mp4 \
  --dump-frames ./verify_frames
```

---

## 作为 AI Agent Skill 一键集成

将本仓库的 `skill/SKILL.md`、`skill/references/`、`scripts/` 与 `examples/` 目录一起复制到你的全局或项目 Skill 目录：
- **全局目录**：`~/.gemini/config/skills/micro-course-video-studio/`
- **项目目录**：`<your-workspace>/.agents/skills/micro-course-video-studio/`

随后只需把 PPT、Word 和人声样本放进工作区，直接对 AI Agent 说：
> “请使用 `micro-course-video-studio` 技能，把这节微课全自动制作成 1080p 精品白板讲解视频。”

---

## 仓库目录结构

```text
micro-course-video-studio/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/images/
│   ├── demo_code_scroll.jpg
│   ├── demo_terminal_tree.jpg
│   ├── demo_git_whiteboard.jpg
│   └── demo_outro_whiteboard.jpg
├── scripts/
│   ├── setup_models.py          # 可选：离线模型目录初始化辅助脚本
│   ├── export_ppt.py            # PPTX -> 1080p PNG 导出器
│   ├── inspect_video.py         # 4x4 切屏全景图 / 100px 坐标网格 / 成片抽帧验收工具
│   ├── preflight_audit.py       # 渲染前一键体检（多音字/英文陷阱/字幕泄露/同步/ROI）
│   ├── voice_cloner.py          # 本地 Qwen3-TTS 零样本声音克隆 + 两阶段多音字判音 + 维纳黑背景降噪 + 单句缓存
│   ├── whiteboard_fx.py         # 白板手绘、缓动聚光、点击波纹、进度条、高亮字幕与白板结尾引擎
│   ├── code_renderer.py         # 完整源码自动滚动 + CJK 安全词法高亮
│   ├── terminal_renderer.py     # 动画终端 + PyCharm 目录树分屏 + d.textlength 零偏移划重点
│   ├── git_diagram_renderer.py  # 白板手绘 Git 四区原理动画
│   ├── compose_auto.py          # 纯代码/终端类微课合成器
│   └── compose_v2.py            # 静音录屏精品合成器（真 1.0x 锁步 + 叠化转场 + ROI 告警 + 隐私打码）
├── examples/
│   ├── example_code_course.json
│   └── example_screen_course.json
└── skill/
    ├── SKILL.md                 # 可直接导入 Antigravity 的 Agent Skill 说明书
    └── references/
        └── qa_and_pitfalls.md   # Qwen3-TTS 多音字/英文防错表、录屏审核清单与双智能体 QA 模板
```

---

## 致谢与参考

- 语音克隆引擎：[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)（`Qwen3-TTS-12Hz-0.6B-Base`）
- 白板手绘讲解视觉灵感：[lemomo-ai/lemo-opuscar](https://github.com/lemomo-ai/lemo-opuscar)

## License

本项目采用 [MIT License](./LICENSE) 开源。使用者需自行确保所克隆人声获得讲师本人授权，并遵守课件素材版权规范。
