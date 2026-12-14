---
name: micro-course-video-studio
description: >-
  End-to-end automated 1080p whiteboard-explainer micro-course video production pipeline.
  Use when the user asks to create, polish, dub, or automate teaching/micro-course videos
  from PPTX slides, Word task docs, Python code/terminal runs, or silent screen recordings
  using local F5-TTS voice cloning and hand-drawn whiteboard annotations.
---

# 全自动白板微课视频生产流水线 (Micro-Course Video Studio)

本 Skill 为**自包含便携版**，所有核心引擎脚本已内置于 `./scripts/` 目录，换任何电脑或新项目目录均可直接复用。

## 1. 启动前极简素材检查
开始任何新微课前，先向用户确认以下 4 项输入：
1. **PPT 课件（`.pptx`）**：确定本节对应的起止页码（含导入页、步骤页、总结页）。
2. **教材任务文档（`.docx`）**：严格对齐文档里的测试题、提示词原文、代码文件与预期输出图，不擅自改写教材原句。
3. **8–10 秒人声参考（`.wav`）**：一段清晰无伴奏的讲师干声（一次降噪缓存后可跨课程永久复用；若尚未下载本地语音模型，先运行 `./scripts/setup_models.py --models-dir ./models`）。
4. **实操路径分流**：
   - **纯命令行 / Python 代码类**：零录屏。在**独立隔离 Conda 环境**中真实跑通全部代码（不破坏语音合成主环境的 `torch`），采集真实输出与真实目录树，使用 `./scripts/compose_auto.py`。
   - **需扫码 / 登录的桌面或网页软件类**：请用户提供 2–3 分钟**静音无字幕 1080p/2K 录屏**（允许切屏看文档），先抽 4×4 时间戳全景图精确剔除切屏片段，使用 `./scripts/compose_v2.py`。

## 2. 内置可复用工具链（`./scripts/`）
- [setup_models.py](./scripts/setup_models.py)：一键从 ModelScope 下载 `F5TTS_v1_Base` 与 `vocos` 到本地 `./models/`（国内高速不超时）。
- [export_ppt.py](./scripts/export_ppt.py)：调用 Windows PowerPoint COM 导出 1920×1080 高清 PPT PNG。
- [voice_cloner.py](./scripts/voice_cloner.py)：本地离线 `F5TTS_v1_Base` 零样本克隆配音（通过 `MCVS_MODELS_DIR` 环境变量或 `./models` 加载模型），支持 `spoken`/`text` 分离、`at_src_t` 精准对齐及 1.0x 原速自动补齐。
- [whiteboard_fx.py](./scripts/whiteboard_fx.py)：`lemo-opuscar` 风格干擦白板光泽、手绘红/蓝/绿/橙/紫画笔框/圆/下划线/箭头、浮动笔尖、荧光笔叠加、提示标签、46px 底栏字幕、-18dB 离线白板笔音效。
- [code_renderer.py](./scripts/code_renderer.py)：读取磁盘完整 `.py` 源码并平滑自动滚动（带滚动条、行段聚光灯、中文/全角标点 `ord(ch) > 127` 渲染与 CJK 兼容正则分词）。
- [terminal_renderer.py](./scripts/terminal_renderer.py)：PyCharm 风格动画终端 + 左侧项目目录树分屏（`project_tree`）+ `match_highlights`（基于 Pillow `textbbox()` 自动测算目标子串坐标，±0px 零偏移）。
- [git_diagram_renderer.py](./scripts/git_diagram_renderer.py)：白板手绘 Git 四区流转动画渲染器。
- [compose_auto.py](./scripts/compose_auto.py) / [compose_v2.py](./scripts/compose_v2.py)：1080p 30fps 成片合成器（支持多段 `source_video` 拼接、固定 1.0x 镜头、ROI 场景变化自动消隐守护、`privacy_blurs` 自动隐私打码）。

## 3. 生产级质量铁律（实战沉淀，严禁违反）
1. **镜头与字幕规格**：`1920×1080 @ 30fps`，**固定 1.0x 镜头**（禁止随意平移/放大裁切），底栏 **`46px` 加粗大字幕**（深色圆角磨砂底栏）。
2. **配音节奏与口语化**：
   - 参数锁定：`--speed 0.86 --sent-pause 0.55 --sec-pause 0.85`（沉稳清晰，杜绝英文绕口）。
   - 必须分离 `text`（字幕展示）与 `spoken`（口播读法）：命令行 `-n` 读 `杠 n`、`--global` 读 `双杠 global`、`-m` 读 `杠 m`；英文专有名词转自然中文读法；**杜绝冗余口头禅“一个”**。
3. **实操对齐与防滞留**：
   - 录屏演示保持 **1.0x 原速**，每句解说用 `at_src_t` 锚定画面动作。
   - 录屏白板框选前**必须先抽取带 100px 坐标网格的 1920×1080 参考图**读取精确坐标，并依赖 `compose_v2.py` 的 **ROI 场景变化守护**确保页面滚动或切页时框选自动收起、绝不滞留错位。
4. **完整代码与真实运行**：
   - 代码课严禁删减或概括函数，必须 `code_file` 原样读取完整源码滚动精讲。
   - 严禁伪造运行结果或耗时；所有输出数字、目录结构、检索结果必须来自本机真实执行。
5. **终端划重点规范**：一律使用 `match_highlights`（按目标字符串动态 `textbbox` 测框），禁止手猜终端像素坐标。
6. **隐私保护**：合成前检查录屏/截图中的真实姓名、手机号、账号、个人头像与微信列表，统一配置 `privacy_blurs` 柔和打码。
7. **Windows 路径与环境注意**：OpenCV 读写含中文路径必须用 `np.fromfile` + `cv2.imdecode` / `cv2.imencode(...).tofile(...)`；PowerShell 5.1 禁止使用 `&&` 或 `||`。

## 4. 强制视觉验收门禁（交付前必做）
1. 新排版画面（如目录树、代码页、终端页）在全片渲染前先做 **2 秒单帧预渲染** 并用 `read_file` 核验无遮挡、无乱码。
2. 成片渲染完成后，校验分辨率/帧率/时长（单集控制在 8 分钟内），并从最终 MP4 抽取全部关键帧（PPT 框选、源码特殊标点/数字、终端 `match_highlights`、录屏白板框选、隐私打码区），**逐帧用 `read_file` 视觉核验通过后**方可交付。
