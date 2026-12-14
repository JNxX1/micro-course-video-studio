"""
One-click offline model downloader for Micro-Course Video Studio.
Downloads SWivid/F5-TTS (F5TTS_v1_Base) and charactr/vocos-mel-24khz from ModelScope
into ./models/ (fast & reliable in China, no HuggingFace timeout).
"""

import argparse
import os
import subprocess


DOWNLOADS = [
    (
        "https://www.modelscope.cn/models/SWivid/F5-TTS/resolve/master/F5TTS_v1_Base/model_1250000.safetensors",
        os.path.join("f5tts", "model_1250000.safetensors"),
    ),
    (
        "https://www.modelscope.cn/models/SWivid/F5-TTS/resolve/master/F5TTS_v1_Base/vocab.txt",
        os.path.join("f5tts", "vocab.txt"),
    ),
    (
        "https://www.modelscope.cn/models/charactr/vocos-mel-24khz/resolve/master/config.yaml",
        os.path.join("vocos", "config.yaml"),
    ),
    (
        "https://www.modelscope.cn/models/charactr/vocos-mel-24khz/resolve/master/pytorch_model.bin",
        os.path.join("vocos", "pytorch_model.bin"),
    ),
]


def main():
    parser = argparse.ArgumentParser(description="Download F5-TTS & Vocos models from ModelScope")
    parser.add_argument("--models-dir", default="./models", help="Target directory for local model cache")
    args = parser.parse_args()

    for url, rel in DOWNLOADS:
        dst = os.path.abspath(os.path.join(args.models_dir, rel))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) > 1024:
            print(f"[SKIP] Already exists: {dst}")
            continue
        print(f"[GET]  {url}\n    -> {dst}")
        subprocess.run(["curl", "-L", "--fail", "-o", dst, url], check=True)
    print("\nAll local TTS models are ready!")


if __name__ == "__main__":
    main()
