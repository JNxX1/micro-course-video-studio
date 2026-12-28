"""
Deterministic 1080p HTML5 Canvas Animation Renderer via Headless Chrome/Edge CDP.
Zero Node.js / Manim / LaTeX dependencies — uses Windows native Chrome/Edge + Python websockets.

Two modes:
1. Embedded `AnimSession` for `compose_v2.py` and `compose_auto.py`:
   - Serves scene directory, `scripts/anim_kit.js`, and system fonts (`/fonts/`) over local HTTP.
   - Renders deterministic 1080p BGR frames via `window.renderAt(stage, stageProgress, globalT, state)`.
2. Fast 3-second `--stills` pre-render visual QA CLI:
   python anim_renderer.py --html scene.html --stages 0,1,2,3,4 --out stills_dir
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import websockets


SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

FONT_MAP = {
    "NotoSansSC-VF.ttf": r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    "msyh.ttc": r"C:\Windows\Fonts\msyh.ttc",
    "msyhbd.ttc": r"C:\Windows\Fonts\msyhbd.ttc",
    "cambriai.ttf": r"C:\Windows\Fonts\cambriai.ttf",
    "cambria.ttc": r"C:\Windows\Fonts\cambria.ttc",
    "consola.ttf": r"C:\Windows\Fonts\consola.ttf",
    "consolab.ttf": r"C:\Windows\Fonts\consolab.ttf",
}


def _find_browser_exe() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    for cmd in ("chrome", "google-chrome", "chromium", "msedge"):
        p = shutil.which(cmd)
        if p:
            return p
    raise FileNotFoundError("No Chrome or Edge browser executable found for anim_html rendering.")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _SceneHTTPHandler(SimpleHTTPRequestHandler):
    scene_dirs: dict[str, str] = {}

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/fonts/"):
            fn = os.path.basename(path)
            fp = FONT_MAP.get(fn)
            if fp and os.path.exists(fp):
                data = open(fp, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "font/ttf")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)
            return

        if path == "/kit/anim_kit.js":
            fp = os.path.join(SCRIPTS_DIR, "anim_kit.js")
            if os.path.exists(fp):
                data = open(fp, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)
            return

        if path.startswith("/scene/"):
            parts = path[len("/scene/") :].split("/", 1)
            if len(parts) == 2:
                mount_id, rel = parts
                base = self.scene_dirs.get(mount_id)
                if base:
                    fp = os.path.normpath(os.path.join(base, rel))
                    if os.path.exists(fp) and os.path.isfile(fp):
                        data = open(fp, "rb").read()
                        ctype = "text/html; charset=utf-8" if fp.endswith(".html") else (
                            "application/javascript; charset=utf-8" if fp.endswith(".js") else "application/octet-stream"
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
        self.send_error(404)


class AnimSession:
    """Reusable synchronous-wrapper Headless Chrome CDP session for 1080p deterministic frame capture."""

    def __init__(self, width: int = 1920, height: int = 1080):
        self.width = width
        self.height = height
        self._loop = asyncio.new_event_loop()
        self._srv = None
        self._port = 0
        self._cdp_port = 0
        self._prof_dir = None
        self._proc = None
        self._ws = None
        self._mid = 0
        self._current_key = None
        self._mounts: dict[str, str] = {}
        self._started = False

    def start(self):
        if self._started:
            return
        handler_cls = type("BoundSceneHandler", (_SceneHTTPHandler,), {"scene_dirs": self._mounts})
        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self._port = self._srv.server_address[1]
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

        self._cdp_port = _find_free_port()
        self._prof_dir = tempfile.mkdtemp(prefix="mcvs_cdp_")
        browser = _find_browser_exe()
        self._proc = subprocess.Popen(
            [
                browser,
                "--headless=new",
                "--disable-gpu-sandbox",
                "--no-sandbox",
                f"--remote-debugging-port={self._cdp_port}",
                f"--user-data-dir={self._prof_dir}",
                f"--window-size={self.width},{self.height}",
                "--force-device-scale-factor=1",
                "--hide-scrollbars",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        ws_url = None
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self._cdp_port}/json", timeout=1) as r:
                    for tab in json.loads(r.read().decode("utf-8")):
                        if tab.get("type") == "page" and "webSocketDebuggerUrl" in tab:
                            ws_url = tab["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.12)
        if not ws_url:
            self.close()
            raise RuntimeError("Failed to connect to headless Chrome/Edge CDP websocket.")

        self._loop.run_until_complete(self._connect(ws_url))
        self._started = True

    async def _connect(self, ws_url: str):
        self._ws = await websockets.connect(ws_url, max_size=2**26)
        await self._cdp(
            "Emulation.setDeviceMetricsOverride",
            {"width": self.width, "height": self.height, "deviceScaleFactor": 1, "mobile": False},
        )

    async def _cdp(self, method: str, params: dict | None = None) -> dict:
        self._mid += 1
        mid = self._mid
        await self._ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self._ws.recv())
            if msg.get("id") == mid:
                return msg.get("result", {})

    def _mount_dir(self, dir_path: str) -> str:
        norm = os.path.normpath(os.path.abspath(dir_path))
        for k, v in self._mounts.items():
            if v == norm:
                return k
        mid = f"m{len(self._mounts)}"
        self._mounts[mid] = norm
        return mid

    async def _ensure_loaded(self, html_path: str, theme: str = "dark"):
        abs_html = os.path.abspath(html_path)
        key = (abs_html, theme)
        if self._current_key == key:
            return
        mid = self._mount_dir(os.path.dirname(abs_html))
        fn = os.path.basename(abs_html)
        url = f"http://127.0.0.1:{self._port}/scene/{mid}/{fn}?theme={theme}"
        await self._cdp("Page.navigate", {"url": url})
        await asyncio.sleep(0.65)
        await self._cdp("Runtime.evaluate", {"expression": "document.fonts.ready", "awaitPromise": True})
        self._current_key = key

    async def _render_frame_async(
        self,
        html_path: str,
        stage: int,
        stage_progress: float,
        global_t: float,
        theme: str = "dark",
        state: dict | None = None,
    ) -> np.ndarray:
        await self._ensure_loaded(html_path, theme=theme)
        st_json = json.dumps(state or {}, ensure_ascii=False)
        expr = f"window.renderAt({int(stage)}, {float(stage_progress):.6f}, {float(global_t):.4f}, {st_json});"
        await self._cdp("Runtime.evaluate", {"expression": expr})
        res = await self._cdp("Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True})
        buf = np.frombuffer(base64.b64decode(res["data"]), dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Failed to decode CDP frame for {html_path} stage={stage}")
        return frame

    def render_frame(
        self,
        html_path: str,
        stage: int,
        stage_progress: float,
        global_t: float,
        theme: str = "dark",
        state: dict | None = None,
    ) -> np.ndarray:
        if not self._started:
            self.start()
        return self._loop.run_until_complete(
            self._render_frame_async(html_path, stage, stage_progress, global_t, theme=theme, state=state)
        )

    def close(self):
        if self._ws is not None:
            try:
                self._loop.run_until_complete(self._ws.close())
            except Exception:
                pass
            self._ws = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._srv is not None:
            try:
                self._srv.shutdown()
            except Exception:
                pass
            self._srv = None
        if self._prof_dir and os.path.isdir(self._prof_dir):
            shutil.rmtree(self._prof_dir, ignore_errors=True)
            self._prof_dir = None
        self._started = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def main():
    parser = argparse.ArgumentParser(description="Export 1080p keyframe stills for anim_html Visual QA.")
    parser.add_argument("--html", required=True, help="Path to anim_html scene file")
    parser.add_argument("--stages", default="0,1,2,3,4", help="Comma-separated stage indices")
    parser.add_argument("--progress", type=float, default=0.72, help="Normalized stage progress [0..1]")
    parser.add_argument("--theme", default="dark", choices=["dark", "light"])
    parser.add_argument("--out", required=True, help="Output directory for still PNGs")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stages = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    base_name = os.path.splitext(os.path.basename(args.html))[0]

    t0 = time.time()
    with AnimSession() as sess:
        for st in stages:
            frame = sess.render_frame(args.html, stage=st, stage_progress=args.progress, global_t=st * 15.0 + 8.0, theme=args.theme)
            out_p = os.path.join(args.out, f"{base_name}_stage{st:02d}.png")
            cv2.imwrite(out_p, frame)
            print(f"STILL SAVED: {out_p}")
    print(f"Captured {len(stages)} stills in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
