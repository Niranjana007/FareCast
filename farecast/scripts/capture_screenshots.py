"""Capture screenshots of every FareCast page from a locally running app (Windows, Microsoft Edge).

Starts Streamlit on localhost, launches headless Edge (throw-away profile, background
networking disabled) and drives it over the local DevTools protocol: navigate to each
page, wait until Streamlit has finished running and charts have rendered, then save a
PNG. Only http://localhost is visited.

Usage:
    python scripts/capture_screenshots.py
"""
from __future__ import annotations

import base64
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
PORT = 8599
DEVTOOLS_PORT = 9339
WIDTH, HEIGHT = 1440, 1500
PAGES = {"home": "", "explorer": "explorer", "routes": "routes", "booking": "booking",
         "estimator": "estimator", "insights": "insights", "model": "model", "about": "about"}
EDGE_CANDIDATES = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                   Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]

READY_JS = """(() => {
  const main = document.querySelector('[data-testid="stMainBlockContainer"]');
  if (!main) return false;
  if (document.querySelector('[data-testid="stSkeleton"], [data-testid="stSpinner"]')) return false;
  const status = document.querySelector('[data-testid="stStatusWidget"]');
  if (status && status.innerText.trim().length > 0) return false;
  return main.innerText.length > 150;
})()"""


def get_json(url: str, timeout: float = 2):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_until(fn, timeout: float, interval: float = 0.5):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            v = fn()
            if v:
                return v
        except Exception:
            pass
        time.sleep(interval)
    raise TimeoutError


class CDP:
    def __init__(self, ws_url: str):
        self.ws = connect(ws_url, max_size=None, open_timeout=10, legacy=True)
        self.ids = itertools.count(1)

    def call(self, method: str, **params):
        i = next(self.ids)
        self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv(timeout=60))
            if msg.get("id") == i:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    def eval(self, expr: str):
        return self.call("Runtime.evaluate", expression=expr, returnByValue=True)["result"].get("value")


def main() -> None:
    edge = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if edge is None:
        sys.exit("Microsoft Edge not found; screenshots skipped.")
    OUT.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                               "--server.port", str(PORT), "--browser.gatherUsageStats", "false"],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    profile = Path(tempfile.mkdtemp(prefix="fc_edge_"))
    browser = None
    try:
        wait_until(lambda: urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2).status == 200, 90)
        browser = subprocess.Popen(
            [str(edge), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
             "--disable-background-networking", "--disable-sync", "--disable-extensions", "--disable-component-update",
             "--disable-default-apps", "--no-default-browser-check", f"--user-data-dir={profile}",
             f"--remote-debugging-port={DEVTOOLS_PORT}", f"--window-size={WIDTH},{HEIGHT}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        targets = wait_until(lambda: [t for t in get_json(f"http://localhost:{DEVTOOLS_PORT}/json/list")
                                      if t.get("type") == "page"], 30)
        cdp = CDP(targets[0]["webSocketDebuggerUrl"])
        cdp.call("Page.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=1, mobile=False)
        cdp.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
        for name, path in PAGES.items():
            cdp.call("Page.navigate", url=f"http://localhost:{PORT}/{path}")
            time.sleep(1.5)
            try:
                wait_until(lambda: cdp.eval(READY_JS), 120, 0.7)
                time.sleep(3.0)  # let Plotly finish drawing
                ok = True
            except TimeoutError:
                ok = False
            shot = cdp.call("Page.captureScreenshot", format="png", fromSurface=True)
            (OUT / f"{name}.png").write_bytes(base64.b64decode(shot["data"]))
            print(f"{'saved' if ok else 'saved (timed out waiting)'}: {OUT / (name + '.png')}")
    finally:
        if browser:
            browser.terminate()
        server.terminate()
        for p in (browser, server):
            if p:
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
        time.sleep(1)
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    main()
