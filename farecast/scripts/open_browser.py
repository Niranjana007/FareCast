"""Open the FareCast page in the default browser once the local server is ready.

run_app.bat starts this in the background next to Streamlit. Streamlit runs headless
(so it never stops at its first-run e-mail prompt), which also means it does not open
a browser itself. This helper polls http://localhost:<port>/_stcore/health and opens
the page as soon as the app answers. Only localhost is contacted.
"""
from __future__ import annotations

import sys
import time
import urllib.request
import webbrowser

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8502
URL = f"http://localhost:{PORT}"


def main(timeout: float = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    webbrowser.open(URL)
                    return
        except Exception:
            pass
        time.sleep(1)
    print(f"FareCast did not start within {timeout:.0f}s - check the run_app.bat window for errors.")


if __name__ == "__main__":
    main()
