"""Live view: serve the dashboard and re-run the agents on a timer.

    python -m flowtrade.live            # http://localhost:8000, refresh every 15 minutes
"""
import functools
import http.server
import subprocess
import sys
import threading
import time

from .render import DASH

ROOT = DASH.parent


def loop(minutes: float):
    while True:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_agents.py")], check=False)
        time.sleep(minutes * 60)


def main(port: int = 8000, minutes: float = 15):
    threading.Thread(target=loop, args=(minutes,), daemon=True).start()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DASH))
    print(f"FlowTrade live at http://localhost:{port} (agents every {minutes:g} min)")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


if __name__ == "__main__":
    main(*(float(a) if i else int(a) for i, a in enumerate(sys.argv[1:3])))
