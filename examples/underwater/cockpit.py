"""A page in the browser that steers a vehicle and shows where it is.

Needs nothing but Python. The page asks for the state about 25 times per second and says which
keys are pressed. If it is closed, no key is pressed any more and the vehicle stops.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
FILES = {  # address: (file, type)
    "/": (HERE / "page.html", "text/html"),
    "/scene.js": (HERE.parent / "web/scene.js", "text/javascript"),
}
SILENCE = 0.5  # seconds without the page until all keys count as released
MOVES = {  # key: (which speed, sign)
    "w": ("forward", 1), "s": ("forward", -1),
    "q": ("left", 1), "e": ("left", -1),
    "a": ("turn", 1), "d": ("turn", -1),
    "arrowup": ("up", 1), "arrowdown": ("up", -1),
}  # fmt: skip


def pose(position, rotation):
    """A position and orientation as the page wants it."""
    return {"position": position, "rotation": rotation}


class Cockpit:
    """Call :meth:`show` with what is to be seen, and ask :meth:`wanted` where to go."""

    def __init__(self, port=8000, host="127.0.0.1"):
        self._keys, self._off, self._heard, self._state = set(), set(), 0.0, b"{}"
        cockpit = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                if self.path in FILES:
                    file, kind = FILES[self.path]
                    self.answer(file.read_bytes(), kind, 200)
                else:
                    self.answer(b"", "text/plain", 404)

            def do_POST(self):
                heard = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                cockpit._keys, cockpit._off = set(heard["keys"]), set(heard["off"])
                cockpit._heard = time.monotonic()
                self.answer(cockpit._state, "application/json", 200)

            def answer(self, body, kind, code):
                self.send_response(code)
                self.send_header("Content-Type", f"{kind}; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        self.server = self._listen(host, port, Handler)
        self.server.daemon_threads = True
        self.address = f"http://localhost:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def _listen(host, port, handler):
        """At this port, or at one of the next if it is taken."""
        for p in range(port, port + 10):
            try:
                return ThreadingHTTPServer((host, p), handler)
            except OSError:
                if p == port + 9:
                    raise

    def wanted(self) -> dict:
        """The wanted speeds, each -1, 0 or 1: forward, left, up and turn (to the left)."""
        speeds = dict.fromkeys(("forward", "left", "up", "turn"), 0)
        if time.monotonic() - self._heard < SILENCE:
            for key in self._keys & MOVES.keys():
                name, sign = MOVES[key]
                speeds[name] += sign
        return speeds

    def off(self) -> set:
        """The names of the sensors that are switched off in the page."""
        return self._off

    def show(self, **state):
        """What the page needs is at the end of ``play.py``. Poses come from :func:`pose`."""
        self._state = json.dumps(state, default=lambda value: value.tolist()).encode()
