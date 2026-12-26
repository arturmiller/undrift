# /// script
# requires-python = ">=3.10"
# dependencies = ["undrift", "cryptography", "opencv-python-headless>=4.8", "segno"]
#
# [tool.uv.sources]
# undrift = { path = "../..", editable = true }
# ///
"""Find out where a phone is, with nothing but its browser.

Run with: uv run examples/phone/serve.py, then scan the code with the phone.
"""

import argparse
import datetime
import ipaddress
import json
import secrets
import socket
import ssl
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import segno
from marker import drawing
from phone import Phone
from pretend import WIDTH, Pretended, stage, table, walk

HERE = Path(__file__).parent
SCENE = HERE.parent / "web/scene.js"
LARGEST = 4_000_000  # bytes in one message


class Demo:
    def __init__(self, filter="ekf", record=None):
        self.phone, self.off, self.lock = Phone(filter), (), threading.Lock()
        self.heard, self.record = 0.0, record

    def _write(self, **what):
        if self.record:
            line = json.dumps(what, default=lambda value: value.tolist())
            print(line, file=self.record, flush=True)

    def from_phone(self, body, _=None):
        news = json.loads(body)
        with self.lock:
            self._write(news=news)
            self.heard = time.monotonic()
            self.phone.take(news, self.off)
            return self.phone.state()

    def from_camera(self, picture, headers):
        """A JPEG picture. It is searched for the marker and then forgotten."""
        t, size = float(headers["X-Time"]), self.phone.size
        found = self.phone.eye.find(picture, size)
        with self.lock:
            if headers["X-Session"] == self.phone.session:
                self._write(size=size, t=t, found=found)
                self.phone.use(t, found, self.off)
        return {}

    def from_marker(self, body, _):
        """The page that shows the marker says how large it is, in metres."""
        size = json.loads(body)["size"]
        with self.lock:
            self.phone.resize(min(max(float(size), 0.01), 2.0))
        return {}

    def from_viewer(self, body, _):
        wishes = json.loads(body)
        with self.lock:
            self.off = tuple(wishes["off"])
            if wishes.get("again"):
                self.phone.restart(self.phone.axes)
            silent = time.monotonic() - self.heard
            return self.phone.state() | {"silent": silent if self.heard else None}


def handler(files, answer_to):
    """``files``: what can be read, ``answer_to``: what is done with messages at an address."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60

        def do_GET(self):
            content, kind = files.get(self.path, (b"", "text/plain"))
            self.answer(content, kind, 200 if self.path in files else 404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if self.path not in answer_to or size > LARGEST:
                self.close_connection = True
                return self.answer(b"", "text/plain", 404)
            message = self.rfile.read(size)
            try:
                state = answer_to[self.path](message, self.headers)
            except Exception:
                traceback.print_exc()
                return self.answer(b"", "text/plain", 500)
            state = json.dumps(state, default=lambda value: value.tolist())
            return self.answer(state.encode(), "application/json", 200)

        def answer(self, body, kind, code):
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, address):
        pass  # phones hang up in the middle, for example until the warning is accepted


def listen(host, port, handler, tls=None):
    """At this port, or at one of the next if it is taken."""
    for p in range(port, port + 10):
        try:
            server = Server((host, p), handler)
            break
        except OSError:
            if p == port + 9:
                raise
    if tls:  # the greeting happens in the thread of each connection, so that nobody waits
        server.socket = tls.wrap_socket(
            server.socket, server_side=True, do_handshake_on_connect=False
        )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_port


def own_address():
    """The address of this computer in the local network. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
        except OSError:
            return "127.0.0.1"
        return s.getsockname()[0]


def certificate(address):
    """Browsers only give sensor data to pages with https. Nobody vouches for this certificate,
    so the phone will warn once."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "undrift phone demo")])
    now, day = datetime.datetime.now(datetime.timezone.utc), datetime.timedelta(days=1)
    try:
        who = x509.IPAddress(ipaddress.ip_address(address))
    except ValueError:
        who = x509.DNSName(address)
    signed = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - day)
        .not_valid_after(now + 30 * day)
        .add_extension(x509.SubjectAlternativeName([who]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    secret = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder, "both.pem")
        file.touch(mode=0o600)
        file.write_bytes(secret + signed.public_bytes(serialization.Encoding.PEM))
        context.load_cert_chain(file)
    return context


def start(demo, address=None, plain=False, port=8443, viewer_port=8000):
    """Start both pages. Returns their addresses: for the phone, for this computer."""
    secret = "/" + secrets.token_urlsafe(6)  # keeps others in the network out
    for_phone = handler(
        {secret: ((HERE / "phone.html").read_bytes(), "text/html")},
        {secret: demo.from_phone, secret + "/camera": demo.from_camera},
    )
    if plain:
        port = listen("127.0.0.1", port, for_phone)
        link = f"http://localhost:{port}{secret}"
    else:
        address = address or own_address()
        port = listen("0.0.0.0", port, for_phone, certificate(address))
        link = f"https://{address}:{port}{secret}"
    code = segno.make(link, error="m")
    page = (HERE / "viewer.html").read_text()
    page = page.replace("<!-- code -->", code.svg_inline(scale=11, border=3, light="#fff"))
    page = page.replace("<!-- link -->", link)
    files = {
        "/": (page.encode(), "text/html"),
        "/marker": (
            (HERE / "marker.html").read_text().replace("<!-- marker -->", drawing()).encode(),
            "text/html",
        ),
        "/scene.js": (SCENE.read_bytes(), "text/javascript"),
    }
    viewer_port = listen(
        "127.0.0.1",
        viewer_port,
        handler(files, {"/": demo.from_viewer, "/marker": demo.from_marker}),
    )
    return link, f"http://localhost:{viewer_port}"


def replay(demo, file):
    """Play a file from ``--record``, as fast as it was."""
    begin = None
    for line in map(json.loads, file):
        with demo.lock:
            if "news" in line:
                t = max((row[0] for row in line["news"]["motion"]), default=None)
                demo.heard = time.monotonic()
                demo.phone.take(line["news"], demo.off)
            else:
                t = None
                demo.phone.resize(line["size"])
                found = [(np.array(p), np.array(R), s) for p, R, s in line["found"]]
                demo.phone.use(line["t"], found, demo.off)
        if t is not None:
            begin = time.monotonic() - t if begin is None else begin
            time.sleep(max(0.0, begin + t - time.monotonic()))


def pretend(demo, path):
    """Without a phone: play a recording that does not exist."""
    seconds = {table: 30, walk: 125, stage: 32}[path]
    demo.phone.size = WIDTH if path is stage else None
    demo.phone.resize = lambda _: None
    while True:
        phone, begin = Pretended(path, seconds, gps=path is walk), time.monotonic()
        session, t = str(begin), 0.0
        while t < seconds:
            time.sleep(0.05)
            now = time.monotonic() - begin
            with demo.lock:
                demo.heard = time.monotonic()
                demo.phone.take(phone.news(t, now) | {"session": session}, demo.off)
                for taken, image in phone.pictures(t, now) if path is stage else ():
                    demo.phone.look(taken, image, demo.off)
            t = now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", help="of this computer, if the guess is wrong")
    parser.add_argument("--plain", action="store_true", help="http, for a tunnel or a cable")
    parser.add_argument("--filter", default="ekf", choices=["ekf", "ukf", "particles"])
    parser.add_argument("--pretend", choices=["table", "walk", "stage"], help="no phone")
    parser.add_argument("--record", type=argparse.FileType("w"), help="write what comes to a file")
    parser.add_argument("--replay", type=argparse.FileType("r"), help="play such a file again")
    options = parser.parse_args()
    demo = Demo(options.filter, options.record)
    link, viewer = start(demo, options.address, options.plain)
    if not options.pretend and not options.replay:
        segno.make(link, error="l").terminal(compact=True)
        print(f"Scan this with the phone, or open {link}")
        if not options.plain:
            print("Both have to be in the same network. The phone will warn: go on anyway.")
    print(f"Watch at {viewer}. Stop with Ctrl+C.")
    webbrowser.open(viewer)
    try:
        if options.pretend:
            pretend(demo, {"table": table, "walk": walk, "stage": stage}[options.pretend])
        if options.replay:
            replay(demo, options.replay)
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
