"""HTTP server for the live viewer (sim/live): static pages, the JSON status, the MJPEG stream and the
POST commands that the Pilot consumes from its request queue.

Routes and response bodies are the contract with sim/live/app.js; keep them identical.
"""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from grounding import INSTRUCTION_LIMIT

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "sim/live"
PAGES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/style.css": ("style.css", "text/css; charset=utf-8")}
BODY_LIMIT = 4096          # bytes; larger POST bodies are rejected as bad requests
POST_COMMANDS = ("/new", "/pause", "/catalog")
STREAM_BOUNDARY = "frame"
STREAM_POLL_SECONDS = 0.01


def frame_part(frame):
    """One multipart/x-mixed-replace part carrying a JPEG."""
    return (f"--{STREAM_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n"
            .encode() + frame + b"\r\n")


def parse_box_request(body):
    """Normalized [x0, y0, x1, y1] from a /box body; ValueError when malformed."""
    box = [float(v) for v in body["box"]]
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError
    return box


def parse_instruction_request(body):
    """Stripped instruction text from an /instruct body; ValueError when empty or too long."""
    instruction = body["instruction"]
    text = instruction.strip() if isinstance(instruction, str) else ""
    if not 0 < len(text) <= INSTRUCTION_LIMIT:
        raise ValueError
    return text


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LiveDrone/1.0"

    def log_message(self, *_):
        pass

    def send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        pilot = self.server.pilot
        path = urlsplit(self.path).path
        if path in PAGES:
            name, content_type = PAGES[path]
            return self.send(200, (PAGE / name).read_bytes(), content_type)
        if path == "/state":
            with pilot.lock:
                body = json.dumps(pilot.status).encode()
            return self.send(200, body, "application/json")
        if path == "/map":
            return self.send(200, json.dumps(pilot.map).encode(), "application/json")
        if path == "/goal.jpg":
            with pilot.lock:
                body = pilot.goal_image
            return self.send(200, body, "image/jpeg")
        if path == "/memory.png":
            with pilot.lock:
                body = pilot.memory_image
            return self.send(200 if body else 404, body or b"no spatial memory\n", "image/png" if body else "text/plain")
        if path == "/stream":
            return self.stream(pilot)
        self.send(404, b"not found\n", "text/plain")

    def stream(self, pilot):
        """MJPEG: one part per published frame."""
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = -1
        try:
            while True:
                with pilot.lock:
                    frame, frame_id = pilot.frame, pilot.frame_id
                if frame_id != last and frame:
                    last = frame_id
                    self.wfile.write(frame_part(frame))
                    self.wfile.flush()
                time.sleep(STREAM_POLL_SECONDS)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        pilot = self.server.pilot
        path = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}") if 0 <= length <= BODY_LIMIT else None
            if path == "/box":
                pilot.requests.put(("box", parse_box_request(body)))
            elif path == "/instruct":
                pilot.requests.put(("instruct", parse_instruction_request(body)))
            elif path in POST_COMMANDS:
                pilot.requests.put((path[1:], None))
            else:
                return self.send(404, b"not found\n", "text/plain")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return self.send(400, b"bad request\n", "text/plain")
        self.send(202, b"{}", "application/json")


def make_server(host, port, pilot):
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.pilot = pilot
    return server
