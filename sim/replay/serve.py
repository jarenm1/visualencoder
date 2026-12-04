#!/usr/bin/env python3
"""Serve the offline city replay UI and only its selected recording files.

With --live, POST /api/instruct {"instruction": "..."} renders the start frames of a fresh
held-out batch (sim/python/gemma_goal.py frames), asks Gemma 4 to box the instructed object in
each frame (gemma_goal.py ground), records the trained policy flying to those boxes
(sim/python/replay.py --goal-boxes), and swaps the new recording in. GET /api/status reports
the pipeline state. One instruction runs at a time.
"""

import argparse
import json
import os
import re
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from instructions import INSTRUCTION_ERROR, REPO, WORKING, LiveConfig, parse_instruction, run_instruction
from recording import ServedFile, load_recording


UI_ROOT = Path(__file__).resolve().parent
UI_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
BYTE_RANGE = re.compile(r"bytes=(\d*)-(\d*)\Z")
CHUNK_BYTES = 256 * 1024
MAX_INSTRUCTION_BODY = 4096
CONTENT_SECURITY_POLICY = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
                           "media-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
                           "frame-ancestors 'none'")
NOT_FOUND = "Replay resource not found"


def byte_span(range_headers, size):
    """Resolve Range header values against a size-byte file -> (status, start, end), end inclusive.

    Raises ValueError for a malformed or unsatisfiable range; the caller answers those with 416.
    """
    if not range_headers:
        return 200, 0, size - 1
    match = BYTE_RANGE.fullmatch(range_headers[0].strip()) if len(range_headers) == 1 else None
    if match is None or not any(match.groups()) or size == 0:
        raise ValueError("invalid byte range")
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
        if start >= size or end < start:
            raise ValueError("unsatisfiable byte range")
        return 206, start, end
    suffix = int(last)
    if suffix == 0:
        raise ValueError("empty suffix")
    return 206, max(0, size - suffix), size - 1


def request_path(target):
    """Decode the path of a request target; raises ValueError for absolute URLs or dot segments."""
    parsed = urlsplit(target)
    path = unquote(parsed.path, errors="strict")
    if parsed.scheme or parsed.netloc or "\\" in path or "\x00" in path:
        raise ValueError("invalid path")
    if any(part in (".", "..") for part in path.split("/")):
        raise ValueError("invalid path")
    return path


class ReplayServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, recording, live=None):
        self.lock = threading.Lock()
        self.recording = recording
        self.files = dict(recording.files)
        self.live = live
        self.status = {"live": live is not None, "state": "idle"}
        super().__init__(address, ReplayHandler)

    def install(self, recording):
        """Serve a new recording as current; earlier recordings stay reachable under their own URLs."""
        with self.lock:
            self.recording = recording
            self.files.update(recording.files)

    def report(self, **fields):
        with self.lock:
            self.status = {"live": True, **fields}

    def try_begin(self, instruction):
        """Claim the pipeline for instruction; False if another instruction is still working."""
        with self.lock:
            if self.status["state"] in WORKING:
                return False
            self.status = {"live": True, "state": "framing", "instruction": instruction}
            return True


class ReplayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "CityReplay/1.0"
    sys_version = ""

    def do_HEAD(self):
        self.serve(head=True)

    def do_GET(self):
        self.serve(head=False)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/instruct" or self.server.live is None:
            self.fail(404, NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_INSTRUCTION_BODY:
                raise ValueError("body length out of range")
            instruction = parse_instruction(self.rfile.read(length))
        except (ValueError, KeyError, TypeError):
            self.fail(400, INSTRUCTION_ERROR)
            return
        if not self.server.try_begin(instruction):
            self.json_reply(409, {"error": "an instruction is already running"})
            return
        worker = threading.Thread(target=run_instruction,
                                  args=(self.server.live, instruction, self.server.report, self.server.install),
                                  daemon=True)
        worker.start()
        self.json_reply(202, {"state": "framing", "instruction": instruction})

    def serve(self, head):
        try:
            path = request_path(self.path)
        except ValueError:
            self.fail(400, "Invalid request path", head)
            return
        if path == "/api/status":
            self.send_status(head)
        elif path == "/replay/manifest.json":
            self.send_manifest(head)
        elif path in UI_FILES:
            name, content_type = UI_FILES[path]
            self.send_file(ServedFile(UI_ROOT / name, content_type, UI_ROOT), head)
        else:
            with self.server.lock:
                served = self.server.files.get(path)
            if served is None:
                self.fail(404, NOT_FOUND, head)
            else:
                self.send_file(served, head)

    def send_status(self, head):
        if head:
            # HEAD answers with the headers only and no body length, unlike GET.
            self.headers_for(200, 0, "application/json; charset=utf-8")
            return
        with self.server.lock:
            status = {**self.server.status, "current": self.server.recording.name}
        self.json_reply(200, status)

    def send_manifest(self, head):
        with self.server.lock:
            body = self.server.recording.manifest
        self.headers_for(200, len(body), "application/json; charset=utf-8")
        if not head:
            self.wfile.write(body)

    def send_file(self, served, head):
        try:
            resolved = served.path.resolve(strict=True)
        except (OSError, ValueError):
            self.fail(404, "Replay resource unavailable", head)
            return
        if not resolved.is_relative_to(served.root):
            self.fail(404, NOT_FOUND, head)
            return
        try:
            stream = resolved.open("rb")
        except OSError:
            self.fail(404, "Replay resource unavailable", head)
            return
        with stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                self.fail(404, NOT_FOUND, head)
                return
            self.send_bytes(stream, info.st_size, served.content_type, head)

    def send_bytes(self, stream, size, content_type, head):
        try:
            status, start, end = byte_span(self.headers.get_all("Range", []), size)
        except ValueError:
            self.fail(416, "Requested byte range is not satisfiable", head, f"bytes */{size}")
            return
        length = max(0, end - start + 1)
        content_range = f"bytes {start}-{end}/{size}" if status == 206 else None
        self.headers_for(status, length, content_type, content_range)
        if head:
            return
        stream.seek(start)
        self.copy(stream, length)

    def copy(self, stream, length):
        remaining = length
        try:
            while remaining:
                block = stream.read(min(CHUNK_BYTES, remaining))
                if not block:
                    self.close_connection = True
                    break
                self.wfile.write(block)
                remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Browsers cancel previous ranges when the user seeks.

    def json_reply(self, status, payload):
        body = (json.dumps(payload) + "\n").encode("utf-8")
        self.headers_for(status, len(body), "application/json; charset=utf-8")
        self.wfile.write(body)

    def fail(self, status, message, head=False, content_range=None):
        body = (message + "\n").encode("utf-8")
        self.headers_for(status, len(body), "text/plain; charset=utf-8", content_range)
        if not head:
            self.wfile.write(body)

    def headers_for(self, status, length, content_type, content_range=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.send_header("Cache-Control", "no-store")
        if content_range is not None:
            self.send_header("Content-Range", content_range)
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/city-replay"), help="directory containing manifest.json and its MP4 clips")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--live", action="store_true", help="enable typed instructions (Gemma 4 + policy recording)")
    parser.add_argument("--checkpoint", type=Path, default=REPO / "runs/drone9-mean-patch-seed0/best.pt")
    parser.add_argument("--live-out", type=Path, default=REPO / "runs/replay-live")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--live-envs", type=int, default=32, help="environments recorded per instruction")
    args = parser.parse_args()
    live = None
    if args.live:
        if not args.checkpoint.is_file():
            parser.exit(1, "Replay server: --live needs a trained --checkpoint\n")
        args.live_out.mkdir(parents=True, exist_ok=True)
        live = LiveConfig(checkpoint=args.checkpoint.resolve(), out=args.live_out.resolve(),
                          model=args.model, num_envs=args.live_envs)
    try:
        recording = load_recording(args.data)
        server = ReplayServer((args.host, args.port), recording, live)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Replay server: {error}\n")
    print(f"City replay: http://{args.host}:{args.port}/", flush=True)
    print(f"Serving recording {recording.name}: {recording.episode_count} environments ({len(recording.files)} files)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
