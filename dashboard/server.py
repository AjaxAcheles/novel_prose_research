"""Local and ZeroTier listeners for the read-only dashboard."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import signal
import threading
from urllib.parse import parse_qs, unquote, urlsplit

from .collector import Collector, LOGS, clean_payload
from .network import discover, select_hosts

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}
DIFF_PATH = re.compile(r"/api/rounds/([^/]+)/([^/]+)/([^/]+)/diff")
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
LOG = logging.getLogger("prose-dashboard")


def json_bytes(value):
    return json.dumps(clean_payload(value), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def log_delta(previous, current):
    if current == previous:
        return None
    # Limit overlap search to the visible tail. Rotation or truncation triggers a reset.
    for overlap in range(min(len(previous), len(current)), 0, -1):
        if previous[-overlap:] == current[:overlap] and overlap < len(current):
            return {"append": current[overlap:]}
    return {"lines": current}


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, collector, bind, stop):
        self.collector = collector
        self.bind_info = bind
        self.stop = stop
        self.stream_slots = threading.BoundedSemaphore(8)
        super().__init__(address, DashboardHandler)

    def handle_error(self, request, client_address):
        LOG.warning("A dashboard request ended unexpectedly.")


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "ProseDashboard"
    sys_version = ""

    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def log_message(self, fmt, *args):
        # Raw request paths and headers can contain arbitrary strings.
        return

    def log_error(self, fmt, *args):
        return

    def send_error(self, code, message=None, explain=None):
        self.close_connection = True
        self._reply(code, {"error": "Invalid HTTP request"}, headers={"Connection": "close"})

    def __getattr__(self, name):
        if name.startswith("do_"):
            return self.method_not_allowed
        raise AttributeError(name)

    def method_not_allowed(self):
        self._reply(405, {"error": "Method not allowed"}, headers={"Allow": "GET, HEAD"})

    def _headers(self, status, content_type, length=None, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        if length is not None:
            self.send_header("Content-Length", str(length))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def _reply(self, status, content, kind="application/json; charset=utf-8", headers=None):
        payload = content if isinstance(content, bytes) else json_bytes(content)
        self._headers(status, kind, len(payload), headers)
        if self.command != "HEAD":
            self.wfile.write(payload)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception:
            LOG.error("Failed to generate a dashboard response.")
            self._reply(500, {"error": "Dashboard data currently unavailable"})

    def _get(self):
        host, port = self.server.server_address
        if self.headers.get("Host") not in ({f"{host}:{port}", host} | (
            {f"localhost:{port}", "localhost"} if host == "127.0.0.1" else set()
        )):
            return self._reply(400, {"error": "Invalid dashboard host"})
        if not self.path.startswith("/") or self.path.startswith("//") or len(self.path) > 2048:
            return self._reply(400, {"error": "Invalid request path"})
        try:
            url = urlsplit(self.path)
            path = unquote(url.path, errors="strict")
            params = parse_qs(url.query, max_num_fields=8)
        except (UnicodeError, ValueError):
            return self._reply(400, {"error": "Invalid request"})
        if "%" in path or "\\" in path or any(piece in (".", "..") for piece in path.split("/")):
            return self._reply(404, {"error": "Artifact not found"})
        if path in STATIC:
            name, content_type = STATIC[path]
            return self._reply(200, (Path(__file__).parent / "static" / name).read_bytes(), content_type)
        if path == "/favicon.ico":
            return self._reply(204, b"")
        collector = self.server.collector
        if path in ("/api/logs", "/api/stream/logs"):
            source = params.get("source", ["harness"])[0]
            try:
                tail = int(params.get("tail", ["200"])[0])
            except ValueError:
                tail = 0
            if source not in LOGS or not 1 <= tail <= 500:
                return self._reply(400, {"error": "Choose harness or bot and a tail between 1 and 500"})
            if path == "/api/stream/logs":
                return self._stream(source, tail)
            lines, mtime = collector.log_lines(source, tail)
            return self._reply(200, {"source": source, "lines": lines, "mtime": mtime})
        match = DIFF_PATH.fullmatch(path)
        if match:
            diff = collector.diff(*match.groups())
            if diff is not None:
                return self._reply(200, diff.encode(), "text/plain; charset=utf-8")
        routes = {"/api/rounds": collector.rounds, "/api/experiments": collector.experiments,
                  "/api/research": collector.research, "/api/hitl": collector.hitl}
        if path in routes:
            return self._reply(200, routes[path]())
        if path == "/api/overview":
            return self._reply(200, collector.overview(self.server.bind_info))
        return self._reply(404, {"error": "Artifact not found"})

    def _stream(self, source, tail):
        if self.command == "HEAD":
            return self._headers(200, "text/event-stream; charset=utf-8")
        if not self.server.stream_slots.acquire(blocking=False):
            return self._reply(503, {"error": "Log stream busy"}, headers={"Retry-After": "3"})
        try:
            previous, _ = self.server.collector.log_lines(source, tail)
            self._headers(200, "text/event-stream; charset=utf-8", extra={"X-Accel-Buffering": "no"})
            self._event({"lines": previous})
            while not self.server.stop.wait(2):
                current, _ = self.server.collector.log_lines(source, tail)
                delta = log_delta(previous, current)
                if delta is None:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                else:
                    self._event(delta)
                    previous = current
        except (OSError, TimeoutError):
            pass
        finally:
            self.server.stream_slots.release()

    def _event(self, data):
        self.wfile.write(b"data: " + json_bytes(data) + b"\n\n")
        self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zt-ip", default=os.environ.get("PROSE_DASHBOARD_ZT_IP"))
    parser.add_argument("--port", type=int, default=os.environ.get("PROSE_DASHBOARD_PORT", "8765"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    addresses = discover()
    try:
        hosts = select_hosts(addresses, args.zt_ip)
    except ValueError as error:
        parser.error(str(error))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(hosts) == 1:
        LOG.warning("No active ZeroTier IPv4 address found. Dashboard is available on loopback only.")
    info = {"local": f"http://{hosts[0]}:{args.port}", "zerotier": None, "interface": None, "port": args.port}
    if len(hosts) == 2:
        info["zerotier"] = f"http://{hosts[1]}:{args.port}"
        info["interface"] = next(name for name, address in addresses if address == hosts[1])
    collector = Collector(Path(__file__).resolve().parent.parent)
    stop = threading.Event()
    listeners = []
    threads = []
    try:
        for host in hosts:
            listeners.append(DashboardServer((host, args.port), collector, info, stop))
        for listener in listeners:
            thread = threading.Thread(target=listener.serve_forever, daemon=True)
            thread.start()
            threads.append(thread)
            LOG.info("Listening on http://%s:%s", *listener.server_address)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        while not stop.wait(1):
            if not all(thread.is_alive() for thread in threads):
                LOG.error("A dashboard listener stopped.")
                return 1
    except OSError:
        LOG.error("Could not bind the configured dashboard listeners.")
        return 1
    finally:
        stop.set()
        for listener, thread in zip(listeners, threads):
            if thread.is_alive():
                listener.shutdown()
        for listener in listeners:
            listener.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
