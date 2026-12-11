"""Loopback HTTP adapter for the experimental Polaris engine component."""
from __future__ import annotations

import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

from serve import ready as ready_file


def _device(probe: Path) -> str:
    result = subprocess.run([str(probe)], check=True, capture_output=True, text=True, timeout=30)
    lines = result.stdout.splitlines()
    if "POLARIS_PROBE=PASS" not in lines:
        raise RuntimeError("The Vulkan probe did not confirm a Polaris device")
    devices = [line.partition("=")[2] for line in lines if line.startswith("BACKEND_DEVICE=")]
    if len(devices) != 1 or not devices[0].startswith("Vulkan") or not devices[0][6:].isdecimal():
        raise RuntimeError("The Polaris probe returned an invalid backend device")
    return devices[0]


def _config_path(config: dict, key: str, *, executable: bool = False) -> Path:
    value = config.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Polaris requires {key}")
    path = Path(value)
    if not path.is_absolute() or not path.is_file() or (executable and not os.access(path, os.X_OK)):
        raise ValueError(f"Polaris {key} must name an accessible absolute file")
    return path


def _available_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


_FETCH = {"/health", "/v1/health", "/v1/models", "/metrics"}
_GENERATE = {"/v1/chat/completions", "/v1/completions"}
_MAX_BODY = 2 * 1024 * 1024


def _handler(upstream_port: int, upstream_key: str, keys: list[str], telemetry_keys: list[str],
             instance: dict, model: str, child: subprocess.Popen) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _json(self, status: int, value: dict):
            body = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self, allowed: list[str]) -> bool:
            auth = self.headers.get("Authorization", "")
            supplied = auth[7:] if auth.startswith("Bearer ") else self.headers.get("x-api-key", "")
            if any(hmac.compare_digest(supplied.encode(), key.encode()) for key in allowed):
                return True
            self._json(401, {"error": {"message": "Authentication required"}})
            return False

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/v1/telemetry":
                if self._authorized(telemetry_keys):
                    self._json(200, {"instance": instance, "model": {"id": model, "loaded": child.poll() is None}})
                return
            if path not in _FETCH:
                self._json(404, {"error": {"message": "Endpoint unavailable for Polaris"}})
                return
            if path in {"/health", "/v1/health"} or self._authorized(keys):
                self._forward("GET", path)

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in _GENERATE:
                self._json(404, {"error": {"message": "Endpoint unavailable for Polaris"}})
                return
            if not self._authorized(keys):
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
                if not 0 < size <= _MAX_BODY or self.headers.get("Transfer-Encoding"):
                    raise ValueError
            except ValueError:
                self._json(400, {"error": {"message": "Invalid request length"}})
                return
            self.connection.settimeout(15)
            try:
                body = self.rfile.read(size)
            except TimeoutError:
                self._json(408, {"error": {"message": "Request body timed out"}})
                return
            if len(body) != size:
                self._json(400, {"error": {"message": "Incomplete request body"}})
                return
            self._forward("POST", path, body)

        def _forward(self, method: str, path: str, body: bytes | None = None):
            connection = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=180)
            try:
                connection.request(method, path, body, {
                    "Authorization": "Bearer " + upstream_key,
                    "Content-Type": "application/json",
                })
                reply = connection.getresponse()
            except (OSError, http.client.HTTPException):
                connection.close()
                self._json(503, {"error": {"message": "Polaris engine unavailable"}})
                return
            try:
                self.send_response(reply.status)
                for header in ("Content-Type", "Content-Length", "Cache-Control"):
                    value = reply.getheader(header)
                    if value is not None:
                        self.send_header(header, value)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                while data := reply.read1(65536):
                    self.wfile.write(data)
                    self.wfile.flush()
            except (OSError, http.client.HTTPException):
                self.close_connection = True
            finally:
                connection.close()

    return Handler


def _await_health(child: subprocess.Popen, port: int):
    deadline = time.monotonic() + 180
    while child.poll() is None and time.monotonic() < deadline:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request("GET", "/health")
            if connection.getresponse().status == 200 and child.poll() is None:
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(0.5)
    raise RuntimeError("Polaris engine did not become ready")


def serve(config: dict, *, model_name: str, host: str, port: int, keys: list[str],
          telemetry_keys: list[str], attestation: str | None, ready_path, notify) -> int:
    if host != "127.0.0.1" or not keys:
        raise ValueError("The Polaris pilot requires loopback and an API key")
    backend = _config_path(config, "server", executable=True)
    probe = _config_path(config, "probe", executable=True)
    model = _config_path(config, "model")

    device = _device(probe)
    upstream_port = _available_port()
    upstream_key = secrets.token_hex(32)
    instance_id = secrets.token_hex(16)
    identity = {"id": instance_id, "launch_attestation": attestation}

    with tempfile.TemporaryDirectory(prefix="strata-polaris-") as directory:
        key_path = Path(directory) / "key"
        key_path.write_text(upstream_key + "\n", encoding="ascii")
        env = dict(os.environ, STRATA_POLARIS_PAGED_QSA="1")
        command = [
            str(backend), "--host", "127.0.0.1", "--port", str(upstream_port),
            "--api-key-file", str(key_path), "--model", str(model), "--alias", model_name,
            "--device", device, "--n-gpu-layers", "4", "--cpu-moe",
            "--load-mode", "mmap", "--lazy-mode", "on", "--no-repack", "--fit", "off",
            "--flash-attn", "on", "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--ctx-size", "512", "--batch-size", "32", "--ubatch-size", "32",
            "--parallel", "1", "--no-context-shift", "--no-warmup", "--no-webui",
            "--reasoning", "off", "--metrics",
        ]

        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, env=env)
        published = False
        try:
            _await_health(child, upstream_port)
            handler = _handler(upstream_port, upstream_key, keys, telemetry_keys, identity, model_name, child)
            with ThreadingHTTPServer((host, port), handler) as server:
                server.timeout = 0.5
                record = {
                    "schema_version": 1, "instance_id": instance_id, "pid": os.getpid(),
                    "api_url": f"http://{host}:{server.server_port}", "bound_host": host,
                    "bound_port": server.server_port, "model_id": model_name, "model_state": "ready",
                    "api_state": "ready", "created_at": time.time(),
                }
                if ready_path is not None:
                    ready_file.publish(ready_path, record)
                    published = True
                notify("ready", record)
                while child.poll() is None:
                    server.handle_request()
            raise RuntimeError(f"Polaris engine stopped (exit code {child.returncode})")
        except KeyboardInterrupt:
            return 0
        finally:
            try:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            finally:
                if published:
                    ready_file.remove_if_owned(ready_path, instance_id)
