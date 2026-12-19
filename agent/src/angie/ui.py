"""Local event monitor with coordinated runtime and memory controls."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import threading
from urllib.parse import parse_qs, urlsplit

from . import memory as storage
from .safety import AngieMutex


def db_path() -> Path:
    return storage.DATA / "memory" / "angie.sqlite3"


def status_data(controls=None, session_id=None) -> dict:
    sessions = storage.read_sessions(db_path())
    active_id = (getattr(controls, "session_id", None) or session_id) if controls is not None else (
        sessions[0]["session_id"] if sessions else None)
    latest_turn = storage.latest_event(db_path(), "turn", active_id)
    latest_status = storage.latest_event(db_path(), "status", active_id)
    latest_action = storage.latest_event(db_path(), "action_executed", active_id)
    return {"status": controls.status() if controls else (latest_status or {}).get("status", "UNKNOWN"),
            "status_source": "live" if controls else "last recorded",
            "session_id": active_id,
            "step_number": (latest_turn or {}).get("step_number"),
            "model": (latest_status or {}).get("model", "local"),
            "bridge": (latest_status or {}).get("bridge", "unknown"),
            "last_capture": (latest_turn or {}).get("result_capture") or (latest_turn or {}).get("capture"),
            "last_capture_at": (latest_turn or {}).get("result_capture_at") or (latest_turn or {}).get("capture_at"),
            "last_model_response_at": (latest_turn or {}).get("at"),
            "last_action": (latest_action or {}).get("decision"),
            "inference_latency_seconds": (latest_turn or {}).get("inference_latency_seconds"),
            "controls_available": controls is not None}


def make_handler(controls=None, session_id=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "AngieMonitor/1"

        def valid_host(self) -> bool:
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}",
                                                f"localhost:{self.server.server_port}"}

        def log_message(self, fmt, *args):
            return

        def respond(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, status: int, value):
            self.respond(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if not self.valid_host():
                return self.reply_json(403, {"error": "Invalid host"})
            parsed = urlsplit(self.path)
            query = parse_qs(parsed.query)
            if parsed.path == "/":
                html = Path(__file__).with_name("ui.html").read_bytes()
                return self.respond(200, html, "text/html; charset=utf-8")
            if parsed.path in {"/ui.css", "/ui-extra.css", "/ui.js"}:
                path = Path(__file__).with_name(parsed.path[1:])
                return self.respond(200, path.read_bytes(),
                                    "text/css; charset=utf-8" if parsed.path.endswith("css") else "text/javascript; charset=utf-8")
            if parsed.path == "/api/sessions":
                return self.reply_json(200, storage.read_sessions(db_path()))
            if parsed.path == "/api/status":
                return self.reply_json(200, status_data(controls, session_id))
            if parsed.path == "/api/memory/status":
                store = storage.Memory(storage.rom_identity())
                try:
                    return self.reply_json(200, store.status())
                finally:
                    store.close()
            if parsed.path == "/api/memory/reset-status" and controls is not None:
                request_id = query.get("id", [""])[0]
                state = controls.memory_reset_status()
                if not state or state["id"] != request_id:
                    return self.reply_json(404, {"error": "Unknown reset request"})
                return self.reply_json(200, state)
            if parsed.path == "/api/session/resume-status" and controls is not None:
                state = controls.session_resume_status()
                if not state or state["id"] != query.get("id", [""])[0]:
                    return self.reply_json(404, {"error": "Unknown run switch"})
                return self.reply_json(200, state)
            if parsed.path == "/api/events":
                try:
                    before = int(query["before"][0]) if "before" in query else None
                    after = int(query["after"][0]) if "after" in query else None
                    limit = int(query.get("limit", ["100"])[0])
                except ValueError:
                    return self.reply_json(400, {"error": "Invalid event cursor"})
                selected = query.get("session", [None])[0]
                if selected == "legacy":
                    events = storage.read_events(db_path(), before=before, after=after, limit=limit, legacy=True)
                else:
                    events = storage.read_events(db_path(), session_id=selected, before=before,
                                                 after=after, limit=limit)
                return self.reply_json(200, events)
            match = re.fullmatch(r"/captures/([0-9a-f]{32})/(step-[0-9]{6}-(?:input|result)\.png)", parsed.path)
            if match:
                path = storage.DATA / "captures" / match.group(1) / match.group(2)
                if path.is_file():
                    return self.respond(200, path.read_bytes(), "image/png")
            return self.reply_json(404, {"error": "Not found"})

        def do_POST(self):
            if not self.valid_host():
                return self.reply_json(403, {"error": "Invalid host"})
            path = urlsplit(self.path).path
            if path not in {"/api/control", "/api/memory/reset", "/api/session/resume"}:
                return self.reply_json(404, {"error": "Unknown endpoint"})
            if path in {"/api/control", "/api/session/resume"} and controls is None:
                return self.reply_json(404, {"error": "Controls unavailable"})
            expected = f"http://{self.headers['Host']}"
            if self.headers.get("Origin") != expected or self.headers.get("Content-Type") != "application/json":
                return self.reply_json(403, {"error": "Invalid origin or content type"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size < 256:
                    raise ValueError("Invalid request length")
                value = json.loads(self.rfile.read(size))
                if not isinstance(value, dict):
                    raise ValueError("Expected a JSON object")
                if path == "/api/session/resume":
                    target = value.get("session_id")
                    store = storage.Memory(storage.rom_identity())
                    try:
                        store.validate_session(target)
                    finally:
                        store.close()
                    return self.reply_json(202, controls.queue_session_resume(target))
                if path == "/api/memory/reset":
                    scope = value.get("scope")
                    if scope not in {"session", "learned", "full"} or value.get("confirm") != "RESET":
                        raise ValueError("Choose a reset scope and confirm with RESET")
                    if controls is not None:
                        state = controls.queue_memory_reset(scope)
                        return self.reply_json(202, state)
                    mutex = AngieMutex()
                    if not mutex.acquire():
                        return self.reply_json(409, {"error": "Stop Angie before resetting memory"})
                    try:
                        store = storage.Memory(storage.rom_identity())
                        try:
                            result = store.reset(scope)
                        finally:
                            store.close()
                    finally:
                        mutex.release()
                    return self.reply_json(200, {"status": "complete", "result": result})
                command = value["command"]
                if command not in {"pause", "resume", "step", "stop"}:
                    raise ValueError("Unknown command")
                if command == "pause" and controls.status() == "RUNNING":
                    controls.command("p")
                elif command == "resume" and controls.status() == "PAUSED":
                    controls.command("p")
                elif command == "step":
                    controls.command("s")
                elif command == "stop":
                    controls.command("q")
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                return self.reply_json(400, {"error": str(exc)})
            except (OSError, sqlite3.Error) as exc:
                return self.reply_json(500, {"error": str(exc)})
            return self.reply_json(200, {"status": controls.status()})

    return Handler


def make_server(port: int = 8766, controls=None, session_id=None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(controls, session_id))


def start_server(port: int = 8766, controls=None, session_id=None) -> ThreadingHTTPServer:
    server = make_server(port, controls, session_id)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def serve_forever(port: int = 8766) -> int:
    # The storage constructor applies the additive migration to older databases.
    store = storage.Memory(storage.rom_identity())
    store.close()
    server = make_server(port)
    print(f"Angie monitor: http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
