"""Real stalled/trickling sockets plus deterministic lifecycle/state regressions."""
import json
import subprocess
import threading
import time
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from angie.config import Config
from angie.model import ModelClient, ModelError
from angie.cli import Controls, _check_inference
from angie.safety import ServerManager
from angie.structured import DECISION_SCHEMA, OBS_SCHEMA
from angie import cli, memory as storage
from test_structured import VALID_DECISION, VALID_OBSERVATION, completion


class InferenceTimeoutTests(unittest.TestCase):
    def client(self, **kw):
        return ModelClient(Config(**kw))

    def post(self, path, payload):
        return {"input_tokens": 100} if path.endswith("input_tokens") else completion(json.dumps(VALID_DECISION))

    def test_success_telemetry_has_duration_and_no_recovery(self):
        client = self.client()
        client.recover_timeout = Mock()
        with patch.object(client, "_post_json", side_effect=self.post), patch("angie.model.log_memory") as logs:
            self.assertEqual(client._chat("decision", DECISION_SCHEMA, "task"), VALID_DECISION)
        self.assertEqual([c.args[0] for c in logs.call_args_list], ["inference_start", "inference_end"])
        self.assertGreaterEqual(logs.call_args.kwargs["duration_ms"], 0)
        self.assertEqual(logs.call_args_list[0].kwargs["request_id"], logs.call_args.kwargs["request_id"])
        client.recover_timeout.assert_not_called()

    def test_malformed_response_shape_is_classified_without_recovery(self):
        client = self.client()
        client.recover_timeout = Mock()
        def post(path, payload):
            return {"input_tokens": 100} if path.endswith("input_tokens") else {"choices": None}
        with patch.object(client, "_post_json", side_effect=post):
            with self.assertRaises(ModelError) as caught:
                client._chat("decision", DECISION_SCHEMA, "task")
        self.assertEqual(caught.exception.kind, "malformed_response")
        client.recover_timeout.assert_not_called()

    def test_owned_recovery_retries_same_logical_request_once(self):
        client = self.client()
        client.recover_timeout = Mock(return_value=True)
        client.probe = Mock(return_value={"/health": {"status": "ok"}, "/slots": [{"is_processing": True}]})
        chats = []
        def post(path, payload):
            if path.endswith("input_tokens"):
                return {"input_tokens": 100}
            chats.append(json.loads(json.dumps(payload)))
            if len(chats) == 1:
                raise ModelError("stalled", kind="timeout")
            return completion(json.dumps(VALID_DECISION))
        with patch.object(client, "_post_json", side_effect=post), patch("angie.model.log_memory") as logs:
            self.assertEqual(client._chat("decision", DECISION_SCHEMA, "task"), VALID_DECISION)
        self.assertEqual(chats[0], chats[1])
        client.recover_timeout.assert_called_once()
        self.assertEqual([c.args[0] for c in logs.call_args_list],
                         ["inference_start", "inference_timeout", "inference_start", "inference_end"])
        self.assertEqual(logs.call_args.kwargs["retry_number"], 1)
        self.assertTrue(client.last_call["recovery_retry_occurred"])

    def test_repeated_timeout_has_no_third_attempt_or_fake_end(self):
        client = self.client()
        client.probe = Mock(return_value={})
        client.recover_timeout = Mock(return_value=True)
        with patch.object(client, "_post_json", side_effect=ModelError("stalled", kind="timeout")) as post, \
             patch("angie.model.log_memory") as logs:
            with self.assertRaises(ModelError) as caught:
                client._chat("decision", DECISION_SCHEMA, "task")
        self.assertEqual(caught.exception.kind, "timeout")
        self.assertEqual(post.call_count, 2)
        client.recover_timeout.assert_called_once()
        self.assertIsNone(client.last_call["parsed_response"])
        self.assertEqual([c.args[0] for c in logs.call_args_list],
                         ["inference_start", "inference_timeout", "inference_start", "inference_timeout"])

    def test_external_server_is_not_restarted_or_retried(self):
        client = self.client()
        manager = ServerManager(client.cfg)
        client.recover_timeout = manager.recover_timeout
        client.probe = Mock(return_value={})
        with patch.object(manager, "stop") as stop, patch.object(manager, "prepare") as prepare, \
             patch.object(client, "_post_json", side_effect=ModelError("stalled", kind="timeout")) as post:
            with self.assertRaises(ModelError):
                client._chat("decision", DECISION_SCHEMA, "task")
        stop.assert_not_called()
        prepare.assert_not_called()
        self.assertEqual(post.call_count, 1)

    def test_manager_reuses_stop_prepare_readiness_and_releases_recovery_state(self):
        manager = ServerManager(Config())
        manager.owned = True
        manager.process = Mock()
        manager.process.poll.return_value = None
        calls = []
        with patch.object(manager, "stop", side_effect=lambda: calls.append("stop")), \
             patch.object(manager, "prepare", side_effect=lambda: calls.append("ready")):
            self.assertTrue(manager.recover_timeout())
        self.assertEqual(calls, ["stop", "ready"])
        self.assertFalse(manager.recovering.is_set())
        manager.emergency_shutdown.set()
        with patch.object(manager, "prepare") as prepare, self.assertRaises(RuntimeError):
            manager.recover_timeout()
        prepare.assert_not_called()

    def test_recovery_readiness_failure_is_bounded_and_classified(self):
        client = self.client()
        client.probe = Mock(return_value={})
        client.recover_timeout = Mock(side_effect=RuntimeError("not ready"))
        with patch.object(client, "_post_json", side_effect=ModelError("stalled", kind="timeout")):
            with self.assertRaises(ModelError) as caught:
                client._chat("decision", DECISION_SCHEMA, "task")
        self.assertEqual(caught.exception.kind, "recovery_failed")

    def test_user_stop_between_server_stop_and_restart_prevents_launch(self):
        manager = ServerManager(Config())
        manager.owned = True
        manager.process = Mock()
        manager.process.poll.return_value = None
        stopped = threading.Event()
        manager.cancelled = stopped.is_set
        with patch.object(manager, "stop", side_effect=stopped.set), patch.object(manager, "prepare") as prepare:
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                manager.recover_timeout()
        prepare.assert_not_called()
        self.assertFalse(manager.recovering.is_set())

    def test_stop_emergency_and_exit_win_over_timeout(self):
        for kind in ("cancelled", "emergency_shutdown", "backend_exit"):
            client = self.client()
            controls = Controls()
            manager = ServerManager(client.cfg)
            client.inference_guard = lambda: _check_inference(controls, manager)
            client.recover_timeout = Mock()
            def post(*_):
                if kind == "cancelled": controls.stopped.set()
                else:
                    controls.safety_stop.set()
                    if kind == "emergency_shutdown": manager.emergency_shutdown.set()
                raise ModelError("stalled", kind="timeout")
            with patch.object(client, "_post_json", side_effect=post), patch("angie.model.log_memory") as logs:
                with self.assertRaises(ModelError) as caught:
                    client._chat("decision", DECISION_SCHEMA, "task")
            self.assertEqual(caught.exception.kind, kind)
            self.assertEqual(logs.call_args.kwargs["failure_kind"], kind)
            client.recover_timeout.assert_not_called()

    def test_result_retry_retains_original_after_image(self):
        client = self.client()
        client.probe = Mock(return_value={})
        client.recover_timeout = Mock(return_value=True)
        payloads = []
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "after.png"
            image.write_bytes(b"original after frame")
            def post(path, payload):
                if path.endswith("input_tokens"): return {"input_tokens": 100}
                payloads.append(json.loads(json.dumps(payload)))
                if len(payloads) == 1:
                    image.write_bytes(b"much later frame")
                    raise ModelError("stalled", kind="timeout")
                return completion(json.dumps(VALID_OBSERVATION))
            with patch.object(client, "_post_json", side_effect=post):
                self.assertEqual(client.observe(image, [], inference="result_observation"), VALID_OBSERVATION)
        self.assertEqual(payloads[0], payloads[1])

    def test_invalid_timeout_configuration(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError): Config(model_inference_timeout_seconds=value)

    def test_blocked_transport_cancelled_on_stop_and_emergency_without_restart(self):
        for emergency in (False, True):
            accepted, release = threading.Event(), threading.Event()
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_): pass
                def do_POST(self):
                    accepted.set()
                    release.wait(4)
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            server.daemon_threads = True
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = self.client(model_url=f"http://127.0.0.1:{server.server_port}")
            controls = Controls()
            manager = ServerManager(client.cfg)
            client.inference_guard = lambda: _check_inference(controls, manager)
            client.recover_timeout = Mock()
            def cancel():
                if accepted.wait(2):
                    # UI can acquire its mutex while the network is blocked.
                    with controls.lock:
                        if emergency:
                            manager.emergency_shutdown.set()
                            controls.safety_stop.set()
                        else: controls.stopped.set()
            canceller = threading.Thread(target=cancel, daemon=True)
            canceller.start()
            started = time.monotonic()
            try:
                with self.assertRaises(ModelError) as caught:
                    client._chat("decision", DECISION_SCHEMA, "task")
                self.assertEqual(caught.exception.kind, "emergency_shutdown" if emergency else "cancelled")
                self.assertLess(time.monotonic() - started, 3)
                client.recover_timeout.assert_not_called()
                self.assertIsNone(client._deadline)
            finally:
                release.set(); server.shutdown(); server.server_close()
                thread.join(2); canceller.join(2)

    def test_result_timeout_pauses_without_outcome_or_durable_learning(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "current.png"
            image = Image.new("RGB", (240, 160), "white")
            image.paste("black", (0, 0, 120, 160)); image.save(path)
            holder = {}
            class TestControls(Controls):
                def __init__(self, *args, **kw):
                    super().__init__(*args, **kw); holder["controls"] = self
            class Model:
                def __init__(self, _): self.last_call = {}
                def observe(self, *args):
                    if len(args) > 3 and args[3] == "result_observation":
                        self.last_call = {"failure_kind": "timeout", "parsed_response": None}
                        holder["controls"].stopped.set()  # End test after recording the pause.
                        raise ModelError("retry timed out", kind="timeout")
                    return {**VALID_OBSERVATION, "screen_type": "overworld", "summary": "Quiet room",
                            "interface_context": "overworld", "visible_text": ""}
                def decide(self, *_, **kwargs): return {**VALID_DECISION, "action": "UP", "frames": 6}
            class Emulator:
                def __init__(self, _): self.frame = 0
                def __enter__(self): return self
                def __exit__(self, *_): pass
                def capture(self): return path
                def status(self): return self.frame
                def wait_frames(self, n, cancelled=lambda: False): self.frame += n; return self.frame
                def act(self, *_): self.frame += 6; return self.frame
            with patch.object(cli, "DATA", root), patch.object(storage, "DATA", root), \
                 patch.object(cli, "rom_identity", return_value="test-game"), \
                 patch.object(cli, "Controls", TestControls), patch.object(cli, "ModelClient", Model), \
                 patch.object(cli, "EmulatorClient", Emulator), patch.object(cli, "ServerManager"), \
                 patch.object(cli, "Watchdog"), patch.object(cli.threading, "Thread"):
                self.assertEqual(cli.run(single=True), 0)
            events = storage.read_events(root / "memory/angie.sqlite3")
            turn = next(e for e in events if e["kind"] == "turn")
            self.assertEqual(turn["error"]["stage"], "result_observation")
            self.assertIsNone(turn.get("outcome"))
            self.assertEqual(turn["memory_writes"], [])
            self.assertFalse(turn["causal_evidence_eligible"])
            self.assertTrue(any(e.get("status") == "PAUSED" for e in events))

    def test_real_hung_and_trickling_requests_reaped_then_next_request_succeeds(self):
        release = threading.Event()
        mode = ["hang"]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.endswith("input_tokens"):
                    body = json.dumps({"input_tokens": 100}).encode()
                elif mode[0] == "hang":
                    release.wait(5)
                    return
                elif mode[0] == "trickle":
                    self.send_response(200)
                    self.send_header("Content-Length", "10000")
                    self.end_headers()
                    while not release.wait(.03):
                        try: self.wfile.write(b" "); self.wfile.flush()
                        except OSError: return
                    return
                else: body = json.dumps(completion(json.dumps(VALID_DECISION))).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = self.client(model_url=f"http://127.0.0.1:{server.server_port}",
                             model_timeout=2, model_inference_timeout_seconds=.6)
        children = []
        real_popen = subprocess.Popen
        def spawn(*args, **kw):
            child = real_popen(*args, **kw)
            children.append(child)
            return child
        try:
            for behavior in ("hang", "trickle"):
                mode[0] = behavior
                started = time.monotonic()
                with patch("angie.model.subprocess.Popen", side_effect=spawn), \
                     patch("angie.model.log_memory") as logs:
                    with self.assertRaises(ModelError) as caught:
                        client._chat("decision", DECISION_SCHEMA, "task")
                self.assertEqual(caught.exception.kind, "timeout")
                self.assertLess(time.monotonic() - started, 2)
                self.assertTrue(all(child.poll() is not None for child in children))
                self.assertEqual([c.args[0] for c in logs.call_args_list], ["inference_start", "inference_timeout"])
                self.assertIsNone(client._deadline)
            mode[0] = "ok"
            self.assertEqual(client._chat("decision", DECISION_SCHEMA, "task"), VALID_DECISION)
        finally:
            release.set()
            server.shutdown(); server.server_close(); thread.join(2)


if __name__ == "__main__": unittest.main()
