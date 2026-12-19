import json
import io
from contextlib import closing
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib import request, error

from angie import memory as storage
from angie import model as model_module
from angie import ui
from angie.cli import Controls
from angie import cli
from angie.config import Config


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, *_):
        return json.dumps(self.body).encode()


class ModelReasoningTests(unittest.TestCase):
    def setUp(self):
        self.model = model_module.ModelClient(Config())

    def chat(self, content, reasoning_content=None):
        message = {"content": content}
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content
        with patch.object(self.model, "_count_tokens", return_value=100), \
             patch.object(self.model, "_post_json", return_value={"choices": [{"message": message}]}):
            return self.model._chat("decision", model_module.DECISION_SCHEMA, "test")

    def test_structured_reasoning_is_emitted_and_preserved(self):
        self.chat('{"reasoning":"A visible prompt requests A.","action":"A","frames":2,"purpose":"test","commentary":"","confidence":0.5}')
        self.assertEqual(self.model.last_call["reasoning"], "A visible prompt requests A.")
        self.assertIn('"reasoning"', self.model.last_call["raw_model_response"])

    def test_think_block_and_optional_absence(self):
        self.chat('<think>Visible stairs could be traversable.</think>{"action":"UP","frames":6,"purpose":"test","commentary":"","reasoning":"","confidence":0.5}')
        self.assertEqual(self.model.last_call["reasoning"], "Visible stairs could be traversable.")
        self.chat('{"action":"WAIT","frames":2,"purpose":"test","commentary":"","reasoning":"","confidence":0.5}')
        self.assertIsNone(self.model.last_call["reasoning"])

    def test_malformed_response_keeps_raw_text(self):
        with self.assertRaises(model_module.ModelError):
            self.chat('<think>unfinished')
        self.assertEqual(self.model.last_call["raw_model_response"], '<think>unfinished')
        self.assertIsNotNone(self.model.last_call["latency_seconds"])

    def test_normal_logging_retains_bounded_truncation_excerpts(self):
        raw = "partial response " * 1000
        with patch.object(self.model, "_count_tokens", return_value=100), \
             patch.object(self.model, "_post_json", return_value={"choices": [{
                 "message": {"content": raw}, "finish_reason": "length"}]}):
            with self.assertRaises(model_module.ModelError):
                self.model._chat("result_observation", model_module.OBS_SCHEMA, "test", tokens=1400)
        with patch.dict("os.environ", {"ANGIE_TRACE_LOG": "0"}):
            logged = cli.model_log(self.model.last_call)
        self.assertNotIn("raw_model_response", logged)
        self.assertEqual(len(logged["attempts"]), 2)
        for attempt in logged["attempts"]:
            self.assertNotIn("raw_model_response", attempt)
            self.assertEqual(attempt["response_excerpt"]["characters"], len(raw))
            self.assertLessEqual(len(attempt["response_excerpt"]["start"]) +
                                 len(attempt["response_excerpt"]["end"]), 768)

    def test_reflection_sends_compact_evidence_only(self):
        events = [{"id": i, "observation": {"summary": "Stairs north", "visible_text": ""},
                   "executed_action": {"action": "UP", "frames": 6, "purpose": "Test stairs"},
                   "outcome": {"summary": "Still in room"},
                   "raw_model_response": "DEBUG_PAYLOAD" * 5000,
                   "decision_model": {"raw_model_response": "DEBUG_PAYLOAD" * 5000}}
                  for i in range(1, 9)]
        with patch.object(self.model, "_chat", return_value={"world": [], "self": [], "revisions": [], "episode": ""}) as chat:
            self.model.reflect(events, [])
        task = chat.call_args.args[2].messages()[1]["content"]
        self.assertNotIn("DEBUG_PAYLOAD", task)
        self.assertIn('"id": 8', task)
        self.assertIn("Still in room", task)
        self.assertLess(len(task), 20000)

    def test_http_error_includes_server_diagnostic(self):
        response = error.HTTPError("http://127.0.0.1:8080/v1/chat/completions", 400,
                                   "Bad Request", {}, io.BytesIO(b'{"error":"context too large"}'))
        with patch.object(self.model, "_count_tokens", return_value=100), \
             patch.object(self.model, "_post_json", side_effect=response):
            with self.assertRaisesRegex(model_module.ModelError, "decision HTTP 400.*context too large"):
                self.model._chat("decision", model_module.DECISION_SCHEMA, "test")
        self.assertIn("context too large", self.model.last_call["http_error_body"])


class StorageAndApiTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.patch_data = patch.object(storage, "DATA", self.root)
        self.patch_data.start()

    def tearDown(self):
        self.patch_data.stop()
        self.folder.cleanup()

    def test_additive_migration_reasoning_history_and_jsonl(self):
        db_path = self.root / "memory" / "angie.sqlite3"
        db_path.parent.mkdir()
        with closing(sqlite3.connect(db_path)) as db:
            db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL)")
            db.execute("INSERT INTO events(at,kind,payload) VALUES (?,?,?)",
                       ("2025-01-01", "turn", '{"observation":{"summary":"legacy"}}'))
            db.commit()
        store = storage.Memory()
        event_id = store.event("turn", {"observation": {"summary": "stairs"},
                                        "reasoning": "Stairs are visible; test them.",
                                        "executed_action": {"action": "UP"}, "result": None},
                               session_id="run-1", step_number=4)
        store.close()
        old, new = storage.read_events(db_path)
        self.assertEqual((old["id"], old["schema_version"], old["session_id"]), (1, 1, None))
        self.assertEqual((new["id"], new["schema_version"], new["step_number"]), (event_id, 3, 4))
        self.assertEqual(storage.read_events(db_path, session_id="run-1")[0]["reasoning"], "Stairs are visible; test them.")
        self.assertEqual(storage.read_events(db_path, legacy=True)[0]["observation"]["summary"], "legacy")
        self.assertEqual(json.loads((self.root / "logs" / "events.jsonl").read_text())["reasoning"],
                         "Stairs are visible; test them.")
        self.assertEqual(len(storage.read_sessions(db_path)), 2)

    def test_memory_rejection_is_visible(self):
        store = storage.Memory()
        ids = [store.event("turn", {"outcome": {"summary": "x"}}) for _ in range(3)]
        store.consolidate({"world": [], "self": [
            {"category": "button_function", "statement": "I think A opens a menu",
             "confidence": 0.7, "evidence_event_ids": ids}], "revisions": []}, set(ids))
        self.assertEqual(store.last_memory_activity[0]["operation"], "rejected")
        self.assertEqual(store.last_memory_activity[0]["reason"], "unsupported self category")
        store.close()

    def test_event_api_status_and_controls(self):
        store = storage.Memory()
        store.event("status", {"status": "RUNNING", "model": "local", "bridge": "connected"},
                    session_id="run-1", step_number=0)
        store.event("turn", {"observation": {"summary": "room"}, "reasoning": None,
                             "result": {"summary": "hall"}, "inference_latency_seconds": 0.2},
                    session_id="run-1", step_number=1)
        store.close()
        controls = Controls()
        server = ui.make_server(0, controls, "run-1")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with request.urlopen(base + "/") as response:
                self.assertIn(b"journal-mode", response.read())
            with request.urlopen(base + "/ui-extra.css") as response:
                self.assertIn(b"journal-card", response.read())
            with request.urlopen(base + "/api/events?session=run-1") as response:
                events = json.load(response)
            self.assertEqual(events[-1]["reasoning"], None)
            with request.urlopen(base + "/api/sessions") as response:
                self.assertEqual(json.load(response)[0]["session_id"], "run-1")
            with request.urlopen(base + "/api/status") as response:
                status = json.load(response)
            self.assertEqual((status["status"], status["step_number"], status["controls_available"]),
                             ("RUNNING", 1, True))
            body = json.dumps({"command": "pause"}).encode()
            req = request.Request(base + "/api/control", data=body, method="POST",
                                  headers={"Content-Type": "application/json", "Origin": base})
            with request.urlopen(req) as response:
                self.assertEqual(json.load(response)["status"], "PAUSED")
            self.assertTrue(controls.paused.is_set())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_standalone_monitor_memory_reset_buttons_use_cli_scopes(self):
        with patch.object(storage, "rom_identity", return_value="test-game"):
            store = storage.Memory("test-game")
            old_session = store.start_session()
            event_id = store.event("turn", {"outcome": {"summary": "door opened"}}, session_id=old_session)
            store.consolidate({"world": [{"subject": "door", "statement": "The door opened",
                                           "confidence": .7, "evidence_event_ids": [event_id]}],
                               "self": [], "revisions": []}, {event_id})
            store.close()
            server = ui.make_server(0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def post(scope, confirm="RESET", origin=base):
                body = json.dumps({"scope": scope, "confirm": confirm}).encode()
                return request.Request(base + "/api/memory/reset", data=body, method="POST",
                                       headers={"Content-Type": "application/json", "Origin": origin})

            try:
                with self.assertRaises(error.HTTPError) as denied:
                    request.urlopen(post("full", "wrong"))
                self.assertEqual(denied.exception.code, 400)
                with self.assertRaises(error.HTTPError) as denied:
                    request.urlopen(post("full", origin="http://other.example"))
                self.assertEqual(denied.exception.code, 403)
                with request.urlopen(post("session")) as response:
                    session = json.load(response)["result"]
                self.assertEqual(session["old_epoch"], session["new_epoch"])
                self.assertNotEqual(session["new_session_id"], old_session)
                with request.urlopen(base + "/api/memory/status") as response:
                    self.assertEqual(json.load(response)["active_learned"], 1)
                with request.urlopen(post("learned")) as response:
                    learned = json.load(response)["result"]
                self.assertEqual(learned["new_epoch"], 2)
                self.assertEqual(learned["old_session_id"], learned["new_session_id"])
                self.assertTrue(Path(learned["backup_path"]).is_file())
                with request.urlopen(post("full")) as response:
                    full = json.load(response)["result"]
                self.assertEqual(full["new_epoch"], 3)
                self.assertNotEqual(full["old_session_id"], full["new_session_id"])
                with request.urlopen(base + "/api/memory/status") as response:
                    self.assertEqual(json.load(response)["active_learned"], 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_live_monitor_queues_reset_until_safe_boundary(self):
        controls = Controls()
        controls.session_id = "run-1"
        server = ui.make_server(0, controls, "run-1")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        body = json.dumps({"scope": "full", "confirm": "RESET"}).encode()
        try:
            req = request.Request(base + "/api/memory/reset", data=body, method="POST",
                                  headers={"Content-Type": "application/json", "Origin": base})
            with request.urlopen(req) as response:
                self.assertEqual(response.status, 202)
                queued = json.load(response)
            self.assertEqual((queued["scope"], queued["status"]), ("full", "queued"))
            self.assertTrue(controls.paused.is_set())
            self.assertEqual(controls.wait_ready(), (True, False))
            pending = controls.take_memory_reset()
            self.assertEqual(pending["id"], queued["id"])
            controls.finish_memory_reset(pending, result={"new_epoch": 2})
            with request.urlopen(base + "/api/memory/reset-status?id=" + queued["id"]) as response:
                completed = json.load(response)
            self.assertEqual((completed["status"], completed["result"]["new_epoch"]), ("complete", 2))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_runtime_applies_queued_reset_before_next_input(self):
        capture = self.root / "current.png"
        from PIL import Image
        image = Image.new("RGB", (240, 160), "white")
        image.paste("black", (0, 0, 120, 160))
        image.save(capture)
        observation = {"screen_type": "overworld", "summary": "Quiet room", "player": "center",
                       "north": "wall", "south": "floor", "east": "wall", "west": "wall",
                       "landmarks_paths_exits": "", "interactables": "", "visible_text": "",
                       "selection_status": "", "uncertainties": ""}
        holder = {}

        class ResetControls(Controls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                holder["controls"] = self

            def finish_memory_reset(self, request, **kwargs):
                super().finish_memory_reset(request, **kwargs)
                if kwargs.get("result"):
                    self.command("s")

        class FakeModel:
            def __init__(self, _):
                self.last_call = {}
                self.observations = 0

            def observe(self, *_):
                self.observations += 1
                if self.observations == 1:
                    holder["old_session"] = holder["controls"].session_id
                    holder["controls"].queue_memory_reset("full")
                self.last_call = {"stage": "observation", "reasoning": None, "latency_seconds": 0.1}
                return dict(observation)

            def decide(self, *_, **kwargs):
                decision = {"action": "WAIT", "frames": 2, "purpose": "Observe", "commentary": "",
                            "reasoning": "Look at the room before moving.", "confidence": 0.7}
                self.last_call = {"stage": "decision", "reasoning": decision["reasoning"],
                                  "latency_seconds": 0.1}
                return decision

        class FakeEmulator:
            def __init__(self, _):
                self.frame = 0

            def status(self):
                return self.frame

            def wait_frames(self, count, cancelled=lambda: False):
                self.frame += count
                return self.frame

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def capture(self):
                return capture

            def act(self, *_):
                return 42

        with patch.object(cli, "DATA", self.root), patch.object(cli, "rom_identity", return_value="test-game"), \
             patch.object(cli, "Controls", ResetControls), patch.object(cli, "ModelClient", FakeModel), \
             patch.object(cli, "EmulatorClient", FakeEmulator), patch.object(cli, "ServerManager"), \
             patch.object(cli, "Watchdog"), patch.object(cli.threading, "Thread"):
            self.assertEqual(cli.run(single=True), 0)
        events = storage.read_events(self.root / "memory" / "angie.sqlite3")
        reset = next(event for event in events if event["kind"] == "memory_reset")
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertEqual((reset["scope"], reset["new_epoch"]), ("full", 2))
        self.assertEqual(turn["session_id"], reset["new_session_id"])
        self.assertNotEqual(turn["session_id"], holder["old_session"])
        self.assertEqual(turn["memory_epoch"], 2)
        self.assertEqual(turn["step_number"], 1)
        self.assertTrue((self.root / turn["capture"]).is_file())
        self.assertEqual(holder["controls"].memory_reset_status()["status"], "complete")

    @patch.object(cli, "rom_identity", return_value="synthetic-game")
    def test_mocked_turn_records_emitted_reasoning_and_captures(self, _identity):
        capture = self.root / "current.png"
        from PIL import Image
        image = Image.new("RGB", (240, 160), "white")
        image.paste("black", (0, 0, 120, 160))
        image.save(capture)
        observation = {"screen_type": "overworld", "summary": "Stairs north", "player": "center",
                       "north": "stairs", "south": "floor", "east": "wall", "west": "wall",
                       "landmarks_paths_exits": "stairs", "interactables": "", "visible_text": "",
                       "selection_status": "", "uncertainties": "stairs untested"}

        class FakeModel:
            def __init__(self, _):
                self.last_call = {}

            def health(self):
                return True

            def observe(self, *_):
                self.last_call = {"stage": "observation", "raw_model_response": json.dumps(observation),
                                  "parsed_response": observation, "reasoning": None, "latency_seconds": 0.1}
                return dict(observation)

            def decide(self, *_, **kwargs):
                result = {"action": "UP", "frames": 6, "purpose": "Test stairs", "commentary": "",
                          "reasoning": "The visible stairs are an unexplored route.", "confidence": 0.7}
                self.last_call = {"stage": "decision", "raw_model_response": json.dumps(result),
                                  "parsed_response": result, "reasoning": result["reasoning"],
                                  "latency_seconds": 0.2}
                return result

            def reflect(self, *_):
                self.last_call = {"stage": "reflection", "http_error_body": "context too large",
                                  "raw_model_response": None, "latency_seconds": 0.01}
                raise model_module.ModelError("reflection HTTP 400: context too large")

        class FakeEmulator:
            def __init__(self, _):
                self.frame = 0

            def status(self):
                return self.frame

            def wait_frames(self, count, cancelled=lambda: False):
                self.frame += count
                return self.frame

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def capture(self):
                return capture

            def act(self, *_):
                return 42

        with patch.object(cli, "DATA", self.root), patch.object(cli, "Config", lambda: Config(reflection_interval=1)), \
             patch.object(cli, "ModelClient", FakeModel), \
             patch.object(cli, "EmulatorClient", FakeEmulator), patch.object(cli, "ServerManager"), \
             patch.object(cli, "Watchdog"), patch.object(cli.threading, "Thread"):
            self.assertEqual(cli.run(single=True), 0)
        all_events = storage.read_events(self.root / "memory" / "angie.sqlite3")
        turns = [event for event in all_events if event["kind"] == "turn"]
        self.assertEqual(len(turns), 1)
        turn = turns[0]
        self.assertEqual(turn["reasoning"], "The visible stairs are an unexplored route.")
        self.assertEqual(turn["executed_action"]["action"], "UP")
        self.assertTrue((self.root / turn["capture"]).exists())
        self.assertTrue((self.root / turn["result_capture"]).exists())
        reflection_errors = [event for event in all_events if event["kind"] == "error" and event.get("stage") == "reflection"]
        self.assertEqual(len(reflection_errors), 1)
        self.assertFalse(any(event.get("status") == "PAUSED" for event in all_events))


if __name__ == "__main__":
    unittest.main()

