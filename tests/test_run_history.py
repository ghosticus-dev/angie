import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch
from urllib import request, error

from angie import cli, memory as storage, ui
from angie.config import Config
from test_temporal import FakeEmulator, picture, choice


class RunHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data_patch = patch.object(storage, "DATA", self.root)
        self.data_patch.start()
        self.store = storage.Memory("game-a")
        self.target = self.store.start_session()
        self.old_id = self.store.event("turn", {"observation": {"summary": "Old room"},
                    "outcome": {"summary": "Old room"}, "executed_action": choice("UP")},
                    session_id=self.target, step_number=7)
        self.store.event("decision_cancelled", {}, session_id=self.target, step_number=9)
        self.store.start_session()

    def tearDown(self):
        self.store.close()
        self.data_patch.stop()
        self.temp.cleanup()

    def test_session_summary_and_resume_preserve_journal_and_numbering(self):
        sessions = storage.read_sessions(self.store.db_path)
        self.assertEqual(sessions[0]["summary"], "Old room")
        self.assertEqual(sessions[0]["last_step"], 9)
        self.assertEqual(self.store.resume_session(self.target), 9)
        self.assertEqual(self.store.recent_completed_turns()[0]["id"], self.old_id)
        self.assertEqual(self.store.completed_turn_count(), 1)
        self.assertEqual(self.store.session_id, self.target)

    def test_cross_game_reset_unknown_and_invalid_runs_cannot_resume(self):
        for target in ("legacy", "../outside", "f" * 32, None):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.store.resume_session(target)
        with patch.object(self.store, "game_id", "game-b"), self.assertRaises(ValueError):
            self.store.resume_session(self.target)
        self.store.reset("learned", backup=False)
        with self.assertRaisesRegex(ValueError, "earlier memory reset"):
            self.store.resume_session(self.target)
        self.assertTrue(storage.read_events(self.store.db_path, session_id=self.target))

    def test_switch_request_blocks_play_and_memory_reset_until_boundary(self):
        controls = cli.Controls(paused=True)
        state = controls.queue_session_resume(self.target)
        self.assertEqual(controls.wait_ready(), (True, False))
        self.assertEqual(controls.command("p"), "PAUSED")
        self.assertEqual(controls.command("s"), "PAUSED")
        with self.assertRaises(ValueError):
            controls.queue_memory_reset("full")
        pending = controls.take_session_resume()
        self.assertEqual(pending["id"], state["id"])
        controls.finish_session_resume(pending, result={"status": "PAUSED"})
        self.assertEqual(controls.command("p"), "RUNNING")
        controls.queue_session_resume(self.target)
        controls.command("q")
        controls.fail_pending_memory_reset()
        self.assertEqual(controls.session_resume_status()["status"], "failed")

    def test_api_resume_is_same_origin_live_only_and_queued(self):
        controls = cli.Controls()
        server = ui.make_server(0, controls)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        def post(target, origin=base):
            return request.Request(base + "/api/session/resume", data=json.dumps({"session_id": target}).encode(),
                headers={"Content-Type": "application/json", "Origin": origin})
        try:
            with patch.object(storage, "rom_identity", return_value="game-a"):
                for target, origin, expected in ((self.target, "http://other.example", 403),
                                                 ("f" * 32, base, 400)):
                    with self.assertRaises(error.HTTPError) as denied:
                        request.urlopen(post(target, origin))
                    self.assertEqual(denied.exception.code, expected)
                with request.urlopen(post(self.target)) as response:
                    self.assertEqual(response.status, 202)
                    state = json.load(response)
                self.assertTrue(controls.paused.is_set())
                with request.urlopen(base + "/api/session/resume-status?id=" + state["id"]) as response:
                    self.assertEqual(json.load(response)["status"], "queued")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)
        standalone = ui.make_server(0)
        thread = threading.Thread(target=standalone.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{standalone.server_port}"
            req = request.Request(base + "/api/session/resume", data=b'{}',
                                  headers={"Content-Type": "application/json", "Origin": base})
            with self.assertRaises(error.HTTPError) as denied:
                request.urlopen(req)
            self.assertEqual(denied.exception.code, 404)
        finally:
            standalone.shutdown()
            standalone.server_close()
            thread.join(2)

    def test_start_paused_never_captures_or_infers_before_ready(self):
        self.run_runtime(stop_while_paused=True)

    def test_cli_defaults_to_paused_with_explicit_autoplay_option(self):
        for args, paused in ((["run", "--ui"], True), (["run", "--paused"], True),
                             (["run", "--autoplay"], False)):
            with self.subTest(args=args), patch.object(cli.sys, "argv", ["angie", *args]), \
                 patch.object(cli, "run", return_value=0) as run:
                self.assertEqual(cli.main(), 0)
                self.assertEqual(run.call_args.kwargs["start_paused"], paused)

    def test_continue_run_refreshes_current_state_and_reuses_journal(self):
        model, emulator, events = self.run_runtime(switch=True)
        turn = next(e for e in reversed(events) if e["kind"] == "turn")
        self.assertEqual(turn["session_id"], self.target)
        self.assertEqual(turn["step_number"], 10)
        self.assertEqual(turn["observation"]["summary"], "Current room")
        self.assertTrue(any(e["kind"] == "session_resumed" and e["game_state"] == "current" for e in events))
        self.assertEqual(model.decide.call_args.args[2][0]["id"], self.old_id)
        self.assertEqual(emulator.actions, ["A"])

    def run_runtime(self, stop_while_paused=False, switch=False):
        test = self
        emulator = FakeEmulator(self.root / "current.png", [picture()] * 30)
        model = Mock(last_call={})
        screen = {"screen_type": "dialogue", "interface_context": "dialogue", "state_context": "npc_dialogue",
                  "summary": "Current room", "visible_text": "Hello", "dialogue_text_status": "complete",
                  "continuation_marker_visible": True}
        model.observe.return_value = screen
        model.decide.return_value = choice("A")
        class TestControls(cli.Controls):
            ready_calls = 0
            def wait_ready(self):
                self.ready_calls += 1
                test.assertTrue(self.paused.is_set())
                test.assertEqual(emulator.captures, 0)
                test.assertEqual(emulator.waits, [])
                model.observe.assert_not_called()
                model.decide.assert_not_called()
                if stop_while_paused:
                    self.command("q")
                elif switch and self.ready_calls == 1:
                    self.queue_session_resume(test.target)
                else:
                    if switch:
                        test.assertEqual(self.session_id, test.target)
                        test.assertEqual(self.session_resume_status()["status"], "complete")
                    self.command("s")
                return super().wait_ready()
        cfg = replace(Config(), settle_min_frames=2, settle_max_frames=20,
                      bootstrap_min_frames=2, bootstrap_max_frames=20,
                      settle_sample_frames=2, settle_stable_samples=2)
        with patch.object(cli, "DATA", self.root), patch.object(cli, "rom_identity", return_value="game-a"), \
             patch.object(cli, "Controls", TestControls), patch.object(cli, "ModelClient", return_value=model), \
             patch.object(cli, "EmulatorClient", return_value=emulator), patch.object(cli, "ServerManager"), \
             patch.object(cli, "Watchdog"), patch.object(cli.threading, "Thread"):
            self.assertEqual(cli._run_locked(cfg, True, False, 8766, start_paused=True), 0)
        if stop_while_paused:
            model.observe.assert_not_called()
            self.assertEqual(emulator.actions, [])
        return model, emulator, storage.read_events(self.store.db_path, limit=200)


if __name__ == "__main__":
    unittest.main()
