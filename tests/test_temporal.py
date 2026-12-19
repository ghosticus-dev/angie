import json
import sqlite3
from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from PIL import Image

from angie.config import Config
from angie.emulator import EmulatorClient
from angie.interaction import action_effect
from angie.navigation import validate_navigation
from angie.structured import OBS_SCHEMA, SPECS, normalize_observation
from angie.temporal import capture, freshness, stabilize, ineffective_actions
from angie import cli, memory as storage


def picture(color="white"):
    image = Image.new("RGB", (240, 160), color)
    image.paste("black", (0, 0, 120, 160))
    return image


def animated_title(color="red"):
    image = picture()
    image.paste(color, (150, 60, 200, 100))
    return image


def choice(action="A"):
    return {"action": action, "frames": 2, "purpose": "Advance text", "confidence": .6,
            "reasoning": "Read the page", "commentary": ""}


class FakeEmulator:
    def __init__(self, path, images):
        self.path, self.images = path, images
        self.frame = 0
        self.captures = 0
        self.waits = []
        self.actions = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def status(self):
        return self.frame

    def capture(self):
        self.images[min(self.captures, len(self.images) - 1)].save(self.path)
        self.captures += 1
        return self.path

    def wait_frames(self, frames, cancelled=lambda: False):
        if cancelled():
            raise RuntimeError("cancelled")
        self.waits.append(frames)
        self.frame += frames
        return self.frame

    def act(self, action, frames):
        self.actions.append(action)
        self.frame += frames
        return self.frame


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = Config(settle_min_frames=2, settle_max_frames=20, settle_sample_frames=2,
                          settle_stable_samples=2, bootstrap_min_frames=2, bootstrap_max_frames=20,
                          animation_min_frames=8)

    def tearDown(self):
        self.tmp.cleanup()

    def emulator(self, images):
        return FakeEmulator(self.root / "current.png", images)

    def test_normalization_at_parse_preserves_visible_prose(self):
        value = {k: False if v["type"] == "boolean" else "NONE"
                 for k, v in OBS_SCHEMA["properties"].items()}
        value.update(screen_type="other", interface_context="unknown", state_context="unknown",
                     dialogue_text_status="unknown", player_facing="unknown",
                     summary="NONE.", visible_text="NONE", entered_text="N/A",
                     north="None", current_selection="null", button_hints="nil")
        normalized = SPECS["observation"].parse(json.dumps(value))
        for key in ("entered_text", "north", "current_selection", "button_hints", "visible_options"):
            self.assertEqual(normalized[key], "")
        self.assertEqual(normalized["visible_text"], "NONE")
        self.assertEqual(normalized["summary"], "NONE.")
        self.assertEqual(normalize_observation({"entered_text": "NONE."})["entered_text"], "NONE.")

    def test_wait_transient_and_bounded_static_escape(self):
        for state in ({"summary": "Blank white screen", "screen_type": "other"},
                      {"state_context": "tutorial_text", "summary": "Incomplete text box"},
                      {"interface_context": "unknown", "visible_options": ""}):
            self.assertEqual(validate_navigation(state, choice("WAIT"), [], {})["action"], "WAIT")
            self.assertNotEqual(validate_navigation(state, choice("WAIT"), [], {},
                                                    wait_count=3)["action"], "WAIT")
        state = {"state_context": "tutorial_text", "visible_text": "Page"}
        self.assertNotEqual(validate_navigation(state, choice("WAIT"), [], {})["action"], "WAIT")

    def test_reclassification_is_not_progress_with_or_without_pixels(self):
        before = {"interface_context": "other", "state_context": "other", "visible_text": "page"}
        after = {**before, "interface_context": "dialogue", "state_context": "tutorial_text"}
        for difference in (None, 0):
            effect = action_effect(before, after, choice(), difference)
            self.assertEqual(effect["observed_effect"], "observation_reclassified")
            self.assertFalse(effect["progress"])
        effect = action_effect(before, {**after, "visible_text": "different OCR"}, choice(), 0)
        self.assertFalse(effect["progress"])

    def test_fresh_and_stale_images_are_independent_of_shared_capture_path(self):
        emulator = self.emulator([picture(), picture(), picture("red")])
        original = capture(emulator)
        emulator.frame += 500
        _, fresh = freshness(emulator, original, self.cfg)
        self.assertTrue(fresh["input_fresh"])
        _, stale = freshness(emulator, original, self.cfg)
        self.assertFalse(stale["input_fresh"])
        self.assertEqual(stale["frames_elapsed_during_inference"], 500)




    def test_animation_span_timeout_fails_closed(self):
        cfg = replace(self.cfg, animation_min_frames=120, settle_max_seconds=.000001)
        emulator = self.emulator([picture()])
        original = stabilize(emulator, cfg, sample_animation=True)
        self.assertFalse(original.diagnostics["stable"])
        self.assertTrue(original.diagnostics["timeout"])
        self.assertIsNone(original.native_animation_mask)

    def test_idle_menu_colors_are_fresh_for_navigation_and_confirmation(self):
        first = picture()
        first.paste("red", (150, 60, 158, 68))
        blink = first.copy()
        blink.paste("blue", (150, 60, 158, 68))
        for context in ("menu", "inventory", "confirmation", "grid", "tabs", "text_entry"):
            for action in ("DOWN", "A", "B", "START"):
                with self.subTest(context=context, action=action):
                    emulator = self.emulator([first, blink] * 20)
                    original = stabilize(emulator, self.cfg, sample_animation=True)
                    _, check = freshness(emulator, original, self.cfg,
                                         {"interface_context": context}, choice(action))
                    self.assertTrue(check["input_fresh"])
                    self.assertTrue(check["selection_animation_tolerated"])

    def test_runtime_samples_menu_after_initial_discard_then_sends_confirmation(self):
        first = picture()
        first.paste("red", (150, 60, 158, 68))
        blink = first.copy()
        blink.paste("blue", (150, 60, 158, 68))
        screen = {"screen_type": "menu", "interface_context": "menu", "state_context": "menu",
                  "summary": "Party choices", "visible_options": "SUMMARY SWITCH CANCEL",
                  "current_selection": "SUMMARY"}
        emulator, events = self.runtime([first, blink] * 40, input_observation=screen)
        self.assertEqual(emulator.actions, ["A"])
        # Bootstrap has no interface classification yet. Its first discard
        # must lead to sampled menu animation, rather than repeated retries.
        self.assertEqual(sum(event["kind"] == "stale_decision" for event in events), 1)
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertTrue(turn["input_fresh"])
        self.assertTrue(turn["selection_animation_tolerated"])

    def test_sampled_menu_animation_does_not_hide_new_colors_or_new_pixels(self):
        first = picture()
        first.paste("red", (150, 60, 158, 68))
        blink = first.copy()
        blink.paste("blue", (150, 60, 158, 68))
        emulator = self.emulator([first, blink] * 20)
        original = stabilize(emulator, self.cfg, sample_animation=True)
        new_color = first.copy()
        new_color.paste("green", (150, 60, 158, 68))
        new_pixels = blink.copy()
        new_pixels.paste("black", (160, 60, 168, 68))
        for current in (new_color, new_pixels, picture("green")):
            for action in ("DOWN", "A"):
                with self.subTest(action=action, current=current):
                    emulator.images = [current]
                    _, check = freshness(emulator, original, self.cfg,
                                         {"interface_context": "menu"}, choice(action))
                    self.assertFalse(check["input_fresh"])
                    self.assertFalse(check["selection_animation_tolerated"])

    def test_menu_animation_exception_requires_stability_and_nontransient_context(self):
        first = picture()
        first.paste("red", (150, 60, 158, 68))
        blink = first.copy()
        blink.paste("blue", (150, 60, 158, 68))
        for observation, stable in (({"interface_context": "menu"}, False),
                                    ({"interface_context": "menu", "summary": "Fading menu"}, True),
                                    ({"interface_context": "battle"}, True)):
            emulator = self.emulator([first, blink] * 20)
            original = stabilize(emulator, self.cfg, sample_animation=True)
            original.diagnostics["stable"] = stable
            _, check = freshness(emulator, original, self.cfg, observation, choice("DOWN"))
            self.assertFalse(check["input_fresh"])
            self.assertFalse(check["selection_animation_tolerated"])

    def test_title_animation_allows_start_but_not_a_new_scene(self):
        title = {"screen_type": "other", "explicit_current_prompt": "PRESS START"}
        emulator = self.emulator([animated_title("red"), animated_title("blue")] * 20)
        original = stabilize(emulator, self.cfg)
        self.assertFalse(original.diagnostics["stable"])
        self.assertIsNotNone(original.animation_mask)
        _, check = freshness(emulator, original, self.cfg, title, choice("START"))
        self.assertTrue(check["input_fresh"])
        self.assertTrue(check["animation_tolerated"])
        emulator.images = [picture("green")]
        _, changed = freshness(emulator, original, self.cfg, title, choice("START"))
        self.assertFalse(changed["input_fresh"])

    def test_animation_exception_does_not_hide_dialogue_or_movement(self):
        emulator = self.emulator([animated_title("red"), animated_title("blue")] * 20)
        original = stabilize(emulator, self.cfg)
        _, check = freshness(emulator, original, self.cfg,
                              {"screen_type": "dialogue", "explicit_current_prompt": "PRESS START"}, choice("START"))
        self.assertFalse(check["input_fresh"])
        emulator.captures -= 1
        _, check = freshness(emulator, original, self.cfg,
                              {"screen_type": "other", "explicit_current_prompt": "PRESS START"}, choice("UP"))
        self.assertFalse(check["input_fresh"])

    def test_broad_animation_cannot_mask_a_scene_transition(self):
        emulator = self.emulator([picture("red"), picture("blue")] * 20)
        original = stabilize(emulator, self.cfg)
        self.assertIsNone(original.animation_mask)

    def test_reclassified_identical_pixels_block_executed_button_without_learning(self):
        original = capture(self.emulator([picture()]))
        result = self.root / "result.png"
        picture().save(result)
        event = {"result_capture": "result.png", "input_fresh": True, "result_stable": True,
                 "input_stabilization": {"stable": True}, "visual_difference": 0,
                 "executed_action": {"action": "B"}, "proposed_action": {"action": "A"},
                 "observed_effect": "observation_reclassified", "causal_evidence_eligible": False}
        self.assertEqual(ineffective_actions(original, [event, event], self.cfg, self.root), {"B": 2})
        self.assertEqual(ineffective_actions(original, [event, {**event, "executed_action": None}], self.cfg, self.root), {})
        self.assertEqual(ineffective_actions(original, [event, {**event, "result_stable": False}], self.cfg, self.root), {})
        picture("red").save(result)
        self.assertEqual(ineffective_actions(original, [event, event], self.cfg, self.root), {})

    def test_runtime_help_executes_model_a_instead_of_back_fallback(self):
        screen = {"screen_type": "menu", "interface_context": "menu", "state_context": "help_topic_list",
                  "summary": "Controls page", "visible_options": "CONTROLS", "current_selection": "CONTROLS",
                  "visible_text": "CONTROLS\nNEXT\nButtons will be explained."}
        emulator, events = self.runtime([picture()] * 20, input_observation=screen)
        self.assertEqual(emulator.actions, ["A"])
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertFalse(turn["validation_result"]["overridden"])

    def test_runtime_keyboard_missing_options_executes_right_not_a(self):
        screen = {"screen_type": "other", "interface_context": "text_entry", "state_context": "name_entry",
                  "summary": "Keyboard", "current_selection": "A", "selection_status": "highlighted",
                  "visible_options": "", "entered_text": "A", "visible_text": "YOUR NAME? A"}
        emulator, events = self.runtime([picture()] * 40, input_observation=screen,
                                        decision={**choice("RIGHT"), "purpose": "Move keyboard cursor"})
        self.assertEqual(emulator.actions, ["RIGHT"])
        turn = next(e for e in events if e["kind"] == "turn")
        self.assertFalse(turn["validation_result"]["overridden"])

    def test_runtime_waits_for_readable_dialogue_then_retains_its_information(self):
        before = {"screen_type": "dialogue", "interface_context": "dialogue", "state_context": "npc_dialogue",
                  "summary": "A sentence is filling the box", "visible_text": "The northern gate leads",
                  "visible_options": "The northern gate leads", "current_selection": "The northern gate leads",
                  "dialogue_text_status": "typing", "continuation_marker_visible": False}
        after = {**before, "visible_text": "The northern gate leads to a village.",
                 "summary": "A completed page", "visible_options": "", "current_selection": "",
                 "dialogue_text_status": "complete", "continuation_marker_visible": True}
        emulator, events = self.runtime([picture()] * 20, input_observation=before,
                                        result_observation=after, decision=choice("B"))
        self.assertEqual(emulator.actions, ["WAIT"])
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertFalse(turn["causal_evidence_eligible"])
        self.assertTrue(turn["memory_writes"])
        self.assertEqual(turn["memory_writes"][0]["statement"], "The game says: The northern gate leads to a village.")

    def test_runtime_checks_loop_guard_after_navigation_substitution(self):
        screen = {"screen_type": "menu", "interface_context": "menu", "state_context": "help_article",
                  "summary": "Help", "visible_options": "", "current_selection": "",
                  "visible_text": "HELP\nCONTROLS"}
        with patch.object(cli, "likely_loop", side_effect=lambda observation, decision, recent: decision["action"] == "B") as guard:
            emulator, events = self.runtime([picture()] * 20, input_observation=screen, decision=choice("RIGHT"))
        self.assertEqual([call.args[1]["action"] for call in guard.call_args_list], ["B", "A"])
        self.assertEqual(emulator.actions, ["A"])
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertEqual(turn["loop_guard"]["blocked_actions"]["B"], 2)

    def test_runtime_executes_dpad_in_modal_help_menu(self):
        screen = {"screen_type": "menu", "interface_context": "menu", "state_context": "help_topic_list",
                  "summary": "Help choices", "visible_options": "CONTROLS\nEXIT",
                  "current_selection": "CONTROLS", "visible_text": "HELP\nCONTROLS\nEXIT",
                  "is_modal": True}
        after = {**screen, "current_selection": "EXIT"}
        emulator, events = self.runtime([picture()] * 20, input_observation=screen,
                                        result_observation=after,
                                        decision={**choice("DOWN"), "purpose": "Move cursor to EXIT"})
        self.assertEqual(emulator.actions, ["DOWN"])
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertEqual(turn["executed_action"]["frames"], 6)
        self.assertFalse(turn["validation_result"]["overridden"])

    def test_unstable_result_waits_for_consecutive_stable_samples(self):
        emulator = self.emulator([picture(), picture("red"), picture("blue"), picture("blue"), picture("blue")])
        result = stabilize(emulator, self.cfg)
        self.assertTrue(result.diagnostics["stable"])
        self.assertEqual(result.diagnostics["samples"], 5)
        self.assertEqual(sum(emulator.waits), 10)

    def test_settling_and_blank_bootstrap_stop_at_frame_budget(self):
        emulator = self.emulator([picture("red"), picture("blue")] * 20)
        result = stabilize(emulator, self.cfg)
        self.assertFalse(result.diagnostics["stable"])
        self.assertEqual(sum(emulator.waits), 20)
        blank = self.emulator([Image.new("RGB", (240, 160), "white")])
        result = stabilize(blank, self.cfg, bootstrap=True)
        self.assertTrue(result.diagnostics["blank"])
        self.assertTrue(result.diagnostics["timeout"])
        self.assertEqual(sum(blank.waits), 20)

    def test_wall_clock_budget_and_cancellation(self):
        emulator = self.emulator([picture()])
        with patch("angie.temporal.time.monotonic", side_effect=[0, 1, 10, 10]):
            result = stabilize(emulator, self.cfg)
        self.assertTrue(result.diagnostics["timeout"])
        self.assertEqual(sum(emulator.waits), 2)
        with self.assertRaises(RuntimeError):
            stabilize(emulator, self.cfg, cancelled=lambda: True)

    def test_logical_frame_wait_chunks_without_controller_input(self):
        emulator = EmulatorClient(Config())
        with patch.object(emulator, "status", return_value=100), patch.object(emulator, "act", return_value=142) as act:
            self.assertEqual(emulator.wait_frames(42), 142)
            self.assertEqual([call.args for call in act.call_args_list],
                             [("WAIT", 12), ("WAIT", 12), ("WAIT", 12), ("WAIT", 6)])
        for invalid in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                emulator.wait_frames(invalid)

    def test_untrusted_events_cannot_teach_direct_or_reflected_controls(self):
        before = {"interface_context": "dialogue", "state_context": "tutorial_text", "visible_text": "Page one"}
        after = {**before, "visible_text": "Page two"}
        with patch.object(storage, "DATA", self.root):
            store = storage.Memory("test")
            try:
                ids = [store.event("turn", {"observation": before, "outcome": after,
                        "executed_action": choice(), **flags}) for flags in
                       ({"causal_evidence_eligible": False}, {"input_fresh": False},
                        {"result_stable": False}, {"stale_decision": True},
                        {"observed_effect": "observation_reclassified"})]
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM action_evidence").fetchone()[0], 0)
                self.assertEqual(store.controls(), [])
                claim = {"type": "semantic", "subject": "Button A", "statement": "A advances text",
                         "confidence": .8, "evidence_event_ids": ids}
                self.assertEqual(store.consolidate({"world": [claim], "self": [], "revisions": []}, set(ids)), (0, 0))
            finally:
                store.close()

    def runtime(self, images, result_observation=None, input_observation=None, decision=None, verification=None,
                result_client=None, decision_client=None, single=True, stop_after_decisions=None, refresh_observation=None):
        emulator = self.emulator(images)
        observation = {"screen_type": "dialogue", "interface_context": "dialogue",
                       "state_context": "npc_dialogue", "summary": "Page", "visible_text": "Page one"}
        observation = input_observation or observation
        decision_history = []
        observation_history = []
        holder = {}
        class RuntimeControls(cli.Controls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                holder["controls"] = self
        class Model:
            last_call = {}
            def __init__(self, _): self.has_result = False
            def observe(self, *args):
                observation_history.append(args[-1] if isinstance(args[-1], str) else "observation")
                if args[-1] == "result_observation" and result_client is not None:
                    try:
                        return result_client.observe(*args)
                    finally:
                        self.last_call = result_client.last_call
                if args[-1] == "result_observation":
                    self.has_result = True
                elif self.has_result and refresh_observation is not None:
                    return dict(refresh_observation)
                return dict(result_observation if args[-1] == "result_observation" and result_observation else observation)
            def decide(self, *args, **kwargs):
                decision_history.append(args[2])
                if stop_after_decisions and len(decision_history) >= stop_after_decisions:
                    holder["controls"].stopped.set()
                    self.stopped_observation = dict(args[0])
                    holder["stopped_observation"] = self.stopped_observation
                if decision_client is not None:
                    try:
                        return decision_client.decide(*args, **kwargs)
                    finally:
                        self.last_call = decision_client.last_call
                return decision or choice()
            def verify_selection(self, *args):
                if verification is None:
                    raise AssertionError("Unexpected selection verification")
                return verification
        with patch.object(storage, "DATA", self.root), patch.object(cli, "DATA", self.root), \
             patch.object(cli, "Config", return_value=self.cfg), \
             patch.object(cli, "rom_identity", return_value="test"), \
             patch.object(cli, "ModelClient", Model), patch.object(cli, "EmulatorClient", return_value=emulator), \
             patch.object(cli, "Controls", RuntimeControls), \
             patch.object(cli, "ServerManager"), patch.object(cli, "Watchdog"), \
             patch.object(cli.threading, "Thread"):
            self.assertEqual(cli.run(single=single, start_paused=False), 0)
        self.runtime_decision_history = decision_history
        self.runtime_observation_history = observation_history
        self.runtime_stopped_observation = holder.get("stopped_observation")
        return emulator, storage.read_events(self.root / "memory" / "angie.sqlite3")

    def test_runtime_confirms_name_after_start_without_another_model_decision(self):
        screen = {"screen_type": "menu", "interface_context": "text_entry", "state_context": "name_entry",
                  "text_entry_visible": True, "summary": "Naming keyboard", "entered_text": "Angie",
                  "current_selection": "e", "selection_status": "highlighted"}
        unreadable = {**screen, "current_selection": "", "selection_status": "unknown"}
        emulator, events = self.runtime([picture()] * 80, input_observation=screen,
            result_observation=unreadable, decision={**choice("START"), "purpose": "Select OK to finish name"},
            single=False, stop_after_decisions=2)
        self.assertEqual(emulator.actions, ["START", "A"])
        turns = [e for e in events if e["kind"] == "turn" and e.get("executed_action")]
        self.assertEqual(turns[1]["decision_model"]["source"], "name_confirmation")
        self.assertEqual(turns[1]["inference_latency_seconds"], 0)
        self.assertEqual(self.runtime_observation_history.count("result_observation"), 2)

    def test_runtime_does_not_confirm_after_keyboard_closes(self):
        screen = {"screen_type": "menu", "interface_context": "text_entry", "state_context": "name_entry",
                  "text_entry_visible": True, "summary": "Naming keyboard", "entered_text": "Angie",
                  "current_selection": "e", "selection_status": "highlighted"}
        closed = {"screen_type": "dialogue", "interface_context": "dialogue", "state_context": "npc_dialogue",
                  "text_entry_visible": False, "summary": "Name accepted", "visible_text": "Angie!"}
        emulator, _ = self.runtime([picture()] * 80, input_observation=screen, result_observation=closed,
            decision={**choice("START"), "purpose": "Select OK to finish name"},
            single=False, stop_after_decisions=2)
        self.assertEqual(emulator.actions, ["START"])

    def test_runtime_retries_discarded_name_confirmation_without_model_navigation(self):
        screen = {"screen_type": "menu", "interface_context": "text_entry", "state_context": "name_entry",
                  "text_entry_visible": True, "summary": "Naming keyboard", "entered_text": "Angie",
                  "current_selection": "e", "selection_status": "highlighted"}
        unreadable = {**screen, "current_selection": "", "selection_status": "unknown"}
        calls = []
        def check(*args):
            current, fresh = freshness(*args)
            calls.append(args[-1]["action"])
            if len(calls) == 2:
                fresh["input_fresh"] = False
            return current, fresh
        with patch.object(cli, "freshness", side_effect=check):
            emulator, events = self.runtime([picture()] * 80, input_observation=screen,
                result_observation=unreadable,
                decision={**choice("START"), "purpose": "Select OK to finish name"},
                single=False, stop_after_decisions=2)
        self.assertEqual(calls, ["START", "A", "A"])
        self.assertEqual(emulator.actions, ["START", "A"])
        self.assertEqual(sum(e["kind"] == "stale_decision" for e in events), 1)
        turns = [e for e in events if e["kind"] == "turn" and e.get("executed_action")]
        self.assertEqual(turns[1]["decision_model"]["source"], "name_confirmation")


    def test_runtime_executes_sequence_with_one_decision_and_separate_outcomes(self):
        screen = {"screen_type": "overworld", "interface_context": "overworld", "state_context": "overworld",
                  "summary": "Open route", "visible_text": "", "player": "At path"}
        sequence = ["UP", "LEFT", "LEFT", "DOWN", "RIGHT"]
        effect = {"interface_context": "overworld", "observed_effect": "scene_changed", "progress": True}
        with patch.object(cli, "action_effect", side_effect=lambda before, after, decision, *args:
                          {**effect, "action": decision["action"]}):
            emulator, events = self.runtime([picture()] * 120, input_observation=screen,
                decision={**choice("UP"), "purpose": "Move along path", "sequence": sequence},
                single=False, stop_after_decisions=2)
        self.assertEqual(emulator.actions, sequence)
        self.assertEqual(len(self.runtime_decision_history), 2)  # second decision stops before input
        turns = [e for e in events if e["kind"] == "turn" and e.get("executed_action")]
        self.assertEqual([e["executed_action"]["action"] for e in turns], sequence)
        self.assertEqual([e["macro"]["press_index"] for e in turns], [1, 2, 3, 4, 5])
        self.assertEqual([e["macro"]["remaining"] for e in turns], [sequence[i:] for i in range(1, 6)])
        self.assertTrue(all("sequence" not in e["executed_action"] for e in turns))
        self.assertEqual(self.runtime_observation_history.count("result_observation"), 5)
        self.assertTrue(all(e["inference_latency_seconds"] == 0 for e in turns[1:]))

    def test_runtime_macro_replans_after_no_progress(self):
        screen = {"screen_type": "overworld", "interface_context": "overworld", "state_context": "overworld",
                  "summary": "Blocked route", "visible_text": ""}
        emulator, events = self.runtime([picture()] * 60, input_observation=screen,
            decision={**choice("UP"), "purpose": "Move along path", "sequence": ["UP", "LEFT", "LEFT"]},
            single=False, stop_after_decisions=2)
        self.assertEqual(emulator.actions, ["UP"])
        turn = next(e for e in events if e["kind"] == "turn" and e.get("executed_action"))
        self.assertEqual(turn["macro"]["remaining"], [])

    def test_runtime_single_step_executes_only_first_macro_press(self):
        screen = {"screen_type": "overworld", "interface_context": "overworld", "state_context": "overworld",
                  "summary": "Open route", "visible_text": ""}
        emulator, events = self.runtime([picture()] * 40, input_observation=screen,
            decision={**choice("UP"), "purpose": "Move along path", "sequence": ["UP", "LEFT", "LEFT"]})
        self.assertEqual(emulator.actions, ["UP"])

    def test_runtime_repairs_contradictory_command_before_controller_input(self):
        from angie.model import ModelClient
        from test_structured import VALID_DECISION, completion
        client = ModelClient(self.cfg)
        wrong = {**VALID_DECISION, "action": "RIGHT", "reasoning": "Press LEFT to select A.",
                 "recall_query": "", "recall_event_id": 0}
        fixed = {**wrong, "action": "LEFT"}
        replies = iter((wrong, fixed))
        def post(path, payload):
            return {"input_tokens": 100} if path.endswith("input_tokens") else completion(json.dumps(next(replies)))
        screen = {"screen_type": "other", "interface_context": "text_entry", "state_context": "name_entry",
                  "summary": "Keyboard",
                  "text_entry_visible": True, "current_selection": "B", "selection_status": "highlighted",
                  "visible_options": "A B", "entered_text": ""}
        with patch.object(client, "_post_json", side_effect=post):
            emulator, events = self.runtime([picture()] * 20, input_observation=screen, decision_client=client)
        self.assertEqual(emulator.actions, ["LEFT"])
        turn = next(e for e in events if e["kind"] == "turn")
        self.assertEqual(turn["executed_action"]["action"], "LEFT")
        self.assertIn("validation_error", turn["decision_model"]["attempts"][0])

    def test_runtime_retrieves_prior_session_before_executing_final_input(self):
        from angie.model import ModelClient
        from test_structured import VALID_DECISION, completion
        with patch.object(storage, "DATA", self.root):
            store = storage.Memory("test")
            try:
                old_session = store.start_session()
                old_id = store.event("turn", {
                    "observation": {"summary": "The observatory password", "visible_text": "ULTRAMARINE 8192"},
                    "executed_action": choice(), "outcome": {"summary": "Page read"}}, session_id=old_session)
            finally:
                store.close()
        client = ModelClient(self.cfg)
        requests = []
        def post(path, payload):
            if path.endswith("input_tokens"):
                return {"input_tokens": 100}
            requests.append(json.dumps(payload["messages"]))
            reply = ({**VALID_DECISION, "action": "B", "recall_query": "observatory password", "recall_event_id": 0}
                     if len(requests) == 1 else {**VALID_DECISION, "reasoning": "The archived password is ULTRAMARINE 8192."})
            return completion(json.dumps(reply))
        screen = {"screen_type": "overworld", "interface_context": "overworld", "state_context": "overworld",
                  "summary": "At the closed observatory"}
        with patch.object(client, "_post_json", side_effect=post):
            emulator, events = self.runtime([picture()] * 20, input_observation=screen, decision_client=client)
        self.assertEqual(emulator.actions, ["A"])
        self.assertEqual(len(requests), 2)
        self.assertIn("ULTRAMARINE 8192", requests[1])
        recall = next(e for e in events if e["kind"] == "history_recall")
        self.assertEqual(recall["history"][0]["id"], old_id)
        current_turn = next(e for e in reversed(events) if e["kind"] == "turn")
        self.assertNotEqual(current_turn["session_id"], old_session)
        self.assertEqual(current_turn["history_recalls"][0]["id"], old_id)
        self.assertEqual(current_turn["executed_action"]["action"], "A")

    def test_runtime_refreshes_conflicted_selection_before_another_decision(self):
        from test_selection import fixture
        first, second = fixture(24), fixture(48)
        before = {"screen_type": "menu", "interface_context": "menu", "state_context": "menu",
                  "current_selection": "first", "visible_options": "first second third", "summary": "Options"}
        after = {**before, "current_selection": "second", "selection_status": "highlighted", "uncertainties": "pixelation"}
        verification = {"before_present": True, "after_present": True, "selection_changed": True,
                        "previous_selected_label": "first", "selected_label": "third", "confidence": .95,
                        "evidence": "Border moved"}
        emulator, events = self.runtime([first] * 4 + [second] * 30,
            input_observation=before, result_observation=after, refresh_observation={**after, "uncertainties": ""},
            decision={**choice("RIGHT"), "purpose": "Move highlight"}, verification=verification,
            single=False, stop_after_decisions=2)
        self.assertEqual(emulator.actions, ["RIGHT"])
        self.assertEqual(self.runtime_observation_history, ["observation", "result_observation", "observation"])
        self.assertEqual(self.runtime_stopped_observation["current_selection"], "second")
        turn = next(e for e in events if e["kind"] == "turn")
        self.assertEqual(turn["outcome"]["current_selection"], "")
        self.assertFalse(turn["causal_evidence_eligible"])

    def test_runtime_reobserves_uncertain_verification_without_pausing(self):
        from test_selection import fixture
        first, second = fixture(24), fixture(48)
        before = {"screen_type": "menu", "interface_context": "menu", "state_context": "menu",
                  "current_selection": "first", "visible_options": "first second", "summary": "Options"}
        after = {**before, "current_selection": "second", "selection_status": "highlighted", "uncertainties": "pixelation"}
        verification = {"before_present": False, "after_present": False, "selection_changed": False,
                        "previous_selected_label": "", "selected_label": "", "confidence": .95,
                        "evidence": "Highlight unreadable"}
        emulator, events = self.runtime([first] * 4 + [second] * 30,
            input_observation=before, result_observation=after, refresh_observation={**after, "uncertainties": ""},
            decision={**choice("RIGHT"), "purpose": "Move highlight"}, verification=verification,
            single=False, stop_after_decisions=2)
        self.assertEqual(emulator.actions, ["RIGHT"])
        self.assertEqual(self.runtime_observation_history, ["observation", "result_observation", "observation"])
        self.assertEqual(self.runtime_stopped_observation["current_selection"], "second")
        self.assertFalse(any(e.get("status") == "PAUSED" for e in events))

    def test_runtime_truncated_result_retry_does_not_replay_controller_input_or_pause(self):
        from angie.model import ModelClient
        from test_structured import VALID_OBSERVATION, completion
        client = ModelClient(self.cfg)
        chats = []
        def post(path, payload):
            if path.endswith("input_tokens"):
                return {"input_tokens": 100}
            chats.append(payload["max_tokens"])
            return (completion('{"visible_text":"unfinished', "length") if len(chats) == 1
                    else completion(json.dumps({**VALID_OBSERVATION, "summary": "Next page",
                                                "visible_text": "Page two", "dialogue_text_status": "complete"})))
        with patch.object(client, "_post_json", side_effect=post):
            emulator, events = self.runtime([picture()] * 20, result_client=client)
        self.assertEqual(emulator.actions, ["A"])
        self.assertEqual(chats, [1400, 2000])
        self.assertFalse(any(e.get("status") == "PAUSED" or e["kind"] == "error" for e in events))
        turn = next(e for e in events if e["kind"] == "turn")
        self.assertEqual(turn["executed_action"]["action"], "A")
        self.assertEqual(turn["outcome"]["visible_text"], "Page two")
        self.assertTrue(turn["result_model"]["retry_occurred"])

    def test_runtime_repairs_tiny_cursor_movement_before_navigation_and_memory(self):
        from test_selection import fixture
        first, second = fixture(24), fixture(48)
        before = {"screen_type": "menu", "interface_context": "menu", "state_context": "menu",
                  "summary": "Options", "visible_options": "first, second", "current_selection": "first"}
        verification = {"before_present": True, "after_present": True, "selection_changed": True,
                        "previous_selected_label": "first", "selected_label": "second",
                        "evidence": "Border moved", "confidence": .94}
        emulator, events = self.runtime([first] * 4 + [second] * 20,
                                       input_observation=before, result_observation=before,
                                       decision={**choice("DOWN"), "purpose": "Move highlight"},
                                       verification=verification)
        turn = next(e for e in events if e["kind"] == "turn")
        self.assertEqual(emulator.actions, ["DOWN"])
        self.assertEqual(turn["outcome"]["current_selection"], "second")
        self.assertEqual(turn["observed_effect"], "selection_changed")
        self.assertTrue(turn["progress"])
        self.assertTrue(turn["causal_evidence_eligible"])
        self.assertTrue(turn["selection_tracking"]["verification_requested"])
        self.assertLess(turn["visual_difference"], self.cfg.image_stability_threshold)

    def test_runtime_stale_decision_discarded_then_fresh_action_executes(self):
        # Bootstrap takes three samples; freshness then sees a new scene.
        emulator, events = self.runtime([picture()] * 3 + [picture("red")] * 20)
        self.assertEqual(emulator.actions, ["A"])
        stale = [event for event in events if event["kind"] == "stale_decision"]
        turns = [event for event in events if event["kind"] == "turn"]
        self.assertEqual(len(stale), 1)
        self.assertTrue(any(e["kind"] == "stale_decision" for e in self.runtime_decision_history[1]))
        self.assertFalse(stale[0]["input_sent"])
        self.assertIsNone(stale[0]["executed_action"])
        self.assertEqual(len(turns), 1)
        self.assertTrue(turns[0]["input_fresh"])
        self.assertTrue(turns[0]["result_stable"])
        self.assertIsNone(turns[0]["error"])
        self.assertLessEqual(turns[0]["observation_frame"], turns[0]["action_execution_frame"])
        self.assertLess(turns[0]["action_execution_frame"], turns[0]["result_capture_frame"])

    def test_runtime_stale_wait_completes_without_discard_or_retry(self):
        reading = {"screen_type": "dialogue", "interface_context": "dialogue",
                   "state_context": "npc_dialogue", "summary": "Text rendering",
                   "visible_text": "Page", "dialogue_text_status": "typing",
                   "continuation_marker_visible": False}
        outcome = {**reading, "summary": "Text complete", "visible_text": "Page one",
                   "dialogue_text_status": "complete", "continuation_marker_visible": True}
        # Also cover a button proposal overridden to WAIT by dialogue validation.
        for proposed in ("WAIT", "A"):
            with self.subTest(proposed=proposed):
                emulator, events = self.runtime([picture()] * 3 + [picture("red")] * 20,
                    input_observation=reading, result_observation=outcome, decision=choice(proposed))
                self.assertEqual(emulator.actions, ["WAIT"])
                self.assertEqual(len(self.runtime_decision_history), 1)
                self.assertFalse(any(e["kind"] in {"stale_decision", "freshness_failsafe"} for e in events))
                turn = next(e for e in reversed(events) if e["kind"] == "turn")
                self.assertFalse(turn["input_fresh"])
                self.assertTrue(turn["wait_freshness_bypassed"])
                self.assertFalse(turn["stale_decision"])
                self.assertFalse(turn["causal_evidence_eligible"])
                self.assertEqual(turn["executed_action"]["action"], "WAIT")
                self.assertEqual(turn["bridge_request"], "WAIT 12")
                self.assertEqual(turn["outcome"]["visible_text"], "Page one")

    def test_runtime_stale_retry_limit_executes_no_input_and_learns_nothing(self):
        # Freshness is the fourth capture in each cycle; change it early.
        images = [picture()] * 3 + [picture("red")] * 4 + [picture("blue")] * 4 + [picture("green")] * 4
        emulator, events = self.runtime(images)
        self.assertEqual(emulator.actions, [])
        self.assertEqual(len([e for e in events if e["kind"] == "stale_decision"]), 3)
        self.assertTrue(any(e["kind"] == "freshness_failsafe" for e in events))
        self.assertFalse(any(e["kind"] == "turn" for e in events))

    def test_runtime_continues_after_four_stale_discards_by_default(self):
        self.assertEqual(self.cfg.max_stale_retries, 0)
        actual_freshness = cli.freshness
        checks = 0
        def invalidate_first_four(*args):
            nonlocal checks
            current, fresh = actual_freshness(*args)
            checks += 1
            if checks <= 4:
                fresh["input_fresh"] = False
            return current, fresh
        with patch.object(cli, "freshness", side_effect=invalidate_first_four):
            emulator, events = self.runtime([picture()] * 80, single=False, stop_after_decisions=6)
        self.assertEqual(emulator.actions, ["A"])
        stale = [e for e in events if e["kind"] == "stale_decision"]
        self.assertEqual([e["retry"] for e in stale], [1, 2, 3, 4])
        self.assertTrue(all(e["input_sent"] is False for e in stale))
        self.assertFalse(any(e["kind"] == "freshness_failsafe" for e in events))
        self.assertFalse(any(e["kind"] == "status" and e["status"] == "PAUSED" for e in events))

    def test_recorded_tutorial_misclassification_allows_advance_and_keeps_reading_guard(self):
        # Failure from session 546033cd, step 10: A was blocked as keyboard input.
        screen = {"screen_type": "menu", "interface_context": "text_entry",
                  "state_context": "tutorial_text", "visible_options": "", "current_selection": "",
                  "button_hints": "", "entered_text": "", "text_entry_visible": False,
                  "selection_status": "unknown", "dialogue_text_status": "complete",
                  "continuation_marker_visible": False, "summary": "A controls tutorial",
                  "visible_text": "CONTROLS\nThe various buttons will be explained in the order of their importance."}
        normalized = normalize_observation(screen)
        self.assertEqual(normalized["interface_context"], "dialogue")
        self.assertEqual(normalized["state_context"], "tutorial_text")
        emulator, events = self.runtime([picture()] * 30, input_observation=screen)
        self.assertEqual(emulator.actions, ["A"])
        self.assertTrue(next(e for e in events if e["kind"] == "turn")["validation_result"]["ok"])
        typing = {**screen, "dialogue_text_status": "typing"}
        self.assertEqual(validate_navigation(typing, choice(), [], {})["action"], "WAIT")
        # Actual keyboard evidence must preserve its unreadable-key safeguard.
        for evidence in ({"text_entry_visible": True}, {"entered_text": "Angie"},
                         {"visible_options": "A B C"}, {"selection_status": "uncertain"}):
            with self.subTest(evidence=evidence), self.assertRaisesRegex(ValueError, "Keyboard selection"):
                validate_navigation({**screen, **evidence}, choice(), [], {})

    def test_runtime_unstable_result_has_no_learned_evidence(self):
        outcome = {"screen_type": "dialogue", "interface_context": "dialogue",
                   "state_context": "npc_dialogue", "summary": "Page", "visible_text": "Page two"}
        emulator, events = self.runtime([picture()] * 4 + [picture("red"), picture("blue")] * 20, outcome)
        self.assertEqual(emulator.actions, ["A"])
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertFalse(turn["result_stable"])
        self.assertFalse(turn["progress"])
        self.assertFalse(turn["causal_evidence_eligible"])
        with closing(sqlite3.connect(self.root / "memory" / "angie.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM action_evidence").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM game_controls").fetchone()[0], 0)

    def test_runtime_animated_title_executes_start_once_and_records_outcome(self):
        title = {"screen_type": "other", "interface_context": "other", "state_context": "other",
                 "summary": "Title screen", "explicit_current_prompt": "PRESS START", "visible_text": "PRESS START"}
        emulator, events = self.runtime([animated_title("red"), animated_title("blue")] * 30,
                                        input_observation=title, decision=choice("START"))
        self.assertEqual(emulator.actions, ["START"])
        self.assertFalse(any(event["kind"] == "stale_decision" for event in events))
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertTrue(turn["animation_tolerated"])
        self.assertFalse(turn["causal_evidence_eligible"])
        self.assertIsNotNone(turn["outcome"])

    def test_runtime_inline_title_prompt_executes_start_despite_animation(self):
        # The actual failure's observation omitted explicit_current_prompt and
        # flattened the title, PRESS START, and copyright into one line.
        title = {"screen_type": "other", "interface_context": "unknown", "state_context": "unknown",
                 "summary": "Title screen", "button_hints": "PRESS START",
                 "visible_text": "GAME TITLE PRESS START Copyright 2004", "visible_options": "",
                 "current_selection": ""}
        for proposed in ("START", "A"):
            with self.subTest(proposed=proposed):
                emulator, events = self.runtime([animated_title("red"), animated_title("blue")] * 30,
                                               input_observation=title, decision=choice(proposed))
                self.assertEqual(emulator.actions, ["START"])
                self.assertFalse(any(event["kind"] == "stale_decision" for event in events))
                turn = next(event for event in reversed(events) if event["kind"] == "turn")
                self.assertTrue(turn["animation_tolerated"])
                self.assertEqual(turn["bridge_request"], "PRESS START 2")
                self.assertEqual(turn["validation_result"]["proposed_action"], proposed)

    def test_runtime_identical_pixels_reclassified_do_not_count_as_progress(self):
        outcome = {"screen_type": "dialogue", "interface_context": "dialogue",
                   "state_context": "tutorial_text", "summary": "Tutorial", "visible_text": "Page one"}
        _, events = self.runtime([picture()] * 20, outcome)
        turn = next(event for event in events if event["kind"] == "turn")
        self.assertEqual(turn["observed_effect"], "observation_reclassified")
        self.assertFalse(turn["progress"])
        self.assertFalse(turn["causal_evidence_eligible"])


if __name__ == "__main__":
    unittest.main()
