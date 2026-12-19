import json
import io
import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from angie.config import Config
from angie.interaction import action_effect, causal_turn
from angie.model import ModelClient, ModelError, visual_image_url, highlight_crop, selection_zoom_box
from angie.navigation import validate_navigation
from angie.selection import track_selection
from angie.structured import OBS_SCHEMA, normalize_observation
from angie.temporal import detail_difference, image_difference, capture, freshness
from angie import memory as storage


def fixture(position):
    # A generic thin border on a native UI canvas; no game layout or colors.
    image = Image.new("RGB", (320, 240), (40, 40, 40))
    image.paste((100, 100, 100), (160, 0, 320, 240))
    ImageDraw.Draw(image).rectangle((position, 60, position + 8, 68), outline=(220, 220, 220))
    return image


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.before = {"screen_type": "menu", "interface_context": "menu", "state_context": "menu",
                       "visible_options": "first, second", "current_selection": "first", "selection_status": "highlighted"}
        self.decision = {"action": "DOWN", "purpose": "Move highlight"}
        self.first, self.second = fixture(24), fixture(48)
        self.result = {"before_present": True, "after_present": True, "selection_changed": True,
                       "previous_selected_label": "first", "selected_label": "second",
                       "evidence": "Thin border moved between options", "confidence": .94}
        self.verify = Mock(return_value=self.result)

    def track(self, after=None, second=None, stable=True):
        return track_selection(self.before, after or dict(self.before), self.decision,
                               self.first, second or self.second, Path("before.png"), Path("after.png"),
                               self.verify, stable=stable)

    def test_tiny_cursor_movement_below_scene_threshold_counts_as_progress(self):
        score = image_difference(self.first.resize((120, 80)), self.second.resize((120, 80)))
        self.assertLess(score, Config().image_stability_threshold)
        self.assertTrue(detail_difference(self.first, self.second)["localized"])
        after, log = self.track({**self.before, "current_selection": "second"})
        effect = action_effect(self.before, after, self.decision, score)
        self.assertEqual(effect["observed_effect"], "selection_changed")
        self.assertTrue(effect["progress"])
        self.verify.assert_not_called()

    def test_identical_frames_skip_verification(self):
        after, log = self.track(second=self.first)
        self.verify.assert_not_called()
        self.assertFalse(log["verification_requested"])
        self.assertEqual(action_effect(self.before, after, self.decision, 0)["observed_effect"], "no_meaningful_change")

    def test_large_animation_does_not_establish_cursor_movement(self):
        animation = Image.new("RGB", self.first.size, "white")
        after, log = self.track(second=animation)
        self.verify.assert_not_called()
        self.assertFalse(log["detail"]["localized"])
        self.assertNotEqual(action_effect(self.before, after, self.decision, .5)["observed_effect"], "selection_changed")

    def test_animation_without_local_movement_skips_verification(self):
        self.verify.return_value = {**self.result, "selection_changed": False, "selected_label": "first"}
        after, log = self.track({**self.before, "current_selection": "second"}, Image.new("RGB", self.first.size, "white"))
        self.assertEqual(after["current_selection"], "")
        self.verify.assert_not_called()
        self.assertNotEqual(action_effect(self.before, after, self.decision, .5)["observed_effect"], "selection_changed")

    def test_stale_observer_requests_one_verification_and_repairs_state(self):
        after, log = self.track()
        self.verify.assert_called_once_with(Path("before.png"), Path("after.png"))
        self.assertTrue(log["verification_requested"])
        self.assertEqual(after["current_selection"], "second")
        self.assertEqual(self.before["current_selection"], "first")
        self.assertEqual(after["visible_options"], "first, second")

    def test_uncertain_or_low_confidence_observer_requires_one_verification(self):
        for fields in ({"uncertainties": "cursor unreadable"}, {"selection_confidence": .4},
                       {"selection_status": "uncertain"}, {"visible_options": "different options"}):
            self.verify.reset_mock()
            self.track({**self.before, "current_selection": "second", **fields})
            self.verify.assert_called_once()

    def test_emergency_is_not_swallowed_by_verifier(self):
        self.verify.side_effect = ModelError("emergency shutdown", kind="emergency_shutdown")
        with self.assertRaises(ModelError) as caught:
            self.track()
        self.assertEqual(caught.exception.kind, "emergency_shutdown")
        self.verify.assert_called_once()

    def test_timeout_preserves_uncertainty_and_reports_terminal_failure(self):
        self.verify.side_effect = ModelError("retry timed out", kind="timeout")
        after, log = self.track()
        self.assertEqual(after["current_selection"], "")
        self.assertEqual(after["selection_status"], "uncertain")
        self.assertEqual(log["failure_kind"], "timeout")
        self.assertFalse(after["selection_tracking"]["previous_label_matches"])

    def test_movement_known_destination_unreadable(self):
        self.verify.return_value = {**self.result, "selected_label": ""}
        after, _ = self.track()
        self.assertEqual(after["current_selection"], "")
        self.assertEqual(after["selection_status"], "moved_unknown")
        effect = action_effect(self.before, after, self.decision, .0001)
        self.assertEqual(effect["observed_effect"], "selection_moved_unknown")
        self.assertTrue(effect["progress"])
        self.assertFalse(causal_turn({"outcome": after, **effect}))
        with self.assertRaises(ValueError):
            validate_navigation(after, {"action": "A"}, [], {})

    def test_uncertain_verification_is_bounded_and_invalidates_old_label(self):
        for result in ({**self.result, "confidence": .4}, ModelError("verification failed")):
            self.verify.reset_mock()
            self.verify.side_effect = result if isinstance(result, Exception) else None
            self.verify.return_value = result
            after, _ = self.track()
            self.verify.assert_called_once()
            self.assertEqual(after["current_selection"], "")
            self.assertEqual(after["selection_status"], "uncertain")
            self.assertFalse(causal_turn({"outcome": after}))

    def test_unstable_frames_do_not_call_verifier_or_learn(self):
        after, log = self.track(stable=False)
        self.verify.assert_not_called()
        self.assertEqual(after["selection_status"], "uncertain")
        self.assertFalse(causal_turn({"outcome": after}))

    def test_generic_battle_inventory_grid_and_dialogue_choices(self):
        for context in ("battle", "menu", "inventory", "grid", "tabs", "dialogue"):
            self.before["interface_context"] = context
            self.before["state_context"] = "choice_list" if context == "dialogue" else context
            after, _ = self.track()
            self.assertTrue(action_effect(self.before, after, self.decision, .0001)["progress"])

    def test_name_entry_normalizes_text_effects(self):
        before = {"state_context": "name_entry", "interface_context": "dialogue", "entered_text": "x"}
        after = {**before, "entered_text": "xy"}
        self.assertEqual(normalize_observation(before)["interface_context"], "text_entry")
        self.assertEqual(action_effect(before, after, {"action": "A", "purpose": "Type"})["observed_effect"], "inserted_character")

    def test_options_do_not_become_selection_prose(self):
        prose = "The cursor highlights first"
        self.assertEqual(normalize_observation({"current_selection": prose, "visible_options": prose})["visible_options"], "")

    def test_unknown_selection_cannot_teach_direct_or_reflected_navigation(self):
        self.verify.return_value = {**self.result, "selected_label": ""}
        after, _ = self.track()
        effect = action_effect(self.before, after, self.decision, .0001)
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("selection-test")
            try:
                event_id = store.event("turn", {"observation": self.before, "outcome": after,
                                               "executed_action": self.decision, **effect})
                self.assertEqual(store.controls(), [])
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM action_evidence").fetchone()[0], 0)
                claim = {"type": "semantic", "subject": "Button DOWN", "statement": "DOWN moves first to second",
                         "action": "DOWN", "confidence": .9, "evidence_event_ids": [event_id]}
                self.assertEqual(store.consolidate({"world": [claim], "self": [], "revisions": []}, {event_id}), (0, 0))
            finally:
                store.close()

    def test_wrong_before_label_does_not_teach_a_false_relationship(self):
        self.verify.return_value = {**self.result, "previous_selected_label": "different"}
        after, _ = self.track()
        self.assertEqual(after["current_selection"], "second")
        effect = action_effect(self.before, after, self.decision, .0001)
        self.assertTrue(effect["progress"])
        self.assertFalse(causal_turn({"outcome": after, **effect}))

    def test_conflicting_fresh_labels_are_not_overwritten_by_verifier_guess(self):
        self.verify.return_value = {**self.result, "selected_label": "third"}
        after, log = self.track({**self.before, "current_selection": "second", "selection_status": "highlighted",
                                 "uncertainties": "pixelation"})
        self.assertEqual(log["label_conflict"], {"observer": "second", "verifier": "third"})
        self.assertEqual(after["current_selection"], "")
        self.assertEqual(after["selection_status"], "moved_unknown")
        effect = action_effect(self.before, after, self.decision, .0001)
        self.assertFalse(causal_turn({"outcome": after, **effect}))
        with self.assertRaises(ValueError):
            validate_navigation(after, {"action": "A"}, [], {})

    def test_non_directional_actions_skip_selection_verification(self):
        self.decision["action"] = "A"
        after, log = self.track()
        self.verify.assert_not_called()
        self.assertEqual(log, {})

    def test_large_scene_transition_does_not_request_selection_verification(self):
        after, log = self.track({"interface_context": "overworld", "state_context": "overworld",
                                 "summary": "A room"}, Image.new("RGB", self.first.size, "white"))
        self.verify.assert_not_called()
        self.assertEqual(action_effect(self.before, after, self.decision, .5)["observed_effect"], "state_changed")

    def test_native_cursor_change_invalidates_a_stale_decision(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            emulator = Mock()
            emulator.capture.return_value = path
            emulator.status.return_value = 10
            self.first.save(path)
            original = capture(emulator)
            self.second.save(path)
            _, log = freshness(emulator, original, Config(), self.before, self.decision)
            self.assertTrue(log["selection_stale"])
            self.assertFalse(log["input_fresh"])
            self.assertEqual(original.native_image.getpixel((24, 60)), (220, 220, 220))

    def test_image_pair_prompt_retains_both_images_without_old_text(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("before.png", "after.png")]
            for image, path in zip((self.first, self.second), paths): image.save(path)
            client = ModelClient(Config())
            with patch.object(client, "_chat", return_value=self.result) as chat:
                client.verify_selection(*paths)
            messages = chat.call_args.args[2].messages()
            parts = messages[1]["content"]
            self.assertEqual(len([p for p in parts if p["type"] == "image_url"]), 1)
            with Image.open(io.BytesIO(base64.b64decode(parts[1]["image_url"]["url"].split(",", 1)[1]))) as panel:
                column = (panel.width - 8) // 2
                for index, original in enumerate((self.first, self.second)):
                    x = index * (column + 8)
                    self.assertEqual(panel.crop((x, 24, x + original.width, 24 + original.height)).tobytes(), original.tobytes())
            self.assertNotIn("current_selection", parts[0]["text"])
            observation = {key: "" for key in OBS_SCHEMA["required"]}
            observation.update(screen_type="menu", interface_context="menu", state_context="menu", text_entry_visible=False)
            with patch.object(client, "_chat", return_value=observation) as chat:
                client.observe(paths[1], [{"content": "STALE_LABEL"}], {"observation": {"current_selection": "STALE_LABEL"}})
            self.assertNotIn("STALE_LABEL", str(chat.call_args.args[2].messages()))
            # General observations see only the complete frame. Scenery borders
            # must not be presented as a keyboard glyph or a second game view.
            parts = chat.call_args.args[2].messages()[1]["content"]
            encoded = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
            with Image.open(io.BytesIO(base64.b64decode(encoded.split(",", 1)[1]))) as panel:
                scale = min(4, (768 + max(self.second.size) - 1) // max(self.second.size))
                self.assertEqual(panel.size, (self.second.width * scale, self.second.height * scale))



