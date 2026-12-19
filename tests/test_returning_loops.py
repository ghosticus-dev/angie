import tempfile
import unittest
from pathlib import Path

from angie.config import Config
from angie.temporal import Capture, pixels, returning_actions
from PIL import Image


class ReturningLoopTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        for name, color in (("room", "red"), ("notice", "blue"), ("page", "green")):
            image = Image.new("RGB", (240, 160), color)
            image.paste("black", (0, 0, 80, 160))
            image.save(self.root / (name + ".png"))
        self.current = Capture(self.root / "room.png", pixels(self.root / "room.png"),
                               0, 0, {"stable": True})
        self.observation = {"screen_type": "overworld"}

    def trip(self, offset=0):
        return [{"capture": start + ".png", "result_capture": end + ".png",
                 "executed_action": {"action": action}, "input_fresh": True,
                 "input_stabilization": {"stable": True}, "result_stable": True,
                 "observation": {"screen_type": "overworld" if start == "room" else "dialogue",
                                 "summary": str(offset + index)},
                 "progress": True}
                for index, (start, end, action) in enumerate(
                    (("room", "notice", "UP"), ("notice", "page", "A"), ("page", "room", "A")))]

    def detect(self, turns):
        return returning_actions(self.current, self.observation, turns, Config(), self.root)

    def test_two_closed_trips_block_reentry_despite_progress_and_changing_descriptions(self):
        self.assertEqual(self.detect(self.trip() + self.trip(10)), {"UP": 2})
        self.assertEqual(self.detect(self.trip()), {})

    def test_open_trip_does_not_count(self):
        self.assertEqual(self.detect(self.trip() + self.trip(10)[:-1]), {})

    def test_wait_for_typing_may_use_explicit_freshness_bypass(self):
        turns = self.trip() + self.trip(10)
        for index in (1, 4):
            turns[index].update(executed_action={"action": "WAIT"},
                                input_fresh=False, wait_freshness_bypassed=True)
        self.assertEqual(self.detect(turns), {"UP": 2})
        turns[4]["wait_freshness_bypassed"] = False
        self.assertEqual(self.detect(turns), {})

    def test_failures_and_unstable_or_unsent_turns_break_evidence(self):
        for change in ({"input_fresh": False}, {"result_stable": False},
                       {"input_stabilization": {"stable": False}}, {"input_sent": False},
                       {"stale_decision": True}, {"error": {"message": "cancelled"}},
                       {"capture": "missing.png"}, {"capture": "../outside.png"}):
            with self.subTest(change=change):
                turns = self.trip() + self.trip(10)
                turns[3].update(change)
                self.assertEqual(self.detect(turns), {})

    def test_reading_keyboard_and_unstable_current_screen_are_not_blocked(self):
        for screen in ("dialogue", "menu"):
            self.observation["screen_type"] = screen
            self.assertEqual(self.detect(self.trip() * 2), {})
        self.observation["screen_type"] = "overworld"
        self.current.diagnostics["stable"] = False
        self.assertEqual(self.detect(self.trip() * 2), {})

    def test_unchanged_inputs_are_not_closed_excursions(self):
        turns = self.trip() * 2
        for event in turns:
            event.update(capture="room.png", result_capture="room.png")
        self.assertEqual(self.detect(turns), {})


if __name__ == "__main__":
    unittest.main()
