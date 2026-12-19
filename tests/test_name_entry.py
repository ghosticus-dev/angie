import unittest

from angie.name_entry import NameConfirmation
from angie.navigation import validate_navigation


class NameConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.flow = NameConfirmation()
        self.screen = {"interface_context": "text_entry", "state_context": "name_entry",
                       "text_entry_visible": True, "entered_text": "Angie",
                       "current_selection": "e", "selection_status": "highlighted"}

    def arm(self, **kwargs):
        self.flow.observe(self.screen, self.screen, {"action": "START"},
                          **{"fresh": True, "stable": True, **kwargs})

    def test_start_followup_survives_missing_or_false_cursor_once(self):
        for selected, status in (("", "unknown"), ("x", "highlighted"),
                                 ("", "uncertain"), ("", "moved_unknown")):
            with self.subTest(selected=selected, status=status):
                self.arm()
                screen = {**self.screen, "current_selection": selected, "selection_status": status}
                proposal = self.flow.proposal(screen, stable=True)
                self.assertEqual(proposal["action"], "A")
                self.assertEqual(validate_navigation(screen, proposal, [], {},
                                 name_confirmation=True)["action"], "A")
                self.assertEqual(self.flow.proposal(screen, stable=True)["action"], "A")
                self.flow.observe(screen, screen, proposal, fresh=True, stable=True)
                self.assertIsNone(self.flow.proposal(screen, stable=True))

    def test_invalid_execution_or_result_never_arms(self):
        for fresh, stable in ((False, True), (True, False)):
            self.arm(fresh=fresh, stable=stable)
            self.assertIsNone(self.flow.proposal(self.screen, stable=True))
        for after in ({**self.screen, "entered_text": "Angiex"},
                      {**self.screen, "text_entry_visible": False},
                      {"interface_context": "dialogue"}):
            self.flow.observe(self.screen, after, {"action": "START"}, fresh=True, stable=True)
            self.assertIsNone(self.flow.proposal(self.screen, stable=True))
        for action in ("A", "RIGHT", "WAIT"):
            self.flow.observe(self.screen, self.screen, {"action": action}, fresh=True, stable=True)
            self.assertIsNone(self.flow.proposal(self.screen, stable=True))
        blank = {**self.screen, "entered_text": ""}
        self.flow.observe(blank, blank, {"action": "START"}, fresh=True, stable=True)
        self.assertIsNone(self.flow.proposal(blank, stable=True))

    def test_changed_screen_pause_reset_or_unstable_input_cancels(self):
        for screen in ({**self.screen, "entered_text": "Ang"},
                       {**self.screen, "text_entry_visible": False},
                       {"interface_context": "dialogue"}):
            self.arm()
            self.assertIsNone(self.flow.proposal(screen, stable=True))
            self.assertIsNone(self.flow.proposal(self.screen, stable=True))
        self.arm()
        self.assertIsNone(self.flow.proposal(self.screen, stable=False))
        self.arm()
        self.flow.clear()
        self.assertIsNone(self.flow.proposal(self.screen, stable=True))

    def test_regular_insertion_still_requires_visible_key(self):
        screen = {**self.screen, "current_selection": "", "selection_status": "unknown"}
        with self.assertRaisesRegex(ValueError, "selection is unreadable"):
            validate_navigation(screen, {"action": "A"}, [], {})
        self.assertEqual(validate_navigation(screen, {"action": "START"}, [], {})["action"], "START")
        self.arm()
        proposal = self.flow.proposal(screen, stable=True)
        with self.assertRaises(ValueError):
            validate_navigation(screen, proposal, [], {"A": 2}, name_confirmation=True)
