import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from angie import memory as storage
from angie.interaction import action_effect, interface_context, state_context, selection_sensitive, decision_conflict
from angie.navigation import control_lessons, current_prompt, validate_navigation
from angie.structured import SPECS


def choice(action):
    return {"action": action, "frames": 2, "purpose": "Try input", "commentary": "",
            "reasoning": "", "confidence": 0.5}


class NavigationTests(unittest.TestCase):
    def test_name_choice_article_is_not_a_button_command(self):
        screen = {"interface_context": "text_entry", "state_context": "name_entry",
                  "text_entry_visible": True, "entered_text": "",
                  "current_selection": "A", "selection_status": "highlighted"}
        for field in ("reasoning", "purpose", "commentary"):
            for prose in ("I'll choose a simple, unique name like 'MAX'. I'll use DOWN twice.",
                          "I will choose a unique name that is not my own (Angie).",
                          "Choose a name for the rival.", "I will use a different name."):
                decision = {**choice("DOWN"), field: prose}
                with self.subTest(field=field, prose=prose):
                    self.assertIsNone(decision_conflict(decision))
                    self.assertEqual(validate_navigation(screen, decision, [], {})["action"], "DOWN")

    def test_explicit_button_conflicts_still_rejected(self):
        for command in ("I'll choose A.", "I will press B.", "I should use L.",
                        "Press R.", "I will confirm with A.", "I will press left."):
            with self.subTest(command=command):
                self.assertIsNotNone(decision_conflict({**choice("DOWN"), "reasoning": command}))


    def test_future_confirmation_is_not_the_current_direction_command(self):
        for deferred in ("Once A is selected, I will press A.",
                         "I will press A after reaching the target.",
                         "Then I will press A.", "If A is selected, press A."):
            prose = {**choice("LEFT"), "reasoning": "I should press LEFT now. " + deferred}
            with self.subTest(deferred=deferred):
                self.assertIsNone(decision_conflict(prose))
        self.assertIsNotNone(decision_conflict({**choice("RIGHT"),
            "reasoning": "I should press LEFT now. Once A is selected, I will press A."}))



    def test_naming_dialogue_still_waits_while_typing(self):
        screen = {"screen_type": "dialogue", "interface_context": "text_entry", "state_context": "name_entry",
                  "visible_text": "Enter a secret", "dialogue_text_status": "typing",
                  "continuation_marker_visible": False}
        self.assertEqual(validate_navigation(screen, choice("A"), [], {})["action"], "WAIT")
        complete = {**screen, "visible_text": "Enter a secret phrase.", "dialogue_text_status": "complete"}
        self.assertEqual(validate_navigation(complete, choice("WAIT"), [], {})["action"], "A")

    def test_confirmation_without_keyboard_overrides_stale_name_entry_state(self):
        from angie.structured import normalize_observation
        raw = {"screen_type": "dialogue", "interface_context": "confirmation", "state_context": "name_entry",
               "text_entry_visible": False, "entered_text": "ANGIE", "visible_text": "Is that correct?",
               "visible_options": "YES NO", "current_selection": "YES", "selection_status": "highlighted"}
        self.assertEqual(interface_context(raw), "confirmation")
        self.assertEqual(state_context(raw), "confirmation_prompt")
        screen = normalize_observation(raw)
        self.assertEqual(screen["state_context"], "confirmation_prompt")
        self.assertEqual(screen["entered_text"], "")
        self.assertEqual(validate_navigation(screen, choice("A"), [], {})["action"], "A")
        self.assertEqual(interface_context({**raw, "text_entry_visible": True}), "text_entry")

    def test_visible_keyboard_evidence_preserves_guard_even_on_dialogue_screen(self):
        base = {"screen_type": "dialogue", "interface_context": "text_entry", "state_context": "name_entry",
                "visible_text": "Enter text", "dialogue_text_status": "complete"}
        for fields in ({"visible_options": "A B C"}, {"current_selection": "A"}, {"entered_text": "A"},
                       {"text_entry_visible": True}):
            screen = {**base, **fields}
            self.assertEqual(interface_context(screen), "text_entry")
            self.assertEqual(state_context(screen), "name_entry")
            self.assertEqual(validate_navigation(screen, choice("RIGHT"), [], {})["action"], "RIGHT")
            with self.assertRaises(ValueError):
                validate_navigation(screen, choice("WAIT"), [], {})

    def test_keyboard_directions_survive_missing_options_and_unknown_selection(self):
        for selected, status in (("A", "highlighted"), ("", "unknown"), ("AAA___", "highlighted")):
            screen = {"screen_type": "other", "interface_context": "text_entry", "state_context": "name_entry",
                      "visible_options": "", "visible_text": "YOUR NAME? AAA___", "entered_text": "AAA___",
                      "current_selection": selected, "selection_status": status}
            for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
                proposal = {**choice(direction), "purpose": "Move keyboard highlight"}
                self.assertEqual(validate_navigation(screen, proposal, [], {}), proposal)

    def test_keyboard_never_inserts_as_fallback_for_blocked_direction(self):
        screen = {"interface_context": "text_entry", "state_context": "name_entry",
                  "current_selection": "A", "selection_status": "highlighted", "visible_options": ""}
        self.assertIn(validate_navigation(screen, choice("RIGHT"), [], {"RIGHT": 2})["action"], {"UP", "DOWN", "LEFT"})
        with self.assertRaises(ValueError):
            validate_navigation(screen, choice("RIGHT"), [], {a: 2 for a in ("UP", "DOWN", "LEFT", "RIGHT")})
        for selected, status in (("unknown", "unknown"), ("", "unknown"), ("AAA___", "highlighted")):
            with self.assertRaises(ValueError):
                validate_navigation({**screen, "current_selection": selected, "selection_status": status,
                                     "entered_text": "AAA___"}, choice("A"), [], {})
        with self.assertRaises(ValueError):
            validate_navigation({**screen, "current_selection": "AAA___", "entered_text": "AAA"}, choice("A"), [], {})

    def test_dpad_moves_cursor_in_help_modal_and_dialogue_choices(self):
        for state, interface in (("help_topic_list", "menu"), ("help_article", "dialogue"),
                                 ("confirmation_prompt", "confirmation"), ("choice_list", "dialogue"),
                                 ("menu_dialogue", "dialogue"), ("menu", "menu"),
                                 ("inventory", "inventory"), ("grid", "grid"),
                                 ("tabs", "tabs"), ("name_entry", "text_entry"),
                                 ("battle", "battle")):
            screen = {"interface_context": interface, "state_context": state,
                      "visible_text": "Choose an option", "visible_options": "FIRST\nSECOND",
                      "current_selection": "FIRST", "is_modal": True,
                      "dialogue_text_status": "complete", "continuation_marker_visible": False}
            for action in ("UP", "DOWN", "LEFT", "RIGHT"):
                with self.subTest(state=state, action=action):
                    proposal = {**choice(action), "purpose": "Move selection cursor"}
                    self.assertEqual(validate_navigation(screen, proposal, [], {}), proposal)

    def test_blocked_confirmation_recovers_with_dpad_and_respects_failed_directions(self):
        screen = {"interface_context": "menu", "state_context": "help_topic_list",
                  "visible_text": "HELP\nTOPIC\nEXIT", "visible_options": "TOPIC\nEXIT",
                  "current_selection": "TOPIC", "is_modal": True}
        self.assertEqual(validate_navigation(screen, choice("A"), [], {"A": 2})["action"], "DOWN")
        blocked = {"A": 2, "DOWN": 2, "RIGHT": 2}
        self.assertEqual(validate_navigation(screen, choice("DOWN"), [], blocked)["action"], "UP")
        with self.assertRaises(ValueError):
            validate_navigation(screen, choice("WAIT"), [],
                                {a: 2 for a in ("A", "B", "UP", "DOWN", "LEFT", "RIGHT")})

    def test_prose_copied_as_options_does_not_enable_dpad(self):
        screen = {"interface_context": "dialogue", "state_context": "tutorial_text",
                  "visible_text": "Read this page", "visible_options": "Read this page",
                  "current_selection": "Read this page", "dialogue_text_status": "complete"}
        self.assertEqual(validate_navigation(screen, choice("DOWN"), [], {})["action"], "A")

    def test_help_preserves_deliberate_a_or_b_experiment(self):
        screen = {"screen_type": "menu", "interface_context": "menu", "state_context": "help_topic_list",
                  "visible_options": "CONTROLS", "current_selection": "CONTROLS",
                  "visible_text": "CONTROLS NEXT\nThe various buttons will be explained in order."}
        controls = [{"action": "B", "role": "advance", "confidence": .95, "confirmations": 10},
                    {"action": "B", "role": "back", "confidence": .95, "confirmations": 10}]
        proposal = {**choice("A"), "reasoning": "B did not work; test A", "purpose": "Advance with A"}
        self.assertEqual(validate_navigation(screen, proposal, controls, {}), proposal)
        self.assertEqual(validate_navigation(screen, proposal, controls, {"B": 2}), proposal)
        self.assertEqual(validate_navigation(screen, choice("B"), [], {})["action"], "B")

    def test_dialogue_advance_role_does_not_choose_menu_confirmation(self):
        screen = {"interface_context": "menu", "state_context": "menu", "visible_options": "YES, NO",
                  "current_selection": "YES", "is_modal": True}
        controls = [{"action": "B", "role": "advance", "confidence": .9, "confirmations": 5}]
        self.assertEqual(validate_navigation(screen, choice("WAIT"), controls, {})["action"], "A")

    def test_closing_help_does_not_teach_b_advances_dialogue(self):
        before = {"screen_type": "dialogue", "interface_context": "dialogue",
                  "state_context": "help_article", "visible_text": "Help page"}
        after = {"screen_type": "overworld", "interface_context": "overworld",
                 "state_context": "overworld", "visible_text": "", "summary": "Room"}
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("test")
            try:
                store.event("turn", {"observation": before, "outcome": after, "executed_action": choice("B"),
                                     "causal_evidence_eligible": True})
                self.assertFalse(any(c["action"] == "B" and c["role"] == "advance" for c in store.controls()))
            finally:
                store.close()

    def test_controls_splash_uses_advance_not_spatial_arrows(self):
        screen = {"interface_context": "dialogue", "state_context": "tutorial_text",
                  "visible_text": "CONTROLS\nA confirms choices.\nNEXT\n▼",
                  "page_indicator": "downward continuation arrow", "visible_options": ""}
        self.assertEqual(validate_navigation(screen, choice("RIGHT"), [], {})["action"], "A")
        self.assertEqual(validate_navigation(screen, choice("DOWN"), [], {})["action"], "A")
        self.assertIsNone(current_prompt(screen))

    def test_tutorial_lessons_persist_per_game_and_help_invocation_is_not_current(self):
        tutorial = {"interface_context": "dialogue", "state_context": "tutorial_text",
                    "visible_text": "A is used to confirm choices and scroll text.\nB cancels and exits."}
        greeting = {"interface_context": "dialogue", "state_context": "tutorial_text",
                    "visible_text": "HELP\nGreetings! This is the HELP System.\n"
                                    "Call me up whenever and wherever you need by pressing the L or R Button.\nHELP\nL\nR",
                    "visible_options": ""}
        self.assertIn(("A", "advance confirm", "A is used to confirm choices and scroll text"),
                      control_lessons(tutorial))
        pictured = {"instructional_control_text": "A\nUsed to confirm a choice, check things, chat, and scroll text.\n"
                 "B\nUsed to exit, cancel a choice, and cancel a mode."}
        self.assertTrue(any(a == "A" and "advance" in r for a, r, _ in control_lessons(pictured)))
        self.assertTrue(any(a == "B" and "back" in r for a, r, _ in control_lessons(pictured)))
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("game-one")
            try:
                store.learn_controls(tutorial)
                store.learn_controls(greeting)
                controls = store.controls()
                self.assertTrue(any(c["action"] == "B" and c["role"] == "back" for c in controls))
                self.assertTrue(any(c["action"] == "L" and c["role"] == "invoke" for c in controls))
                self.assertEqual(validate_navigation(greeting, choice("L"), controls, {})["action"], "B")
                store.close()
                other = storage.Memory("game-two")
                self.assertEqual(other.controls(), [])
                other.close()
            finally:
                try:
                    store.close()
                except Exception:
                    pass

    def test_no_progress_blocks_same_state_but_not_changed_state(self):
        state = {"interface_context": "dialogue", "state_context": "tutorial_text",
                 "visible_text": "CONTROLS\nNEXT", "visible_options": "", "current_selection": ""}
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("game")
            try:
                for _ in range(3):
                    store.event("turn", {"observation": state, "executed_action": choice("RIGHT"),
                                         "outcome": dict(state)})
                blocked = store.blocked_actions(state)
                self.assertEqual(blocked["RIGHT"], 3)
                self.assertEqual(validate_navigation(state, choice("RIGHT"), [], blocked)["action"], "A")
                self.assertEqual(store.blocked_actions({**state, "visible_text": "NEXT PAGE"}), {})
                store.event("turn", {"observation": state, "executed_action": choice("WAIT"),
                                     "outcome": dict(state)})
                self.assertEqual(store.blocked_actions(state)["WAIT"], 1)
                self.assertEqual(validate_navigation(state, choice("WAIT"), [], store.blocked_actions(state))["action"], "A")
                for _ in range(2):
                    store.event("turn", {"observation": state, "executed_action": choice("A"),
                                         "outcome": dict(state)})
                self.assertEqual(validate_navigation(state, choice("A"), [], store.blocked_actions(state))["action"], "B")
            finally:
                store.close()
        self.assertEqual(action_effect({**state, "summary": "blue page"},
                                       {**state, "summary": "same page, described differently"},
                                       choice("RIGHT"))["observed_effect"], "no_meaningful_change")

    def test_observed_advance_can_override_default_prior(self):
        state = {"interface_context": "dialogue", "state_context": "tutorial_text",
                 "visible_text": "Page one", "visible_options": ""}
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("different-controls")
            try:
                store.event("turn", {"observation": state, "executed_action": choice("B"),
                                     "outcome": {**state, "visible_text": "Page two"}})
                self.assertEqual(validate_navigation(state, choice("RIGHT"), store.controls(), {})["action"], "B")
            finally:
                store.close()

    def test_static_help_wait_and_repeated_back_are_bounded(self):
        help_screen = {"interface_context": "dialogue", "state_context": "help_article",
                       "visible_text": "HELP\nInformation", "visible_options": ""}
        self.assertEqual(validate_navigation(help_screen, choice("WAIT"), [], {})["action"], "B")
        self.assertEqual(validate_navigation(help_screen, choice("B"), [], {"B": 2})["action"], "A")
        with self.assertRaises(ValueError):
            validate_navigation(help_screen, choice("WAIT"), [], {"B": 2, "A": 2})

    def test_title_prompt_in_hints_or_inline_text_preserves_start(self):
        title = {"screen_type": "other", "interface_context": "unknown", "state_context": "unknown",
                 "visible_options": "", "current_selection": "",
                 "visible_text": "GAME TITLE PRESS START Copyright 2004", "button_hints": "PRESS START"}
        controls = [{"action": "A", "role": "confirm advance", "confidence": .99, "confirmations": 20}]
        for source in (title, {**title, "button_hints": ""}, {**title, "visible_text": "GAME TITLE"},
                       {**title, "explicit_current_prompt": "unknown"},
                       {**title, "explicit_current_prompt": "PRESS THE START BUTTON"}):
            with self.subTest(source=source):
                self.assertEqual(current_prompt(source), "START")
                self.assertEqual(validate_navigation(source, choice("START"), controls, {}), choice("START"))
                self.assertEqual(validate_navigation(source, choice("A"), controls, {})["action"], "START")

    def test_embedded_tutorial_instruction_is_not_a_current_prompt(self):
        tutorial = {"screen_type": "dialogue", "interface_context": "dialogue", "state_context": "tutorial_text",
                    "visible_text": "You can press START to open a menu whenever you want.",
                    "dialogue_text_status": "complete"}
        self.assertIsNone(current_prompt(tutorial))
        self.assertEqual(validate_navigation(tutorial, choice("START"), [], {})["action"], "A")

    def test_conflicting_fallback_prompts_do_not_choose_arbitrarily(self):
        self.assertIsNone(current_prompt({"screen_type": "other", "visible_text": "GAME PRESS START",
                                          "button_hints": "PRESS A"}))

    def test_current_prompt_and_selectable_exit(self):
        title = {"screen_type": "other", "visible_text": "GAME TITLE\nPRESS START"}
        self.assertEqual(validate_navigation(title, choice("RIGHT"), [], {})["action"], "START")
        menu = {"state_context": "help_topic_list", "interface_context": "menu",
                "visible_options": "TOPIC, EXIT", "current_selection": "EXIT",
                "visible_text": "HELP\nTOPIC\nEXIT"}
        self.assertEqual(validate_navigation(menu, choice("WAIT"), [], {})["action"], "A")


if __name__ == "__main__":
    unittest.main()
