from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from angie.context import observation_state
from angie.navigation import dialogue_reading, validate_navigation
from angie import memory as storage


def page(text="The northern gate leads to a village.", status="complete", marker=True):
    return {"screen_type": "dialogue", "interface_context": "dialogue", "state_context": "npc_dialogue",
            "visible_text": text, "summary": "A character speaks", "visible_options": "",
            "dialogue_text_status": status, "continuation_marker_visible": marker}


def decision(action="B"):
    return {"action": action, "frames": 2, "purpose": "Advance dialogue", "reasoning": "Test advancing",
            "commentary": "", "confidence": .7}


class ReadingTests(unittest.TestCase):
    def test_incomplete_text_without_marker_forces_wait_before_button_prompt(self):
        observation = page("I study", "typing", False)
        observation.update(visible_options="I study", current_selection="I study", explicit_current_prompt="PRESS B")
        controls = [{"action": "B", "role": "advance", "confidence": .9, "confirmations": 8}]
        for action in ("A", "B", "DOWN"):
            validated = validate_navigation(observation, decision(action), controls, {})
            self.assertEqual(validated["action"], "WAIT")
            self.assertEqual(validated["frames"], 12)
        with self.assertRaisesRegex(ValueError, "still incomplete"):
            validate_navigation(observation, decision(), controls, {}, wait_count=3)

    def test_missing_marker_with_unknown_readiness_waits_but_real_choices_work(self):
        observation = page("Tell me about", "unknown", False)
        self.assertTrue(dialogue_reading(observation))
        self.assertEqual(validate_navigation(observation, decision(), [], {})["action"], "WAIT")
        observation.update(visible_options="YES, NO", current_selection="YES", state_context="choice_list")
        self.assertFalse(dialogue_reading(observation))
        self.assertEqual(validate_navigation(observation, decision("A"), [], {})["action"], "A")

    def test_continuation_marker_allows_deliberate_advance(self):
        for action in ("A", "B"):
            self.assertEqual(validate_navigation(page(), decision(action), [], {})["action"], action)

    def test_absent_marker_survives_context_compaction_as_boolean_false(self):
        context = observation_state(page("I study", "typing", False))
        self.assertIs(context["continuation_marker_visible"], False)
        self.assertEqual(context["dialogue_text_status"], "typing")

    def test_typing_cannot_teach_button_advance_even_if_event_claims_eligibility(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("test")
            try:
                store.event("turn", {"observation": page("I study", "typing", False), "outcome": page(),
                                     "executed_action": decision(), "causal_evidence_eligible": True})
                self.assertEqual(store.controls(), [])
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM action_evidence").fetchone()[0], 0)
            finally:
                store.close()

    def test_completed_information_is_quoted_deduplicated_and_recalled_with_source(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("test")
            try:
                ids = []
                for _ in range(2):
                    ids.append(store.event("turn", {"observation": page(), "outcome": page(),
                        "executed_action": decision("WAIT"), "input_stabilization": {"stable": True},
                        "result_stable": True, "causal_evidence_eligible": False}))
                rows = store.retrieve("northern gate village", interface="overworld", state="overworld")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["content"], "The game says: The northern gate leads to a village.")
                self.assertEqual(rows[0]["action"], "")
                import json
                self.assertEqual(json.loads(rows[0]["evidence_ids"]), ids)
                event = store.recent_turns(2)[0]
                self.assertEqual(event["memory_writes"][0]["evidence_event_ids"], [ids[0]])
                self.assertEqual(store.controls(), [])
            finally:
                store.close()

    def test_unfinished_or_unstable_information_is_not_persisted(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("test")
            try:
                for observation, stable in ((page("The northern gate leads", "typing", False), True),
                                            (page(), False)):
                    store.event("turn", {"observation": observation, "outcome": observation,
                        "executed_action": decision("WAIT"), "input_stabilization": {"stable": stable},
                        "result_stable": stable, "causal_evidence_eligible": False})
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)
            finally:
                store.close()
