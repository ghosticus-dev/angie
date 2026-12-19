import json
import unittest
from unittest.mock import patch

from angie.cli import Controls
from angie.config import Config
from angie.macros import InputPlan, validate_sequence
from angie.model import ModelClient, ModelError
from angie.structured import SPECS, StructureError


def choice(sequence=None):
    value = {"action": "UP", "frames": 6, "purpose": "Move keyboard highlight",
             "reasoning": "Move UP first.", "commentary": "", "confidence": .8}
    if sequence is not None:
        value["sequence"] = sequence
    return value


class MacroTests(unittest.TestCase):
    def test_schema_and_semantics_bound_the_entire_plan(self):
        for sequence in (None, [], ["UP"], ["UP", "LEFT", "LEFT"], ["UP"] * 5):
            value = choice(sequence)
            self.assertEqual(SPECS["decision"].parse(json.dumps(value)), value)
            validate_sequence(value)
            recall = {**value, "recall_query": "", "recall_event_id": 0}
            self.assertEqual(SPECS["decision_recall"].parse(json.dumps(recall)), recall)
        for sequence in (["UP"] * 6, ["UP", "WAIT"], ["UP", "EXPLODE"], "UP", ["UP", 1]):
            with self.subTest(sequence=sequence), self.assertRaises(StructureError):
                SPECS["decision"].parse(json.dumps(choice(sequence)))
        with self.assertRaisesRegex(ValueError, "begin with action"):
            validate_sequence(choice(["LEFT", "UP"]))
        with self.assertRaises(ValueError):
            validate_sequence(choice(["UP", "LEFT", "LEFT"]), 2)

    def test_decision_task_teaches_start_and_configured_macro_limit(self):
        client = ModelClient(Config(max_sequence_presses=3))
        screen = {"interface_context": "text_entry", "state_context": "name_entry", "entered_text": "Angie"}
        decision = {**choice(), "action": "START", "sequence": []}
        with patch.object(client, "_chat", return_value=decision) as chat:
            self.assertEqual(client.decide(screen, [], []), decision)
        task = chat.call_args.args[2].task
        self.assertIn("up to 3 sequential button presses", task)
        self.assertIn("press START to select OK, then A once to submit", task)
        self.assertIn("When the entered name matches the target", task)
        self.assertIn("An additional A press is needed to confirm", client.system_prompt)
        with patch.object(client, "_chat", return_value=choice(["UP"] * 4)):
            with self.assertRaises(ModelError):
                client.decide(screen, [], [])

    def test_turn_prompt_reuses_current_system_text_entry_guidance(self):
        client = ModelClient(Config())
        original_section = client.system_prompt.split("# Custom Text Entry\n", 1)[1].split("\n# Action Sequences", 1)[0].strip()
        for section in (original_section, "Use the newly configured text-entry controls for this interface."):
            client.system_prompt = ("# Controller\nCurrent controller defaults.\n\n"
                                    "# Custom Text Entry\n" + section + "\n\n"
                                    "# Action Sequences\nCurrent sequence rules.")
            with patch.object(client, "_chat", return_value=choice()) as chat:
                client.decide({"interface_context": "text_entry", "state_context": "name_entry"}, [], [])
            builder = chat.call_args.args[2]
            self.assertIn(section, builder.task)
            self.assertNotIn("Do not press A to finish", builder.task)
            self.assertIn("explicit exception to requiring a readable OK highlight", builder.task)
            self.assertNotIn("Current sequence rules.", builder.task)
            if section != original_section:
                self.assertNotIn("press START to select OK", builder.task)

    def test_plan_continues_only_after_supported_outcomes(self):
        screen = {"interface_context": "menu", "state_context": "menu", "selection_status": "highlighted"}
        decision = choice(["UP", "LEFT", "LEFT"])
        plan = InputPlan()
        plan.start(decision)
        plan.advance(screen, screen, decision, decision, progress=True, stable=True)
        self.assertEqual(plan.proposal()["action"], "LEFT")
        self.assertEqual(plan.metadata()["press_index"], 2)
        for index in (2, 3):
            proposed = plan.proposal()
            plan.advance(screen, screen, proposed, proposed, progress=True, stable=True)
        self.assertFalse(plan.pending)
        for after, executed, progress, stable in (
                (screen, decision, False, True), (screen, decision, True, False),
                ({**screen, "interface_context": "dialogue"}, decision, True, True),
                ({**screen, "state_context": "confirmation_prompt"}, decision, True, True),
                ({**screen, "selection_status": "uncertain"}, decision, True, True),
                ({**screen, "selection_status": "moved_unknown"}, decision, True, True),
                (screen, {**decision, "action": "RIGHT"}, True, True)):
            plan.start(decision)
            plan.advance(screen, after, decision, executed, progress=progress, stable=stable)
            self.assertFalse(plan.pending)

    def test_pause_resume_invalidates_plan_even_between_loop_checks(self):
        controls = Controls()
        generation = controls.input_generation
        controls.command("p")
        controls.command("p")
        self.assertFalse(controls.paused.is_set())
        self.assertNotEqual(controls.input_generation, generation)

    def test_config_rejects_out_of_bounds_macro_limits(self):
        for limit in (0, 6, True):
            with self.assertRaises(ValueError):
                Config(max_sequence_presses=limit)
