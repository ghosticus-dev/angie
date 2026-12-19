import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib import error

from angie.config import Config
from angie import model as model_module
from angie.structured import SPECS, StructureError, OBS_STRING_LIMITS


VALID_DECISION = {"action": "A", "frames": 2, "purpose": "test", "commentary": "",
                  "reasoning": "Visible prompt", "confidence": 0.7}
VALID_OBSERVATION = {key: "" for key in model_module.OBS_SCHEMA["required"]}
VALID_OBSERVATION.update(screen_type="dialogue", interface_context="dialogue",
                         state_context="npc_dialogue", summary="A dialogue box", text_entry_visible=False)


def completion(content, finish="stop", prompt=100, output=30):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": output}}


class StructuredOutputTests(unittest.TestCase):
    def setUp(self):
        self.client = model_module.ModelClient(Config())

    def test_canonical_schemas_cover_all_inference_types(self):
        self.assertEqual(set(SPECS), {"observation", "result_observation", "selection_verification",
                                     "decision", "decision_recall", "reflection", "compact_observation",
                                     "compact_result_observation", "combined", "combined_compact"})
        self.assertIs(SPECS["result_observation"].schema, SPECS["observation"].schema)
        examples = {"observation": VALID_OBSERVATION, "result_observation": VALID_OBSERVATION,
                    "selection_verification": {"before_present": True, "after_present": True,
                        "selection_changed": True, "previous_selected_label": "first",
                        "selected_label": "second", "evidence": "border moved", "confidence": .94},
                    "decision": VALID_DECISION,
                    "decision_recall": {**VALID_DECISION, "recall_query": "", "recall_event_id": 0},
                    "reflection": {"world": [], "self": [], "revisions": [], "episode": ""}}
        for name, value in examples.items():
            with self.subTest(name=name):
                self.assertEqual(SPECS[name].parse(json.dumps(value)), value)
                calls = []

                def post(path, payload):
                    calls.append((path, payload))
                    return ({"input_tokens": 100} if path.endswith("input_tokens")
                            else completion(json.dumps(value)))

                with patch.object(self.client, "_post_json", side_effect=post):
                    self.assertEqual(self.client._chat(name, SPECS[name].schema, "task", tokens=500), value)
                self.assertEqual(calls[-1][1]["response_format"]["json_schema"]["schema"], SPECS[name].schema)
                self.assertTrue(self.client.last_call["schema_constrained"])

    def test_truncation_retries_once_with_larger_generation_budget(self):
        requests = []

        def post(path, payload):
            requests.append((path, payload["max_tokens"]))
            if path.endswith("input_tokens"):
                return {"input_tokens": 120}
            if len([p for p, _ in requests if p == "/v1/chat/completions"]) == 1:
                return completion('{"action":"A"', "length", 120, 450)
            return completion(json.dumps(VALID_DECISION), "stop", 120, 65)

        with patch.object(self.client, "_post_json", side_effect=post):
            self.assertEqual(self.client._chat("decision", model_module.DECISION_SCHEMA,
                                                "task", tokens=450), VALID_DECISION)
        self.assertEqual([cap for path, cap in requests if path == "/v1/chat/completions"], [450, 1050])
        self.assertEqual(len([p for p, _ in requests if p.endswith("input_tokens")]), 2)
        diag = self.client.last_call
        self.assertTrue(diag["retry_occurred"])
        self.assertEqual((diag["finish_reason"], diag["input_tokens"], diag["output_tokens"]),
                         ("stop", 120, 65))
        self.assertEqual(diag["generation_limit"], 1050)
        self.assertEqual(len(diag["attempts"]), 2)
        self.assertIn('"action":"A"', diag["attempts"][0]["raw_model_response"])

    def test_second_truncation_fails_without_partial_json(self):
        chats = 0

        def post(path, payload):
            nonlocal chats
            if path.endswith("input_tokens"):
                return {"input_tokens": 100}
            chats += 1
            return completion('{"action":"A"', "length", 100, payload["max_tokens"])

        with patch.object(self.client, "_post_json", side_effect=post):
            with self.assertRaises(model_module.ModelError) as caught:
                self.client._chat("decision", model_module.DECISION_SCHEMA, "task", tokens=450)
        self.assertEqual(caught.exception.kind, "truncation")
        self.assertEqual(chats, 2)
        self.assertIsNone(self.client.last_call["parsed_response"])
        self.assertEqual(self.client.last_call["failure_kind"], "truncation")

    def test_observation_retry_changes_instruction_and_preserves_exact_frame(self):
        requests = []
        expected = {**VALID_OBSERVATION, "visible_text": "Read every word. " * 50}
        def post(path, payload):
            if path.endswith("input_tokens"):
                return {"input_tokens": 120}
            requests.append(json.loads(json.dumps(payload)))
            return (completion('{"summary":"' + "repeat " * 500, "length") if len(requests) == 1
                    else completion(json.dumps(expected)))
        with tempfile.TemporaryDirectory() as folder:
            frame = Path(folder) / "screen.png"
            frame.write_bytes(b"retained frame")
            with patch.object(self.client, "_post_json", side_effect=post):
                self.assertEqual(self.client.observe(frame, [], inference="result_observation"), expected)
        self.assertEqual(len(requests), 2)
        before, after = [r["messages"][1]["content"] for r in requests]
        self.assertEqual(before[1], after[1])
        self.assertNotIn("previous generation exhausted", before[0]["text"])
        self.assertIn("previous generation exhausted", after[0]["text"])
        self.assertNotIn("repeat repeat", after[0]["text"])
        self.assertNotIn("You are Angie", requests[0]["messages"][0]["content"])
        self.assertEqual([r["max_tokens"] for r in requests], [1400, 2000])
        self.assertTrue(self.client.last_call["retry_occurred"])
        self.assertLessEqual(len(self.client.last_call["attempts"][0]["response_excerpt"]["start"]), 384)

    def test_observation_string_limits_reject_runaway_prose_without_slicing_source_text(self):
        for field, limit in OBS_STRING_LIMITS.items():
            with self.subTest(field=field):
                valid = {**VALID_OBSERVATION, field: "x" * limit}
                self.assertEqual(SPECS["observation"].parse(json.dumps(valid)), valid)
                with self.assertRaises(StructureError):
                    SPECS["observation"].parse(json.dumps({**valid, field: "x" * (limit + 1)}))

    def test_repeated_keyboard_option_generation_is_not_used_as_layout_evidence(self):
        raw = {**VALID_OBSERVATION, "interface_context": "text_entry", "state_context": "name_entry",
               "visible_options": "A B C " + "command-one command-two command-three " * 6,
               "current_selection": "A", "selection_status": "highlighted", "entered_text": "A"}
        parsed = SPECS["result_observation"].parse(json.dumps(raw))
        self.assertEqual(parsed["visible_options"], "")
        self.assertIn("layout are unknown", parsed["uncertainties"])
        self.assertEqual(parsed["current_selection"], "A")
        self.assertEqual(parsed["entered_text"], "A")
        from angie.navigation import validate_navigation
        blank = SPECS["result_observation"].parse(json.dumps({**raw, "current_selection": "",
                                                             "entered_text": ""}))
        self.assertEqual(blank["selection_status"], "uncertain")
        with self.assertRaises(ValueError):
            validate_navigation(blank, VALID_DECISION, [], {})
        # Upper/lower case rows legitimately repeat letters once; keep them.
        raw["visible_options"] = "A B C\na b c"
        self.assertEqual(SPECS["observation"].parse(json.dumps(raw))["visible_options"], raw["visible_options"])


    def test_repeated_command_conflict_fails_without_action(self):
        wrong = {**VALID_DECISION, "action": "RIGHT", "reasoning": "Press LEFT to select A."}
        with patch.object(self.client, "_count_tokens", return_value=100), \
             patch.object(self.client, "_post_json", return_value=completion(json.dumps(wrong))) as post:
            with self.assertRaises(model_module.ModelError) as caught:
                self.client._chat("decision", model_module.DECISION_SCHEMA, "Choose one input", tokens=450)
        self.assertEqual(caught.exception.kind, "semantic_validation")
        self.assertEqual(post.call_count, 2)
        self.assertIsNone(self.client.last_call["parsed_response"])

    def test_rival_name_choice_does_not_trigger_command_retry(self):
        proposed = {**VALID_DECISION, "action": "DOWN",
                    "reasoning": "The keyboard selection is currently on 'A'. "
                                 "I'll choose a simple, unique name like 'MAX'. "
                                 "I'll use DOWN twice to navigate to the 'M' key."}
        for name in ("decision", "decision_recall"):
            response = dict(proposed)
            if name == "decision_recall":
                response.update(recall_query="", recall_event_id=0)
            schema = SPECS[name].schema
            with self.subTest(name=name), patch.object(self.client, "_count_tokens", return_value=100), \
                 patch.object(self.client, "_post_json", return_value=completion(json.dumps(response))) as post:
                result = self.client._chat(name, schema, "Choose one input", tokens=450)
                self.assertEqual(result["action"], "DOWN")
                self.assertEqual(post.call_count, 1)
                self.assertNotIn("validation_error", self.client.last_call["attempts"][0])

    def test_malformed_and_structural_failures_do_not_retry(self):
        for content, kind in [('{"action":', "malformed_json"),
                              (json.dumps({**VALID_DECISION, "action": "EXPLODE"}), "structural_validation")]:
            with self.subTest(kind=kind):
                chats = []

                def post(path, payload):
                    if path.endswith("input_tokens"):
                        return {"input_tokens": 100}
                    chats.append(path)
                    return completion(content)

                with patch.object(self.client, "_post_json", side_effect=post):
                    with self.assertRaises(model_module.ModelError) as caught:
                        self.client._chat("decision", model_module.DECISION_SCHEMA, "task", tokens=450)
                self.assertEqual(caught.exception.kind, kind)
                self.assertEqual(len(chats), 1)
                self.assertIsNone(self.client.last_call["parsed_response"])

    def test_http_400_does_not_retry_and_keeps_body(self):
        chats = 0

        def post(path, payload):
            nonlocal chats
            if path.endswith("input_tokens"):
                return {"input_tokens": 100}
            chats += 1
            raise error.HTTPError(path, 400, "Bad Request", {}, io.BytesIO(b'{"error":"bad schema"}'))

        with patch.object(self.client, "_post_json", side_effect=post):
            with self.assertRaises(model_module.ModelError) as caught:
                self.client._chat("decision", model_module.DECISION_SCHEMA, "task", tokens=450)
        self.assertEqual((caught.exception.kind, chats), ("http_error", 1))
        self.assertIn("bad schema", self.client.last_call["http_error_body"])

    def test_result_observation_uses_its_own_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "screen.png"
            image.write_bytes(b"PNG")
            with patch.object(self.client, "_chat", return_value=VALID_OBSERVATION) as chat:
                self.client.observe(image, [], inference="result_observation")
        self.assertEqual(chat.call_args.args[0], "result_observation")
        self.assertEqual(chat.call_args.kwargs["tokens"], self.client.cfg.result_output_tokens)

    def test_semantic_decision_rejection_is_separate(self):
        with patch.object(self.client, "_chat", return_value={**VALID_DECISION, "action": "EXPLODE"}):
            with self.assertRaises(model_module.ModelError) as caught:
                self.client.decide(VALID_OBSERVATION, [], [])
        self.assertEqual(caught.exception.kind, "semantic_validation")
        self.assertEqual(self.client.last_call["failure_kind"], "semantic_validation")




if __name__ == "__main__":
    unittest.main()
