import json
import io
import tempfile
import unittest
from pathlib import Path
from urllib import error
from unittest.mock import patch

from angie.config import Config
from angie.context import ContextBuilder, compact_event
from angie.cli import memory_query
from angie import memory as storage
from angie import model as model_module


class ContextTests(unittest.TestCase):
    def test_discard_is_visible_but_never_reported_as_executed_or_reflection_evidence(self):
        discard = {"id": 2, "kind": "stale_decision", "discarded_action": {"action": "RIGHT", "frames": 6},
                   "input_fresh": False, "stale_decision": True, "reason": "Cursor blink; input not sent"}
        compact = compact_event(discard)
        self.assertEqual(compact["input_status"], "discarded")
        self.assertFalse(compact["input_sent"])
        self.assertEqual(compact["proposed_action"]["action"], "RIGHT")
        self.assertEqual(compact["action"], {})
        self.assertEqual(compact["outcome"], {})
        self.assertEqual(compact_event(compact), compact)
        self.assertEqual(model_module.reflection_evidence([discard]), [])
        builder = ContextBuilder("system", "choose", events=[discard])
        self.assertIn('"input_sent": false', builder.messages()[1]["content"])
        self.assertIn('"RIGHT"', builder.messages()[1]["content"])

    def test_null_executed_action_cannot_fall_back_to_proposal(self):
        event = {"executed_action": None, "decision": {"action": "A"}, "outcome": {"summary": "later screen"}}
        compact = compact_event(event)
        self.assertEqual(compact["action"], {})
        self.assertFalse(compact["causal_evidence_eligible"])
        self.assertEqual(compact["outcome"], {})

    def test_actual_input_and_overridden_proposal_stay_distinct(self):
        event = {"executed_action": {"action": "A"}, "proposed_action": {"action": "RIGHT"},
                 "outcome": {"entered_text": "AA"}}
        compact = compact_event(event)
        self.assertTrue(compact["input_sent"])
        self.assertEqual(compact["action"]["action"], "A")
        self.assertEqual(compact["proposed_action"]["action"], "RIGHT")

    def test_sections_are_bounded_and_debug_history_is_excluded(self):
        events = [{"id": i, "observation": {"summary": "stairs"},
                   "executed_action": {"action": "UP", "frames": 6},
                   "outcome": {"summary": "room"},
                   "raw_model_response": "SECRET_RAW", "decision_model": {"debug": "SECRET_RAW"}}
                  for i in range(10)]
        memories = [{"id": i, "kind": "memories", "content": "stairs lead out",
                     "evidence_ids": "SECRET_RAW"} for i in range(10)]
        builder = ContextBuilder("Angie identity", "choose one action", {"summary": "at stairs"},
                                 {"location": "bedroom"}, "leave room", memories, events,
                                 memory_limit=4, recent_limit=3)
        text = builder.messages()[1]["content"]
        for section in ("Current world state", "Active goal", "Relevant memories",
                        "Recent events", "Current observation", "Current task"):
            self.assertIn(section, text)
        self.assertNotIn("SECRET_RAW", text)
        self.assertEqual(len(builder.memories), 4)
        self.assertEqual([e["id"] for e in builder.events], [7, 8, 9])

    def test_budget_trims_optional_context_and_keeps_required(self):
        builder = ContextBuilder("system", "task", {"summary": "current view"},
                                 memories=[{"content": "staircase"}] * 3,
                                 events=[{"id": i, "decision": {"action": "UP"},
                                          "outcome": {"summary": "room"}} for i in range(3)])
        calls = []

        def count(payload):
            calls.append(payload["messages"])
            return 90 + 25 * len(builder.events) + 20 * len(builder.memories)

        payload = {}
        self.assertEqual(builder.fit(payload, count, 110, 120), 110)
        self.assertGreater(len(calls), 1)
        self.assertEqual(len(builder.events), 0)
        self.assertEqual(len(builder.memories), 1)
        self.assertIn("current view", payload["messages"][1]["content"])
        self.assertEqual(payload["messages"][0]["content"], "system")

    def test_required_context_over_hard_limit_fails(self):
        builder = ContextBuilder("system", "task", {"summary": "current view"})
        with self.assertRaisesRegex(ValueError, "hard input limit"):
            builder.fit({}, lambda _: 121, 100, 120)

    def test_token_count_occurs_before_chat(self):
        client = model_module.ModelClient(Config())
        paths = []

        def post(path, payload):
            paths.append(path)
            if path.endswith("input_tokens"):
                return {"input_tokens": 120}
            self.assertEqual(client.last_call["context_tokens"], 120)
            return {"choices": [{"message": {"content": '{"action":"WAIT","frames":2,"purpose":"test","commentary":"","reasoning":"","confidence":0.5}'}}]}

        with patch.object(client, "_post_json", side_effect=post):
            client._chat("decision", model_module.DECISION_SCHEMA, "choose")
        self.assertEqual(paths, ["/v1/chat/completions/input_tokens", "/v1/chat/completions"])

    def test_text_count_falls_back_to_server_template_and_tokenizer(self):
        client = model_module.ModelClient(Config())
        paths = []

        def post(path, payload):
            paths.append(path)
            if path.endswith("input_tokens"):
                raise error.HTTPError(path, 404, "missing", {}, io.BytesIO(b""))
            if path == "/apply-template":
                return {"prompt": "formatted prompt"}
            return {"tokens": [1, 2, 3]}

        with patch.object(client, "_post_json", side_effect=post):
            self.assertEqual(client._count_tokens({"messages": ContextBuilder("system", "task").messages()}), 3)
        self.assertEqual(paths, ["/v1/chat/completions/input_tokens", "/apply-template", "/tokenize"])

    def test_chat_never_submits_oversized_required_context(self):
        client = model_module.ModelClient(Config(model_context_tokens=32768, server_context_tokens=32768,
                                                 context_soft_tokens=24000, context_reserve_tokens=8000))
        paths = []

        def post(path, payload):
            paths.append(path)
            return {"input_tokens": 30000}

        with patch.object(client, "_post_json", side_effect=post):
            with self.assertRaisesRegex(model_module.ModelError, "hard input limit"):
                client._chat("decision", model_module.DECISION_SCHEMA, "required task")
        self.assertEqual(paths, ["/v1/chat/completions/input_tokens"])


class RetrievalAndDeltaTests(unittest.TestCase):
    def test_unexecuted_proposal_cannot_learn_from_a_later_observation(self):
        self.store.event("turn", {"executed_action": None, "decision": {"action": "RIGHT"},
                         "observation": {"interface_context": "menu", "state_context": "menu", "current_selection": "A"},
                         "outcome": {"interface_context": "menu", "state_context": "menu", "current_selection": "B"},
                         "causal_evidence_eligible": True})
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM action_evidence").fetchone()[0], 0)
        self.assertEqual(self.store.controls(), [])

    def test_decision_history_includes_discards_without_changing_completed_evidence(self):
        self.store.start_session()
        first = self.store.event("turn", {"executed_action": {"action": "A"}, "outcome": {"summary": "typed A"}},
                                 session_id=self.store.session_id)
        discard = self.store.event("stale_decision", {"discarded_action": {"action": "RIGHT"},
                                  "input_sent": False}, session_id=self.store.session_id)
        self.assertEqual([e["id"] for e in self.store.recent_decision_events(5)], [first, discard])
        self.assertEqual([e["id"] for e in self.store.recent_completed_turns(5)], [first])
        self.assertEqual(self.store.completed_turn_count(), 1)

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.patch_data = patch.object(storage, "DATA", Path(self.folder.name))
        self.patch_data.start()
        self.store = storage.Memory()

    def tearDown(self):
        self.store.close()
        self.patch_data.stop()
        self.folder.cleanup()

    def test_retrieval_favors_relevant_memories_and_limits_results(self):
        ids = [self.store.event("turn", {"outcome": {"summary": "test"}}) for _ in range(3)]
        self.store.consolidate({"world": [
            {"type": "semantic", "subject": "stairs", "statement": "The staircase exits the bedroom",
             "confidence": .8, "evidence_event_ids": [ids[0]]},
            {"type": "semantic", "subject": "menu", "statement": "A confirms the menu",
             "confidence": .8, "evidence_event_ids": [ids[1]]},
            {"type": "strategy", "subject": "stairs", "statement": "Use short moves near staircase",
             "confidence": .8, "evidence_event_ids": [ids[2]]}], "self": [], "revisions": []}, set(ids))
        result = self.store.retrieve("bedroom staircase stairs", 2)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["subject"], "stairs")
        self.assertFalse(any(item["subject"] == "menu" for item in result))

    def test_typed_delta_merges_duplicate_and_revises(self):
        ids = [self.store.event("turn", {"outcome": {"summary": "test"}}) for _ in range(3)]
        learned = {"type": "semantic", "subject": "stairs", "statement": "Stairs lead out!",
                   "confidence": .9, "evidence_event_ids": [ids[0]]}
        self.store.consolidate({"world": [learned], "self": [], "revisions": []}, set(ids))
        self.store.consolidate({"world": [{**learned, "statement": "stairs lead out.",
                                            "evidence_event_ids": [ids[1]]}],
                                "self": [], "revisions": []}, set(ids))
        row = self.store.db.execute("SELECT * FROM memories").fetchone()
        self.assertEqual(row["type"], "semantic")
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
        self.assertEqual(json.loads(row["evidence_ids"]), ids[:2])
        self.store.consolidate({"world": [], "self": [], "revisions": [
            {"kind": "world", "id": row["id"], "replacement": "", "confidence": .2,
             "evidence_event_ids": [ids[2]]}]}, set(ids))
        self.assertEqual(self.store.db.execute("SELECT active FROM memories").fetchone()[0], 0)

    def test_button_claim_requires_real_controller_and_cited_action(self):
        turn = self.store.event("turn", {"observation": {"screen_type": "dialogue"},
                                         "executed_action": {"action": "A"},
                                         "outcome": {"screen_type": "dialogue", "visible_text": "new page",
                                                     "summary": "new page"}})
        claims = [
            {"type": "semantic", "subject": "Button A", "statement": "A advances the page",
             "confidence": .8, "evidence_event_ids": [turn]},
            {"type": "semantic", "subject": "Button NEXT", "statement": "NEXT advances the page",
             "confidence": .8, "evidence_event_ids": [turn]},
            {"type": "semantic", "subject": "Button SELECT", "statement": "SELECT opens a menu",
             "confidence": .8, "evidence_event_ids": [turn]},
        ]
        self.store.consolidate({"world": claims, "self": [], "revisions": []}, {turn})
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
        self.assertEqual([item["reason"] for item in self.store.last_memory_activity if item["operation"] == "rejected"],
                         ["not a controller button", "button not tested in cited outcomes"])
        self.assertEqual(len(self.store.retrieve("Press A Button", 5)), 1)
        self.assertEqual(self.store.retrieve("unrelated room", 5), [])

    def test_completed_turn_window_excludes_failed_records(self):
        first = self.store.event("turn", {"executed_action": {"action": "A"},
                                          "outcome": {"summary": "new page"}})
        self.store.event("turn", {"error": {"stage": "result_observation"}, "outcome": None})
        second = self.store.event("turn", {"executed_action": {"action": "B"},
                                           "outcome": {"summary": "previous page"}})
        self.assertEqual(self.store.completed_turn_count(), 2)
        self.assertEqual([e["id"] for e in self.store.recent_completed_turns(2)], [first, second])
        self.assertIn("Button B", memory_query({"summary": "dialogue"}, self.store.recent_completed_turns(2)))

    def test_hundred_thousand_persisted_turns_do_not_expand_model_context(self):
        payload = json.dumps({"observation": {"summary": "bedroom"},
                              "executed_action": {"action": "UP", "frames": 6},
                              "outcome": {"summary": "stairs visible"},
                              "raw_model_response": "debug history must stay in storage"})
        with self.store.db:
            self.store.db.executemany("INSERT INTO events(at,kind,payload) VALUES (?,?,?)",
                                      (("2026-01-01", "turn", payload) for _ in range(100_000)))
            self.store.db.executemany(
                "INSERT INTO memories(type,subject,content,confidence,created_at,last_seen,evidence_ids) "
                "VALUES (?,?,?,?,?,?,?)",
                ((["world_state", "episodic", "semantic", "strategy"][i % 4],
                  "stairs" if i % 200 == 0 else f"unrelated-{i}",
                  "The staircase exits the bedroom" if i % 200 == 0 else f"Unrelated object {i}",
                  0.8, "2026-01-01", "2026-01-01", "[]") for i in range(1200)))
            self.store.db.executemany(
                "INSERT INTO self_beliefs(category,statement,confidence,evidence_ids,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?)",
                (("habit", f"I noticed unrelated pattern {i}", 0.5, "[]", "2026-01-01", "2026-01-01")
                 for i in range(300)))
        self.assertEqual(self.store.completed_turn_count(), 100_000)
        recent = self.store.recent_completed_turns(5)
        recalled = self.store.retrieve("bedroom staircase stairs", 5)
        builder = ContextBuilder("Angie identity", "Choose one safe action",
                                 {"summary": "stairs in bedroom"}, memories=recalled,
                                 events=recent, memory_limit=5, recent_limit=5)
        request_payload = {}
        count = builder.fit(request_payload,
                            lambda p: len(json.dumps(p["messages"]).split()), 24_000, 24_768)
        serialized = json.dumps(request_payload["messages"])
        self.assertLess(count, 24_000)
        self.assertLess(len(serialized), 15_000)
        self.assertEqual(len(builder.events), 5)
        self.assertLessEqual(len(builder.memories), 5)
        self.assertTrue(any("staircase" in item.get("content", "") for item in builder.memories))
        self.assertNotIn("debug history must stay in storage", serialized)
        self.assertIn("Angie identity", serialized)
        self.assertIn("stairs in bedroom", serialized)
        self.assertIn("Choose one safe action", serialized)


if __name__ == "__main__":
    unittest.main()
