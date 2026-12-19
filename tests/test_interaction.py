import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from angie import memory as storage
from angie.context import ContextBuilder
from angie.interaction import action_effect, likely_loop


class InteractionTests(unittest.TestCase):
    def test_overworld_turn_is_progress_even_below_frame_threshold(self):
        before = {"interface_context": "overworld", "state_context": "overworld",
                  "player": "beside the table", "player_facing": "DOWN", "summary": "Room"}
        after = {**before, "player_facing": "RIGHT"}
        decision = {"action": "RIGHT", "purpose": "Move toward the door"}
        for delta in (None, .0005, .02):
            with self.subTest(delta=delta):
                effect = action_effect(before, after, decision, delta)
                self.assertEqual(effect["observed_effect"], "player_turned")
                self.assertTrue(effect["progress"])
        # A repeated input while already facing right may genuinely do nothing.
        effect = action_effect(after, after, decision, 0)
        self.assertEqual(effect["observed_effect"], "no_meaningful_change")
        self.assertFalse(effect["progress"])
        context = ContextBuilder("system", "task", after,
                                 events=[{"observation": before, "executed_action": decision,
                                          "outcome": after, **action_effect(before, after, decision, .0005)}])
        content = context.messages()[1]["content"]
        self.assertIn('"player_facing": "DOWN"', content)
        self.assertIn('"player_facing": "RIGHT"', content)
        self.assertIn("player_turned", content)

    def test_turn_requires_visible_orientation_evidence(self):
        before = {"interface_context": "overworld", "player_facing": "DOWN", "summary": "Room"}
        decision = {"action": "RIGHT", "purpose": "Move right"}
        for old, new, context, delta in (("DOWN", "RIGHT", "overworld", 0),
                                         ("unknown", "RIGHT", "overworld", .0005),
                                         ("DOWN", "unknown", "overworld", .0005),
                                         ("DOWN", "RIGHT", "menu", .0005)):
            with self.subTest(old=old, new=new, context=context, delta=delta):
                first = {**before, "interface_context": context, "player_facing": old}
                second = {**first, "player_facing": new}
                self.assertNotEqual(action_effect(first, second, decision, delta)["observed_effect"],
                                    "player_turned")

    def test_overworld_failures_are_scoped_to_position_and_orientation(self):
        state = {"interface_context": "overworld", "state_context": "overworld",
                 "player": "beside the table", "player_facing": "DOWN"}
        decision = {"action": "RIGHT", "purpose": "Move right"}
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory("turn-test")
            try:
                for _ in range(2):
                    store.event("turn", {"observation": state, "outcome": state,
                                         "executed_action": decision})
                self.assertEqual(store.blocked_actions(state), {"RIGHT": 2})
                turned = {**state, "player_facing": "RIGHT"}
                self.assertEqual(store.blocked_actions(turned), {})
                self.assertEqual(store.blocked_actions({**state, "player": "beside the door"}), {})
                store.event("turn", {"observation": state, "outcome": turned,
                                     "executed_action": decision,
                                     **action_effect(state, turned, decision, .0005)})
                self.assertEqual(store.blocked_actions(state), {})
            finally:
                store.close()

    def test_matching_effect_across_contexts_can_support_general_memory(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            store = storage.Memory()
            try:
                ids = []
                for context in ("menu", "inventory"):
                    ids.append(store.event("turn", {"observation": {"interface_context": context,
                                                                        "current_selection": "first"},
                                                    "executed_action": {"action": "A"},
                                                    "outcome": {"interface_context": context,
                                                                "current_selection": "second"}}))
                claim = {"type": "semantic", "subject": "Button A", "statement": "A moves the selection",
                         "confidence": .6, "evidence_event_ids": ids}
                self.assertEqual(store.consolidate({"world": [claim], "self": [], "revisions": []}, set(ids)),
                                 (1, 0))
                self.assertEqual(store.retrieve("Button A selection", interface="text_entry")[0]["interface_context"],
                                 "general")
            finally:
                store.close()

    def test_inserted_character_contradicts_confirmation_and_enters_context(self):
        before = {"screen_type": "menu", "interface_context": "text_entry", "current_selection": "B",
                  "entered_text": "A", "visible_options": "letters, OK"}
        after = {**before, "entered_text": "AB"}
        decision = {"action": "A", "purpose": "Confirm and finish name", "frames": 2}
        effect = action_effect(before, after, decision)
        self.assertEqual(effect["observed_effect"], "inserted_character")
        self.assertFalse(effect["progress"])
        context = ContextBuilder("system", "task", after,
                                 events=[{"observation": before, "executed_action": decision,
                                          "outcome": after, **effect}]).messages()[1]["content"]
        self.assertIn("inserted_character", context)
        self.assertIn('"progress": false', context)
        self.assertIn('"entered_text": "AB"', context)

    def test_two_failed_attempts_block_third_but_progress_resets(self):
        state = {"interface_context": "text_entry", "visible_text": "grid", "current_selection": "B",
                 "entered_text": "A"}
        decision = {"action": "A", "purpose": "Finish name"}
        events = []
        for text in ("A", "AB"):
            before = {**state, "entered_text": text}
            after = {**before, "entered_text": text + "B"}
            events.append({"observation": before, "executed_action": decision, "outcome": after,
                           **action_effect(before, after, decision)})
        self.assertTrue(likely_loop({**state, "entered_text": "ABB"}, decision, events))
        moved = {"action": "DOWN", "purpose": "Move highlight"}
        moving = []
        for a, b in (("A", "B"), ("B", "C")):
            before = {"interface_context": "menu", "current_selection": a}
            after = {**before, "current_selection": b}
            moving.append({"observation": before, "executed_action": moved, "outcome": after,
                           **action_effect(before, after, moved)})
        self.assertFalse(likely_loop({"interface_context": "menu", "current_selection": "C"}, moved, moving))
        dialogue = {"interface_context": "dialogue", "visible_text": "page 1"}
        advancing = {"action": "A", "purpose": "Advance dialogue"}
        effect = action_effect(dialogue, {**dialogue, "visible_text": "page 2"}, advancing)
        self.assertTrue(effect["progress"])
        self.assertFalse(likely_loop({**dialogue, "visible_text": "page 2"}, advancing,
                                     [{"observation": dialogue, "executed_action": advancing, **effect}] * 2))
        typing = {"action": "A", "purpose": "Type another B"}
        self.assertTrue(action_effect(state, {**state, "entered_text": "AB"}, typing)["progress"])

    def test_repeated_open_close_cycle_is_detected(self):
        closed = {"interface_context": "overworld", "screen_type": "overworld", "summary": "room"}
        opened = {"interface_context": "menu", "screen_type": "menu", "summary": "same menu"}
        cycle = []
        for before, after, action, purpose in (
            (closed, opened, "START", "Open menu"), (opened, closed, "B", "Back out"),
            (closed, opened, "START", "Open menu"), (opened, closed, "B", "Back out")):
            cycle.append({"observation": before, "outcome": after,
                          "executed_action": {"action": action, "purpose": purpose}, "progress": True})
        # The guard applies to an attempted action in a menu, so test the closing side of the cycle.
        self.assertTrue(likely_loop(opened, {"action": "B", "purpose": "Back out"},
                                    cycle[1:] + [cycle[0]]))

    def test_scoped_memory_retrieval_and_legacy_migration(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "DATA", Path(folder)):
            db_path = Path(folder) / "memory" / "angie.sqlite3"
            db_path.parent.mkdir()
            legacy = sqlite3.connect(db_path)
            legacy.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, type TEXT NOT NULL, subject TEXT NOT NULL, content TEXT NOT NULL, confidence REAL NOT NULL, created_at TEXT NOT NULL, last_seen TEXT NOT NULL, evidence_ids TEXT NOT NULL, confirmations INTEGER NOT NULL DEFAULT 1, contradictions INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1)")
            legacy.execute("INSERT INTO memories(type,subject,content,confidence,created_at,last_seen,evidence_ids) VALUES (?,?,?,?,?,?,?)",
                           ("semantic", "Button A", "A confirms things", .5, "old", "old", "[]"))
            legacy.commit()
            legacy.close()
            store = storage.Memory()
            try:
                self.assertEqual(store.db.execute("SELECT interface_context FROM memories WHERE id=1").fetchone()[0], "unknown")
                self.assertEqual(store.retrieve("Button A", interface="text_entry"), [])
                dialogue = store.event("turn", {"observation": {"screen_type": "dialogue"},
                                                "executed_action": {"action": "A"},
                                                "outcome": {"screen_type": "dialogue", "visible_text": "next line"}})
                text_entry = store.event("turn", {"observation": {"interface_context": "text_entry", "entered_text": ""},
                                                  "executed_action": {"action": "A"},
                                                  "outcome": {"interface_context": "text_entry", "entered_text": "B"}})
                claims = [
                    {"type": "semantic", "subject": "Button A", "statement": "A advances dialogue text",
                     "confidence": .7, "evidence_event_ids": [dialogue]},
                    {"type": "semantic", "subject": "Button A", "statement": "A inserts the highlighted character",
                     "confidence": .7, "evidence_event_ids": [text_entry]},
                ]
                self.assertEqual(store.consolidate({"world": claims, "self": [], "revisions": []},
                                                   {dialogue, text_entry}), (2, 0))
                recalled = store.retrieve("Button A dialogue inserts highlighted character", 5,
                                          interface="text_entry")
                self.assertEqual([m["interface_context"] for m in recalled], ["text_entry"])
                self.assertEqual([m["interface_context"] for m in store.retrieve("Button A dialogue", 5,
                                                                                   interface="dialogue")], ["dialogue"])
                bad = {**claims[0], "evidence_event_ids": [dialogue, text_entry]}
                store.consolidate({"world": [bad], "self": [], "revisions": []}, {dialogue, text_entry})
                self.assertEqual(store.last_memory_activity[0]["reason"],
                                 "observed effect contradicts input claim")
                false_confirm = {**claims[1], "statement": "A confirms the entry"}
                store.consolidate({"world": [false_confirm], "self": [], "revisions": []}, {text_entry})
                self.assertEqual(store.last_memory_activity[0]["reason"],
                                 "observed effect contradicts input claim")
                wrong_button = {**claims[1], "subject": "entry", "statement": "B inserts the highlighted character"}
                store.consolidate({"world": [wrong_button], "self": [], "revisions": []}, {text_entry})
                self.assertEqual(store.last_memory_activity[0]["reason"],
                                 "button not tested in cited outcomes")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
