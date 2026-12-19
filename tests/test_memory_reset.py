"""Disposable persistence tests; these never touch the user's ROM, save, or DB."""
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from angie import cli, memory as storage


def turn(store, *, state="help_topic_list", action="A", before="first", after="second",
         text_after=None):
    observation = {"screen_type": "dialogue", "interface_context": "dialogue",
                   "state_context": state, "current_selection": before,
                   "visible_text": "Choose a topic"}
    outcome = {**observation, "current_selection": after}
    if text_after is not None:
        outcome["visible_text"] = text_after
    return store.event("turn", {"observation": observation,
                                "executed_action": {"action": action, "frames": 8},
                                "outcome": outcome}, session_id=store.session_id)


def claim(ids, statement="Button A changes the selection cursor", action="A"):
    return {"type": "strategy", "subject": "A Button Behavior in Help",
            "statement": statement, "action": action,
            "confidence": 0.8, "evidence_event_ids": ids}


class MemoryResetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data_patch = patch.object(storage, "DATA", self.root / "data")
        self.data_patch.start()
        self.store = storage.Memory("game-a")
        self.store.start_session()

    def tearDown(self):
        self.store.close()
        self.data_patch.stop()
        self.temp.cleanup()

    def learn(self):
        event_id = turn(self.store)
        self.assertEqual(self.store.consolidate({"world": [claim([event_id])],
                                                 "self": [], "revisions": []}, {event_id}), (1, 0))
        return event_id

    def test_learned_reset_keeps_audit_and_external_files(self):
        self.learn()
        prompt = self.root / "system_prompt.txt"
        rom = self.root / "game.gba"
        save = self.root / "game.sav"
        config = self.root / "config.json"
        for path in (prompt, rom, save, config):
            path.write_bytes(b"keep me")
        old_session = self.store.session_id
        before = self.store.status()
        result = self.store.reset("learned")
        after = self.store.status()
        self.assertEqual(before["active_learned"], 1)
        self.assertEqual(after["active_learned"], 0)
        self.assertEqual(result["new_epoch"], result["old_epoch"] + 1)
        self.assertEqual(self.store.session_id, old_session)
        self.assertEqual(self.store.retrieve("Button A selection", state="help_topic_list"), [])
        self.assertEqual(self.store.recent_completed_turns(), [])
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM memories WHERE active=0").fetchone()[0], 1)
        self.assertTrue(Path(result["backup_path"]).is_file())
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='turn'").fetchone()[0], 1)
        self.assertIn('"kind": "memory_reset"', self.store.log_path.read_text(encoding="utf-8"))
        self.assertTrue(all(path.read_bytes() == b"keep me" for path in (prompt, rom, save, config)))
        fresh = turn(self.store)
        self.assertEqual(self.store.consolidate({"world": [claim([fresh])],
                                                 "self": [], "revisions": []}, {fresh}), (1, 0))
        self.assertEqual(self.store.status()["active_learned"], 1)

    def test_session_only_reset_preserves_learned_but_discards_recent(self):
        old_event = self.learn()
        old_session = self.store.session_id
        old_epoch = self.store.epoch
        self.store.last_memory_activity = [{"old": True}]
        result = self.store.reset("session", backup=False)
        self.assertNotEqual(result["new_session_id"], old_session)
        self.assertEqual(self.store.epoch, old_epoch)
        self.assertEqual(self.store.recent_completed_turns(), [])
        self.assertEqual(self.store.completed_turn_count(), 0)
        self.assertEqual(self.store.last_memory_activity, [])
        self.assertEqual(len(self.store.retrieve("Button A selection", state="help_topic_list")), 1)
        self.assertEqual(self.store.start_session(), result["new_session_id"])
        self.assertEqual(self.store.recent_completed_turns(), [])
        self.assertEqual(self.store.db.execute("SELECT id FROM events WHERE id=?", (old_event,)).fetchone()[0], old_event)

    def test_full_reset_creates_new_epoch_and_session(self):
        self.learn()
        old_epoch, old_session = self.store.epoch, self.store.session_id
        self.store.db.execute("INSERT INTO goals(statement,status,evidence_ids,updated_at) VALUES ('old goal','active','[]','now')")
        self.store.db.execute("INSERT INTO entities(name,description,updated_at) VALUES ('old entity','','now')")
        self.store.db.commit()
        result = self.store.reset("full")
        self.assertEqual(self.store.epoch, old_epoch + 1)
        self.assertNotEqual(self.store.session_id, old_session)
        self.assertEqual(self.store.active_goal(), None)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM entities").fetchone()[0], 0)
        self.assertEqual(self.store.status()["active_learned"], 0)
        self.assertEqual(self.store.start_session(), result["new_session_id"])
        self.assertEqual(self.store.recent_completed_turns(), [])

    def test_reset_failure_rolls_back_every_database_change(self):
        self.learn()
        self.store.db.execute("CREATE TEMP TRIGGER reject_reset BEFORE INSERT ON events "
                              "WHEN NEW.kind='memory_reset' BEGIN SELECT RAISE(ABORT,'injected failure'); END")
        old_epoch, old_session = self.store.epoch, self.store.session_id
        with self.assertRaises(sqlite3.DatabaseError):
            self.store.reset("full", backup=False)
        self.assertEqual((self.store.epoch, self.store.session_id), (old_epoch, old_session))
        self.assertEqual(self.store.db.execute("SELECT active FROM memories").fetchone()[0], 1)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='memory_reset'").fetchone()[0], 0)

    def test_conflict_supersession_and_state_isolation(self):
        first = turn(self.store, state="help_topic_list", before="one", after="two")
        self.store.consolidate({"world": [claim([first])], "self": [], "revisions": []}, {first})
        article = turn(self.store, state="help_article", before="", after="", action="A",
                       text_after="Next article page")
        # A separate state can retain a different action claim.
        self.store.consolidate({"world": [claim([article], "Button A advances article text")],
                                "self": [], "revisions": []}, {article})
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM memories WHERE active=1").fetchone()[0], 2)
        second = turn(self.store, state="help_topic_list", before="two", after="three")
        third = turn(self.store, state="help_topic_list", before="three", after="four")
        alternative = claim([second, third], "Pressing A moves the selection cursor to the next topic")
        self.store.consolidate({"world": [alternative], "self": [], "revisions": []}, {second, third})
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM memories WHERE active=1").fetchone()[0], 2)
        self.assertEqual(self.store.db.execute("SELECT confirmations FROM memories WHERE state_context='help_topic_list'").fetchone()[0], 3)
        self.assertEqual([m["state_context"] for m in self.store.retrieve("Button A help article", state="help_article")],
                         ["help_article"])

    def test_same_state_conflicting_effect_supersedes_on_stronger_evidence(self):
        first = turn(self.store, before="one", after="two")
        self.store.consolidate({"world": [claim([first])], "self": [], "revisions": []}, {first})
        second = turn(self.store, before="", after="", text_after="Page two")
        third = turn(self.store, before="", after="", text_after="Page three")
        correction = claim([second, third], "Button A advances the dialogue text")
        self.store.consolidate({"world": [correction], "self": [], "revisions": []}, {second, third})
        rows = self.store.db.execute("SELECT active,contradictions,content FROM memories ORDER BY id").fetchall()
        self.assertEqual([(r["active"], r["contradictions"]) for r in rows], [(0, 1), (1, 0)])
        self.assertEqual(len(self.store.retrieve("Button A dialogue text", state="help_topic_list")), 1)

    def test_controller_schema_and_negative_evidence(self):
        ids = [turn(self.store, state="help_article", before="", after="")]
        self.assertEqual(self.store.retrieve("Button A help article", state="help_article"), [])
        ids.extend(turn(self.store, state="help_article", before="", after="") for _ in range(2))
        weak = claim(ids[:1], "Pressing A does nothing in the Help article")
        self.store.consolidate({"world": [weak], "self": [], "revisions": []}, set(ids))
        self.assertEqual(self.store.last_memory_activity[0]["reason"],
                         "no-op claim needs three same-state observations")
        strong = {**weak, "evidence_event_ids": ids}
        self.assertEqual(self.store.consolidate({"world": [strong], "self": [], "revisions": []}, set(ids)), (1, 0))
        self.assertEqual(self.store.db.execute("SELECT action FROM memories").fetchone()[0], "A")
        self.assertGreaterEqual(self.store.db.execute("SELECT no_ops FROM action_evidence WHERE action='A'").fetchone()[0], 3)
        recalled = self.store.retrieve("Button A help article", state="help_article")
        self.assertEqual(len(recalled), 1)
        self.assertEqual(recalled[0]["kind"], "action_evidence")

    def test_noop_from_different_screens_does_not_generalize(self):
        ids = []
        for label in ("Article one", "Article two", "Article three"):
            observation = {"interface_context": "dialogue", "state_context": "help_article",
                           "visible_text": label}
            ids.append(self.store.event("turn", {"observation": observation,
                                                  "executed_action": {"action": "A", "frames": 8},
                                                  "outcome": dict(observation)},
                                        session_id=self.store.session_id))
        self.assertEqual(self.store.retrieve("Button A help article", state="help_article"), [])
        self.store.consolidate({"world": [claim(ids, "Pressing A does nothing in Help articles")],
                                "self": [], "revisions": []}, set(ids))
        self.assertEqual(self.store.last_memory_activity[0]["reason"],
                         "no-op claim needs three same-state observations")

    def test_explicit_controller_field_accepts_noncanonical_subjects(self):
        for action in ("A", "B", "START"):
            with self.subTest(action=action):
                event_id = turn(self.store, state="choice_list", action=action)
                item = {**claim([event_id], f"{action} changes the selection cursor", action),
                        "subject": f"Control behavior observed for {action}"}
                self.assertEqual(self.store.consolidate({"world": [item], "self": [], "revisions": []},
                                                         {event_id}), (1, 0))
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM memories WHERE active=1").fetchone()[0], 3)

    def test_game_identity_filters_world_memory(self):
        self.learn()
        other = storage.Memory("game-b")
        try:
            self.assertEqual(other.retrieve("Button A selection", state="help_topic_list"), [])
            self.assertEqual(other.status()["active_learned"], 0)
        finally:
            other.close()

    def test_self_belief_conflict_retains_evidence_history(self):
        first = [self.store.event("turn", {"outcome": {"summary": "explored"}},
                                  session_id=self.store.session_id) for _ in range(3)]
        old = {"category": "preference", "statement": "I prefer exploring",
               "confidence": 0.6, "evidence_event_ids": first}
        self.store.consolidate({"world": [], "self": [old], "revisions": []}, set(first))
        second = [self.store.event("turn", {"outcome": {"summary": "avoided"}},
                                   session_id=self.store.session_id) for _ in range(4)]
        new = {**old, "statement": "I do not prefer exploring", "evidence_event_ids": second}
        self.store.consolidate({"world": [], "self": [new], "revisions": []}, set(second))
        rows = self.store.db.execute("SELECT active,contradictions,evidence_ids FROM self_beliefs ORDER BY id").fetchall()
        self.assertEqual([(r["active"], r["contradictions"]) for r in rows], [(0, 1), (1, 0)])
        self.assertEqual(json.loads(rows[0]["evidence_ids"]), first)

    def test_cli_status_and_reset_use_disposable_store(self):
        self.learn()
        with patch.object(cli, "rom_identity", return_value="game-a"):
            with patch.object(cli.sys, "argv", ["angie", "memory", "status"]), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(), 0)
                before = json.loads(out.getvalue())
            with patch.object(cli.sys, "argv", ["angie", "memory", "reset", "full", "--yes"]), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(), 0)
                result = json.loads(out.getvalue())
            with patch.object(cli.sys, "argv", ["angie", "memory", "status"]), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(), 0)
                after = json.loads(out.getvalue())
        self.assertEqual((before["active_learned"], after["active_learned"]), (1, 0))
        self.assertNotEqual(before["session_id"], after["session_id"])
        self.assertEqual(result["new_epoch"], after["memory_epoch"])


if __name__ == "__main__":
    unittest.main()
