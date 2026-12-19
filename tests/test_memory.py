import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from angie import memory as memory_module


class MemoryTests(unittest.TestCase):
    def test_persistence_evidence_and_revision(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(memory_module, "DATA", Path(folder)):
            store = memory_module.Memory()
            ids = [store.event("turn", {"outcome": f"screen {i}"}) for i in range(3)]
            counts = store.consolidate({
                "world": [{"subject": "door", "statement": "A door may open with A",
                           "confidence": 0.9, "evidence_event_ids": [ids[0]]}],
                "self": [{"category": "preference", "statement": "I prefer exploring doors",
                          "confidence": 0.6, "evidence_event_ids": ids},
                         {"category": "button_function", "statement": "A opens doors",
                          "confidence": 0.9, "evidence_event_ids": ids}],
                "revisions": [],
            }, set(ids))
            self.assertEqual(counts, (1, 1))
            store.close()

            store = memory_module.Memory()
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM memories WHERE active=1").fetchone()[0], 1)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM self_beliefs WHERE active=1").fetchone()[0], 1)
            store.consolidate({"world": [], "self": [], "revisions": [
                {"kind": "world", "id": 1, "replacement": "", "confidence": 0.1,
                 "evidence_event_ids": [ids[2]]}]}, set(ids))
            self.assertEqual(store.db.execute("SELECT active,contradictions FROM memories WHERE id=1").fetchone()[:], (0, 1))
            store.close()

    def test_unsupported_evidence_and_contradictions_remain_auditable(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(memory_module, "DATA", Path(folder)):
            store = memory_module.Memory()
            first = store.event("turn", {"observation": {"summary": "door closed"},
                                         "executed_action": {"action": "A"},
                                         "outcome": {"summary": "door closed"}})
            second = store.event("turn", {"observation": {"summary": "door closed"},
                                          "executed_action": {"action": "A"},
                                          "outcome": {"summary": "door open"}})
            unsupported = {"type": "semantic", "subject": "Button A",
                           "statement": "Button A advances the screen", "confidence": .8,
                           "evidence_event_ids": [first]}
            store.consolidate({"world": [unsupported], "self": [], "revisions": []}, {first})
            self.assertEqual(store.last_memory_activity[0]["reason"], "observed effect contradicts input claim")
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)

            missing = {"type": "semantic", "subject": "door", "statement": "The door is open",
                       "confidence": .8, "evidence_event_ids": [999999]}
            store.consolidate({"world": [missing], "self": [], "revisions": []}, {999999})
            self.assertEqual(store.last_memory_activity[0]["reason"], "invalid turn evidence")

            valid = {**missing, "evidence_event_ids": [second]}
            store.consolidate({"world": [valid], "self": [], "revisions": []}, {second})
            memory_id = store.db.execute("SELECT id FROM memories").fetchone()[0]
            store.consolidate({"world": [{**valid, "statement": "The door is not open"}],
                               "self": [], "revisions": []}, {second})
            self.assertEqual(store.last_memory_activity[0]["reason"], "contradicts active memory; use revision")
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
            store.consolidate({"world": [valid], "self": [], "revisions": []}, {second})
            self.assertEqual(store.db.execute("SELECT confirmations FROM memories").fetchone()[0], 1)
            store.consolidate({"world": [], "self": [], "revisions": [
                {"kind": "world", "id": memory_id, "replacement": "", "confidence": .2,
                 "evidence_event_ids": [first]}]}, {first})
            self.assertEqual(store.db.execute("SELECT active,contradictions FROM memories").fetchone()[:], (0, 2))
            store.close()


if __name__ == "__main__":
    unittest.main()
