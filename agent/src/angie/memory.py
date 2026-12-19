"""Append-only event log and revisable SQLite memories."""
from datetime import datetime, timezone
from contextlib import closing
from collections import Counter
import hashlib
import json
import re
import sqlite3
import uuid
from pathlib import Path
from .config import DATA, ROOT
from .emulator import BUTTONS
from .interaction import action_effect, interface_context, screen_signature, state_context, causal_turn
from .navigation import control_lessons, dialogue_reading, transient_screen, STATIC_STATES, HELP_STATES
from .history import HistoryArchive, install_memory_indexes, match_query

EVENT_VERSION = 3


def rom_identity() -> str:
    roms = sorted((ROOT / "roms").glob("*.gba"))
    if len(roms) != 1:
        return "unknown"
    digest = hashlib.sha256()
    with roms[0].open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def action_name(item: dict, subject: str, statement: str) -> str | None:
    explicit = item.get("action")
    if explicit is not None:
        return explicit.upper() if isinstance(explicit, str) and explicit.upper() in BUTTONS | {"WAIT"} else None
    for value in (subject, statement):
        match = re.search(r"\b(?:button\s+|press(?:ing)?\s+)(START|SELECT|RIGHT|LEFT|DOWN|UP|WAIT|A|B|L|R)\b|\b(START|SELECT|RIGHT|LEFT|DOWN|UP|WAIT|A|B|L|R)\s+button\b", value, re.I)
        if match:
            return (match.group(1) or match.group(2)).upper()
    return named_input(statement)


def subject_key(subject: str, action: str | None = None) -> str:
    if action:
        return "action:" + action
    words = re.findall(r"[a-z0-9]+", subject.casefold())
    return " ".join(word for word in words if word not in
                    {"behavior", "function", "context", "current", "the", "in", "of", "a", "an"})


def negative_claim(statement: str) -> bool:
    return bool(re.search(r"\b(?:does\s+not|do\s+not|no\s+(?:meaningful\s+)?(?:change|effect)|nothing|no.op|cannot|never)\b", statement, re.I))


def repeated_same_screen(events: list[dict]) -> bool:
    signatures = [screen_signature(event.get("observation")) for event in events]
    return len(signatures) >= 3 and signatures[0] is not None and len(set(signatures)) == 1


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def terms(value: str) -> set[str]:
    words = {word for word in re.findall(r"[a-z0-9]+", value.casefold())
             if len(word) > 2 and word not in {"the", "and", "for", "with", "this", "that", "from", "into",
                                               "button", "buttons", "screen", "press", "current"}}
    for button in re.findall(r"\b(?:button\s+([abrl])|([abrl])\s+button|press\s+([abrl]))\b", value.casefold()):
        words.add("button:" + next(part for part in button if part))
    return words


def normalized_fact(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def is_input_claim(subject: str, statement: str) -> bool:
    return bool(action_name({}, subject, statement) or re.match(r"^buttons?\b", subject, re.I) or
                re.search(r"\b(?:A|B|UP|DOWN|LEFT|RIGHT|START|SELECT|L|R)\b\s+(?:is\s+(?:the\s+|a\s+)?|may\s+|probably\s+)?(?:button\s+)?(?:confirm|advance|select|insert|open|close|move|cancel|back|type)\w*\b",
                          statement) or
                re.search(r"\b(?:press(?:ing)?\s+)?(?:A|B|UP|DOWN|LEFT|RIGHT|START|SELECT|L|R)\s+(?:button\s+)?(?:advances?|confirms?|selects?|inserts?|opens?|closes?|moves?|cancels?|goes?|types?)\b",
                          statement, re.I))


def effect_supports_claim(statement: str, effect: str) -> bool:
    text = statement.casefold()
    if negative_claim(statement):
        return effect == "no_meaningful_change"
    if re.search(r"\b(insert|inserts|type|types|character|letter)\b", text):
        return effect in {"inserted_character", "entered_text_changed"}
    if re.search(r"\b(confirm|confirms|finish|finishes|submit|submits|complete|completes)\b", text):
        return effect in {"interface_changed", "state_changed", "dialogue_advanced", "visible_text_changed"}
    if re.search(r"\b(selection|cursor|highlight)\b", text):
        return effect == "selection_changed"
    if re.search(r"\b(advance|advances)\b", text):
        return effect in {"dialogue_advanced", "visible_text_changed", "interface_changed", "state_changed", "scene_changed"}
    if re.search(r"\b(move|moves|navigate|navigates|highlight|highlights)\b", text):
        return effect in {"selection_changed", "scene_changed"}
    if re.search(r"\b(open|opens|close|closes|exit|exits)\b", text):
        return effect in {"interface_changed", "state_changed"}
    return effect != "no_meaningful_change"


def named_input(statement: str) -> str | None:
    match = re.search(r"\b(?:press(?:ing)?\s+)?(START|SELECT|RIGHT|LEFT|DOWN|UP|A|B|L|R)\s+"
                      r"(?:is\s+(?:the\s+|a\s+)?|may\s+|probably\s+)?(?:button\s+)?"
                      r"(?:confirm|advance|select|insert|open|close|move|cancel|back|type)\w*\b", statement, re.I)
    return match.group(1).upper() if match else None


def fact_polarity(value: str) -> bool:
    return bool(re.search(r"\b(not|never|no|cannot|can't|doesn't|isn't)\b", value.casefold()))


def fact_without_negation(value: str) -> str:
    return " ".join(word for word in re.findall(r"[a-z0-9]+", value.casefold())
                    if word not in {"not", "never", "no", "cannot", "can", "t", "doesn", "isn",
                                    "do", "does", "did"})


def decode_event(row: sqlite3.Row) -> dict:
    fields = set(row.keys())
    return {"id": row["id"], "at": row["at"], "kind": row["kind"],
            "schema_version": row["schema_version"] if "schema_version" in fields else 1,
            "session_id": row["session_id"] if "session_id" in fields else None,
            "memory_epoch": row["memory_epoch"] if "memory_epoch" in fields else 1,
            "step_number": row["step_number"] if "step_number" in fields else None,
            "game_id": row["game_id"] if "game_id" in fields else "unknown",
            **json.loads(row["payload"])}


def read_events(db_path: Path, *, session_id: str | None = None,
                before: int | None = None, after: int | None = None,
                limit: int = 100, legacy: bool = False) -> list[dict]:
    if not db_path.exists():
        return []
    clauses, values = [], []
    if legacy:
        clauses.append("session_id IS NULL")
    elif session_id is not None:
        clauses.append("session_id=?")
        values.append(session_id)
    if before is not None:
        clauses.append("id<?")
        values.append(before)
    if after is not None:
        clauses.append("id>?")
        values.append(after)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with closing(sqlite3.connect(db_path, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM events" + where + " ORDER BY id DESC LIMIT ?",
                          (*values, max(1, min(limit, 200)))).fetchall()
    return [decode_event(row) for row in reversed(rows)]


def latest_event(db_path: Path, kind: str, session_id: str | None) -> dict | None:
    if not db_path.exists() or session_id is None:
        return None
    with closing(sqlite3.connect(db_path, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM events WHERE session_id=? AND kind=? ORDER BY id DESC LIMIT 1",
                         (session_id, kind)).fetchone()
    return decode_event(row) if row else None


def read_sessions(db_path: Path) -> list[dict]:
    if not db_path.exists():
        return []
    with closing(sqlite3.connect(db_path, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT session_id,MIN(at) AS started_at,MAX(at) AS last_at,COUNT(*) AS event_count,"
                          "MAX(step_number) AS last_step FROM events "
                          "GROUP BY session_id ORDER BY MAX(id) DESC").fetchall()
        sessions = []
        for row in rows:
            session = dict(row)
            latest = db.execute("SELECT * FROM events WHERE session_id IS ? ORDER BY id DESC LIMIT 1",
                                (row["session_id"],)).fetchone()
            turn = db.execute("SELECT * FROM events WHERE session_id IS ? AND kind='turn' ORDER BY id DESC LIMIT 1",
                              (row["session_id"],)).fetchone()
            status = db.execute("SELECT * FROM events WHERE session_id IS ? AND kind='status' ORDER BY id DESC LIMIT 1",
                                (row["session_id"],)).fetchone()
            event = decode_event(latest)
            last_turn = decode_event(turn) if turn else {}
            scene = last_turn.get("outcome") or last_turn.get("result") or last_turn.get("observation") or {}
            session.update(game_id=event["game_id"], memory_epoch=event["memory_epoch"],
                           summary=scene.get("summary", ""),
                           status=decode_event(status).get("status", "UNKNOWN") if status else "UNKNOWN")
            sessions.append(session)
    return sessions


class Memory:
    def __init__(self, game_id: str = "unknown"):
        (DATA / "logs").mkdir(parents=True, exist_ok=True)
        (DATA / "memory").mkdir(parents=True, exist_ok=True)
        self.log_path = DATA / "logs" / "events.jsonl"
        self.db_path = DATA / "memory" / "angie.sqlite3"
        self.db = sqlite3.connect(self.db_path, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.game_id = game_id
        self.last_memory_activity: list[dict] = []
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL,
                payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY, type TEXT NOT NULL, subject TEXT NOT NULL,
                content TEXT NOT NULL, confidence REAL NOT NULL,
                created_at TEXT NOT NULL, last_seen TEXT NOT NULL,
                evidence_ids TEXT NOT NULL, confirmations INTEGER NOT NULL DEFAULT 1,
                contradictions INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1);
            CREATE TABLE IF NOT EXISTS self_beliefs (
                id INTEGER PRIMARY KEY, category TEXT NOT NULL, statement TEXT NOT NULL,
                confidence REAL NOT NULL, evidence_ids TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                contradictions INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1);
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, description TEXT, updated_at TEXT);
            CREATE TABLE IF NOT EXISTS goals (
                id INTEGER PRIMARY KEY, statement TEXT NOT NULL, status TEXT NOT NULL,
                evidence_ids TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS memory_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS action_evidence (
                id INTEGER PRIMARY KEY, game_id TEXT NOT NULL, state_context TEXT NOT NULL,
                action TEXT NOT NULL, effect TEXT NOT NULL, observations INTEGER NOT NULL DEFAULT 0,
                confirmations INTEGER NOT NULL DEFAULT 0, no_ops INTEGER NOT NULL DEFAULT 0,
                contradictions INTEGER NOT NULL DEFAULT 0, evidence_ids TEXT NOT NULL,
                last_seen TEXT NOT NULL, memory_epoch INTEGER NOT NULL DEFAULT 1,
                UNIQUE(game_id,state_context,action,effect,memory_epoch));
            CREATE TABLE IF NOT EXISTS game_controls (
                game_id TEXT NOT NULL, memory_epoch INTEGER NOT NULL, action TEXT NOT NULL,
                role TEXT NOT NULL, source TEXT NOT NULL, confidence REAL NOT NULL,
                confirmations INTEGER NOT NULL DEFAULT 1, contradictions INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(game_id,memory_epoch,action,role));
            CREATE TABLE IF NOT EXISTS state_failures (
                game_id TEXT NOT NULL, memory_epoch INTEGER NOT NULL, signature TEXT NOT NULL,
                action TEXT NOT NULL, failures INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(game_id,memory_epoch,signature,action));
        """)
        # Additive migration: legacy payloads and IDs remain untouched.
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(events)")}
        for name, definition in (("schema_version", "INTEGER NOT NULL DEFAULT 1"),
                                 ("session_id", "TEXT"), ("step_number", "INTEGER"),
                                 ("memory_epoch", "INTEGER NOT NULL DEFAULT 1")):
            if name not in columns:
                self.db.execute(f"ALTER TABLE events ADD COLUMN {name} {definition}")
        memory_columns = {row[1] for row in self.db.execute("PRAGMA table_info(memories)")}
        if "interface_context" not in memory_columns:
            self.db.execute("ALTER TABLE memories ADD COLUMN interface_context TEXT NOT NULL DEFAULT 'unknown'")
        for table, additions in (("memories", (("memory_epoch", "INTEGER NOT NULL DEFAULT 1"),
                                                  ("game_id", "TEXT NOT NULL DEFAULT 'unknown'"),
                                                  ("state_context", "TEXT NOT NULL DEFAULT 'unknown'"),
                                                  ("action", "TEXT"), ("subject_key", "TEXT"))),
                                 ("self_beliefs", (("memory_epoch", "INTEGER NOT NULL DEFAULT 1"),)),
                                 ("goals", (("memory_epoch", "INTEGER NOT NULL DEFAULT 1"),))):
            existing = {row[1] for row in self.db.execute(f"PRAGMA table_info({table})")}
            for name, definition in additions:
                if name not in existing:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        self.db.execute("INSERT OR IGNORE INTO memory_meta(key,value) VALUES "
                        "('memory_epoch','1'),('session_id',''),('pending_session','0')")
        original_game = self.db.execute("SELECT value FROM memory_meta WHERE key='original_game_id'").fetchone()
        if original_game is None or (original_game[0] == "unknown" and game_id != "unknown"):
            self.db.execute("INSERT OR REPLACE INTO memory_meta(key,value) VALUES ('original_game_id',?)", (game_id,))
            if game_id != "unknown":
                self.db.execute("UPDATE memories SET game_id=? WHERE game_id='unknown'", (game_id,))
        if "game_id" not in columns:
            self.db.execute("ALTER TABLE events ADD COLUMN game_id TEXT NOT NULL DEFAULT 'unknown'")
            # Pre-migration events had no per-game scope. Attribute them only to
            # the original recorded game, never to whichever game opens this DB.
            original = self.meta('original_game_id') or 'unknown'
            self.db.execute("UPDATE events SET game_id=?", (original,))
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_events_session_step ON events(session_id,step_number,id)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_events_epoch_session ON events(memory_epoch,session_id,kind,id)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(memory_epoch,game_id,active,state_context)")
        self.db.commit()
        self.db.execute("PRAGMA journal_mode=WAL")
        install_memory_indexes(self.db)
        self.history = HistoryArchive(self.db)

    def meta(self, key: str) -> str:
        row = self.db.execute("SELECT value FROM memory_meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else ""

    @property
    def epoch(self) -> int:
        return int(self.meta("memory_epoch"))

    @property
    def session_id(self) -> str | None:
        return self.meta("session_id") or None

    def start_session(self) -> str:
        if self.meta("pending_session") == "1" and self.session_id:
            with self.db:
                self.db.execute("UPDATE memory_meta SET value='0' WHERE key='pending_session'")
            self.last_memory_activity = []
            return self.session_id
        session_id = uuid.uuid4().hex
        with self.db:
            self.db.execute("UPDATE memory_meta SET value=? WHERE key='session_id'", (session_id,))
        self.last_memory_activity = []
        return session_id

    def close(self):
        self.db.close()

    def validate_session(self, session_id: str) -> int:
        if not isinstance(session_id, str) or not re.fullmatch(r"[0-9a-f]{32}", session_id):
            raise ValueError("Choose a recorded run")
        row = self.db.execute("SELECT game_id,memory_epoch FROM events WHERE session_id=? ORDER BY id DESC LIMIT 1",
                              (session_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown run")
        if row["game_id"] != self.game_id or row["memory_epoch"] != self.epoch:
            raise ValueError("This run belongs to another game or an earlier memory reset; its journal can still be viewed")
        return self.db.execute("SELECT COALESCE(MAX(step_number),0) FROM events WHERE session_id=?",
                               (session_id,)).fetchone()[0]

    def resume_session(self, session_id: str) -> int:
        step_number = self.validate_session(session_id)
        with self.db:
            self.db.execute("UPDATE memory_meta SET value=? WHERE key='session_id'", (session_id,))
            self.db.execute("UPDATE memory_meta SET value='0' WHERE key='pending_session'")
        self.last_memory_activity = []
        return step_number

    def event(self, kind: str, payload: dict, *, session_id: str | None = None,
              step_number: int | None = None) -> int:
        at = now()
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO events(at,kind,payload,schema_version,session_id,step_number,memory_epoch,game_id) VALUES (?,?,?,?,?,?,?,?)",
                (at, kind, encoded, EVENT_VERSION, session_id, step_number, self.epoch, self.game_id))
            event_id = cursor.lastrowid
            if kind == "turn" and (payload.get("outcome") or payload.get("result")):
                self._record_action_evidence(event_id, payload)
                information = self._record_information(event_id, payload)
                if information:
                    payload.setdefault("memory_writes", []).extend(information)
                    self.db.execute("UPDATE events SET payload=? WHERE id=?",
                                    (json.dumps(payload, ensure_ascii=False, separators=(",", ":")), event_id))
            self.history.record({**payload, 'id': event_id, 'at': at, 'kind': kind,
                                 'session_id': session_id, 'step_number': step_number,
                                 'memory_epoch': self.epoch, 'game_id': self.game_id})
        line = json.dumps({"id": event_id, "at": at, "kind": kind,
                           "schema_version": EVENT_VERSION, "session_id": session_id,
                           "step_number": step_number, "memory_epoch": self.epoch, "game_id": self.game_id,
                           **payload}, ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as out:
            out.write(line + "\n")
        return event_id

    def _record_action_evidence(self, event_id: int, turn: dict) -> None:
        if not causal_turn(turn):
            return
        before = turn.get("observation") or {}
        after = turn.get("outcome") or turn.get("result") or {}
        if dialogue_reading(before) or dialogue_reading(after):
            return
        decision = turn.get("executed_action") or turn.get("decision") or {}
        action = decision.get("action") if isinstance(decision, dict) else None
        state = state_context(before)
        if action not in BUTTONS | {"WAIT"} or state == "unknown":
            return
        effect = turn.get("observed_effect") or action_effect(before, after, decision)["observed_effect"]
        if effect == "observation_reclassified":
            return
        learned_role = None
        if state in {"tutorial_text", "scrolling_explanation", "npc_dialogue", "help_article"} and effect in {
                "dialogue_advanced", "visible_text_changed"}:
            learned_role = "advance"
        elif state in {"menu", "choice_list", "help_topic_list", "inventory", "grid", "tabs"} and effect == "selection_changed":
            learned_role = "movement"
        if learned_role and action != "WAIT":
            self.db.execute("INSERT INTO game_controls VALUES (?,?,?,?,?,0.65,1,0) "
                            "ON CONFLICT(game_id,memory_epoch,action,role) DO UPDATE SET "
                            "confirmations=confirmations+1,confidence=MAX(confidence,excluded.confidence)",
                            (self.game_id, self.epoch, action, learned_role, f"observed {effect} in {state}"))
        signature = screen_signature(before)
        if signature:
            encoded_signature = json.dumps(signature, ensure_ascii=False)
            if effect == "no_meaningful_change" and signature == screen_signature(after):
                self.db.execute("INSERT INTO state_failures VALUES (?,?,?,?,1) ON CONFLICT(game_id,memory_epoch,signature,action) DO UPDATE SET failures=failures+1",
                                (self.game_id, self.epoch, encoded_signature, action))
            elif effect != "no_meaningful_change":
                self.db.execute("DELETE FROM state_failures WHERE game_id=? AND memory_epoch=? AND signature=? AND action=?",
                                (self.game_id, self.epoch, encoded_signature, action))
        if action == "WAIT":
            return
        peers = self.db.execute("SELECT id,effect FROM action_evidence WHERE game_id=? AND state_context=? "
                                "AND action=? AND memory_epoch=?", (self.game_id, state, action, self.epoch)).fetchall()
        for peer in peers:
            if peer["effect"] != effect:
                self.db.execute("UPDATE action_evidence SET contradictions=contradictions+1 WHERE id=?", (peer["id"],))
        self.db.execute("INSERT INTO action_evidence(game_id,state_context,action,effect,observations,confirmations,"
                        "no_ops,contradictions,evidence_ids,last_seen,memory_epoch) VALUES (?,?,?,?,1,1,?,?,?, ?,?) "
                        "ON CONFLICT(game_id,state_context,action,effect,memory_epoch) DO UPDATE SET "
                        "observations=observations+1,confirmations=confirmations+1,"
                        "no_ops=no_ops+excluded.no_ops,contradictions=contradictions+excluded.contradictions,"
                        "evidence_ids=json_insert(action_evidence.evidence_ids,'$[#]',?),last_seen=excluded.last_seen",
                        (self.game_id, state, action, effect, int(effect == "no_meaningful_change"),
                         len([p for p in peers if p["effect"] != effect]), json.dumps([event_id]), now(),
                         self.epoch, event_id))

    def _record_information(self, event_id, turn):
        """Remember a completed page as an attributed quotation, not an inferred rule."""
        writes = []
        for stage, observation, stable in (
            ("observation", turn.get("observation") or {}, turn.get("input_stabilization", {}).get("stable") is True),
            ("outcome", turn.get("outcome") or turn.get("result") or {}, turn.get("result_stable") is True)):
            if not isinstance(observation, dict):
                continue
            state = state_context(observation)
            ready = (observation.get("dialogue_text_status") == "complete"
                     or observation.get("continuation_marker_visible") is True)
            text = str(observation.get("visible_text") or "").strip()
            if (not stable or not ready or dialogue_reading(observation) or transient_screen(observation)
                    or state not in STATIC_STATES | HELP_STATES | {"menu_dialogue"}
                    or not 16 <= len(text) <= 1600):
                continue
            content = "The game says: " + " ".join(text.split())
            row = self.db.execute("SELECT id,evidence_ids FROM memories WHERE active=1 AND memory_epoch=? "
                                  "AND game_id=? AND subject='In-game information' AND content=?",
                                  (self.epoch, self.game_id, content)).fetchone()
            if row:
                evidence = set(json.loads(row["evidence_ids"]))
                if event_id not in evidence:
                    self.db.execute("UPDATE memories SET evidence_ids=?,last_seen=? WHERE id=?",
                                    (json.dumps(sorted(evidence | {event_id})), now(), row["id"]))
                continue
            cursor = self.db.execute("INSERT INTO memories(type,subject,content,confidence,created_at,last_seen,evidence_ids,"
                                     "interface_context,memory_epoch,game_id,state_context,action,subject_key) "
                                     "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                     ("semantic", "In-game information", content, .8, now(), now(), json.dumps([event_id]),
                                      "general", self.epoch, self.game_id, "general", "", "information"))
            writes.append({"operation": "created", "kind": "world", "id": cursor.lastrowid,
                           "statement": content, "source_stage": stage, "evidence_event_ids": [event_id]})
        return writes

    def learn_controls(self, observation: dict) -> None:
        """Tutorial text is evidence about this game's controls, separate from reflection."""
        lessons = control_lessons(observation)
        if not lessons:
            return
        with self.db:
            for action, role, source in lessons:
                for individual in role.split():
                    self.db.execute("INSERT INTO game_controls VALUES (?,?,?,?,?,0.85,1,0) "
                                    "ON CONFLICT(game_id,memory_epoch,action,role) DO UPDATE SET "
                                    "source=excluded.source,confidence=MAX(confidence,excluded.confidence)",
                                    (self.game_id, self.epoch, action, individual, source))

    def controls(self) -> list[dict]:
        rows = self.db.execute("SELECT action,role,source,confidence,confirmations,contradictions "
                               "FROM game_controls WHERE game_id=? AND memory_epoch=? ORDER BY action,role",
                               (self.game_id, self.epoch)).fetchall()
        return [dict(row) for row in rows]

    def blocked_actions(self, observation: dict) -> dict[str, int]:
        signature = screen_signature(observation)
        if not signature:
            return {}
        rows = self.db.execute("SELECT action,failures FROM state_failures WHERE game_id=? AND memory_epoch=? AND signature=?",
                               (self.game_id, self.epoch, json.dumps(signature, ensure_ascii=False))).fetchall()
        return {row["action"]: row["failures"] for row in rows if row["failures"] >= (1 if row["action"] == "WAIT" else 2)}

    def _same_screen_noop_count(self, row: sqlite3.Row) -> int:
        ids = json.loads(row["evidence_ids"])[-200:]
        if len(ids) < 3:
            return 0
        placeholders = ",".join("?" for _ in ids)
        counts = Counter()
        for event in self.db.execute(f"SELECT payload FROM events WHERE id IN ({placeholders}) AND memory_epoch=?",
                                     (*ids, self.epoch)):
            signature = screen_signature(json.loads(event[0]).get("observation"))
            if signature:
                counts[signature] += 1
        return max(counts.values(), default=0)

    def recent(self, limit: int = 8) -> list[dict]:
        rows = self.db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [decode_event(r) for r in reversed(rows)]

    def recent_turns(self, limit: int = 8) -> list[dict]:
        rows = self.db.execute("SELECT * FROM events WHERE kind='turn' AND memory_epoch=? "
                               "AND (?='' OR session_id=?) ORDER BY id DESC LIMIT ?",
                               (self.epoch, self.session_id or "", self.session_id, limit)).fetchall()
        return [decode_event(r) for r in reversed(rows)]

    def completed_turn_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM events WHERE kind='turn' AND "
                               "memory_epoch=? AND (?='' OR session_id=?) AND "
                               "(json_extract(payload,'$.outcome') IS NOT NULL OR "
                               "json_extract(payload,'$.result') IS NOT NULL)",
                               (self.epoch, self.session_id or "", self.session_id)).fetchone()[0]

    def recent_completed_turns(self, limit: int = 8) -> list[dict]:
        rows = self.db.execute("SELECT * FROM events WHERE kind='turn' AND "
                               "memory_epoch=? AND (?='' OR session_id=?) AND "
                               "(json_extract(payload,'$.outcome') IS NOT NULL OR "
                               "json_extract(payload,'$.result') IS NOT NULL) "
                               "ORDER BY id DESC LIMIT ?", (self.epoch, self.session_id or "", self.session_id, limit)).fetchall()
        return [decode_event(r) for r in reversed(rows)]

    def recent_decision_events(self, limit: int = 8) -> list[dict]:
        """Input attempts, including discards; never use this as learning evidence."""
        rows = self.db.execute("SELECT * FROM events WHERE memory_epoch=? "
                               "AND (?='' OR session_id=?) "
                               "AND kind IN ('turn','stale_decision','decision_cancelled') "
                               "ORDER BY id DESC LIMIT ?",
                               (self.epoch, self.session_id or "", self.session_id, limit)).fetchall()
        return [decode_event(r) for r in reversed(rows)]

    def retrieve(self, query: str, limit: int = 5, interface: str | None = None,
                 state: str | None = None) -> list[dict]:
        """Rank a small candidate pool; callers depend on this interface, not its ranking method."""
        tokens = terms(query)
        match = match_query(query)
        if not match or limit <= 0:
            return []
        candidates = []
        for table, field in (("memories", "content"), ("self_beliefs", "statement")):
            game_clause = " AND game_id=?" if table == "memories" else ""
            parameters = (self.epoch, self.game_id) if table == "memories" else (self.epoch,)
            index = table + '_fts'
            for row in self.db.execute(f"SELECT {table}.* FROM {table} JOIN {index} ON {index}.rowid={table}.id "
                                      f"WHERE active=1 AND memory_epoch=?{game_clause} AND {index} MATCH ? "
                                      f"ORDER BY {index}.rank,{table}.id DESC LIMIT 256", (*parameters, match)):
                record = dict(row)
                if table == "memories" and interface is not None and is_input_claim(record["subject"], record[field]):
                    if record["interface_context"] != interface and record["interface_context"] != "general":
                        continue
                if table == "memories" and (record.get("action") or action_name({}, record["subject"], record[field])):
                    specific = record.get("state_context") or "unknown"
                    if state is not None and specific not in {state, "general"}:
                        # Legacy broad dialogue/menu claims cannot be trusted in a specific state.
                        continue
                haystack = f"{record[field]} {record.get('subject', record.get('category', ''))}"
                overlap = len(tokens & terms(haystack))
                if overlap:
                    score = 3 * overlap + float(record["confidence"]) + min(record.get("confirmations", 1), 5) / 10
                    candidates.append((score, record["id"], table, field, record))
        if state and state != "unknown":
            evidence_rows = self.db.execute(
                "SELECT * FROM action_evidence WHERE memory_epoch=? AND game_id=? AND state_context=?",
                (self.epoch, self.game_id, state)).fetchall()
            by_action = {}
            for row in evidence_rows:
                by_action.setdefault(row["action"], []).append(row)
            for action, rows in by_action.items():
                rows.sort(key=lambda row: row["observations"], reverse=True)
                strongest = rows[0]
                if len(rows) > 1 and rows[1]["observations"] >= strongest["observations"]:
                    continue
                count = (self._same_screen_noop_count(strongest) if strongest["effect"] == "no_meaningful_change"
                         else strongest["observations"])
                minimum = 3 if strongest["effect"] == "no_meaningful_change" else 2
                if count < minimum:
                    continue
                phrase = (f"In {state.replace('_', ' ')}, Button {action} produced "
                          f"{strongest['effect'].replace('_', ' ')} in {count} comparable observed turns.")
                overlap = len(tokens & terms(phrase))
                if overlap:
                    record = {"id": strongest["id"], "kind": "action_evidence", "subject": f"Button {action}",
                              "content": phrase, "confidence": round(strongest["observations"] /
                              (strongest["observations"] + strongest["contradictions"] + 1), 2),
                              "game_id": self.game_id, "state_context": state, "action": action,
                              "observed_effect": strongest["effect"],
                              "confirmations": strongest["confirmations"],
                              "contradictions": strongest["contradictions"]}
                    candidates.append((3 * overlap + 5 + record["confidence"], strongest["id"],
                                       "action_evidence", "content", record))
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        selected, seen, selected_actions = [], [], set()
        for _, _, table, field, record in candidates:
            if len(selected) >= max(0, limit):
                break
            fact = terms(record[field])
            action_key = None
            if table in {"memories", "action_evidence"}:
                action = record.get("action") or action_name({}, record["subject"], record[field])
                if action:
                    action_key = (record["game_id"], record.get("state_context") or record["interface_context"], action)
                    if action_key in selected_actions:
                        continue
            if any(len(fact & prior) / max(1, len(fact | prior)) >= 0.8 for prior in seen):
                continue
            selected.append({"kind": table, **record})
            if action_key:
                selected_actions.add(action_key)
            seen.append(fact)
        return selected

    def search_history(self, query: str = '', limit: int = 4, *, event_id=None,
                       after=None, before=None, exclude_ids=()) -> list[dict]:
        return self.history.search(query, game_id=self.game_id, epoch=self.epoch,
                                   limit=limit, event_id=event_id, after=after, before=before,
                                   exclude_ids=exclude_ids)

    def active_goal(self) -> str | None:
        row = self.db.execute("SELECT statement FROM goals WHERE status='active' AND memory_epoch=? ORDER BY id DESC LIMIT 1",
                              (self.epoch,)).fetchone()
        return row["statement"] if row else None

    def status(self) -> dict:
        active = self.db.execute("SELECT type,interface_context,state_context,COUNT(*) AS n FROM memories "
                                 "WHERE active=1 AND memory_epoch=? AND game_id=? "
                                 "GROUP BY type,interface_context,state_context", (self.epoch, self.game_id)).fetchall()
        inactive = self.db.execute("SELECT COUNT(*) FROM memories WHERE active=0 OR memory_epoch<>?", (self.epoch,)).fetchone()[0]
        other_game_active = self.db.execute("SELECT COUNT(*) FROM memories WHERE active=1 AND memory_epoch=? AND game_id<>?",
                                            (self.epoch, self.game_id)).fetchone()[0]
        self_active = self.db.execute("SELECT COUNT(*) FROM self_beliefs WHERE active=1 AND memory_epoch=?", (self.epoch,)).fetchone()[0]
        self_inactive = self.db.execute("SELECT COUNT(*) FROM self_beliefs WHERE active=0 OR memory_epoch<>?", (self.epoch,)).fetchone()[0]
        active_goals = self.db.execute("SELECT COUNT(*) FROM goals WHERE status='active' AND memory_epoch=?", (self.epoch,)).fetchone()[0]
        entities = self.db.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        event_count = self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        last = self.db.execute("SELECT at FROM events WHERE kind='reflection' AND memory_epoch=? ORDER BY id DESC LIMIT 1",
                               (self.epoch,)).fetchone()
        reset = self.db.execute("SELECT at FROM events WHERE kind='memory_reset' ORDER BY id DESC LIMIT 1").fetchone()
        return {"memory_epoch": self.epoch, "session_id": self.session_id, "game_id": self.game_id,
                "active_learned": sum(row["n"] for row in active) + self_active + active_goals + entities,
                "inactive_or_prior_epoch": inactive + self_inactive,
                "other_game_active": other_game_active,
                "by_type": {**{row["type"]: sum(r["n"] for r in active if r["type"] == row["type"]) for row in active},
                            "self": self_active, "goals": active_goals, "entities": entities},
                "by_interface_state": {f"{row['interface_context']}/{row['state_context']}":
                                       sum(r["n"] for r in active if r["interface_context"] == row["interface_context"]
                                           and r["state_context"] == row["state_context"]) for row in active},
                "action_evidence": self.db.execute("SELECT COUNT(*) FROM action_evidence WHERE memory_epoch=? AND game_id=?",
                                                   (self.epoch, self.game_id)).fetchone()[0],
                "historical_turns_available": self.db.execute("SELECT COUNT(*) FROM history_entries WHERE memory_epoch=? AND game_id=?",
                                                            (self.epoch, self.game_id)).fetchone()[0],
                "database_path": str(self.db_path), "event_log_path": str(self.log_path),
                "event_count": event_count,
                "event_log_bytes": self.log_path.stat().st_size if self.log_path.exists() else 0,
                "last_reflection_at": last[0] if last else None,
                "last_memory_reset_at": reset[0] if reset else None}

    def reset(self, scope: str, *, backup: bool = True) -> dict:
        if scope not in {"learned", "session", "full"}:
            raise ValueError("Unknown memory reset scope")
        old_epoch, old_session = self.epoch, self.session_id
        new_epoch = old_epoch + int(scope in {"learned", "full"})
        new_session = uuid.uuid4().hex if scope in {"session", "full"} else old_session
        deactivated_counts = {"world": 0, "self": 0, "goals": 0,
                              "entities": 0, "action_evidence_excluded": 0}
        if new_epoch != old_epoch:
            for name, query in (
                ("world", "SELECT COUNT(*) FROM memories WHERE active=1 AND memory_epoch=?"),
                ("self", "SELECT COUNT(*) FROM self_beliefs WHERE active=1 AND memory_epoch=?"),
                ("goals", "SELECT COUNT(*) FROM goals WHERE status='active' AND memory_epoch=?"),
                ("action_evidence_excluded", "SELECT COUNT(*) FROM action_evidence WHERE memory_epoch=?"),
            ):
                deactivated_counts[name] = self.db.execute(query, (old_epoch,)).fetchone()[0]
            deactivated_counts["entities"] = self.db.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        backup_path = None
        if backup and scope in {"learned", "full"}:
            backup_path = self.db_path.with_name(
                f"angie-before-reset-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.sqlite3")
            with closing(sqlite3.connect(backup_path)) as destination:
                self.db.backup(destination)
        payload = {"scope": scope, "old_epoch": old_epoch, "new_epoch": new_epoch,
                   "old_session_id": old_session, "new_session_id": new_session,
                   "event_history_retained": True, "deactivated_counts": deactivated_counts}
        stamp = now()
        try:
            with self.db:
                if new_epoch != old_epoch:
                    self.db.execute("UPDATE memories SET active=0 WHERE active=1 AND memory_epoch=?", (old_epoch,))
                    self.db.execute("UPDATE self_beliefs SET active=0 WHERE active=1 AND memory_epoch=?", (old_epoch,))
                    self.db.execute("UPDATE goals SET status='inactive' WHERE status='active' AND memory_epoch=?", (old_epoch,))
                    self.db.execute("DELETE FROM entities")
                    self.db.execute("UPDATE memory_meta SET value=? WHERE key='memory_epoch'", (str(new_epoch),))
                if new_session != old_session:
                    self.db.execute("UPDATE memory_meta SET value=? WHERE key='session_id'", (new_session or "",))
                    self.db.execute("UPDATE memory_meta SET value='1' WHERE key='pending_session'")
                cursor = self.db.execute(
                    "INSERT INTO events(at,kind,payload,schema_version,session_id,step_number,memory_epoch) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (stamp, "memory_reset", json.dumps(payload, separators=(",", ":")),
                     EVENT_VERSION, new_session, None, new_epoch))
                event_id = cursor.lastrowid
        except Exception:
            raise
        self.last_memory_activity = []
        audit = {"id": event_id, "at": stamp, "kind": "memory_reset", "schema_version": EVENT_VERSION,
                 "session_id": new_session, "step_number": None, "memory_epoch": new_epoch, **payload}
        log_warning = None
        try:
            with self.log_path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(audit, ensure_ascii=False) + "\n")
        except OSError as exc:
            log_warning = f"SQLite reset committed, but JSONL append failed: {exc}"
        return {**payload, "backup_path": str(backup_path) if backup_path else None,
                "persistent_memories_deactivated": new_epoch != old_epoch,
                "caches_cleared": True, "event_log_warning": log_warning,
                "status": self.status()}

    def consolidate(self, reflection: dict, valid_ids: set[int]) -> tuple[int, int]:
        with self.db:
            return self._consolidate(reflection, valid_ids)

    def _consolidate(self, reflection: dict, valid_ids: set[int]) -> tuple[int, int]:
        counts = [0, 0]
        self.last_memory_activity = []
        cited_events = {}
        for event_id in valid_ids:
            if type(event_id) is not int:
                continue
            row = self.db.execute("SELECT payload FROM events WHERE id=? AND kind='turn' AND memory_epoch=? "
                                  "AND (?='' OR session_id=?)",
                                  (event_id, self.epoch, self.session_id or "", self.session_id)).fetchone()
            if row:
                event = json.loads(row[0])
                if event.get("outcome") or event.get("result"):
                    cited_events[event_id] = event
        valid_ids = set(cited_events)
        for item in reflection.get("revisions", [])[:6]:
            if not isinstance(item, dict) or item.get("kind") not in {"world", "self"}:
                continue
            table = "memories" if item["kind"] == "world" else "self_beliefs"
            column = "content" if item["kind"] == "world" else "statement"
            identity, replacement, confidence = item.get("id"), item.get("replacement"), item.get("confidence")
            evidence = item.get("evidence_event_ids", [])
            if (type(identity) is not int or not isinstance(replacement, str)
                or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1
                or not isinstance(evidence, list) or not evidence
                or not all(type(i) is int and i in valid_ids for i in evidence)):
                continue
            old = self.db.execute(f"SELECT * FROM {table} WHERE id=? AND active=1 AND memory_epoch=?",
                                  (identity, self.epoch)).fetchone()
            if old and table == "memories" and old["game_id"] != self.game_id:
                old = None
            if not old:
                self.last_memory_activity.append({"operation": "rejected", "kind": item["kind"],
                                                  "reason": "unknown or inactive memory", "candidate": item})
                continue
            if table == "memories" and replacement.strip() and (old["action"] or is_input_claim(old["subject"], replacement)):
                if any(not causal_turn(cited_events[i]) for i in evidence):
                    self.last_memory_activity.append({"operation": "rejected", "kind": item["kind"],
                                                      "reason": "untrustworthy action timing", "candidate": item})
                    continue
                contexts = {interface_context(cited_events[event_id].get("observation")) for event_id in evidence}
                states = {state_context(cited_events[event_id].get("observation")) for event_id in evidence}
                if contexts != {old["interface_context"]} or states != {old["state_context"]}:
                    self.last_memory_activity.append({"operation": "rejected", "kind": item["kind"],
                                                      "reason": "revision evidence is from another interface", "candidate": item})
                    continue
                tested_action = old["action"] or action_name({}, old["subject"], replacement)
                if tested_action:
                    effects = []
                    for event_id in evidence:
                        turn = cited_events[event_id]
                        decision = turn.get("executed_action") or turn.get("decision") or {}
                        if decision.get("action") != tested_action:
                            break
                        effects.append(action_effect(turn.get("observation") or {},
                                                     turn.get("outcome") or turn.get("result") or {},
                                                     decision)["observed_effect"])
                    if len(effects) != len(evidence) or any(not effect_supports_claim(replacement, e) for e in effects):
                        self.last_memory_activity.append({"operation": "rejected", "kind": item["kind"],
                                                          "reason": "revision effect lacks cited support", "candidate": item})
                        continue
                    if negative_claim(replacement) and (len(set(evidence)) < 3 or
                                                       not repeated_same_screen([cited_events[i] for i in evidence])):
                        self.last_memory_activity.append({"operation": "rejected", "kind": item["kind"],
                                                          "reason": "no-op revision needs three same-state observations", "candidate": item})
                        continue
            ids = sorted(set(json.loads(old["evidence_ids"])) | set(evidence))
            when = "last_seen" if table == "memories" else "updated_at"
            self.db.execute(f"UPDATE {table} SET {column}=?,confidence=?,evidence_ids=?,{when}=?,contradictions=contradictions+1,active=? WHERE id=?",
                            (replacement, min(float(confidence), float(old["confidence"]), 0.8),
                             json.dumps(ids), now(), int(bool(replacement.strip())), identity))
            self.last_memory_activity.append({"operation": "revised" if replacement.strip() else "deactivated",
                                              "kind": item["kind"], "id": identity, "statement": replacement})
        for index, (key, table, subject_field, statement_field) in enumerate((
            ("world", "memories", "subject", "statement"),
            ("self", "self_beliefs", "category", "statement"),
        )):
            for item in reflection.get(key, [])[:6]:
                if not isinstance(item, dict):
                    continue
                evidence = item.get("evidence_event_ids", [])
                if not isinstance(evidence, list) or not evidence or not all(type(i) is int and i in valid_ids for i in evidence):
                    self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                      "reason": "invalid turn evidence", "candidate": item})
                    continue
                if table == "self_beliefs" and len(set(evidence)) < 3:
                    self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                      "reason": "self belief needs three distinct turns", "candidate": item})
                    continue
                subject, statement = item.get(subject_field), item.get(statement_field)
                confidence = item.get("confidence")
                if not isinstance(subject, str) or not isinstance(statement, str) or not subject.strip() or not statement.strip():
                    self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                      "reason": "missing category or statement", "candidate": item})
                    continue
                if table == "self_beliefs":
                    if subject.lower() not in {"preference", "habit", "limitation", "style", "attitude", "strategic_tendency"}:
                        self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                          "reason": "unsupported self category", "candidate": item})
                        continue
                    if not re.search(r"\b(i|my|me)\b", statement, re.I):
                        self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                          "reason": "self belief must be first person", "candidate": item})
                        continue
                if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                    self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                      "reason": "invalid confidence", "candidate": item})
                    continue
                action = action_name(item, subject, statement) if table == "memories" else None
                if table == "memories" and item.get("action") and action is None:
                    self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                      "reason": "not a controller button", "candidate": item})
                    continue
                if table == "memories" and re.match(r"^buttons?\b", subject, re.I) and action is None:
                    self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                      "reason": "not a controller button", "candidate": item})
                    continue
                if action:
                    tested = {(cited_events[i].get("executed_action") or cited_events[i].get("decision") or {}).get("action")
                              for i in evidence}
                    if action not in tested:
                        self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                          "reason": "button not tested in cited outcomes", "candidate": item})
                        continue
                effects_by_event = {}
                scope = "unknown"
                state_scope = "unknown"
                if table == "memories":
                    contexts = {interface_context(cited_events[event_id].get("observation")) for event_id in evidence}
                    states = {state_context(cited_events[event_id].get("observation")) for event_id in evidence}
                    if action or is_input_claim(subject, statement):
                        if any(not causal_turn(cited_events[i]) for i in evidence):
                            self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                              "reason": "untrustworthy action timing", "candidate": item})
                            continue
                        named = action or named_input(statement)
                        if named and any((cited_events[i].get("executed_action") or
                                          cited_events[i].get("decision") or {}).get("action") != named
                                         for i in evidence):
                            self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                              "reason": "claimed input was not used in every cited turn", "candidate": item})
                            continue
                        effects_by_event = {event_id: action_effect(
                            cited_events[event_id].get("observation") or {},
                            cited_events[event_id].get("outcome") or cited_events[event_id].get("result") or {},
                            cited_events[event_id].get("executed_action") or cited_events[event_id].get("decision") or {})["observed_effect"]
                            for event_id in evidence}
                        if negative_claim(statement) and (len(set(evidence)) < 3 or
                                                          not repeated_same_screen([cited_events[i] for i in evidence]) or
                                                          any(effects_by_event[i] != "no_meaningful_change" for i in evidence)):
                            self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                              "reason": "no-op claim needs three same-state observations", "candidate": item})
                            continue
                        if not all(effect_supports_claim(statement, effect) for effect in effects_by_event.values()):
                            self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                              "reason": "observed effect contradicts input claim", "candidate": item})
                            continue
                        if "unknown" in contexts:
                            self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                              "reason": "input behavior lacks one observed interface context", "candidate": item})
                            continue
                        if len(contexts) == 1:
                            scope = next(iter(contexts))
                            state_scope = next(iter(states)) if len(states) == 1 else "unknown"
                            if state_scope == "unknown" and any(state != "unknown" for state in states):
                                self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                                  "reason": "mixed state evidence", "candidate": item})
                                continue
                        else:
                            effects = set(effects_by_event.values())
                            tested_actions = {(cited_events[i].get("executed_action") or
                                               cited_events[i].get("decision") or {}).get("action") for i in evidence}
                            if (len(effects) != 1 or "no_meaningful_change" in effects or
                                    len(tested_actions) != 1 or None in tested_actions or
                                    re.search(r"\b(dialogue|text.entry|inventory|battle|overworld)\b", statement, re.I)):
                                self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                                  "reason": "mixed interface evidence does not support a general input rule", "candidate": item})
                                continue
                            scope = "general"
                            state_scope = "general"
                    elif len(contexts) == 1:
                        scope = next(iter(contexts))
                        state_scope = next(iter(states)) if len(states) == 1 else "unknown"
                confidence = min(float(confidence), 0.8)
                if table == "memories":
                    active = self.db.execute(
                        "SELECT * FROM memories WHERE active=1 AND memory_epoch=? AND game_id=?",
                        (self.epoch, self.game_id)).fetchall()
                    normalized_key = subject_key(subject, action)
                    peers = [row for row in active if row["interface_context"] == scope
                             and row["state_context"] == state_scope
                             and (row["subject_key"] or subject_key(row["subject"], row["action"] or
                                                                       action_name({}, row["subject"], row["content"]))) == normalized_key]
                    existing = next((row for row in peers if normalized_fact(row["content"]) == normalized_fact(statement)), None)
                    conflict = next((row for row in peers if row != existing and (
                        (action and (negative_claim(row["content"]) != negative_claim(statement) or
                                     any(not effect_supports_claim(row["content"], effect) for effect in effects_by_event.values())))
                        or (not action and fact_polarity(row["content"]) != fact_polarity(statement)
                            and fact_without_negation(row["content"]) == fact_without_negation(statement)))), None)
                    if conflict:
                        prior_ids = set(json.loads(conflict["evidence_ids"]))
                        fresh_ids = set(evidence) - prior_ids
                        self.db.execute("UPDATE memories SET contradictions=contradictions+1 WHERE id=?", (conflict["id"],))
                        if len(fresh_ids) <= len(prior_ids):
                            self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                              "reason": "contradicts active memory; use revision",
                                                              "conflicting_id": conflict["id"], "candidate": item})
                            continue
                        self.db.execute("UPDATE memories SET active=0 WHERE id=?", (conflict["id"],))
                        self.last_memory_activity.append({"operation": "superseded", "kind": key,
                                                          "id": conflict["id"], "by_evidence_event_ids": evidence})
                    if existing:
                        prior = set(json.loads(existing["evidence_ids"]))
                        ids = sorted(prior | set(evidence))
                        self.db.execute("UPDATE memories SET confidence=?,last_seen=?,evidence_ids=?,"
                                        "confirmations=confirmations+? WHERE id=?",
                                        (max(confidence, existing["confidence"]), now(), json.dumps(ids),
                                         len(set(evidence) - prior), existing["id"]))
                        record_id, operation = existing["id"], "updated"
                    elif action and peers and not conflict and all(
                            effect_supports_claim(row["content"], effect) for row in peers for effect in effects_by_event.values()):
                        target = max(peers, key=lambda row: (len(json.loads(row["evidence_ids"])), row["id"]))
                        prior = set(json.loads(target["evidence_ids"]))
                        ids = sorted(prior | set(evidence))
                        self.db.execute("UPDATE memories SET content=?,confidence=?,last_seen=?,evidence_ids=?,"
                                        "confirmations=confirmations+? WHERE id=?",
                                        (statement, max(confidence, target["confidence"]), now(), json.dumps(ids),
                                         len(set(evidence) - prior), target["id"]))
                        record_id, operation = target["id"], "updated"
                    else:
                        memory_type = item.get("type", "hypothesis")
                        if memory_type not in {"hypothesis", "world_state", "episodic", "semantic", "strategy"}:
                            memory_type = "hypothesis"
                        cursor = self.db.execute("INSERT INTO memories(type,subject,content,confidence,created_at,last_seen,evidence_ids,"
                                                 "interface_context,memory_epoch,game_id,state_context,action,subject_key) "
                                                 "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                                 (memory_type, subject, statement, confidence, now(), now(),
                                                  json.dumps(evidence), scope, self.epoch, self.game_id,
                                                  state_scope, action, normalized_key))
                        record_id, operation = cursor.lastrowid, "created"
                else:
                    self_rows = self.db.execute(
                        "SELECT id,category,statement,evidence_ids FROM self_beliefs WHERE active=1 AND memory_epoch=?",
                        (self.epoch,)).fetchall()
                    existing = next((row for row in self_rows
                        if normalized_fact(row["category"]) == normalized_fact(subject)
                        and normalized_fact(row["statement"]) == normalized_fact(statement)), None)
                    conflict = next((row for row in self_rows
                        if normalized_fact(row["category"]) == normalized_fact(subject)
                        and fact_polarity(row["statement"]) != fact_polarity(statement)
                        and fact_without_negation(row["statement"]) == fact_without_negation(statement)), None)
                    if conflict:
                        prior_ids = set(json.loads(conflict["evidence_ids"]))
                        self.db.execute("UPDATE self_beliefs SET contradictions=contradictions+1 WHERE id=?", (conflict["id"],))
                        if len(set(evidence) - prior_ids) <= len(prior_ids):
                            self.last_memory_activity.append({"operation": "rejected", "kind": key,
                                                              "reason": "contradicts active self belief; use revision",
                                                              "conflicting_id": conflict["id"], "candidate": item})
                            continue
                        self.db.execute("UPDATE self_beliefs SET active=0 WHERE id=?", (conflict["id"],))
                        self.last_memory_activity.append({"operation": "superseded", "kind": key,
                                                          "id": conflict["id"], "by_evidence_event_ids": evidence})
                    if existing:
                        ids = sorted(set(json.loads(existing["evidence_ids"])) | set(evidence))
                        self.db.execute("UPDATE self_beliefs SET confidence=?,updated_at=?,evidence_ids=? WHERE id=?",
                                        (confidence, now(), json.dumps(ids), existing["id"]))
                        record_id, operation = existing["id"], "updated"
                    else:
                        cursor = self.db.execute("INSERT INTO self_beliefs(category,statement,confidence,evidence_ids,created_at,updated_at,memory_epoch) VALUES (?,?,?,?,?,?,?)",
                                                 (subject, statement, confidence, json.dumps(evidence), now(), now(), self.epoch))
                        record_id, operation = cursor.lastrowid, "created"
                self.last_memory_activity.append({"operation": operation, "kind": key,
                                                  "id": record_id, "statement": statement,
                                                  "interface_context": scope if table == "memories" else None,
                                                  "evidence_event_ids": evidence})
                counts[index] += 1
        return tuple(counts)
