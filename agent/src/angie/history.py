"""Disk-backed, scoped episodic recall. Only bounded excerpts enter attention."""
import json
import re
import time

from .context import compact_history


def match_query(query):
    """Treat model/user input as literal words, never executable FTS syntax."""
    stop = {"the", "and", "for", "with", "this", "that", "from", "screen", "current",
            "what", "where", "when", "recall", "remember", "about", "have", "was", "were"}
    words = list(dict.fromkeys(w.casefold() for w in re.findall(r"[^\W_]+", str(query)[:2000])
                               if len(w) > 1 and w.casefold() not in stop))[:32]
    return " OR ".join('"' + word.replace('"', '""') + '"' for word in words)


def install_memory_indexes(db):
    """Maintain learned-fact indexes even for revisions and direct SQL writes."""
    for table, fields in (("memories", ("subject", "content")),
                          ("self_beliefs", ("category", "statement"))):
        name = table + "_fts"
        existed = db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone()
        columns = ",".join(fields)
        new = ",".join("new." + field for field in fields)
        old = ",".join("old." + field for field in fields)
        db.executescript(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {name} USING fts5(
                {columns}, content='{table}', content_rowid='id', tokenize='porter unicode61');
            CREATE TRIGGER IF NOT EXISTS {name}_ai AFTER INSERT ON {table} BEGIN
                INSERT INTO {name}(rowid,{columns}) VALUES(new.id,{new});
            END;
            CREATE TRIGGER IF NOT EXISTS {name}_ad AFTER DELETE ON {table} BEGIN
                INSERT INTO {name}({name},rowid,{columns}) VALUES('delete',old.id,{old});
            END;
            CREATE TRIGGER IF NOT EXISTS {name}_au AFTER UPDATE ON {table} BEGIN
                INSERT INTO {name}({name},rowid,{columns}) VALUES('delete',old.id,{old});
                INSERT INTO {name}(rowid,{columns}) VALUES(new.id,{new});
            END;
        """)
        if not existed:
            db.execute(f"INSERT INTO {name}({name}) VALUES('rebuild')")
        db.commit()


class HistoryArchive:
    def __init__(self, db):
        self.db = db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS history_entries (
                event_id INTEGER PRIMARY KEY, at TEXT NOT NULL, session_id TEXT,
                memory_epoch INTEGER NOT NULL, game_id TEXT NOT NULL,
                excerpt TEXT NOT NULL, search_text TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_history_scope
                ON history_entries(game_id,memory_epoch,at,event_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS history_fts USING fts5(
                search_text, content='history_entries', content_rowid='event_id',
                tokenize='porter unicode61');
            CREATE TRIGGER IF NOT EXISTS history_fts_ai AFTER INSERT ON history_entries BEGIN
                INSERT INTO history_fts(rowid,search_text) VALUES(new.event_id,new.search_text);
            END;
            CREATE TRIGGER IF NOT EXISTS history_fts_ad AFTER DELETE ON history_entries BEGIN
                INSERT INTO history_fts(history_fts,rowid,search_text)
                    VALUES('delete',old.event_id,old.search_text);
            END;
            INSERT OR IGNORE INTO memory_meta(key,value) VALUES('history_cursor','0');
        """)
        self.sync()

    def record(self, event):
        if (event.get('kind') != 'turn' or event.get('error')
                or not (event.get('outcome') or event.get('result'))):
            return
        excerpt = compact_history(event)
        body = json.dumps(excerpt, ensure_ascii=False, separators=(',', ':'))
        # Index visible evidence and actual actions, not raw replies or commentary.
        evidence = {key: excerpt.get(key) for key in ('observation', 'action', 'outcome', 'observed_effect')}
        self.db.execute("INSERT OR IGNORE INTO history_entries VALUES(?,?,?,?,?,?,?)",
                        (event['id'], event['at'], event.get('session_id'), event['memory_epoch'],
                         event.get('game_id', 'unknown'), body, json.dumps(evidence, ensure_ascii=False)))

    def sync(self):
        """Backfill all eligible history in small pages; resume safely after interruption."""
        cursor = int(self.db.execute("SELECT value FROM memory_meta WHERE key='history_cursor'").fetchone()[0])
        # SQL extracts only evidence fields so large debug replies never enter Python.
        while True:
            rows = self.db.execute("""
                SELECT id,at,session_id,memory_epoch,game_id,step_number,
                    json_type(payload,'$.executed_action') IS NOT NULL AS has_executed_action,
                    json_object('observation',json_extract(payload,'$.observation'),
                        'outcome',json_extract(payload,'$.outcome'),
                        'result',json_extract(payload,'$.result'),
                        'executed_action',json_extract(payload,'$.executed_action'),
                        'decision',json_extract(payload,'$.decision'),
                        'input_sent',json_extract(payload,'$.input_sent'),
                        'observed_effect',json_extract(payload,'$.observed_effect'),
                        'progress',json_extract(payload,'$.progress'),
                        'causal_evidence_eligible',json_extract(payload,'$.causal_evidence_eligible'),
                        'error',json_extract(payload,'$.error')) AS evidence
                FROM events WHERE id>? AND kind='turn' ORDER BY id LIMIT 128
            """, (cursor,)).fetchall()
            if not rows:
                break
            with self.db:
                for row in rows:
                    event = dict(row)
                    event.update(json.loads(event.pop('evidence')))
                    # Missing legacy executed_action must not become an explicit non-input.
                    if not event.pop('has_executed_action'):
                        event.pop('executed_action', None)
                    for key in ('input_sent', 'progress', 'causal_evidence_eligible'):
                        if event.get(key) is not None:
                            event[key] = bool(event[key])
                    event['kind'] = 'turn'
                    self.record(event)
                cursor = rows[-1]['id']
                self.db.execute("UPDATE memory_meta SET value=? WHERE key='history_cursor'", (str(cursor),))

    def search(self, query, *, game_id, epoch, limit=4, event_id=None,
               after=None, before=None, exclude_ids=()):
        limit = max(0, min(int(limit), 12))
        if not limit:
            return []
        self.sync()
        clauses = ['h.game_id=?', 'h.memory_epoch=?']
        values = [game_id, epoch]
        if event_id:
            clauses.append('h.event_id=?'); values.append(int(event_id))
        if after:
            clauses.append('h.at>=?'); values.append(after)
        if before:
            clauses.append('h.at<?'); values.append(before)
        ids = [int(value) for value in list(exclude_ids)[:64]]
        if ids:
            clauses.append('h.event_id NOT IN (' + ','.join('?' for _ in ids) + ')')
            values.extend(ids)
        match = match_query(query)
        if not match and not (event_id or after or before):
            return []
        source = 'history_entries h'
        order = 'h.event_id DESC'
        if match and not event_id:
            source += ' JOIN history_fts ON history_fts.rowid=h.event_id'
            clauses.append('history_fts MATCH ?'); values.append(match)
            order = 'history_fts.rank,h.event_id DESC'
        deadline = time.monotonic() + 3
        self.db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            rows = self.db.execute('SELECT h.excerpt FROM ' + source + ' WHERE ' +
                                   ' AND '.join(clauses) + ' ORDER BY ' + order + ' LIMIT ?',
                                   (*values, limit)).fetchall()
            return [json.loads(row[0]) for row in rows]
        finally:
            self.db.set_progress_handler(None, 0)
