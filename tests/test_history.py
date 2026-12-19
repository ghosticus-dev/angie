"""Temporal, cross-session and bounded recall using disposable databases."""
import json
import sqlite3
import tempfile
import tracemalloc
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from angie import memory as storage
from angie.config import Config
from angie.context import ContextBuilder
from angie.model import ModelClient, ModelError
from angie.safety import ServerManager, profile_arguments
from angie.structured import SPECS, StructureError

DECISION = dict(action='WAIT', frames=2, purpose='Inspect current evidence', commentary='',
                reasoning='The current screen is still moving.', confidence=.8)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.patch = patch.object(storage, 'DATA', Path(self.temp.name))
        self.patch.start()
        self.store = storage.Memory('game-a')
        self.store.start_session()

    def tearDown(self):
        self.store.close()
        self.patch.stop()
        self.temp.cleanup()

    def turn(self, text, **extra):
        return self.store.event('turn', {'observation': {'summary': text, 'visible_text': text},
            'executed_action': {'action': 'A', 'frames': 2, 'purpose': 'inspect'},
            'outcome': {'summary': text}, **extra}, session_id=self.store.session_id)

    def test_recall_crosses_sessions_and_survives_reopening(self):
        event_id = self.turn('Professor Birch gave the sapphire compass at the lighthouse')
        first_session = self.store.session_id
        self.store.start_session()
        self.turn('A completely different room')
        self.store.close()
        self.store = storage.Memory('game-a')
        hits = self.store.search_history('sapphire compass')
        self.assertEqual([e['id'] for e in hits], [event_id])
        self.assertEqual(hits[0]['session_id'], first_session)
        self.assertTrue(hits[0]['historical'])
        self.assertTrue(hits[0]['at'])
        self.assertEqual(hits[0]['action']['action'], 'A')

    def test_session_reset_keeps_archive_but_learned_reset_excludes_it(self):
        event_id = self.turn('The lighthouse contains a sapphire compass')
        self.store.reset('session', backup=False)
        self.assertEqual(self.store.search_history('sapphire')[0]['id'], event_id)
        self.store.reset('learned', backup=False)
        self.assertEqual(self.store.search_history('sapphire'), [])
        self.assertEqual(self.store.search_history(event_id=event_id), [])
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM history_entries').fetchone()[0], 1)

    def test_full_reset_and_other_game_cannot_recall_old_turns(self):
        event_id = self.turn('Hidden sapphire compass')
        self.store.close()
        self.store = storage.Memory('game-b')
        self.assertEqual(self.store.search_history('sapphire'), [])
        self.assertEqual(self.store.search_history(event_id=event_id), [])
        self.store.close()
        self.store = storage.Memory('game-a')
        self.store.reset('full', backup=False)
        self.assertEqual(self.store.search_history('sapphire'), [])

    def test_failed_turns_are_not_searchable_and_null_input_never_becomes_executed(self):
        self.turn('failed sapphire attempt', error={'stage': 'result'})
        self.store.event('turn', {'error': {'message': 'sapphire'}, 'outcome': None})
        self.store.event('stale_decision', {'discarded_action': {'action': 'A'}, 'reason': 'sapphire'})
        self.assertEqual(self.store.search_history('sapphire'), [])
        event_id = self.turn('sapphire observation', executed_action=None, decision={'action': 'A'})
        # Exercise backfill as well as immediate indexing.
        with self.store.db:
            self.store.db.execute('DELETE FROM history_entries')
            self.store.db.execute("UPDATE memory_meta SET value='0' WHERE key='history_cursor'")
        result = self.store.search_history(event_id=event_id)[0]
        self.assertFalse(result['input_sent'])
        self.assertEqual(result['action'], {})
        self.assertEqual(result['outcome'], {})
        self.assertFalse(result['causal_evidence_eligible'])

    def test_date_ranges_event_lookup_and_recent_exclusion(self):
        with patch.object(storage, 'now', return_value='2026-01-01T00:00:00+00:00'):
            first = self.turn('sapphire compass')
        with patch.object(storage, 'now', return_value='2026-09-29T00:00:00+00:00'):
            second = self.turn('sapphire lighthouse')
        hits = self.store.search_history('sapphire', after='2026-01-01T00:00:00+00:00',
                                         before='2026-09-29T00:00:00+00:00')
        self.assertEqual([e['id'] for e in hits], [first])
        self.assertEqual(self.store.search_history(event_id=second)[0]['id'], second)
        self.assertEqual([e['id'] for e in self.store.search_history('sapphire', exclude_ids=[second])], [first])

    def test_debug_text_is_not_indexed_and_excerpts_are_bounded(self):
        event_id = self.turn('sapphire ' + 'x' * 20000, raw_model_response='SECRET_DEBUG ' * 10000,
                             decision_model={'raw_model_response': 'SECRET_DEBUG'})
        hits = self.store.search_history(event_id=event_id)
        body = json.dumps(hits)
        self.assertNotIn('SECRET_DEBUG', body)
        self.assertLess(len(body), 5000)
        self.assertEqual(self.store.search_history('SECRET_DEBUG'), [])

    def test_literal_fts_input_cannot_inject_query_operators(self):
        self.turn('sapphire compass')
        self.assertTrue(self.store.search_history('"sapphire" OR (compass)'))
        self.assertEqual(self.store.search_history('"* : ()'), [])
        self.assertEqual(self.store.search_history('sapphire', limit=0), [])

    def test_oldest_of_twenty_thousand_turns_is_retrievable_with_bounded_python_memory(self):
        oldest = self.turn('The ultramarine talisman is beneath the observatory')
        payload = json.dumps({'observation': {'summary': 'ordinary room'},
                              'decision': {'action': 'UP'}, 'outcome': {'summary': 'ordinary corridor'}})
        with self.store.db:
            self.store.db.executemany('INSERT INTO events(at,kind,payload,memory_epoch,game_id) VALUES(?,?,?,?,?)',
                (('2026-09-29', 'turn', payload, self.store.epoch, 'game-a') for _ in range(20000)))
        tracemalloc.start()
        try:
            result = self.store.search_history('ultramarine talisman', 4)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual([e['id'] for e in result], [oldest])
        self.assertLess(peak, 12 * 1024**2)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM history_entries').fetchone()[0], 20001)
        builder = ContextBuilder('system', 'task', history=result, history_limit=4)
        self.assertLess(len(json.dumps(builder.messages())), 5000)

    def test_history_trimming_preserves_current_observation_and_last_transition(self):
        event_id = self.turn('sapphire compass')
        history = self.store.search_history(event_id=event_id)
        builder = ContextBuilder('system', 'task', observation={'summary': 'CURRENT SCREEN'},
                                 history=history, last_transition={'id': 999, 'input_sent': False})
        payload = {}
        builder.fit(payload, lambda _: 100 + 50 * len(builder.history), 100, 120)
        self.assertEqual(builder.history, [])
        self.assertIn('CURRENT SCREEN', json.dumps(payload))
        self.assertIn('999', json.dumps(payload))

    def test_legacy_history_uses_original_recorded_game_and_preserves_action_presence(self):
        self.store.close()
        db_path = Path(self.temp.name) / 'memory/angie.sqlite3'
        # A pre-migration DB with a recorded original game but no event game column.
        with closing(sqlite3.connect(db_path)) as db:
            db.execute('DROP TABLE events')
            db.execute('CREATE TABLE events(id INTEGER PRIMARY KEY,at TEXT,kind TEXT,payload TEXT)')
            db.execute('INSERT INTO events VALUES(1,?,?,?)', ('2026-01-01', 'turn', json.dumps({
                'observation': {'summary': 'sapphire compass'}, 'decision': {'action': 'A'},
                'outcome': {'summary': 'new page'}})))
            db.commit()
        self.store = storage.Memory('game-b')
        self.assertEqual(self.store.search_history('sapphire'), [])
        self.store.close()
        self.store = storage.Memory('game-a')
        result = self.store.search_history('sapphire')[0]
        self.assertEqual(result['action']['action'], 'A')
        self.assertTrue(result['input_sent'])

    def test_learned_fact_index_tracks_updates_and_deactivation(self):
        with self.store.db:
            self.store.db.execute("INSERT INTO memories(type,subject,content,confidence,created_at,last_seen,evidence_ids,game_id) "
                "VALUES('semantic','compass','sapphire compass',.8,'today','today','[]','game-a')")
        self.assertTrue(self.store.retrieve('sapphire'))
        with self.store.db:
            self.store.db.execute("UPDATE memories SET content='emerald compass'")
        self.assertEqual(self.store.retrieve('sapphire'), [])
        self.assertTrue(self.store.retrieve('emerald'))
        with self.store.db:
            self.store.db.execute('UPDATE memories SET active=0')
        self.assertEqual(self.store.retrieve('emerald'), [])


class ModelRecallTests(unittest.TestCase):
    def test_search_happens_once_before_final_action_and_is_token_bounded(self):
        model = ModelClient(Config())
        archive = [{'id': 3, 'at': '2026-01-01', 'observation': {'summary': 'compass'},
                    'action': {'action': 'A'}, 'outcome': {'summary': 'received compass'}}]
        recall = Mock(return_value={'history': archive, 'memories': []})
        calls = []
        responses = [{**DECISION, 'action': 'B', 'recall_query': 'sapphire compass'},
                     {**DECISION, 'recall_query': 'another query'}]
        def chat(name, schema, builder, **kwargs):
            calls.append(json.dumps(builder.messages()))
            return responses.pop(0)
        with patch.object(model, '_chat', side_effect=chat):
            result = model.decide({'summary': 'CURRENT'}, [], [], recall=recall)
        recall.assert_called_once_with('sapphire compass', None)
        self.assertEqual(result['action'], 'WAIT')
        self.assertNotIn('recall_query', result)
        self.assertEqual(len(calls), 2)
        self.assertIn('compass', calls[1])
        self.assertIn('CURRENT', calls[1])
        self.assertEqual(model.last_call['history_search']['event_ids'], [3])

    def test_direct_event_lookup_and_no_results_are_explicit(self):
        model = ModelClient(Config())
        callback = Mock(return_value={'history': [], 'memories': []})
        with patch.object(model, '_chat', side_effect=[{**DECISION, 'recall_event_id': 42}, dict(DECISION)]):
            self.assertEqual(model.decide({'summary': 'room'}, [], [], recall=callback)['action'], 'WAIT')
        callback.assert_called_once_with('', 42)
        self.assertEqual(model.last_call['history_search']['event_ids'], [])

    def test_emergency_prevents_archive_callback_and_second_inference(self):
        model = ModelClient(Config())
        callback = Mock()
        model.emergency_shutdown = lambda: True
        with patch.object(model, '_chat', return_value={**DECISION, 'recall_query': 'compass'}) as chat:
            with self.assertRaises(ModelError):
                model.decide({'summary': 'room'}, [], [], recall=callback)
        callback.assert_not_called()
        self.assertEqual(chat.call_count, 1)

    def test_query_and_event_fields_are_validated(self):
        SPECS['decision_recall'].parse(json.dumps(DECISION | {'recall_query': '', 'recall_event_id': 0}))
        for fields in ({'recall_query': 'x' * 201}, {'recall_event_id': -1}, {'recall_query': None}):
            with self.subTest(fields=fields), self.assertRaises(StructureError):
                SPECS['decision_recall'].parse(json.dumps(DECISION | {'recall_query': '', 'recall_event_id': 0} | fields))
        with self.assertRaises(StructureError):
            SPECS['decision_recall'].parse(json.dumps(DECISION))


class ExpandedProfileTests(unittest.TestCase):
    def test_default_4b_and_9b_profile_controls(self):
        four = Config()
        self.assertEqual((four.model_context_tokens, four.context_soft_tokens, four.context_reserve_tokens),
                         (65536, 56000, 8192))
        self.assertEqual((four.recent_event_limit, four.memory_limit, four.history_limit), (10, 8, 4))
        nine = Config(model_context_tokens=32768, server_context_tokens=32768, context_soft_tokens=28000,
                      context_reserve_tokens=4096, server_cache_type='q8_0', server_mmproj_offload=False)
        args = profile_arguments(nine)
        self.assertIn('--no-mmproj-offload', args)
        self.assertNotIn('--mmproj-offload', args)
        self.assertEqual(args[args.index('--cache-type-k') + 1], 'q8_0')
        self.assertEqual(args[args.index('--fit') + 1], 'off')

    def test_invalid_or_unbounded_profiles_fail_closed(self):
        for change in ({'history_limit': 13}, {'recent_event_limit': 41}, {'memory_limit': 25},
                       {'server_cache_type': 'q4_0'}, {'server_threads': 0}, {'server_ubatch': 0},
                       {'model_context_tokens': 131072, 'server_context_tokens': 131072}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Config(**change)

    def test_adoption_rejects_conflicting_allocation_controls(self):
        cfg = Config()
        cmd = ('llama-server -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-F16.gguf --port 8080 '
               '--ctx-size 65536 --parallel 1 --cache-ram 0 --no-cache-idle-slots ' +
               ' '.join(profile_arguments(cfg)) + ' -ngl 99')
        p = type('Process', (), {'command_line': cmd})()
        manager = ServerManager(cfg)
        with patch('angie.safety.slot_count', return_value=1):
            self.assertTrue(manager._compatible(p, {'status': 'ok'}, {'n_ctx': 65536}))
            for suffix in (' --cache-type-k q8_0', ' -ub 512', ' --fit on', ' --no-mmproj-offload',
                           ' --ctx-size 32768', ' --context-shift'):
                p.command_line = cmd + suffix
                with self.subTest(suffix=suffix):
                    self.assertFalse(manager._compatible(p, {'status': 'ok'}, {'n_ctx': 65536}))


if __name__ == '__main__':
    unittest.main()
