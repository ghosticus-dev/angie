import base64
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from angie import cli, memory, safety
from angie.config import Config
from angie.latency import ResultProposal, turn_timings
from angie.model import ModelClient, ModelError, visual_image_url
from angie.structured import OBS_SCHEMA, SPECS, SPATIAL_FIELDS, StructureError


def observation(screen='dialogue', page=0):
    value = {key: '' for key in OBS_SCHEMA['required']}
    value.update(screen_type=screen, interface_context=screen, state_context='npc_dialogue' if screen == 'dialogue' else screen,
                 summary=f'Page {page}', visible_text=f'Page {page}', text_entry_visible=False,
                 dialogue_text_status='complete', continuation_marker_visible=True)
    return value


def decision(action='A'):
    return dict(action=action, frames=2, purpose='Advance text' if action == 'A' else 'Observe animation',
                reasoning='The visible page is complete' if action == 'A' else 'Wait for animation',
                commentary='', confidence=.8)


class LatencyTests(unittest.TestCase):
    def test_tested_ubatches_and_optional_threads(self):
        for ubatch in (128, 256, 512):
            cfg = Config(server_ubatch=ubatch, server_threads_batch=12, server_max_working_set_gib=12)
            args = safety.profile_arguments(cfg)
            self.assertEqual(args[args.index('--ubatch-size') + 1], str(ubatch))
            self.assertEqual(args[args.index('--threads-batch') + 1], '12')
            self.assertEqual(cfg.server_max_working_set_gib, 12)
        for ubatch in (1024, 2048):
            with self.assertRaises(ValueError):
                Config(server_ubatch=ubatch)
        self.assertNotIn('--threads-batch', safety.profile_arguments(Config()))
        self.assertNotIn('--verbosity', safety.profile_arguments(Config()))
        args = safety.profile_arguments(Config(server_log_verbosity=4))
        self.assertEqual(args[args.index('--verbosity') + 1], '4')

    def test_options_fail_closed_when_unsupported(self):
        for opts, flag in ((dict(server_threads_batch=16), '--threads-batch'),
                           (dict(server_image_max_tokens=512), '--image-max-tokens'),
                           (dict(server_load_mode='none', server_max_working_set_gib=12), '--load-mode')):
            with patch.object(safety.subprocess, 'check_output', return_value='--cache-ram --no-cache-idle-slots'):
                with self.assertRaisesRegex(RuntimeError, flag):
                    safety.verify_offload_support(Config(**opts))
            with patch.object(safety.subprocess, 'check_output', return_value=flag):
                safety.verify_offload_support(Config(**opts))
        with self.assertRaises(ValueError):
            Config(server_load_mode='none')
        for interval in (8, 16, 24):
            self.assertEqual(Config(reflection_interval=interval).reflection_interval, interval)
        with self.assertRaises(ValueError):
            Config(reflection_interval=0)
        with patch.object(safety.subprocess, 'check_output', return_value='--threads-batch-draft N'):
            with self.assertRaisesRegex(RuntimeError, '--threads-batch'):
                safety.verify_offload_support(Config(server_threads_batch=8))

    def test_legacy_adoption_accepts_equivalent_explicit_batch_threads(self):
        cfg = Config()
        command = ('llama-server -m ' + Path(cfg.server_model).name + ' --mmproj ' + Path(cfg.server_mmproj).name +
                   ' --ctx-size 65536 --parallel 1 --port 8080 --cache-ram 0 --no-cache-idle-slots ' +
                   ' '.join(safety.profile_arguments(cfg)) + ' -ngl 99 --threads-batch 8')
        process = safety.ServerProcess(123, command_line=command)
        manager = safety.ServerManager(cfg)
        with patch.object(safety, 'slot_count', return_value=1):
            self.assertTrue(manager._compatible(process, {'status': 'ok'}, {'n_ctx': 65536}))
            process.command_line = command.replace('--threads-batch 8', '--threads-batch 16')
            self.assertFalse(manager._compatible(process, {'status': 'ok'}, {'n_ctx': 65536}))

    def test_proposal_requires_exact_action_result_pair_and_generation(self):
        obs = observation()
        proposal = ResultProposal.bind('session', 7, 100, 3, obs, decision(), {})
        obs['visible_text'] = 'Changed'
        self.assertTrue(proposal.matches('session', 8, 100, 3, observation()))
        for args in (('other', 8, 100, 3, observation()), ('session', 9, 100, 3, observation()),
                     ('session', 8, 101, 3, observation()), ('session', 8, 100, 4, observation()),
                     ('session', 8, 100, 3, obs)):
            self.assertFalse(proposal.matches(*args))
        selected = dict(observation(), current_selection='D', selection_status='highlighted')
        proposal = ResultProposal.bind('session', 7, 100, 3, selected, decision(), {})
        refined = dict(selected, selection_status='changed', selection_tracking={'previous_label_matches': True})
        self.assertTrue(proposal.matches('session', 8, 100, 3, refined))
        self.assertFalse(proposal.matches('session', 8, 100, 3, dict(refined, current_selection='E')))
        self.assertFalse(proposal.matches('session', 8, 100, 3, dict(refined, selection_tracking={'previous_label_matches': False})))

    def test_compact_normalizes_every_non_overworld_class_and_rejects_incomplete_overworld(self):
        for screen in ('dialogue', 'menu', 'battle', 'other'):
            raw = {k: v for k, v in observation(screen).items() if k not in SPATIAL_FIELDS}
            parsed = SPECS['compact_observation'].parse(json.dumps(raw))
            self.assertEqual(parsed, observation(screen))
        raw['screen_type'] = 'overworld'
        with self.assertRaises(StructureError):
            SPECS['compact_observation'].parse(json.dumps(raw))
        self.assertEqual(SPECS['compact_observation'].parse(json.dumps(observation('overworld'))), observation('overworld'))

    def test_combined_schema_strict_validation_and_previous_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / 'frame.png'
            Image.new('RGB', (240, 160)).save(image)
            client = ModelClient(Config(compact_observation=True))
            raw = {'observation': {k: v for k, v in observation().items() if k not in SPATIAL_FIELDS},
                   'decision': {**decision(), 'recall_query': '', 'recall_event_id': 0}}
            response = {'choices': [{'message': {'content': json.dumps(raw)}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 12, 'completion_tokens': 34},
                        'timings': {'prompt_ms': 10, 'predicted_ms': 20}}
            with patch.object(client, '_count_tokens', return_value=12), patch.object(client, '_post_json', return_value=response) as post:
                obs, proposed = client.observe_decide(image, [], [], previous={'step_number': 7,
                    'observation': observation(page=7), 'executed_action': decision()})
                self.assertEqual(obs, observation())
                self.assertEqual(proposed['action'], 'A')
                text = post.call_args.args[1]['messages'][1]['content'][0]['text']
                self.assertIn('"step_number": 7', text)
                self.assertIn('EXECUTED action', text)
                self.assertIn('from this CURRENT image alone', text)
            self.assertEqual(client.last_call['backend_timings']['prompt_ms'], 10)
            self.assertIn('context_seconds', client.last_call)
            raw['decision']['confidence'] = 80
            with self.assertRaises(StructureError):
                SPECS['combined_compact'].parse(json.dumps(raw))

    def test_seed_is_an_explicit_benchmark_override(self):
        client = ModelClient(Config())
        response = {'choices': [{'message': {'content': json.dumps(decision())}, 'finish_reason': 'stop'}]}
        with patch.object(client, '_count_tokens', return_value=12), patch.object(client, '_post_json', return_value=response) as post:
            client._chat('decision', SPECS['decision'].schema, 'test')
            self.assertNotIn('seed', post.call_args.args[1])
            client.request_seed = 42
            client._chat('decision', SPECS['decision'].schema, 'test')
            self.assertEqual(post.call_args.args[1]['seed'], 42)
            self.assertEqual(client.last_call['seed'], 42)

    def test_visual_preprocessing_preserves_text_resolution_and_full_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'screen.png'
            frame = Image.new('RGB', (240, 160), 'white')
            frame.putpixel((0, 0), (255, 0, 0))
            frame.save(path)
            client = ModelClient(Config(adaptive_vision=True))
            for obs, expected in ((observation('dialogue'), (960, 640)),
                                   (observation('menu'), (960, 640)),
                                   ({'screen_type': 'overworld'}, (480, 320))):
                url = client._visual(path, observation=obs, include_detail=False)
                image = Image.open(io.BytesIO(base64.b64decode(url.split(',')[1])))
                self.assertEqual(image.size, expected)
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(client._visual(path, include_detail=False), visual_image_url(path, include_detail=False))
            previous = {'capture': str(path), 'observation': {'screen_type': 'overworld'}}
            self.assertIsNotNone(client._unchanged_simple_scene(path, previous))
            transition = Path(folder) / 'transition.png'
            frame.putpixel((10, 10), (0, 0, 0))
            frame.save(transition)
            self.assertIsNone(client._unchanged_simple_scene(transition, previous))

    def test_reused_combined_calls_are_not_counted_twice(self):
        call = dict(request_id='one', inference_type='combined', latency_seconds=3)
        metrics = turn_timings({'observation_model': dict(call, reused=True),
                               'decision_model': dict(call, reused=True), 'result_model': {
                                   'request_id': 'two', 'inference_type': 'combined', 'latency_seconds': 4}}, 0)
        self.assertEqual((metrics['logical_model_calls'], metrics['model_seconds']), (1, 4))

    def test_rechecks_retries_and_reflection_are_charged_once(self):
        prior = dict(input_tokens=10, output_tokens=2, attempts=[dict(input_tokens=10, output_tokens=2)])
        call = dict(request_id='result', inference_type='observation', latency_seconds=7,
                    attempts=[dict(input_tokens=20, output_tokens=3), dict(input_tokens=21, output_tokens=4)],
                    preceding_calls=[prior], recovery_attempts=[dict(input_tokens=None, output_tokens=None)])
        metrics = turn_timings({'result_model': call, 'reflection_model': dict(
            request_id='reflect', inference_type='reflection', latency_seconds=5, input_tokens=30, output_tokens=6)}, 0)
        self.assertEqual((metrics['model_seconds'], metrics['logical_model_calls'], metrics['backend_requests']), (12, 3, 5))
        self.assertEqual((metrics['input_tokens'], metrics['output_tokens']), (81, 15))



class CombinedRuntimeTests(unittest.TestCase):
    def runtime(self, *, action='A', selection_changed=False, failure=False, stale=False,
                reflection_interval=16, recall=False, verification=False, naming=False, sequence=False, stop_after=3):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            holder = {'decisions': 0, 'combined': [], 'reflections': 0}
            cfg = Config(combined_inference=True, reflection_interval=reflection_interval,
                         settle_min_frames=2, settle_max_frames=20, settle_sample_frames=2,
                         settle_stable_samples=2, bootstrap_min_frames=2, bootstrap_max_frames=20,
                         animation_min_frames=8)
            def current_observation(page):
                value = observation(page=page)
                if naming and page < 2:
                    value.update(screen_type='menu', interface_context='text_entry', state_context='name_entry',
                                 text_entry_visible=True, entered_text='Angie', visible_text='YOUR NAME?',
                                 current_selection='e' if page == 0 else '', selection_status='highlighted' if page == 0 else 'unknown')
                if action == 'WAIT':
                    value.update(dialogue_text_status='typing', continuation_marker_visible=False,
                                 summary='A sentence is filling the box')
                return value
            class Controls(cli.Controls):
                def __init__(self, *args, **kw):
                    super().__init__(*args, **kw)
                    holder['controls'] = self
            class Emulator:
                def __init__(self, _): self.frame = 0; self.actions = []; holder['emulator'] = self
                def __enter__(self): return self
                def __exit__(self, *_): pass
                def status(self): return self.frame
                def wait_frames(self, count, cancelled=lambda: False): self.frame += count; return self.frame
                def act(self, button, count): self.actions.append(button); self.frame += count; return self.frame
                def capture(self):
                    path = root / 'current.png'
                    image = Image.new('RGB', (240, 160), 'white')
                    image.paste((20 * (len(self.actions) % 10), 20 * (len(self.actions) // 10), 0), (0, 0, 120, 80))
                    image.save(path)
                    return path
            class Model:
                last_call = {}
                def __init__(self, _): pass
                def observe(self, *_):
                    self.last_call = dict(inference_type='observation', request_id='initial', latency_seconds=.1)
                    return current_observation(len(holder['emulator'].actions))
                def decide(self, *args, **kw):
                    holder['decisions'] += 1
                    self.last_call = dict(inference_type='decision', request_id=f'd{holder["decisions"]}', latency_seconds=.1)
                    if naming:
                        return {**decision('START'), 'purpose': 'Select OK to finish name'}
                    return {**decision(action), **({'sequence': ['A', 'A', 'A']} if sequence else {})}
                def observe_decide(self, *args, **kw):
                    previous = kw['previous']
                    holder['combined'].append(previous)
                    n = len(holder['emulator'].actions)
                    self.last_call = dict(inference_type='combined', request_id=f'c{n}', latency_seconds=.2)
                    if n == (2 if action == 'WAIT' else stop_after) or failure:
                        holder['controls'].stopped.set()
                    if failure:
                        raise ModelError('failed combined', kind='timeout')
                    return current_observation(n), {**decision(action), 'recall_query': 'old instructions' if recall else '', 'recall_event_id': 0}
                def reflect(self, *_):
                    holder['reflections'] += 1
                    return dict(world=[], self=[], revisions=[], episode='Review')
                def verify_selection(self, first, second):
                    holder.setdefault('verification_pairs', []).append((str(first), str(second)))
                    self.last_call = dict(inference_type='selection_verification', request_id=f's{len(holder["emulator"].actions)}', latency_seconds=.05)
                    return {}
            real_track = cli.track_selection
            def track(*args, **kw):
                result, info = real_track(*args, **kw)
                if selection_changed:
                    result['current_selection'] = 'Corrected selection'
                if verification:
                    args[7](args[5], args[6])
                    info['verification_requested'] = True
                return result, info
            real_fresh = cli.freshness
            def freshness(*args):
                result, info = real_fresh(*args)
                if stale and len(holder['emulator'].actions) == 1:
                    info['input_fresh'] = False
                    holder['controls'].stopped.set()
                return result, info
            with patch.object(memory, 'DATA', root), patch.object(cli, 'DATA', root), \
                 patch.object(cli, 'Config', return_value=cfg), patch.object(cli, 'Controls', Controls), \
                 patch.object(cli, 'ModelClient', Model), patch.object(cli, 'EmulatorClient', Emulator), \
                 patch.object(cli, 'ServerManager'), patch.object(cli, 'Watchdog'), patch.object(cli, 'AngieMutex'), \
                 patch.object(cli.threading, 'Thread'), patch.object(cli, 'rom_identity', return_value='test'), \
                 patch.object(cli, 'track_selection', side_effect=track), patch.object(cli, 'freshness', side_effect=freshness):
                self.assertEqual(cli.run(start_paused=False), 0)
            events = memory.read_events(root / 'memory/angie.sqlite3')
            return holder, events

    def test_one_combined_call_per_ordinary_action_and_persistence(self):
        holder, events = self.runtime()
        self.assertEqual(holder['decisions'], 1)
        self.assertEqual(holder['emulator'].actions, ['A', 'A', 'A'])
        turns = [e for e in events if e['kind'] == 'turn']
        self.assertEqual(len(turns), 3)
        for index, turn in enumerate(turns):
            self.assertEqual(turn['observation']['summary'], f'Page {index}')
            self.assertEqual(turn['outcome']['summary'], f'Page {index + 1}')
            self.assertEqual(holder['combined'][index]['step_number'], turn['step_number'])
            self.assertEqual(holder['combined'][index]['executed_action'], turn['executed_action'])
            self.assertEqual(turn['observed_effect'], 'dialogue_advanced')
        self.assertEqual(turns[1]['decision_model']['source_result_step'], turns[0]['step_number'])
        self.assertEqual(turns[1]['latency']['logical_model_calls'], 1)
        self.assertEqual(sum(e['kind'] == 'action_cycle' for e in events), 3)

    def test_wait_never_becomes_controller_evidence(self):
        _, events = self.runtime(action='WAIT')
        turns = [e for e in events if e['kind'] == 'turn']
        self.assertTrue(all(not e['causal_evidence_eligible'] for e in turns))
        self.assertTrue(all(not e['physical_action'] for e in events if e['kind'] == 'action_cycle'))

    def test_selection_correction_invalidates_cached_decision(self):
        holder, _ = self.runtime(selection_changed=True)
        self.assertEqual(holder['decisions'], 3)

    def test_stale_result_decision_sends_no_next_input(self):
        holder, events = self.runtime(stale=True)
        self.assertEqual(holder['emulator'].actions, ['A'])
        stale = next(e for e in events if e['kind'] == 'stale_decision')
        self.assertFalse(stale['causal_evidence_eligible'])
        self.assertIsNone(stale['executed_action'])

    def test_combined_failure_preserves_executed_input_and_pauses(self):
        holder, events = self.runtime(failure=True)
        self.assertEqual(holder['emulator'].actions, ['A'])
        turn = next(e for e in events if e['kind'] == 'turn')
        self.assertEqual(turn['executed_action']['action'], 'A')
        self.assertNotIn('outcome', turn)
        self.assertFalse(turn['causal_evidence_eligible'])
        self.assertEqual(turn['result_model']['inference_type'], 'combined')
        self.assertTrue(holder['controls'].paused.is_set())

    def test_reflection_uses_completed_turns_and_invalidates_proposal(self):
        holder, events = self.runtime(reflection_interval=2)
        self.assertEqual(holder['reflections'], 1)
        self.assertEqual(holder['decisions'], 2)
        self.assertEqual(sum(e['kind'] == 'reflection' for e in events), 1)
        for interval in (16, 24):
            holder, events = self.runtime(reflection_interval=interval, stop_after=interval + 1)
            self.assertEqual(holder['reflections'], 1)
            self.assertEqual(holder['decisions'], 2)

    def test_combined_history_request_is_consumed_before_next_input(self):
        holder, events = self.runtime(recall=True)
        self.assertEqual(holder['decisions'], 3)
        recalls = [e for e in events if e['kind'] == 'history_recall']
        self.assertEqual(len(recalls), 2)
        self.assertEqual(recalls[0]['query'], 'old instructions')

    def test_selection_verification_keeps_the_result_model_and_correct_image_pair(self):
        holder, events = self.runtime(verification=True)
        self.assertEqual(holder['decisions'], 1)
        turns = [e for e in events if e['kind'] == 'turn']
        for turn, (before, after) in zip(turns, holder['verification_pairs']):
            self.assertTrue(Path(before).as_posix().endswith(turn['capture']))
            self.assertTrue(Path(after).as_posix().endswith(turn['result_capture']))
            self.assertEqual(turn['result_model']['inference_type'], 'combined')
            self.assertEqual(turn['selection_model']['inference_type'], 'selection_verification')
        self.assertEqual(turns[1]['observation_model']['inference_type'], 'combined')

    def test_name_confirmation_still_executes_start_then_a_without_extra_decision(self):
        holder, events = self.runtime(naming=True)
        self.assertEqual(holder['emulator'].actions, ['START', 'A', 'A'])
        turns = [e for e in events if e['kind'] == 'turn']
        self.assertEqual(turns[1]['decision_model']['source'], 'name_confirmation')
        self.assertEqual(holder['decisions'], 1)

    def test_sequence_observes_every_press_and_combines_only_the_final_result(self):
        holder, events = self.runtime(sequence=True)
        self.assertEqual(holder['emulator'].actions, ['A', 'A', 'A'])
        self.assertEqual(holder['decisions'], 1)
        self.assertEqual(len(holder['combined']), 1)
        turns = [e for e in events if e['kind'] == 'turn']
        self.assertEqual(turns[1]['decision_model']['source'], 'sequence')
        self.assertEqual(turns[2]['outcome']['summary'], 'Page 3')


if __name__ == '__main__':
    unittest.main()
