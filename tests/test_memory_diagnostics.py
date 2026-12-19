import json
import os
import unittest
from unittest.mock import Mock, patch
from angie.config import Config
from angie.safety import (MemoryState, ServerManager, host_cache_arguments,
                          log_memory, process_memory)
from angie.cli import Controls, _handle_memory_emergency, _check_inference
from angie.model import ModelClient, ModelError
from angie.structured import DECISION_SCHEMA


class MemoryDiagnosticsTests(unittest.TestCase):
    def test_cache_flags_supported_or_fail_closed(self):
        with patch('angie.safety.subprocess.check_output', return_value='--cache-ram N --no-cache-idle-slots'):
            self.assertEqual(host_cache_arguments('server'), ['--cache-ram', '0', '--no-cache-idle-slots'])
        with patch('angie.safety.subprocess.check_output', return_value='--ctx-size N'):
            with self.assertRaisesRegex(RuntimeError, 'host-cache controls'):
                host_cache_arguments('server')

    def test_adoption_refuses_old_cache_policy(self):
        cfg = Config()
        manager = ServerManager(cfg)
        process = Mock(command_line=f'llama-server -m {cfg.server_model} --mmproj {cfg.server_mmproj} --port 8080 --ctx-size {cfg.server_context_tokens} --parallel 1')
        with patch('angie.safety.slot_count', return_value=1):
            self.assertFalse(manager._compatible(process, {'status': 'ok'}, {'n_ctx': cfg.server_context_tokens}))

    def test_telemetry_with_server_and_without_server(self):
        state = MemoryState(32, 8, 30, 40)
        with patch('angie.safety.memory_state', return_value=state), patch('angie.safety.process_memory', side_effect=lambda pid: {'pid': pid, 'private_bytes': 5, 'working_set': 4} if pid else None):
            with self.assertLogs('angie.safety', level='INFO') as logs:
                values = log_memory('inference_start', 'selection_verification', 123)
            self.assertEqual(values['llama']['private_bytes'], 5)
            self.assertEqual(values['commit_percent'], 75)
            self.assertEqual(values['commit_headroom'], 10)
            self.assertIsNone(log_memory('inference_end', 'decision')['llama'])
            self.assertIn('selection_verification', logs.output[0])

    def test_access_or_probe_failure_is_nonfatal(self):
        for failure in (OSError('access denied'), RuntimeError('process disappeared')):
            with patch('angie.safety.memory_state', side_effect=failure), patch('angie.safety.process_memory', side_effect=failure):
                values = log_memory('inference_end', 'observation', 123)
                self.assertIn('system_error', values)
                self.assertIn('error', values['python'])
                self.assertIn('error', values['llama'])
        self.assertIsNone(process_memory(None))

    def test_emergency_pauses_stops_owned_child_and_blocks_more_requests(self):
        controls = Controls()
        server = ServerManager(Config())
        child = Mock(pid=123)
        child.poll.return_value = None
        server.process, server.owned = child, True
        with patch('angie.safety.log_memory'):
            _handle_memory_emergency(MemoryState(32, 8, 39, 40), controls, server)
        self.assertTrue(controls.paused.is_set())
        self.assertTrue(controls.safety_stop.is_set())
        self.assertTrue(server.emergency_shutdown.is_set())
        child.terminate.assert_called_once()
        self.assertIsNone(server.process)
        self.assertEqual(controls.command('s'), 'PAUSED')
        with self.assertRaises(ModelError):
            _check_inference(controls, server)

    def test_emergency_does_not_claim_external_server_was_terminated(self):
        server = ServerManager(Config())
        server.metadata = {"pid": 999, "owned": False}
        with patch('angie.safety.log_memory'):
            server.emergency_stop()
        self.assertFalse(server.emergency_shutdown.is_set())

    def test_reset_classified_only_during_emergency_without_fake_success(self):
        for emergency in (False, True):
            client = ModelClient(Config())
            client.emergency_shutdown = lambda: emergency
            with patch.object(client, '_post_json', side_effect=ConnectionResetError(10054, 'connection closed')), patch('angie.model.log_memory') as telemetry:
                with self.assertRaises(ModelError) as caught:
                    client._chat('decision', DECISION_SCHEMA, 'task')
            self.assertEqual(caught.exception.kind, 'emergency_shutdown' if emergency else 'connection_error')
            self.assertEqual([call.args[0] for call in telemetry.call_args_list],
                             [] if emergency else ['inference_start', 'inference_error'])


if __name__ == '__main__':
    unittest.main()
