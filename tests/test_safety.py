import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from angie.config import Config
from angie.safety import (AngieMutex, MemoryState, OwnedJob, ServerManager, Watchdog,
                          emergency, preflight, profile_arguments, verify_offload_support)
from angie.cli import Controls, _check_inference

PROFILE = (' -ngl 99 --flash-attn on --cache-type-k f16 --cache-type-v f16'
           ' --ubatch-size 256 --batch-size 2048 --threads 8 --fit off'
           ' --no-context-shift --mmproj-offload')


class SafetyTests(unittest.TestCase):
    def cfg(self, **overrides):
        values = dict(memory_min_available_gib=4, memory_min_commit_headroom_gib=4,
                      model_context_tokens=32768, server_context_tokens=32768,
                      context_soft_tokens=24000, context_reserve_tokens=8000,
                      memory_max_commit_percent=90, memory_emergency_consecutive_samples=3,
                      memory_watchdog_interval_seconds=.01)
        values.update(overrides)
        return Config(**values)

    def test_16k_configuration_requires_matching_context_and_fitting_budget(self):
        limits = dict(model_context_tokens=16384, server_context_tokens=16384,
                      context_soft_tokens=12000, context_reserve_tokens=4000)
        self.assertEqual(self.cfg(**limits).model_context_tokens, 16384)
        for overrides in ({"server_context_tokens": 32768}, {"server_parallel": 2},
                          {"context_soft_tokens": 13000}, {"model_context_tokens": 8192}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.cfg(**(limits | overrides))

    def test_9b_16k_server_adoption_and_mismatched_context_refusal(self):
        cfg = self.cfg(model_context_tokens=16384, server_context_tokens=16384,
                       context_soft_tokens=12000, context_reserve_tokens=4000,
                       server_model="models/9B/Qwen3.5-9B-Q4_K_M.gguf",
                       server_mmproj="models/9B/mmproj-F16.gguf")
        process = type("P", (), {"pid": 42, "command_line":
            "llama-server -m models/9B/Qwen3.5-9B-Q4_K_M.gguf --mmproj models/9B/mmproj-F16.gguf --port 8080 --ctx-size 16384 --parallel 1 --cache-ram 0 --no-cache-idle-slots" + PROFILE,
            "executable": "x"})()
        with patch("angie.safety.discover_servers", return_value=[process]), \
             patch("angie.safety.slot_count", return_value=1):
            with patch("angie.safety.endpoint_info", return_value=({"status": "ok"}, {"n_ctx": 16384})):
                manager = ServerManager(cfg)
                manager.prepare()
                self.assertFalse(manager.owned)
                self.assertEqual(manager.metadata["context_tokens"], 16384)
            with patch("angie.safety.endpoint_info", return_value=({"status": "ok"}, {"n_ctx": 32768})):
                with self.assertRaisesRegex(RuntimeError, "16384-token"):
                    ServerManager(cfg).prepare()

    def test_second_controller_is_rejected(self):
        first, second = AngieMutex(), AngieMutex()
        self.assertTrue(first.acquire())
        try: self.assertFalse(second.acquire())
        finally: first.release()
        self.assertTrue(second.acquire())
        second.release()

    def test_multiple_servers_refuse_startup(self):
        process = lambda pid, cmd: type("P", (), {"pid": pid, "command_line": cmd, "executable": ""})()
        manager = ServerManager(self.cfg())
        with patch("angie.safety.discover_servers", return_value=[process(1, "a"), process(2, "b")]), patch("angie.safety.endpoint_info", return_value=({}, {})):
            with self.assertRaisesRegex(RuntimeError, "multiple"): manager.prepare()

    def test_healthy_compatible_server_is_adopted(self):
        process = type("P", (), {"pid": 42, "command_line": "llama-server -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-F16.gguf --port 8080 --ctx-size 32768 --parallel 1 --cache-ram 0 --no-cache-idle-slots" + PROFILE, "executable": "x"})()
        manager = ServerManager(self.cfg())
        with patch("angie.safety.discover_servers", return_value=[process]), patch("angie.safety.endpoint_info", return_value=({"status": "ok"}, {"n_ctx": 32768})), patch("angie.safety.slot_count", return_value=1):
            manager.prepare()
        self.assertFalse(manager.owned)
        self.assertEqual(manager.metadata["pid"], 42)

    def test_unknown_endpoint_and_unverified_server_refuse_startup(self):
        cfg = self.cfg()
        server = type("P", (), {"pid": 43, "command_line": "", "executable": ""})()
        with patch("angie.safety.discover_servers", return_value=[server]), patch("angie.safety.endpoint_info", return_value=({"status": "ok"}, {"n_ctx": 32768})):
            with self.assertRaisesRegex(RuntimeError, "could not be verified"):
                ServerManager(cfg).prepare()
        with patch("angie.safety.discover_servers", return_value=[]), patch("angie.safety.endpoint_info", return_value=({"status": "ok"}, {"n_ctx": 32768})):
            with self.assertRaisesRegex(RuntimeError, "endpoint is occupied"):
                ServerManager(cfg).prepare()

    def test_managed_launch_is_single_and_explicit(self):
        child = Mock(pid=1234)
        child.poll.return_value = None
        manager = ServerManager(self.cfg())
        with patch("angie.safety.discover_servers", return_value=[]), \
             patch("angie.safety.endpoint_info", side_effect=[(None, None), ({"status": "ok"}, {"n_ctx": 32768})]), \
             patch("angie.safety.endpoint_occupied", return_value=False), \
             patch("angie.safety.preflight"), patch("angie.safety.slot_count", return_value=1), \
             patch.object(manager, "_check_startup_memory"), \
             patch("angie.safety.host_cache_arguments", return_value=["--cache-ram", "0", "--no-cache-idle-slots"]), \
             patch("angie.safety.OwnedJob"), patch("angie.safety.subprocess.Popen", return_value=child) as spawn:
            manager.prepare()
            args = spawn.call_args.args[0]
            self.assertEqual(args[args.index("--ctx-size") + 1], "32768")
            self.assertEqual(args[args.index("--parallel") + 1], "1")
            self.assertEqual(args[args.index("-ngl") + 1], "99")
            self.assertEqual(args[args.index("--cache-ram") + 1], "0")
            self.assertIn("--no-cache-idle-slots", args)
            spawn.assert_called_once()
            manager.stop()
        child.terminate.assert_called_once()

    def test_9b_16k_managed_launch_is_single_and_explicit(self):
        child = Mock(pid=1234)
        child.poll.return_value = None
        manager = ServerManager(self.cfg(model_context_tokens=16384, server_context_tokens=16384,
            context_soft_tokens=12000, context_reserve_tokens=4000,
            server_model="models/9B/Qwen3.5-9B-Q4_K_M.gguf", server_mmproj="models/9B/mmproj-F16.gguf"))
        with patch("angie.safety.discover_servers", return_value=[]), \
             patch("angie.safety.endpoint_info", side_effect=[(None, None), ({"status": "ok"}, {"n_ctx": 16384})]), \
             patch("angie.safety.endpoint_occupied", return_value=False), \
             patch("angie.safety.preflight"), patch("angie.safety.slot_count", return_value=1), \
             patch.object(manager, "_check_startup_memory"), \
             patch("angie.safety.host_cache_arguments", return_value=["--cache-ram", "0", "--no-cache-idle-slots"]), \
             patch("angie.safety.OwnedJob"), patch("angie.safety.subprocess.Popen", return_value=child) as spawn:
            manager.prepare()
            args = spawn.call_args.args[0]
            self.assertEqual(args[args.index("--ctx-size") + 1], "16384")
            self.assertEqual(args[args.index("--parallel") + 1], "1")
            self.assertEqual(args[args.index("-ngl") + 1], "99")
            self.assertEqual(args[args.index("-m") + 1], "models/9B/Qwen3.5-9B-Q4_K_M.gguf")
            self.assertEqual(args[args.index("--mmproj") + 1], "models/9B/mmproj-F16.gguf")
            self.assertEqual(args[args.index("--cache-ram") + 1], "0")
            self.assertIn("--no-cache-idle-slots", args)
            spawn.assert_called_once()
            manager.stop()
        child.terminate.assert_called_once()

    def test_cpu_moe_adoption_requires_pageable_experts_without_checkpoints(self):
        cfg = self.cfg(server_cpu_moe=True, server_cache_type='q8_0',
                       server_mmproj_offload=False, server_ubatch=128)
        cmd = (f'llama-server -m {cfg.server_model} --mmproj {cfg.server_mmproj} '
               '--port 8080 --ctx-size 32768 --parallel 1 -ngl 99 '
               '--cache-ram 0 --no-cache-idle-slots ' + ' '.join(profile_arguments(cfg)))
        process = Mock(command_line=cmd)
        manager = ServerManager(cfg)
        with patch('angie.safety.slot_count', return_value=1):
            self.assertTrue(manager._compatible(process, {'status': 'ok'}, {'n_ctx': 32768}))
            for changed in (cmd.replace('--cpu-moe', ''),
                            cmd.replace('--load-mode mmap', '--load-mode mmap+mlock'),
                            cmd.replace('--ctx-checkpoints 0', '--ctx-checkpoints 32'),
                            cmd + ' --n-cpu-moe 4', cmd + ' --override-tensor ffn=CUDA0'):
                with self.subTest(command=changed):
                    process.command_line = changed
                    self.assertFalse(manager._compatible(process, {'status': 'ok'}, {'n_ctx': 32768}))

    def test_cpu_moe_controls_fail_closed_on_unsupported_build(self):
        cfg = self.cfg(server_cpu_moe=True)
        with patch('angie.safety.subprocess.check_output', return_value='--cpu-moe --load-mode --ctx-checkpoints'):
            verify_offload_support(cfg)
        with patch('angie.safety.subprocess.check_output', return_value='--cpu-moe --load-mode'):
            with self.assertRaisesRegex(RuntimeError, 'CPU MoE'):
                verify_offload_support(cfg)

    def test_partial_cpu_moe_placement_and_resident_limit_ownership(self):
        cfg = self.cfg(server_cpu_moe_layers=33)
        cmd = (f'llama-server -m {cfg.server_model} --mmproj {cfg.server_mmproj} '
               '--port 8080 --ctx-size 32768 --parallel 1 -ngl 99 '
               '--cache-ram 0 --no-cache-idle-slots ' + ' '.join(profile_arguments(cfg)))
        process = Mock(command_line=cmd)
        with patch('angie.safety.slot_count', return_value=1):
            self.assertTrue(ServerManager(cfg)._compatible(process, {'status': 'ok'}, {'n_ctx': 32768}))
            for suffix in (' --n-cpu-moe 34', ' --cpu-moe', ' --override-tensor ffn=CPU'):
                process.command_line = cmd + suffix
                self.assertFalse(ServerManager(cfg)._compatible(process, {'status': 'ok'}, {'n_ctx': 32768}))
            process.command_line = cmd
            self.assertFalse(ServerManager(self.cfg(server_cpu_moe_layers=33, server_max_working_set_gib=12))
                             ._compatible(process, {'status': 'ok'}, {'n_ctx': 32768}))
        for change in ({'server_cpu_moe': True, 'server_cpu_moe_layers': 33},
                       {'server_cpu_moe_layers': -1}, {'server_max_working_set_gib': float('nan')},
                       {'server_max_working_set_gib': .5}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.cfg(**change)

    def test_resident_limit_is_adaptive_and_failure_reaps_child(self):
        gib = 1024 ** 3
        for fails in (False, True):
            with self.subTest(fails=fails):
                child = Mock(pid=1234)
                child.poll.return_value = None
                manager = ServerManager(self.cfg(server_max_working_set_gib=12))
                with patch('angie.safety.discover_servers', return_value=[]), \
                     patch('angie.safety.endpoint_info', side_effect=[(None, None), ({'status': 'ok'}, {'n_ctx': 32768})]), \
                     patch('angie.safety.endpoint_occupied', return_value=False), \
                     patch('angie.safety.preflight', return_value=MemoryState(32*gib, 14*gib, 20*gib, 40*gib)), \
                     patch('angie.safety.slot_count', return_value=1), \
                     patch('angie.safety.host_cache_arguments', return_value=[]), \
                     patch('angie.safety.OwnedJob'), \
                     patch('angie.safety.subprocess.Popen', return_value=child), \
                     patch.object(manager, '_check_startup_memory'), \
                     patch('angie.safety.limit_working_set', side_effect=OSError('quota denied') if fails else None) as limiter:
                    if fails:
                        with self.assertRaisesRegex(OSError, 'quota denied'):
                            manager.prepare()
                    else:
                        manager.prepare()
                        self.assertEqual(manager.metadata['max_working_set_gib'], 10)
                        manager.stop()
                    limiter.assert_called_once_with(child, 10)
                child.terminate.assert_called_once()
                self.assertIsNone(manager.process)

    def test_startup_failure_reaps_owned_child(self):
        gib = 1024 ** 3
        healthy = MemoryState(32*gib, 12*gib, 20*gib, 40*gib)
        pressure = MemoryState(32*gib, 3*gib, 20*gib, 40*gib)
        # Exercise pressure, probe failure, timeout, and cancellation after spawn.
        for failure in ('pressure', 'probe', 'timeout', 'cancelled'):
            with self.subTest(failure=failure):
                child = Mock(pid=1234)
                child.poll.return_value = None
                manager = ServerManager(self.cfg())
                with patch('angie.safety.discover_servers', return_value=[]), \
                     patch('angie.safety.endpoint_info', return_value=(None, None)), \
                     patch('angie.safety.endpoint_occupied', return_value=False), \
                     patch('angie.safety.preflight'), \
                     patch('angie.safety.host_cache_arguments', return_value=[]), \
                     patch('angie.safety.OwnedJob'), \
                     patch('angie.safety.log_memory'), \
                     patch('angie.safety.subprocess.Popen', return_value=child), \
                     patch('angie.safety.memory_state', side_effect=OSError('probe unavailable')
                           if failure == 'probe' else None, return_value=pressure
                           if failure == 'pressure' else healthy), \
                     patch('angie.safety.time.monotonic', side_effect=[0, 31] if failure == 'timeout' else [0, 1]), \
                     patch.object(manager, '_check_cancelled', side_effect=[None, None, RuntimeError('cancelled')]
                                  if failure == 'cancelled' else None):
                    with self.assertRaises((RuntimeError, OSError)):
                        manager.prepare()
                child.terminate.assert_called_once()
                self.assertIsNone(manager.process)
                self.assertFalse(manager.owned)

    def test_larger_profile_startup_deadline_is_used(self):
        child = Mock(pid=1234)
        child.poll.return_value = None
        manager = ServerManager(self.cfg(server_startup_timeout_seconds=180))
        with patch('angie.safety.discover_servers', return_value=[]), \
             patch('angie.safety.endpoint_info', side_effect=[(None, None), ({'status': 'ok'}, {'n_ctx': 32768})]), \
             patch('angie.safety.endpoint_occupied', return_value=False), \
             patch('angie.safety.preflight'), patch('angie.safety.slot_count', return_value=1), \
             patch('angie.safety.host_cache_arguments', return_value=[]), \
             patch('angie.safety.OwnedJob'), \
             patch('angie.safety.subprocess.Popen', return_value=child), \
             patch.object(manager, '_check_startup_memory'), \
             patch('angie.safety.time.monotonic', side_effect=[0, 60]):
            manager.prepare()
            self.assertTrue(manager.owned)
            manager.stop()
        for timeout in (0, 601, float('inf'), float('nan')):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.cfg(server_startup_timeout_seconds=timeout)

    def test_unexpected_exit_disables_inference_without_respawn(self):
        controls = Controls()
        manager = ServerManager(self.cfg())
        manager.owned = True
        manager.process = Mock(returncode=1)
        manager.process.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            _check_inference(controls, manager)
        self.assertTrue(controls.safety_stop.is_set())
        self.assertEqual(controls.command("p"), "PAUSED")
        self.assertEqual(controls.command("s"), "PAUSED")

    def test_memory_preflight_thresholds(self):
        low = MemoryState(16 * 1024**3, 3 * 1024**3, 4 * 1024**3, 16 * 1024**3)
        with patch("angie.safety.memory_state", return_value=low), self.assertRaisesRegex(RuntimeError, "refusing"):
            preflight(self.cfg())
        high_commit = MemoryState(16 * 1024**3, 8 * 1024**3, 15 * 1024**3, 16 * 1024**3)
        with patch("angie.safety.memory_state", return_value=high_commit), self.assertRaisesRegex(RuntimeError, "refusing"):
            preflight(self.cfg())

    def test_normal_memory_allows_startup(self):
        state = MemoryState(16 * 1024**3, 8 * 1024**3, 8 * 1024**3, 16 * 1024**3)
        with patch("angie.safety.memory_state", return_value=state): self.assertIs(state, preflight(self.cfg()))

    def test_watchdog_requires_three_bad_samples(self):
        good = MemoryState(16 * 1024**3, 8 * 1024**3, 8 * 1024**3, 16 * 1024**3)
        bad = MemoryState(16 * 1024**3, 1 * 1024**3, 15 * 1024**3, 16 * 1024**3)
        called = []
        watcher = Watchdog(self.cfg(), called.append)
        with patch("angie.safety.memory_state", side_effect=[bad, good]), \
             patch.object(watcher.stop_event, "wait", side_effect=[False, False, True]):
            watcher.run()
        self.assertEqual(called, [])
        with patch("angie.safety.memory_state", side_effect=[bad, bad, bad]), \
             patch.object(watcher.stop_event, "wait", return_value=False):
            watcher.run()
        self.assertEqual(len(called), 1)
        self.assertTrue(emergency(self.cfg(), bad))

    def test_watchdog_stops_on_backend_exit_and_memory_probe_failure(self):
        manager = ServerManager(self.cfg())
        manager.process = Mock()
        manager.process.poll.return_value = 7
        manager.owned = True
        exits = []
        watcher = Watchdog(self.cfg(), lambda _: self.fail("memory callback should not run"), exits.append, manager)
        with patch.object(watcher.stop_event, "wait", return_value=False):
            watcher.run()
        self.assertEqual(exits, [7])

        emergencies = []
        watcher = Watchdog(self.cfg(), emergencies.append)
        with patch("angie.safety.memory_state", side_effect=OSError("probe failed")), \
             patch.object(watcher.stop_event, "wait", return_value=False):
            watcher.run()
        self.assertEqual(emergencies, [None])

    def test_external_process_is_not_terminated(self):
        manager = ServerManager(self.cfg())
        manager.metadata = {"pid": 999, "owned": False}
        manager.process = Mock()
        manager.stop()
        self.assertFalse(manager.owned)
        manager.process.terminate.assert_not_called()

    def test_owned_test_process_is_terminated(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        manager = ServerManager(self.cfg())
        manager.process = child
        manager.owned = True
        manager.metadata = {"pid": child.pid, "owned": True}
        try:
            manager.job = OwnedJob(child)
            manager.stop()
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None:
                child.kill(); child.wait(timeout=5)


if __name__ == "__main__": unittest.main()
