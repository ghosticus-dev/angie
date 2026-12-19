"""Check the inherited launch profile; optionally load it and read a saved image.

Never connects to mGBA or writes learned memory. Use the launcher's -ModelCheck
option to inherit exactly the same model and memory settings as normal gameplay.
"""
import argparse
import json
import logging
import threading
import time
from pathlib import Path

from angie.config import CAPTURE, Config, DATA
from angie.model import ModelClient, ModelError
from angie.safety import (AngieMutex, ServerManager, Watchdog, discover_servers,
                          endpoint_occupied, gpu_diagnostics, host_cache_arguments,
                          gpu_process_memory,
                          log_memory, preflight, profile_arguments, verify_offload_support)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load', action='store_true')
    parser.add_argument('--image', type=Path, default=CAPTURE)
    parser.add_argument('--output', type=Path, default=DATA / 'backend-checks')
    parser.add_argument('--decision', action='store_true')
    parser.add_argument('--combined', action='store_true')
    parser.add_argument('--manifest', type=Path, help='JSON list of saved image paths and expected observation fields')
    parser.add_argument('--combined-cases', action='store_true')
    parser.add_argument('--seed', type=int, help='Fixed request seed for paired comparisons; gameplay defaults are unchanged')
    parser.add_argument('--repeats', type=int, choices=range(1, 4), default=1)
    args = parser.parse_args(argv)
    cases = json.loads(args.manifest.read_text(encoding='utf-8')) if args.manifest else []
    if not isinstance(cases, list) or len(cases) > 12:
        raise ValueError('Visual check manifest must contain at most 12 saved cases')
    for case in cases:
        if not Path(case['image']).is_file():
            raise ValueError('Missing saved visual-check image: ' + case['image'])
    logging.basicConfig(level=logging.INFO)
    cfg = Config()
    for path in (cfg.server_executable, cfg.server_model, cfg.server_mmproj):
        if not Path(path).is_file():
            raise RuntimeError(f'Required backend file is missing: {path}')
    host_cache_arguments(cfg.server_executable)
    verify_offload_support(cfg)
    print(preflight(cfg).concise(), flush=True)
    print('Backend allocation controls:', profile_arguments(cfg), flush=True)
    if not args.load:
        return
    if not args.image.is_file():
        raise RuntimeError(f'Saved screenshot is missing: {args.image}')
    mutex = AngieMutex()
    if not mutex.acquire():
        raise RuntimeError('Angie controller is running; model check refused')
    server = watcher = None
    report = {'samples': [], 'gpu_samples': [], 'gpu_process_samples': [], 'calls': [], 'model': cfg.server_model,
              'context': cfg.server_context_tokens, 'image': str(args.image), 'config': vars(cfg)}
    report['benchmark'] = {'decision': args.decision, 'combined': args.combined,
                           'combined_cases': args.combined_cases, 'seed': args.seed, 'repeats': args.repeats}
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    stopped = threading.Event()
    finished = threading.Event()
    sampler = None
    try:
        if discover_servers() or endpoint_occupied(cfg.model_url):
            raise RuntimeError('Existing backend/endpoint; model check refused')
        with (folder / 'server.log').open('w', encoding='utf-8') as output:
            server = ServerManager(cfg, output=output)
            server.cancelled = stopped.is_set

            def on_emergency(state):
                stopped.set()
                server.emergency_stop()

            def sample():
                ticks = 0
                while not finished.wait(1):
                    report['samples'].append(log_memory('model_check', 'diagnostic', server.metadata.get('pid')))
                    ticks += 1
                    if ticks % 5 == 0:
                        report['gpu_samples'].append(gpu_diagnostics())
                        report['gpu_process_samples'].append(gpu_process_memory(server.metadata.get('pid')))

            def guard():
                if stopped.is_set():
                    raise RuntimeError('Model check stopped by memory watchdog/backend exit')

            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            report['before'] = log_memory('before', 'diagnostic')
            watcher = Watchdog(cfg, on_emergency, lambda code: on_emergency(None), server)
            watcher.start()
            started = time.monotonic()
            server.prepare()
            report['startup_seconds'] = round(time.monotonic() - started, 2)
            report['server'] = server.metadata.copy()
            report['ready'] = log_memory('ready', 'diagnostic', server.metadata.get('pid'))
            report['gpu_ready'] = gpu_diagnostics()
            model = ModelClient(cfg)
            model.request_seed = args.seed
            model.server_pid = lambda: server.metadata.get('pid')
            model.server_alive = server.is_alive
            model.emergency_shutdown = server.emergency_shutdown.is_set
            model.inference_guard = guard
            started = time.monotonic()
            report['observation'] = model.observe(args.image, [])
            report['observation_seconds'] = round(time.monotonic() - started, 2)
            report['observation_call'] = model.last_call
            report['calls'].append(dict(model.last_call))
            def decision_check(obs):
                try:
                    model.decide(obs, [], [], image=args.image)
                except ModelError as exc:
                    if exc.kind not in {'structural_validation', 'semantic_validation', 'malformed_json'}:
                        raise
                    report.setdefault('validation_errors', []).append(str(exc))
                finally:
                    report['calls'].append(dict(model.last_call))
            if args.decision:
                decision_check(report['observation'])
            if args.combined:
                report['combined'] = model.observe_decide(args.image, [], [], previous={
                    'observation': report['observation'], 'executed_action': {
                        'action': 'WAIT', 'frames': 2, 'purpose': 'Saved-frame check; no input sent'},
                    'input_sent': False})
                report['calls'].append(dict(model.last_call))
            for _ in range(args.repeats - 1):
                obs = model.observe(args.image, [], previous={
                    'observation': report['observation'], 'capture': str(args.image)})
                report['calls'].append(dict(model.last_call))
                if args.decision:
                    decision_check(obs)
            report['visual_cases'] = []
            for case in cases:
                guard()
                proposed = None
                if args.combined_cases:
                    obs, proposed = model.observe_decide(Path(case['image']), [], [], previous={
                        'capture': case['image'], 'input_sent': False,
                        'observation': {}, 'executed_action': {}})
                else:
                    obs = model.observe(Path(case['image']), [])
                mismatches = {key: {'expected': expected, 'actual': obs.get(key)}
                              for key, expected in case.get('expected', {}).items() if obs.get(key) != expected}
                report['visual_cases'].append({'name': case['name'], 'image': case['image'],
                    'observation': obs, 'decision': proposed, 'mismatches': mismatches, 'call': dict(model.last_call)})
            guard()
            report['after_inference'] = log_memory('after_inference', 'diagnostic', server.metadata.get('pid'))
            report['gpu_after'] = gpu_diagnostics()
            report['status'] = 'passed'
            print('Model check passed:', json.dumps(report['observation']), flush=True)
    except BaseException as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        if 'model' in locals():
            report['failed_call'] = model.last_call
        raise
    finally:
        finished.set()
        if sampler:
            sampler.join(timeout=8)
        if watcher:
            watcher.stop()
            watcher.join(timeout=5)
        if server:
            report['server'] = server.metadata.copy()
            if 'started' in locals() and 'startup_seconds' not in report:
                report['startup_seconds'] = round(time.monotonic() - started, 2)
            server.stop()
        report['after_shutdown'] = log_memory('shutdown', 'diagnostic')
        (folder / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        mutex.release()


if __name__ == '__main__':
    main()
