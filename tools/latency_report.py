"""Summarize bounded backend-check evidence without large raw response/log payloads."""
import argparse
import json
import re
from pathlib import Path


def summarize(report, log_text=''):
    samples = report.get('samples', [])
    gpu = [row for sample in report.get('gpu_samples', []) for row in sample]
    gpu += report.get('gpu_after', [])
    def extremum(field, function, nested=None):
        values = [(s.get(nested) or {}).get(field) if nested else s.get(field) for s in samples]
        values = [v for v in values if isinstance(v, (int, float))]
        return function(values) if values else None
    calls = report.get('calls', []) or [report.get('observation_call', {})]
    process_gpu = [row for sample in report.get('gpu_process_samples', []) for row in sample]
    return {'status': report.get('status'), 'error': report.get('error'), 'config': report.get('config'),
            'benchmark': report.get('benchmark'),
            'arguments': report.get('server', {}).get('arguments'), 'startup_seconds': report.get('startup_seconds'),
            'calls': [{k: c.get(k) for k in ('inference_type', 'latency_seconds', 'input_tokens', 'output_tokens',
                'context_seconds', 'request_seconds', 'backend_timings', 'failure_kind', 'retry_occurred', 'seed',
                'parsed_response')} for c in calls],
            'max_resident_bytes': extremum('working_set', max, 'llama'),
            'max_private_bytes': extremum('private_bytes', max, 'llama'),
            'min_available_bytes': extremum('available_ram', min),
            'min_commit_headroom_bytes': extremum('commit_headroom', min),
            'max_gpu_used_mib': max((r['used_vram_mib'] for r in gpu), default=None),
            'min_gpu_free_mib': min((r['free_vram_mib'] for r in gpu), default=None),
            'max_gpu_shared_bytes': max((r['SharedUsage'] for r in process_gpu), default=None),
            'image_decode_ms': [int(value) for value in re.findall(r'image decoded.*?in (\d+) ms', log_text)],
            'buffers_mib': {name: float(value) for name, value in re.findall(
                r'(CUDA0 KV|CUDA0 RS|CUDA0 model|CPU_Mapped model) buffer size\s*=\s*([\d.]+) MiB', log_text)},
            'visual_observation': report.get('observation'), 'validation_errors': report.get('validation_errors', []),
            'visual_cases': [{**{k: c[k] for k in ('name', 'observation', 'mismatches')},
                              'decision': c.get('decision'),
                              'call': {k: c['call'].get(k) for k in ('inference_type', 'latency_seconds',
                                  'input_tokens', 'output_tokens', 'backend_timings', 'failure_kind')}}
                             for c in report.get('visual_cases', [])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    reports = {p.parent.relative_to(args.root).as_posix(): summarize(json.loads(p.read_text()),
                (p.parent / 'server.log').read_text(encoding='utf-8', errors='replace') if (p.parent / 'server.log').exists() else '')
               for p in sorted(args.root.rglob('report.json'))}
    result = json.dumps(reports, indent=2)
    if args.output:
        args.output.write_text(result, encoding='utf-8')
    else:
        print(result)


if __name__ == '__main__':
    main()
