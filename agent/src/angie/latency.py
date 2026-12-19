"""Provisional next inputs bound to a specific completed action/result pair."""
from copy import deepcopy
from dataclasses import dataclass


def call_diagnostics(call):
    """Keep bounded diagnostics when another request replaces last_call."""
    return {k: ([{a: b for a, b in attempt.items() if a != 'raw_model_response'}
                 for attempt in v] if k == 'attempts' else v)
            for k, v in call.items()
            if k not in {'raw_model_response', 'raw_model_message', 'parsed_response'}}


def call_usage(call):
    attempts = call.get('attempts') or [call]
    inputs = sum(c.get('input_tokens') or 0 for c in attempts)
    outputs = sum(c.get('output_tokens') or 0 for c in attempts)
    requests = len(attempts)
    logical = 1
    for prior in call.get('preceding_calls', []):
        i, o, r, n = call_usage(prior)
        inputs, outputs, requests, logical = inputs + i, outputs + o, requests + r, logical + n
    for recovery in call.get('recovery_attempts', []):
        i, o, r, _ = call_usage(recovery)
        inputs, outputs, requests = inputs + i, outputs + o, requests + r
    return inputs, outputs, requests, logical


@dataclass
class ResultProposal:
    session: str
    source_step: int
    frame: int
    generation: int
    observation: dict
    decision: dict
    model: dict

    @classmethod
    def bind(cls, session, step, frame, generation, observation, decision, model):
        return cls(session, step, frame, generation, deepcopy(observation), deepcopy(decision), deepcopy(model))

    def matches(self, session, step, frame, generation, observation):
        tracking = observation.get('selection_tracking') or {}
        def agrees(key, value):
            if key == 'selection_status' and value in {'highlighted', 'changed'}:
                return observation.get(key) in {'highlighted', 'changed'}
            return observation.get(key) == value
        return (self.session == session and self.source_step + 1 == step
                and self.frame == frame and self.generation == generation
                and not tracking.get('label_conflict') and tracking.get('previous_label_matches', True)
                and all(agrees(k, v) for k, v in self.observation.items()))


def turn_timings(record, started):
    """Unique logical calls: a reused combined response is not charged twice."""
    import time
    calls = [record.get(k) or {} for k in ('observation_model', 'decision_model', 'result_model', 'selection_model', 'reflection_model')]
    seen = set()
    total = 0
    count = 0
    input_tokens = output_tokens = requests = 0
    for call in calls:
        if call.get('source') or not call.get('inference_type'):
            continue
        identity = call.get('request_id') or id(call)
        if identity in seen:
            continue
        seen.add(identity)
        if not call.get('reused'):
            total += call.get('latency_seconds') or 0
            i, o, r, n = call_usage(call)
            input_tokens += i
            output_tokens += o
            requests += r
            count += n
    return {'wall_seconds': round(time.perf_counter() - started, 4),
            'model_seconds': round(total, 4), 'logical_model_calls': count,
            'backend_requests': requests, 'input_tokens': input_tokens, 'output_tokens': output_tokens,
            'input': (0 if (record.get('observation_model') or {}).get('reused') else
                      (record.get('input_stabilization') or {}).get('elapsed_seconds')),
            'current_observation': (0 if (record.get('observation_model') or {}).get('reused') else
                                    (record.get('observation_model') or {}).get('latency_seconds')),
            'decision': (0 if (record.get('decision_model') or {}).get('reused') else
                         (record.get('decision_model') or {}).get('latency_seconds')),
            'result': (record.get('result_model') or {}).get('latency_seconds'),
            'selection': (record.get('selection_model') or {}).get('latency_seconds'),
            'post_action_stabilization': record.get('post_action_stabilization_seconds')}
