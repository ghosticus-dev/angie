"""Bounded, task-specific attention assembled from durable storage."""
from dataclasses import dataclass, field
import json


def short(value, limit=400):
    return str(value or "")[:limit]


def observation_state(observation):
    if not isinstance(observation, dict):
        return {}
    keys = ("screen_type", "interface_context", "state_context", "visible_options", "current_selection", "button_hints",
            "entered_text", "summary", "player", "player_facing", "north", "south", "east", "west",
            "landmarks_paths_exits", "interactables", "visible_text", "selection_status", "uncertainties",
            "screen_mode", "explicit_current_prompt", "instructional_control_text", "page_indicator", "is_modal", "text_entry_visible",
            "dialogue_text_status", "continuation_marker_visible")
    return {key: observation[key] if isinstance(observation[key], bool) else short(observation[key])
            for key in keys if key in observation and (observation[key] or isinstance(observation[key], bool))}


def compact_memory(item):
    return {key: short(item[key], 1200) if isinstance(item[key], str) else item[key] for key in ("kind", "id", "type", "subject", "category", "content",
                                   "statement", "confidence", "interface_context", "state_context", "action") if key in item}


def compact_event(event):
    discarded = (event.get("kind") in {"stale_decision", "decision_cancelled"}
                 or event.get("input_status") == "discarded" or bool(event.get("stale_decision")))
    not_sent = discarded or event.get("input_sent") is False or ("executed_action" in event and not event["executed_action"])
    action = {} if not_sent else (event.get("executed_action") or event.get("decision") or event.get("action") or {})
    outcome = event.get("outcome") or event.get("result") or {}
    observation = event.get("observation") or {}
    if not isinstance(action, dict) or not isinstance(outcome, dict):
        return None
    reading_keys = ("dialogue_text_status", "continuation_marker_visible")
    result = {"id": event.get("id"),
            "observation": {key: short(observation.get(key)) for key in ("screen_type", "interface_context", "state_context", "summary", "player", "player_facing", "visible_text", "current_selection", "entered_text")
                            if isinstance(observation, dict) and observation.get(key)} |
                           {key: observation[key] for key in reading_keys if isinstance(observation, dict) and key in observation},
            "action": {key: action[key] for key in ("action", "frames", "purpose") if key in action},
            "outcome": {key: short(outcome.get(key)) for key in ("summary", "player", "player_facing", "visible_text", "current_selection", "entered_text", "selection_status", "uncertainties")
                        if outcome.get(key)} | {key: outcome[key] for key in reading_keys if key in outcome},
            "observed_effect": short(event.get("observed_effect"), 80),
            "progress": event.get("progress") if type(event.get("progress")) is bool else None,
            "causal_evidence_eligible": event.get("causal_evidence_eligible")}
    result["input_sent"] = bool(action)
    result["input_status"] = "discarded" if discarded else ("not_sent" if not action else
                            "executed" if outcome else "executed_result_unknown")
    proposal = event.get("discarded_action") or event.get("proposed_action")
    if isinstance(proposal, dict):
        result["proposed_action"] = {key: proposal[key] for key in ("action", "frames", "purpose") if key in proposal}
    if not_sent:
        result["outcome"] = {}
        result["observed_effect"] = ""
        result["progress"] = None
        result["causal_evidence_eligible"] = False
        result["discard_reason"] = short(event.get("discard_reason") or event.get("reason") or
                                        (event.get("error") or {}).get("message") or
                                        "No controller input was sent", 180)
    return result


def compact_history(event):
    """An attributed past observation is not the current screen or a durable rule."""
    result = compact_event(event) or {}
    result.update({key: event.get(key) for key in
                   ('id', 'at', 'session_id', 'memory_epoch', 'game_id', 'step_number')})
    result['historical'] = True
    if isinstance(result.get('action'), dict) and 'purpose' in result['action']:
        result['action']['purpose'] = short(result['action']['purpose'], 256)
    for stage in ('observation', 'outcome'):
        source = event.get(stage) or (event.get('result') if stage == 'outcome' else {}) or {}
        if isinstance(source, dict) and (stage == 'observation' or result.get('input_sent')):
            for key in ('visible_text', 'landmarks_paths_exits', 'interactables', 'button_hints'):
                if source.get(key):
                    result.setdefault(stage, {})[key] = short(source[key], 1600 if key == 'visible_text' else 256)
    return result


@dataclass
class ContextBuilder:
    system: str
    task: str
    observation: dict | None = None
    world_state: dict | None = None
    goal: str | None = None
    memories: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    image_url: str | None = None
    image_urls: list[str] = field(default_factory=list)
    memory_limit: int = 5
    recent_limit: int = 5
    last_transition: dict | None = None
    controls: list[dict] = field(default_factory=list)
    blocked_actions: dict[str, int] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    history_limit: int = 4

    def __post_init__(self):
        self.memories = [compact_memory(m) for m in self.memories[:self.memory_limit]]
        self.events = [e for e in (compact_event(e) for e in self.events[-self.recent_limit:]) if e] if self.recent_limit else []
        self.history = [compact_history(e) for e in self.history[:self.history_limit]]
        self.controls = [{"action": c.get("action"), "role": c.get("role"),
                          "confidence": c.get("confidence"), "source": short(c.get("source"), 100)}
                         for c in self.controls[:32]]

    def messages(self):
        sections = [("Current world state", self.world_state), ("Active goal", self.goal),
                    ("Learned controls for this game", self.controls),
                    ("Ineffective actions in this unchanged state", self.blocked_actions),
                    ("Relevant memories", self.memories), ("Recent events", self.events),
                    ("Historical observations (past evidence; current screen takes priority)", self.history),
                    ("Last action and observed effect", self.last_transition),
                    ("Current observation", observation_state(self.observation)),
                    ("Current task", self.task)]
        text = "\n\n".join(f"{name}:\n{json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value}"
                           for name, value in sections if value)
        urls = ([self.image_url] if self.image_url else []) + self.image_urls
        content = ([{"type": "text", "text": text}] +
                   [{"type": "image_url", "image_url": {"url": url}} for url in urls]
                   if urls else text)
        return [{"role": "system", "content": self.system}, {"role": "user", "content": content}]

    def fit(self, payload, count_tokens, soft_limit, hard_limit):
        """Count actual formatted requests; remove optional material in priority order."""
        while True:
            payload["messages"] = self.messages()
            count = count_tokens(payload)
            if count <= soft_limit and count <= hard_limit:
                return count
            if self.events:
                self.events.pop(0)
            elif self.history:
                self.history.pop()
            elif self.memories:
                self.memories.pop()
            elif self.goal:
                self.goal = None
            elif self.world_state:
                self.world_state = None
            elif count <= hard_limit:
                return count
            else:
                raise ValueError(f"Required context needs {count} tokens; hard input limit is {hard_limit}")
