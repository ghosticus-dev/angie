"""Canonical schemas and structural parsing for all model JSON responses."""
from dataclasses import dataclass
import json
import re

from .emulator import BUTTONS
from .interaction import name_entry_dialogue, interface_context


class StructureError(ValueError):
    pass


OBS_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "screen_type": {"type": "string", "enum": ["overworld", "menu", "dialogue", "battle", "other"]},
        "interface_context": {"type": "string", "enum": ["overworld", "dialogue", "battle", "menu", "confirmation", "inventory", "grid", "tabs", "text_entry", "other", "unknown"]},
        "state_context": {"type": "string", "enum": ["overworld", "npc_dialogue", "tutorial_text", "help_topic_list", "help_article", "confirmation_prompt", "menu_dialogue", "name_entry", "choice_list", "scrolling_explanation", "battle", "menu", "inventory", "grid", "tabs", "other", "unknown"]},
        "visible_options": {"type": "string"}, "current_selection": {"type": "string"},
        "button_hints": {"type": "string"}, "entered_text": {"type": "string"},
        "summary": {"type": "string"}, "player": {"type": "string"},
        "player_facing": {"type": "string", "enum": ["UP", "DOWN", "LEFT", "RIGHT", "unknown"]},
        "north": {"type": "string"}, "south": {"type": "string"},
        "east": {"type": "string"}, "west": {"type": "string"},
        "landmarks_paths_exits": {"type": "string"},
        "interactables": {"type": "string"}, "visible_text": {"type": "string"},
        "selection_status": {"type": "string"}, "uncertainties": {"type": "string"},
        "screen_mode": {"type": "string"}, "explicit_current_prompt": {"type": "string"},
        "instructional_control_text": {"type": "string"}, "page_indicator": {"type": "string"},
        "is_modal": {"type": "boolean"},
        "text_entry_visible": {"type": "boolean"},
        "dialogue_text_status": {"type": "string", "enum": ["typing", "complete", "unknown"]},
        "continuation_marker_visible": {"type": "boolean"},
    },
    "required": ["screen_type", "interface_context", "state_context", "visible_options", "current_selection", "button_hints", "entered_text",
                 "summary", "player", "north", "south", "east", "west",
                 "landmarks_paths_exits", "interactables", "visible_text", "selection_status", "uncertainties", "text_entry_visible"],
}
# Bound free-form fields in the server grammar as well as in client validation.
# Source text gets more room than descriptions; never salvage a partial string.
OBS_STRING_LIMITS = {
    "visible_text": 2048, "visible_options": 1024, "instructional_control_text": 1024,
    "summary": 256, "uncertainties": 256, "button_hints": 256,
    "landmarks_paths_exits": 256, "interactables": 256,
    "player": 96, "north": 128, "south": 128, "east": 128, "west": 128,
    "current_selection": 64, "entered_text": 128, "selection_status": 32,
    "screen_mode": 64, "explicit_current_prompt": 128, "page_indicator": 64,
}
for field, limit in OBS_STRING_LIMITS.items():
    OBS_SCHEMA["properties"][field]["maxLength"] = limit

SELECTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "before_present": {"type": "boolean"},
        "after_present": {"type": "boolean"},
        "selection_changed": {"type": "boolean"},
        "previous_selected_label": {"type": "string"},
        "selected_label": {"type": "string"},
        "evidence": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["before_present", "after_present", "selection_changed",
                 "previous_selected_label", "selected_label", "evidence", "confidence"],
}

DECISION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"reasoning": {"type": "string", "maxLength": 768},
                   "purpose": {"type": "string", "maxLength": 256},
                   "action": {"type": "string", "enum": sorted(BUTTONS | {"WAIT"})},
                   "frames": {"type": "integer", "minimum": 1, "maximum": 12},
                   "sequence": {"type": "array", "maxItems": 5,
                                "items": {"type": "string", "enum": sorted(BUTTONS)}},
                   "commentary": {"type": "string", "maxLength": 512},
                   "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
    "required": ["action", "frames", "purpose", "commentary", "reasoning", "confidence"],
}
DECISION_RECALL_SCHEMA = {
    **DECISION_SCHEMA,
    'properties': {**DECISION_SCHEMA['properties'],
                   'recall_query': {'type': 'string', 'maxLength': 200},
                   'recall_event_id': {'type': 'integer', 'minimum': 0}},
    'required': [*DECISION_SCHEMA['required'], 'recall_query', 'recall_event_id'],
}

SPATIAL_FIELDS = {"player", "north", "south", "east", "west", "landmarks_paths_exits", "interactables"}
# Only non-overworld screens omit spatial descriptions. Navigable interiors
# retain exactly the canonical spatial requirements.
COMPACT_OBS_SCHEMA = {"anyOf": [OBS_SCHEMA, {
    **OBS_SCHEMA,
    "properties": {key: (dict(value, enum=["menu", "dialogue", "battle", "other"])
                         if key == "screen_type" else value)
                   for key, value in OBS_SCHEMA["properties"].items() if key not in SPATIAL_FIELDS},
    "required": [key for key in OBS_SCHEMA["required"] if key not in SPATIAL_FIELDS],
}]}
# Exclude non-overworld values from the full branch so the shorter shape is
# enforced rather than optional.
COMPACT_OBS_SCHEMA["anyOf"][0] = {**OBS_SCHEMA, "properties": {
    **OBS_SCHEMA["properties"], "screen_type": {"type": "string", "enum": ["overworld"]}}}

CONCISE_DECISION_SCHEMA = {**DECISION_RECALL_SCHEMA, "properties": {
    **DECISION_RECALL_SCHEMA["properties"],
    "reasoning": {"type": "string", "maxLength": 384},
    "purpose": {"type": "string", "maxLength": 160},
    "commentary": {"type": "string", "maxLength": 240},
    "confidence": {"type": "number", "enum": [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]}}}


def combined_schema(observation_schema):
    return {"type": "object", "additionalProperties": False,
            "properties": {"observation": observation_schema, "decision": CONCISE_DECISION_SCHEMA},
            "required": ["observation", "decision"]}


COMBINED_SCHEMA = combined_schema(OBS_SCHEMA)
COMPACT_COMBINED_SCHEMA = combined_schema(COMPACT_OBS_SCHEMA)
REFLECT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"world": {"type": "array", "items": {"type": "object", "additionalProperties": False,
        "properties": {"type": {"type": "string", "enum": ["world_state", "episodic", "semantic", "strategy"]},
                       "subject": {"type": "string"}, "statement": {"type": "string"},
                       "action": {"type": "string", "enum": sorted(BUTTONS | {"WAIT", ""})},
                       "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                       "evidence_event_ids": {"type": "array", "items": {"type": "integer"}}},
        "required": ["type", "subject", "statement", "action", "confidence", "evidence_event_ids"]}},
        "self": {"type": "array", "items": {"type": "object", "additionalProperties": False,
        "properties": {"category": {"type": "string"}, "statement": {"type": "string"},
                       "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                       "evidence_event_ids": {"type": "array", "items": {"type": "integer"}}},
        "required": ["category", "statement", "confidence", "evidence_event_ids"]}},
        "revisions": {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "properties": {"kind": {"type": "string", "enum": ["world", "self"]},
                           "id": {"type": "integer"}, "replacement": {"type": "string"},
                           "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                           "evidence_event_ids": {"type": "array", "items": {"type": "integer"}}},
            "required": ["kind", "id", "replacement", "confidence", "evidence_event_ids"]}},
        "episode": {"type": "string"}},
    "required": ["world", "self", "revisions", "episode"],
}


@dataclass(frozen=True)
class StructuredSpec:
    name: str
    schema: dict

    def parse(self, content: str) -> dict:
        try:
            value = json.loads(content)
        except json.JSONDecodeError as exc:
            raise StructureError(f"malformed JSON: {exc}") from exc
        _validate(value, self.schema, self.name)
        if self.name in {"combined", "combined_compact"}:
            value["observation"] = normalize_observation(value["observation"])
        return normalize_observation(value) if self.name in {"observation", "result_observation", "compact_observation", "compact_result_observation"} else value


EMPTY_FIELDS = {"visible_options", "current_selection", "button_hints", "entered_text",
                "selection_status", "explicit_current_prompt", "instructional_control_text",
                "page_indicator", "player", "north", "south", "east", "west",
                "interactables", "landmarks_paths_exits"}


def normalize_observation(value):
    """Normalize whole-field sentinels, preserving visible prose and punctuation."""
    normalized = {key: "" if key in EMPTY_FIELDS and isinstance(member, str)
            and member.strip().casefold() in {"", "none", "n/a", "null", "nil"}
            else member for key, member in value.items()}
    for key in SPATIAL_FIELDS:
        normalized.setdefault(key, "")
    options = normalized.get("visible_options", "")
    if options == normalized.get("current_selection") and any(
            word in options.casefold() for word in ("cursor", "highlight")):
        normalized["visible_options"] = ""
    if (normalized.get("text_entry_visible") is False
            and normalized.get("interface_context") == "confirmation"):
        normalized["state_context"] = "confirmation_prompt"
        normalized["entered_text"] = ""
    elif name_entry_dialogue(normalized):
        normalized["interface_context"] = "dialogue"
        normalized["state_context"] = "npc_dialogue"
        if normalized.get("visible_options") == normalized.get("visible_text"):
            normalized["visible_options"] = ""
            normalized["current_selection"] = ""
            normalized["selection_status"] = "unknown"
    elif normalized.get("state_context") == "name_entry":
        normalized["interface_context"] = "text_entry"
    elif interface_context(normalized) == "dialogue":
        normalized["interface_context"] = "dialogue"
    if normalized.get("interface_context") == "text_entry":
        # A constrained generation can finish after looping inside its option
        # string. Such output is not evidence of a keyboard layout.
        tokens = re.findall(r"\w+", str(normalized.get("visible_options") or ""))
        repeated = any(tokens[start:start + size] == tokens[start + size:start + 2 * size]
                       == tokens[start + 2 * size:start + 3 * size]
                       for size in range(2, 9) for start in range(len(tokens) - 3 * size + 1))
        if repeated:
            normalized["visible_options"] = ""
            normalized["uncertainties"] = "Keyboard option transcription repeated; option order and layout are unknown."
            if str(normalized.get("current_selection") or "").strip().casefold() in {"", "unknown"}:
                normalized["current_selection"] = ""
                normalized["selection_status"] = "uncertain"
    return normalized



def _validate(value, schema: dict, path: str) -> None:
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                _validate(value, branch, path)
                return
            except StructureError:
                pass
        raise StructureError(f"{path}: no screen-specific schema matched")
    kind = schema["type"]
    valid = {"object": lambda: isinstance(value, dict),
             "array": lambda: isinstance(value, list),
             "string": lambda: isinstance(value, str),
             "boolean": lambda: type(value) is bool,
             "integer": lambda: type(value) is int,
             "number": lambda: type(value) in (int, float)}[kind]()
    if not valid:
        raise StructureError(f"{path}: expected {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise StructureError(f"{path}: unsupported value {value!r}")
    if kind == "string" and "maxLength" in schema and len(value) > schema["maxLength"]:
        raise StructureError(f"{path}: exceeds maximum string length {schema['maxLength']}")
    if kind in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            raise StructureError(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise StructureError(f"{path}: above maximum")
    if kind == "object":
        missing = set(schema.get("required", ())) - value.keys()
        if missing:
            raise StructureError(f"{path}: missing {', '.join(sorted(missing))}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and value.keys() - properties.keys():
            raise StructureError(f"{path}: unexpected fields {', '.join(sorted(value.keys() - properties.keys()))}")
        for key, member in value.items():
            if key in properties:
                _validate(member, properties[key], f"{path}.{key}")
    elif kind == "array":
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise StructureError(f"{path}: exceeds maximum array length {schema['maxItems']}")
        for index, member in enumerate(value):
            _validate(member, schema["items"], f"{path}[{index}]")


SPECS = {name: StructuredSpec(name, schema) for name, schema in (
    ("observation", OBS_SCHEMA), ("result_observation", OBS_SCHEMA),
    ("selection_verification", SELECTION_SCHEMA), ("decision", DECISION_SCHEMA),
    ('decision_recall', DECISION_RECALL_SCHEMA), ("reflection", REFLECT_SCHEMA),
    ("compact_observation", COMPACT_OBS_SCHEMA), ("compact_result_observation", COMPACT_OBS_SCHEMA),
    ("combined", COMBINED_SCHEMA), ("combined_compact", COMPACT_COMBINED_SCHEMA))}
