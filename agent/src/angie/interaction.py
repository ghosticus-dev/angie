"""Small, bounded comparisons of visible interface states and input outcomes."""
import re


CONTEXTS = {"overworld", "dialogue", "battle", "menu", "confirmation", "inventory",
            "grid", "tabs", "text_entry", "other", "unknown"}
STATES = {"overworld", "npc_dialogue", "tutorial_text", "help_topic_list", "help_article",
          "confirmation_prompt", "menu_dialogue", "name_entry", "choice_list",
          "scrolling_explanation", "battle", "menu", "inventory", "grid", "tabs",
          "other", "unknown"}
MENU_CONTEXTS = {"menu", "confirmation", "inventory", "grid", "tabs", "text_entry"}


def decision_conflict(decision):
    """Reject explicit current commands that disagree with the structured button.

    Descriptions such as 'RIGHT moves forward' and historical inputs are not
    commands. Never rewrite an action by interpreting the model's prose.
    """
    # Single-letter labels need explicit uppercase: case-insensitive A would
    # mistake the article in "I'll choose a unique name" for a button command.
    buttons = "UP|DOWN|LEFT|RIGHT|START|SELECT|WAIT|(?-i:A|B|L|R)"
    patterns = (
        r"\b(?:I(?:'ll| will| should| must| need to)|let me)\s+(?:press|choose|use)\s+(?:the\s+)?(" + buttons + r")\b",
        r"(?:^|[.!?]\s+)(?:press|choose)\s+(?:the\s+)?(" + buttons + r")\b",
        r"\b(?:I should|I will|I need to)\s+confirm\b[^.!?]{0,60}\bwith\s+(" + buttons + r")\b",
    )
    for field in ("reasoning", "commentary", "purpose"):
        text = str(decision.get(field) or "")
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.I):
                # Conditional or subsequent inputs are plans, not the command
                # for this turn (e.g. 'Once A is selected, I will press A').
                sentence_start = max(text.rfind(mark, 0, match.start()) for mark in ".!?") + 1
                sentence_end = re.search(r"[.!?]", text[match.end():])
                end = match.end() + sentence_end.start() if sentence_end else len(text)
                if (re.search(r"\b(?:if|once|when|after|until|then|next|later)\b",
                              text[sentence_start:match.start()], re.I)
                        or re.search(r"\b(?:after|once|when|if|until|later)\b",
                                     text[match.end():end], re.I)):
                    continue
                intended = match.group(1).upper()
                if intended != decision.get("action"):
                    return f"{field} explicitly commands {intended}, but action is {decision.get('action')}"
    return None


def name_entry_dialogue(observation):
    """A dialogue about entering text is not yet a visible text-entry interface."""
    if not isinstance(observation, dict) or observation.get("screen_type") != "dialogue":
        return False
    if observation.get("text_entry_visible") is True:
        return False
    if (observation.get("state_context") != "name_entry"
            and observation.get("interface_context") != "text_entry"):
        return False
    if observation.get("selection_status") in {"moved_unknown", "uncertain"}:
        return False
    if (observation.get("text_entry_visible") is False
            and observation.get("visible_options") == observation.get("visible_text")):
        return True
    # Use structured visible evidence, not the wording of a game's naming prompt.
    # A real keyboard can still have missing option OCR on a menu/other screen.
    def present(key):
        return str(observation.get(key) or "").strip().casefold() not in {
            "", "unknown", "none", "n/a", "null", "nil"}
    return present("visible_text") and not any(present(key) for key in
            ("visible_options", "current_selection", "entered_text"))


def interface_context(observation):
    if not isinstance(observation, dict):
        return "unknown"
    if (observation.get("text_entry_visible") is False
            and observation.get("interface_context") == "confirmation"):
        return "confirmation"
    if name_entry_dialogue(observation):
        return "dialogue"
    # Reading pages can be mislabeled as text entry. Resolve only when the
    # specific state and visible fields agree that no editable UI is present.
    if (observation.get("state_context") in {
            "tutorial_text", "scrolling_explanation", "help_article", "npc_dialogue"}
            and observation.get("text_entry_visible") is False
            and observation.get("visible_text")
            and not any(observation.get(key) for key in
                        ("visible_options", "current_selection", "entered_text"))
            and observation.get("selection_status") not in {"moved_unknown", "uncertain"}):
        return "dialogue"
    if observation.get("state_context") == "name_entry":
        return "text_entry"
    value = observation.get("interface_context") or observation.get("screen_type") or "unknown"
    return value if value in CONTEXTS else "unknown"


def state_context(observation):
    """Use the structured UI label, then conservative structured-field fallbacks."""
    if not isinstance(observation, dict):
        return "unknown"
    if (observation.get("text_entry_visible") is False
            and observation.get("interface_context") == "confirmation"):
        return "confirmation_prompt"
    if name_entry_dialogue(observation):
        return "npc_dialogue"
    specific = observation.get("state_context")
    if specific in STATES and specific != "unknown":
        return specific
    broad = interface_context(observation)
    if broad == "text_entry":
        return "name_entry"
    if broad == "confirmation":
        return "confirmation_prompt"
    if broad == "dialogue":
        if observation.get("visible_options") and observation.get("current_selection"):
            return "choice_list"
        return "unknown"
    return broad



DIRECTIONS = {"UP", "DOWN", "LEFT", "RIGHT"}
SELECTABLE = {"menu", "battle", "confirmation", "inventory", "grid", "tabs", "text_entry"}


def selection_sensitive(observation, decision):
    return decision.get("action") in DIRECTIONS and (
        interface_context(observation) in SELECTABLE
        or state_context(observation) in {"choice_list", "help_topic_list", "menu_dialogue"}
        or bool(observation.get("current_selection") and observation.get("visible_options")))


def screen_signature(observation):
    if not isinstance(observation, dict):
        return None
    state = state_context(observation)
    if state == "unknown":
        state = interface_context(observation)
    if state == "unknown":
        return None
    keys = ("visible_options", "current_selection", "selection_status", "visible_text", "entered_text")
    if state == "overworld":
        keys += ("player", "player_facing", "north", "south", "east", "west", "landmarks_paths_exits")
    return (state, *(" ".join(str(observation.get(key, "")).casefold().split()) for key in keys))


def action_effect(before, after, decision, visual_difference=None, visual_threshold=0.003):
    """Report only differences supported by structured visual observations."""
    before = before if isinstance(before, dict) else {}
    after = after if isinstance(after, dict) else {}
    decision = decision if isinstance(decision, dict) else {}
    context = interface_context(before)
    action = decision.get("action", "")
    purpose = decision.get("purpose", "").casefold()
    content_keys = ("current_selection", "selection_status", "entered_text", "visible_text",
                    "visible_options", "player", "player_facing", "north", "south", "east", "west",
                    "interactables", "landmarks_paths_exits", "page_indicator")
    content_changed = any(before.get(key, "") != after.get(key, "") for key in content_keys)
    reclassified = (state_context(before) != state_context(after)
                    or interface_context(before) != interface_context(after))
    visually_static = visual_difference is not None and visual_difference <= visual_threshold
    selected_before, selected_after = before.get("current_selection"), after.get("current_selection")
    text_before, text_after = before.get("entered_text"), after.get("entered_text")
    tracking = after.get("selection_tracking") or {}
    facing_before, facing_after = before.get("player_facing"), after.get("player_facing")
    # A small local sprite turn can fall below the whole-frame stability threshold.
    # Require readable orientations and some actual pixel change when available;
    # identical images must not turn conflicting model descriptions into progress.
    player_turned = (context == "overworld" and interface_context(after) == "overworld"
                     and action in DIRECTIONS and facing_before in DIRECTIONS
                     and facing_after in DIRECTIONS and facing_before != facing_after
                     and (visual_difference is None or visual_difference > 0))
    if tracking.get("status") == "moved_unknown":
        effect = "selection_moved_unknown"
    elif tracking.get("status") == "changed":
        effect = "selection_changed"
    elif tracking.get("status") == "uncertain":
        effect = "selection_uncertain"
    elif player_turned:
        effect = "player_turned"
    elif visually_static or (reclassified and not content_changed and visual_difference is None):
        effect = "observation_reclassified" if reclassified or content_changed else "no_meaningful_change"
    elif context == "text_entry" and text_before != text_after and text_before is not None and text_after is not None:
        effect = "inserted_character" if text_after.startswith(text_before) and len(text_after) > len(text_before) else "entered_text_changed"
    elif not tracking and selected_before and selected_after and selected_before != selected_after:
        effect = "selection_changed"
    elif not tracking and before.get("selection_status") and after.get("selection_status") and before.get("selection_status") != after.get("selection_status"):
        effect = "selection_changed"
    elif state_context(before) != "unknown" and state_context(after) != "unknown" and state_context(after) != state_context(before):
        effect = "state_changed"
    elif context == "dialogue" and before.get("visible_text") != after.get("visible_text"):
        effect = "dialogue_advanced"
    elif interface_context(after) != context:
        effect = "interface_changed"
    elif before.get("visible_text") != after.get("visible_text"):
        effect = "visible_text_changed"
    elif context != "overworld" and screen_signature(before) and screen_signature(before) == screen_signature(after):
        effect = "no_meaningful_change"
    elif before.get("summary") != after.get("summary"):
        effect = "scene_changed"
    else:
        effect = "no_meaningful_change"
    wants_finish = bool(re.search(r"\b(finish|complete|confirm|advance|submit|done|enter|accept)\b", purpose))
    wants_move = bool(re.search(r"\b(move|navigate|highlight|cursor|selection|select next|select previous)\b", purpose))
    wants_type = bool(re.search(r"\b(type|insert|write|add|letter|character)\b", purpose))
    if effect in {"no_meaningful_change", "observation_reclassified", "selection_uncertain"}:
        progress = False
    elif effect in {"inserted_character", "entered_text_changed"} and wants_finish and not wants_type:
        progress = False
    elif effect in {"selection_changed", "selection_moved_unknown"} and wants_finish and not wants_move:
        progress = False
    else:
        progress = True
    return {"interface_context": context, "action": action, "observed_effect": effect,
            "progress": progress, "intention": decision.get("purpose", "")[:160]}


def causal_turn(turn):
    """Explicit timing failures fail closed; historical unmarked events stay compatible."""
    outcome = turn.get("outcome") or turn.get("result") or {}
    outcome = outcome if isinstance(outcome, dict) else {}
    return (turn.get("causal_evidence_eligible", True) is True
            and turn.get("input_sent") is not False
            and not ("executed_action" in turn and not turn["executed_action"])
            and turn.get("input_fresh", True) is True
            and turn.get("result_stable", True) is True
            and not turn.get("stale_decision", False)
            and turn.get("observed_effect") not in {"observation_reclassified", "selection_moved_unknown", "selection_uncertain"}
            and outcome.get("selection_status") not in {"moved_unknown", "uncertain"}
            and (outcome.get("selection_tracking") or {}).get("previous_label_matches", True))


def likely_loop(observation, decision, recent):
    """Two recent equivalent failures make a third identical experiment unsafe."""
    context = interface_context(observation)
    if context not in MENU_CONTEXTS and context != "dialogue":
        return False
    action = decision.get("action")
    purpose = decision.get("purpose", "").casefold()
    # Compare broad objective words, so slight wording changes do not evade the guard.
    objective = {word for word in re.findall(r"[a-z]+", purpose)
                 if word in {"finish", "complete", "confirm", "advance", "submit", "done", "enter",
                             "move", "navigate", "highlight", "select", "type", "insert", "back", "open"}}
    if len(recent) >= 4:
        cycle = recent[-4:]
        def state(value):
            return tuple(str(value.get(key, "")) for key in
                         ("interface_context", "screen_type", "summary", "visible_text", "current_selection", "entered_text"))
        starts = [state(event.get("observation") or {}) for event in cycle]
        ends = [state(event.get("outcome") or event.get("result") or {}) for event in cycle]
        actions = [(event.get("executed_action") or event.get("decision") or {}).get("action") for event in cycle]
        if (starts[0] == starts[2] == ends[1] == ends[3] == state(observation)
                and starts[1] == starts[3] == ends[0] == ends[2]
                and starts[0] != starts[1] and actions[0] == actions[2] == action
                and actions[1] == actions[3]):
            prior = (cycle[2].get("executed_action") or cycle[2].get("decision") or {}).get("purpose", "").casefold()
            if not objective or objective & set(re.findall(r"[a-z]+", prior)):
                return True
    failures = 0
    for event in reversed(recent[-5:]):
        previous = event.get("observation") or {}
        attempted = event.get("executed_action") or event.get("decision") or {}
        if interface_context(previous) != context or attempted.get("action") != action:
            break
        prior_purpose = attempted.get("purpose", "").casefold()
        prior_objective = {word for word in re.findall(r"[a-z]+", prior_purpose) if word in objective}
        if (objective and not prior_objective) or (not objective and prior_purpose != purpose):
            break
        if event.get("progress") is not False:
            break
        if event.get("observed_effect") == "no_meaningful_change":
            if any(previous.get(key) != observation.get(key) for key in
                   ("summary", "visible_text", "current_selection", "entered_text")):
                break
        failures += 1
        if failures >= 2:
            return True
    return False
