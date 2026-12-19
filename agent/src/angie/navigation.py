"""Game-scoped control lessons and bounded navigation for static interfaces."""
import re

from .interaction import state_context, interface_context, decision_conflict


ROLE_WORDS = {"confirm": "confirm", "choose": "confirm", "select": "confirm",
              "interact": "interact", "talk": "interact", "scroll": "advance",
              "advance": "advance", "continue": "advance", "next": "advance",
              "cancel": "back", "back": "back", "exit": "back", "close": "back",
              "move": "movement", "navigate": "movement", "open": "invoke",
              "call": "invoke", "invoke": "invoke"}
STATIC_STATES = {"tutorial_text", "scrolling_explanation", "help_article", "npc_dialogue"}
HELP_STATES = {"help_article", "help_topic_list"}


def control_lessons(observation):
    """Extract only explicit controller descriptions, never screen coordinates."""
    text = "\n".join(str(observation.get(key) or "") for key in
                     ("instructional_control_text", "visible_text", "button_hints"))
    lessons = []
    lines = [line.strip() for line in re.split(r"[\n.!?]+", text) if line.strip()]
    expanded = list(lines)
    for index, line in enumerate(lines[:-1]):
        if re.fullmatch(r"(?:A|B|START|SELECT|L|R|D[- ]?PAD|CONTROL PAD)", line):
            expanded.append(line + " " + lines[index + 1])
    for line in expanded:
        line = line.strip()
        if not line:
            continue
        button_match = re.search(r"\b(?:[Pp]ress(?:ing)?|[Uu]se|[Uu]sing)?\s*(?:the\s+)?(A|B|START|SELECT|L|R|D[- ]?PAD|CONTROL PAD)\s*(?:or\s+(A|B|L|R))?\s*(?:[Bb]utton|[Bb]uttons)?\b", line)
        if not button_match:
            continue
        buttons = [button_match.group(1).upper(), button_match.group(2)]
        buttons = ["D-PAD" if b in {"D PAD", "CONTROL PAD"} else b for b in buttons if b]
        meaning = line[button_match.end():].casefold()
        if not meaning or not re.search(r"\b(?:is|are|to|for|can|will|used|means|lets|makes)\b", meaning):
            # Imperative instructions may put the meaning before the button.
            meaning = line.casefold()
        roles = {role for word, role in ROLE_WORDS.items() if re.search(r"\b" + word + r"\w*\b", meaning)}
        if "call me up" in line.casefold() or "call up" in line.casefold():
            roles.add("invoke")
        if not roles:
            continue
        for button in buttons:
            for actual in (("UP", "DOWN", "LEFT", "RIGHT") if button == "D-PAD" else (button,)):
                lessons.append((actual, " ".join(sorted(roles)), line[:240]))
    return list(dict.fromkeys(lessons))


def current_prompt(observation):
    """Recognize current prompts without requiring the observer's text line breaks."""
    def parse(value):
        value = " ".join(str(value or "").split())
        match = re.fullmatch(
            r"(?:please\s+)?press\s+(?:the\s+)?(START|SELECT|A|B)"
            r"(?:\s+button)?(?:\s+to\s+(?:continue|begin|start|proceed))?[.!]?", value, re.I)
        if not match:
            match = re.fullmatch(r"(A|B|START|SELECT)\s*:\s*(?:OK|BACK|CANCEL|CONTINUE|START)", value, re.I)
        return match.group(1).upper() if match else None

    explicit = parse(observation.get("explicit_current_prompt"))
    if explicit:
        return explicit
    prompts = {button for key in ("button_hints", "visible_text")
               for line in str(observation.get(key) or "").splitlines()
               if (button := parse(line))}
    # Embedded imperative text is safe only on a nonselectable title/splash.
    # Instructional prose elsewhere must not become a current command.
    if (observation.get("screen_type") == "other"
            and interface_context(observation) in {"other", "unknown"}
            and state_context(observation) in {"other", "unknown"}
            and not observation.get("visible_options") and not observation.get("current_selection")):
        text = " ".join(str(observation.get("visible_text") or "").split())
        prompts.update(match.group(1).upper() for match in re.finditer(
            r"\bpress\s+(?:the\s+)?(START|SELECT|A|B)\b", text, re.I))
    return next(iter(prompts)) if len(prompts) == 1 else None


def static_ui(observation):
    state = state_context(observation)
    if state in STATIC_STATES | HELP_STATES:
        return True
    if observation.get("is_modal") is True:
        return True
    if state in {"menu", "choice_list", "menu_dialogue"} and observation.get("visible_options"):
        return True
    if observation.get("screen_type") == "other" and observation.get("visible_text") and not observation.get("visible_options"):
        return True
    text = str(observation.get("visible_text") or "").casefold()
    return bool(re.search(r"\b(controls|tutorial|how to play|help)\b", text) and
                state != "overworld")


def timed_screen(observation):
    text = " ".join(str(observation.get(key) or "") for key in
                    ("summary", "visible_text", "uncertainties", "screen_mode")).casefold()
    return bool(re.search(r"\b(loading|animating|animation|transition|fading|fade|blank|incomplete|typing|partially rendered|scripted movement|timed|input lock)\b", text))


def transient_screen(observation):
    return dialogue_reading(observation) or timed_screen(observation) or (state_context(observation) in {"unknown", "other"}
        and not any(observation.get(key) for key in
                    ("visible_options", "interactables", "visible_text", "explicit_current_prompt")))


def dialogue_reading(observation):
    """Incomplete prose is not a selection; wait for visible reading readiness."""
    if not isinstance(observation, dict):
        return False
    if interface_context(observation) == "text_entry":
        return False
    dialogue = (observation.get("interface_context") == "dialogue" or observation.get("screen_type") == "dialogue"
                or state_context(observation) in STATIC_STATES | {"menu_dialogue"})
    if not dialogue or observation.get("continuation_marker_visible") is True:
        return False
    text = " ".join(str(observation.get("visible_text") or "").casefold().split())
    options = " ".join(str(observation.get("visible_options") or "").casefold().split())
    # A model sometimes copies the whole dialogue line into visible_options.
    if options and options != text and observation.get("dialogue_text_status") != "typing":
        return False
    status = observation.get("dialogue_text_status")
    return status == "typing" or (status != "complete" and observation.get("continuation_marker_visible") is False)


def role_action(controls, role, default):
    candidates = [(float(item.get("confidence", 0)), int(item.get("confirmations", 0)),
                   item["action"] == default, item["action"]) for item in controls
                  if role in str(item.get("role", "")).split()]
    return max(candidates)[-1] if candidates else default


def validate_navigation(observation, decision, controls, blocked, *, visual_transient=False,
                        wait_count=0, max_waits=3, name_confirmation=False):
    """Enforce evidence and static UI affordances after the model has proposed an action."""
    blocked = set(blocked)
    proposed = decision["action"]
    conflict = decision_conflict(decision)
    if conflict:
        raise ValueError(f"Contradictory controller proposal: {conflict}")
    if interface_context(observation) == "text_entry":
        # OCR may omit the keyboard options. Never turn an intended cursor move
        # into character insertion/deletion via the static-page fallback.
        directions = ("UP", "DOWN", "LEFT", "RIGHT")
        if proposed in directions and proposed not in blocked:
            return decision
        selected = str(observation.get("current_selection") or "").strip()
        entered = str(observation.get("entered_text") or "").strip()
        known_key = (selected.casefold() not in {"", "unknown", "none", "null"}
                     and observation.get("selection_status") in {"highlighted", "changed", "unchanged"}
                     and not (len(selected) > 1 and selected.rstrip("_ ").casefold() == entered.rstrip("_ ").casefold()))
        # START selects OK independently of the highlighted letter. The one-shot
        # host follow-up may activate it even when the observer misreads its cursor.
        submission = (observation.get("text_entry_visible") is True and bool(entered)
                      and not visual_transient and not transient_screen(observation)
                      and (proposed == "START" or (proposed == "A" and name_confirmation)))
        if proposed in {"A", "START"} and not known_key and not submission:
            raise ValueError("Keyboard selection is unreadable; reobserve before inserting or submitting text")
        if proposed not in blocked and proposed != "WAIT":
            return decision
        if proposed == "WAIT" and (visual_transient or transient_screen(observation)) and wait_count < max_waits:
            return decision
        if proposed in directions:
            for action in directions:
                if action not in blocked:
                    return {**decision, "action": action, "frames": 6,
                            "purpose": f"Test another keyboard direction after {proposed} had no effect", "confidence": .3}
        raise ValueError("Keyboard navigation needs fresh selection evidence; no automatic character input")
    if observation.get("selection_status") in {"moved_unknown", "uncertain"} and proposed in {"A", "START"}:
        raise ValueError("Selection label is unknown; reobserve before activating an option")
    if dialogue_reading(observation):
        if wait_count >= max_waits:
            raise ValueError("Dialogue text is still incomplete without a continuation marker; paused instead of mashing a button")
        return {**decision, "action": "WAIT", "frames": 12,
                "purpose": "Read the dialogue while text finishes; wait for its continuation marker",
                "commentary": "", "confidence": 0.9}
    static = static_ui(observation)
    if (visual_transient or transient_screen(observation)) and wait_count < max_waits and proposed == "WAIT":
        return decision
    if not (visual_transient or transient_screen(observation)) or wait_count >= max_waits:
        blocked.add("WAIT")
    prompt = current_prompt(observation)
    state = state_context(observation)
    options = str(observation.get("visible_options") or "").casefold()
    selected = str(observation.get("current_selection") or "").casefold()
    text = str(observation.get("visible_text") or "").casefold()
    # Actual choices permit cursor movement even inside help pages and modal
    # dialogue. Prose copied into visible_options is not a selection interface.
    selectable = bool(options and (selected or observation.get("selection_status") in {"moved_unknown", "uncertain"})
                      and options.strip() != text.strip())
    help_screen = state in HELP_STATES or str(observation.get("visible_text") or "").lstrip().casefold().startswith("help\n")
    modal = observation.get("is_modal") is True
    confirm = role_action(controls, "confirm", "A")
    if state in STATIC_STATES:
        confirm = role_action(controls, "advance", confirm)
    back = role_action(controls, "back", "B")
    candidates = []
    if prompt:
        candidates.append(prompt)
        if prompt not in blocked:
            if proposed == prompt:
                return decision
            return {**decision, "action": prompt, "frames": 2,
                    "purpose": f"Follow current prompt with {prompt}", "confidence": 0.9}
    if static:
        # Preserve deliberate D-pad navigation before help/modal fallbacks can
        # replace it with confirm or back. Failed confirmation can also recover
        # by moving the cursor instead of repeatedly closing the interface.
        if selectable:
            if proposed in {"UP", "DOWN", "LEFT", "RIGHT"} and proposed not in blocked:
                return decision
            if proposed in blocked and proposed != "WAIT":
                candidates.extend(("DOWN", "RIGHT", "UP", "LEFT"))
        if "exit" in options or "back" in options:
            if "exit" in selected or "back" in selected:
                candidates.append(role_action(controls, "confirm", "A"))
            elif help_screen:
                candidates.append(back)
        elif help_screen:
            candidates.extend((back, confirm))
        elif modal and not options:
            candidates.extend((back, confirm))
        elif state in STATIC_STATES or not options:
            candidates.extend((confirm, back))
        elif options:
            candidates.extend((role_action(controls, "confirm", "A"), back))
        # Learned roles rank fallbacks; they must not veto a deliberate A/B test.
        candidates.extend(("A", "B"))
        if selectable:
            candidates.extend(("DOWN", "RIGHT", "UP", "LEFT"))
    if proposed not in blocked and proposed in candidates:
        return decision
    if static and (help_screen or modal or not options or state in STATIC_STATES or prompt):
        for action in candidates:
            if action not in blocked:
                if proposed == action:
                    return decision
                return {**decision, "action": action, "frames": 2,
                        "purpose": f"Navigate current interface with {action}", "confidence": 0.7}
    if proposed not in blocked and (not static or proposed in candidates or
                                    (options and not help_screen and proposed != "WAIT")):
        return decision
    for action in candidates:
        if action not in blocked:
            return {**decision, "action": action, "frames": 2,
                    "purpose": f"Navigate current interface with {action}", "confidence": 0.7}
    if proposed not in blocked:
        return decision
    if not static:
        for action in ("UP", "RIGHT", "DOWN", "LEFT", "A", "B", "START", "SELECT", "L", "R"):
            if action not in blocked:
                return {**decision, "action": action, "frames": 2,
                        "purpose": f"Test a different input after {proposed} had no effect", "confidence": 0.3}
    # The state has exhausted evidence-backed navigation inputs. Stop instead of looping.
    raise ValueError(f"No supported unblocked action for unchanged {state} screen")
