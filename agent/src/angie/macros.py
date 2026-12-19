"""Bounded input plans, consumed one observed and validated press at a time."""
from .emulator import BUTTONS
from .interaction import interface_context, state_context


def validate_sequence(decision, limit=5):
    sequence = decision.get("sequence", [])
    if (not isinstance(sequence, list) or len(sequence) > limit
            or any(not isinstance(button, str) or button not in BUTTONS for button in sequence)):
        raise ValueError(f"Sequence must contain at most {limit} controller buttons")
    if sequence and sequence[0] != decision.get("action"):
        raise ValueError("Sequence must begin with action")
    return sequence


class InputPlan:
    def __init__(self, limit=5):
        self.limit = limit
        self.clear()

    def clear(self):
        self.buttons = []
        self.index = 0
        self.frames = 0

    @property
    def pending(self):
        return self.index < len(self.buttons)

    def start(self, decision):
        self.buttons = list(validate_sequence(decision, self.limit))
        self.frames = decision["frames"]
        self.index = 0

    def metadata(self):
        return {"sequence": list(self.buttons), "press_index": self.index + 1,
                "press_count": len(self.buttons)} if self.buttons else None

    def proposal(self):
        if not self.pending:
            raise ValueError("No pending sequence press")
        return {"action": self.buttons[self.index], "frames": self.frames,
                "purpose": f"Continue planned navigation with {self.buttons[self.index]}",
                "reasoning": "Continue the sequence after the preceding press was observed to make progress.",
                "commentary": "", "confidence": 0.5}

    def advance(self, before, after, proposed, executed, *, progress, stable):
        """An unexpected or uncertain result invalidates the rest of the plan."""
        if not self.pending:
            return
        if (proposed["action"] != executed["action"] or not progress or not stable
                or interface_context(before) != interface_context(after)
                or state_context(before) != state_context(after)
                or after.get("selection_status") in {"moved_unknown", "uncertain"}
                or (after.get("selection_tracking") or {}).get("label_conflict")):
            self.clear()
            return
        self.index += 1
        if not self.pending:
            self.clear()
