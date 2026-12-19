"""One-shot follow-up for the naming keyboard's START -> A submission."""
from .interaction import interface_context


class NameConfirmation:
    def __init__(self):
        self.clear()

    def clear(self):
        self.entered_text = None

    def observe(self, before, after, executed, *, fresh, stable):
        self.clear()
        text = before.get("entered_text")
        if (fresh and stable and executed.get("action") == "START"
                and before.get("text_entry_visible") is True
                and after.get("text_entry_visible") is True
                and interface_context(before) == interface_context(after) == "text_entry"
                and isinstance(text, str) and text.strip()
                and after.get("entered_text") == text):
            self.entered_text = text

    def proposal(self, observation, *, stable):
        text = self.entered_text
        if (text is None or not stable
                or observation.get("text_entry_visible") is not True
                or interface_context(observation) != "text_entry"
                or observation.get("entered_text") != text):
            self.clear()
            return None
        # A proposal can be discarded before input. Consume this one-shot only
        # when observe() receives an executed action, or its context is invalid.
        return {"action": "A", "frames": 2,
                "purpose": "Confirm the entered name after START",
                "reasoning": "START was sent and the same entered name remains on the naming keyboard. "
                             "Press A once to activate OK; its cursor can be visually misread.",
                "commentary": "", "confidence": 0.9}
