"""Generic, bounded selection measurement after directional input."""
from .interaction import interface_context, state_context, selection_sensitive
from .model import ModelError
from .temporal import detail_difference



def track_selection(before, after, decision, first, second, before_path, after_path,
                    verify, *, stable=True):
    """One verification request at most; local differences warrant inspection, not inference.

    Empty strings preserve the existing observation schema's unknown-label convention.
    moved_unknown records known movement separately from label readability.
    """
    if not selection_sensitive(before, decision):
        return after, {}
    detail = detail_difference(first, second)
    diagnostics = {"detail": detail, "verification_requested": False}
    if detail["identical"]:
        return after, diagnostics
    if not detail["localized"] and interface_context(before) != interface_context(after):
        return after, diagnostics
    labels_differ = before.get("current_selection") != after.get("current_selection")
    if not detail["localized"] and not labels_differ:
        return after, diagnostics
    # A stable observer measurement agreeing with local movement needs no second VLM.
    old_label = str(before.get("current_selection") or "").strip()
    new_label = str(after.get("current_selection") or "").strip()
    trustworthy = (stable and detail["localized"] and old_label and new_label
                   and old_label.casefold() != new_label.casefold()
                   and interface_context(before) == interface_context(after)
                   and state_context(before) == state_context(after)
                   and before.get("visible_options") == after.get("visible_options")
                   and after.get("selection_status") in {"highlighted", "changed"}
                   and not after.get("uncertainties", "").strip()
                   and after.get("selection_confidence", 1) >= .8)
    if trustworthy:
        return {**after, "selection_status": "changed",
                "selection_tracking": {"status": "changed", "source": "result_observation",
                                       "previous_selected_label": old_label,
                                       "previous_label_matches": True}}, diagnostics
    # Broad animation is not local evidence of likely cursor movement.
    if not detail["localized"]:
        return {**after, "current_selection": "", "selection_status": "uncertain",
                "selection_tracking": {"status": "uncertain", "previous_label_matches": False}}, diagnostics
    after = dict(after)
    diagnostics["verification_requested"] = stable
    status = "uncertain"
    result = None
    if stable:
        try:
            result = verify(before_path, after_path)
            diagnostics["verification"] = result
        except ModelError as exc:
            if exc.kind == "emergency_shutdown":
                raise
            diagnostics["error"] = str(exc)
            diagnostics["failure_kind"] = exc.kind
        if result and result["confidence"] >= .8 and result["evidence"].strip():
            if result["before_present"] and result["after_present"] and result["selection_changed"]:
                label = result["selected_label"].strip()
                status = "changed" if label else "moved_unknown"
                after["current_selection"] = label
            elif result["after_present"] and not result["selection_changed"] and result["selected_label"].strip():
                status = "unchanged"
                after["current_selection"] = result["selected_label"].strip()
    if status == "uncertain":
        after["current_selection"] = ""
    if (status in {"changed", "unchanged"} and old_label and new_label
            and old_label.casefold() != new_label.casefold()
            and after["current_selection"].casefold() != new_label.casefold()):
        diagnostics["label_conflict"] = {"observer": new_label, "verifier": after["current_selection"]}
        status = "moved_unknown" if status == "changed" else "uncertain"
        after["current_selection"] = ""
    after["selection_status"] = status
    previous_label = result["previous_selected_label"].strip() if result else ""
    previous_matches = bool(previous_label and previous_label.casefold() ==
                            str(before.get("current_selection") or "").strip().casefold())
    after["selection_tracking"] = {"status": status, "confidence": result["confidence"] if result else 0,
                                   "previous_selected_label": previous_label,
                                   "previous_label_matches": previous_matches}
    return after, diagnostics
