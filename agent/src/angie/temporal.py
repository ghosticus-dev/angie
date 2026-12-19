"""Bounded local visual settling; captures are copied before the bridge overwrites them."""
from dataclasses import dataclass
from pathlib import Path
import time

from PIL import Image, ImageChops, ImageStat
from .navigation import current_prompt, transient_screen
from .interaction import MENU_CONTEXTS, selection_sensitive, interface_context


def pixels(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((120, 80))


def image_difference(first, second, mask=None):
    """Normalized mean difference plus changed-pixel coverage, sensitive to UI text."""
    delta = ImageChops.difference(first, second)
    mean = sum(ImageStat.Stat(delta, mask).mean) / (3 * 255)
    channel_max = ImageChops.lighter(ImageChops.lighter(*delta.split()[:2]), delta.split()[2])
    histogram = channel_max.histogram(mask=mask)
    changed = sum(histogram[21:]) / max(1, sum(histogram))
    return max(mean, changed * 0.1)


def detail_difference(first, second):
    """Native pixels flag local UI changes; they never establish cursor semantics."""
    if first.size != second.size:
        return {"identical": False, "localized": False, "changed_fraction": 1.0}
    delta = ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
    identical = delta.getbbox() is None
    r, g, b = delta.split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > 20 else 0)
    fraction = mask.histogram()[255] / (mask.width * mask.height)
    # Occupied tiles avoid treating scattered animation as a local highlight.
    occupied = total = 0
    for y in range(0, mask.height, 16):
        for x in range(0, mask.width, 16):
            total += 1
            occupied += mask.crop((x, y, min(x + 16, mask.width), min(y + 16, mask.height))).getbbox() is not None
    return {"identical": identical, "localized": 0 < fraction <= .08 and occupied / total <= .25,
            "changed_fraction": round(fraction, 6), "occupied_fraction": round(occupied / total, 6)}


def blank_image(image):
    # Uniform or nearly uniform captures have insufficient visual evidence.
    return max(ImageStat.Stat(image).stddev) < 3


@dataclass
class Capture:
    path: Path
    image: Image.Image
    frame: int
    monotonic_at: float
    diagnostics: dict
    animation_mask: Image.Image | None = None
    native_image: Image.Image | None = None
    native_animation_mask: Image.Image | None = None
    native_animation_low: Image.Image | None = None
    native_animation_high: Image.Image | None = None


def capture(emulator):
    path = emulator.capture()
    with Image.open(path) as image:
        native = image.convert("RGB")
    return Capture(path, native.resize((120, 80)), emulator.status(), time.monotonic(), {},
                   native_image=native)


def freshness(emulator, original, cfg, observation=None, decision=None):
    current = capture(emulator)
    difference = image_difference(original.image, current.image)
    anchor_difference = None
    animation_tolerated = False
    # Only sampled idle animation may vary in a stable selectable interface.
    # Unsampled pixels and colors still invalidate the decision.
    observation, decision = observation or {}, decision or {}
    selectable = interface_context(observation) in MENU_CONTEXTS
    selection_stale = ((selection_sensitive(observation, decision)
                        or (selectable and decision.get("action") not in {None, "WAIT"}))
                       and original.native_image is not None and current.native_image is not None
                       and detail_difference(original.native_image, current.native_image)["localized"])
    selection_animation_tolerated = False
    if (original.diagnostics.get("stable") and selectable
            and not transient_screen(observation)
            and original.native_animation_mask is not None
            and original.native_animation_low is not None
            and original.native_animation_high is not None
            and original.native_image.size == current.native_image.size):
        delta = ImageChops.difference(original.native_image, current.native_image)
        r, g, b = delta.split()
        changed = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > 20 else 0)
        # Only pixels already observed changing WITHOUT controller input may
        # animate. A moved key outline or new text outside that mask stays stale.
        outside = ImageChops.subtract(changed, original.native_animation_mask)
        # A spatial mask alone could hide new text or a cursor change in an
        # animated region. Require each channel to stay in its sampled range.
        excess = ImageChops.lighter(
            ImageChops.subtract(original.native_animation_low, current.native_image),
            ImageChops.subtract(current.native_image, original.native_animation_high))
        r, g, b = excess.split()
        unexpected = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > 20 else 0)
        selection_animation_tolerated = (changed.getbbox() is not None
                                        and outside.getbbox() is None and unexpected.getbbox() is None)
        if selection_animation_tolerated:
            selection_stale = False
            animation_tolerated = True
    title_prompt = (current_prompt(observation) == "START" and decision.get("action") == "START"
                    and observation.get("screen_type") == "other"
                    and not observation.get("visible_options") and not observation.get("current_selection")
                    and not transient_screen(observation))
    if difference > cfg.stale_image_threshold and title_prompt and original.animation_mask is not None and not blank_image(current.image):
        anchor_difference = image_difference(original.image, current.image, ImageChops.invert(original.animation_mask))
        animation_tolerated = anchor_difference <= cfg.image_stability_threshold
    return current, {"observation_frame": original.frame, "decision_completed_frame": current.frame,
                     "frames_elapsed_during_inference": current.frame - original.frame,
                     "inference_elapsed_seconds": round(current.monotonic_at - original.monotonic_at, 4),
                     "pre_action_difference": round(difference, 6),
                     "pre_action_anchor_difference": round(anchor_difference, 6) if anchor_difference is not None else None,
                     "animation_tolerated": animation_tolerated,
                     "animation_fraction": original.diagnostics.get("animation_fraction", 0),
                     "selection_stale": bool(selection_stale),
                     "selection_animation_tolerated": selection_animation_tolerated,
                     "input_fresh": (difference <= cfg.stale_image_threshold or animation_tolerated) and not selection_stale}


def ineffective_actions(original, recent, cfg, data_root):
    """Local loop safety is separate from learning causal controller rules.

    Stable identical pixels count even when OCR or taxonomy is reclassified.
    Never count unexecuted inputs, stale decisions, or unstable captures.
    """
    counts = {}
    for event in reversed(recent):
        result = event.get("result_capture")
        if not result:
            break
        try:
            path = (data_root / result).resolve()
            if not path.is_relative_to(data_root.resolve()):
                break
            with Image.open(path) as image:
                native = image.convert("RGB")
            if (original.native_image is not None
                    and detail_difference(original.native_image, native)["localized"]):
                break
            if image_difference(original.image, native.resize((120, 80))) > cfg.image_stability_threshold:
                break
        except (OSError, ValueError):
            break
        if event.get("observed_effect") in {"selection_changed", "selection_moved_unknown", "selection_uncertain"}:
            break
        if (event.get("input_fresh") is True and event.get("result_stable") is True
                and event.get("input_stabilization", {}).get("stable") is True
                and not event.get("stale_decision")
                and event.get("visual_difference", 1) <= cfg.image_stability_threshold):
            action = (event.get("executed_action") or {}).get("action")
            if action:
                counts[action] = counts.get(action, 0) + 1
    return {action: count for action, count in counts.items() if count >= 2}


def returning_actions(original, observation, recent, cfg, data_root):
    """Block repeated overworld excursions that return to the same visual anchor.

    Two completed returns are evidence of a local navigation loop even when
    the observer calls each dialogue page progress. Never block reading or
    keyboard actions on the strength of revisiting a screen.
    """
    if observation.get("screen_type") != "overworld" or not original.diagnostics.get("stable"):
        return {}
    root = data_root.resolve()
    frames = {}

    def matches(reference):
        if not reference:
            return None
        if reference not in frames:
            try:
                path = (root / reference).resolve()
                if not path.is_relative_to(root):
                    return None
                frames[reference] = pixels(path)
            except (OSError, ValueError):
                return None
        return image_difference(original.image, frames[reference]) <= cfg.image_stability_threshold

    def eligible(event):
        # WAIT deliberately allows text to change during inference. It sends
        # no button, so the runtime's explicit freshness bypass is valid here.
        fresh = (event.get("input_fresh") is True or
                 ((event.get("executed_action") or {}).get("action") == "WAIT"
                  and event.get("wait_freshness_bypassed") is True))
        return (event.get("executed_action") and not event.get("error")
                and event.get("input_sent") is not False
                and fresh and event.get("result_stable") is True
                and event.get("input_stabilization", {}).get("stable") is True
                and not event.get("stale_decision"))

    # A gap or failed turn cannot prove a closed excursion across it.
    window = []
    for event in reversed(recent):
        if not eligible(event) or matches(event.get("capture")) is None or matches(event.get("result_capture")) is None:
            break
        window.append(event)
    window.reverse()
    counts = {}
    for index, event in enumerate(window):
        action = event["executed_action"].get("action")
        if (action in {None, "WAIT"} or event.get("observation", {}).get("screen_type") != "overworld"
                or not matches(event.get("capture")) or matches(event.get("result_capture"))):
            continue
        # Stop at the first return: count the initiating action once per trip.
        if any(matches(later.get("result_capture")) for later in window[index + 1:]):
            counts[action] = counts.get(action, 0) + 1
    return {action: count for action, count in counts.items() if count >= 2}


def stabilize(emulator, cfg, *, bootstrap=False, cancelled=lambda: False, sample_animation=False):
    minimum = cfg.bootstrap_min_frames if bootstrap else cfg.settle_min_frames
    maximum = cfg.bootstrap_max_frames if bootstrap else cfg.settle_max_frames
    if sample_animation:
        # Sample count alone can stop within one blink phase. Reserve a bounded
        # span of game frames after the first capture, plus settling headroom.
        maximum = max(maximum, minimum + cfg.animation_min_frames
                      + cfg.settle_sample_frames * (cfg.settle_stable_samples + 1))
    started = time.monotonic()
    start_frame = emulator.status()
    emulator.wait_frames(minimum, cancelled)
    waited, streak, samples = minimum, 0, 1
    previous = capture(emulator)
    animation_start_frame = previous.frame
    animation_wait_start = waited
    low = high = previous.image
    native_low = native_high = previous.native_image
    scores = []
    stable = False
    while max(waited, previous.frame - start_frame) < maximum and time.monotonic() - started < cfg.settle_max_seconds:
        count = min(cfg.settle_sample_frames, maximum - max(waited, previous.frame - start_frame))
        emulator.wait_frames(count, cancelled)
        waited += count
        current = capture(emulator)
        low = ImageChops.darker(low, current.image)
        high = ImageChops.lighter(high, current.image)
        if native_low.size == current.native_image.size:
            native_low = ImageChops.darker(native_low, current.native_image)
            native_high = ImageChops.lighter(native_high, current.native_image)
        difference = image_difference(previous.image, current.image)
        scores.append(round(difference, 6))
        samples += 1
        streak = streak + 1 if difference <= cfg.image_stability_threshold and not blank_image(current.image) else 0
        previous = current
        animation_span = max(current.frame - animation_start_frame, waited - animation_wait_start)
        if streak >= cfg.settle_stable_samples and (not sample_animation or (
                samples >= cfg.animation_min_samples and animation_span >= cfg.animation_min_frames)):
            stable = True
            break
    delta = ImageChops.difference(low, high)
    red, green, blue = delta.split()
    mask = ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lambda value: 255 if value > 20 else 0)
    fraction = sum(mask.histogram()[1:]) / (mask.width * mask.height)
    if samples >= cfg.animation_min_samples and 0 < fraction <= cfg.animation_max_fraction and not blank_image(previous.image):
        previous.animation_mask = mask
    native_delta = ImageChops.difference(native_low, native_high)
    red, green, blue = native_delta.split()
    native_mask = ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lambda value: 255 if value > 20 else 0)
    native_fraction = native_mask.histogram()[255] / (native_mask.width * native_mask.height)
    if stable and samples >= cfg.animation_min_samples and 0 < native_fraction <= .08:
        previous.native_animation_mask = native_mask
        previous.native_animation_low = native_low
        previous.native_animation_high = native_high
    previous.diagnostics = {"stable": stable, "timeout": not stable, "samples": samples,
                            "animation_fraction": round(fraction, 6),
                            "animation_candidate": previous.animation_mask is not None,
                            "native_animation_fraction": round(native_fraction, 6),
                            "frames_waited": waited, "elapsed_frames": previous.frame - start_frame,
                            "capture_frame": previous.frame, "difference_scores": scores,
                            "animation_sample_frames": max(previous.frame - animation_start_frame,
                                                           waited - animation_wait_start),
                            "stability_score": scores[-1] if scores else None,
                            "blank": blank_image(previous.image),
                            "elapsed_seconds": round(time.monotonic() - started, 4)}
    return previous
