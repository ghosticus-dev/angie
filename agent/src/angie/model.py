"""OpenAI-compatible local llama-server client; no cloud dependency."""
import base64
import json
import re
import time
import logging
import io
import subprocess
import sys
import uuid
from collections import Counter
from PIL import Image, ImageChops, ImageFilter, ImageDraw, UnidentifiedImageError
from pathlib import Path
from urllib import request, error
from .config import Config, PROMPT
from .safety import log_memory, gpu_diagnostics
from .emulator import BUTTONS
from .context import ContextBuilder, compact_event, compact_history, compact_memory
from .temporal import detail_difference
from .latency import call_diagnostics
from .interaction import decision_conflict
from .macros import validate_sequence
from .structured import (OBS_SCHEMA, SELECTION_SCHEMA, DECISION_SCHEMA, DECISION_RECALL_SCHEMA,
                         REFLECT_SCHEMA, SPECS, StructureError, COMPACT_OBS_SCHEMA,
                         COMBINED_SCHEMA, COMPACT_COMBINED_SCHEMA)

logger = logging.getLogger(__name__)

OBSERVATION_SYSTEM = (
    "You measure the visible game screen. Return one concise JSON observation matching the schema. "
    "Transcribe readable source text once, preserving its order and keyboard rows. "
    "Report only visible evidence; admit uncertainty. Do not plan actions, explain controller strategy, "
    "repeat text, or add cosmetic descriptions. Use empty strings for inapplicable fields.")


def contrast_glyph(image):
    """Expose bright glyph strokes separately from background and drop shadow."""
    r, g, b = image.convert("RGB").split()
    low = ImageChops.darker(ImageChops.darker(r, g), b)
    mask = low.point(lambda value: 0 if value > 180 else 255)
    if not mask.histogram()[0] or not mask.histogram()[255]:
        return None
    return mask.convert("RGB")


def visual_image_url(path, *, include_detail=True, simple=False):
    """Magnify small pixel screenshots without cropping or changing their content."""
    raw = path.read_bytes()
    try:
        with Image.open(io.BytesIO(raw)) as frame:
            native = frame.convert("RGB")
            longest = max(frame.size)
            target = 480 if simple else 768
            scale = min(4, (target + longest - 1) // longest)
            if scale > 1:
                frame = native.resize((frame.width * scale, frame.height * scale), Image.Resampling.NEAREST)
                detail, found = highlight_crop(native) if include_detail else (None, False)
                if found:
                    factor = min(16, 256 / max(detail.size))
                    detail = detail.resize((round(detail.width * factor), round(detail.height * factor)), Image.Resampling.NEAREST)
                    panel = Image.new("RGB", (max(frame.width, 2 * detail.width + 12), frame.height + 24 + detail.height), "white")
                    panel.paste(frame, (0, 0))
                    ImageDraw.Draw(panel).text((4, frame.height + 4), "OUTLINE INTERIOR DETAIL", fill="black")
                    panel.paste(detail, (0, frame.height + 24))
                    contrast = contrast_glyph(detail)
                    if contrast is not None:
                        x = detail.width + 12
                        ImageDraw.Draw(panel).text((x, frame.height + 4), "CONTRAST OF SAME GLYPH", fill="black")
                        panel.paste(contrast, (x, frame.height + 24))
                    frame = panel
                buffer = io.BytesIO(); frame.save(buffer, format="PNG")
                raw = buffer.getvalue()
    except UnidentifiedImageError:
        pass  # Let the backend report malformed image content, as before.
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def highlight_crop(zoom, *, strip_border=True):
    """Isolate a compact outline, including its white blink phase."""
    r, g, b = zoom.split()
    high = ImageChops.lighter(ImageChops.lighter(r, g), b)
    low = ImageChops.darker(ImageChops.darker(r, g), b)
    chroma = ImageChops.subtract(high, low).point(lambda v: 255 if v > 80 else 0)
    bright = high.point(lambda v: 255 if v > 180 else 0)
    colored = ImageChops.multiply(chroma, bright)
    boxes = []
    if colored.getbbox():
        boxes.append((colored.getbbox(), colored))
    def components(mask):
        pixels, seen, found = mask.load(), set(), []
        for y in range(mask.height):
            for x in range(mask.width):
                if not pixels[x, y] or (x, y) in seen:
                    continue
                pending = [(x, y)]; seen.add((x, y))
                left = right = x; top = bottom = y
                while pending:
                    px, py = pending.pop()
                    left, right = min(left, px), max(right, px)
                    top, bottom = min(top, py), max(bottom, py)
                    for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                        if 0 <= nx < mask.width and 0 <= ny < mask.height and (nx, ny) not in seen and pixels[nx, ny]:
                            seen.add((nx, ny)); pending.append((nx, ny))
                found.append((left, top, right + 1, bottom + 1))
        return found
    colored_boxes = components(colored)
    boxes.extend((box, colored) for box in colored_boxes)
    white = low.point(lambda v: 255 if v > 180 else 0)
    white_boxes = components(white)
    glyph_sizes = Counter((box[2] - box[0], box[3] - box[1]) for box in white_boxes
                          if 2 <= box[2] - box[0] <= box[3] - box[1] and box[3] - box[1] >= 5)
    glyph_size = next((size for size, count in glyph_sizes.most_common() if count >= 3), None)
    boxes.extend((box, white) for box in white_boxes)
    # Blinking outlines can have disconnected top/bottom (or side) strokes.
    # Join aligned strokes before ranking; otherwise half a border looks like U.
    for source, mask in ((colored_boxes, colored), (white_boxes, white)):
        for index, first in enumerate(source):
            for second in source[index + 1:]:
                same_x = abs(first[0] - second[0]) <= 1 and abs(first[2] - second[2]) <= 1
                same_y = abs(first[1] - second[1]) <= 1 and abs(first[3] - second[3]) <= 1
                gap_y = max(0, max(first[1], second[1]) - min(first[3], second[3]))
                gap_x = max(0, max(first[0], second[0]) - min(first[2], second[2]))
                if ((same_x and gap_y <= min(first[3] - first[1], second[3] - second[1]))
                        or (same_y and gap_x <= min(first[2] - first[0], second[2] - second[0]))):
                    boxes.append(((min(first[0], second[0]), min(first[1], second[1]),
                                   max(first[2], second[2]), max(first[3], second[3])), mask))
    candidates = []
    for box, mask in boxes:
        width, height = box[2] - box[0], box[3] - box[1]
        area = width * height
        if glyph_size and (width > 8 * glyph_size[0] or height > 4 * glyph_size[1]):
            continue
        density = mask.crop(box).histogram()[255] / area
        if width >= 5 and height >= 7 and .6 <= width / height <= 1.5 and area < .3 * zoom.width * zoom.height and .15 <= density <= .7:
            candidates.append((area, box))
    if not candidates:
        return zoom, False
    box = max(candidates)[1]
    if not strip_border:
        box = (max(0, box[0] - 1), max(0, box[1] - 1),
               min(zoom.width, box[2] + 1), min(zoom.height, box[3] + 1))
        return zoom.crop(box), True
    # Remove the border stroke so OCR reads its enclosed glyph, not the shape
    # of the border. The complete original frame remains in the comparison.
    width, height = box[2] - box[0], box[3] - box[1]
    inset_x, inset_y = max(1, width // 4), max(1, height // 5)
    box = (box[0] + inset_x, box[1] + inset_y, box[2] - inset_x, box[3] - inset_y)
    return zoom.crop(box), True


def selection_zoom_box(first, second):
    """Focus a local change cluster, without assuming any interface geometry."""
    delta = ImageChops.difference(first, second)
    r, g, b = delta.split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > 20 else 0)
    # Join adjacent edges of thin cursor borders before ranking local regions.
    mask = mask.filter(ImageFilter.MaxFilter(7))
    bounds = mask.getbbox()
    pixels = mask.load()
    seen, regions = set(), []
    for y in range(bounds[1], bounds[3]):
        for x in range(bounds[0], bounds[2]):
            if not pixels[x, y] or (x, y) in seen:
                continue
            pending = [(x, y)]; seen.add((x, y))
            left = right = x; top = bottom = y
            while pending:
                px, py = pending.pop()
                left, right = min(left, px), max(right, px)
                top, bottom = min(top, py), max(bottom, py)
                for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                    if 0 <= nx < mask.width and 0 <= ny < mask.height and (nx, ny) not in seen and pixels[nx, ny]:
                        seen.add((nx, ny)); pending.append((nx, ny))
            regions.append((left, top, right + 1, bottom + 1))
    box = max(regions, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    return (max(0, box[0] - 8), max(0, box[1] - 8),
            min(first.width, box[2] + 8), min(first.height, box[3] + 8))


class ModelError(RuntimeError):
    def __init__(self, message: str, *, kind: str = "model_error"):
        super().__init__(message)
        self.kind = kind


def reflection_evidence(events: list[dict]) -> list[dict]:
    """Send only evidence the reflection can cite, never stored debug payloads."""
    return [item for item in (compact_event(event) for event in events)
            if item and item["action"] and item["outcome"]]


class ModelClient:
    def _visual(self, image, *, include_detail=True, observation=None):
        # Experimental reduction only for explicitly classified overworld frames.
        # Text/menu/unknown frames keep full glyph resolution and keyboard panels.
        simple = (self.cfg.adaptive_vision and observation is not None
                  and observation.get("screen_type") == "overworld"
                  and not any(observation.get(k) for k in ('visible_text', 'button_hints', 'visible_options')))
        return visual_image_url(image, include_detail=include_detail and not simple, simple=simple)

    def _unchanged_simple_scene(self, image, previous):
        """Never downsize an unclassified transition from a prior scene label."""
        if not self.cfg.adaptive_vision or not previous or not previous.get('capture'):
            return None
        try:
            with Image.open(image) as current, Image.open(previous['capture']) as before:
                if current.size == before.size and ImageChops.difference(
                        current.convert('RGB'), before.convert('RGB')).getbbox() is None:
                    return previous.get('observation')
        except (OSError, ValueError):
            pass
        return None

    def _keyboard_detail_scene(self, image, previous):
        observed = (previous or {}).get('observation') or {}
        if (observed.get('interface_context') != 'text_entry'
                or observed.get('text_entry_visible') is not True
                or observed.get('state_context') != 'name_entry'
                or not (previous or {}).get('capture')):
            return False
        rows = str(observed.get('visible_options') or '').splitlines()
        if sum(len(re.findall(r'\b[A-Za-z0-9]\b', row)) >= 3 for row in rows) < 3:
            return False
        try:
            with Image.open(image) as current, Image.open(previous['capture']) as before:
                if current.size != before.size:
                    return False
                delta = detail_difference(current.convert('RGB'), before.convert('RGB'))
                return delta['identical'] or delta['localized']
        except (OSError, ValueError):
            return False

    def __init__(self, cfg: Config):
        self.request_seed = None  # Benchmark override; gameplay sampling stays unchanged.
        self.cfg = cfg
        self.system_prompt = PROMPT.read_text(encoding="utf-8")
        self.last_call: dict = {}
        self.inference_guard = None
        self.server_pid = lambda: None
        self.emergency_shutdown = lambda: False
        self.server_alive = lambda: None
        self.recover_timeout = None
        self._deadline = None

    def _guard(self):
        if self.emergency_shutdown():
            raise ModelError("intentional emergency server shutdown", kind="emergency_shutdown")
        if self.inference_guard:
            self.inference_guard()

    def _http_json(self, path, payload=None, *, timeout=None):
        """Bound even DNS, headers, trickling bodies and HTTP error reads.

        A subprocess, rather than a blocked executor thread, lets cancellation
        terminate the transport and close its socket before any recovery starts.
        """
        self._guard()
        deadline = self._deadline if timeout is None and self._deadline else time.monotonic() + (timeout or self.cfg.model_inference_timeout_seconds)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelError("model inference exceeded hard deadline", kind="timeout")
        spec = json.dumps({"url": self.cfg.model_url + path, "payload": payload,
                           "timeout": min(self.cfg.model_timeout, remaining)})
        process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("http_worker.py"))],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8",
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            first = True
            while True:
                self._guard()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ModelError("model inference exceeded hard deadline", kind="timeout")
                try:
                    output, stderr = process.communicate(spec if first else None, timeout=min(.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    first = False
            self._guard()
            if time.monotonic() >= deadline:
                raise ModelError("model inference exceeded hard deadline", kind="timeout")
            if process.returncode:
                raise ModelError(f"HTTP worker exited: {stderr[:512]}", kind="connection_error")
            try:
                envelope = json.loads(output)
            except ValueError as exc:
                raise ModelError("invalid HTTP worker response", kind="malformed_response") from exc
            if "http_error" in envelope:
                raise error.HTTPError(path, envelope["http_error"], envelope["reason"], {},
                                      io.BytesIO(envelope["body"].encode()))
            if "failure" in envelope:
                kind = envelope["failure"]
                if kind == "connection_error" and "timed out" in envelope["message"].lower():
                    kind = "timeout"
                raise ModelError(envelope["message"], kind=kind)
            return envelope["data"]
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5)

    def probe(self):
        """Diagnostics only: OK health is not evidence of active slot progress."""
        result = {}
        for path in ("/health", "/slots"):
            try:
                result[path] = self._http_json(path, timeout=2)
            except (ModelError, OSError) as exc:
                self._guard()
                result[path] = {"error": str(exc)}
        return result

    def health(self) -> bool:
        try:
            return self._http_json("/health", timeout=5).get("status") == "ok"
        except (ModelError, OSError, error.URLError, ValueError, AttributeError, TypeError):
            return False

    def _post_json(self, path: str, payload: dict) -> dict:
        return self._http_json(path, payload)

    def _count_tokens(self, payload: dict) -> int:
        try:
            result = self._post_json("/v1/chat/completions/input_tokens", payload)
            value = result.get("input_tokens", result.get("tokens"))
            if type(value) is int and value >= 0:
                return value
            raise ModelError("Token endpoint returned no valid count")
        except error.HTTPError as exc:
            if exc.code not in (404, 405, 501):
                body = exc.read(2048).decode("utf-8", errors="replace")
                self.last_call["http_error_body"] = body
                raise ModelError(f"token count HTTP {exc.code}: {body or exc.reason}") from exc
        # Older llama-server builds can template and tokenize text requests.
        if any(isinstance(m["content"], list) for m in payload["messages"]):
            raise ModelError("Server lacks multimodal input token counting; update llama-server")
        try:
            applied = self._post_json("/apply-template", {"messages": payload["messages"]})
            prompt = applied.get("prompt")
            if not isinstance(prompt, str):
                raise ModelError("Template endpoint returned no prompt")
            result = self._post_json("/tokenize", {"content": prompt, "add_special": False})
            tokens = result.get("tokens")
            if not isinstance(tokens, list):
                raise ModelError("Tokenizer returned no tokens")
            return len(tokens)
        except error.HTTPError as exc:
            body = exc.read(2048).decode("utf-8", errors="replace")
            self.last_call["http_error_body"] = body
            raise ModelError(f"token count fallback HTTP {exc.code}: {body or exc.reason}") from exc

    def _chat(self, name: str, schema: dict, user_content: str | list | ContextBuilder, *, tokens: int = 700) -> dict:
        logical_id = uuid.uuid4().hex
        logical_start = time.perf_counter()
        recovery = []
        self.last_call = {"stage": name, "inference_type": name, "parsed_response": None}
        try:
            for retry in range(2):
                self._guard()
                started = time.perf_counter()
                self._deadline = time.monotonic() + self.cfg.model_inference_timeout_seconds
                details = {"request_id": logical_id, "retry_number": retry}
                memory_before = log_memory("inference_start", name, self.server_pid(), **details)
                try:
                    result = self._chat_once(name, schema, user_content, tokens=tokens)
                    self._guard()
                    if time.monotonic() >= self._deadline:
                        self.last_call["parsed_response"] = None
                        raise ModelError("model inference exceeded hard deadline", kind="timeout")
                    self.last_call['memory_before'] = memory_before
                    self.last_call['memory_after'] = log_memory("inference_end", name, self.server_pid(), **details,
                               duration_ms=round((time.perf_counter() - started) * 1000, 2))
                    return result
                except ModelError as exc:
                    try:
                        self._guard()  # Emergency, stop and independent exit win over recovery.
                    except ModelError as priority:
                        exc = priority
                    duration = round((time.perf_counter() - started) * 1000, 2)
                    phase = "inference_timeout" if exc.kind == "timeout" else "inference_error"
                    self.last_call['memory_before'] = memory_before
                    self.last_call['memory_after'] = log_memory(phase, name, self.server_pid(), **details,
                               duration_ms=duration, failure_kind=exc.kind,
                               server_exists=self.server_alive())
                    if exc.kind != "timeout" or retry or not self.recover_timeout:
                        raise exc
                    # Snapshot failed diagnostics before the next attempt replaces last_call.
                    recovery.append(call_diagnostics(self.last_call))
                    self._deadline = None
                    probe = self.probe()
                    logger.warning("inference timeout request=%s probe=%s", logical_id, probe)
                    self._guard()
                    try:
                        recovered = self.recover_timeout()
                    except RuntimeError as failure:
                        self._guard()
                        raise ModelError(str(failure), kind="recovery_failed") from failure
                    self._guard()
                    if not recovered:
                        raise
        except ModelError as exc:
            self.last_call["failure_kind"] = exc.kind
            self.last_call["parsed_response"] = None
            raise
        finally:
            self._deadline = None
            if self.cfg.latency_gpu:
                self.last_call['gpu_after'] = gpu_diagnostics()
            self.last_call.update(request_id=logical_id, recovery_attempts=recovery,
                                  recovery_retry_occurred=bool(recovery),
                                  latency_seconds=round(time.perf_counter() - logical_start, 4))

    def _chat_once(self, name: str, schema: dict, user_content: str | list | ContextBuilder, *, tokens: int = 700) -> dict:
        started = time.perf_counter()
        self.last_call = {"stage": name, "inference_type": name, "schema_constrained": True,
                          "raw_model_response": None, "raw_model_message": None,
                          "parsed_response": None, "reasoning": None, "latency_seconds": None,
                          "finish_reason": None, "input_tokens": None, "output_tokens": None,
                          "generation_limit": tokens, "retry_occurred": False,
                          "attempts": [], "failure_kind": None}
        spec = SPECS.get(name)
        if spec is None or schema != spec.schema:
            raise ModelError(f"No canonical schema for {name}", kind="configuration")
        if isinstance(user_content, ContextBuilder):
            builder = user_content
        elif isinstance(user_content, str):
            builder = ContextBuilder(self.system_prompt, user_content)
        else:
            builder = ContextBuilder(
                self.system_prompt,
                "\n".join(part.get("text", "") for part in user_content
                          if isinstance(part, dict) and part.get("type") == "text"),
                image_url=next((part["image_url"]["url"] for part in user_content
                                if isinstance(part, dict) and part.get("type") == "image_url"), None))
        payload = {
            "model": "local", "temperature": 0.2, "max_tokens": tokens,
            "messages": builder.messages(),
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        if self.request_seed is not None:
            payload['seed'] = self.request_seed
            self.last_call['seed'] = self.request_seed
        try:
            for attempt in range(2):
                cap = tokens + (self.cfg.truncation_retry_tokens if attempt else 0)
                if attempt and name in {"observation", "result_observation", "compact_observation", "compact_result_observation", "combined", "combined_compact"}:
                    builder.task += (
                        " The previous generation exhausted its token budget. Start a fresh complete JSON object "
                        "from the SAME image. Keep summary and uncertainties to one short sentence each. "
                        "Transcribe dialogue and keyboard rows exactly once, without describing each key. "
                        "On a text-entry screen, visible_text contains the prompt/labels only; "
                        "empty name-slot underscores, dashes and insertion cursors are NOT source text. "
                        "Put keyboard keys only in visible_options. Do not generate repeated placeholders. "
                        "Use empty strings for player, directions, paths and interactables on non-overworld screens. "
                        "Do not continue or repair the previous partial response. Respect all string limits.")
                payload["max_tokens"] = cap
                hard_input = self.cfg.model_context_tokens - max(self.cfg.context_reserve_tokens, cap)
                if hard_input <= 0:
                    raise ModelError(f"No room for {cap} generation tokens", kind="context_budget")
                context_started = time.perf_counter()
                try:
                    count = builder.fit(payload, self._count_tokens, self.cfg.context_soft_tokens, hard_input)
                except ValueError as exc:
                    raise ModelError(str(exc), kind="context_budget") from exc
                context_seconds = round(time.perf_counter() - context_started, 4)
                self.last_call.update({"context_seconds": context_seconds, "context_tokens": count, "context_limit": self.cfg.model_context_tokens,
                                       "reserve": max(self.cfg.context_reserve_tokens, cap),
                                       "memories": len(builder.memories), "recent_events": len(builder.events),
                                       "historical_events": len(builder.history),
                                       "generation_limit": cap, "retry_occurred": bool(attempt),
                                       "input_tokens": count})
                logger.debug("context_tokens=%s context_limit=%s reserve=%s memories=%s recent_events=%s",
                             count, self.cfg.model_context_tokens, max(self.cfg.context_reserve_tokens, cap),
                             len(builder.memories), len(builder.events))
                request_started = time.perf_counter()
                data = self._post_json("/v1/chat/completions", payload)
                request_seconds = round(time.perf_counter() - request_started, 4)
                choice = data["choices"][0]
                message = choice["message"]
                content = message.get("content")
                finish = choice.get("finish_reason")
                usage = data.get("usage") or {}
                self.last_call.update({"raw_model_message": message, "raw_model_response": content,
                                       "finish_reason": finish,
                                       "input_tokens": usage.get("prompt_tokens", count),
                                       "output_tokens": usage.get("completion_tokens")})
                self.last_call["backend_timings"] = data.get("timings", {})
                self.last_call["request_seconds"] = request_seconds
                attempt_info = {"generation_limit": cap, "context_tokens": count,
                                "context_seconds": context_seconds, "request_seconds": request_seconds,
                                "backend_timings": data.get("timings", {}),
                                "finish_reason": finish, "input_tokens": self.last_call["input_tokens"],
                                "output_tokens": self.last_call["output_tokens"]}
                self.last_call["attempts"].append(attempt_info)
                if message.get("refusal"):
                    raise ModelError(f"{name} refused: {message['refusal']}", kind="refusal")
                if finish in {"length", "max_tokens"}:
                    attempt_info["raw_model_response"] = content
                    if isinstance(content, str):
                        attempt_info["response_excerpt"] = {"characters": len(content),
                            "start": content[:384], "end": content[-384:] if len(content) > 384 else ""}
                    if attempt == 0:
                        continue
                    raise ModelError(f"{name} truncated at {cap} generation tokens after retry",
                                     kind="truncation")
                if finish not in {None, "stop", "eos_token"}:
                    raise ModelError(f"{name} ended unexpectedly: {finish}", kind="unexpected_termination")
                if not isinstance(content, str):
                    raise ModelError(f"{name} returned no text content", kind="malformed_output")
                explicit = message.get("reasoning_content")
                think = re.match(r"\s*<think>(.*?)</think>\s*", content, re.S)
                if think:
                    content = content[think.end():]
                try:
                    result = spec.parse(content)
                except StructureError as exc:
                    kind = "malformed_json" if str(exc).startswith("malformed JSON") else "structural_validation"
                    raise ModelError(f"{name} {exc}", kind=kind) from exc
                candidate = result.get('decision', result)
                if (name in {'decision', 'decision_recall', 'combined', 'combined_compact'} and not candidate.get('recall_query')
                        and not candidate.get('recall_event_id') and (conflict := decision_conflict(candidate))):
                    attempt_info["validation_error"] = conflict
                    attempt_info["response_excerpt"] = {"characters": len(content),
                        "start": content[:384], "end": content[-384:] if len(content) > 384 else ""}
                    if attempt == 0:
                        builder.task += (f" The previous UNSENT proposal was rejected: {conflict}. "
                                         "Reconsider the current image and goal. Return one consistent choice: "
                                         "action, purpose, reasoning and commentary must describe the SAME input. "
                                         "Do not repeat the rejected proposal or narrate a different button.")
                        continue
                    raise ModelError(f"Contradictory controller proposal after retry: {conflict}", kind="semantic_validation")
                reasoning = candidate.get("reasoning")
                if not isinstance(reasoning, str) or not reasoning.strip():
                    reasoning = explicit if isinstance(explicit, str) and explicit.strip() else (think.group(1) if think else None)
                self.last_call["reasoning"] = reasoning
                self.last_call["parsed_response"] = result
                return result
            raise AssertionError("Unreachable structured retry state")
        except error.HTTPError as exc:
            body = exc.read(2048).decode("utf-8", errors="replace")
            self.last_call["http_error_body"] = body
            self.last_call["failure_kind"] = "http_error"
            raise ModelError(f"{name} HTTP {exc.code}: {body or exc.reason}", kind="http_error") from exc
        except ModelError as exc:
            self.last_call["failure_kind"] = exc.kind
            raise
        except (OSError, error.URLError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            if self.emergency_shutdown() and isinstance(exc, (OSError, error.URLError)):
                self.last_call["failure_kind"] = "emergency_shutdown"
                raise ModelError("model connection closed during emergency server shutdown",
                                 kind="emergency_shutdown") from exc
            kind = "connection_error" if isinstance(exc, (OSError, error.URLError)) else "malformed_response"
            self.last_call["failure_kind"] = kind
            raise ModelError(str(exc), kind=kind) from exc
        finally:
            self.last_call["latency_seconds"] = round(time.perf_counter() - started, 4)

    def _invalid(self, message: str):
        self.last_call["failure_kind"] = "semantic_validation"
        raise ModelError(message, kind="semantic_validation")

    def _observation_builder(self, image, previous=None):
        task = ("Describe only what is visible now. Use one short sentence for summary and uncertainties. "
                "The full frame is enlarged without changing pixels. An optional lower OUTLINE INTERIOR DETAIL "
                "magnifies a compact outline's contents; use it as a key only if the full frame shows a keyboard. "
                "The adjacent CONTRAST view displays its bright glyph strokes as black on white without the "
                "drop shadow. Read this glyph for current_selection; do not group neighboring letters as one key. "
                "Transcribe source text and option rows once; do not repeat or narrate individual keys. "
                "For non-overworld screens, use empty player, north, south, east, west, paths and interactables. "
                "A title or splash screen is screen_type other. "
                "Perform a complete directional scan only for a navigable overworld. "
                "Overworld includes navigable indoor rooms, houses, and shops as well as outdoor maps. "
                "In an indoor room, report north/south/east/west relative to the player, visible furniture, "
                "walls, open floor, doors and stairs; these fields apply indoors. "
                "In overworld, describe the player's location relative to nearby fixed landmarks in player. "
                "Always include player_facing: UP, DOWN, LEFT, RIGHT, or unknown, based on the visible "
                "sprite's face, back, and side profile. A player can turn in place without changing location. "
                "Inspect orientation separately from position; do not infer facing from a controller input. "
                "Use unknown when orientation is unreadable or the screen is not overworld. "
                "For menus, dialogue and battles prioritize exact text and selection. Identify interface_context "
                "and the narrower state_context from visible evidence; distinguish help_topic_list, help_article, "
                "npc_dialogue, tutorial_text, choice_list, confirmation_prompt, menu_dialogue, name_entry, and "
                "scrolling_explanation. Use unknown when unsure. In interfaces, report visible_options, "
                "current_selection, button_hints, and entered_text separately. Preserve visible option order and "
                "layout (vertical list, horizontal row, or grid) in visible_options, and identify which option "
                "the selection arrow or highlight points to. A text insertion position is not "
                "necessarily a selection highlight. Distinguish a current actionable button prompt from "
                "explanatory control text and decorative page indicators. Report screen_mode, "
                "explicit_current_prompt, instructional_control_text, page_indicator, and is_modal when clear. "
                "For dialogue or informational text, always include dialogue_text_status as typing, complete, or unknown, "
                "and continuation_marker_visible as true or false after inspecting the end of the text box. "
                "A red continuation arrow/marker at the end indicates readiness; a partial sentence without it "
                "may still be typing. Do not invent a marker or a physical B hint. Dialogue prose is visible_text, "
                "not visible_options/current_selection unless actual selectable choices or a cursor are visible. "
                "A label's position or an arrow's direction is not a controller instruction. "
                "Empty strings are allowed "
                "for inapplicable fields. Do not identify creatures or characters from appearance alone. "
                "Transcribe text only when actually visible in this exact frame. "
                "Relevant memory is context, not visual evidence.")
        # Selection is a fresh image measurement. History and memory remain in
        # decision/reflection context, never in the visual measurement request.
        task += (" Identify selection from this image alone; never infer a destination from an input. "
                 "current_selection is only the highlighted label, not a sentence. "
                 "visible_options contains actual choices, never a description of the cursor. "
                 "Use an empty selection when unreadable. Set selection_status to highlighted only when "
                 "a cursor/highlight directly identifies current_selection in this frame; otherwise use unknown. "
                 "Put doubts about selection in uncertainties. Use name_entry/text_entry only when an actual "
                 "text field or on-screen keyboard is visible. A character asking for a name in a dialogue "
                 "box is still npc_dialogue/dialogue until that interface appears; classify the visible UI, "
                 "not the topic of its text. Always include text_entry_visible: true for an actual editable "
                 "field/on-screen keyboard, even if its labels are unreadable; false for a dialogue invitation. "
                 "After submission, dialogue displaying or confirming the entered name is also dialogue, "
                 "with text_entry_visible false and entered_text empty. A name printed inside prose is visible_text, "
                 "not an editable field. Confirmation choices use confirmation/confirmation_prompt, not name_entry. "
                 "Tutorial, controls, and help reading pages use tutorial_text/help_article with dialogue, "
                 "not text_entry. A NEXT/BACK button legend does not make a page an editable text interface.")
        task += (" In text_entry, current_selection means the highlighted KEY on the on-screen keyboard, "
                 "not the insertion arrow or the entered name. Scan the keyboard rows and preserve their grid layout "
                 "in visible_options; do not assume a QWERTY layout. MOVE/OK/BACK controller legends and SELECT/START "
                 "hints are not selectable keys unless this image shows them inside the keyboard with a highlight. "
                 "entered_text contains actual typed characters, excluding visibly empty-slot placeholders. "
                 "visible_text contains the prompt and labels, excluding empty-slot underscores/dashes and "
                 "insertion cursors. Put keyboard rows only in visible_options, once. Adjacent letters in a "
                 "row are individual keys, unless one enclosing key border visibly groups them as a single key. "
                 "When the key highlight cannot be read, use an empty current_selection and unknown selection_status.")
        builder = ContextBuilder(OBSERVATION_SYSTEM, task,
                                 image_url=self._visual(image, include_detail=False,
                                     observation=self._unchanged_simple_scene(image, previous)))
        return builder

    def observe(self, image: Path, memories: list[dict], previous: dict | None = None,
                inference: str = "observation") -> dict:
        if inference not in {"observation", "result_observation"}:
            self._invalid("Invalid observation inference type")
        builder = self._observation_builder(image, previous)
        cap = (self.cfg.result_output_tokens if inference == "result_observation"
               else self.cfg.observation_output_tokens)
        if self.cfg.compact_observation:
            inference = "compact_" + inference
            builder.task += " Omit spatial fields entirely outside overworld; preserve all spatial evidence in overworld."
        schema = COMPACT_OBS_SCHEMA if self.cfg.compact_observation else OBS_SCHEMA
        result = self._chat(inference, schema, builder, tokens=cap)
        if (result.get("screen_type") == "dialogue"
                and (result.get("text_entry_visible") is True
                     or result.get("interface_context") == "text_entry"
                     or result.get("state_context") == "name_entry")
                and result.get("visible_text")
                and not any(result.get(key) for key in
                            ("visible_options", "current_selection", "button_hints"))):
            # Topic-based keyboard labels can survive after submission. Inspect
            # the full frame once more; never bypass an unreadable real keyboard.
            initial_call = dict(self.last_call)
            initial_result = dict(result)
            retry = ContextBuilder(OBSERVATION_SYSTEM,
                "Recheck the actual interface in this full frame. Is there an editable text field or "
                "on-screen keyboard NOW, or only dialogue/confirmation prose? A displayed name inside a "
                "sentence is not editable text. Inspect the full frame for keyboard rows or an input field. "
                "If only dialogue is visible, use dialogue/npc_dialogue, text_entry_visible false, "
                "entered_text empty, and transcribe prose in visible_text. If actual confirmation choices "
                "are visible, use confirmation/confirmation_prompt and transcribe their options/highlight. "
                "If an actual keyboard or editable field is visible, preserve text_entry_visible true "
                "even when its keys cannot be read. Return a complete observation; do not infer from prior screens.",
                image_url=visual_image_url(image, include_detail=False))
            result = self._chat(inference, schema, retry, tokens=cap)
            self.last_call['preceding_calls'] = [call_diagnostics(initial_call)]
            self.last_call["interface_recheck"] = {"reason": "dialogue labeled as text entry without keyboard affordances",
                                                    "initial_observation": initial_result,
                                                    "initial_call": {key: initial_call.get(key) for key in
                                                        ("request_id", "latency_seconds", "failure_kind")}}
            self.last_call["latency_seconds"] = round(
                (initial_call.get("latency_seconds") or 0) + (self.last_call.get("latency_seconds") or 0), 4)
        if result.get("screen_type") not in {"overworld", "menu", "dialogue", "battle", "other"}:
            self._invalid("Invalid screen type")
        for field in OBS_SCHEMA["required"]:
            expected = bool if OBS_SCHEMA["properties"][field]["type"] == "boolean" else str
            if type(result.get(field)) is not expected:
                self._invalid("Incomplete observation: " + field)
        return result

    def verify_selection(self, before: Path, after: Path) -> dict:
        with Image.open(before) as frame: first = frame.convert("RGB")
        with Image.open(after) as frame: second = frame.convert("RGB")
        zooms = [None, None]
        contrasts = [None, None]
        borders = [None, None]
        # Preserve full-frame evidence, then magnify the same changed region.
        # No game coordinates, colors or key layout are assumed.
        if detail_difference(first, second)["localized"]:
            box = selection_zoom_box(first, second)
            for index, frame in enumerate((first, second)):
                zoom = frame.crop(box)
                border, found_border = highlight_crop(zoom, strip_border=False)
                if found_border:
                    factor = min(16, 256 / max(border.size))
                    borders[index] = border.resize((round(border.width * factor), round(border.height * factor)), Image.Resampling.NEAREST)
                zoom, tight = highlight_crop(zoom)
                scale = min(16 if tight else 4, (256 if tight else 512) / max(zoom.size))
                zooms[index] = zoom.resize((round(zoom.width * scale), round(zoom.height * scale)), Image.Resampling.NEAREST)
                if tight:
                    contrasts[index] = contrast_glyph(zooms[index])
        column = max(first.width, second.width, *(zoom.width + (12 + contrast.width if contrast else 0) + (12 + border.width if border else 0)
                     for zoom, contrast, border in zip(zooms, contrasts, borders) if zoom is not None))
        full_height = max(first.height, second.height)
        zoom_height = max((view.height for view in zooms + borders if view is not None), default=0)
        panel = Image.new("RGB", (2 * column + 8, 24 + full_height + (24 + zoom_height if zoom_height else 0)), "white")
        draw = ImageDraw.Draw(panel)
        for index, (frame, zoom, contrast, border, label) in enumerate(zip((first, second), zooms, contrasts, borders, ("BEFORE", "AFTER"))):
            x = index * (column + 8)
            draw.text((x + 4, 4), label, fill="black")
            panel.paste(frame, (x, 24))
            offset = x
            if border is not None:
                draw.text((offset + 4, 24 + full_height + 4), label + " BORDER", fill="black")
                panel.paste(border, (offset, 48 + full_height))
                offset += border.width + 12
            if zoom is not None:
                draw.text((offset + 4, 24 + full_height + 4), label + " GLYPH", fill="black")
                panel.paste(zoom, (offset, 48 + full_height))
                if contrast is not None:
                    draw.text((offset + zoom.width + 12, 24 + full_height + 4), "CONTRAST", fill="black")
                    panel.paste(contrast, (offset + zoom.width + 12, 48 + full_height))
        buffer = io.BytesIO(); panel.save(buffer, format="PNG")
        urls = ["data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")]
        task = ("The single comparison image is labeled BEFORE on the LEFT and AFTER on the RIGHT. "
                "Inspect only selectable cursors/highlights. "
                "Report whether one is present in each image and whether its position moved. "
                "Read previous_selected_label and selected_label only from their respective images; "
                "use empty strings when unreadable. Movement can be known with an unreadable label. "
                "Do not infer movement from animation, blinking, text insertion, camera motion, or "
                "controller geometry. In text entry, compare the highlighted keyboard KEY, not the blinking "
                "insertion arrow in the entered-name field, decorative sprites, or controller legends. "
                "Transcribe the key's label from its highlight even when the entered name is also visible. "
                "The upper row contains full frames. If a DETAIL row appears below, it magnifies the same "
                "changed region: LEFT detail is BEFORE and RIGHT detail is AFTER. "
                "If an outline was detected, detail isolates its enclosed glyph and removes the border stroke. "
                "A BORDER view preserves that enclosing outline. Use BORDER and the full frame for cursor "
                "presence/movement; a WHITE outline counts as a highlight too. GLYPH and CONTRAST intentionally "
                "remove the border for reading the letter, so their missing border is not evidence of no selection. "
                "Beside each raw detail, a CONTRAST view shows the SAME glyph's bright strokes in black on white, "
                "without its drop shadow. Read that letter together with the keyboard in the full frame. "
                "Read that GLYPH, not the U/O shape of a white border, separately in each detail panel. "
                "Inspect the border enclosing a key "
                "character on the keyboard grid; exclude the caret beside the typed name. "
                "Give short visual evidence and confidence. No scene summary.")
        builder = ContextBuilder("You verify visual selection evidence from ordered image pairs. "
                                 "Return only the requested JSON, admitting uncertainty.",
                                 task, image_urls=urls)
        return self._chat("selection_verification", SELECTION_SCHEMA, builder, tokens=300)

    def observe_decide(self, image, memories, recent, goal=None, controls=None,
                       blocked_actions=None, *, previous=None, history=None):
        """Measure the new frame and propose its next input in one validated call.

        The host still computes the previous action's effect and selection evidence
        before using this provisional decision. Recall requests defer to decide().
        """
        visual = self._observation_builder(image, previous)
        builder = self._decision_builder({}, memories, recent, goal, controls=controls,
                                         blocked_actions=blocked_actions, history=history,
                                         recall=True)
        # Glyph panels can draw attention to unrelated furniture in overworld.
        # Retain them only on a verified continuing keyboard; newly opened
        # keyboards receive the original separate, detailed decision pass.
        keyboard_detail = self._keyboard_detail_scene(image, previous)
        builder.image_url = self._visual(image, include_detail=keyboard_detail,
                                        observation=self._unchanged_simple_scene(image, previous))
        builder.observation = None
        builder.world_state = None
        builder.last_transition = previous
        builder.task = ("First emit observation from this CURRENT image alone. Historical evidence and "
                        "the previous action must never predict the selected label or entered text. "
                        + visual.task + " Then compare the explicitly supplied previous observation and "
                        "EXECUTED action with your new observation. State the observed outcome and any "
                        "contradicted hypothesis briefly in decision.reasoning, then choose the next input. "
                        "The host independently checks causality, selection, progress, freshness, and input safety "
                        "before accepting the proposal. " + builder.task +
                        " Emit recall_query empty and recall_event_id zero unless historical evidence is needed. "
                        "If your new observation shows text_entry/name_entry, derive the next target character "
                        "from its actual entered_text, excluding empty slots. Use Angie for a required player "
                        "name unless the active goal specifies another. Repair wrong prefixes; never submit "
                        "a partial name. Navigate the keyboard key highlight, not the insertion caret or legends. "
                        "Confidence is a fractional number from 0 to 1, for example 0.8, never 80. "
                        "Routine reasoning and commentary should be brief; retain navigation evidence and personality.")
        if self.cfg.compact_observation:
            builder.task += " Omit spatial fields outside overworld; keep the full directional scan in overworld."
        name = "combined_compact" if self.cfg.compact_observation else "combined"
        schema = COMPACT_COMBINED_SCHEMA if self.cfg.compact_observation else COMBINED_SCHEMA
        result = self._chat(name, schema, builder,
                            tokens=self.cfg.observation_output_tokens + self.cfg.decision_output_tokens)
        observation, decision = result['observation'], result['decision']
        try:
            validate_sequence(decision, self.cfg.max_sequence_presses)
        except ValueError as exc:
            self._invalid(str(exc))
        if decision['frames'] > self.cfg.max_action_frames:
            self._invalid("Unsafe combined action hold")
        if observation.get('interface_context') == 'text_entry' and not keyboard_detail:
            self.last_call['decision_deferred'] = 'new or unverified keyboard requires the original detail decision pass'
            return observation, None
        # Preserve the existing explicit interface recheck rather than caching a
        # decision whose measurement may be topic-based keyboard hallucination.
        if (observation.get('screen_type') == 'dialogue'
                and (observation.get('text_entry_visible') or observation.get('interface_context') == 'text_entry'
                     or observation.get('state_context') == 'name_entry')
                and observation.get('visible_text')
                and not any(observation.get(k) for k in ('visible_options', 'current_selection', 'button_hints'))):
            initial = dict(self.last_call)
            observation = self.observe(image, [])
            self.last_call.setdefault('preceding_calls', []).insert(0, call_diagnostics(initial))
            self.last_call['latency_seconds'] = round(
                (initial.get('latency_seconds') or 0) + (self.last_call.get('latency_seconds') or 0), 4)
            self.last_call['combined_recheck'] = {key: initial.get(key) for key in
                ('request_id', 'latency_seconds', 'failure_kind', 'input_tokens', 'output_tokens')}
            return observation, None
        return observation, decision

    def _decision_builder(self, observation: dict, memories: list[dict], recent: list[dict], goal: str | None = None,
               avoid_action: str | None = None, controls: list[dict] | None = None,
               blocked_actions: dict[str, int] | None = None, *, image: Path | None = None,
               history: list[dict] | None = None, recall=None) -> ContextBuilder:
        task = ("Apply the current system prompt's objective, knowledge limits, controller defaults and precedence, "
                "reading safeguards, and memory rules. This task supplies turn-specific evidence and output "
                "requirements; it does not replace those instructions. "
                "Choose a short action or bounded sequence based on the current observation, relevant memory, and recent "
                "outcomes. Prefer a testable move or interaction toward something actually visible. "
                "Read all visible in-game information first. Explain any useful instruction, mechanic, location, "
                "or story fact it establishes and use that information in your decision. If dialogue text is "
                "incomplete and no end-of-text continuation marker is visible, choose WAIT, not A or B. "
                "Do not mash a button to hurry text or interpret naturally typing text as proof that B advances it. "
                "A completed dialogue asking for a name must be advanced with the learned dialogue control "
                "before a keyboard can appear. Advancing that dialogue does not insert or submit a name. "
                "Do not wait for a keyboard to open automatically on a static completed dialogue. "
                "Use a current actionable button prompt, but do not execute an explanation of how to open "
                "the interface already on screen. NEXT and page arrows usually mean advance text with the "
                "learned page-advance control, not RIGHT or DOWN. Follow the system prompt's controller "
                "literacy for movement, selectable choices, dialogue, Help, and text entry. Compare current_selection with the "
                "option you want. If it differs, move the cursor toward that option with one short D-pad "
                "press and inspect the result before confirming, except for the system prompt's "
                "START-to-A text-entry completion procedure. Visible instructions and observed "
                "outcomes override these defaults. Use directions for an actual cursor or movement. "
                "In overworld, a directional press first turns the player in place unless already facing "
                "that direction. Compare player_facing separately from location and nearby landmarks. "
                "A visible turn is useful progress even without displacement. To walk after turning, "
                "press the same direction again and inspect the result; do not call that first press "
                "a blocked path or failed movement. Unreadable facing remains uncertain. "
                "An on-screen command label is not a physical button hint. Compare the last action's "
                "intention with its observed effect before deciding; a contradicted hypothesis must be revised. "
                "Use WAIT only for apparent animation, loading, transition, or timed input lock; a static room is "
                "an opportunity to explore. Do not mention objects absent from the observation. "
                "The current observation outranks every older outcome if they disagree. "
                "If selection_status is moved_unknown or uncertain, the old label is invalid. "
                "Reinspect before activating a character or ordinary menu option; never predict the destination "
                "from geometry. The system prompt's text-entry completion procedure after a successfully "
                "sent START is an explicit exception to requiring a readable OK highlight. "
                "Blocked actions indicate repeated ineffective inputs or excursions returning to the same screen. "
                "Reopening and rereading the same notice is not exploration progress. Choose a different route "
                "when an action is blocked. In reasoning, briefly state the considerations "
                "behind this choice using only the supplied evidence; do not claim hidden knowledge. "
                "Commentary may be empty.")
        task += (" Decide the input in reasoning first, then set action to that exact button. "
                  "Purpose and commentary must agree with action. If you revise a tentative choice, "
                  "remove the abandoned command rather than leaving contradictory button instructions.")
        task += (f" You may plan up to {self.cfg.max_sequence_presses} sequential button presses with sequence, "
                 'for example action=UP and sequence=["UP","LEFT","LEFT"]. '
                 "The sequence includes the first action, which must match action; frames applies to each press. "
                 "Use sequence=[] for a single action or WAIT. Use short sequences for navigation supported by "
                 "visible layout or learned movement. Each button is a separate press with release and observation "
                 "between presses, not a simultaneous chord or a longer hold. The host validates every press "
                 "and cancels remaining presses on no progress, uncertain selection, changed interface, pause, "
                 "or stale screen. Use a single press when experimenting or when the next destination is unknown. "
                 "Reasoning, purpose and commentary describe the first action; sequence holds later inputs. "
                 "Inspect the highlighted option before activating it, subject to the system prompt's "
                 "text-entry completion exception after START.")
        if image:
            task += (" The full image is magnified. An optional OUTLINE INTERIOR DETAIL below magnifies a "
                      "compact outline's glyph; use the full frame to establish whether it is a keyboard key. "
                      "The adjacent CONTRAST view shows the same glyph without its drop shadow.")
        task += (" Recent events distinguish input_sent and input_status. A discarded/not_sent proposal NEVER "
                 "reached the emulator; do not infer its effect or count it as failed navigation. If validation "
                 "replaced a proposal, only the action marked as sent was executed. "
                 "For text entry, D-pad directions move the highlighted keyboard key; they do not advance "
                 "the insertion point or select a controller legend. "
                 "When an image is attached, inspect its keyboard highlight directly; it outranks mistaken OCR "
                 "or descriptions of the insertion cursor. Keep a consistent intended name rather than adding "
                 "the same letter while navigation is unverified.")
        # Reuse the loaded system section rather than maintaining a second set
        # of text-entry controls that can contradict later prompt edits.
        text_entry_guidance = re.search(
            r"(?m)^# Custom Text Entry\s*\n[\s\S]*?(?=^# |\Z)", self.system_prompt)
        if text_entry_guidance:
            task += "\n\n" + text_entry_guidance.group(0).strip() + "\n\n"
        if observation.get("interface_context") == "text_entry" or observation.get("state_context") == "name_entry":
            task += (f" For THIS turn the observed entered_text is {json.dumps(observation.get('entered_text', ''))}. "
                     "Derive the next required character from that current typed prefix, not from older "
                     "proposals or presumed insertions. An empty prefix needs the FIRST target character. "
                     "Blank slots/underscores are placeholders, not already typed characters. "
                     "Use one short move when navigation is unknown; a sequence may contain separate "
                     "moves along a supported route. Do not claim a single press crosses multiple keys or rows.")
            task += (" Follow the active naming goal: identify the NEXT desired character and navigate the "
                     "KEYBOARD key highlight toward it. Do not submit an incomplete name. MOVE/OK/BACK in "
                     "a controller legend describe button roles, not destinations to select with RIGHT. "
                     "A text insertion arrow beside the typed name does not identify a keyboard key.")
            if observation.get("state_context") == "name_entry":
                task += (" For a required player name, use Angie unless the active goal explicitly specifies "
                         "a different name. Compare the actual typed prefix with that target. Do not submit "
                         "a partial name or fill it with repeats. When the entered name matches the target, "
                         "follow the system prompt's text-entry completion procedure. "
                         "Choose a short move or supported navigation sequence toward the next desired "
                         "character, inspect which key was actually highlighted, and only then insert it. "
                         "If the typed prefix is wrong, repair it using observed editing controls rather than "
                         "appending more wrong characters.")
        if avoid_action:
            task += (f" The last two equivalent attempts with {avoid_action} made no intended progress. "
                     "Choose a materially different experiment; do not repeat that action now.")
        task += (" Historical observations are dated excerpts from past completed turns, not the current "
                 "screen or universal controller rules. Cite their event IDs when using them, and prefer "
                 "current observation and supported current rules if they disagree. Do not invent missing history.")
        if recall is not None and self.cfg.history_limit:
            task += (" You can request ONE search of the persisted history from any earlier session in this "
                     "game by setting recall_query to a short specific topic, place, person, or instruction; "
                     "or recall_event_id to an event ID you were actually given. Always emit both recall fields; "
                     "use an empty recall_query and zero recall_event_id when no search is needed. "
                     "Search only when a past fact is needed. "
                     "If you request search, your action is provisional and will not execute; you will receive "
                     "matching evidence and choose again. No matching evidence means the fact is unknown.")
        builder = ContextBuilder(self.system_prompt, task, observation=observation,
                                 world_state={"screen": observation.get("screen_type"),
                                              "location": observation.get("summary", "")[:200]},
                                 goal=goal,
                                 memories=memories, events=recent,
                                 controls=controls or [], blocked_actions=blocked_actions or {},
                                 image_url=self._visual(image, observation=observation) if image else None,
                                 last_transition=compact_event(recent[-1]) if recent else None,
                                 history=history or [], history_limit=self.cfg.history_limit,
                                 memory_limit=self.cfg.memory_limit, recent_limit=self.cfg.recent_event_limit)
        return builder

    def decide(self, observation: dict, memories: list[dict], recent: list[dict], goal: str | None = None,
               avoid_action: str | None = None, controls: list[dict] | None = None,
               blocked_actions: dict[str, int] | None = None, *, image: Path | None = None,
               history: list[dict] | None = None, recall=None) -> dict:
        started = time.perf_counter()
        self.last_recall = None
        builder = self._decision_builder(observation, memories, recent, goal, avoid_action,
                                         controls, blocked_actions, image=image, history=history, recall=recall)
        if recall is not None and self.cfg.history_limit:
            result = self._chat('decision_recall', DECISION_RECALL_SCHEMA, builder, tokens=self.cfg.decision_output_tokens)
        else:
            result = self._chat("decision", DECISION_SCHEMA, builder, tokens=self.cfg.decision_output_tokens)
        query = result.get('recall_query', '').strip()
        event_id = result.get('recall_event_id', 0)
        if recall is not None and self.cfg.history_limit and (query or event_id):
            recall_call = call_diagnostics(self.last_call)
            self._guard()
            found = recall(query, event_id or None)
            self._guard()
            self.last_recall = {'query': query, 'event_id': event_id or None,
                                'history': found.get('history', [])[:self.cfg.history_limit],
                                'memories': found.get('memories', [])[:self.cfg.memory_limit]}
            builder.history = [compact_history(e) for e in self.last_recall['history']]
            builder.memories = [compact_memory(m) for m in self.last_recall['memories']]
            builder.task += (' The one permitted archive search is now complete. Query: ' +
                             json.dumps(query) + '. Event ID: ' + str(event_id or None) +
                             '. Matching historical turns: ' + str(len(builder.history)) +
                             '. Matching learned memories: ' + str(len(builder.memories)) +
                             '. Choose the final action using this evidence and the current screen. '
                             'Do not emit recall_query or recall_event_id in the final decision. '
                             'You cannot search again in this turn. Do not invent missing results.')
            result = self._chat('decision', DECISION_SCHEMA, builder, tokens=self.cfg.decision_output_tokens)
            self.last_call['preceding_calls'] = [recall_call]
            self.last_call['history_search'] = {'query': query, 'event_id': event_id or None,
                'event_ids': [e['id'] for e in builder.history],
                'memory_ids': [m['id'] for m in builder.memories]}
            self.last_call['latency_seconds'] = round(time.perf_counter() - started, 4)
        # Recall requests are consumed internally; never reach controller validation.
        result.pop('recall_query', None)
        result.pop('recall_event_id', None)
        action, frames = result.get("action"), result.get("frames")
        if action not in BUTTONS | {"WAIT"} or type(frames) is not int or not 1 <= frames <= self.cfg.max_action_frames:
            self._invalid("Unsafe or invalid action")
        try:
            validate_sequence(result, self.cfg.max_sequence_presses)
        except ValueError as exc:
            self._invalid(str(exc))
        if not isinstance(result.get("purpose"), str) or not isinstance(result.get("commentary"), str):
            self._invalid("Incomplete decision")
        if conflict := decision_conflict(result):
            self._invalid(f"Contradictory controller proposal: {conflict}")
        return result

    def reflect(self, events: list[dict], known: list[dict], goal: str | None = None) -> dict:
        task = ("Consolidate durable lessons from tested outcomes and explicit readable in-game information. "
                "Prioritize instructions, mechanics, named places, goals, and story facts actually stated by the game. "
                "A completed readable page can support what the game explicitly says without repeated experiments; "
                "preserve its source and uncertainty instead of treating a character's statement as proven world truth. "
                "Do not infer facts from unfinished sentences. Do not store transient "
                "descriptions of the current screen, intro animation, or what happened in this batch as world memory. "
                "World memory should concern tested routes, interactions, effects, or mechanics. "
                "Self observations need at least three separate turn events showing a repeated tendency. "
                "Self items must concern Angie's own preference, habit, limitation, style, attitude, or "
                "strategic tendency, written in first person. Button functions and game mechanics are world "
                "knowledge, never self beliefs. "
                "Every world item must set action to the exact tested controller input, or an empty string "
                "for non-controller knowledge. Every item needs evidence event IDs from this batch. Use revisions with an existing ID "
                "when direct evidence corrects a known belief. An empty replacement deactivates it. "
                "Do not infer a stable personality trait from one weak event. Return empty arrays if evidence is weak. "
                "World entries must be typed world_state, episodic, semantic, or strategy. "
                "Only claim a button effect when cited turns show that exact controller button executed and the outcome supports it. "
                "Scope every learned control to the interface context shown in its cited turns. Repeated evidence "
                "in one interface strengthens that scoped claim; it does not establish a general button role. "
                "State the narrow observed effect, not an assumed confirm/cancel convention. "
                "NEXT and BACK are screen labels, not controller buttons. "
                "Return only memory deltas and a brief episode label; empty arrays are valid.")
        builder = ContextBuilder(self.system_prompt, task, memories=known,
                                 events=reflection_evidence(events), memory_limit=self.cfg.memory_limit,
                                 recent_limit=max(self.cfg.reflection_interval, self.cfg.recent_event_limit),
                                 observation=(events[-1].get("outcome") or events[-1].get("result")) if events else None,
                                 goal=goal)
        result = self._chat("reflection", REFLECT_SCHEMA, builder, tokens=self.cfg.reflection_output_tokens)
        if not isinstance(result.get("world"), list) or not isinstance(result.get("self"), list):
            self._invalid("Invalid reflection")
        return result
