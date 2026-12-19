"""Windows CLI for the local Angie loop."""
import argparse
import json
import msvcrt
import os
import shutil
import sqlite3
import socket
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from .config import Config
from .config import DATA
from .emulator import EmulatorClient, EmulatorError
from .memory import Memory, now, rom_identity
from .interaction import MENU_CONTEXTS, action_effect, interface_context, state_context, likely_loop
from .navigation import validate_navigation, transient_screen
from .temporal import stabilize, freshness, image_difference, ineffective_actions, returning_actions
from .model import ModelClient, ModelError
from .selection import track_selection
from .macros import InputPlan
from .name_entry import NameConfirmation
from .latency import ResultProposal, turn_timings
from .safety import AngieMutex, ServerManager, Watchdog, gpu_diagnostics
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("angie")


class Controls:
    def __init__(self, steps: int = 0, on_status=None, *, paused=False):
        self.paused = threading.Event()
        if paused:
            self.paused.set()
        self.stopped = threading.Event()
        self.safety_stop = threading.Event()
        self.shutdown_reason = None
        self.steps = steps
        self.lock = threading.Lock()
        self.on_status = on_status
        self.session_id = None
        self.reset_request = None
        self.resume_request = None
        self.input_generation = 0

    def boundary_pending(self):
        return any(request and request["status"] in {"queued", "running"}
                   for request in (self.reset_request, self.resume_request))

    def queue_session_resume(self, session_id):
        with self.lock:
            if self.stopped.is_set() or self.safety_stop.is_set():
                raise ValueError("Start Angie before continuing a run")
            if self.boundary_pending():
                raise ValueError("A run switch or memory reset is already pending")
            self.paused.set()
            self.steps = 0
            self.input_generation += 1
            self.resume_request = {"id": uuid.uuid4().hex, "session_id": session_id,
                                   "status": "queued", "result": None, "error": None}
            return dict(self.resume_request)

    def take_session_resume(self):
        with self.lock:
            if self.resume_request and self.resume_request["status"] == "queued":
                self.resume_request["status"] = "running"
                return self.resume_request

    def finish_session_resume(self, request, *, result=None, error=None):
        with self.lock:
            if self.resume_request is request:
                request.update(status="failed" if error else "complete", result=result, error=error)

    def session_resume_status(self):
        with self.lock:
            return dict(self.resume_request) if self.resume_request else None

    def queue_memory_reset(self, scope: str) -> dict:
        if scope not in {"learned", "session", "full"}:
            raise ValueError("Unknown memory reset scope")
        with self.lock:
            if self.stopped.is_set():
                raise ValueError("Angie is stopping; reset from standalone ui after it exits")
            if self.boundary_pending():
                raise ValueError("A run switch or memory reset is already pending")
            self.paused.set()
            self.steps = 0
            self.input_generation += 1
            self.reset_request = {"id": uuid.uuid4().hex, "scope": scope,
                                  "status": "queued", "result": None, "error": None}
            return dict(self.reset_request)

    def take_memory_reset(self) -> dict | None:
        with self.lock:
            if self.reset_request and self.reset_request["status"] == "queued":
                self.reset_request["status"] = "running"
                return self.reset_request
        return None

    def finish_memory_reset(self, request: dict, *, result: dict | None = None,
                            error: str | None = None) -> None:
        with self.lock:
            if self.reset_request is request:
                request["status"] = "failed" if error else "complete"
                request["result"] = result
                request["error"] = error

    def memory_reset_status(self) -> dict | None:
        with self.lock:
            return dict(self.reset_request) if self.reset_request else None

    def fail_pending_memory_reset(self) -> None:
        with self.lock:
            if self.resume_request and self.resume_request["status"] in {"queued", "running"}:
                self.resume_request.update(status="failed", error="Angie stopped before the run switch completed")
            if self.reset_request and self.reset_request["status"] in {"queued", "running"}:
                self.reset_request["status"] = "failed"
                self.reset_request["error"] = "Angie stopped before the reset completed"

    def command(self, key: str):
        with self.lock:
            if key == "p":
                self.input_generation += 1
                if self.safety_stop.is_set() or self.boundary_pending():
                    return "PAUSED"
                if self.paused.is_set():
                    self.paused.clear()
                    return "RUNNING"
                self.paused.set()
                return "PAUSED"
            if key == "s":
                self.input_generation += 1
                if self.safety_stop.is_set() or self.boundary_pending():
                    return "PAUSED"
                self.steps += 1
                self.paused.set()
                return "PAUSED"
            if key == "q":
                self.stopped.set()
                if self.reset_request and self.reset_request["status"] == "queued":
                    self.reset_request["status"] = "failed"
                    self.reset_request["error"] = "Angie stopped before the reset began"
                return "STOPPED"
        raise ValueError("Unknown control")

    def status(self) -> str:
        if self.stopped.is_set():
            return "STOPPED"
        return "PAUSED" if self.paused.is_set() else "RUNNING"

    def keys(self):
        while not self.stopped.is_set():
            if not msvcrt.kbhit():
                time.sleep(0.05)
                continue
            key = msvcrt.getwch().lower()
            if key in {"p", "s", "q"}:
                status = self.command(key)
                print({"p": status.title(), "s": "Single step queued", "q": "Stopping"}[key], flush=True)

    def wait_ready(self) -> tuple[bool, bool]:
        while not self.stopped.is_set():
            if self.on_status:
                self.on_status(self.status())
            with self.lock:
                if self.reset_request and self.reset_request["status"] == "queued":
                    return True, False
                if self.resume_request and self.resume_request["status"] == "queued":
                    return True, False
                if not self.paused.is_set() and not self.safety_stop.is_set():
                    return True, False
                if self.steps and not self.safety_stop.is_set():
                    self.steps -= 1
                    return True, True
            time.sleep(0.05)
        return False, False


def snapshot(image: Path, session_id: str, step_number: int, stage: str) -> str:
    target = DATA / "captures" / session_id / f"step-{step_number:06d}-{stage}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, target)
    return target.relative_to(DATA).as_posix()


def show(observation: dict, decision: dict, outcome: str | None = None):
    print("\nANGIE\n")
    print("Observation:", observation["summary"])
    print("Decision:", decision["action"], f"({decision['frames']} frames)")
    print("Purpose:", decision["purpose"])
    if decision["commentary"]:
        print("Commentary:", decision["commentary"])
    if outcome:
        print("Outcome:", outcome)
    print(flush=True)


def normalize_hold(decision: dict) -> dict:
    action = decision["action"]
    minimum = 6 if action in {"UP", "DOWN", "LEFT", "RIGHT"} else 2 if action != "WAIT" else 1
    return {**decision, "frames": max(minimum, decision["frames"])}


def memory_query(observation: dict, recent: list[dict]) -> str:
    """Use the current scene and recently tested controls to recall related beliefs."""
    actions = {action.get("action") for event in recent
               if isinstance(action := (event.get("executed_action") or event.get("decision")), dict)}
    return " ".join([str(observation.get(key, "")) for key in ("screen_type", "summary", "visible_text")]
                    + [f"Button {action}" for action in sorted(actions) if action])


def model_log(call: dict) -> dict:
    if os.getenv("ANGIE_TRACE_LOG") == "1":
        return dict(call)
    result = {key: value for key, value in call.items()
            if key not in {"raw_model_response", "raw_model_message", "parsed_response", "attempts"}}
    # Keep bounded failure excerpts even when full tracing is disabled, so a
    # truncated result can be diagnosed without reproducing the lost response.
    if call.get("attempts"):
        result["attempts"] = [{key: value for key, value in attempt.items()
                               if key != "raw_model_response"} for attempt in call["attempts"]]
    return result


def run(single: bool = False, with_ui: bool = False, ui_port: int = 8766, *, start_paused=True):
    cfg = Config()
    mutex = AngieMutex()
    if not mutex.acquire():
        logger.warning("Angie controller mutex already held; startup refused")
        print("Angie is already running (mutex Local\\RetroAgent.Angie.Controller). Exiting safely.", file=sys.stderr, flush=True)
        return 1
    logger.info("acquired Angie controller mutex")
    try:
        return _run_locked(cfg, single, with_ui, ui_port, start_paused=start_paused and not single)
    finally:
        mutex.release()


def _run_locked(cfg, single, with_ui, ui_port, *, start_paused=False):
    logger.info("Angie startup; context=%s parallel=%s", cfg.model_context_tokens, cfg.server_parallel)
    logger.info("GPU diagnostics: %s", gpu_diagnostics() or "unavailable")
    game_id = rom_identity()
    if game_id == "unknown":
        print("Angie requires exactly one .gba file in roms/ for game-isolated memory.", file=sys.stderr)
        return 1
    memory = Memory(game_id)
    model = ModelClient(cfg)
    server = ServerManager(cfg)
    model.server_pid = lambda: server.metadata.get("pid")
    model.emergency_shutdown = server.emergency_shutdown.is_set
    model.server_alive = server.is_alive
    watchdog = None
    session_id = memory.start_session()
    step_number = 0
    last_status = None
    bridge_status = "unknown"

    def record_status(status: str, force: bool = False):
        nonlocal last_status
        if status != last_status or force:
            memory.event("status", {"status": status, "model": "local",
                                    "bridge": bridge_status},
                         session_id=session_id, step_number=step_number)
            last_status = status

    controls = Controls(1 if single else 0, record_status, paused=start_paused)
    controls.session_id = session_id
    model.inference_guard = lambda: _check_inference(controls, server)
    model.recover_timeout = server.recover_timeout
    server.cancelled = lambda: controls.stopped.is_set() or controls.safety_stop.is_set()
    ui_server = None
    if with_ui:
        from .ui import start_server
        try:
            ui_server = start_server(port=ui_port, controls=controls, session_id=session_id)
        except OSError as exc:
            memory.close()
            print(f"Could not start local monitor: {exc}", file=sys.stderr)
            return 1
        print(f"Monitor: http://127.0.0.1:{ui_port}", flush=True)
    threading.Thread(target=controls.keys, daemon=True).start()
    print("ANGIE — p pause/resume, s single step, q stop, Ctrl+C stop", flush=True)
    previous = None
    completed = memory.completed_turn_count()
    needs_refresh = start_paused
    observation = None
    observation_call = None
    image_ref = None
    stale_retries = 0
    consecutive_waits = 0
    plan = InputPlan(cfg.max_sequence_presses)
    name_confirmation = NameConfirmation()
    plan_generation = controls.input_generation
    result_proposal = None
    bootstrap_seconds = 0
    record_status(controls.status())
    try:
        watchdog = Watchdog(cfg, lambda state: _handle_memory_emergency(state, controls, server),
                            lambda code: _handle_backend_exit(code, controls), server)
        watchdog.start()
        server.prepare()
        with EmulatorClient(cfg) as emulator:
            bridge_status = "connected"
            record_status(controls.status(), force=True)
            if not start_paused:
                bootstrap_started = time.perf_counter()
                input_capture = stabilize(emulator, cfg, bootstrap=True, cancelled=controls.stopped.is_set)
                memory.event("bootstrap", input_capture.diagnostics, session_id=session_id, step_number=1)
                image = input_capture.path
                image_captured_at = now()
                image_ref = snapshot(image, session_id, 1, "input")
                observation = model.observe(DATA / image_ref, [], None)
                observation_call = model_log(model.last_call)
                bootstrap_seconds = time.perf_counter() - bootstrap_started
                memory.event("observation", {"capture": image_ref, "capture_at": image_captured_at,
                                             "observation": observation, "observation_model": observation_call},
                             session_id=session_id, step_number=1)
            while True:
                ready, permitted_step = controls.wait_ready()
                if controls.input_generation != plan_generation:
                    result_proposal = None
                    needs_refresh = True
                    previous = observation = None
                if (controls.paused.is_set() or permitted_step
                        or controls.input_generation != plan_generation):
                    plan.clear()
                    name_confirmation.clear()
                plan_generation = controls.input_generation
                if not ready:
                    break
                resume_request = controls.take_session_resume()
                if resume_request:
                    plan.clear()
                    name_confirmation.clear()
                    try:
                        memory.validate_session(resume_request["session_id"])
                        old_session = session_id
                        record_status("PAUSED", force=True)
                        step_number = memory.resume_session(resume_request["session_id"])
                        session_id = controls.session_id = resume_request["session_id"]
                        previous = observation = observation_call = image_ref = None
                        stale_retries = consecutive_waits = 0
                        needs_refresh = True
                        completed = memory.completed_turn_count()
                        memory.event("session_resumed", {"previous_session_id": old_session,
                                     "game_state": "current", "status": "PAUSED"},
                                     session_id=session_id, step_number=step_number)
                        record_status("PAUSED", force=True)
                        controls.finish_session_resume(resume_request, result={"session_id": session_id,
                                                       "step_number": step_number, "status": "PAUSED"})
                    except (OSError, sqlite3.Error, ValueError) as exc:
                        controls.finish_session_resume(resume_request, error=str(exc))
                    continue
                reset_request = controls.take_memory_reset()
                if reset_request:
                    plan.clear()
                    name_confirmation.clear()
                    try:
                        reset_result = memory.reset(reset_request["scope"])
                        if reset_request["scope"] in {"session", "full"}:
                            session_id = memory.start_session()
                            controls.session_id = session_id
                            step_number = 0
                        previous = None
                        stale_retries = 0
                        consecutive_waits = 0
                        observation = None
                        observation_call = None
                        image_ref = None
                        needs_refresh = True
                        completed = 0
                        controls.paused.set()
                        record_status("PAUSED", force=True)
                        controls.finish_memory_reset(reset_request, result=reset_result)
                    except (OSError, sqlite3.Error, ValueError) as exc:
                        logger.exception("Memory reset failed")
                        controls.paused.set()
                        controls.finish_memory_reset(reset_request, error=str(exc))
                    continue
                cycle_started = time.perf_counter() - bootstrap_seconds
                bootstrap_seconds = 0
                if needs_refresh:
                    result_proposal = None
                    plan.clear()
                    input_capture = stabilize(emulator, cfg, bootstrap=observation is None,
                                              cancelled=controls.stopped.is_set,
                                              sample_animation=interface_context(observation) in MENU_CONTEXTS)
                    memory.event("stabilization", {"stage": "input", **input_capture.diagnostics},
                                 session_id=session_id, step_number=step_number + 1)
                    image = input_capture.path
                    image_captured_at = now()
                    image_ref = snapshot(image, session_id, step_number + 1, "input")
                    if observation is None:
                        observation = model.observe(DATA / image_ref, [], None)
                    else:
                        observation = model.observe(DATA / image_ref, memory.retrieve(
                            memory_query(observation, memory.recent_completed_turns(cfg.recent_event_limit)),
                            cfg.memory_limit, interface_context(observation), state_context(observation)), previous)
                    observation_call = model_log(model.last_call)
                    needs_refresh = False
                step_number += 1
                step_record = {"capture": image_ref, "capture_at": image_captured_at,
                               "observation": observation, "observation_model": observation_call,
                               "reasoning": None, "proposed_action": None,
                               "executed_action": None, "result_capture": None,
                               "reflection": None, "memory_writes": [], "memory_recalls": [],
                               "inference_latency_seconds": None, "action_latency_seconds": None,
                               "error": None, "raw_model_response": None,
                               "decision_model": None, "validation_result": None,
                               "bridge_request": None, "bridge_response": None}
                step_record.update({"observation_frame": input_capture.frame,
                                    "input_stabilization": input_capture.diagnostics,
                                    "causal_evidence_eligible": False, "result_model": None})
                recent = memory.recent_completed_turns(cfg.recent_event_limit)
                if input_capture.diagnostics["stable"] and not transient_screen(observation):
                    memory.learn_controls(observation)
                controls_for_game = memory.controls()
                blocked = memory.blocked_actions(observation)
                for action, count in ineffective_actions(input_capture, recent, cfg, DATA).items():
                    blocked[action] = max(count, blocked.get(action, 0))
                loop_recent = memory.recent_completed_turns(max(24, cfg.recent_event_limit))
                returning = returning_actions(input_capture, observation,
                    [event for event in loop_recent if event.get("session_id") == session_id], cfg, DATA)
                for action, count in returning.items():
                    blocked[action] = max(count, blocked.get(action, 0))
                memories = memory.retrieve(memory_query(observation, recent), cfg.memory_limit,
                                           interface_context(observation), state_context(observation))
                history_query = (memory.active_goal() or '') + ' ' + memory_query(observation, recent)
                history = memory.search_history(history_query, cfg.history_limit,
                                                exclude_ids=[e['id'] for e in recent])
                step_record['history_recalls'] = history
                step_record["memory_recalls"] = memories
                if memories or history:
                    memory.event("memory_recall", {"memories": memories, 'history': history},
                                 session_id=session_id, step_number=step_number)
                turn_persisted = False
                phase = "decision"
                try:
                    decision_kwargs = {"image": DATA / image_ref} if interface_context(observation) == "text_entry" else {}
                    def recall_archive(query, event_id):
                        _check_inference(controls, server)
                        found = {'history': memory.search_history(query, cfg.history_limit, event_id=event_id),
                                 'memories': memory.retrieve(query, cfg.memory_limit,
                                                            interface_context(observation), state_context(observation))}
                        step_record['history_recalls'] = found['history']
                        step_record['memory_recalls'] = found['memories']
                        memory.event('history_recall', {'query': query, 'event_id': event_id, **found},
                                     session_id=session_id, step_number=step_number)
                        return found
                    confirmation = name_confirmation.proposal(observation, stable=(
                        input_capture.diagnostics["stable"] and not transient_screen(observation)))
                    if confirmation:
                        plan.clear()
                        decision = confirmation
                        step_record["decision_model"] = {"source": "name_confirmation"}
                        step_record["reasoning"] = decision["reasoning"]
                        step_record["inference_latency_seconds"] = 0
                    elif plan.pending:
                        decision = plan.proposal()
                        step_record["decision_model"] = {"source": "sequence"}
                        step_record["reasoning"] = decision["reasoning"]
                        step_record["inference_latency_seconds"] = 0
                    elif (result_proposal is not None and result_proposal.matches(
                            session_id, step_number, input_capture.frame, plan_generation, observation)
                            and not result_proposal.decision.get('recall_query')
                            and not result_proposal.decision.get('recall_event_id')):
                        decision = dict(result_proposal.decision)
                        decision.pop('recall_query', None)
                        decision.pop('recall_event_id', None)
                        step_record['decision_model'] = {**result_proposal.model, 'reused': True,
                            'source_result_step': result_proposal.source_step}
                        step_record['reasoning'] = decision['reasoning']
                        step_record['inference_latency_seconds'] = 0
                        if not single and not permitted_step:
                            plan.start(decision)
                    else:
                        decision_recall = recall_archive
                        if (result_proposal is not None and result_proposal.matches(
                                session_id, step_number, input_capture.frame, plan_generation, observation)
                                and (result_proposal.decision.get('recall_query') or result_proposal.decision.get('recall_event_id'))):
                            query = result_proposal.decision.get('recall_query', '')
                            recalled = recall_archive(query, result_proposal.decision.get('recall_event_id') or None)
                            history, memories = recalled['history'], recalled['memories']
                            decision_recall = None  # The combined proposal already used its one search.
                            step_record['combined_recall'] = {'query': query,
                                'event_id': result_proposal.decision.get('recall_event_id')}
                        decision = model.decide(observation, memories, memory.recent_decision_events(cfg.recent_event_limit), memory.active_goal(),
                                                None, controls_for_game, blocked, history=history,
                                                recall=decision_recall, **decision_kwargs)
                        step_record["decision_model"] = model_log(model.last_call)
                        step_record["raw_model_response"] = model.last_call.get("raw_model_response") if os.getenv("ANGIE_TRACE_LOG") == "1" else None
                        step_record["reasoning"] = model.last_call.get("reasoning")
                        step_record["inference_latency_seconds"] = model.last_call.get("latency_seconds")
                        if not single and not permitted_step:
                            plan.start(decision)
                    result_proposal = None
                    if plan.pending:
                        step_record["macro"] = plan.metadata()
                    step_record["proposed_action"] = dict(decision)
                    proposal = decision
                    # Validate the input that will actually be sent, not only the proposal.
                    for _ in range(12):
                        decision = normalize_hold(validate_navigation(observation, proposal, controls_for_game, blocked,
                            visual_transient=not input_capture.diagnostics["stable"],
                            wait_count=consecutive_waits, max_waits=cfg.max_consecutive_waits,
                            name_confirmation=bool(confirmation)))
                        if not likely_loop(observation, decision,
                                           [event for event in recent if event.get("session_id") == session_id]):
                            break
                        blocked[decision["action"]] = max(2, blocked.get(decision["action"], 0))
                    else:
                        raise ValueError("No action survived navigation and loop validation")
                    if decision["action"] != proposal["action"]:
                        plan.clear()
                    if controls.input_generation != plan_generation:
                        plan.clear()
                    # A proposed sequence is a plan, never an executed input.
                    decision = {key: value for key, value in decision.items() if key != "sequence"}
                    if blocked:
                        step_record["loop_guard"] = {"blocked_actions": blocked,
                                                     "returning_actions": returning,
                                                     "reason": "repeated return to the same screen" if returning else "unchanged state action evidence"}
                    step_record["validation_result"] = {"ok": True, "action": decision["action"],
                                                        "frames": decision["frames"],
                                                        "proposed_action": proposal["action"],
                                                        "overridden": decision["action"] != proposal["action"]}
                    memory.event("decision", {"capture": image_ref, "observation": observation,
                                              "reasoning": step_record["reasoning"],
                                              "proposed_action": step_record["proposed_action"],
                                              "validated_action": decision,
                                              "validation_result": step_record["validation_result"],
                                              "blocked_actions": blocked,
                                              "decision_model": step_record["decision_model"]},
                                 session_id=session_id, step_number=step_number)
                    if controls.stopped.is_set():
                        step_record["error"] = {"stage": "control", "message": "Stopped before input"}
                        memory.event("turn", step_record, session_id=session_id, step_number=step_number)
                        break
                    # A pause during model inference takes effect before input is sent.
                    if controls.safety_stop.is_set() or (controls.paused.is_set() and not permitted_step):
                        plan.clear()
                        step_record["error"] = {"stage": "control", "message": "Paused before input"}
                        memory.event("turn", step_record, session_id=session_id, step_number=step_number)
                        needs_refresh = True
                        continue
                    show(observation, decision)
                    # Last operation before input: compare against the immutable decision image.
                    phase = "freshness"
                    current_capture, fresh = freshness(emulator, input_capture, cfg, observation, decision)
                    step_record.update(fresh)
                    # WAIT sends no button, so changed pixels cannot misdirect it.
                    # Keep the real freshness result for diagnostics and learning.
                    step_record["wait_freshness_bypassed"] = (
                        decision["action"] == "WAIT" and not fresh["input_fresh"])
                    if not fresh["input_fresh"] and decision["action"] != "WAIT":
                        plan.clear()
                        stale_retries += 1
                        stale_ref = snapshot(current_capture.path, session_id, step_number, "stale")
                        memory.event("stale_decision", {**fresh, "discarded_action": decision,
                            "capture": image_ref, "current_capture": stale_ref,
                            "stale_decision": True, "causal_evidence_eligible": False,
                            "input_sent": False, "executed_action": None,
                            "reason": "Screen changed during inference; proposed input was discarded and never sent",
                            "retry": stale_retries}, session_id=session_id, step_number=step_number)
                        needs_refresh = True
                        # Continuous runs refresh indefinitely by default.
                        # One-shot commands still finish after a bounded attempt.
                        stale_limit = cfg.max_stale_retries or (3 if single else 0)
                        if stale_limit and stale_retries >= stale_limit:
                            controls.paused.set()
                            memory.event("freshness_failsafe", {"status": "PAUSED", "retries": stale_retries},
                                         session_id=session_id, step_number=step_number)
                            record_status("PAUSED", force=True)
                            stale_retries = 0
                            if single:
                                break
                        elif permitted_step:
                            with controls.lock:
                                controls.steps += 1
                        continue
                    if controls.stopped.is_set() or controls.safety_stop.is_set() or (controls.paused.is_set() and not permitted_step):
                        plan.clear()
                        memory.event("decision_cancelled", {"reason": "Stopped or paused before input",
                            "discarded_action": decision, "capture": image_ref,
                            "input_sent": False, "executed_action": None,
                            "causal_evidence_eligible": False}, session_id=session_id, step_number=step_number)
                        needs_refresh = True
                        continue
                    action_started = time.perf_counter()
                    request_text = (f"WAIT {decision['frames']}" if decision["action"] == "WAIT"
                                    else f"PRESS {decision['action']} {decision['frames']}")
                    step_record["bridge_request"] = request_text
                    phase = "input"
                    frame = emulator.act(decision["action"], decision["frames"])
                    stale_retries = 0
                    consecutive_waits = consecutive_waits + 1 if decision["action"] == "WAIT" else 0
                    step_record.update({"action_execution_frame": current_capture.frame,
                                        "action_completed_frame": frame, "stale_decision": False})
                    step_record["executed_action"] = dict(decision)
                    step_record["bridge_response"] = f"OK {frame}"
                    step_record["frame"] = frame
                    memory.event("action_executed", {"decision": decision,
                                                     "bridge_request": request_text,
                                                     "bridge_response": step_record["bridge_response"],
                                                     "capture": image_ref},
                                 session_id=session_id, step_number=step_number)
                    stabilize_started = time.perf_counter()
                    result_capture = stabilize(emulator, cfg, cancelled=controls.stopped.is_set,
                                               sample_animation=interface_context(observation) in MENU_CONTEXTS)
                    step_record['post_action_stabilization_seconds'] = round(time.perf_counter() - stabilize_started, 4)
                    image = result_capture.path
                    result_captured_at = now()
                    result_ref = snapshot(image, session_id, step_number, "result")
                    phase = "result_observation"
                    step_record.update({"result_capture_frame": result_capture.frame,
                                        "result_capture": result_ref,
                                        "result_capture_at": result_captured_at,
                                        "result_stable": result_capture.diagnostics["stable"],
                                        "post_action_stabilization": result_capture.diagnostics})
                    if (cfg.combined_inference and not single and not permitted_step
                            and (not plan.pending or plan.index + 1 == len(plan.buttons))
                            and decision['action'] != 'START'
                            and not controls.paused.is_set()):
                        next_observation, next_decision = model.observe_decide(DATA / result_ref, memories,
                            memory.recent_decision_events(cfg.recent_event_limit), memory.active_goal(),
                            memory.controls(), blocked, history=history,
                            previous={'session_id': session_id, 'step_number': step_number,
                                      'observation': observation, 'executed_action': decision,
                                      'capture': str(DATA / image_ref),
                                      'result_capture': result_ref, 'result_frame': result_capture.frame})
                        if next_decision is not None:
                            result_proposal = ResultProposal.bind(session_id, step_number, result_capture.frame,
                                plan_generation, next_observation, next_decision, model_log(model.last_call))
                    else:
                        next_observation = model.observe(DATA / result_ref, memories, {"observation": observation,
                                                                                "capture": str(DATA / image_ref),
                                                                                "action": decision}, "result_observation")
                    step_record["action_latency_seconds"] = round(time.perf_counter() - action_started, 4)
                    step_record["result_capture"] = result_ref
                    step_record["result_capture_at"] = result_captured_at
                    step_record["result_model"] = model_log(model.last_call)
                    visual_delta = image_difference(input_capture.image, result_capture.image)
                    next_observation, selection_log = track_selection(
                        observation, next_observation, decision,
                        input_capture.native_image, result_capture.native_image,
                        DATA / image_ref, DATA / result_ref,
                        lambda first, second: model.verify_selection(first, second),
                        stable=(fresh["input_fresh"] and input_capture.diagnostics["stable"]
                                and result_capture.diagnostics["stable"]
                                and not transient_screen(observation)
                                and not transient_screen(next_observation)))
                    step_record["selection_tracking"] = selection_log
                    if selection_log.get("verification_requested"):
                        step_record["selection_model"] = model_log(model.last_call)
                    if (selection_log.get("failure_kind") in {"timeout", "connection_error", "recovery_failed", "cancelled", "backend_exit"}
                            or (selection_log.get("error") and model.last_call.get("recovery_retry_occurred"))):
                        phase = "selection_verification"
                        step_record["uncertain_result"] = next_observation
                        raise ModelError(selection_log["error"], kind=selection_log["failure_kind"])
                    effect = action_effect(observation, next_observation, decision, visual_delta,
                                           cfg.image_stability_threshold)
                    if (not input_capture.diagnostics["stable"] or not result_capture.diagnostics["stable"]
                            or transient_screen(observation) or transient_screen(next_observation)):
                        effect["progress"] = False
                    step_record.update(effect)
                    plan.advance(observation, next_observation, proposal, decision,
                                 progress=effect["progress"],
                                 stable=(input_capture.diagnostics["stable"]
                                         and result_capture.diagnostics["stable"]
                                         and not transient_screen(observation)
                                         and not transient_screen(next_observation)))
                    name_confirmation.observe(observation, next_observation, decision,
                        fresh=fresh["input_fresh"], stable=(input_capture.diagnostics["stable"]
                            and result_capture.diagnostics["stable"]
                            and not transient_screen(observation)
                            and not transient_screen(next_observation)))
                    if controls.input_generation != plan_generation:
                        plan.clear()
                        name_confirmation.clear()
                    if step_record.get("macro"):
                        step_record["macro"]["remaining"] = plan.buttons[plan.index:]
                    step_record.update({"visual_difference": round(visual_delta, 6),
                        "causal_evidence_eligible": (fresh["input_fresh"]
                            and input_capture.diagnostics["stable"] and result_capture.diagnostics["stable"]
                            and not transient_screen(observation) and not transient_screen(next_observation)
                            and effect["observed_effect"] not in {"observation_reclassified", "selection_moved_unknown", "selection_uncertain"}
                            and (next_observation.get("selection_tracking") or {}).get("previous_label_matches", True)
                            and decision["action"] != "WAIT")})
                    logger.info("interface_context=%s action=%s observed_effect=%s progress=%s",
                                effect["interface_context"], effect["action"], effect["observed_effect"], effect["progress"])
                    # Retain legacy keys for reflection and existing CLI consumers.
                    step_record.update({"decision": decision, "outcome": next_observation})
                    step_record['latency'] = turn_timings(step_record, cycle_started)
                    outcome = next_observation["summary"]
                    event_id = memory.event("turn", step_record, session_id=session_id, step_number=step_number)
                    turn_persisted = True
                    print("Outcome:", outcome, f"[event {event_id}]", flush=True)
                    previous = {"observation": observation, "decision": decision}
                    observation = next_observation
                    observation_call = {**step_record['result_model'], 'reused': True}
                    input_capture = result_capture
                    needs_refresh = bool(selection_log.get("label_conflict") or
                                         next_observation.get("selection_status") in {"moved_unknown", "uncertain"})
                    image_ref = snapshot(image, session_id, step_number + 1, "input")
                    image_captured_at = result_captured_at
                    completed += 1
                    reflection_seconds = 0
                    reflection_call = {}
                    if completed % cfg.reflection_interval == 0:
                        reflection_started = time.perf_counter()
                        phase = "reflection"
                        batch = memory.recent_completed_turns(cfg.reflection_interval)
                        try:
                            reflection_memories = memory.retrieve(memory_query(observation, batch), cfg.memory_limit,
                                                                  interface_context(observation), state_context(observation))
                            reflection = model.reflect(batch, reflection_memories, memory.active_goal())
                            reflection_call = model_log(model.last_call)
                            counts = memory.consolidate(reflection, {e["id"] for e in batch})
                            memory.event("reflection", {"episode": reflection.get("episode", ""),
                                                        "reflection": reflection, "model": reflection_call,
                                                        "world_count": counts[0], "self_count": counts[1],
                                                        "memory_writes": memory.last_memory_activity},
                                         session_id=session_id, step_number=step_number)
                            print(f"Memory: {counts[0]} world, {counts[1]} self", flush=True)
                            # Consolidation may revise the goal or controller evidence.
                            result_proposal = None
                        except ModelError as exc:
                            if (exc.kind in {"timeout", "connection_error", "recovery_failed", "cancelled", "backend_exit", "emergency_shutdown"}
                                    or model.last_call.get("recovery_retry_occurred")):
                                raise
                            memory.event("error", {"stage": "reflection", "message": str(exc),
                                                   "model": model_log(model.last_call)},
                                         session_id=session_id, step_number=step_number)
                            label = "Reflection stopped for memory safety" if exc.kind == "emergency_shutdown" else "Reflection failed; continuing"
                            print(f"{label}: {exc}", flush=True)
                        finally:
                            reflection_seconds = round(time.perf_counter() - reflection_started, 4)
                            reflection_call = model_log(model.last_call)
                    memory.event('action_cycle', {'physical_action': decision['action'] != 'WAIT',
                        'action': decision['action'], **turn_timings({**step_record,
                            'reflection_model': reflection_call}, cycle_started),
                        'reflection_seconds': reflection_seconds, 'reflection_model': reflection_call},
                        session_id=session_id, step_number=step_number)
                    if single:
                        break
                except (ModelError, ValueError, EmulatorError, OSError, socket.timeout) as exc:
                    result_proposal = None
                    plan.clear()
                    name_confirmation.clear()
                    if not server.emergency_shutdown.is_set() and server.owned and server.process and server.process.poll() is not None:
                        logger.error("Angie-owned llama-server exited with code %s; automatic restart disabled", server.process.returncode)
                        controls.safety_stop.set()
                    if isinstance(exc, (EmulatorError, OSError, socket.timeout)):
                        bridge_status = "disconnected"
                    step_record["error"] = {"stage": phase, "message": str(exc)}
                    if phase == "result_observation" and step_record["result_model"] is None:
                        step_record["result_model"] = model_log(model.last_call)
                    if step_record["validation_result"] is None:
                        step_record["validation_result"] = {"ok": False, "message": str(exc)}
                    if not step_record["decision_model"]:
                        step_record["decision_model"] = model_log(model.last_call)
                        step_record["raw_model_response"] = model.last_call.get("raw_model_response") if os.getenv("ANGIE_TRACE_LOG") == "1" else None
                        step_record["reasoning"] = model.last_call.get("reasoning")
                        step_record["inference_latency_seconds"] = model.last_call.get("latency_seconds")
                    if not turn_persisted:
                        memory.event("turn", step_record, session_id=session_id, step_number=step_number)
                    memory.event("error", step_record["error"], session_id=session_id, step_number=step_number)
                    needs_refresh = True
                    controls.paused.set()
                    record_status("PAUSED", force=True)
                    label = "Paused for memory safety" if getattr(exc, "kind", None) == "emergency_shutdown" else "Paused after model error"
                    print(f"{label}: {exc}", flush=True)
    except (OSError, socket.timeout, RuntimeError, ModelError, EmulatorError) as exc:
        bridge_status = "disconnected"
        memory.event("error", {"stage": "runtime", "message": str(exc),
                               "raw_model_response": model.last_call.get("raw_model_response"),
                               "capture": image_ref}, session_id=session_id, step_number=step_number)
        memory.event("status", {"status": "ERROR", "message": str(exc)},
                     session_id=session_id, step_number=step_number)
        last_status = "ERROR"
        print(f"Angie stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopping Angie", flush=True)
    finally:
        if watchdog:
            watchdog.stop()
            watchdog.join(timeout=1)
        server.stop()
        logger.info("Angie shutdown")
        controls.stopped.set()
        controls.fail_pending_memory_reset()
        bridge_status = "disconnected"
        if last_status != "ERROR":
            record_status("STOPPED")
        if ui_server:
            ui_server.shutdown()
            ui_server.server_close()
        memory.close()
    return 0


def _handle_memory_emergency(state, controls, server):
    controls.shutdown_reason = "emergency_shutdown"
    if server.owned and server.process:
        server.emergency_shutdown.set()
    message = ("critical memory pressure: " + state.concise() if state else
               "memory watchdog unavailable for consecutive samples")
    message += "; inference paused"
    logger.critical(message)
    controls.safety_stop.set()
    controls.paused.set()
    server.emergency_stop()


def _handle_backend_exit(code, controls):
    controls.shutdown_reason = "backend_exit"
    logger.error("Angie-owned llama-server exited with code %s; inference paused; automatic restart disabled", code)
    controls.safety_stop.set()
    controls.paused.set()


def _check_inference(controls, server):
    if controls.safety_stop.is_set():
        raise ModelError("inference disabled by safety stop; restart Angie explicitly",
                         kind=controls.shutdown_reason or ("emergency_shutdown" if server.emergency_shutdown.is_set() else "backend_exit"))
    if controls.stopped.is_set():
        raise ModelError("inference cancelled by user stop", kind="cancelled")
    process = server.process
    if (server.owned and process and process.poll() is not None
            and process is server.process and not server.recovering.is_set()):
        controls.safety_stop.set()
        controls.paused.set()
        raise ModelError("Angie-owned llama-server exited; automatic restart disabled", kind="backend_exit")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="angie")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="continuous play with keyboard controls")
    run_parser.add_argument("--ui", action="store_true", help="serve the local monitor during play")
    run_parser.add_argument("--ui-port", type=int, default=8766)
    startup = run_parser.add_mutually_exclusive_group()
    startup.add_argument("--paused", action="store_true", help="start paused (default)")
    startup.add_argument("--autoplay", action="store_true", help="start playing immediately")
    sub.add_parser("step", help="perform one observe/decide/action/outcome turn")
    ui_parser = sub.add_parser("ui", help="inspect persisted sessions without running Angie")
    ui_parser.add_argument("--port", type=int, default=8766)
    memory_parser = sub.add_parser("memory", help="inspect or reset learned and session memory")
    memory_sub = memory_parser.add_subparsers(dest="memory_command")
    memory_sub.add_parser("status", help="show current memory counts and reset boundary")
    search_parser = memory_sub.add_parser('search', help='recall completed turns across sessions in the current game/epoch')
    search_parser.add_argument('query', nargs='?', default='')
    search_parser.add_argument('--event-id', type=int)
    search_parser.add_argument('--after', help='inclusive ISO date/time, UTC when no timezone is supplied')
    search_parser.add_argument('--before', help='exclusive ISO date/time, UTC when no timezone is supplied')
    search_parser.add_argument('--limit', type=int, default=4)
    reset_parser = memory_sub.add_parser("reset", help="reset learned, session, or all memory")
    reset_parser.add_argument("scope", choices=("learned", "session", "full"))
    reset_parser.add_argument("--yes", action="store_true", help="confirm noninteractively")
    sub.add_parser("events", help="show recent events")
    sub.add_parser("check", help="check local server and bridge")
    args = parser.parse_args()
    if args.command in {"run", "step"}:
        return run(args.command == "step", getattr(args, "ui", False), getattr(args, "ui_port", 8766),
                   start_paused=not getattr(args, "autoplay", False))
    if args.command == "ui":
        from .ui import serve_forever
        return serve_forever(port=args.port)
    if args.command == "check":
        cfg = Config()
        print("llama-server:", "ready" if ModelClient(cfg).health() else "unavailable")
        try:
            with EmulatorClient(cfg) as emulator:
                print("mGBA bridge: ready, frame", emulator.status())
                print("capture:", emulator.capture())
        except (OSError, EmulatorError) as exc:
            print("mGBA bridge: unavailable:", exc)
            return 1
        return 0
    if args.command == "memory" and args.memory_command == "reset":
        mutex = AngieMutex()
        if not mutex.acquire():
            print("Stop Angie before resetting memory; controller mutex is held.", file=sys.stderr)
            return 1
        try:
            if not args.yes:
                try:
                    answer = input(f"Reset Angie {args.scope} memory? Type RESET to continue: ")
                except EOFError:
                    print("Use --yes for a noninteractive reset.", file=sys.stderr)
                    return 1
                if answer != "RESET":
                    print("Cancelled.")
                    return 1
            memory = Memory(rom_identity())
            try:
                print(json.dumps(memory.reset(args.scope), indent=2, ensure_ascii=False))
            finally:
                memory.close()
            return 0
        finally:
            mutex.release()
    memory = Memory(rom_identity())
    try:
        if args.command == "events":
            print(json.dumps(memory.recent(20), indent=2, ensure_ascii=False))
        elif args.command == "memory" and args.memory_command == "status":
            print(json.dumps(memory.status(), indent=2, ensure_ascii=False))
        elif args.command == 'memory' and args.memory_command == 'search':
            def boundary(value):
                if not value:
                    return None
                parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone.utc).isoformat()
            try:
                after, before = boundary(args.after), boundary(args.before)
            except ValueError:
                parser.error('History dates must be ISO dates/times, such as 2026-09-29')
            if not 1 <= args.limit <= 12 or (args.event_id is not None and args.event_id <= 0):
                parser.error('Use a positive event ID and a result limit from 1 to 12')
            if after and before and after >= before:
                parser.error('--after must be earlier than --before')
            print(json.dumps({'history': memory.search_history(args.query, args.limit,
                event_id=args.event_id, after=after, before=before),
                'memories': memory.retrieve(args.query, min(args.limit, 8))
                            if not (args.event_id or after or before) else [],
                'memory_epoch': memory.epoch, 'game_id': memory.game_id}, indent=2, ensure_ascii=False))
        else:
            for table in ("memories", "self_beliefs"):
                print(table.upper())
                where = " AND game_id=?" if table == "memories" else ""
                params = (memory.epoch, memory.game_id) if table == "memories" else (memory.epoch,)
                rows = memory.db.execute(f"SELECT * FROM {table} WHERE active=1 AND memory_epoch=?{where} ORDER BY id DESC LIMIT 50", params)
                for row in rows:
                    print(json.dumps(dict(row), ensure_ascii=False))
    finally:
        memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
