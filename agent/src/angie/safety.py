"""Runtime safety for controller and local llama-server ownership."""
from dataclasses import dataclass
import ctypes
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib import request

logger = logging.getLogger("angie.safety")
GIB = 1024 ** 3


@dataclass(frozen=True)
class MemoryState:
    total_ram: int
    available_ram: int
    commit_used: int
    commit_limit: int

    @property
    def commit_headroom(self):
        return max(0, self.commit_limit - self.commit_used)

    @property
    def commit_percent(self):
        return (self.commit_used / self.commit_limit * 100) if self.commit_limit else 0.0

    def concise(self):
        return (f"RAM {self.available_ram / GIB:.1f}/{self.total_ram / GIB:.1f} GiB free/total; "
                f"commit {self.commit_used / GIB:.1f}/{self.commit_limit / GIB:.1f} GiB "
                f"({self.commit_percent:.1f}%), headroom {self.commit_headroom / GIB:.1f} GiB")


def memory_state() -> MemoryState:
    if os.name != "nt":
        raise OSError("Windows commit accounting is required for backend startup")
    class Status(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("commit_total", ctypes.c_size_t),
                    ("commit_limit", ctypes.c_size_t), ("commit_peak", ctypes.c_size_t),
                    ("phys_total", ctypes.c_size_t), ("phys_avail", ctypes.c_size_t),
                    ("system_cache", ctypes.c_size_t), ("kernel_total", ctypes.c_size_t),
                    ("kernel_paged", ctypes.c_size_t), ("kernel_nonpaged", ctypes.c_size_t),
                    ("page_size", ctypes.c_size_t), ("handles", ctypes.c_ulong),
                    ("processes", ctypes.c_ulong), ("threads", ctypes.c_ulong)]
    s = Status(); s.cb = ctypes.sizeof(Status)
    performance_info = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    performance_info.argtypes = [ctypes.POINTER(Status), ctypes.c_ulong]
    if not performance_info(ctypes.byref(s), ctypes.sizeof(s)):
        raise OSError("GetPerformanceInfo failed")
    size = s.page_size or 4096
    return MemoryState(s.phys_total * size, s.phys_avail * size, s.commit_total * size, s.commit_limit * size)


def process_memory(pid):
    """Private committed bytes and working set, without a psutil dependency."""
    if not pid or os.name != "nt":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        raise OSError(ctypes.get_last_error(), "OpenProcess failed")
    try:
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        probe = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        probe.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        if not probe(handle, ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return {"pid": pid, "private_bytes": counters.private,
                "working_set": counters.working_set, "page_faults": counters.faults}
    finally:
        kernel.CloseHandle(handle)


def log_memory(phase, inference_type, server_pid=None, **details):
    """Diagnostic failure must never interrupt inference or emergency shutdown."""
    values = {"phase": phase, "inference_type": inference_type, "server_pid": server_pid,
              "sampled_at": time.time(), **details}
    try:
        state = memory_state()
        values.update(available_ram=state.available_ram, total_ram=state.total_ram,
                      system_commit=state.commit_used, commit_limit=state.commit_limit,
                      commit_percent=round(state.commit_percent, 2),
                      commit_headroom=state.commit_headroom)
    except Exception as exc:
        values["system_error"] = type(exc).__name__
    for name, pid in (("python", os.getpid()), ("llama", server_pid)):
        try:
            values[name] = process_memory(pid)
        except Exception as exc:
            values[name] = {"pid": pid, "error": type(exc).__name__}
    logger.info("memory %s", json.dumps(values, sort_keys=True))
    return values


def host_cache_arguments(executable):
    """Fail closed on older builds instead of silently retaining an unbounded cache."""
    help_text = subprocess.check_output([executable, "--help"], text=True,
                                        stderr=subprocess.STDOUT, timeout=10)
    required = ("--cache-ram", "--no-cache-idle-slots")
    if not all(flag in help_text for flag in required):
        raise RuntimeError("llama-server lacks required host-cache controls; update the bundled build")
    return ["--cache-ram", "0", "--no-cache-idle-slots"]


def profile_arguments(cfg):
    """Explicit tested allocation controls; do not let auto-fit change the profile."""
    args = ["--flash-attn", "on", "--cache-type-k", cfg.server_cache_type,
            "--cache-type-v", cfg.server_cache_type, "--ubatch-size", str(cfg.server_ubatch),
            "--batch-size", "2048", "--threads", str(cfg.server_threads), "--fit", "off",
            "--no-context-shift",
            "--mmproj-offload" if cfg.server_mmproj_offload else "--no-mmproj-offload"]
    if cfg.server_cpu_moe or cfg.server_cpu_moe_layers:
        # Mapped experts remain pageable; avoid pinning a ~20 GiB model in RAM.
        # Recurrent-state checkpoints otherwise retain additional host memory.
        args += (["--cpu-moe"] if cfg.server_cpu_moe else
                 ["--n-cpu-moe", str(cfg.server_cpu_moe_layers)])
        args += ["--load-mode", cfg.server_load_mode, "--ctx-checkpoints", "0"]
    elif cfg.server_load_mode != "mmap":
        args += ["--load-mode", cfg.server_load_mode]
    if cfg.server_threads_batch:
        args += ["--threads-batch", str(cfg.server_threads_batch)]
    if cfg.server_image_max_tokens:
        args += ["--image-max-tokens", str(cfg.server_image_max_tokens)]
    if cfg.server_log_verbosity != 3:
        args += ["--verbosity", str(cfg.server_log_verbosity)]
    return args


def verify_offload_support(cfg):
    required = []
    if cfg.server_cpu_moe or cfg.server_cpu_moe_layers:
        required += ["--cpu-moe" if cfg.server_cpu_moe else "--n-cpu-moe", "--load-mode", "--ctx-checkpoints"]
    if cfg.server_load_mode != "mmap":
        required += ["--load-mode"]
    if cfg.server_threads_batch:
        required += ["--threads-batch"]
    if cfg.server_image_max_tokens:
        required += ["--image-max-tokens"]
    if cfg.server_log_verbosity != 3:
        required += ["--verbosity"]
    if not required:
        return
    help_text = subprocess.check_output([cfg.server_executable, "--help"], text=True,
                                        stderr=subprocess.STDOUT, timeout=10)
    missing = [flag for flag in required if not re.search(re.escape(flag) + r'(?=\s|,|$)', help_text)]
    if missing:
        raise RuntimeError("llama-server lacks required CPU MoE/mmap/checkpoint or optional controls: " + ", ".join(missing))


def limit_working_set(process, maximum_gib):
    """Bound resident RAM of our child, allowing mapped weights to be paged out.

    This is not a commit limit. The system commit watchdog remains necessary.
    Windows API failure is fatal for a profile that requires this protection.
    """
    if os.name != 'nt':
        raise OSError('Windows working-set control is required for this profile')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    setter = kernel.SetProcessWorkingSetSizeEx
    setter.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
    setter.restype = ctypes.c_int
    # Soft minimum, hard maximum; never pin pages or cap allocations/commit.
    if not setter(ctypes.c_void_p(process._handle), 1024**2, int(maximum_gib * GIB), 0x00000006):
        raise OSError(ctypes.get_last_error(), 'SetProcessWorkingSetSizeEx failed')
    logger.info('owned llama-server PID %s resident RAM limited to %.2f GiB', process.pid, maximum_gib)


def gpu_diagnostics():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free",
                                       "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL,
                                      timeout=3)
        rows = []
        for line in out.splitlines():
            name, total, used, free = [x.strip() for x in line.split(",", 3)]
            rows.append({"name": name, "total_vram_mib": int(total), "used_vram_mib": int(used), "free_vram_mib": int(free)})
        return rows
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def gpu_process_memory(pid):
    """Best-effort WDDM dedicated/shared allocations for our owned backend."""
    if not pid or os.name != 'nt':
        return []
    script = ('Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory '
              '-ErrorAction Stop | Where-Object { $_.Name -like "pid_' + str(int(pid)) +
              '_*" } | Select-Object Name,DedicatedUsage,SharedUsage,TotalCommitted | ConvertTo-Json -Compress')
    try:
        raw = subprocess.check_output(['powershell', '-NoProfile', '-Command', script],
            text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
        data = json.loads(raw) if raw else []
        return data if isinstance(data, list) else [data]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


class AngieMutex:
    name = "Local\\RetroAgent.Angie.Controller"
    _fallback_lock = threading.Lock()
    def __init__(self): self.handle = None
    def acquire(self):
        if os.name != "nt":
            self.handle = self._fallback_lock
            acquired = self.handle.acquire(False)
            if not acquired: self.handle = None
            return acquired
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        kernel.CreateMutexW.restype = ctypes.c_void_p
        handle = kernel.CreateMutexW(None, True, self.name)
        last_error = ctypes.get_last_error()
        if not handle:
            raise OSError(last_error, "CreateMutexW failed")
        if last_error == 183:
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle(handle)
            return False
        self.handle = handle
        return True
    def release(self):
        if not self.handle: return
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.ReleaseMutex.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.ReleaseMutex(self.handle)
            kernel.CloseHandle(self.handle)
        else: self.handle.release()
        self.handle = None


@dataclass
class ServerProcess:
    pid: int
    executable: str = ""
    command_line: str = ""


def discover_servers():
    if os.name != "nt": return []
    # Toolhelp lists PIDs without relying on WMI/CIM permissions.
    class Entry(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("usage", ctypes.c_ulong), ("pid", ctypes.c_ulong),
                    ("heap", ctypes.c_void_p), ("module", ctypes.c_ulong), ("threads", ctypes.c_ulong),
                    ("parent", ctypes.c_ulong), ("priority", ctypes.c_long), ("flags", ctypes.c_ulong),
                    ("name", ctypes.c_wchar * 260)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
    kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(), "cannot enumerate Windows processes")
    found = []
    try:
        entry = Entry(); entry.size = ctypes.sizeof(Entry)
        if not kernel.Process32FirstW(snapshot, ctypes.byref(entry)):
            raise OSError(ctypes.get_last_error(), "cannot read Windows process list")
        while True:
            if entry.name.lower() == "llama-server.exe":
                found.append(ServerProcess(entry.pid))
            if not kernel.Process32NextW(snapshot, ctypes.byref(entry)):
                if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                    raise OSError(ctypes.get_last_error(), "process list changed during enumeration")
                break
    finally:
        kernel.CloseHandle(snapshot)
    if found:
        ps = 'Get-CimInstance Win32_Process -Filter "Name=\'llama-server.exe\'" -ErrorAction Stop | Select-Object ProcessId,ExecutablePath,CommandLine | ConvertTo-Json -Compress'
        try:
            raw = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True,
                                          stderr=subprocess.DEVNULL, timeout=5).strip()
            data = json.loads(raw) if raw else []
            by_pid = {int(x["ProcessId"]): x for x in (data if isinstance(data, list) else [data])}
            for p in found:
                info = by_pid.get(p.pid, {})
                p.executable = info.get("ExecutablePath") or ""
                p.command_line = info.get("CommandLine") or ""
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            logger.warning("llama-server command lines unavailable; adoption will be refused")
    logger.info("discovered llama-server processes: %s", [(p.pid, p.command_line or p.executable) for p in found])
    return found


def endpoint_info(url):
    # Lazy import avoids the model -> telemetry import cycle. Use the same
    # killable transport so readiness cannot hang on a trickling probe either.
    from .model import ModelClient, ModelError
    from .config import Config
    client = ModelClient(Config(model_url=url))
    def get(path):
        return client._http_json(path, timeout=2)
    try: health = get("/health")
    except (ModelError, OSError, ValueError): health = None
    try: props = get("/props")
    except (ModelError, OSError, ValueError): props = None
    return health, props


def slot_count(url):
    from .model import ModelClient, ModelError
    from .config import Config
    try:
        slots = ModelClient(Config(model_url=url))._http_json("/slots", timeout=2)
        return len(slots) if isinstance(slots, list) else None
    except (ModelError, OSError, ValueError):
        return None


def endpoint_occupied(url):
    from urllib.parse import urlparse
    parsed = urlparse(url)
    try:
        with socket.create_connection((parsed.hostname, parsed.port or 80), timeout=1):
            return True
    except OSError:
        return False


class OwnedJob:
    """Best-effort Windows job so closing Angie also closes its child server."""
    def __init__(self, process):
        self.handle = None
        if os.name != "nt":
            return
        class Basic(ctypes.Structure):
            _fields_ = [("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong),
                        ("limit_flags", ctypes.c_ulong), ("min_working_set", ctypes.c_size_t),
                        ("max_working_set", ctypes.c_size_t), ("active_process", ctypes.c_ulong),
                        ("affinity", ctypes.c_size_t), ("priority", ctypes.c_ulong), ("scheduling", ctypes.c_ulong)]
        class Io(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ("read_operations", "write_operations", "other_operations",
                                                                "read_bytes", "write_bytes", "other_bytes")]
        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", Io), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        kernel.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.CreateJobObjectW(None, None)
        if not handle:
            logger.warning("could not create llama-server Job Object: Windows error %s", ctypes.get_last_error())
            return
        limits = Extended()
        limits.basic.limit_flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; no memory cap.
        if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            logger.warning("could not configure llama-server Job Object: Windows error %s", ctypes.get_last_error())
            kernel.CloseHandle(handle)
            return
        if not kernel.AssignProcessToJobObject(handle, ctypes.c_void_p(process._handle)):
            logger.warning("could not assign llama-server to Job Object: Windows error %s", ctypes.get_last_error())
            kernel.CloseHandle(handle)
            return
        self.handle = handle
        logger.info("llama-server PID %s assigned to kill-on-close Job Object", process.pid)

    def close(self):
        if self.handle:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle(self.handle)
            self.handle = None


def preflight(cfg):
    state = memory_state(); logger.info("memory preflight: %s; commit limit minus physical RAM %.1f GiB (inspect pagefile settings separately)", state.concise(), (state.commit_limit - state.total_ram) / GIB)
    if state.available_ram < cfg.memory_warn_available_gib * GIB or state.commit_percent >= cfg.memory_warn_commit_percent:
        logger.warning("memory preflight warning: %s", state.concise())
    if (state.available_ram < cfg.memory_min_available_gib * GIB or state.commit_percent >= cfg.memory_max_commit_percent
            or state.commit_headroom < cfg.memory_min_commit_headroom_gib * GIB):
        raise RuntimeError("refusing llama-server startup: " + state.concise())
    return state


def emergency(cfg, state):
    return (state.available_ram < cfg.memory_emergency_available_gib * GIB or
            state.commit_percent >= cfg.memory_emergency_commit_percent or
            state.commit_headroom < cfg.memory_emergency_commit_headroom_gib * GIB)


class ServerManager:
    """Adopt one compatible server or launch one owned child; never kills unknown PIDs."""
    def __init__(self, cfg, *, output=subprocess.DEVNULL):
        self.cfg = cfg; self.process = None; self.owned = False; self.metadata = {}
        self.output = output
        self.emergency_shutdown = threading.Event()
        self.job = None; self._stop_lock = threading.Lock()
        self.recovering = threading.Event()
        self.cancelled = lambda: False

    def _check_cancelled(self):
        if self.emergency_shutdown.is_set() or self.cancelled():
            raise RuntimeError("server startup/recovery cancelled by stop or safety shutdown")

    def is_alive(self):
        process = self.process
        if self.owned and process:
            return process.poll() is None
        if self.metadata.get("owned") and process is None:
            return False
        pid = self.metadata.get("pid")
        if not pid:
            return None
        try:
            return process_memory(pid) is not None
        except OSError as exc:
            return False if exc.errno == 87 else None  # Invalid PID vs inaccessible process.

    def recover_timeout(self):
        """Only an owned child may be replaced; prepare reuses full readiness checks."""
        self._check_cancelled()
        if not self.owned:
            logger.warning("external llama-server timed out; refusing restart")
            return False
        self.recovering.set()
        try:
            self._check_cancelled()
            if not self.process or self.process.poll() is not None:
                raise RuntimeError("llama-server exited independently before timeout recovery")
            logger.warning("restarting owned llama-server after inference timeout PID %s", self.metadata.get("pid"))
            self.stop()
            self._check_cancelled()
            self.prepare()
            self._check_cancelled()
            return True
        except BaseException:
            self.stop()
            raise
        finally:
            self.recovering.clear()

    def _compatible(self, process, health, props):
        if self.cfg.server_max_working_set_gib:
            return False  # Resident-limited profiles require a child we own/control.
        if not isinstance(health, dict) or health.get("status") != "ok" or not isinstance(props, dict):
            return False
        settings = props.get("default_generation_settings") or {}
        ctx = settings.get("n_ctx") or props.get("n_ctx")
        if not isinstance(ctx, int) or ctx != self.cfg.server_context_tokens:
            return False
        if slot_count(self.cfg.model_url) != 1:
            return False
        cmd = process.command_line
        if not cmd:
            return False
        def option(names, expected):
            values = [value for name in names for value in re.findall(
                r"(?:^|\s)" + re.escape(name) + r"\s+(\S+)", cmd, re.I)]
            return len(values) == 1 and values[0].casefold() == str(expected).casefold()
        cpu_moe = re.findall(r"(?:^|\s)(?:--cpu-moe|-cmoe)(?=\s|$)", cmd)
        if bool(cpu_moe) != self.cfg.server_cpu_moe or len(cpu_moe) > 1:
            return False
        if re.search(r"(?:^|\s)(?:--override-tensor|-ot)(?=\s|$)", cmd):
            return False  # Arbitrary tensor overrides cannot establish this placement.
        if self.cfg.server_cpu_moe_layers:
            if not option(("--n-cpu-moe", "-ncmoe"), self.cfg.server_cpu_moe_layers):
                return False
        elif re.search(r"(?:^|\s)(?:--n-cpu-moe|-ncmoe)(?=\s|$)", cmd):
            return False
        if (self.cfg.server_cpu_moe or self.cfg.server_cpu_moe_layers) and not (
                option(("--load-mode", "-lm"), self.cfg.server_load_mode)
                and option(("--ctx-checkpoints", "--swa-checkpoints", "-ctxcp"), 0)):
            return False
        for names, expected in ((("--threads-batch", "-tb"), self.cfg.server_threads_batch),
                                (("--image-max-tokens",), self.cfg.server_image_max_tokens)):
            if expected and not option(names, expected):
                return False
            if not expected and any(re.search(r"(?:^|\s)" + re.escape(n) + r"(?=\s|$)", cmd) for n in names):
                # An explicit batch-thread value equal to generation threads
                # is equivalent to the default. Preserve legacy 4B/9B adoption.
                if names[0] != '--threads-batch' or not option(names, self.cfg.server_threads):
                    return False
        return (option(("--ctx-size", "-c"), self.cfg.server_context_tokens)
                and option(("--parallel", "-np"), 1)
                and option(("--flash-attn", "-fa"), "on")
                and option(("--cache-type-k", "-ctk"), self.cfg.server_cache_type)
                and option(("--cache-type-v", "-ctv"), self.cfg.server_cache_type)
                and option(("--ubatch-size", "-ub"), self.cfg.server_ubatch)
                and option(("--batch-size", "-b"), 2048)
                and option(("--threads", "-t"), self.cfg.server_threads)
                and option(("--gpu-layers", "-ngl"), self.cfg.server_gpu_layers)
                and option(("--fit", "-fit"), "off")
                and bool(re.search(r"(?:^|\s)--no-context-shift(?=\s|$)", cmd))
                and not re.search(r"(?:^|\s)--context-shift(?=\s|$)", cmd)
                and bool(re.search(r"(?:^|\s)" +
                    ("--mmproj-offload" if self.cfg.server_mmproj_offload else "--no-mmproj-offload") + r"(?=\s|$)", cmd))
                and not re.search(r"(?:^|\s)" +
                    ("--no-mmproj-offload" if self.cfg.server_mmproj_offload else "--mmproj-offload") + r"(?=\s|$)", cmd)
                and option(("--cache-ram", "-cram"), 0)
                and all(value == "0" for value in re.findall(r"(?:^|\s)(?:--cache-ram|-cram)\s+(\S+)", cmd))
                and not re.search(r"(?:^|\s)--cache-idle-slots(?=\s|$)", cmd)
                and bool(re.search(r"(?:^|\s)--no-cache-idle-slots(?=\s|$)", cmd))
                and option(("--port",), _port(self.cfg.model_url))
                and Path(self.cfg.server_model).name.lower() in cmd.lower()
                and Path(self.cfg.server_mmproj).name.lower() in cmd.lower())

    def prepare(self):
        self._check_cancelled()
        processes = discover_servers()
        if len(processes) > 1:
            detail = "; ".join(f"PID {p.pid}: {p.command_line or p.executable or 'command line unavailable'}" for p in processes)
            raise RuntimeError("multiple llama-server processes detected; refusing inference startup: " + detail)
        health, props = endpoint_info(self.cfg.model_url)
        if processes:
            if self._compatible(processes[0], health, props):
                self.metadata = {"pid": processes[0].pid, "executable": processes[0].executable,
                                 "command_line": processes[0].command_line, "owned": False,
                                 "launch_time": None, "context_tokens": self.cfg.server_context_tokens,
                                 "parallel": self.cfg.server_parallel}
                logger.info("adopted healthy llama-server PID %s", processes[0].pid); return
            raise RuntimeError(f"llama-server PID {processes[0].pid} could not be verified as healthy, {self.cfg.server_context_tokens}-token, one-slot, host-cache-disabled, and configured-model compatible; refusing replacement")
        if health is not None or endpoint_occupied(self.cfg.model_url):
            raise RuntimeError("llama-server endpoint is occupied but no process ownership could be established; refusing startup")
        startup_memory = preflight(self.cfg)
        if discover_servers() or endpoint_occupied(self.cfg.model_url):
            raise RuntimeError("llama-server appeared during preflight; refusing to spawn")
        args = [self.cfg.server_executable, "-m", self.cfg.server_model, "--mmproj", self.cfg.server_mmproj,
                "-ngl", str(self.cfg.server_gpu_layers),
                "--host", "127.0.0.1", "--port", str(_port(self.cfg.model_url)), "--ctx-size", str(self.cfg.server_context_tokens),
                "--parallel", str(self.cfg.server_parallel), "--reasoning", "off"]
        args += host_cache_arguments(self.cfg.server_executable)
        verify_offload_support(self.cfg)
        args += profile_arguments(self.cfg)
        self._check_cancelled()
        logger.info("llama-server launch arguments: %s", args)
        self.process = subprocess.Popen(args, cwd=str(Path(self.cfg.server_executable).resolve().parent),
                                         stdout=self.output, stderr=self.output,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.owned = True; self.metadata = {"pid": self.process.pid, "executable": args[0], "arguments": args[1:],
                                            "launch_time": time.time(), "owned": True,
                                            "context_tokens": self.cfg.server_context_tokens, "parallel": self.cfg.server_parallel}
        self.job = OwnedJob(self.process)
        logger.info("spawned llama-server PID %s ctx=%s parallel=%s", self.process.pid, self.cfg.server_context_tokens, self.cfg.server_parallel)
        deadline = time.monotonic() + self.cfg.server_startup_timeout_seconds
        try:
            if self.cfg.server_max_working_set_gib:
                maximum = min(self.cfg.server_max_working_set_gib,
                              startup_memory.available_ram / GIB - self.cfg.memory_min_available_gib)
                if maximum < 1:
                    raise RuntimeError('insufficient RAM for a bounded server working set')
                limit_working_set(self.process, maximum)
                self.metadata['max_working_set_gib'] = maximum
            while time.monotonic() < deadline:
                self._check_cancelled()
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server exited during startup with code {self.process.returncode}; refusing restart")
                self._check_startup_memory()
                health, props = endpoint_info(self.cfg.model_url)
                self._check_cancelled()
                self._check_startup_memory()
                if isinstance(health, dict) and health.get("status") == "ok":
                    ctx = (props or {}).get("default_generation_settings", {}).get("n_ctx") if isinstance(props, dict) else None
                    ctx = ctx or (props or {}).get("n_ctx") if isinstance(props, dict) else None
                    if ctx == self.cfg.server_context_tokens and slot_count(self.cfg.model_url) == 1:
                        return
                    raise RuntimeError(f"spawned llama-server did not report {self.cfg.server_context_tokens}-token context and one slot")
                time.sleep(.25)
            raise RuntimeError("llama-server did not become healthy; refusing restart")
        except BaseException:
            self.stop()
            raise

    def _check_startup_memory(self):
        # Apply stricter loading thresholds in addition to the ongoing watchdog,
        # including timeout recovery. Probe failures fail closed and reap our child.
        state = memory_state()
        if (state.available_ram < self.cfg.memory_min_available_gib * GIB
                or state.commit_percent >= self.cfg.memory_max_commit_percent
                or state.commit_headroom < self.cfg.memory_min_commit_headroom_gib * GIB):
            log_memory("startup_refused", "startup", self.metadata.get("pid"))
            raise RuntimeError("memory pressure while loading llama-server: " + state.concise())

    def stop(self):
        with self._stop_lock:
            if not self.owned or not self.process: return
            try:
                if self.process.poll() is None:
                    try:
                        self.process.terminate()
                        self.process.wait(timeout=5)
                    except (OSError, subprocess.TimeoutExpired):
                        if self.process.poll() is None:
                            self.process.kill()
                            self.process.wait(timeout=5)
                logger.info("stopped Angie-owned llama-server PID %s", self.metadata.get("pid"))
            finally:
                if self.job:
                    self.job.close()
                    self.job = None
                self.process = None
                self.owned = False

    def emergency_stop(self):
        if self.owned and self.process:
            self.emergency_shutdown.set()
        log_memory("emergency", "shutdown", self.metadata.get("pid"))
        self.stop()


def _port(url):
    from urllib.parse import urlparse
    return urlparse(url).port or 80


class Watchdog(threading.Thread):
    def __init__(self, cfg, on_emergency, on_backend_exit=None, server=None):
        super().__init__(daemon=True)
        self.cfg = cfg; self.on_emergency = on_emergency
        self.on_backend_exit = on_backend_exit; self.server = server
        self.stop_event = threading.Event()
    def run(self):
        bad = 0; failures = 0; warned = False
        while not self.stop_event.wait(self.cfg.memory_watchdog_interval_seconds):
            process = self.server.process if self.server else None
            if (self.server and not self.server.recovering.is_set()
                    and self.server.owned and process):
                code = process.poll()
                if (code is not None and not self.server.recovering.is_set()
                        and process is self.server.process):
                    if self.on_backend_exit:
                        self.on_backend_exit(code)
                    return
            try:
                state = memory_state()
                failures = 0
            except OSError as exc:
                failures += 1
                bad = 0
                logger.warning("memory watchdog unavailable (%s/%s): %s", failures,
                               self.cfg.memory_emergency_consecutive_samples, exc)
                if failures >= self.cfg.memory_emergency_consecutive_samples:
                    self.on_emergency(None)
                    return
                continue
            if emergency(self.cfg, state): bad += 1; logger.warning("memory watchdog emergency sample %s/%s: %s", bad, self.cfg.memory_emergency_consecutive_samples, state.concise())
            else: bad = 0
            warning = (state.available_ram < self.cfg.memory_warn_available_gib * GIB or
                       state.commit_percent >= self.cfg.memory_warn_commit_percent)
            if warning and not warned and not emergency(self.cfg, state):
                logger.warning("memory watchdog warning: %s", state.concise())
            warned = warning
            if bad >= self.cfg.memory_emergency_consecutive_samples:
                self.on_emergency(state); return
    def stop(self): self.stop_event.set()
