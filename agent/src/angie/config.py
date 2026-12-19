from dataclasses import dataclass
from pathlib import Path
import os
import math
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "agent" / "data"
CAPTURE = DATA / "captures" / "current.png"
PROMPT = ROOT / "agent" / "config" / "system_prompt.txt"


def env_bool(name, default):
    value = os.getenv(name, default)
    if value not in {'0', '1'}:
        raise ValueError(f'{name} must be 0 or 1')
    return value == '1'


@dataclass(frozen=True)
class Config:
    model_url: str = os.getenv("ANGIE_MODEL_URL", "http://127.0.0.1:8080")
    bridge_host: str = "127.0.0.1"
    bridge_port: int = int(os.getenv("ANGIE_BRIDGE_PORT", "8765"))
    model_timeout: float = float(os.getenv("ANGIE_MODEL_TIMEOUT", "90"))
    model_inference_timeout_seconds: float = float(os.getenv("ANGIE_MODEL_INFERENCE_TIMEOUT_SECONDS", os.getenv("ANGIE_MODEL_TIMEOUT", "90")))
    bridge_timeout: float = 8.0
    reflection_interval: int = int(os.getenv("ANGIE_REFLECTION_INTERVAL", "8"))
    combined_inference: bool = env_bool("ANGIE_COMBINED_INFERENCE", "0")
    adaptive_vision: bool = env_bool("ANGIE_ADAPTIVE_VISION", "0")
    compact_observation: bool = env_bool("ANGIE_COMPACT_OBSERVATION", "0")
    latency_gpu: bool = env_bool("ANGIE_LATENCY_GPU", "0")
    max_action_frames: int = 12
    max_sequence_presses: int = int(os.getenv("ANGIE_MAX_SEQUENCE_PRESSES", "5"))
    bootstrap_min_frames: int = int(os.getenv("ANGIE_BOOTSTRAP_MIN_FRAMES", "30"))
    bootstrap_max_frames: int = int(os.getenv("ANGIE_BOOTSTRAP_MAX_FRAMES", "180"))
    settle_min_frames: int = int(os.getenv("ANGIE_SETTLE_MIN_FRAMES", "24"))
    settle_max_frames: int = int(os.getenv("ANGIE_SETTLE_MAX_FRAMES", "90"))
    settle_sample_frames: int = int(os.getenv("ANGIE_SETTLE_SAMPLE_FRAMES", "6"))
    settle_stable_samples: int = int(os.getenv("ANGIE_SETTLE_STABLE_SAMPLES", "3"))
    settle_max_seconds: float = float(os.getenv("ANGIE_SETTLE_MAX_SECONDS", "5"))
    image_stability_threshold: float = float(os.getenv("ANGIE_IMAGE_STABILITY_THRESHOLD", "0.003"))
    stale_image_threshold: float = float(os.getenv("ANGIE_STALE_IMAGE_THRESHOLD", "0.008"))
    max_stale_retries: int = int(os.getenv("ANGIE_MAX_STALE_RETRIES", "0"))
    max_consecutive_waits: int = int(os.getenv("ANGIE_MAX_CONSECUTIVE_WAITS", "3"))
    animation_max_fraction: float = float(os.getenv("ANGIE_ANIMATION_MAX_FRACTION", "0.30"))
    animation_min_samples: int = int(os.getenv("ANGIE_ANIMATION_MIN_SAMPLES", "5"))
    animation_min_frames: int = int(os.getenv("ANGIE_ANIMATION_MIN_FRAMES", "120"))
    model_context_tokens: int = int(os.getenv("ANGIE_CONTEXT_TOKENS", "65536"))
    context_soft_tokens: int = int(os.getenv("ANGIE_INPUT_TOKENS", "56000"))
    context_reserve_tokens: int = int(os.getenv("ANGIE_RESERVE_TOKENS", "8192"))
    recent_event_limit: int = int(os.getenv("ANGIE_RECENT_EVENTS", "10"))
    memory_limit: int = int(os.getenv("ANGIE_MEMORY_LIMIT", "8"))
    history_limit: int = int(os.getenv("ANGIE_HISTORY_LIMIT", "4"))
    observation_output_tokens: int = int(os.getenv("ANGIE_OBSERVATION_OUTPUT_TOKENS", "1400"))
    decision_output_tokens: int = int(os.getenv("ANGIE_DECISION_OUTPUT_TOKENS", "450"))
    result_output_tokens: int = int(os.getenv("ANGIE_RESULT_OUTPUT_TOKENS", "1400"))
    reflection_output_tokens: int = int(os.getenv("ANGIE_REFLECTION_OUTPUT_TOKENS", "1200"))
    truncation_retry_tokens: int = int(os.getenv("ANGIE_TRUNCATION_RETRY_TOKENS", "600"))
    server_executable: str = os.getenv("ANGIE_SERVER_EXECUTABLE", str(ROOT / "llama" / "llama-server.exe"))
    server_model: str = os.getenv("ANGIE_SERVER_MODEL", str(ROOT / "models" / "Qwen3.5-4B-Q4_K_M.gguf"))
    server_mmproj: str = os.getenv("ANGIE_SERVER_MMPROJ", str(ROOT / "models" / "mmproj-F16.gguf"))
    server_context_tokens: int = int(os.getenv("ANGIE_SERVER_CONTEXT_TOKENS", "65536"))
    server_parallel: int = int(os.getenv("ANGIE_SERVER_PARALLEL", "1"))
    server_gpu_layers: int = int(os.getenv("ANGIE_SERVER_GPU_LAYERS", "99"))
    server_cache_type: str = os.getenv("ANGIE_SERVER_CACHE_TYPE", "f16")
    server_mmproj_offload: bool = env_bool("ANGIE_SERVER_MMPROJ_OFFLOAD", "1")
    server_ubatch: int = int(os.getenv("ANGIE_SERVER_UBATCH", "256"))
    server_threads: int = int(os.getenv("ANGIE_SERVER_THREADS", "8"))
    server_threads_batch: int = int(os.getenv("ANGIE_SERVER_THREADS_BATCH", "0"))
    server_load_mode: str = os.getenv("ANGIE_SERVER_LOAD_MODE", "mmap")
    server_image_max_tokens: int = int(os.getenv("ANGIE_SERVER_IMAGE_MAX_TOKENS", "0"))
    server_log_verbosity: int = int(os.getenv("ANGIE_SERVER_LOG_VERBOSITY", "3"))
    server_cpu_moe: bool = env_bool("ANGIE_SERVER_CPU_MOE", "0")
    server_cpu_moe_layers: int = int(os.getenv("ANGIE_SERVER_N_CPU_MOE", "0"))
    server_max_working_set_gib: float = float(os.getenv("ANGIE_SERVER_MAX_WORKING_SET_GIB", "0"))
    server_startup_timeout_seconds: float = float(os.getenv("ANGIE_SERVER_STARTUP_TIMEOUT_SECONDS", "30"))
    memory_warn_available_gib: float = float(os.getenv("ANGIE_MEMORY_WARN_AVAILABLE_GIB", "8"))
    memory_min_available_gib: float = float(os.getenv("ANGIE_MEMORY_MIN_AVAILABLE_GIB", "4"))
    memory_warn_commit_percent: float = float(os.getenv("ANGIE_MEMORY_WARN_COMMIT_PERCENT", "80"))
    memory_max_commit_percent: float = float(os.getenv("ANGIE_MEMORY_MAX_COMMIT_PERCENT", "90"))
    memory_min_commit_headroom_gib: float = float(os.getenv("ANGIE_MEMORY_MIN_COMMIT_HEADROOM_GIB", "4"))
    memory_watchdog_interval_seconds: float = float(os.getenv("ANGIE_MEMORY_WATCHDOG_INTERVAL_SECONDS", "3"))
    memory_emergency_available_gib: float = float(os.getenv("ANGIE_MEMORY_EMERGENCY_AVAILABLE_GIB", "2"))
    memory_emergency_commit_percent: float = float(os.getenv("ANGIE_MEMORY_EMERGENCY_COMMIT_PERCENT", "95"))
    memory_emergency_commit_headroom_gib: float = float(os.getenv("ANGIE_MEMORY_EMERGENCY_COMMIT_HEADROOM_GIB", "2"))
    memory_emergency_consecutive_samples: int = int(os.getenv("ANGIE_MEMORY_EMERGENCY_CONSECUTIVE_SAMPLES", "3"))

    def __post_init__(self):
        if type(self.reflection_interval) is not int or not 1 <= self.reflection_interval <= 128 or any(type(v) is not bool for v in
                (self.combined_inference, self.adaptive_vision, self.compact_observation, self.latency_gpu)):
            raise ValueError("Invalid reflection cadence or inference mode")
        if (any(type(v) is not int for v in (self.server_threads_batch, self.server_image_max_tokens, self.server_log_verbosity))
                or not 0 <= self.server_threads_batch <= 32 or self.server_load_mode not in {"mmap", "none"}
                or not 0 <= self.server_image_max_tokens <= 8192 or not 0 <= self.server_log_verbosity <= 5):
            raise ValueError("Invalid experimental server options")
        if self.server_load_mode != "mmap" and not self.server_max_working_set_gib:
            raise ValueError("Experimental loading requires an owned resident-limited server")
        if type(self.max_sequence_presses) is not int or not 1 <= self.max_sequence_presses <= 5:
            raise ValueError("ANGIE_MAX_SEQUENCE_PRESSES must be between 1 and 5")
        if any(not math.isfinite(value) or value <= 0 for value in
               (self.model_timeout, self.model_inference_timeout_seconds)):
            raise ValueError("Model timeouts must be finite and positive")
        if (not 0 < self.bootstrap_min_frames < self.bootstrap_max_frames
                or not 0 < self.settle_min_frames < self.settle_max_frames
                or min(self.settle_sample_frames, self.settle_stable_samples,
                       self.max_consecutive_waits) < 1
                or self.max_stale_retries < 0
                or self.settle_max_seconds <= 0 or self.animation_min_samples < 3
                or self.animation_min_frames < 1
                or not 0 < self.animation_max_fraction <= 0.4
                or not 0 <= self.image_stability_threshold < self.stale_image_threshold <= 1):
            raise ValueError("Invalid Angie temporal synchronization settings")
        parsed = urlparse(self.model_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("ANGIE_MODEL_URL must be a local HTTP address")
        if (self.model_context_tokens <= 0 or self.context_reserve_tokens <= 0
            or self.context_soft_tokens <= 0 or self.context_soft_tokens > self.model_context_tokens - self.context_reserve_tokens
            or not 0 <= self.recent_event_limit <= 40 or not 0 <= self.memory_limit <= 24
            or not 0 <= self.history_limit <= 12
            or min(self.observation_output_tokens, self.decision_output_tokens,
                   self.result_output_tokens, self.reflection_output_tokens,
                   self.truncation_retry_tokens) <= 0):
            raise ValueError("Invalid Angie context limits")
        if (self.model_context_tokens not in {16384, 32768, 65536}
                or self.server_context_tokens != self.model_context_tokens or self.server_parallel != 1):
            raise ValueError("Angie safety requires matching 16384-, 32768-, or 65536-token contexts and one llama-server parallel slot")
        if (self.server_cache_type not in {"f16", "q8_0"}
                or type(self.server_mmproj_offload) is not bool
                or type(self.server_cpu_moe) is not bool
                or self.server_ubatch not in {64, 128, 256, 512}
                or not 1 <= self.server_threads <= 32):
            raise ValueError("Invalid server cache, projector, microbatch or thread settings")
        if (not math.isfinite(self.server_startup_timeout_seconds)
                or not 1 <= self.server_startup_timeout_seconds <= 600):
            raise ValueError("ANGIE_SERVER_STARTUP_TIMEOUT_SECONDS must be between 1 and 600")
        if (type(self.server_cpu_moe_layers) is not int or not 0 <= self.server_cpu_moe_layers <= 256
                or (self.server_cpu_moe and self.server_cpu_moe_layers)):
            raise ValueError("Invalid or conflicting CPU MoE layer settings")
        if (not math.isfinite(self.server_max_working_set_gib)
                or not (self.server_max_working_set_gib == 0 or 1 <= self.server_max_working_set_gib <= 64)):
            raise ValueError("ANGIE_SERVER_MAX_WORKING_SET_GIB must be 0 (disabled) or between 1 and 64")
        if self.memory_emergency_consecutive_samples < 1:
            raise ValueError("memory_emergency_consecutive_samples must be positive")
        if self.server_gpu_layers < 0 or self.memory_watchdog_interval_seconds <= 0:
            raise ValueError("Invalid server GPU layers or watchdog interval")
        if not (0 < self.memory_warn_commit_percent < self.memory_max_commit_percent < self.memory_emergency_commit_percent <= 100):
            raise ValueError("Invalid commit thresholds")
        if not (0 < self.memory_emergency_available_gib < self.memory_min_available_gib < self.memory_warn_available_gib):
            raise ValueError("Invalid available-RAM thresholds")
        if not (0 < self.memory_emergency_commit_headroom_gib < self.memory_min_commit_headroom_gib):
            raise ValueError("Invalid commit-headroom thresholds")
