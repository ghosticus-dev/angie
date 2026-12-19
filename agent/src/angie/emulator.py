"""Small, strictly validated client for the mGBA Lua bridge."""
from pathlib import Path
import socket
from .config import CAPTURE, Config

BUTTONS = frozenset({"UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT", "L", "R"})


class EmulatorError(RuntimeError):
    pass


class EmulatorClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.sock: socket.socket | None = None
        self.file = None

    def __enter__(self):
        self.sock = socket.create_connection((self.cfg.bridge_host, self.cfg.bridge_port), self.cfg.bridge_timeout)
        self.sock.settimeout(self.cfg.bridge_timeout)
        self.file = self.sock.makefile("rb")
        self.command("PING")
        return self

    def __exit__(self, *_):
        if self.sock:
            try:
                self.command("RELEASE")
            except (OSError, EmulatorError):
                pass
        if self.file:
            self.file.close()
        if self.sock:
            self.sock.close()

    def command(self, request: str) -> list[str]:
        if not self.sock or not self.file:
            raise EmulatorError("Bridge is not connected")
        self.sock.sendall((request + "\n").encode("ascii"))
        line = self.file.readline(4096)
        if not line:
            raise EmulatorError("mGBA disconnected")
        reply = line.decode("utf-8", errors="replace").strip().split(" ")
        if reply[0] != "OK":
            raise EmulatorError("Bridge: " + " ".join(reply))
        return reply[1:]

    def status(self) -> int:
        return int(self.command("STATUS")[0])

    def capture(self) -> Path:
        parts = self.command("CAPTURE")
        if not parts or Path(" ".join(parts)).resolve() != CAPTURE.resolve():
            raise EmulatorError("Unexpected capture path")
        if not CAPTURE.is_file() or CAPTURE.stat().st_size == 0:
            raise EmulatorError("Capture is missing or empty")
        return CAPTURE

    def act(self, action: str, frames: int) -> int:
        action = action.upper()
        if not isinstance(frames, int) or not 1 <= frames <= self.cfg.max_action_frames:
            raise ValueError("Action frames outside safe range")
        if action == "WAIT":
            parts = self.command(f"WAIT {frames}")
        elif action in BUTTONS:
            parts = self.command(f"PRESS {action} {frames}")
        else:
            raise ValueError(f"Invalid button: {action}")
        return int(parts[0])

    def wait_frames(self, total_frames: int, cancelled=lambda: False) -> int:
        """Logical waits keep the unchanged Lua protocol's 12-frame limit."""
        if type(total_frames) is not int or total_frames < 0:
            raise ValueError("Wait frames must be a nonnegative integer")
        frame = self.status()
        while total_frames:
            if cancelled():
                raise EmulatorError("Frame wait cancelled")
            chunk = min(total_frames, self.cfg.max_action_frames, 12)
            frame = self.act("WAIT", chunk)
            total_frames -= chunk
        return frame
