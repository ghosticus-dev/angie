"""Exercise the Lua bridge's line protocol without an emulator."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from angie.config import Config
from angie.emulator import EmulatorClient, EmulatorError


class CapturePathTests(TestCase):
    def test_capture_preserves_spaces_and_checks_the_full_path(self):
        with TemporaryDirectory(prefix="Angie test ") as folder:
            target = Path(folder) / "current.png"
            target.write_bytes(b"test")
            client = EmulatorClient(Config())
            client.sock = Mock()
            client.file = BytesIO(
                f"OK {target.as_posix()}\nOK {target.as_posix()} extra\n".encode()
            )
            with patch("angie.emulator.CAPTURE", target):
                self.assertEqual(client.capture(), target)
                with self.assertRaises(EmulatorError):
                    client.capture()
            client.sock.sendall.assert_called_with(b"CAPTURE\n")

