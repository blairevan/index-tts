"""Tests for lazy OpenVoice dependency imports."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OpenVoiceImportTests(unittest.TestCase):
    """Verify OpenVoice optional dependencies remain lazy."""

    def test_importing_se_extractor_skips_audio_and_whisper_dependencies(self) -> None:
        """Import the extractor without loading pydub or faster-whisper."""
        script = """
import builtins
import importlib
import sys

blocked = {"pydub", "faster_whisper"}
target_module = "indextts.s2mel.modules.openvoice.se_extractor"
assert target_module not in sys.modules, "se_extractor was preloaded"
original_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".", 1)[0] in blocked:
        raise ImportError(f"blocked eager import: {name}")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import
importlib.import_module(target_module)
assert not blocked.intersection(sys.modules)
"""
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_ROOT)

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
        )

        self.assertEqual(0, result.returncode, result.stderr)


if __name__ == "__main__":
    unittest.main()
