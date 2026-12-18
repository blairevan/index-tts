"""Tests for isolated WhisperX alignment diagnostics."""

import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from whisperx_alignment import AlignedCharacter, WhisperXAligner, build_sentence_boundaries


class WhisperXAlignmentDiagnosticsTests(unittest.TestCase):
    """Verify alignment logs expose the raw acoustic time axis."""

    def test_trailing_ctc_frame_stays_inside_generated_audio(self) -> None:
        """Intersect the final 20 ms frame with the requested waveform."""
        chars = (AlignedCharacter("甲", 0.0, 2.0), AlignedCharacter("乙", 2.0, 5.012))
        points = build_sentence_boundaries(["甲", "乙"], chars, audio_end=4.992)
        self.assertEqual(points, ((0.0, 2.0), (2.0, 4.992)))
        with self.assertRaises(ValueError):
            build_sentence_boundaries(["甲", "乙"], chars, audio_end=4.5)
        with self.assertRaises(ValueError):
            build_sentence_boundaries(["甲", "乙"], chars, audio_start=0.3, audio_end=5.012)

    def test_logs_request_and_raw_character_boundaries(self) -> None:
        """Log the exact alignment window and returned first/last characters."""
        def write_alignment_output(command, **_kwargs) -> subprocess.CompletedProcess:
            """Write deterministic character alignment output for the wrapper."""
            output_path = Path(command[command.index("--output") + 1])
            output_path.write_text(
                json.dumps(
                    {
                        "segments": [
                            {
                                "chars": [
                                    {"char": "第", "start": 0.3, "end": 0.5},
                                    {"char": "一", "start": 0.5, "end": 0.7},
                                ]
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0)

        captured = StringIO()
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_dir = Path(temp_dir) / "whisperx"
            interpreter = runtime_dir / ".venv" / "bin" / "python"
            interpreter.parent.mkdir(parents=True)
            interpreter.write_text("", encoding="utf-8")
            interpreter.chmod(interpreter.stat().st_mode | 0o111)
            (runtime_dir / "align.py").write_text("", encoding="utf-8")
            model_dir = Path(temp_dir) / "model"
            model_dir.mkdir()
            aligner = WhisperXAligner(
                runtime_dir=runtime_dir,
                language="zh",
                device="cuda",
                model_name=str(model_dir),
            )
            with patch.object(
            tempfile,
            "TemporaryDirectory",
            return_value=_StaticTemporaryDirectory(temp_dir),
        ), patch.object(subprocess, "run", side_effect=write_alignment_output), redirect_stdout(
            captured
        ):
                characters = aligner.align("generated.wav", "第一", 0.0, 1.0)

        self.assertEqual(2, len(characters))
        diagnostic_output = captured.getvalue()
        self.assertIn("[timing-debug] whisperx_request", diagnostic_output)
        self.assertIn("start=0.000 end=1.000", diagnostic_output)
        self.assertIn("[timing-debug] whisperx_response", diagnostic_output)
        self.assertIn("first_char='第' first_start=0.300", diagnostic_output)
        self.assertIn("last_char='一' last_start=0.500", diagnostic_output)
        self.assertIn("last_end=0.700", diagnostic_output)

    def test_invokes_fixed_runtime_interpreter_without_uv(self) -> None:
        """Invoke align.py with the configured runtime interpreter directly."""
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_dir = Path(temp_dir) / "whisperx"
            interpreter = runtime_dir / ".venv" / "bin" / "python"
            interpreter.parent.mkdir(parents=True)
            interpreter.write_text("", encoding="utf-8")
            interpreter.chmod(interpreter.stat().st_mode | 0o111)
            (runtime_dir / "align.py").write_text("", encoding="utf-8")
            model_dir = Path(temp_dir) / "model"
            model_dir.mkdir()
            aligner = WhisperXAligner(runtime_dir, "zh", "cpu", str(model_dir))
            commands: list[list[str]] = []

            def fake_run(command, **_kwargs):
                """Capture the direct command and write valid output."""
                commands.append(command)
                Path(command[command.index("--output") + 1]).write_text(
                    json.dumps({"segments": [{"chars": [{"char": "中", "start": 0, "end": 1}]}]}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            with patch.object(subprocess, "run", side_effect=fake_run):
                aligner.align("generated.wav", "中", 0.0, 1.0)

        self.assertEqual(str(interpreter.resolve()), commands[0][0])
        self.assertEqual(str((runtime_dir / "align.py").resolve()), commands[0][1])
        self.assertNotIn("uv", commands[0])

    def test_missing_runtime_or_model_fails_before_subprocess(self) -> None:
        """Reject incomplete offline preparation before launching a child process."""
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_dir = Path(temp_dir) / "missing-runtime"
            model_dir = Path(temp_dir) / "missing-model"
            aligner = WhisperXAligner(runtime_dir, "zh", "cpu", str(model_dir))
            with patch.object(subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "手动.*离线"):
                    aligner.align("generated.wav", "中", 0.0, 1.0)
            run.assert_not_called()


class _StaticTemporaryDirectory:
    """Expose one existing directory through the TemporaryDirectory protocol."""

    def __init__(self, path: str) -> None:
        """Store the directory path returned by the context manager."""
        self.path = path

    def __enter__(self) -> str:
        """Return the existing directory without creating another one."""
        return self.path

    def __exit__(self, *_args) -> None:
        """Leave cleanup to the outer real TemporaryDirectory."""


if __name__ == "__main__":
    unittest.main()
