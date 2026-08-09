"""Invoke the isolated WhisperX runtime for known-text forced alignment."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class AlignedCharacter:
    """Represent one reliably aligned character on the audio time axis."""

    character: str
    start: float
    end: float


class WhisperXAligner:
    """Run alignment with a fixed interpreter from a prepared local runtime."""

    def __init__(
        self,
        runtime_dir: str | Path,
        language: str,
        device: str,
        model_name: str,
    ) -> None:
        """Store explicit language and device settings without loading a model."""
        self.runtime_dir = Path(runtime_dir).expanduser().resolve()
        self.language = language
        self.device = device
        self.model_name = str(Path(model_name).expanduser().resolve())

    def _resolve_runtime_command(self) -> tuple[Path, Path]:
        """Validate offline runtime components and return interpreter and script."""
        interpreter = (
            self.runtime_dir / ".venv" / "Scripts" / "python.exe"
            if os.name == "nt"
            else self.runtime_dir / ".venv" / "bin" / "python"
        )
        align_script = self.runtime_dir / "align.py"
        model_dir = Path(self.model_name)
        missing: list[str] = []
        if not self.runtime_dir.is_dir():
            missing.append(f"运行目录 {self.runtime_dir}")
        if not interpreter.is_file() or (
            os.name != "nt" and not os.access(interpreter, os.X_OK)
        ):
            missing.append(f"解释器 {interpreter}")
        if not align_script.is_file():
            missing.append(f"脚本 {align_script}")
        if not model_dir.is_dir():
            missing.append(f"模型目录 {model_dir}")
        if missing:
            details = "、".join(missing)
            raise RuntimeError(
                f"WhisperX 离线运行组件缺失：{details}。"
                "请联网时手动完成运行环境安装和模型下载，再离线重试。"
            )
        return interpreter, align_script

    def align(
        self,
        audio_path: str,
        text: str,
        start: float,
        end: float,
    ) -> tuple[AlignedCharacter, ...]:
        """Return WhisperX character timings for one known transcript interval."""
        if not text.strip():
            raise ValueError("WhisperX alignment text must not be blank.")
        interpreter, align_script = self._resolve_runtime_command()
        print(
            f">> [timing-debug] whisperx_request "
            f"audio={audio_path} start={start:.3f} end={end:.3f} "
            f"text_length={len(text)} language={self.language} "
            f"device={self.device}"
        )
        with tempfile.TemporaryDirectory(prefix="indextts-whisperx-") as temp_dir:
            output_path = Path(temp_dir) / "alignment.json"
            command = [
                str(interpreter),
                str(align_script),
                "--audio",
                audio_path,
                "--text",
                text,
                "--language",
                self.language,
                "--device",
                self.device,
                "--model-name",
                self.model_name,
                "--start",
                str(start),
                "--end",
                str(end),
                "--output",
                str(output_path),
            ]
            try:
                subprocess.run(command, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    f"WhisperX alignment failed with exit status {e.returncode}.\nStderr:\n{e.stderr}"
                ) from e
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        characters = _parse_characters(payload)
        if characters:
            first_character = characters[0]
            last_character = characters[-1]
            print(
                f">> [timing-debug] whisperx_response "
                f"characters={len(characters)} "
                f"first_char={first_character.character!r} "
                f"first_start={first_character.start:.3f} "
                f"first_end={first_character.end:.3f} "
                f"last_char={last_character.character!r} "
                f"last_start={last_character.start:.3f} "
                f"last_end={last_character.end:.3f}"
            )
        else:
            print(">> [timing-debug] whisperx_response characters=0")
        return characters


def _parse_characters(payload: object) -> tuple[AlignedCharacter, ...]:
    """Extract valid character timestamps from WhisperX alignment JSON."""
    if not isinstance(payload, dict):
        raise ValueError("WhisperX alignment output must be an object.")
    segments = payload.get("segments")
    if not isinstance(segments, list) or len(segments) != 1:
        raise ValueError("WhisperX alignment output must contain one segment.")
    characters = segments[0].get("chars") if isinstance(segments[0], dict) else None
    if not isinstance(characters, list):
        raise ValueError("WhisperX alignment output has no character timestamps.")
    parsed: list[AlignedCharacter] = []
    for item in characters:
        if not isinstance(item, dict):
            continue
        character = item.get("char")
        start = item.get("start")
        end = item.get("end")
        if (
            isinstance(character, str)
            and isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and start < end
        ):
            parsed.append(AlignedCharacter(character, float(start), float(end)))
    return tuple(parsed)


def build_sentence_boundaries(
    sentence_alignment_texts: Sequence[str],
    characters: Sequence[AlignedCharacter],
) -> tuple[tuple[float, float], ...]:
    """Map aligned characters back to sentence-level timestamp boundaries."""
    expected = "".join(sentence_alignment_texts)
    timed = [item for item in characters if item.character in expected]
    if len(timed) != len(expected):
        raise ValueError("WhisperX character coverage is incomplete.")
    boundaries: list[tuple[float, float]] = []
    cursor = 0
    for text in sentence_alignment_texts:
        if not text:
            raise ValueError("Sentence alignment text must not be blank.")
        sentence_characters = timed[cursor : cursor + len(text)]
        if "".join(item.character for item in sentence_characters) != text:
            raise ValueError("WhisperX character sequence differs from expected text.")
        boundaries.append(
            (sentence_characters[0].start, sentence_characters[-1].end)
        )
        cursor += len(text)
    return tuple(boundaries)
