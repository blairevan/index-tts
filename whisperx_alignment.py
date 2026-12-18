"""Invoke the isolated WhisperX runtime for known-text forced alignment."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


def script_language(text: str) -> str | None:
    """Classify letter-bearing runs without assigning a language to digits."""
    has_latin = False
    for char in text:
        if char.isalpha():
            if not unicodedata.name(char, "").startswith("LATIN "):
                return "zh"
            has_latin = True
    return "en" if has_latin else None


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
        normalize: Callable[[str], str] = str.lower,
        english_model: Path | None = None,
    ) -> None:
        """Store explicit language and device settings without loading a model."""
        self.runtime_dir = Path(runtime_dir).expanduser().resolve()
        self.language = language
        self.device = device
        self.model_name = str(Path(model_name).expanduser().resolve())
        self.normalize = normalize
        self.english_model = english_model

    def _spoken_text(self, text: str) -> str:
        """Retain lexical words, never pronunciation codes or sentence punctuation."""
        spoken = re.sub(r"<([^|<>]+)\|[^<>]+>", r"\1", self.normalize(text))
        if self.language == "en":
            spoken = spoken.lower().replace("’", "'")
            return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)*", spoken))
        return "".join(c for c in spoken if c.isalpha())

    def align_sentences(
        self,
        audio_path: str,
        texts: Sequence[str],
        start: float,
        end: float,
        *,
        audio: tuple[np.ndarray, int] | None = None,
    ) -> tuple[tuple[float, float], ...]:
        """Align a group once and share its internal cuts between adjacent cues."""
        if self.english_model and script_language(" ".join(texts)) == "en":
            english_run = WhisperXAligner(
                self.runtime_dir,
                "en",
                self.device,
                str(self.english_model),
                self.normalize,
            )
            return english_run.align_sentences(
                audio_path, texts, start, end, audio=audio
            )
        units = [self._spoken_text(text) for text in texts]
        if not all(units):
            raise ValueError("Sentence alignment text must not be blank.")
        english = self.language == "en"
        transcript = (" " if english else "").join(units)
        characters = self.align(audio_path, transcript, start, end)
        # Spaces help the English CTC model but need not have their own timestamps.
        spans = build_sentence_boundaries(
            [unit.replace(" ", "") for unit in units],
            characters,
            audio_start=start,
            audio_end=end,
        )
        result = list(spans)
        for i, ((left, stop), (onset, right)) in enumerate(zip(spans, spans[1:])):
            if english:
                cut = (stop + onset) / 2
            elif self.language == "zh" and audio is not None:
                cut = _pause_center(*audio, left, onset, right)
                if cut is None:
                    continue
            else:
                continue
            result[i] = (result[i][0], cut)
            result[i + 1] = (cut, right)
        return tuple(result)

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


def _pause_center(
    samples: np.ndarray, rate: int, left: float, onset: float, right: float
) -> float | None:
    """Locate a sustained pause immediately around a Mandarin CTC onset."""
    # Keep adjacent search windows disjoint even for very short cues.
    start = round(max((left + onset) / 2, onset - 0.65) * rate)
    end = round(min((onset + right) / 2, onset + 0.25) * rate)
    frame = round(rate * 0.01)
    region = samples[start:end]
    # Require 150 ms of quiet to avoid moving a cut into a short consonant gap.
    min_frames = 15
    if frame < 1 or len(region) < min_frames * frame:
        return None
    frames = region[: len(region) // frame * frame].reshape(-1, frame)
    peak = float(np.max(np.abs(frames)))
    quiet = np.mean(frames**2, axis=1) < (peak * 0.025) ** 2
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    for lo, hi in reversed(edges.reshape(-1, 2)):
        a, b = (start + lo * frame) / rate, (start + hi * frame) / rate
        # CTC can absorb the next syllable into the preceding Mandarin character.
        if hi - lo >= min_frames and a - 0.04 <= onset <= b + 0.32:
            return float((a + b) / 2)
    return None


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
    *,
    audio_start: float = 0.0,
    audio_end: float | None = None,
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
        start, end = sentence_characters[0].start, sentence_characters[-1].end
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("Non-finite WhisperX sentence timestamp.")
        if audio_end is not None and end > audio_end:
            # The last CTC frame can extend 20 ms past the WAV, plus ms rounding.
            if cursor + len(text) != len(timed) or end - audio_end > 0.021:
                raise ValueError("WhisperX sentence exceeds the requested audio.")
            end = audio_end
        previous_end = boundaries[-1][1] if boundaries else audio_start
        if start < previous_end - 0.0005 or end <= max(previous_end, start):
            raise ValueError("Invalid WhisperX sentence interval.")
        boundaries.append((max(previous_end, start), end))
        cursor += len(text)
    return tuple(boundaries)
