"""Regenerate subtitle-aligned audio ranges and rebuild subtitle timelines."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


BOUNDARY_TOLERANCE_SECONDS = 0.010
OVERLAP_DURATION_SECONDS = 0.015
CLI_TIMESTAMP_PATTERN = re.compile(
    r"^(?P<hours>\d{2}):(?P<minutes>[0-5]\d):(?P<seconds>[0-5]\d)\."
    r"(?P<milliseconds>\d{3})$"
)
SRT_TIMESTAMP_PATTERN = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2}[,.]\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2}[,.]\d{3})$"
)


@dataclass(frozen=True)
class SubtitleItem:
    """Represent one normalized subtitle interval."""

    start: float
    end: float
    text: str | list[str]


@dataclass(frozen=True)
class ReplacementRequest:
    """Represent one subtitle-aligned audio replacement request."""

    start: float
    end: float
    text: str | list[str]
    speech_speed: float


@dataclass(frozen=True)
class RegenerationOptions:
    """Collect paths and settings for one regeneration operation."""

    source_audio: str
    source_subtitle: str
    output_audio: str
    output_srt: str | None
    output_json: str | None
    debug_segments_dir: str | None = None


@dataclass(frozen=True)
class RegenerationResult:
    """Describe the outputs produced by a regeneration operation."""

    output_audio: str
    output_srt: str | None
    output_json: str | None
    total_seconds: float
    subtitle_count: int


@dataclass(frozen=True)
class GeneratedReplacementSet:
    """Hold normalized replacement waveforms and their display sentences."""

    waveforms: tuple[torch.Tensor, ...]
    sentence_texts: tuple[tuple[str, ...], ...]
    segment_paths: tuple[str, ...]

    def __post_init__(self) -> None:
        """Require one typed sentence group and WAV path per waveform."""
        if not all(
            isinstance(value, tuple)
            for value in (self.waveforms, self.sentence_texts, self.segment_paths)
        ):
            raise TypeError("Generated replacement collections must be tuples.")
        if not (
            len(self.waveforms)
            == len(self.sentence_texts)
            == len(self.segment_paths)
        ):
            raise ValueError(
                "Each generated waveform must have one sentence group and segment path."
            )


@dataclass(frozen=True)
class SpliceAssembly:
    """Hold the final waveform and sample-level splice bookkeeping."""

    final_waveform: torch.Tensor
    pieces: tuple[torch.Tensor, ...]
    piece_metadata: tuple[dict[str, object], ...]
    replacement_piece_indexes: tuple[int, ...]
    overlaps: tuple[int, ...]
    piece_starts: tuple[int, ...]


@dataclass(frozen=True)
class SentenceTiming:
    """Represent one sentence boundary on a generated waveform sample axis."""

    start_sample: int
    end_sample: int


AlignmentResolver = Callable[
    [str, str, Sequence[str], int, int], Sequence[SentenceTiming]
]


SegmentGenerator = Callable[[ReplacementRequest, str], None]
SubtitleCleaner = Callable[[str], str]


def resolve_debug_segments_dir(
    output_audio: str, configured_dir: str | None
) -> str:
    """Resolve the default per-output debug directory or an explicit override."""
    if configured_dir is not None:
        return configured_dir
    output_path = Path(output_audio)
    return str(output_path.with_name(f"{output_path.stem}_debug_segments"))


def parse_cli_timestamp(value: str) -> float:
    """Parse a strict ``HH:MM:SS.mmm`` timestamp into seconds."""
    match = CLI_TIMESTAMP_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError(
            f"Invalid timestamp {value!r}; expected HH:MM:SS.mmm."
        )
    hours = int(match.group("hours"))
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    milliseconds = int(match.group("milliseconds"))
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def parse_replacements(value: str) -> list[ReplacementRequest]:
    """Parse the CLI JSON array into typed replacement requests."""
    try:
        raw_items = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --regenerate_segments JSON: {exc.msg}.") from exc

    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("--regenerate_segments must be a non-empty JSON array.")

    requests: list[ReplacementRequest] = []
    for index, raw_item in enumerate(raw_items, 1):
        if not isinstance(raw_item, list) or len(raw_item) != 4:
            raise ValueError(
                f"Replacement #{index} must contain exactly four values: "
                "start, end, text, and speechSpeed."
            )
        start_value, end_value, text_value, speech_speed_value = raw_item
        if not isinstance(start_value, str) or not isinstance(end_value, str):
            raise ValueError(
                f"Replacement #{index} start and end values must be strings."
            )
        if isinstance(text_value, str):
            if not text_value.strip():
                raise ValueError(f"Replacement #{index} text must not be blank.")
        elif isinstance(text_value, list):
            if not text_value or not all(isinstance(t, str) and t.strip() for t in text_value):
                raise ValueError(f"Replacement #{index} text array must contain non-blank strings.")
        else:
            raise ValueError(f"Replacement #{index} text must be a string or a list of strings.")
        if (
            isinstance(speech_speed_value, bool)
            or not isinstance(speech_speed_value, (int, float))
            or not math.isfinite(float(speech_speed_value))
            or float(speech_speed_value) <= 0
        ):
            raise ValueError(
                f"Replacement #{index} speechSpeed must be a positive finite number."
            )
        start = parse_cli_timestamp(start_value)
        end = parse_cli_timestamp(end_value)
        if start >= end:
            raise ValueError(
                f"Replacement #{index} start must be earlier than its end."
            )
        requests.append(
            ReplacementRequest(start, end, text_value, float(speech_speed_value))
        )
    return requests


def load_subtitles(path: str) -> list[SubtitleItem]:
    """Load an SRT or current JSON subtitle file into normalized items."""
    subtitle_path = Path(path)
    suffix = subtitle_path.suffix.lower()
    if suffix == ".srt":
        subtitles = _load_srt_subtitles(subtitle_path)
    elif suffix == ".json":
        subtitles = _load_json_subtitles(subtitle_path)
    else:
        raise ValueError(
            f"Unsupported subtitle format {suffix or '<none>'}; expected .srt or .json."
        )
    _validate_subtitle_sequence(subtitles)
    return subtitles


def _load_srt_subtitles(path: Path) -> list[SubtitleItem]:
    """Parse SRT blocks from a UTF-8 file."""
    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = re.split(r"\n\s*\n", content.strip()) if content.strip() else []
    subtitles: list[SubtitleItem] = []
    for block_index, block in enumerate(blocks, 1):
        lines = block.splitlines()
        if len(lines) < 2:
            raise ValueError(f"Invalid SRT block #{block_index}: missing time or text.")
        time_line_index = 1 if lines[0].strip().isdigit() else 0
        if len(lines) <= time_line_index + 1:
            raise ValueError(f"Invalid SRT block #{block_index}: missing subtitle text.")
        match = SRT_TIMESTAMP_PATTERN.fullmatch(lines[time_line_index].strip())
        if match is None:
            raise ValueError(f"Invalid SRT time line in block #{block_index}.")
        text = "\n".join(lines[time_line_index + 1 :]).strip()
        if not text:
            raise ValueError(f"Invalid SRT block #{block_index}: subtitle text is blank.")
        subtitles.append(
            SubtitleItem(
                start=_parse_srt_timestamp(match.group("start")),
                end=_parse_srt_timestamp(match.group("end")),
                text=text,
            )
        )
    if not subtitles:
        raise ValueError("The source subtitle file contains no subtitle items.")
    return subtitles


def _parse_srt_timestamp(value: str) -> float:
    """Parse an SRT timestamp using comma or dot milliseconds."""
    return parse_cli_timestamp(value.replace(",", "."))


def _load_json_subtitles(path: Path) -> list[SubtitleItem]:
    """Parse the current JSON subtitle structure from a UTF-8 file."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON subtitle file: {exc.msg}.") from exc
    if not isinstance(payload, dict):
        raise ValueError("JSON subtitle root must be an object.")
    sentences = payload.get("sentences")
    if not isinstance(sentences, list) or not sentences:
        raise ValueError("JSON subtitle must contain a non-empty sentences array.")

    subtitles: list[SubtitleItem] = []
    for index, sentence in enumerate(sentences, 1):
        if not isinstance(sentence, dict):
            raise ValueError(f"JSON subtitle sentence #{index} must be an object.")
        start = sentence.get("start")
        end = sentence.get("end")
        text = sentence.get("text")
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(
                f"JSON subtitle sentence #{index} requires numeric start/end "
                "and non-empty text."
            )
        subtitles.append(SubtitleItem(float(start), float(end), text))
    return subtitles


def _validate_subtitle_sequence(subtitles: Sequence[SubtitleItem]) -> None:
    """Require a non-empty, ordered, non-overlapping subtitle timeline."""
    if not subtitles:
        raise ValueError("The source subtitle file contains no subtitle items.")
    previous_end = -math.inf
    for index, item in enumerate(subtitles, 1):
        if not math.isfinite(item.start) or not math.isfinite(item.end):
            raise ValueError(f"Subtitle #{index} contains a non-finite time.")
        if item.start < 0 or item.start >= item.end:
            raise ValueError(f"Subtitle #{index} has an invalid time interval.")
        if item.start < previous_end:
            raise ValueError(f"Subtitle #{index} overlaps the previous subtitle.")
        previous_end = item.end


def validate_regeneration_inputs(
    subtitles: Sequence[SubtitleItem],
    requests: Sequence[ReplacementRequest],
    source_duration: float,
) -> None:
    """Validate range order, audio bounds, and complete subtitle coverage."""
    _validate_subtitle_sequence(subtitles)
    if not requests:
        raise ValueError("At least one replacement request is required.")
    if not math.isfinite(source_duration) or source_duration <= 0:
        raise ValueError("The source audio duration must be positive.")
    if subtitles[-1].end > source_duration + BOUNDARY_TOLERANCE_SECONDS:
        raise ValueError("The source subtitle timeline exceeds the source audio duration.")

    previous_start = -math.inf
    previous_end = -math.inf
    for index, request in enumerate(requests, 1):
        if request.start < previous_start:
            raise ValueError(
                f"Replacement #{index} is not in ascending start-time order."
            )
        if request.start < previous_end:
            raise ValueError(
                f"Replacement #{index} overlaps replacement #{index - 1}."
            )
        if request.start < 0 or request.start >= request.end:
            raise ValueError(f"Replacement #{index} has an invalid time interval.")
        if request.end > source_duration + BOUNDARY_TOLERANCE_SECONDS:
            raise ValueError(
                f"Replacement #{index} ends after the source audio duration."
            )
        covered = _find_covered_subtitles(subtitles, request)
        if not covered:
            raise ValueError(
                f"Replacement #{index} does not cover any source subtitle."
            )
        if (
            abs(covered[0].start - request.start) > BOUNDARY_TOLERANCE_SECONDS
            or abs(covered[-1].end - request.end) > BOUNDARY_TOLERANCE_SECONDS
        ):
            raise ValueError(
                f"Replacement #{index} must align with complete subtitle boundaries; "
                f"matched subtitles span {covered[0].start:.3f}s to "
                f"{covered[-1].end:.3f}s."
            )
        previous_start = request.start
        previous_end = request.end


def _find_covered_subtitles(
    subtitles: Sequence[SubtitleItem], request: ReplacementRequest
) -> list[SubtitleItem]:
    """Return subtitle items with a real intersection with one request."""
    return [
        item
        for item in subtitles
        if item.end > request.start + BOUNDARY_TOLERANCE_SECONDS
        and item.start < request.end - BOUNDARY_TOLERANCE_SECONDS
    ]


def _find_covered_subtitle_indexes(
    subtitles: Sequence[SubtitleItem], request: ReplacementRequest
) -> list[int]:
    """Return source subtitle indexes fully covered by one replacement group."""
    return [
        index
        for index, item in enumerate(subtitles)
        if item.end > request.start + BOUNDARY_TOLERANCE_SECONDS
        and item.start < request.end - BOUNDARY_TOLERANCE_SECONDS
    ]


def _split_sentence_text(text: str | list[str], expected_count: int) -> list[str]:
    """Split replacement display text into sentence texts without losing punctuation."""
    if isinstance(text, list):
        if len(text) != expected_count:
            raise ValueError(
                f"A multi-sentence replacement array must contain exactly {expected_count} sentences "
                f"for the {expected_count} covered subtitles, but got {len(text)}."
            )
        return [t.strip() for t in text]

    if expected_count == 1:
        return [text.strip()]
    parts = [part.strip() for part in re.findall(r".*?(?:[。！？!?；;]|$)", text, re.S)]
    parts = [part for part in parts if part]
    if len(parts) != expected_count:
        raise ValueError(
            "A multi-sentence replacement must contain exactly one sentence "
            "for every covered subtitle."
        )
    return parts


def _pronunciation_unit_count(text: str) -> int:
    """Count normalized pronunciation units for timing fallback."""
    cjk_count = sum(1 for character in text if "\u3400" <= character <= "\u9fff")
    latin_words = re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", text)
    digits = re.findall(r"\d+(?:\.\d+)?", text)
    other_units = sum(
        1
        for character in text
        if character.isalpha() and not ("\u3400" <= character <= "\u9fff")
    )
    units = cjk_count + len(latin_words) + len(digits)
    if units == 0:
        units = other_units
    return units


def _sentence_weight(text: str) -> float:
    """Calculate a deterministic pronunciation and punctuation timing weight."""
    units = _pronunciation_unit_count(text)
    punctuation_weight = sum(
        0.35 if character in ",，、；;" else 0.75
        for character in text
        if character in ",，、；;。.!！?？"
    )
    if units <= 0:
        return max(0.1, punctuation_weight)
    return units + punctuation_weight


def build_weighted_sentence_timings(
    sentence_texts: Sequence[str],
    generated_samples: int,
    left_overlap_samples: int,
    right_overlap_samples: int,
) -> list[SentenceTiming]:
    """Allocate a closed, monotonic sentence timeline over the usable waveform window."""
    if generated_samples <= 0:
        raise ValueError("Generated waveform must contain samples.")
    window_start = left_overlap_samples
    window_end = generated_samples - right_overlap_samples
    if window_start >= window_end:
        raise ValueError("Crossfade overlaps consume the generated waveform.")
    weights = [_sentence_weight(text) for text in sentence_texts]
    total_weight = sum(weights)
    timings: list[SentenceTiming] = []
    previous = window_start
    for index, weight in enumerate(weights):
        end = (
            window_end
            if index == len(weights) - 1
            else window_start + round((window_end - window_start) * (sum(weights[: index + 1]) / total_weight))
        )
        if end <= previous:
            raise ValueError("Sentence timing allocation produced a zero-length item.")
        timings.append(SentenceTiming(previous, end))
        previous = end
    return timings


def _validate_sentence_timings(
    timings: Sequence[SentenceTiming], generated_samples: int
) -> None:
    """Validate an alignment adapter result before it reaches the output timeline."""
    previous_end = 0
    for timing in timings:
        if (
            timing.start_sample < 0
            or timing.end_sample > generated_samples
            or timing.start_sample < previous_end
            or timing.end_sample <= timing.start_sample
        ):
            raise ValueError("Sentence alignment returned invalid sample bounds.")
        previous_end = timing.end_sample


def _clip_sentence_timings(
    timings: Sequence[SentenceTiming], window_start: int, window_end: int
) -> list[SentenceTiming]:
    """Clip aligned sentence boundaries to the usable non-overlap subtitle window."""
    clipped: list[SentenceTiming] = []
    previous = window_start
    for index, timing in enumerate(timings):
        start = previous
        end = window_end if index == len(timings) - 1 else min(window_end, timing.end_sample)
        if end <= start:
            raise ValueError("Aligned sentence timing is empty after overlap clipping.")
        clipped.append(SentenceTiming(start, end))
        previous = end
    return clipped


def _validate_rebuilt_subtitle_timeline(
    subtitles: Sequence[SubtitleItem], total_samples: int, sample_rate: int
) -> None:
    """Validate the rebuilt integer-sample timeline before serializing seconds."""
    if not subtitles:
        raise ValueError("The rebuilt subtitle timeline is empty.")
    previous_end = -math.inf
    total_seconds = total_samples / sample_rate
    for item in subtitles:
        if item.start < previous_end or item.start < 0 or item.end <= item.start:
            raise ValueError("The rebuilt subtitle timeline is not monotonic.")
        if item.end > total_seconds + BOUNDARY_TOLERANCE_SECONDS:
            raise ValueError("The rebuilt subtitle timeline exceeds the generated audio.")
        previous_end = item.end


def _choose_overlap_lengths(
    piece_lengths: Sequence[int], target_samples: int
) -> list[int]:
    """Choose boundary overlaps while keeping both sides of short pieces available."""
    if len(piece_lengths) < 2:
        return []
    overlaps = [
        min(target_samples, piece_lengths[index], piece_lengths[index + 1])
        for index in range(len(piece_lengths) - 1)
    ]
    for piece_index, piece_length in enumerate(piece_lengths):
        left_index = piece_index - 1
        right_index = piece_index
        while (
            (overlaps[left_index] if left_index >= 0 else 0)
            + (overlaps[right_index] if right_index < len(overlaps) else 0)
            > piece_length
        ):
            if right_index < len(overlaps) and overlaps[right_index] > 0:
                overlaps[right_index] -= 1
            elif left_index >= 0 and overlaps[left_index] > 0:
                overlaps[left_index] -= 1
            else:
                break
    return overlaps


def _overlap_add(
    left: "torch.Tensor", right: "torch.Tensor", overlap_samples: int
) -> "torch.Tensor":
    """Join two waveforms with an equal-power overlap-add boundary."""
    import torch

    if overlap_samples <= 0:
        return torch.cat((left, right), dim=-1)
    if overlap_samples > min(left.shape[-1], right.shape[-1]):
        raise ValueError("Overlap exceeds one of the waveform lengths.")
    theta = torch.arange(
        overlap_samples, dtype=left.dtype, device=left.device
    ) * (math.pi / 2) / max(overlap_samples - 1, 1)
    blended = (
        left[:, -overlap_samples:] * torch.cos(theta)
        + right[:, :overlap_samples] * torch.sin(theta)
    )
    return torch.cat(
        (left[:, :-overlap_samples], blended, right[:, overlap_samples:]), dim=-1
    )


def rebuild_subtitle_timeline(
    subtitles: Sequence[SubtitleItem],
    requests: Sequence[ReplacementRequest],
    generated_durations: Sequence[float],
    display_texts: Sequence[str],
) -> list[SubtitleItem]:
    """Replace covered subtitle items and shift later items by duration deltas."""
    request_count = len(requests)
    if len(generated_durations) != request_count:
        raise ValueError("Each replacement must have exactly one duration result.")
    if len(display_texts) != request_count:
        raise ValueError("Each replacement must have exactly one display text result.")

    rebuilt: list[SubtitleItem] = []
    subtitle_index = 0
    cumulative_offset = 0.0
    for request, duration, display_text in zip(
        requests, generated_durations, display_texts
    ):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Generated replacement durations must be positive.")
        while (
            subtitle_index < len(subtitles)
            and subtitles[subtitle_index].end
            <= request.start + BOUNDARY_TOLERANCE_SECONDS
        ):
            item = subtitles[subtitle_index]
            rebuilt.append(_shift_subtitle(item, cumulative_offset))
            subtitle_index += 1

        while (
            subtitle_index < len(subtitles)
            and subtitles[subtitle_index].start
            < request.end - BOUNDARY_TOLERANCE_SECONDS
        ):
            subtitle_index += 1

        replacement_start = request.start + cumulative_offset
        rebuilt.append(
            SubtitleItem(
                start=round(replacement_start, 3),
                end=round(replacement_start + duration, 3),
                text=display_text,
            )
        )
        cumulative_offset += duration - (request.end - request.start)

    while subtitle_index < len(subtitles):
        rebuilt.append(_shift_subtitle(subtitles[subtitle_index], cumulative_offset))
        subtitle_index += 1
    return rebuilt


def _shift_subtitle(item: SubtitleItem, offset: float) -> SubtitleItem:
    """Return a subtitle item shifted by a cumulative timeline offset."""
    return SubtitleItem(
        start=round(item.start + offset, 3),
        end=round(item.end + offset, 3),
        text=item.text,
    )


def resolve_cli_mode(
    text: str | None,
    source_audio: str | None,
    source_subtitle: str | None,
    regenerate_segments: str | None,
    output_srt: str | None,
    output_json: str | None,
) -> str:
    """Resolve and validate full synthesis versus regeneration CLI mode."""
    regeneration_values = (source_audio, source_subtitle, regenerate_segments)
    has_regeneration_value = any(value is not None for value in regeneration_values)
    if text is not None and has_regeneration_value:
        raise ValueError("--text and regeneration inputs cannot be used together.")
    if has_regeneration_value:
        if not all(value is not None for value in regeneration_values):
            raise ValueError(
                "--source_audio, --source_subtitle, and --regenerate_segments "
                "must be provided together."
            )
        if output_srt is None and output_json is None:
            raise ValueError(
                "Regeneration mode requires at least one subtitle output: "
                "--srt or --json_subtitle."
            )
        return "regeneration"
    if text is None or not text.strip():
        raise ValueError(
            "Provide --text for synthesis mode or all regeneration inputs."
        )
    return "synthesis"


def _generate_replacement_waveforms(
    options: RegenerationOptions,
    requests: Sequence[ReplacementRequest],
    subtitles: Sequence[SubtitleItem],
    segment_generator: SegmentGenerator,
    subtitle_cleaner: SubtitleCleaner,
    source_sample_rate: int,
    target_channels: int,
    temp_dir: str,
) -> GeneratedReplacementSet:
    """Generate, debug-copy, normalize, and label every replacement clip."""
    import torchaudio

    generated_waveforms: list[torch.Tensor] = []
    group_sentence_texts: list[tuple[str, ...]] = []
    segment_paths: list[str] = []
    for index, request in enumerate(requests, 1):
        segment_path = os.path.join(temp_dir, f"replacement_{index}.wav")
        segment_generator(request, segment_path)
        segment_paths.append(segment_path)
        _save_debug_segment(options, index, request, segment_path)
        generated_waveform, generated_sample_rate = torchaudio.load(segment_path)
        normalized = _normalize_generated_waveform(
            generated_waveform,
            generated_sample_rate,
            source_sample_rate,
            target_channels,
        )
        generated_waveforms.append(normalized)
        if isinstance(request.text, list):
            cleaned_text = [subtitle_cleaner(text).strip() for text in request.text]
        else:
            cleaned_text = subtitle_cleaner(request.text).strip()
            if not cleaned_text:
                raise ValueError(f"Replacement #{index} has empty display text.")
        covered_count = len(_find_covered_subtitle_indexes(subtitles, request))
        group_sentence_texts.append(
            tuple(_split_sentence_text(cleaned_text, covered_count))
        )
    return GeneratedReplacementSet(
        waveforms=tuple(generated_waveforms),
        sentence_texts=tuple(group_sentence_texts),
        segment_paths=tuple(segment_paths),
    )


def _build_splice_assembly(
    source_waveform: torch.Tensor,
    source_sample_rate: int,
    requests: Sequence[ReplacementRequest],
    generated: GeneratedReplacementSet,
) -> SpliceAssembly:
    """Build retained and replacement pieces with exact overlap bookkeeping."""
    pieces: list[torch.Tensor] = []
    piece_metadata: list[dict[str, object]] = []
    replacement_piece_indexes: list[int] = []
    source_cursor = 0
    for request_index, (request, generated_waveform) in enumerate(
        zip(requests, generated.waveforms)
    ):
        start_sample = round(request.start * source_sample_rate)
        end_sample = round(request.end * source_sample_rate)
        retained = source_waveform[:, source_cursor:start_sample]
        if retained.shape[-1] > 0:
            pieces.append(retained)
            piece_metadata.append(
                {
                    "kind": "source",
                    "sourceStart": source_cursor / source_sample_rate,
                    "sourceEnd": start_sample / source_sample_rate,
                }
            )
        pieces.append(generated_waveform)
        replacement_piece_indexes.append(len(pieces) - 1)
        piece_metadata.append(
            {
                "kind": "replacement",
                "replacementIndex": request_index + 1,
                "sourceStart": request.start,
                "sourceEnd": request.end,
                "text": request.text,
                "speechSpeed": request.speech_speed,
            }
        )
        source_cursor = end_sample
    trailing_piece = source_waveform[:, source_cursor:]
    if trailing_piece.shape[-1] > 0:
        pieces.append(trailing_piece)
        piece_metadata.append(
            {
                "kind": "source",
                "sourceStart": source_cursor / source_sample_rate,
                "sourceEnd": source_waveform.shape[-1] / source_sample_rate,
            }
        )
    target_overlap = round(OVERLAP_DURATION_SECONDS * source_sample_rate)
    overlaps = _choose_overlap_lengths(
        [piece.shape[-1] for piece in pieces], target_overlap
    )
    piece_starts: list[int] = []
    output_samples = 0
    for index, piece in enumerate(pieces):
        left_overlap = overlaps[index - 1] if index > 0 else 0
        piece_starts.append(output_samples - left_overlap)
        output_samples += piece.shape[-1] - left_overlap
    final_waveform = pieces[0]
    for index in range(1, len(pieces)):
        final_waveform = _overlap_add(
            final_waveform,
            pieces[index],
            overlaps[index - 1],
        )
    return SpliceAssembly(
        final_waveform=final_waveform,
        pieces=tuple(pieces),
        piece_metadata=tuple(piece_metadata),
        replacement_piece_indexes=tuple(replacement_piece_indexes),
        overlaps=tuple(overlaps),
        piece_starts=tuple(piece_starts),
    )


def _rebuild_regeneration_subtitles(
    subtitles: Sequence[SubtitleItem],
    requests: Sequence[ReplacementRequest],
    generated: GeneratedReplacementSet,
    assembly: SpliceAssembly,
    source_sample_rate: int,
    alignment_resolver: AlignmentResolver | None,
    alignment_cleaner: SubtitleCleaner | None = None,
) -> tuple[list[SubtitleItem], list[dict[str, object]]]:
    """Rebuild subtitle timings and per-group metadata on the output sample axis."""
    rebuilt_subtitles: list[SubtitleItem] = []
    subtitle_index = 0
    cumulative_delta_samples = 0
    group_metadata: list[dict[str, object]] = []
    for group_index, (request, generated_waveform, piece_index) in enumerate(
        zip(
            requests,
            generated.waveforms,
            assembly.replacement_piece_indexes,
        )
    ):
        covered_indexes = _find_covered_subtitle_indexes(subtitles, request)
        if not covered_indexes:
            raise ValueError("Replacement group does not cover source subtitles.")
        while subtitle_index < covered_indexes[0]:
            item = subtitles[subtitle_index]
            offset = cumulative_delta_samples / source_sample_rate
            rebuilt_subtitles.append(_shift_subtitle(item, offset))
            subtitle_index += 1

        left_overlap = assembly.overlaps[piece_index - 1] if piece_index > 0 else 0
        right_overlap = (
            assembly.overlaps[piece_index]
            if piece_index < len(assembly.overlaps)
            else 0
        )
        generated_samples = generated_waveform.shape[-1]
        sentence_texts = generated.sentence_texts[group_index]
        timings: Sequence[SentenceTiming]
        timing_method = "pronunciation_weight_fallback"
        if alignment_resolver is not None and len(sentence_texts) > 1:
            try:
                alignment_texts = sentence_texts
                if alignment_cleaner is not None:
                    spoken = (
                        [alignment_cleaner(item) for item in request.text]
                        if isinstance(request.text, list)
                        else alignment_cleaner(request.text)
                    )
                    alignment_texts = tuple(
                        _split_sentence_text(spoken, len(sentence_texts))
                    )
                candidate_timings = alignment_resolver(
                    generated.segment_paths[group_index],
                    "".join(alignment_texts),
                    alignment_texts,
                    generated_samples,
                    source_sample_rate,
                )
                _validate_sentence_timings(candidate_timings, generated_samples)
                if len(candidate_timings) != len(sentence_texts):
                    raise ValueError(
                        "Alignment sentence count does not match source subtitles."
                    )
                timings = candidate_timings
                timing_method = "whisperx_alignment"
            except (OSError, RuntimeError, ValueError):
                logging.getLogger(__name__).exception(
                    "Replacement group %d alignment failed; using weighted timing",
                    group_index + 1,
                )
                timings = build_weighted_sentence_timings(
                    sentence_texts,
                    generated_samples,
                    left_overlap,
                    right_overlap,
                )
        elif len(sentence_texts) == 1:
            timings = [SentenceTiming(left_overlap, generated_samples - right_overlap)]
            timing_method = "single_sentence_duration"
        else:
            timings = build_weighted_sentence_timings(
                sentence_texts,
                generated_samples,
                left_overlap,
                right_overlap,
            )
        if timing_method == "whisperx_alignment":
            timings = _clip_sentence_timings(
                timings,
                left_overlap,
                generated_samples - right_overlap,
            )
        output_origin = assembly.piece_starts[piece_index]
        for item_index, timing, sentence_text in zip(
            covered_indexes,
            timings,
            sentence_texts,
        ):
            rebuilt_subtitles.append(
                SubtitleItem(
                    start=round(
                        (output_origin + timing.start_sample) / source_sample_rate,
                        3,
                    ),
                    end=round(
                        (output_origin + timing.end_sample) / source_sample_rate,
                        3,
                    ),
                    text=sentence_text,
                )
            )
        subtitle_index = covered_indexes[-1] + 1
        previous_piece_is_replacement = (
            piece_index > 0
            and assembly.piece_metadata[piece_index - 1]["kind"] == "replacement"
        )
        owned_left_overlap = 0 if previous_piece_is_replacement else left_overlap
        group_delta_samples = (
            generated_samples
            - (
                round(request.end * source_sample_rate)
                - round(request.start * source_sample_rate)
            )
            - owned_left_overlap
            - right_overlap
        )
        cumulative_delta_samples += group_delta_samples
        group_metadata.append(
            {
                "sentence_ids": [index + 1 for index in covered_indexes],
                "timing_method": timing_method,
                "generated_samples": generated_samples,
                "left_overlap_samples": left_overlap,
                "right_overlap_samples": right_overlap,
                "delta_samples": group_delta_samples,
            }
        )
    while subtitle_index < len(subtitles):
        rebuilt_subtitles.append(
            _shift_subtitle(
                subtitles[subtitle_index],
                cumulative_delta_samples / source_sample_rate,
            )
        )
        subtitle_index += 1
    _validate_rebuilt_subtitle_timeline(
        rebuilt_subtitles,
        assembly.final_waveform.shape[-1],
        source_sample_rate,
    )
    return rebuilt_subtitles, group_metadata


def regenerate_audio_segments(
    options: RegenerationOptions,
    requests: Sequence[ReplacementRequest],
    segment_generator: SegmentGenerator,
    subtitle_cleaner: SubtitleCleaner,
    alignment_resolver: AlignmentResolver | None = None,
    alignment_cleaner: SubtitleCleaner | None = None,
) -> RegenerationResult:
    """Generate, align, splice, and publish each requested artifact atomically."""
    validate_regeneration_paths(options)
    subtitles = load_subtitles(options.source_subtitle)

    import torchaudio

    source_waveform, source_sample_rate = torchaudio.load(options.source_audio)
    if source_waveform.ndim != 2 or source_waveform.shape[-1] == 0:
        raise ValueError("The source audio contains no waveform samples.")
    source_duration = source_waveform.shape[-1] / source_sample_rate
    validate_regeneration_inputs(subtitles, requests, source_duration)

    with tempfile.TemporaryDirectory(prefix="indextts-regenerate-") as temp_dir:
        generated = _generate_replacement_waveforms(
            options,
            requests,
            subtitles,
            segment_generator,
            subtitle_cleaner,
            source_sample_rate,
            source_waveform.shape[0],
            temp_dir,
        )
        assembly = _build_splice_assembly(
            source_waveform,
            source_sample_rate,
            requests,
            generated,
        )
        _save_debug_splice_pieces(
            options,
            assembly.pieces,
            assembly.piece_metadata,
            source_sample_rate,
        )
        rebuilt_subtitles, group_metadata = _rebuild_regeneration_subtitles(
            subtitles,
            requests,
            generated,
            assembly,
            source_sample_rate,
            alignment_resolver,
            alignment_cleaner,
        )
        temp_outputs = _write_temporary_outputs(
            temp_dir,
            options,
            assembly.final_waveform,
            source_sample_rate,
            rebuilt_subtitles,
        )
        info = torchaudio.info(temp_outputs[options.output_audio])
        if info.sample_rate <= 0 or info.num_frames <= 0:
            raise ValueError("The generated MP3 could not be validated.")
        total_seconds = info.num_frames / info.sample_rate
        if rebuilt_subtitles[-1].end > total_seconds + BOUNDARY_TOLERANCE_SECONDS:
            raise ValueError(
                "The rebuilt subtitle timeline exceeds the generated MP3 duration."
            )
        if options.output_json is not None:
            _write_json_subtitle(
                temp_outputs[options.output_json],
                options.output_audio,
                info.sample_rate,
                total_seconds,
                rebuilt_subtitles,
                group_metadata,
            )
        _publish_outputs(temp_outputs)

    return RegenerationResult(
        output_audio=options.output_audio,
        output_srt=options.output_srt,
        output_json=options.output_json,
        total_seconds=total_seconds,
        subtitle_count=len(rebuilt_subtitles),
    )


def _save_debug_segment(
    options: RegenerationOptions,
    index: int,
    request: ReplacementRequest,
    segment_path: str,
) -> None:
    """Copy one generated replacement WAV to the optional debug directory."""
    if options.debug_segments_dir is None:
        return
    debug_dir = Path(options.debug_segments_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_path = debug_dir / f"replacement_{index:03d}.wav"
    metadata_path = debug_dir / f"replacement_{index:03d}.json"
    if debug_path.exists() or metadata_path.exists():
        raise ValueError(f"Debug segment path already exists: {debug_path}")
    shutil.copy2(segment_path, debug_path)
    metadata_path.write_text(
        json.dumps(
            {
                "index": index,
                "start": request.start,
                "end": request.end,
                "text": request.text,
                "speechSpeed": request.speech_speed,
                "audio_file": debug_path.name,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _save_debug_splice_pieces(
    options: RegenerationOptions,
    pieces: Sequence[torch.Tensor],
    piece_metadata: Sequence[dict[str, object]],
    sample_rate: int,
) -> None:
    """Save every normalized piece that will be concatenated into the final track."""
    if options.debug_segments_dir is None:
        return
    import torchaudio

    if len(pieces) != len(piece_metadata):
        raise ValueError("Debug splice pieces and metadata must have equal lengths.")
    debug_dir = Path(options.debug_segments_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = debug_dir / "splice_manifest.json"
    if manifest_path.exists():
        raise ValueError(f"Debug splice manifest already exists: {manifest_path}")
    manifest: list[dict[str, object]] = []
    for index, (piece, metadata) in enumerate(
        zip(pieces, piece_metadata), 1
    ):
        kind = str(metadata["kind"])
        audio_name = f"piece_{index:03d}_{kind}.wav"
        audio_path = debug_dir / audio_name
        if audio_path.exists():
            raise ValueError(f"Debug splice path already exists: {audio_path}")
        torchaudio.save(str(audio_path), piece, sample_rate)
        item = dict(metadata)
        item.update(
            {
                "pieceIndex": index,
                "audioFile": audio_name,
                "sampleRate": sample_rate,
                "duration": piece.shape[-1] / sample_rate,
            }
        )
        manifest.append(item)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def validate_regeneration_paths(options: RegenerationOptions) -> None:
    """Validate input formats, path collisions, and output availability."""
    source_audio = Path(options.source_audio)
    source_subtitle = Path(options.source_subtitle)
    if not source_audio.is_file():
        raise ValueError(f"Source audio does not exist: {options.source_audio}")
    if not source_subtitle.is_file():
        raise ValueError(f"Source subtitle does not exist: {options.source_subtitle}")
    if source_audio.suffix.lower() != ".mp3":
        raise ValueError("--source_audio must be an MP3 file.")
    if source_subtitle.suffix.lower() not in {".srt", ".json"}:
        raise ValueError("--source_subtitle must be an SRT or JSON file.")
    if Path(options.output_audio).suffix.lower() != ".mp3":
        raise ValueError("--output must use the .mp3 extension in regeneration mode.")

    output_paths = [options.output_audio]
    if options.output_srt is not None:
        if Path(options.output_srt).suffix.lower() != ".srt":
            raise ValueError("--srt must use the .srt extension.")
        output_paths.append(options.output_srt)
    if options.output_json is not None:
        if Path(options.output_json).suffix.lower() != ".json":
            raise ValueError("--json_subtitle must use the .json extension.")
        output_paths.append(options.output_json)
    if len(output_paths) == 1:
        raise ValueError("At least one subtitle output path is required.")

    resolved_inputs = {source_audio.resolve(), source_subtitle.resolve()}
    resolved_outputs = [Path(path).resolve() for path in output_paths]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise ValueError("Audio and subtitle output paths must be different.")
    for path, resolved_path in zip(output_paths, resolved_outputs):
        if resolved_path in resolved_inputs:
            raise ValueError(f"Output path must not match an input path: {path}")
        if Path(path).exists():
            raise ValueError(f"Output path already exists: {path}")


def _normalize_generated_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    target_sample_rate: int,
    target_channels: int,
) -> torch.Tensor:
    """Resample a generated waveform and align it to source channel count."""
    import torch
    import torchaudio

    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2:
        raise ValueError("A generated segment must be a two-dimensional waveform.")
    if waveform.shape[-1] == 0 or sample_rate <= 0:
        raise ValueError("A generated segment contains no audio samples.")
    normalized = waveform
    if sample_rate != target_sample_rate:
        normalized = torchaudio.functional.resample(
            normalized, sample_rate, target_sample_rate
        )
    channels = normalized.shape[0]
    if channels == target_channels:
        return normalized
    mono = normalized.mean(dim=0, keepdim=True)
    if target_channels == 1:
        return mono
    return mono.repeat(target_channels, 1)


def _write_temporary_outputs(
    temp_dir: str,
    options: RegenerationOptions,
    waveform: torch.Tensor,
    sample_rate: int,
    subtitles: Sequence[SubtitleItem],
) -> dict[str, str]:
    """Write all requested artifacts into a temporary directory."""
    import torch
    import torchaudio

    if not isinstance(waveform, torch.Tensor):
        raise ValueError("Audio output requires a waveform tensor.")
    temp_outputs: dict[str, str] = {}
    from indextts.utils.common import reserve_headroom

    temp_audio = os.path.join(temp_dir, "repaired.mp3")
    torchaudio.save(temp_audio, reserve_headroom(waveform), sample_rate)
    temp_outputs[options.output_audio] = temp_audio
    if options.output_srt is not None:
        temp_srt = os.path.join(temp_dir, "repaired.srt")
        Path(temp_srt).write_text(_generate_srt(subtitles), encoding="utf-8")
        temp_outputs[options.output_srt] = temp_srt
    if options.output_json is not None:
        temp_outputs[options.output_json] = os.path.join(temp_dir, "repaired.json")
    return temp_outputs


def _write_json_subtitle(
    path: str,
    output_audio: str,
    sample_rate: int,
    total_seconds: float,
    subtitles: Sequence[SubtitleItem],
    group_metadata: Sequence[dict[str, object]] | None = None,
) -> None:
    """Write the current JSON subtitle structure for rebuilt subtitles."""
    payload = {
        "audio_file": os.path.basename(output_audio),
        "sample_rate": sample_rate,
        "total_seconds": round(total_seconds, 2),
        "sentences": [
            {"start": item.start, "end": item.end, "text": item.text}
            for item in subtitles
        ],
    }
    if group_metadata is not None:
        payload["regeneration_groups"] = list(group_metadata)
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _generate_srt(subtitles: Sequence[SubtitleItem]) -> str:
    """Serialize normalized subtitle items to SRT content."""
    blocks = []
    for index, item in enumerate(subtitles, 1):
        blocks.append(
            f"{index}\n{_format_srt_time(item.start)} --> "
            f"{_format_srt_time(item.end)}\n{item.text}"
        )
    return "\n\n".join(blocks) + "\n"


def _format_srt_time(seconds: float) -> str:
    """Format non-negative seconds as an SRT timestamp."""
    total_milliseconds = round(seconds * 1000)
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"


def _publish_outputs(
    temp_outputs: dict[str, str], *, replace_existing: bool = False
) -> None:
    """Atomically replace each staged artifact and roll back this process on failure."""
    staged: list[tuple[Path, Path]] = []
    attempted: list[tuple[Path, Path]] = []
    backups: dict[Path, Path] = {}
    try:
        for output_path, temp_path in temp_outputs.items():
            destination = Path(output_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Path(temp_path).open("rb") as source:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=destination.parent,
                    prefix=f".{destination.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as staging_file:
                    staging_path = Path(staging_file.name)
                    staged.append((staging_path, destination))
                    shutil.copyfileobj(source, staging_file)
                    staging_file.flush()
                    shutil.copymode(temp_path, staging_path)
                    os.fsync(staging_file.fileno())
        for staging_path, destination in staged:
            if destination.exists():
                if not replace_existing or destination.is_symlink():
                    raise ValueError(f"Output path already exists: {destination}")
                with tempfile.NamedTemporaryFile(
                    dir=destination.parent, suffix=".bak", delete=False
                ) as backup:
                    backups[destination] = Path(backup.name)
                shutil.copy2(destination, backups[destination])
            # A signal can arrive after rename succeeds, before Python resumes.
            attempted.append((staging_path, destination))
            os.replace(staging_path, destination)
        for temp_path in temp_outputs.values():
            Path(temp_path).unlink(missing_ok=True)
    except BaseException:
        restore_errors: list[OSError] = []
        for staging_path, destination in reversed(attempted):
            if staging_path.exists():
                continue
            try:
                if destination in backups:
                    # Preserve failed backups and still restore the other files.
                    os.replace(backups.pop(destination), destination)
                else:
                    destination.unlink(missing_ok=True)
            except OSError as exc:
                restore_errors.append(exc)
        if restore_errors:
            raise OSError(f"Output restoration failed: {restore_errors}")
        raise
    finally:
        for path in backups.values():
            path.unlink(missing_ok=True)
        for staging_path, _destination in staged:
            staging_path.unlink(missing_ok=True)
