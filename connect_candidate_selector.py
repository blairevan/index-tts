"""Align, validate, and rank IndexTTS candidates for connect markup."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median
from typing import Sequence

from connect_markup import ForcedSegment
from connect_waveform_processor import AlignedBoundary


def _is_cjk(character: str) -> bool:
    """Return whether a character is supported by the connect aligner."""
    return len(character) == 1 and "\u3400" <= character <= "\u9fff"


@dataclass(frozen=True)
class CharacterTimestamp:
    """Represent one aligned synthesis character in milliseconds."""

    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class ConnectSelectionOptions:
    """Configure connect candidate validation and ranking."""

    candidate_count: int = 3
    max_gap_ms: float | None = None
    duration_outlier_ratio: float = 0.20
    max_clipped_sample_ratio: float = 0.001
    max_rms_deviation_db: float = 6.0

    def __post_init__(self) -> None:
        """Reject unsafe or nonsensical selector settings."""
        if not 1 <= self.candidate_count <= 5:
            raise ValueError("connect candidate count must be between 1 and 5.")
        positive_values = {
            "duration outlier ratio": self.duration_outlier_ratio,
            "maximum RMS deviation": self.max_rms_deviation_db,
        }
        if self.max_gap_ms is not None:
            positive_values["max gap"] = self.max_gap_ms
        for label, value in positive_values.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"connect {label} must be positive and finite.")
        if (
            not math.isfinite(self.max_clipped_sample_ratio)
            or self.max_clipped_sample_ratio < 0
            or self.max_clipped_sample_ratio > 1
        ):
            raise ValueError(
                "connect maximum clipped sample ratio must be between 0 and 1."
            )


@dataclass(frozen=True)
class CandidateData:
    """Hold normalized acoustic metrics and alignment for one candidate."""

    candidate_index: int
    duration_seconds: float
    peak_abs: float
    rms: float
    rms_db: float
    clipped_sample_ratio: float
    timestamps: tuple[CharacterTimestamp, ...]


@dataclass(frozen=True)
class GapMeasurement:
    """Describe one adjacent character gap inside a connect span."""

    left_text: str
    right_text: str
    raw_gap_ms: float
    perceived_gap_ms: float


@dataclass(frozen=True)
class CandidateEvaluation:
    """Describe one candidate's validation result and stable score."""

    candidate_index: int
    accepted: bool
    reasons: tuple[str, ...]
    gaps: tuple[GapMeasurement, ...]
    max_perceived_gap_ms: float
    total_perceived_gap_ms: float
    duration_deviation_seconds: float


@dataclass(frozen=True)
class SelectionResult:
    """Return the selected candidate and all candidate evaluations."""

    selected_candidate_index: int
    selected_candidate: CandidateData
    evaluations: tuple[CandidateEvaluation, ...]


def map_alignment_to_source_offsets(
    segment: ForcedSegment,
    timestamps: Sequence[CharacterTimestamp],
) -> tuple[dict[int, CharacterTimestamp], list[str]]:
    """Map normalized CJK timestamps back to synthesis character offsets."""
    if segment.alignment_text:
        expected_characters = list(segment.alignment_text)
        source_offsets = segment.alignment_source_offsets
        if len(source_offsets) != len(expected_characters):
            return {}, ["alignment source offset count is invalid"]
    else:
        expected_characters = [
            character for character in segment.synthesis_text if _is_cjk(character)
        ]
        source_offsets = tuple(
            index
            for index, character in enumerate(segment.synthesis_text)
            if _is_cjk(character)
        )
    reasons: list[str] = []
    if len(timestamps) != len(expected_characters):
        reasons.append(
            "alignment character count does not match normalized synthesis text"
        )
        return {}, reasons

    mapping: dict[int, CharacterTimestamp] = {}
    previous_end = 0
    for source_index, expected_text, timestamp in zip(
        source_offsets,
        expected_characters,
        timestamps,
    ):
        if timestamp.text != expected_text:
            reasons.append(
                "alignment text does not match normalized synthesis text"
            )
            return {}, reasons
        if (
            timestamp.start_ms < previous_end
            or timestamp.end_ms <= timestamp.start_ms
        ):
            reasons.append("alignment timestamps are not ordered and non-overlapping")
            return {}, reasons
        if source_index is not None:
            mapping[source_index] = timestamp
        previous_end = timestamp.end_ms
    return mapping, reasons


def build_aligned_boundaries(
    segment: ForcedSegment,
    timestamps: Sequence[CharacterTimestamp],
) -> tuple[AlignedBoundary, ...]:
    """Build adjacent aligned boundaries only inside connect ranges."""
    mapping, reasons = map_alignment_to_source_offsets(segment, timestamps)
    if reasons:
        raise ValueError("; ".join(reasons))
    boundaries: list[AlignedBoundary] = []
    for span in segment.connect_spans:
        for left_index in range(span.start_char, span.end_char - 1):
            right_index = left_index + 1
            if left_index not in mapping or right_index not in mapping:
                raise ValueError(f'connect span "{span.text}" is not fully aligned')
            left = mapping[left_index]
            right = mapping[right_index]
            boundaries.append(
                AlignedBoundary(
                    left_text=left.text,
                    right_text=right.text,
                    left_end_ms=left.end_ms,
                    right_start_ms=right.start_ms,
                )
            )
    return tuple(boundaries)


def _measure_connect_gaps(
    segment: ForcedSegment,
    mapping: dict[int, CharacterTimestamp],
    speech_speed: float,
) -> tuple[list[GapMeasurement], list[str]]:
    """Measure every adjacent CJK boundary inside all connect spans."""
    gaps: list[GapMeasurement] = []
    reasons: list[str] = []
    for span in segment.connect_spans:
        indexes = list(range(span.start_char, span.end_char))
        if any(index not in mapping for index in indexes):
            reasons.append(f'connect span "{span.text}" is not fully aligned')
            continue
        for left_index, right_index in zip(indexes, indexes[1:]):
            left = mapping[left_index]
            right = mapping[right_index]
            raw_gap_ms = float(max(0, right.start_ms - left.end_ms))
            gaps.append(
                GapMeasurement(
                    left_text=left.text,
                    right_text=right.text,
                    raw_gap_ms=raw_gap_ms,
                    perceived_gap_ms=raw_gap_ms / speech_speed,
                )
            )
    if not gaps and segment.connect_spans:
        reasons.append("connect spans contain no measurable internal boundary")
    return gaps, reasons


def evaluate_candidate(
    segment: ForcedSegment,
    candidate: CandidateData,
    speech_speed: float,
    duration_median_seconds: float,
    rms_median_db: float,
    options: ConnectSelectionOptions,
) -> CandidateEvaluation:
    """Apply hard validation and calculate stable candidate scores."""
    if not math.isfinite(speech_speed) or speech_speed <= 0:
        raise ValueError("connect speech speed must be positive and finite.")
    reasons: list[str] = []
    finite_metrics = (
        candidate.duration_seconds,
        candidate.peak_abs,
        candidate.rms,
        candidate.rms_db,
        candidate.clipped_sample_ratio,
    )
    if not all(math.isfinite(value) for value in finite_metrics):
        reasons.append("waveform metrics contain NaN or infinite values")
    if candidate.duration_seconds <= 0:
        reasons.append("waveform is empty")
    if candidate.peak_abs < 1e-4 or candidate.rms < 1e-5:
        reasons.append("waveform is silent")
    if candidate.clipped_sample_ratio > options.max_clipped_sample_ratio:
        reasons.append(
            "clipped sample ratio "
            f"{candidate.clipped_sample_ratio:.6f} exceeds "
            f"{options.max_clipped_sample_ratio:.6f}"
        )
    if (
        candidate.timestamps
        and candidate.timestamps[-1].end_ms
        > candidate.duration_seconds * 1000.0 + 50.0
    ):
        reasons.append("alignment timestamps exceed waveform duration")

    duration_deviation = abs(candidate.duration_seconds - duration_median_seconds)
    if duration_median_seconds <= 0 or (
        duration_deviation / duration_median_seconds
        > options.duration_outlier_ratio
    ):
        reasons.append(
            "duration deviation exceeds "
            f"{options.duration_outlier_ratio:.0%}"
        )
    if abs(candidate.rms_db - rms_median_db) > options.max_rms_deviation_db:
        reasons.append(
            f"RMS deviation exceeds {options.max_rms_deviation_db:.1f}dB"
        )

    mapping, alignment_reasons = map_alignment_to_source_offsets(
        segment,
        candidate.timestamps,
    )
    reasons.extend(alignment_reasons)
    gaps: list[GapMeasurement] = []
    if not alignment_reasons:
        gaps, gap_reasons = _measure_connect_gaps(
            segment,
            mapping,
            speech_speed,
        )
        reasons.extend(gap_reasons)
    max_gap = max((gap.perceived_gap_ms for gap in gaps), default=math.inf)
    total_gap = sum(gap.perceived_gap_ms for gap in gaps)
    if (
        gaps
        and options.max_gap_ms is not None
        and max_gap > options.max_gap_ms
    ):
        reasons.append(
            f"max perceived gap {max_gap:.1f}ms exceeds "
            f"{options.max_gap_ms:.1f}ms"
        )
    return CandidateEvaluation(
        candidate_index=candidate.candidate_index,
        accepted=not reasons,
        reasons=tuple(reasons),
        gaps=tuple(gaps),
        max_perceived_gap_ms=max_gap,
        total_perceived_gap_ms=total_gap,
        duration_deviation_seconds=duration_deviation,
    )


def select_best_candidate(
    segment: ForcedSegment,
    candidates: Sequence[CandidateData],
    speech_speed: float,
    options: ConnectSelectionOptions,
) -> SelectionResult:
    """Select the best valid candidate using deterministic ranking."""
    if not candidates:
        raise ValueError("connect candidate list must not be empty.")
    durations = [candidate.duration_seconds for candidate in candidates]
    rms_values = [candidate.rms_db for candidate in candidates]
    duration_median = float(median(durations))
    rms_median = float(median(rms_values))
    evaluations = tuple(
        evaluate_candidate(
            segment=segment,
            candidate=candidate,
            speech_speed=speech_speed,
            duration_median_seconds=duration_median,
            rms_median_db=rms_median,
            options=options,
        )
        for candidate in candidates
    )
    accepted = [evaluation for evaluation in evaluations if evaluation.accepted]
    if not accepted:
        measured = [
            evaluation.max_perceived_gap_ms
            for evaluation in evaluations
            if math.isfinite(evaluation.max_perceived_gap_ms)
        ]
        detail = (
            f"max perceived gap {min(measured):.1f}ms exceeds "
            f"{options.max_gap_ms:.1f}ms"
            if measured and options.max_gap_ms is not None
            else "; ".join(evaluations[0].reasons)
        )
        raise ValueError(f"No acceptable connect candidate: {detail}.")
    selected_evaluation = min(
        accepted,
        key=lambda evaluation: (
            evaluation.max_perceived_gap_ms,
            evaluation.total_perceived_gap_ms,
            evaluation.duration_deviation_seconds,
            evaluation.candidate_index,
        ),
    )
    candidate_by_index = {
        candidate.candidate_index: candidate for candidate in candidates
    }
    return SelectionResult(
        selected_candidate_index=selected_evaluation.candidate_index,
        selected_candidate=candidate_by_index[selected_evaluation.candidate_index],
        evaluations=evaluations,
    )


def normalize_funasr_timestamps(
    result: object,
    transcript: str,
) -> list[CharacterTimestamp]:
    """Normalize supported FunASR timestamp shapes to strict CJK characters."""
    if not isinstance(result, list) or not result or not isinstance(result[0], dict):
        raise ValueError("FunASR timestamp output is missing a result object.")
    raw_timestamps = result[0].get("timestamp")
    if raw_timestamps is None:
        raw_timestamps = result[0].get("value")
    expected_characters = [character for character in transcript if _is_cjk(character)]
    if not isinstance(raw_timestamps, list) or len(raw_timestamps) != len(
        expected_characters
    ):
        raise ValueError(
            "FunASR timestamp output does not cover the normalized transcript."
        )

    timestamps: list[CharacterTimestamp] = []
    previous_end = 0
    for character, raw_timestamp in zip(expected_characters, raw_timestamps):
        if (
            not isinstance(raw_timestamp, (list, tuple))
            or len(raw_timestamp) < 2
        ):
            raise ValueError("FunASR timestamp output contains an invalid item.")
        start_value = raw_timestamp[-2]
        end_value = raw_timestamp[-1]
        if (
            isinstance(start_value, bool)
            or isinstance(end_value, bool)
            or not isinstance(start_value, (int, float))
            or not isinstance(end_value, (int, float))
            or not math.isfinite(float(start_value))
            or not math.isfinite(float(end_value))
        ):
            raise ValueError("FunASR timestamp output contains invalid bounds.")
        start_ms = int(round(float(start_value)))
        end_ms = int(round(float(end_value)))
        if start_ms < previous_end or end_ms <= start_ms:
            raise ValueError("FunASR timestamp output is not monotonic.")
        timestamps.append(CharacterTimestamp(character, start_ms, end_ms))
        previous_end = end_ms
    return timestamps


class FunASRAligner:
    """Load FunASR lazily and normalize fa-zh character timestamps."""

    def __init__(
        self,
        model: str = "fa-zh",
        device: str = "cpu",
        model_revision: str = "v2.0.4",
    ) -> None:
        """Store configuration without importing or loading FunASR."""
        if device != "cpu":
            raise ValueError("connect aligner device must be cpu.")
        if not isinstance(model_revision, str) or not model_revision.strip():
            raise ValueError("connect aligner revision must be non-empty.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("connect aligner model path must be non-empty.")
        self.model_path = Path(model).expanduser().resolve()
        self.device = device
        self.model_revision = model_revision
        self._model: object | None = None

    def _get_model(self) -> object:
        """Create and cache the approved timestamp model on first use."""
        if self._model is None:
            config_exists = any(
                (self.model_path / filename).is_file()
                for filename in ("configuration.json", "config.yaml")
            )
            if not (
                self.model_path.is_dir()
                and (self.model_path / "model.pt").is_file()
                and config_exists
            ):
                raise RuntimeError(
                    f"FunASR 本地模型快照无效：{self.model_path}。"
                    "请联网时手动下载完整快照（model.pt 及 "
                    "configuration.json 或 config.yaml），再离线重试。"
                )
            try:
                from funasr import AutoModel
            except ImportError as exc:
                raise RuntimeError(
                    "FunASR is required for connect alignment; run uv sync."
                ) from exc
            self._model = AutoModel(
                model=str(self.model_path),
                model_path=str(self.model_path),
                model_revision=self.model_revision,
                device=self.device,
                disable_update=True,
            )
        return self._model

    def align(self, wav_path: str, transcript: str) -> list[CharacterTimestamp]:
        """Align one candidate WAV against its exact synthesis transcript."""
        model = self._get_model()
        generate = getattr(model, "generate", None)
        if not callable(generate):
            raise RuntimeError("FunASR model does not expose generate().")
        alignment_text = " ".join(
            character for character in transcript if _is_cjk(character)
        )
        if not alignment_text:
            raise ValueError("FunASR alignment transcript contains no CJK tokens.")
        result = generate(
            input=(wav_path, alignment_text),
            data_type=("sound", "text"),
        )
        return normalize_funasr_timestamps(result, transcript)
