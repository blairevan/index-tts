"""Orchestrate runtime connect candidates and publish debug evidence."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
from typing import Protocol, Sequence

import numpy as np
import torch

from connect_candidate_selector import (
    CandidateData,
    CandidateEvaluation,
    CharacterTimestamp,
    ConnectSelectionOptions,
    FunASRAligner,
    build_aligned_boundaries,
    evaluate_candidate,
)
from connect_markup import ForcedSegment
from connect_waveform_processor import (
    AlignedBoundary,
    BoundaryEdit,
    ConservativeProcessingOptions,
    PauseMetrics,
    ProcessedCandidate,
    measure_low_energy_pauses,
    process_connect_waveform,
)


@dataclass(frozen=True)
class WaveformSelection:
    """Return the selected runtime waveform and its evaluation details."""

    selected_candidate_index: int
    selected_version: str
    waveform: object
    evaluations: tuple[CandidateEvaluation, ...]


class WaveformProcessor(Protocol):
    """Define the conservative processor contract used by the pipeline."""

    def process(
        self,
        waveform: object,
        sample_rate: int,
        boundaries: Sequence[AlignedBoundary],
        options: ConservativeProcessingOptions,
    ) -> ProcessedCandidate:
        """Return one processed waveform and complete edit decisions."""


class DefaultWaveformProcessor:
    """Adapt the pure processing function to the pipeline protocol."""

    def process(
        self,
        waveform: object,
        sample_rate: int,
        boundaries: Sequence[AlignedBoundary],
        options: ConservativeProcessingOptions,
    ) -> ProcessedCandidate:
        """Run conservative waveform processing."""
        if not isinstance(waveform, torch.Tensor):
            raise TypeError("connect processing requires a torch.Tensor waveform.")
        return process_connect_waveform(
            waveform,
            sample_rate,
            boundaries,
            options,
        )


@dataclass(frozen=True)
class CandidateVersion:
    """Hold one original or processed candidate variant."""

    candidate_index: int
    version: str
    waveform: object
    data: CandidateData
    boundaries: tuple[AlignedBoundary, ...]
    pause_metrics: PauseMetrics
    total_removed_samples: int
    edits: tuple[BoundaryEdit, ...]


@dataclass(frozen=True)
class CandidateVersionEvaluation:
    """Combine hard validation with audible-pause ranking fields."""

    version: CandidateVersion
    hard_evaluation: CandidateEvaluation
    fallback_reason: str | None


def _waveform_array(waveform: object) -> np.ndarray:
    """Convert a tensor-like waveform to normalized float64 samples."""
    value = waveform
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    float_method = getattr(value, "float", None)
    if callable(float_method):
        value = float_method()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    array = numpy_method() if callable(numpy_method) else np.asarray(value)
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    if array.size and np.nanmax(np.abs(array)) > 1.5:
        array = array / 32768.0
    return array


def _waveform_frames(waveform: object) -> int:
    """Return the final-axis frame count for a tensor-like waveform."""
    shape = getattr(waveform, "shape", None)
    if shape is None or len(shape) < 1:
        raise ValueError("connect waveform does not expose a frame dimension.")
    return int(shape[-1])


def _candidate_metrics(
    candidate_index: int,
    waveform: object,
    sample_rate: int,
    timestamps: tuple[CharacterTimestamp, ...],
) -> CandidateData:
    """Calculate normalized waveform quality metrics for one candidate."""
    array = _waveform_array(waveform)
    duration_seconds = (
        _waveform_frames(waveform) / sample_rate if sample_rate > 0 else 0.0
    )
    peak_abs = float(np.max(np.abs(array))) if array.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(array)))) if array.size else 0.0
    rms_db = 20.0 * math.log10(rms) if rms > 0 else -math.inf
    clipped_ratio = (
        float(np.mean(np.abs(array) >= 0.999)) if array.size else 0.0
    )
    return CandidateData(
        candidate_index=candidate_index,
        duration_seconds=duration_seconds,
        peak_abs=peak_abs,
        rms=rms,
        rms_db=rms_db,
        clipped_sample_ratio=clipped_ratio,
        timestamps=timestamps,
    )


def _save_candidate_wav(
    path: Path,
    waveform: object,
    sample_rate: int,
) -> None:
    """Save a new candidate WAV without overwriting an existing file."""
    if path.exists():
        raise FileExistsError(f"Connect debug file already exists: {path}")
    if isinstance(waveform, torch.Tensor):
        import torchaudio

        tensor = waveform.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
            if float(torch.max(torch.abs(tensor)).item()) > 1.5:
                tensor = tensor / 32768.0
        else:
            tensor = tensor.to(dtype=torch.int16)
        torchaudio.save(str(path), tensor, sample_rate)
        return

    import wave

    array = _waveform_array(waveform)
    pcm = np.clip(array * 32767.0, -32767.0, 32767.0).astype("<i2")
    with path.open("xb") as binary_file:
        with wave.open(binary_file, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm.tobytes())


def _write_json(path: Path, payload: object) -> None:
    """Write one strict UTF-8 debug JSON file exclusively."""
    with path.open("x", encoding="utf-8") as output_file:
        json.dump(
            payload,
            output_file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def _timestamp_payload(timestamp: CharacterTimestamp) -> dict[str, object]:
    """Convert one normalized timestamp to its debug representation."""
    return {
        "text": timestamp.text,
        "startMs": timestamp.start_ms,
        "endMs": timestamp.end_ms,
    }


def _json_number(value: float) -> float | None:
    """Convert non-finite metrics to JSON null."""
    return value if math.isfinite(value) else None


def _version_evaluation_payload(
    version_evaluation: CandidateVersionEvaluation,
    sample_rate: int,
) -> dict[str, object]:
    """Convert one candidate version and evaluation into debug JSON."""
    version = version_evaluation.version
    candidate = version.data
    evaluation = version_evaluation.hard_evaluation
    return {
        "candidateIndex": candidate.candidate_index,
        "version": version.version,
        "audioFile": (
            f"candidate_{candidate.candidate_index:03d}_{version.version}.wav"
        ),
        "durationSeconds": _json_number(candidate.duration_seconds),
        "peakAbs": _json_number(candidate.peak_abs),
        "rms": _json_number(candidate.rms),
        "rmsDb": _json_number(candidate.rms_db),
        "clippedSampleRatio": _json_number(candidate.clipped_sample_ratio),
        "timestamps": [
            _timestamp_payload(timestamp) for timestamp in candidate.timestamps
        ],
        "gaps": [
            {
                "leftText": gap.left_text,
                "rightText": gap.right_text,
                "rawGapMs": _json_number(gap.raw_gap_ms),
                "perceivedGapMs": _json_number(gap.perceived_gap_ms),
            }
            for gap in evaluation.gaps
        ],
        "accepted": evaluation.accepted,
        "reasons": list(evaluation.reasons),
        "fallbackReason": version_evaluation.fallback_reason,
        "maxLowEnergyPauseMs": _json_number(
            version.pause_metrics.max_pause_ms
        ),
        "totalLowEnergyPauseMs": _json_number(
            version.pause_metrics.total_pause_ms
        ),
        "totalRemovedSamples": version.total_removed_samples,
        "score": [
            _json_number(version.pause_metrics.max_pause_ms),
            _json_number(version.pause_metrics.total_pause_ms),
            _json_number(evaluation.max_perceived_gap_ms),
            _json_number(evaluation.total_perceived_gap_ms),
            _json_number(version.total_removed_samples / sample_rate),
            evaluation.candidate_index,
            0 if version.version == "original" else 1,
        ],
    }


def _failed_evaluation(
    evaluation: CandidateEvaluation,
    reason: str,
) -> CandidateEvaluation:
    """Return a rejected evaluation while preserving calculated evidence."""
    return CandidateEvaluation(
        candidate_index=evaluation.candidate_index,
        accepted=False,
        reasons=evaluation.reasons + (reason,),
        gaps=evaluation.gaps,
        max_perceived_gap_ms=evaluation.max_perceived_gap_ms,
        total_perceived_gap_ms=evaluation.total_perceived_gap_ms,
        duration_deviation_seconds=evaluation.duration_deviation_seconds,
    )


def _processing_options_payload(
    options: ConservativeProcessingOptions | None,
) -> dict[str, object] | None:
    """Serialize conservative processing options for debug evidence."""
    if options is None:
        return None
    return {
        "enabled": options.enabled,
        "frameMs": options.frame_ms,
        "hopMs": options.hop_ms,
        "boundaryGuardMs": options.boundary_guard_ms,
        "minimumLowEnergyMs": options.minimum_low_energy_ms,
        "residualGapMs": options.residual_gap_ms,
        "maximumShortenMs": options.maximum_shorten_ms,
        "crossfadeMs": options.crossfade_ms,
        "relativeDropDb": options.relative_drop_db,
        "absoluteCeilingDbfs": options.absolute_ceiling_dbfs,
        "zeroCrossingSearchMs": options.zero_crossing_search_ms,
    }


def _edit_payload(edit: BoundaryEdit) -> dict[str, object]:
    """Serialize one guarded waveform edit."""
    return {
        "leftText": edit.left_text,
        "rightText": edit.right_text,
        "originalGapMs": edit.original_gap_ms,
        "searchStartSample": edit.search_start_sample,
        "searchEndSample": edit.search_end_sample,
        "lowEnergyStartSample": edit.low_energy_start_sample,
        "lowEnergyEndSample": edit.low_energy_end_sample,
        "removedSamples": edit.removed_samples,
        "crossfadeSamples": edit.crossfade_samples,
        "processed": edit.processed,
        "skipReason": edit.skip_reason,
    }


def _alignment_payload(
    candidate_index: int,
    version: str,
    alignment_text: str,
    timestamps: Sequence[CharacterTimestamp],
    error: str | None,
) -> dict[str, object]:
    """Serialize one original or processed alignment attempt."""
    return {
        "candidateIndex": candidate_index,
        "version": version,
        "alignmentText": alignment_text,
        "error": error,
        "timestamps": [
            _timestamp_payload(timestamp) for timestamp in timestamps
        ],
    }


def _pause_metrics(
    waveform: object,
    sample_rate: int,
    boundaries: Sequence[AlignedBoundary],
    options: ConservativeProcessingOptions | None,
) -> PauseMetrics:
    """Measure audible pauses or return neutral metrics when disabled."""
    if options is None or not boundaries:
        return PauseMetrics(0.0, 0.0)
    tensor = (
        waveform
        if isinstance(waveform, torch.Tensor)
        else torch.as_tensor(waveform)
    )
    return measure_low_energy_pauses(tensor, sample_rate, boundaries, options)


class ConnectCandidateSelector:
    """Publish, align, process, validate, and select connect candidates."""

    def __init__(
        self,
        aligner: FunASRAligner,
        options: ConnectSelectionOptions,
        processing_options: ConservativeProcessingOptions | None = None,
        processor: WaveformProcessor | None = None,
    ) -> None:
        """Store alignment, selection, and optional conservative processing."""
        self.aligner = aligner
        self.options = options
        self.processing_options = processing_options
        self.processor = processor or DefaultWaveformProcessor()

    def _align_originals(
        self,
        segment: ForcedSegment,
        candidate_waveforms: Sequence[object],
        sample_rate: int,
        segment_dir: Path,
    ) -> tuple[list[CandidateData], dict[int, str]]:
        """Save and align every original candidate before scoring."""
        alignment_text = segment.alignment_text or segment.synthesis_text
        candidates: list[CandidateData] = []
        errors: dict[int, str] = {}
        for candidate_index, waveform in enumerate(candidate_waveforms, 1):
            wav_path = segment_dir / (
                f"candidate_{candidate_index:03d}_original.wav"
            )
            _save_candidate_wav(wav_path, waveform, sample_rate)
            try:
                timestamps = tuple(
                    self.aligner.align(str(wav_path), alignment_text)
                )
            except Exception as exc:
                timestamps = ()
                errors[candidate_index] = str(exc)
            candidates.append(
                _candidate_metrics(
                    candidate_index,
                    waveform,
                    sample_rate,
                    timestamps,
                )
            )
            _write_json(
                segment_dir
                / f"candidate_{candidate_index:03d}_original_alignment.json",
                _alignment_payload(
                    candidate_index,
                    "original",
                    alignment_text,
                    timestamps,
                    errors.get(candidate_index),
                ),
            )
        return candidates, errors

    def _evaluate_originals(
        self,
        segment: ForcedSegment,
        candidates: Sequence[CandidateData],
        candidate_waveforms: Sequence[object],
        sample_rate: int,
        speech_speed: float,
        duration_median: float,
        rms_median: float,
        alignment_errors: dict[int, str],
    ) -> list[CandidateVersionEvaluation]:
        """Evaluate originals against original-only population baselines."""
        results: list[CandidateVersionEvaluation] = []
        for candidate, waveform in zip(candidates, candidate_waveforms):
            evaluation = evaluate_candidate(
                segment=segment,
                candidate=candidate,
                speech_speed=speech_speed,
                duration_median_seconds=duration_median,
                rms_median_db=rms_median,
                options=self.options,
            )
            alignment_error = alignment_errors.get(candidate.candidate_index)
            if alignment_error is not None:
                evaluation = _failed_evaluation(
                    evaluation,
                    f"alignment failed: {alignment_error}",
                )
            try:
                boundaries = build_aligned_boundaries(
                    segment,
                    candidate.timestamps,
                )
            except ValueError:
                boundaries = ()
            version = CandidateVersion(
                candidate_index=candidate.candidate_index,
                version="original",
                waveform=waveform,
                data=candidate,
                boundaries=boundaries,
                pause_metrics=_pause_metrics(
                    waveform,
                    sample_rate=sample_rate,
                    boundaries=boundaries,
                    options=self.processing_options,
                ),
                total_removed_samples=0,
                edits=(),
            )
            results.append(CandidateVersionEvaluation(version, evaluation, None))
        return results

    def _process_version(
        self,
        segment: ForcedSegment,
        original: CandidateVersionEvaluation,
        sample_rate: int,
        speech_speed: float,
        duration_median: float,
        rms_median: float,
        segment_dir: Path,
    ) -> CandidateVersionEvaluation | None:
        """Process, realign, and validate one accepted original candidate."""
        if self.processing_options is None:
            return None
        candidate_index = original.version.candidate_index
        edits_path = segment_dir / f"candidate_{candidate_index:03d}_edits.json"
        fallback_reason: str | None = None
        processed: ProcessedCandidate | None = None
        try:
            processed = self.processor.process(
                original.version.waveform,
                sample_rate,
                original.version.boundaries,
                self.processing_options,
            )
            expected_removed = (
                _waveform_frames(original.version.waveform)
                - _waveform_frames(processed.waveform)
            )
            if expected_removed != processed.total_removed_samples:
                raise ValueError(
                    "processed sample count does not match edit metadata"
                )
            if processed.total_removed_samples <= 0:
                fallback_reason = "no safe low-energy edit"
        except Exception as exc:
            fallback_reason = f"processing failed: {exc}"
        _write_json(
            edits_path,
            {
                "candidateIndex": candidate_index,
                "fallbackReason": fallback_reason,
                "totalRemovedSamples": (
                    processed.total_removed_samples if processed else 0
                ),
                "edits": (
                    [_edit_payload(edit) for edit in processed.edits]
                    if processed
                    else []
                ),
            },
        )
        if processed is None or processed.total_removed_samples <= 0:
            return None

        wav_path = segment_dir / f"candidate_{candidate_index:03d}_processed.wav"
        _save_candidate_wav(wav_path, processed.waveform, sample_rate)
        alignment_text = segment.alignment_text or segment.synthesis_text
        try:
            timestamps = tuple(self.aligner.align(str(wav_path), alignment_text))
            candidate = _candidate_metrics(
                candidate_index,
                processed.waveform,
                sample_rate,
                timestamps,
            )
            evaluation = evaluate_candidate(
                segment=segment,
                candidate=candidate,
                speech_speed=speech_speed,
                duration_median_seconds=duration_median,
                rms_median_db=rms_median,
                options=self.options,
            )
            boundaries = build_aligned_boundaries(segment, timestamps)
            alignment_error = None
        except Exception as exc:
            timestamps = ()
            alignment_error = str(exc)
            candidate = _candidate_metrics(
                candidate_index,
                processed.waveform,
                sample_rate,
                timestamps,
            )
            evaluation = evaluate_candidate(
                segment=segment,
                candidate=candidate,
                speech_speed=speech_speed,
                duration_median_seconds=duration_median,
                rms_median_db=rms_median,
                options=self.options,
            )
            evaluation = _failed_evaluation(
                evaluation,
                f"post-processing alignment failed: {alignment_error}",
            )
            boundaries = ()
        _write_json(
            segment_dir
            / f"candidate_{candidate_index:03d}_processed_alignment.json",
            _alignment_payload(
                candidate_index,
                "processed",
                alignment_text,
                timestamps,
                alignment_error,
            ),
        )
        if not evaluation.accepted:
            return CandidateVersionEvaluation(
                version=CandidateVersion(
                    candidate_index,
                    "processed",
                    processed.waveform,
                    candidate,
                    boundaries,
                    PauseMetrics(math.inf, math.inf),
                    processed.total_removed_samples,
                    processed.edits,
                ),
                hard_evaluation=evaluation,
                fallback_reason="; ".join(evaluation.reasons),
            )
        version = CandidateVersion(
            candidate_index=candidate_index,
            version="processed",
            waveform=processed.waveform,
            data=candidate,
            boundaries=boundaries,
            pause_metrics=_pause_metrics(
                processed.waveform,
                sample_rate,
                boundaries,
                self.processing_options,
            ),
            total_removed_samples=processed.total_removed_samples,
            edits=processed.edits,
        )
        return CandidateVersionEvaluation(version, evaluation, None)

    @staticmethod
    def _score(
        version_evaluation: CandidateVersionEvaluation,
        sample_rate: int,
    ) -> tuple[float, float, float, float, float, int, int]:
        """Return the stable acoustic and alignment version score."""
        version = version_evaluation.version
        evaluation = version_evaluation.hard_evaluation
        return (
            version.pause_metrics.max_pause_ms,
            version.pause_metrics.total_pause_ms,
            evaluation.max_perceived_gap_ms,
            evaluation.total_perceived_gap_ms,
            version.total_removed_samples / sample_rate,
            version.candidate_index,
            0 if version.version == "original" else 1,
        )

    def select(
        self,
        segment: ForcedSegment,
        candidate_waveforms: Sequence[object],
        sample_rate: int,
        speech_speed: float,
        segment_index: int,
        debug_dir: str,
    ) -> WaveformSelection:
        """Select one candidate version and retain complete debug evidence."""
        if len(candidate_waveforms) != self.options.candidate_count:
            raise ValueError(
                "connect waveform count does not match configured candidate count."
            )
        segment_dir = Path(debug_dir) / f"segment_{segment_index:03d}"
        segment_dir.mkdir(parents=True, exist_ok=False)
        candidates, alignment_errors = self._align_originals(
            segment,
            candidate_waveforms,
            sample_rate,
            segment_dir,
        )
        duration_median = float(
            median(candidate.duration_seconds for candidate in candidates)
        )
        rms_median = float(median(candidate.rms_db for candidate in candidates))
        originals = self._evaluate_originals(
            segment,
            candidates,
            candidate_waveforms,
            sample_rate,
            speech_speed,
            duration_median,
            rms_median,
            alignment_errors,
        )
        versions = list(originals)
        if self.processing_options is not None:
            for original in originals:
                if not original.hard_evaluation.accepted:
                    _write_json(
                        segment_dir
                        / f"candidate_{original.version.candidate_index:03d}_edits.json",
                        {
                            "candidateIndex": original.version.candidate_index,
                            "fallbackReason": "original candidate was rejected",
                            "totalRemovedSamples": 0,
                            "edits": [],
                        },
                    )
                    continue
                processed = self._process_version(
                    segment,
                    original,
                    sample_rate,
                    speech_speed,
                    duration_median,
                    rms_median,
                    segment_dir,
                )
                if processed is not None:
                    versions.append(processed)
        accepted = [
            item for item in versions if item.hard_evaluation.accepted
        ]
        selected = min(
            accepted,
            key=lambda item: self._score(item, sample_rate),
        ) if accepted else None
        _write_json(
            segment_dir / "selection.json",
            {
                "segmentIndex": segment_index,
                "synthesisText": segment.synthesis_text,
                "subtitleText": segment.subtitle_text,
                "alignmentText": segment.alignment_text
                or segment.synthesis_text,
                "connectSpans": [
                    {
                        "text": span.text,
                        "startChar": span.start_char,
                        "endChar": span.end_char,
                    }
                    for span in segment.connect_spans
                ],
                "speechSpeed": speech_speed,
                "maxGapMs": self.options.max_gap_ms,
                "processingOptions": _processing_options_payload(
                    self.processing_options
                ),
                "selectedCandidateIndex": (
                    selected.version.candidate_index if selected else None
                ),
                "selectedVersion": selected.version.version if selected else None,
                "totalRemovedSamples": (
                    selected.version.total_removed_samples if selected else 0
                ),
                "candidates": [
                    _version_evaluation_payload(item, sample_rate)
                    for item in versions
                ],
            },
        )
        if selected is None:
            rejection_details = "; ".join(
                f"candidate #{item.version.candidate_index}: "
                + ", ".join(item.hard_evaluation.reasons)
                for item in originals
            )
            raise ValueError(
                f"No acceptable connect candidate for segment "
                f"#{segment_index}: {rejection_details}."
            )
        return WaveformSelection(
            selected_candidate_index=selected.version.candidate_index,
            selected_version=selected.version.version,
            waveform=selected.version.waveform,
            evaluations=tuple(
                item.hard_evaluation for item in originals
            ),
        )
