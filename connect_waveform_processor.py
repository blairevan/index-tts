"""Apply guarded low-energy processing inside connect spans."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch


@dataclass(frozen=True)
class ConservativeProcessingOptions:
    """Configure guarded low-energy compression inside connect spans."""

    enabled: bool = True
    frame_ms: float = 5.0
    hop_ms: float = 2.5
    boundary_guard_ms: float = 20.0
    minimum_low_energy_ms: float = 30.0
    residual_gap_ms: float = 20.0
    maximum_shorten_ms: float = 120.0
    crossfade_ms: float = 8.0
    relative_drop_db: float = 18.0
    absolute_ceiling_dbfs: float = -40.0
    zero_crossing_search_ms: float = 3.0

    def __post_init__(self) -> None:
        """Validate finite positive durations and a negative dBFS ceiling."""
        durations = (
            self.frame_ms,
            self.hop_ms,
            self.boundary_guard_ms,
            self.minimum_low_energy_ms,
            self.residual_gap_ms,
            self.maximum_shorten_ms,
            self.crossfade_ms,
            self.zero_crossing_search_ms,
        )
        if any(not math.isfinite(value) or value <= 0 for value in durations):
            raise ValueError(
                "connect processing durations must be positive and finite."
            )
        if not math.isfinite(self.relative_drop_db) or self.relative_drop_db <= 0:
            raise ValueError(
                "connect relative energy drop must be positive and finite."
            )
        if (
            not math.isfinite(self.absolute_ceiling_dbfs)
            or self.absolute_ceiling_dbfs >= 0
        ):
            raise ValueError(
                "connect absolute energy ceiling must be finite and below 0dBFS."
            )


@dataclass(frozen=True)
class AlignedBoundary:
    """Represent one adjacent character boundary in milliseconds."""

    left_text: str
    right_text: str
    left_end_ms: int
    right_start_ms: int


@dataclass(frozen=True)
class BoundaryEnergy:
    """Describe the guarded energy search result for one boundary."""

    boundary: AlignedBoundary
    search_start_sample: int
    search_end_sample: int
    low_energy_start_sample: int | None
    low_energy_end_sample: int | None
    local_reference_dbfs: float | None
    threshold_dbfs: float | None
    skip_reason: str | None


@dataclass(frozen=True)
class BoundaryEdit:
    """Describe one attempted connect-boundary edit."""

    left_text: str
    right_text: str
    original_gap_ms: float
    search_start_sample: int
    search_end_sample: int
    low_energy_start_sample: int | None
    low_energy_end_sample: int | None
    removed_samples: int
    crossfade_samples: int
    processed: bool
    skip_reason: str | None


@dataclass(frozen=True)
class PauseMetrics:
    """Summarize audible low-energy pauses for stable ranking."""

    max_pause_ms: float
    total_pause_ms: float


@dataclass(frozen=True)
class ProcessedCandidate:
    """Return a waveform and every guarded edit decision."""

    waveform: torch.Tensor
    edits: tuple[BoundaryEdit, ...]
    total_removed_samples: int


def samples_for_ms(milliseconds: float, sample_rate: int) -> int:
    """Convert milliseconds to a positive rounded sample count."""
    if sample_rate <= 0:
        raise ValueError("sample rate must be positive.")
    if not math.isfinite(milliseconds) or milliseconds <= 0:
        raise ValueError("milliseconds must be positive and finite.")
    return max(1, round(milliseconds * sample_rate / 1000.0))


def normalized_analysis_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Return a mono float64 analysis waveform normalized near [-1, 1]."""
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("waveform must be a torch.Tensor.")
    if waveform.ndim != 2 or waveform.numel() == 0:
        raise ValueError("waveform must be a non-empty two-dimensional tensor.")
    analysis = waveform.detach().to(dtype=torch.float64).mean(dim=0)
    if not bool(torch.isfinite(analysis).all()):
        raise ValueError("waveform must contain only finite samples.")
    peak = float(torch.max(torch.abs(analysis)).item())
    if peak > 1.5:
        analysis = analysis / 32768.0
    return analysis


def _dbfs_from_rms(rms: float) -> float:
    """Convert an RMS value to a finite dBFS value."""
    return 20.0 * math.log10(max(rms, 1e-12))


def _window_rms(samples: torch.Tensor) -> float:
    """Calculate RMS for a non-empty mono sample window."""
    if samples.numel() == 0:
        return 0.0
    return float(torch.sqrt(torch.mean(torch.square(samples))).item())


def _longest_low_energy_run(
    analysis: torch.Tensor,
    search_start: int,
    search_end: int,
    frame_samples: int,
    hop_samples: int,
    threshold_dbfs: float,
) -> tuple[int, int] | None:
    """Return the longest consecutive low-energy frame run."""
    frame_starts = range(search_start, search_end, hop_samples)
    runs: list[tuple[int, int]] = []
    current_start: int | None = None
    current_end: int | None = None
    for frame_start in frame_starts:
        frame_end = min(frame_start + frame_samples, search_end)
        is_low = _dbfs_from_rms(
            _window_rms(analysis[frame_start:frame_end])
        ) <= threshold_dbfs
        if is_low:
            if current_start is None:
                current_start = frame_start
            current_end = frame_end
        elif current_start is not None and current_end is not None:
            runs.append((current_start, current_end))
            current_start = None
            current_end = None
    if current_start is not None and current_end is not None:
        runs.append((current_start, current_end))
    if not runs:
        return None
    return max(runs, key=lambda run: (run[1] - run[0], -run[0]))


def analyze_boundary_energy(
    waveform: torch.Tensor,
    sample_rate: int,
    boundary: AlignedBoundary,
    options: ConservativeProcessingOptions,
) -> BoundaryEnergy:
    """Find the longest guarded low-energy run for one boundary."""
    if sample_rate <= 0:
        raise ValueError("sample rate must be positive.")
    analysis = normalized_analysis_waveform(waveform)
    sample_count = analysis.numel()
    left_end = min(
        sample_count,
        max(0, round(boundary.left_end_ms * sample_rate / 1000.0)),
    )
    right_start = min(
        sample_count,
        max(0, round(boundary.right_start_ms * sample_rate / 1000.0)),
    )
    guard = samples_for_ms(options.boundary_guard_ms, sample_rate)
    search_start = min(sample_count, max(0, left_end + guard))
    search_end = min(sample_count, max(0, right_start - guard))
    if search_end <= search_start:
        return BoundaryEnergy(
            boundary,
            search_start,
            search_end,
            None,
            None,
            None,
            None,
            "protected_region_overlap",
        )

    reference_width = samples_for_ms(80.0, sample_rate)
    left_reference = analysis[max(0, left_end - reference_width):left_end]
    right_reference = analysis[
        right_start:min(sample_count, right_start + reference_width)
    ]
    references = torch.cat((left_reference, right_reference))
    voiced_reference = references[torch.abs(references) > 1e-5]
    if voiced_reference.numel() == 0:
        return BoundaryEnergy(
            boundary,
            search_start,
            search_end,
            None,
            None,
            None,
            None,
            "missing_local_reference",
        )

    local_reference_dbfs = _dbfs_from_rms(_window_rms(voiced_reference))
    threshold_dbfs = min(
        local_reference_dbfs - options.relative_drop_db,
        options.absolute_ceiling_dbfs,
    )
    low_run = _longest_low_energy_run(
        analysis,
        search_start,
        search_end,
        samples_for_ms(options.frame_ms, sample_rate),
        samples_for_ms(options.hop_ms, sample_rate),
        threshold_dbfs,
    )
    minimum_samples = samples_for_ms(options.minimum_low_energy_ms, sample_rate)
    if low_run is None or low_run[1] - low_run[0] < minimum_samples:
        return BoundaryEnergy(
            boundary,
            search_start,
            search_end,
            None,
            None,
            local_reference_dbfs,
            threshold_dbfs,
            "no_continuous_low_energy_region",
        )
    return BoundaryEnergy(
        boundary,
        search_start,
        search_end,
        low_run[0],
        low_run[1],
        local_reference_dbfs,
        threshold_dbfs,
        None,
    )


def measure_low_energy_pauses(
    waveform: torch.Tensor,
    sample_rate: int,
    boundaries: Sequence[AlignedBoundary],
    options: ConservativeProcessingOptions,
) -> PauseMetrics:
    """Measure longest and total continuous low-energy pauses."""
    durations_ms: list[float] = []
    for boundary in boundaries:
        energy = analyze_boundary_energy(waveform, sample_rate, boundary, options)
        if (
            energy.low_energy_start_sample is not None
            and energy.low_energy_end_sample is not None
        ):
            durations_ms.append(
                (energy.low_energy_end_sample - energy.low_energy_start_sample)
                * 1000.0
                / sample_rate
            )
    return PauseMetrics(
        max_pause_ms=max(durations_ms, default=0.0),
        total_pause_ms=sum(durations_ms),
    )


def find_low_amplitude_crossing(
    mono_waveform: torch.Tensor,
    target_sample: int,
    search_samples: int,
) -> int:
    """Find the closest sign change or minimum-amplitude sample."""
    if mono_waveform.ndim != 1 or mono_waveform.numel() == 0:
        raise ValueError("mono waveform must be a non-empty one-dimensional tensor.")
    if search_samples < 0:
        raise ValueError("crossing search samples must not be negative.")
    sample_count = mono_waveform.numel()
    target = min(sample_count - 1, max(0, target_sample))
    window_start = max(0, target - search_samples)
    window_end = min(sample_count - 1, target + search_samples)
    crossings: list[int] = []
    for index in range(window_start + 1, window_end + 1):
        previous = float(mono_waveform[index - 1].item())
        current = float(mono_waveform[index].item())
        if current == 0.0 or previous == 0.0 or (previous < 0) != (current < 0):
            crossings.append(index)
    if crossings:
        return min(
            crossings,
            key=lambda index: (
                abs(index - target),
                abs(float(mono_waveform[index].item())),
                index,
            ),
        )
    return min(
        range(window_start, window_end + 1),
        key=lambda index: (
            abs(float(mono_waveform[index].item())),
            abs(index - target),
            index,
        ),
    )


def apply_equal_power_edit(
    waveform: torch.Tensor,
    remove_start: int,
    remove_end: int,
    crossfade_samples: int,
) -> tuple[torch.Tensor, int]:
    """Remove a center and overlap its shoulders with equal-power gains."""
    if waveform.ndim != 2 or waveform.numel() == 0:
        raise ValueError("waveform must be a non-empty two-dimensional tensor.")
    if crossfade_samples <= 0:
        raise ValueError("crossfade samples must be positive.")
    sample_count = waveform.shape[-1]
    if not (
        crossfade_samples <= remove_start < remove_end
        and remove_end + crossfade_samples <= sample_count
    ):
        raise ValueError("edit and crossfade must fit inside the waveform.")
    left_start = remove_start - crossfade_samples
    right_end = remove_end + crossfade_samples
    left_shoulder = waveform[:, left_start:remove_start]
    right_shoulder = waveform[:, remove_end:right_end]
    theta = torch.linspace(
        0.0,
        torch.pi / 2,
        crossfade_samples,
        dtype=waveform.dtype,
        device=waveform.device,
    )
    mixed = (
        left_shoulder * torch.cos(theta).unsqueeze(0)
        + right_shoulder * torch.sin(theta).unsqueeze(0)
    )
    edited = torch.cat(
        (waveform[:, :left_start], mixed, waveform[:, right_end:]),
        dim=1,
    )
    return edited, sample_count - edited.shape[-1]


def _skipped_edit(energy: BoundaryEnergy, reason: str) -> BoundaryEdit:
    """Build one unchanged edit record from an energy decision."""
    boundary = energy.boundary
    return BoundaryEdit(
        left_text=boundary.left_text,
        right_text=boundary.right_text,
        original_gap_ms=max(
            0.0,
            float(boundary.right_start_ms - boundary.left_end_ms),
        ),
        search_start_sample=energy.search_start_sample,
        search_end_sample=energy.search_end_sample,
        low_energy_start_sample=energy.low_energy_start_sample,
        low_energy_end_sample=energy.low_energy_end_sample,
        removed_samples=0,
        crossfade_samples=0,
        processed=False,
        skip_reason=reason,
    )


def _edit_boundary(
    waveform: torch.Tensor,
    analysis: torch.Tensor,
    sample_rate: int,
    energy: BoundaryEnergy,
    options: ConservativeProcessingOptions,
) -> tuple[torch.Tensor, BoundaryEdit]:
    """Apply one already-analyzed boundary edit or return it unchanged."""
    low_start = energy.low_energy_start_sample
    low_end = energy.low_energy_end_sample
    if energy.skip_reason is not None or low_start is None or low_end is None:
        return waveform, _skipped_edit(
            energy,
            energy.skip_reason or "missing_low_energy_region",
        )
    low_energy_samples = low_end - low_start
    residual_samples = samples_for_ms(options.residual_gap_ms, sample_rate)
    maximum_samples = samples_for_ms(options.maximum_shorten_ms, sample_rate)
    requested_shortening = min(
        maximum_samples,
        low_energy_samples - residual_samples,
    )
    crossfade_samples = min(
        samples_for_ms(options.crossfade_ms, sample_rate),
        requested_shortening - 1,
    )
    if requested_shortening <= crossfade_samples or crossfade_samples <= 0:
        return waveform, _skipped_edit(energy, "maximum_shortening_is_zero")

    core_samples = requested_shortening - crossfade_samples
    center = (low_start + low_end) // 2
    target_start = center - core_samples // 2
    target_end = target_start + core_samples
    crossing_search = samples_for_ms(
        options.zero_crossing_search_ms,
        sample_rate,
    )
    remove_start = find_low_amplitude_crossing(
        analysis,
        target_start,
        crossing_search,
    )
    remove_end = find_low_amplitude_crossing(
        analysis,
        target_end,
        crossing_search,
    )
    remove_start = max(low_start, remove_start)
    remove_end = min(low_end, remove_end)
    maximum_core = requested_shortening - crossfade_samples
    if remove_end - remove_start > maximum_core:
        excess = remove_end - remove_start - maximum_core
        remove_start += excess // 2
        remove_end -= excess - excess // 2
    if (
        remove_end <= remove_start
        or remove_start < crossfade_samples
        or remove_end + crossfade_samples > waveform.shape[-1]
    ):
        return waveform, _skipped_edit(energy, "crossfade_outside_waveform")

    original_peak = float(torch.max(torch.abs(waveform)).item())
    edited, removed_samples = apply_equal_power_edit(
        waveform,
        remove_start,
        remove_end,
        crossfade_samples,
    )
    edited_peak = float(torch.max(torch.abs(edited)).item())
    if not bool(torch.isfinite(edited).all()):
        return waveform, _skipped_edit(energy, "non_finite_processed_waveform")
    if edited_peak > original_peak + 1e-6:
        return waveform, _skipped_edit(energy, "processed_peak_increased")
    boundary = energy.boundary
    return edited, BoundaryEdit(
        left_text=boundary.left_text,
        right_text=boundary.right_text,
        original_gap_ms=max(
            0.0,
            float(boundary.right_start_ms - boundary.left_end_ms),
        ),
        search_start_sample=energy.search_start_sample,
        search_end_sample=energy.search_end_sample,
        low_energy_start_sample=low_start,
        low_energy_end_sample=low_end,
        removed_samples=removed_samples,
        crossfade_samples=crossfade_samples,
        processed=True,
        skip_reason=None,
    )


def process_connect_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    boundaries: Sequence[AlignedBoundary],
    options: ConservativeProcessingOptions,
) -> ProcessedCandidate:
    """Apply guarded edits from right to left and retain every decision."""
    analysis = normalized_analysis_waveform(waveform)
    energies = [
        analyze_boundary_energy(waveform, sample_rate, boundary, options)
        for boundary in boundaries
    ]
    if not options.enabled:
        edits = tuple(
            _skipped_edit(energy, "processing_disabled") for energy in energies
        )
        return ProcessedCandidate(waveform.clone(), edits, 0)

    edited_waveform = waveform.clone()
    indexed_energies = sorted(
        enumerate(energies),
        key=lambda item: item[1].search_start_sample,
        reverse=True,
    )
    edit_by_index: dict[int, BoundaryEdit] = {}
    total_removed_samples = 0
    for boundary_index, energy in indexed_energies:
        edited_waveform, edit = _edit_boundary(
            edited_waveform,
            analysis,
            sample_rate,
            energy,
            options,
        )
        edit_by_index[boundary_index] = edit
        total_removed_samples += edit.removed_samples
    edits = tuple(edit_by_index[index] for index in range(len(energies)))
    return ProcessedCandidate(
        waveform=edited_waveform,
        edits=edits,
        total_removed_samples=total_removed_samples,
    )
