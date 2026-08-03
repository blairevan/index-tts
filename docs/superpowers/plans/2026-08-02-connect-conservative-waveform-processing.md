# IndexTTS `connect` Conservative Waveform Processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `connect` produce a stable audible effect by conservatively shortening only aligned low-energy regions inside the tag, then realigning and selecting the best original or processed candidate.

**Architecture:** Keep pure alignment models and scoring in `connect_candidate_selector.py`, move runtime candidate/debug orchestration to `connect_candidate_pipeline.py`, and add a dependency-light `connect_waveform_processor.py` for guarded RMS analysis, zero-crossing cuts, and equal-power crossfades. Every processed candidate is realigned and quality-checked; unsafe edits fall back to the original waveform, whose real sample count continues to drive the existing subtitle timeline.

**Tech Stack:** Python 3.10+, PyTorch 2.8, torchaudio 2.8, NumPy 1.26, FunASR 1.3.22, `unittest`, `uv`.

## Global Constraints

- Process only adjacent CJK boundaries inside explicit `ConnectSpan` ranges.
- Default processing mode is `conservative`; `off` preserves the current candidate-only path.
- Use `5ms` RMS frames, `2.5ms` hops, `20ms` guards, `30ms` minimum low-energy duration, `20ms` residual low-energy duration, `120ms` maximum shortening, `8ms` equal-power crossfade, `18dB` relative drop, `-40dBFS` absolute ceiling, and `3ms` zero-crossing search.
- A frame is removable only when it satisfies both the relative and absolute energy thresholds.
- Never edit voiced frames, pause actions, text outside a `connect` range, or an ordinary no-`connect` segment.
- Process multiple boundaries from the largest original sample index to the smallest.
- Realign and quality-check every processed waveform before it can participate in final ranking.
- If processing is unsafe or post-validation fails, retain the original valid candidate.
- Fail a segment only when all original candidates fail alignment or audio-quality validation.
- Use the selected waveform's actual sample count for segment duration and cumulative subtitle offset.
- Keep one output subtitle per regeneration request; never split subtitle timing after synthesis.
- Add no new dependencies.
- Leave all changes in the working tree; do not create a Git commit.

---

## File Structure

- Create `connect_candidate_pipeline.py`: runtime waveform metrics, candidate WAV/JSON publication, original/processed version orchestration, fallback, and final selection.
- Create `connect_waveform_processor.py`: immutable processing models, aligned-boundary input, RMS analysis, safe edit planning, zero-crossing selection, crossfade, and pause measurement.
- Modify `connect_candidate_selector.py`: retain pure timestamp normalization, alignment mapping, hard quality evaluation, stable gap evaluation, and FunASR adapter; export `build_aligned_boundaries()`.
- Modify `cli_v2.py`: import the runtime pipeline from its new module, expose two processing arguments, validate them, and pass processing options per normal action and replacement.
- Modify `indextts/infer_v2.py`: pass the selected original or processed waveform through the existing sample-count timestamp path and log the selected version.
- Create `tests/test_connect_waveform_processor.py`: deterministic tensor tests for energy detection, guarded editing, crossfade, and multiple boundaries.
- Modify `tests/test_connect_candidate_selector.py`: keep pure selector/aligner tests and add runtime pipeline fallback and version-ranking tests.
- Modify `tests/test_cli_v2_subtitles.py`: processing-mode and per-replacement option contracts.
- Modify `docs/README_zh.md`, `docs/markup_features_zh.md`, `docs/connect_continuous_speech_server_test_zh.md`, and `docs/audio_segment_regeneration_reusable_guide_zh.md`: behavior, parameters, debug layout, server A/B, and revision history.

---

### Task 1: Separate Pure Scoring from Runtime Candidate Orchestration

**Files:**
- Create: `connect_candidate_pipeline.py`
- Modify: `connect_candidate_selector.py:334-625`
- Modify: `cli_v2.py:12-21`
- Modify: `tests/test_connect_candidate_selector.py:1-309`

**Interfaces:**
- Consumes: `CandidateData`, `CandidateEvaluation`, `CharacterTimestamp`, `ConnectSelectionOptions`, `FunASRAligner`, `evaluate_candidate()` from `connect_candidate_selector.py`.
- Produces: `ConnectCandidateSelector.select(segment, candidate_waveforms, sample_rate, speech_speed, segment_index, debug_dir) -> WaveformSelection` from `connect_candidate_pipeline.py` with unchanged behavior.

- [ ] **Step 1: Add a failing import-boundary test**

Add to `tests/test_connect_candidate_selector.py`:

```python
class CandidateModuleBoundaryTests(unittest.TestCase):
    """Keep pure scoring independent from runtime audio publication."""

    def test_runtime_selector_lives_in_pipeline_module(self) -> None:
        """Import runtime orchestration from its focused module."""
        from connect_candidate_pipeline import ConnectCandidateSelector

        self.assertEqual(
            "connect_candidate_pipeline",
            ConnectCandidateSelector.__module__,
        )
```

- [ ] **Step 2: Run the focused test and confirm the red state**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_candidate_selector.py' -v
```

Expected: `ModuleNotFoundError: No module named 'connect_candidate_pipeline'`.

- [ ] **Step 3: Move runtime-only models and functions without changing behavior**

Move these definitions from `connect_candidate_selector.py` to `connect_candidate_pipeline.py`:

```python
import numpy


@dataclass(frozen=True)
class WaveformSelection:
    """Return the selected runtime waveform and its evaluation details."""

    selected_candidate_index: int
    selected_version: str
    waveform: object
    evaluations: tuple[CandidateEvaluation, ...]


def waveform_array(waveform: object) -> numpy.ndarray:
    """Convert a tensor-like waveform to normalized float64 samples."""


def candidate_metrics(
    candidate_index: int,
    waveform: object,
    sample_rate: int,
    timestamps: tuple[CharacterTimestamp, ...],
) -> CandidateData:
    """Calculate normalized quality metrics for one waveform."""


class ConnectCandidateSelector:
    """Publish, align, validate, and select runtime candidates."""
```

Also move `_save_candidate_wav()`, `_write_json()`, `_json_number()`, timestamp/evaluation JSON serialization, and current `select()` implementation. Rename private helpers to module-private names after the move. Set the current path's `selected_version` to `"original"`.

Keep `CharacterTimestamp`, `CandidateData`, `GapMeasurement`, `CandidateEvaluation`, `SelectionResult`, `ConnectSelectionOptions`, `evaluate_candidate()`, `select_best_candidate()`, `normalize_funasr_timestamps()`, and `FunASRAligner` in `connect_candidate_selector.py`.

- [ ] **Step 4: Update imports without compatibility shims**

In `cli_v2.py`:

```python
from connect_candidate_pipeline import ConnectCandidateSelector
from connect_candidate_selector import (
    ConnectSelectionOptions,
    FunASRAligner,
)
```

In `tests/test_connect_candidate_selector.py`, import runtime selector from `connect_candidate_pipeline` and pure models from `connect_candidate_selector`.

Update the existing fake aligner's candidate index parsing for the new versioned filenames:

```python
match = re.search(r"candidate_(\d{3})", Path(wav_path).stem)
if match is None:
    raise ValueError(f"Unexpected candidate path: {wav_path}")
candidate_index = int(match.group(1))
```

- [ ] **Step 5: Run existing connect tests**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_candidate_selector.py' -v
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_cli_v2_subtitles.py' -v
```

Expected: all tests pass with the existing original-only candidate behavior.

- [ ] **Step 6: Review the extraction without committing**

Run:

```bash
git diff --check
git diff -- connect_candidate_selector.py connect_candidate_pipeline.py cli_v2.py tests/test_connect_candidate_selector.py
```

Expected: no scoring, thresholds, filenames, or selection behavior changes beyond `selected_version="original"`.

---

### Task 2: Immutable Processing Models and Low-Energy Measurement

**Files:**
- Create: `connect_waveform_processor.py`
- Create: `tests/test_connect_waveform_processor.py`

**Interfaces:**
- Consumes: a two-dimensional `torch.Tensor`, sample rate, and `Sequence[AlignedBoundary]`.
- Produces: `ConservativeProcessingOptions`, `AlignedBoundary`, `BoundaryEnergy`, `BoundaryEdit`, `PauseMetrics`, `analyze_boundary_energy()`, and `measure_low_energy_pauses()`.

- [ ] **Step 1: Write failing energy-analysis tests**

Create `tests/test_connect_waveform_processor.py`:

```python
"""Tests for guarded low-energy processing inside connect spans."""

import unittest

import torch

from connect_waveform_processor import (
    AlignedBoundary,
    ConservativeProcessingOptions,
    analyze_boundary_energy,
    measure_low_energy_pauses,
)


SAMPLE_RATE = 1000


def waveform_with_center_silence(silence_samples: int) -> torch.Tensor:
    """Build voiced shoulders around a configurable silent center."""
    left = torch.full((1, 100), 0.2, dtype=torch.float32)
    silence = torch.zeros((1, silence_samples), dtype=torch.float32)
    right = torch.full((1, 100), -0.2, dtype=torch.float32)
    return torch.cat((left, silence, right), dim=1)


class BoundaryEnergyTests(unittest.TestCase):
    """Verify adaptive low-energy detection and guards."""

    def test_detects_only_silence_between_guards(self) -> None:
        """Locate a removable center without touching voiced shoulders."""
        waveform = waveform_with_center_silence(100)
        boundary = AlignedBoundary("门", "户", 100, 200)
        options = ConservativeProcessingOptions(
            frame_ms=5.0,
            hop_ms=2.5,
            boundary_guard_ms=20.0,
            minimum_low_energy_ms=30.0,
            residual_gap_ms=20.0,
            maximum_shorten_ms=120.0,
            crossfade_ms=8.0,
            relative_drop_db=18.0,
            absolute_ceiling_dbfs=-40.0,
            zero_crossing_search_ms=3.0,
        )

        energy = analyze_boundary_energy(
            waveform,
            SAMPLE_RATE,
            boundary,
            options,
        )

        self.assertEqual(120, energy.search_start_sample)
        self.assertEqual(180, energy.search_end_sample)
        self.assertEqual(120, energy.low_energy_start_sample)
        self.assertEqual(180, energy.low_energy_end_sample)

    def test_short_low_energy_region_is_not_removable(self) -> None:
        """Reject a center shorter than the configured minimum."""
        waveform = waveform_with_center_silence(20)
        boundary = AlignedBoundary("舞", "蹈", 100, 120)

        energy = analyze_boundary_energy(
            waveform,
            SAMPLE_RATE,
            boundary,
            ConservativeProcessingOptions(),
        )

        self.assertEqual("protected_region_overlap", energy.skip_reason)

    def test_pause_metrics_use_longest_continuous_low_energy_run(self) -> None:
        """Measure audible pause rather than the entire aligned token gap."""
        waveform = waveform_with_center_silence(100)
        metrics = measure_low_energy_pauses(
            waveform,
            SAMPLE_RATE,
            (AlignedBoundary("门", "户", 100, 200),),
            ConservativeProcessingOptions(),
        )

        self.assertEqual(60.0, metrics.max_pause_ms)
        self.assertEqual(60.0, metrics.total_pause_ms)
```

- [ ] **Step 2: Run the new test file and confirm the red state**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_waveform_processor.py' -v
```

Expected: import failure for missing `connect_waveform_processor`.

- [ ] **Step 3: Implement validated immutable models**

Create `connect_waveform_processor.py` with:

```python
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
        """Validate finite positive durations and negative dBFS ceiling."""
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
            raise ValueError("connect processing durations must be positive and finite.")
        if not math.isfinite(self.relative_drop_db) or self.relative_drop_db <= 0:
            raise ValueError("connect relative energy drop must be positive and finite.")
        if not math.isfinite(self.absolute_ceiling_dbfs) or self.absolute_ceiling_dbfs >= 0:
            raise ValueError("connect absolute energy ceiling must be finite and below 0dBFS.")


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
```

- [ ] **Step 4: Implement normalized RMS analysis**

Implement these exact entrypoints:

```python
def samples_for_ms(milliseconds: float, sample_rate: int) -> int:
    """Convert milliseconds to a positive rounded sample count."""


def normalized_analysis_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Return a mono float64 analysis waveform in the range [-1, 1]."""


def analyze_boundary_energy(
    waveform: torch.Tensor,
    sample_rate: int,
    boundary: AlignedBoundary,
    options: ConservativeProcessingOptions,
) -> BoundaryEnergy:
    """Find the longest guarded low-energy run for one boundary."""


def measure_low_energy_pauses(
    waveform: torch.Tensor,
    sample_rate: int,
    boundaries: Sequence[AlignedBoundary],
    options: ConservativeProcessingOptions,
) -> PauseMetrics:
    """Measure longest and total continuous low-energy pauses."""
```

Algorithm requirements:

1. Require a finite, non-empty, two-dimensional waveform and positive sample rate.
2. Average channels only for analysis; retain original channels for editing.
3. Divide by `32768.0` only when absolute peak exceeds `1.5`.
4. Clamp all windows to waveform sample bounds.
5. Build local reference samples from `80ms` before `left_end_ms` and `80ms` after `right_start_ms`.
6. If both reference windows lack samples above `1e-5`, return `missing_local_reference`.
7. Calculate frame RMS and finite dBFS with a `1e-12` floor.
8. Mark a frame low-energy only when its dBFS is no greater than both `local_reference_dbfs - relative_drop_db` and `absolute_ceiling_dbfs`.
9. Convert the longest consecutive low-energy frame run back to clamped sample indexes.
10. Return `no_continuous_low_energy_region` when its duration is below `minimum_low_energy_ms`.

- [ ] **Step 5: Run energy tests and style checks**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_waveform_processor.py' -v
pycodestyle connect_waveform_processor.py tests/test_connect_waveform_processor.py \
  --max-line-length=100
```

Expected: all energy tests pass and pycodestyle prints nothing.

---

### Task 3: Guarded Cutting, Zero-Crossing Selection, and Equal-Power Crossfade

**Files:**
- Modify: `connect_waveform_processor.py`
- Modify: `tests/test_connect_waveform_processor.py`

**Interfaces:**
- Consumes: `torch.Tensor`, sample rate, `Sequence[AlignedBoundary]`, `ConservativeProcessingOptions`.
- Produces: `ProcessedCandidate`, `find_low_amplitude_crossing()`, `apply_equal_power_edit()`, and `process_connect_waveform()`.

- [ ] **Step 1: Write failing waveform-edit tests**

Append to `tests/test_connect_waveform_processor.py`:

```python
from connect_waveform_processor import process_connect_waveform


class ConservativeWaveformEditTests(unittest.TestCase):
    """Verify sample-safe shortening and fallback behavior."""

    def test_shortens_only_the_silent_center(self) -> None:
        """Preserve voiced outer samples while shortening the center."""
        waveform = waveform_with_center_silence(160)
        result = process_connect_waveform(
            waveform,
            SAMPLE_RATE,
            (AlignedBoundary("门", "户", 100, 260),),
            ConservativeProcessingOptions(),
        )

        self.assertTrue(result.edits[0].processed)
        self.assertLessEqual(result.total_removed_samples, 120)
        self.assertEqual(
            waveform.shape[-1] - result.total_removed_samples,
            result.waveform.shape[-1],
        )
        torch.testing.assert_close(result.waveform[:, :80], waveform[:, :80])
        torch.testing.assert_close(result.waveform[:, -80:], waveform[:, -80:])

    def test_keeps_original_when_no_safe_region_exists(self) -> None:
        """Return an identical tensor when guarded analysis rejects editing."""
        waveform = torch.full((1, 300), 0.2, dtype=torch.float32)
        result = process_connect_waveform(
            waveform,
            SAMPLE_RATE,
            (AlignedBoundary("舞", "蹈", 100, 200),),
            ConservativeProcessingOptions(),
        )

        self.assertEqual(0, result.total_removed_samples)
        torch.testing.assert_close(result.waveform, waveform)

    def test_processes_multiple_boundaries_from_right_to_left(self) -> None:
        """Keep original alignment coordinates valid for every edit."""
        waveform = torch.cat(
            (
                torch.full((1, 100), 0.2),
                torch.zeros((1, 100)),
                torch.full((1, 100), -0.2),
                torch.zeros((1, 100)),
                torch.full((1, 100), 0.2),
            ),
            dim=1,
        )
        result = process_connect_waveform(
            waveform,
            SAMPLE_RATE,
            (
                AlignedBoundary("课", "程", 100, 200),
                AlignedBoundary("门", "户", 300, 400),
            ),
            ConservativeProcessingOptions(),
        )

        self.assertEqual(2, sum(edit.processed for edit in result.edits))
        self.assertEqual(
            waveform.shape[-1] - result.total_removed_samples,
            result.waveform.shape[-1],
        )
```

- [ ] **Step 2: Run edit tests and confirm they fail**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_waveform_processor.py' -v
```

Expected: import failure for missing `process_connect_waveform`.

- [ ] **Step 3: Implement edit result and safe cut helpers**

Add:

```python
@dataclass(frozen=True)
class ProcessedCandidate:
    """Return a waveform and every guarded edit decision."""

    waveform: torch.Tensor
    edits: tuple[BoundaryEdit, ...]
    total_removed_samples: int


def find_low_amplitude_crossing(
    mono_waveform: torch.Tensor,
    target_sample: int,
    search_samples: int,
) -> int:
    """Find the closest sign change or minimum-amplitude sample."""


def apply_equal_power_edit(
    waveform: torch.Tensor,
    remove_start: int,
    remove_end: int,
    crossfade_samples: int,
) -> tuple[torch.Tensor, int]:
    """Remove a center and overlap its shoulders with equal-power gains."""


def process_connect_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    boundaries: Sequence[AlignedBoundary],
    options: ConservativeProcessingOptions,
) -> ProcessedCandidate:
    """Apply guarded edits from right to left and retain every decision."""
```

- [ ] **Step 4: Implement exact shortening rules**

For each `BoundaryEnergy`, calculate:

```python
low_energy_samples = low_energy_end - low_energy_start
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
core_removal_samples = requested_shortening - crossfade_samples
```

Skip with `maximum_shortening_is_zero` unless `requested_shortening > crossfade_samples > 0`. Center `core_removal_samples` inside the detected low-energy run, move its endpoints within the configured zero-crossing search, and reduce the core length if endpoint movement would exceed `maximum_samples` total shortening.

`apply_equal_power_edit()` must combine equal-length left and right shoulders with:

```python
theta = torch.linspace(
    0.0,
    torch.pi / 2,
    crossfade_samples,
    dtype=waveform.dtype,
    device=waveform.device,
)
mixed = left_shoulder * torch.cos(theta) + right_shoulder * torch.sin(theta)
```

The returned removed count must equal `input_frames - output_frames`. Reject an edit rather than clamp the waveform when the result contains non-finite values or a new peak above the original peak plus `1e-6`.

- [ ] **Step 5: Run waveform tests and compile**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_waveform_processor.py' -v
.venv/bin/python -m py_compile connect_waveform_processor.py
```

Expected: all tests pass and compilation exits zero.

---

### Task 4: Build Connect Boundaries from Alignment Offsets

**Files:**
- Modify: `connect_candidate_selector.py`
- Modify: `tests/test_connect_candidate_selector.py`

**Interfaces:**
- Consumes: `ForcedSegment`, `Sequence[CharacterTimestamp]`.
- Produces: `build_aligned_boundaries(segment, timestamps) -> tuple[AlignedBoundary, ...]`.

- [ ] **Step 1: Write failing mapping tests**

Add to `ConnectCandidateScoringTests`:

```python
def test_builds_only_boundaries_inside_connect_spans(self) -> None:
    """Exclude the boundary between marked and neighboring text."""
    segment = connected_segment()
    timestamps = candidate_with_gap(1, 20).timestamps

    boundaries = build_aligned_boundaries(segment, timestamps)

    self.assertEqual(5, len(boundaries))
    self.assertEqual(("课", "程"), (boundaries[0].left_text, boundaries[0].right_text))
    self.assertEqual(("首", "页"), (boundaries[-1].left_text, boundaries[-1].right_text))
    self.assertNotIn(
        ("页", "副"),
        {(item.left_text, item.right_text) for item in boundaries},
    )
```

- [ ] **Step 2: Run the focused test and confirm failure**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_candidate_selector.py' -v
```

Expected: import or name failure for `build_aligned_boundaries`.

- [ ] **Step 3: Export strict mapping and boundary construction**

Rename `_validate_alignment()` to `map_alignment_to_source_offsets()` and keep its current validation behavior. Add:

```python
def build_aligned_boundaries(
    segment: ForcedSegment,
    timestamps: Sequence[CharacterTimestamp],
) -> tuple[AlignedBoundary, ...]:
    """Build adjacent aligned boundaries only inside connect ranges."""
    mapping, reasons = map_alignment_to_source_offsets(segment, timestamps)
    if reasons:
        raise ValueError("; ".join(reasons))
    boundaries = []
    for span in segment.connect_spans:
        for left_index in range(span.start_char, span.end_char - 1):
            right_index = left_index + 1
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
```

Import `AlignedBoundary` from `connect_waveform_processor`. Update `evaluate_candidate()` to call the renamed mapping function.

- [ ] **Step 4: Run selector and waveform tests**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_candidate_selector.py' -v
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_waveform_processor.py' -v
```

Expected: all tests pass.

---

### Task 5: Process Every Candidate, Realign, Fall Back, and Rank Versions

**Files:**
- Modify: `connect_candidate_pipeline.py`
- Modify: `tests/test_connect_candidate_selector.py`

**Interfaces:**
- Consumes: `ConnectCandidateSelector`, `ConservativeProcessingOptions`, raw candidate tensors, original and processed alignments.
- Produces: `CandidateVersion`, `CandidateVersionEvaluation`, processed debug files, and `WaveformSelection.selected_version`.

- [ ] **Step 1: Add failing processed-version selection tests**

Add fake processor and aligner collaborators in `tests/test_connect_candidate_selector.py`:

```python
import torch

from connect_candidate_pipeline import ConnectCandidateSelector
from connect_waveform_processor import (
    AlignedBoundary,
    BoundaryEdit,
    ConservativeProcessingOptions,
    ProcessedCandidate,
)


def three_candidate_tensors() -> tuple[torch.Tensor, ...]:
    """Build three one-second candidates with one aligned silent center."""
    voiced_left = torch.full((1, 1102), 0.2, dtype=torch.float32)
    silence = torch.zeros((1, 2206), dtype=torch.float32)
    voiced_right = torch.full((1, 18742), -0.2, dtype=torch.float32)
    waveform = torch.cat((voiced_left, silence, voiced_right), dim=1)
    return tuple(waveform.clone() for _candidate_index in range(3))


class VersionAwareAligner:
    """Return complete timestamps and optionally fail processed versions."""

    def __init__(self, fail_processed: bool = False) -> None:
        """Configure whether processed paths lose their final timestamp."""
        self.fail_processed = fail_processed

    def align(self, wav_path: str, transcript: str) -> list[CharacterTimestamp]:
        """Return deterministic CJK timestamps for both candidate versions."""
        processed_shift_ms = 5 if "_processed.wav" in wav_path else 0
        timestamps = [
            CharacterTimestamp(
                character,
                index * 150 - (processed_shift_ms if index > 0 else 0),
                index * 150 + 50 - (processed_shift_ms if index > 0 else 0),
            )
            for index, character in enumerate(transcript)
            if "\u3400" <= character <= "\u9fff"
        ]
        if self.fail_processed and "_processed.wav" in wav_path:
            return timestamps[:-1]
        return timestamps


class RemovingProcessor:
    """Remove a deterministic silent center from every candidate."""

    def process(self, waveform, sample_rate, boundaries, options):
        """Return a shorter waveform with one successful edit."""
        del sample_rate, boundaries, options
        edited = torch.cat((waveform[:, :2000], waveform[:, 2100:]), dim=1)
        return ProcessedCandidate(
            waveform=edited,
            edits=(
                BoundaryEdit(
                    left_text="课",
                    right_text="程",
                    original_gap_ms=100.0,
                    search_start_sample=120,
                    search_end_sample=180,
                    low_energy_start_sample=125,
                    low_energy_end_sample=175,
                    removed_samples=100,
                    crossfade_samples=8,
                    processed=True,
                    skip_reason=None,
                ),
            ),
            total_removed_samples=100,
        )


class ProcessedVersionTests(unittest.TestCase):
    """Verify processed selection and safe original fallback."""

    def test_selects_processed_version_when_audible_pause_improves(self) -> None:
        """Prefer a safe processed version with a lower acoustic pause score."""
        with tempfile.TemporaryDirectory() as temp_dir:
            selector = ConnectCandidateSelector(
                aligner=VersionAwareAligner(),
                options=ConnectSelectionOptions(),
                processing_options=ConservativeProcessingOptions(),
                processor=RemovingProcessor(),
            )
            result = selector.select(
                segment=connected_segment(),
                candidate_waveforms=three_candidate_tensors(),
                sample_rate=22050,
                speech_speed=1.0,
                segment_index=1,
                debug_dir=temp_dir,
            )

            segment_dir = Path(temp_dir) / "segment_001"
            self.assertTrue(
                (segment_dir / "candidate_001_original.wav").is_file()
            )
            self.assertTrue(
                (segment_dir / "candidate_001_processed.wav").is_file()
            )
            self.assertTrue(
                (segment_dir / "candidate_001_edits.json").is_file()
            )

        self.assertEqual("processed", result.selected_version)

    def test_post_alignment_failure_falls_back_to_original(self) -> None:
        """Keep the original candidate when edited alignment is incomplete."""
        with tempfile.TemporaryDirectory() as temp_dir:
            selector = ConnectCandidateSelector(
                aligner=VersionAwareAligner(fail_processed=True),
                options=ConnectSelectionOptions(),
                processing_options=ConservativeProcessingOptions(),
                processor=RemovingProcessor(),
            )
            result = selector.select(
                segment=connected_segment(),
                candidate_waveforms=three_candidate_tensors(),
                sample_rate=22050,
                speech_speed=1.0,
                segment_index=1,
                debug_dir=temp_dir,
            )

        self.assertEqual("original", result.selected_version)
```

- [ ] **Step 2: Run runtime pipeline tests and confirm red state**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_candidate_selector.py' -v
```

Expected: missing processor/version interfaces or `selected_version` remains `original`.

- [ ] **Step 3: Add version models and processor injection**

In `connect_candidate_pipeline.py`:

```python
from typing import Protocol, Sequence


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
```

Extend constructor:

```python
def __init__(
    self,
    aligner: FunASRAligner,
    options: ConnectSelectionOptions,
    processing_options: ConservativeProcessingOptions | None = None,
    processor: WaveformProcessor | None = None,
) -> None:
    """Store alignment, selection, and optional conservative processing."""
```

When `processor` is `None`, store `DefaultWaveformProcessor()`. Injection exists only to isolate deterministic unit tests.

- [ ] **Step 4: Implement original and processed version creation**

Use two passes. First collect every original candidate and calculate original-only duration/RMS medians. Then process accepted originals:

1. Save `candidate_NNN_original.wav`.
2. Align original and build `CandidateData` plus `AlignedBoundary` values.
3. After all originals are collected, calculate their duration and RMS medians.
4. Hard-evaluate every original against those medians.
5. When an original is accepted and processing is enabled, call the processor.
6. Always write `candidate_NNN_edits.json`.
7. When samples were removed, save `candidate_NNN_processed.wav`, realign it, build processed metrics, and hard-evaluate it against the original-only medians.
8. On processing exception, post-alignment failure, or post-quality failure, record the exact fallback reason and keep the original version.

Do not catch `KeyboardInterrupt` or `SystemExit`; catch `Exception` only around one candidate's processing and post-validation path.

- [ ] **Step 5: Implement stable version ranking**

Rank accepted versions with:

```python
score = (
    version.pause_metrics.max_pause_ms,
    version.pause_metrics.total_pause_ms,
    hard_evaluation.max_perceived_gap_ms,
    hard_evaluation.total_perceived_gap_ms,
    version.total_removed_samples / sample_rate,
    version.candidate_index,
    0 if version.version == "original" else 1,
)
```

Only original candidates determine the duration and RMS medians used for hard outlier validation. Processed versions compare against those same original medians, so edits cannot redefine their own acceptance baseline.

- [ ] **Step 6: Upgrade debug publication atomically**

Use these exact filenames:

```text
candidate_NNN_original.wav
candidate_NNN_original_alignment.json
candidate_NNN_processed.wav
candidate_NNN_processed_alignment.json
candidate_NNN_edits.json
selection.json
```

Write `selection.json` after every candidate attempt. Include `processingOptions`, `selectedCandidateIndex`, `selectedVersion`, `totalRemovedSamples`, version scores, fallback reasons, original/processed quality metrics, and strict finite JSON numbers. Continue refusing to overwrite existing paths.

- [ ] **Step 7: Run pipeline tests**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_connect_candidate_selector.py' -v
```

Expected: processed improvement, fallback, all-original failure, lazy FunASR, and debug tests pass.

---

### Task 6: CLI Processing Options and Selected-Version Logging

**Files:**
- Modify: `cli_v2.py`
- Modify: `indextts/infer_v2.py:774-797`
- Modify: `tests/test_cli_v2_subtitles.py`

**Interfaces:**
- Consumes: `--connect_processing`, `--connect_max_shorten_ms`, normal `speed`, and replacement `speechSpeed`.
- Produces: `build_connect_selector()`, per-action `ConservativeProcessingOptions`, unchanged subtitle contracts, and selected-version logs.

- [ ] **Step 1: Add failing CLI contract tests**

Add to `tests/test_cli_v2_subtitles.py`:

```python
def test_connect_defaults_to_conservative_processing(self) -> None:
    """Construct conservative processing for marked text by default."""
    selector = build_connect_selector(
        has_connect=True,
        connect_candidates=3,
        connect_max_gap_ms=None,
        connect_aligner_model="fa-zh",
        connect_aligner_device="cpu",
        connect_processing="conservative",
        connect_max_shorten_ms=120.0,
    )

    processing = selector.processing_options
    self.assertTrue(processing.enabled)
    self.assertEqual(120.0, processing.maximum_shorten_ms)


def test_connect_processing_off_preserves_candidate_only_path(self) -> None:
    """Disable waveform editing while retaining candidate selection."""
    selector = build_connect_selector(
        has_connect=True,
        connect_candidates=3,
        connect_max_gap_ms=None,
        connect_aligner_model="fa-zh",
        connect_aligner_device="cpu",
        connect_processing="off",
        connect_max_shorten_ms=120.0,
    )

    self.assertIsNone(selector.processing_options)


def test_no_connect_does_not_construct_runtime_selector(self) -> None:
    """Keep ordinary synthesis independent from alignment and processing."""
    selector = build_connect_selector(
        has_connect=False,
        connect_candidates=3,
        connect_max_gap_ms=None,
        connect_aligner_model="fa-zh",
        connect_aligner_device="cpu",
        connect_processing="conservative",
        connect_max_shorten_ms=120.0,
    )

    self.assertIsNone(selector)
```

- [ ] **Step 2: Run CLI tests and confirm red state**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_cli_v2_subtitles.py' -v
```

Expected: missing `connect_processing` arguments or selector processing options.

- [ ] **Step 3: Add and validate CLI arguments**

Add:

```python
parser.add_argument(
    "--connect_processing",
    choices=("conservative", "off"),
    default="conservative",
    help="Conservative low-energy processing inside connect spans",
)
parser.add_argument(
    "--connect_max_shorten_ms",
    type=float,
    default=120.0,
    help="Maximum total shortening for one connect character boundary",
)
```

Reject non-finite or non-positive maximum shortening before model initialization.

- [ ] **Step 4: Add the focused selector factory**

Implement in `cli_v2.py`:

```python
def build_connect_selector(
    has_connect: bool,
    connect_candidates: int,
    connect_max_gap_ms: float | None,
    connect_aligner_model: str,
    connect_aligner_device: str,
    connect_processing: str,
    connect_max_shorten_ms: float,
) -> ConnectCandidateSelector | None:
    """Construct connect runtime components only for marked text."""
    if not has_connect:
        return None
    processing_options = (
        ConservativeProcessingOptions(
            maximum_shorten_ms=connect_max_shorten_ms,
        )
        if connect_processing == "conservative"
        else None
    )
    return ConnectCandidateSelector(
        aligner=FunASRAligner(
            model=connect_aligner_model,
            device=connect_aligner_device,
        ),
        options=ConnectSelectionOptions(
            candidate_count=connect_candidates,
            max_gap_ms=connect_max_gap_ms,
        ),
        processing_options=processing_options,
    )
```

Reject a processing mode outside `{"conservative", "off"}` even for direct function callers.

- [ ] **Step 5: Pass processing options through normal and regeneration paths**

Extend `concatenate_audio_actions()` with:

```python
connect_processing="conservative",
connect_max_shorten_ms=120.0,
```

Call `build_connect_selector()` after structured Markup parsing. Pass the same mode to normal synthesis. For regeneration, construct it separately for every replacement call and continue passing `request.speech_speed` as `connect_speech_speed`.

- [ ] **Step 6: Log selected version in model inference**

Change the connect selection log in `indextts/infer_v2.py` to:

```python
print(
    f">> [connect] segment {seg_idx + 1} selected "
    f"candidate {selection.selected_candidate_index}/{candidate_count} "
    f"version={selection.selected_version}"
)
```

Do not change timestamp calculation: it already reads `wav.shape[-1]` from the selected waveform.

- [ ] **Step 7: Run CLI, timeline, and compile tests**

Run:

```bash
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_cli_v2_subtitles.py' -v
.venv/bin/python -m unittest discover \
  -s tests \
  -p 'test_audio_segment_regenerator.py' -v
.venv/bin/python -m py_compile \
  cli_v2.py \
  indextts/infer_v2.py \
  connect_candidate_selector.py \
  connect_candidate_pipeline.py \
  connect_waveform_processor.py
```

Expected: all tests pass; compilation exits zero.

---

### Task 7: Documentation, Revision Records, and Server Acceptance

**Files:**
- Modify: `docs/README_zh.md`
- Modify: `docs/markup_features_zh.md`
- Modify: `docs/connect_continuous_speech_server_test_zh.md`
- Modify: `docs/audio_segment_regeneration_reusable_guide_zh.md`
- Modify: `docs/superpowers/specs/2026-08-02-connect-conservative-waveform-processing-design.md` only for implementation-level clarification that does not change approved behavior.

**Interfaces:**
- Consumes: completed CLI behavior and debug schema.
- Produces: deployment, A/B listening, waveform invariants, subtitle checks, and failure commands.

- [ ] **Step 1: Update user-facing semantics and revision tables**

Document:

- `connect` defaults to conservative processing.
- `off` retains Best-of-3 without waveform editing.
- Only aligned low-energy regions inside the tag can be shortened.
- `120ms` is a per-boundary maximum, not a guaranteed removal amount.
- Unsafe edits fall back to original candidates.
- Processed sample count drives subtitles and cumulative offsets.

Add a `2026-08-02` revision entry to every relevant Chinese guide.

- [ ] **Step 2: Update server command and debug checks**

Add these arguments to the successful GPU command:

```bash
--connect_processing conservative \
--connect_max_shorten_ms 120 \
--connect_debug_dir "$INDEXTTS_TEST_DIR/connect-debug"
```

Update the debug inspection script to assert:

```python
assert data["selectedVersion"] in {"original", "processed"}
if data["selectedVersion"] == "processed":
    assert data["totalRemovedSamples"] > 0
```

Require listening comparison of every `_original.wav`, every existing `_processed.wav`, and the selected final version.

- [ ] **Step 3: Add a processing-off A/B command**

Use a new output and debug directory:

```bash
uv run cli_v2.py \
  --fp16 \
  -v "$INDEXTTS_VOICE" \
  -o "$INDEXTTS_TEST_DIR/candidate-connect-off.mp3" \
  --source_audio "$INDEXTTS_SOURCE_AUDIO" \
  --source_subtitle "$INDEXTTS_SOURCE_SUBTITLE" \
  --regenerate_segments '[["00:00:02.416","00:00:06.444","\u0001[connect:课程门户首页\u0001]副屏组件，",1]]' \
  --srt "$INDEXTTS_TEST_DIR/candidate-connect-off.srt" \
  --json_subtitle "$INDEXTTS_TEST_DIR/candidate-connect-off.json" \
  --connect_processing off \
  --connect_debug_dir "$INDEXTTS_TEST_DIR/connect-off-debug"
```

Compare this output with conservative mode using the same reference voice and source audio.

- [ ] **Step 4: Run complete local verification**

Run:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile \
  cli_v2.py \
  indextts/infer_v2.py \
  audio_segment_regenerator.py \
  connect_markup.py \
  connect_candidate_selector.py \
  connect_candidate_pipeline.py \
  connect_waveform_processor.py
pycodestyle \
  connect_markup.py \
  connect_candidate_selector.py \
  connect_candidate_pipeline.py \
  connect_waveform_processor.py \
  tests/test_connect_markup.py \
  tests/test_connect_candidate_selector.py \
  tests/test_connect_waveform_processor.py \
  --max-line-length=100
uv lock --check
git diff --check
```

Expected: all tests pass, compile and lock checks exit zero, and style/diff checks print nothing.

- [ ] **Step 5: Run server-only GPU and listening acceptance**

On the GPU server, run both conservative and off commands. Confirm:

- No-connect logs show one candidate and no waveform processor.
- Connect logs show three original candidates and `version=original|processed`.
- Every processed edit lies inside the matching `connect` boundary and removes no more than `120ms`.
- Processed output has no swallowed character, repeated tail, click, clipping, or abrupt rhythm.
- `[connect:课程门户首页]副屏组件` does not force the external `首页/副屏` boundary.
- Short `[connect:舞蹈]` either improves its one internal boundary safely or records a no-edit reason.
- One replacement request still yields one replacement subtitle.
- The last subtitle ends no later than the final MP3 duration plus `10ms` tolerance.

- [ ] **Step 6: Review the full working tree without committing**

Run:

```bash
git status --short
git diff --check
git diff --stat
```

Report local logic evidence separately from real FunASR, GPU, and listening evidence. Do not stage or commit files.
