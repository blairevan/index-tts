"""Tests for connect candidate alignment, validation, and selection."""

import sys
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from connect_candidate_selector import (
    CandidateData,
    CharacterTimestamp,
    ConnectSelectionOptions,
    FunASRAligner,
    build_aligned_boundaries,
    evaluate_candidate,
    select_best_candidate,
)
from connect_candidate_pipeline import ConnectCandidateSelector
from connect_markup import ConnectSpan, ForcedSegment, split_forced_segments
from connect_waveform_processor import (
    BoundaryEdit,
    ConservativeProcessingOptions,
    ProcessedCandidate,
)


def connected_segment() -> ForcedSegment:
    """Return a deterministic segment with one connect range."""
    return ForcedSegment(
        synthesis_text="课程门户首页副屏组件，",
        subtitle_text="课程门户首页副屏组件，",
        connect_spans=(ConnectSpan("课程门户首页", 0, 6),),
    )


def candidate_with_gap(candidate_index: int, gap_ms: int) -> CandidateData:
    """Build a valid candidate whose first internal gap is configurable."""
    timestamps = []
    start_ms = 0
    for index, character in enumerate("课程门户首页副屏组件"):
        end_ms = start_ms + 100
        timestamps.append(CharacterTimestamp(character, start_ms, end_ms))
        start_ms = end_ms + (gap_ms if index == 0 else 10)
    return CandidateData(
        candidate_index=candidate_index,
        duration_seconds=2.0,
        peak_abs=0.5,
        rms=0.1,
        rms_db=-20.0,
        clipped_sample_ratio=0.0,
        timestamps=tuple(timestamps),
    )


class ConnectCandidateScoringTests(unittest.TestCase):
    """Verify hard validation and stable gap ranking."""

    def test_selects_smallest_internal_gap(self) -> None:
        """Prefer the accepted candidate with the smallest worst gap."""
        result = select_best_candidate(
            segment=connected_segment(),
            candidates=(
                candidate_with_gap(1, 70),
                candidate_with_gap(2, 20),
                candidate_with_gap(3, 40),
            ),
            speech_speed=1.0,
            options=ConnectSelectionOptions(),
        )

        self.assertEqual(2, result.selected_candidate_index)

    def test_default_selects_best_candidate_without_absolute_gap_sla(self) -> None:
        """Use alignment gaps for ranking unless the caller requests a hard SLA."""
        result = select_best_candidate(
            segment=connected_segment(),
            candidates=(
                candidate_with_gap(1, 260),
                candidate_with_gap(2, 180),
                candidate_with_gap(3, 220),
            ),
            speech_speed=1.0,
            options=ConnectSelectionOptions(),
        )

        self.assertEqual(2, result.selected_candidate_index)

    def test_applies_final_speech_speed_to_gap(self) -> None:
        """Evaluate the gap heard after the requested time stretch."""
        evaluation = evaluate_candidate(
            segment=connected_segment(),
            candidate=candidate_with_gap(1, 70),
            speech_speed=0.8,
            duration_median_seconds=2.0,
            rms_median_db=-20.0,
            options=ConnectSelectionOptions(max_gap_ms=80.0),
        )

        self.assertFalse(evaluation.accepted)
        self.assertTrue(any("87.5ms" in reason for reason in evaluation.reasons))

    def test_rejects_incomplete_alignment(self) -> None:
        """Reject an alignment that omits a synthesizable CJK character."""
        candidate = candidate_with_gap(1, 20)
        incomplete = CandidateData(
            candidate_index=candidate.candidate_index,
            duration_seconds=candidate.duration_seconds,
            peak_abs=candidate.peak_abs,
            rms=candidate.rms,
            rms_db=candidate.rms_db,
            clipped_sample_ratio=candidate.clipped_sample_ratio,
            timestamps=candidate.timestamps[:-1],
        )

        evaluation = evaluate_candidate(
            segment=connected_segment(),
            candidate=incomplete,
            speech_speed=1.0,
            duration_median_seconds=2.0,
            rms_median_db=-20.0,
            options=ConnectSelectionOptions(),
        )

        self.assertFalse(evaluation.accepted)
        self.assertTrue(
            any("alignment character count" in reason for reason in evaluation.reasons)
        )

    def test_rejects_alignment_beyond_waveform_duration(self) -> None:
        """Prevent boundary processing with timestamps outside the audio."""
        candidate = candidate_with_gap(1, 20)
        too_short = CandidateData(
            candidate_index=candidate.candidate_index,
            duration_seconds=0.2,
            peak_abs=candidate.peak_abs,
            rms=candidate.rms,
            rms_db=candidate.rms_db,
            clipped_sample_ratio=candidate.clipped_sample_ratio,
            timestamps=candidate.timestamps,
        )

        evaluation = evaluate_candidate(
            segment=connected_segment(),
            candidate=too_short,
            speech_speed=1.0,
            duration_median_seconds=0.2,
            rms_median_db=-20.0,
            options=ConnectSelectionOptions(),
        )

        self.assertFalse(evaluation.accepted)
        self.assertIn(
            "alignment timestamps exceed waveform duration",
            evaluation.reasons,
        )

    def test_uses_candidate_index_as_stable_tie_breaker(self) -> None:
        """Choose the first candidate when every acoustic score is equal."""
        result = select_best_candidate(
            segment=connected_segment(),
            candidates=(
                candidate_with_gap(1, 20),
                candidate_with_gap(2, 20),
            ),
            speech_speed=1.0,
            options=ConnectSelectionOptions(),
        )

        self.assertEqual(1, result.selected_candidate_index)

    def test_maps_connect_after_pronunciation_alignment_token(self) -> None:
        """Ignore unmapped pronunciation tokens while retaining later offsets."""
        segment = split_forced_segments(
            "[前|qian2]文[connect:课程门户]。",
            max_char_len=40,
        )[0]
        timestamps = tuple(
            CharacterTimestamp(character, index * 110, index * 110 + 100)
            for index, character in enumerate(segment.alignment_text)
        )
        candidate = CandidateData(
            candidate_index=1,
            duration_seconds=2.0,
            peak_abs=0.5,
            rms=0.1,
            rms_db=-20.0,
            clipped_sample_ratio=0.0,
            timestamps=timestamps,
        )

        evaluation = evaluate_candidate(
            segment=segment,
            candidate=candidate,
            speech_speed=1.0,
            duration_median_seconds=2.0,
            rms_median_db=-20.0,
            options=ConnectSelectionOptions(),
        )

        self.assertTrue(evaluation.accepted)
        self.assertEqual(10.0, evaluation.max_perceived_gap_ms)

    def test_builds_only_boundaries_inside_connect_spans(self) -> None:
        """Exclude the boundary between marked and neighboring text."""
        segment = connected_segment()
        timestamps = candidate_with_gap(1, 20).timestamps

        boundaries = build_aligned_boundaries(segment, timestamps)

        self.assertEqual(5, len(boundaries))
        self.assertEqual(
            ("课", "程"),
            (boundaries[0].left_text, boundaries[0].right_text),
        )
        self.assertEqual(
            ("首", "页"),
            (boundaries[-1].left_text, boundaries[-1].right_text),
        )
        self.assertNotIn(
            ("页", "副"),
            {(item.left_text, item.right_text) for item in boundaries},
        )


class CandidateModuleBoundaryTests(unittest.TestCase):
    """Keep pure scoring independent from runtime audio publication."""

    def test_runtime_selector_lives_in_pipeline_module(self) -> None:
        """Import runtime orchestration from its focused module."""
        from connect_candidate_pipeline import ConnectCandidateSelector

        self.assertEqual(
            "connect_candidate_pipeline",
            ConnectCandidateSelector.__module__,
        )


def fake_funasr_module(
    constructor_calls: list[dict[str, object]] | None = None,
) -> types.ModuleType:
    """Return a fake FunASR package with complete character timestamps."""
    module = types.ModuleType("funasr")

    class AutoModel:
        """Mimic the small portion of FunASR used by the adapter."""

        def __init__(self, **kwargs) -> None:
            """Capture model configuration without loading weights."""
            if constructor_calls is not None:
                constructor_calls.append(kwargs)

        def generate(self, **_kwargs):
            """Return two ordered character timestamp pairs."""
            return [{"timestamp": [[0, 100], [110, 220]]}]

    module.AutoModel = AutoModel
    return module


class FunASRAlignerTests(unittest.TestCase):
    """Verify lazy loading and strict output normalization."""

    @staticmethod
    def create_snapshot(directory: Path) -> Path:
        """Create the minimum complete local FunASR snapshot."""
        snapshot = directory / "fa-zh"
        snapshot.mkdir()
        (snapshot / "model.pt").write_bytes(b"weights")
        (snapshot / "configuration.json").write_text("{}", encoding="utf-8")
        return snapshot

    def test_does_not_import_funasr_until_align(self) -> None:
        """Keep no-connect tasks independent from the alignment package."""
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = self.create_snapshot(Path(temp_dir))
            previous_module = sys.modules.pop("funasr", None)
            try:
                aligner = FunASRAligner(model=str(snapshot), device="cpu")
                self.assertNotIn("funasr", sys.modules)
                with patch.dict(sys.modules, {"funasr": fake_funasr_module()}):
                    timestamps = aligner.align("candidate.wav", "课程")
                self.assertEqual("课", timestamps[0].text)
            finally:
                if previous_module is not None:
                    sys.modules["funasr"] = previous_module

    def test_rejects_malformed_funasr_output(self) -> None:
        """Fail when alignment does not cover the normalized transcript."""
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = self.create_snapshot(Path(temp_dir))
            with patch.dict(sys.modules, {"funasr": fake_funasr_module()}):
                aligner = FunASRAligner(model=str(snapshot), device="cpu")
                with self.assertRaisesRegex(ValueError, "timestamp output"):
                    aligner.align("candidate.wav", "课程门")

    def test_passes_configured_model_revision(self) -> None:
        """Pass the configured revision to the lazily loaded FunASR model."""
        constructor_calls: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = self.create_snapshot(Path(temp_dir))
            with patch.dict(
                sys.modules,
                {"funasr": fake_funasr_module(constructor_calls)},
            ):
                aligner = FunASRAligner(
                    model=str(snapshot), model_revision="custom-revision"
                )
                aligner.align("candidate.wav", "课程")

        self.assertEqual("custom-revision", constructor_calls[0]["model_revision"])
        self.assertIs(True, constructor_calls[0]["disable_update"])
        self.assertEqual(str(snapshot.resolve()), constructor_calls[0]["model"])

    def test_rejects_symbolic_model_before_importing_funasr(self) -> None:
        """Reject a model ID before any lazy FunASR import can run."""
        aligner = FunASRAligner(model="fa-zh", device="cpu")
        with patch("builtins.__import__", side_effect=AssertionError("imported")):
            with self.assertRaisesRegex(RuntimeError, "手动下载"):
                aligner.align("candidate.wav", "课程")

    def test_rejects_incomplete_snapshot_before_constructing_model(self) -> None:
        """Require weights and a supported config before AutoModel construction."""
        constructor_calls: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = Path(temp_dir) / "fa-zh"
            snapshot.mkdir()
            (snapshot / "model.pt").write_bytes(b"weights")
            with patch.dict(
                sys.modules,
                {"funasr": fake_funasr_module(constructor_calls)},
            ):
                aligner = FunASRAligner(model=str(snapshot), device="cpu")
                with self.assertRaisesRegex(RuntimeError, "手动下载") as caught:
                    aligner.align("candidate.wav", "课程")

        self.assertIn(str(snapshot.resolve()), str(caught.exception))
        self.assertEqual([], constructor_calls)

    def test_rejects_empty_model_revision(self) -> None:
        """Reject an empty FunASR model revision before lazy loading."""
        with self.assertRaisesRegex(ValueError, "revision must be non-empty"):
            FunASRAligner(model_revision="  ")


class FakeAligner:
    """Return deterministic timestamps based on the candidate filename."""

    def __init__(self, gaps_by_candidate: dict[int, int]) -> None:
        """Store the desired first internal gap for each candidate."""
        self.gaps_by_candidate = gaps_by_candidate

    def align(self, wav_path: str, transcript: str) -> list[CharacterTimestamp]:
        """Build complete timestamps for every CJK transcript character."""
        candidate_index = int(Path(wav_path).stem.split("_")[1])
        gap_ms = self.gaps_by_candidate[candidate_index]
        timestamps = []
        start_ms = 0
        characters = [
            character for character in transcript if "\u3400" <= character <= "\u9fff"
        ]
        for index, character in enumerate(characters):
            end_ms = start_ms + 100
            timestamps.append(CharacterTimestamp(character, start_ms, end_ms))
            start_ms = end_ms + (gap_ms if index == 0 else 10)
        return timestamps


class ConnectDebugTests(unittest.TestCase):
    """Verify complete debug evidence and fail-closed behavior."""

    def test_writes_all_candidate_debug_files(self) -> None:
        """Publish every WAV, alignment, and the final decision."""
        import numpy as np

        with tempfile.TemporaryDirectory() as temp_dir:
            selector = ConnectCandidateSelector(
                aligner=FakeAligner({1: 70, 2: 20, 3: 40}),
                options=ConnectSelectionOptions(),
            )
            result = selector.select(
                segment=connected_segment(),
                candidate_waveforms=tuple(
                    np.full((1, 44100), 0.1, dtype=np.float32)
                    for _ in range(3)
                ),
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
                (
                    segment_dir / "candidate_003_original_alignment.json"
                ).is_file()
            )
            selection = json.loads(
                (segment_dir / "selection.json").read_text(encoding="utf-8")
            )
            self.assertEqual(2, result.selected_candidate_index)
            self.assertEqual(2, selection["selectedCandidateIndex"])

    def test_all_candidates_rejected_keeps_debug(self) -> None:
        """Fail the task only after writing the complete rejection evidence."""
        import numpy as np

        with tempfile.TemporaryDirectory() as temp_dir:
            selector = ConnectCandidateSelector(
                aligner=FakeAligner({1: 90, 2: 90, 3: 90}),
                options=ConnectSelectionOptions(max_gap_ms=20.0),
            )
            with self.assertRaisesRegex(
                ValueError,
                "No acceptable connect candidate",
            ) as raised:
                selector.select(
                    segment=connected_segment(),
                    candidate_waveforms=tuple(
                        np.full((1, 44100), 0.1, dtype=np.float32)
                        for _ in range(3)
                    ),
                    sample_rate=22050,
                    speech_speed=1.0,
                    segment_index=1,
                    debug_dir=temp_dir,
                )

            self.assertIn("candidate #1", str(raised.exception))
            self.assertIn("candidate #3", str(raised.exception))

            selection_path = (
                Path(temp_dir) / "segment_001" / "selection.json"
            )
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            self.assertIsNone(selection["selectedCandidateIndex"])
            self.assertEqual(3, len(selection["candidates"]))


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
                (
                    0
                    if index == 0
                    else 150 + (index - 1) * 80 - processed_shift_ms
                ),
                (
                    50
                    if index == 0
                    else 200 + (index - 1) * 80 - processed_shift_ms
                ),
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


if __name__ == "__main__":
    unittest.main()
