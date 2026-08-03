"""Tests for guarded low-energy processing inside connect spans."""

import unittest

import torch

from connect_waveform_processor import (
    AlignedBoundary,
    ConservativeProcessingOptions,
    analyze_boundary_energy,
    measure_low_energy_pauses,
    process_connect_waveform,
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
        options = ConservativeProcessingOptions()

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


if __name__ == "__main__":
    unittest.main()
