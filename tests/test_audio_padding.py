"""Tests for generated-audio boundary silence handling."""

import unittest

import torch

from audio_padding import pad_waveform_boundaries


class AudioPaddingTests(unittest.TestCase):
    """Verify boundary silence length and waveform preservation."""

    def test_adds_silence_to_both_boundaries(self) -> None:
        """Add exactly the requested number of zero samples on both sides."""
        waveform = torch.ones((2, 4), dtype=torch.float32)

        padded = pad_waveform_boundaries(waveform, sample_rate=10, padding_seconds=0.5)

        self.assertEqual((2, 14), tuple(padded.shape))
        self.assertTrue(torch.equal(padded[:, :5], torch.zeros((2, 5))))
        self.assertTrue(torch.equal(padded[:, 5:9], waveform))
        self.assertTrue(torch.equal(padded[:, 9:], torch.zeros((2, 5))))

    def test_zero_padding_keeps_waveform_unchanged(self) -> None:
        """Do not alter the waveform when boundary padding is disabled."""
        waveform = torch.ones((1, 4), dtype=torch.float32)

        padded = pad_waveform_boundaries(waveform, sample_rate=10, padding_seconds=0)

        self.assertIs(padded, waveform)


if __name__ == "__main__":
    unittest.main()
