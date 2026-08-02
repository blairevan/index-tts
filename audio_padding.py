"""Utilities for adding silence around generated audio."""

from __future__ import annotations

import torch


def pad_waveform_boundaries(
    waveform: "torch.Tensor",
    sample_rate: int,
    padding_seconds: float,
) -> "torch.Tensor":
    """Add zero-sample silence before and after a channel-first waveform."""
    if waveform.ndim != 2:
        raise ValueError("waveform must have shape [channels, samples].")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if padding_seconds < 0:
        raise ValueError("padding_seconds must not be negative.")
    if padding_seconds == 0:
        return waveform

    padding_samples = round(sample_rate * padding_seconds)
    silence = waveform.new_zeros((waveform.shape[0], padding_samples))
    return torch.cat((silence, waveform, silence), dim=-1)
