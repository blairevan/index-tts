"""Utilities for adding silence around generated audio."""

from __future__ import annotations

import torch


def pad_waveform_boundaries(
    waveform: "torch.Tensor",
    sample_rate: int,
    padding_seconds: float | tuple[float, float],
) -> "torch.Tensor":
    """Add zero-sample silence before and after a channel-first waveform."""
    if waveform.ndim != 2:
        raise ValueError("waveform must have shape [channels, samples].")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    if isinstance(padding_seconds, (int, float)):
        leading_seconds = float(padding_seconds)
        trailing_seconds = float(padding_seconds)
    elif isinstance(padding_seconds, (tuple, list)) and len(padding_seconds) == 2:
        leading_seconds = float(padding_seconds[0])
        trailing_seconds = float(padding_seconds[1])
    else:
        raise ValueError("padding_seconds must be a float or a (leading, trailing) tuple.")

    if leading_seconds < 0 or trailing_seconds < 0:
        raise ValueError("padding_seconds values must not be negative.")

    if leading_seconds == 0 and trailing_seconds == 0:
        return waveform

    leading_samples = round(sample_rate * leading_seconds)
    trailing_samples = round(sample_rate * trailing_seconds)

    parts = []
    if leading_samples > 0:
        parts.append(waveform.new_zeros((waveform.shape[0], leading_samples)))
    parts.append(waveform)
    if trailing_samples > 0:
        parts.append(waveform.new_zeros((waveform.shape[0], trailing_samples)))

    return torch.cat(parts, dim=-1)
