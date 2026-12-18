"""Assemble forced synthesis groups without changing the caller's boundaries."""

from collections.abc import Callable, Sequence

import torch

from connect_candidate_pipeline import ConnectCandidateSelector
from connect_markup import ForcedSegment
from indextts.utils.common import PCM16_MAX

SAMPLE_RATE = 22050


def group_bounds(start: int, frames: int, gap_after: int) -> tuple[int, int, int]:
    """Return start, exclusive end and next origin, all in samples."""
    if start < 0 or frames <= 0 or gap_after < 0:
        raise ValueError("分段采样点数量无效")
    end = start + frames
    return start, end, end + gap_after


def _check_waveform(waveform: object, *, peak_limit: float) -> torch.Tensor:
    """Reject invalid mono candidates before scoring or publishing."""
    if (
        not isinstance(waveform, torch.Tensor)
        or waveform.ndim != 2
        or waveform.shape[0] != 1
        or not waveform.numel()
        or not waveform.is_floating_point()
        or not torch.isfinite(waveform).all()
    ):
        raise ValueError("合成音频必须为非空、有限值的单声道浮点波形")
    if waveform.abs().max() > peak_limit:
        raise ValueError(f"合成音频幅值超出允许范围 ±{peak_limit}")
    return waveform


def synthesize_groups(
    groups: Sequence[ForcedSegment],
    generate: Callable[[ForcedSegment], torch.Tensor],
    selector: ConnectCandidateSelector | None,
    speech_speed: float,
    debug_dir: str | None,
    interval_silence: int = 200,
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    """Score only marked groups and derive timing from the actual chosen PCM."""
    if not groups or interval_silence < 0:
        raise ValueError("需要非空合成分组和非负间隔")
    parts: list[torch.Tensor] = []
    stamps: list[dict[str, object]] = []
    cursor = 0
    for index, group in enumerate(groups, 1):
        if group.connect_spans:
            if selector is None or not debug_dir:
                raise ValueError("连读缺少候选选择器或调试目录")
            # The selector consumes normalized floats, including sub-count PCM peaks.
            candidates = [
                _check_waveform(generate(group), peak_limit=PCM16_MAX) / PCM16_MAX
                for _ in range(selector.options.candidate_count)
            ]
            choice = selector.select(
                segment=group,
                candidate_waveforms=candidates,
                sample_rate=SAMPLE_RATE,
                speech_speed=speech_speed,
                segment_index=index,
                debug_dir=debug_dir,
            )
            wave = _check_waveform(choice.waveform, peak_limit=1.0) * PCM16_MAX
        else:
            wave = _check_waveform(generate(group), peak_limit=PCM16_MAX)
        gap = int(SAMPLE_RATE * interval_silence / 1000) if index < len(groups) else 0
        start, end, cursor = group_bounds(cursor, wave.size(-1), gap)
        stamps.append(
            {
                "start": start / SAMPLE_RATE,
                "end": end / SAMPLE_RATE,
                "text": group.subtitle_text,
            }
        )
        parts.append(wave)
        if gap:
            parts.append(wave.new_zeros(1, gap))
    return torch.cat(parts, dim=-1), stamps
