from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch

from audio_segment_regenerator import (
    _publish_outputs,
    RegenerationOptions,
    ReplacementRequest,
    build_weighted_sentence_timings,
    SentenceTiming,
    load_subtitles,
    parse_replacements,
    regenerate_audio_segments,
    resolve_debug_segments_dir,
    resolve_cli_mode,
    validate_regeneration_paths,
)
from audio_padding import pad_waveform_boundaries
from connect_candidate_pipeline import ConnectCandidateSelector
from connect_candidate_selector import (
    ConnectSelectionOptions,
    FunASRAligner,
)
from connect_markup import (
    ForcedSegment,
    replacement_alignment_text,
    split_forced_segments,
    split_segment_at_boundary,
)
from connect_waveform_processor import ConservativeProcessingOptions
from runtime_config import (
    RuntimeConfig,
    apply_offline_environment,
    load_runtime_config,
)
from tokenizer_contract import (
    SegmentEncoder,
    TextTokenCounter,
    count_model_tokens,
    validate_token_ids,
)
from whisperx_alignment import WhisperXAligner, script_language

MAX_TEXT_TOKENS_PER_SEGMENT = 120
DEFAULT_RUNTIME_CONFIG_PATH = (
    Path(__file__).resolve().parent / "configs" / "runtime.yaml"
)

# 解决脚本在不同目录下运行时的模块导入问题
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class CoherentSynthesisGroup:
    """Hold one continuous TTS request and the subtitle units it contains."""

    segment: ForcedSegment
    subtitle_units: tuple[ForcedSegment, ...]


@dataclass(frozen=True)
class SynthesisActionPlan:
    """Hold one parsed action and any coherent synthesis groups it requires."""

    action_index: int
    action_type: str
    value: str | float
    groups: tuple[CoherentSynthesisGroup, ...]
    synthesis_text: str | None
    timeline_start_seconds: float = 0.0

    @property
    def has_connect(self) -> bool:
        """Return whether this action contains connect pronunciation markup."""
        return any(group.segment.connect_spans for group in self.groups)


@dataclass(frozen=True)
class WaveformActivitySummary:
    """Describe waveform bounds used only for timing diagnostics."""

    sample_count: int
    duration_seconds: float
    peak_amplitude: float | None
    activity_threshold: float | None
    active_start_seconds: float | None
    active_end_seconds: float | None


@dataclass(frozen=True)
class SynthesisActionResult:
    """Hold audio and local timing data produced by one synthesis action."""

    waveform: torch.Tensor
    sample_rate: int
    timestamps: tuple[dict[str, object], ...]
    active_start_seconds: float | None


def summarize_waveform_activity(
    waveform,
    sample_rate: int,
) -> WaveformActivitySummary:
    """Estimate active waveform bounds using a conservative relative threshold."""
    if sample_rate <= 0:
        raise ValueError("Waveform sample rate must be positive.")
    sample_count = int(waveform.shape[-1])
    duration_seconds = sample_count / sample_rate
    try:
        absolute_waveform = waveform.detach().abs()
        if absolute_waveform.numel() == 0:
            return WaveformActivitySummary(
                sample_count,
                duration_seconds,
                0.0,
                0.0001,
                None,
                None,
            )
        peak_amplitude = float(absolute_waveform.max().item())
        activity_threshold = max(peak_amplitude * 0.01, 0.0001)
        channel_activity = absolute_waveform.amax(dim=0)
        active_indices = (channel_activity >= activity_threshold).nonzero(
            as_tuple=False
        ).flatten()
        if active_indices.numel() == 0:
            active_start_seconds = None
            active_end_seconds = None
        else:
            active_start_seconds = int(active_indices[0].item()) / sample_rate
            active_end_seconds = (int(active_indices[-1].item()) + 1) / sample_rate
        return WaveformActivitySummary(
            sample_count,
            duration_seconds,
            peak_amplitude,
            activity_threshold,
            active_start_seconds,
            active_end_seconds,
        )
    except (AttributeError, TypeError):
        return WaveformActivitySummary(
            sample_count,
            duration_seconds,
            None,
            None,
            None,
            None,
        )


def _format_timing_debug_value(value: float | None) -> str:
    """Format an optional timing diagnostic value consistently."""
    return "unavailable" if value is None else f"{value:.3f}"


def _format_activity_debug_value(value: float | None) -> str:
    """Format low-amplitude diagnostic values without rounding them to zero."""
    return "unavailable" if value is None else f"{value:.6f}"


def format_seconds_to_srt_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis >= 1000:
        millis -= 1000
        secs += 1
    if secs >= 60:
        secs -= 60
        minutes += 1
    if minutes >= 60:
        minutes -= 60
        hours += 1
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt(timestamps):
    srt_lines = []
    for i, item in enumerate(timestamps, 1):
        start_str = format_seconds_to_srt_time(item["start"])
        end_str = format_seconds_to_srt_time(item["end"])
        text = item["text"]
        srt_lines.append(f"{i}")
        srt_lines.append(f"{start_str} --> {end_str}")
        srt_lines.append(f"{text}\n")
    return "\n".join(srt_lines)



def parse_text_actions(text, markup_version=None):
    import re
    is_new = (markup_version == "26071300") or (not markup_version and "\x01" in text)
    if is_new:
        # 新格式: \x01[pause:X.X\x01]
        pattern = r"\x01\[pause:(\d+(?:\.\d+)?)\x01\]"
    else:
        # 旧格式: [pause:X.X]
        pattern = r"\[pause:(\d+(?:\.\d+)?)\]"
    parts = re.split(pattern, text)
    
    actions = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                actions.append(('text', part))
        else:
            actions.append(('pause', float(part)))
    return actions


def clean_text_for_synthesis(text, markup_version=None):
    import re
    is_new = (markup_version == "26071300") or (not markup_version and "\x01" in text)
    if is_new:
        # Convert \x01[replace:原文\x01|替换词\x01] -> 替换词
        text = re.sub(r'\x01\[replace:([^\x01]+)\x01\|([^\x01]+)\x01\]', lambda m: f" {m.group(2)} ", text)
        # Convert \x01[汉字\x01|拼音\x01] -> 拼音
        text = re.sub(r'\x01\[([^\x01]+)\x01\|([^\x01]+)\x01\]', lambda m: f" {m.group(2)} ", text)
        # Convert \x01[connect:文字\x01] -> 文字
        text = re.sub(r'\x01\[connect:([^\x01\]]+)\x01\]', r'\1', text)
    else:
        # Convert [replace:原文|替换词] -> 替换词
        text = re.sub(r'\[replace:([^|\]]+)\|([^\]]+)\]', lambda m: f" {m.group(2)} ", text)
        # Convert [汉字|拼音] -> 拼音
        text = re.sub(r'\[([^|\]]+)\|([^\]]+)\]', lambda m: f" {m.group(2)} ", text)
        # Convert [connect:文字] -> 文字
        text = re.sub(r'\[connect:(.*?)\]', r'\1', text)
    return text


def clean_text_for_subtitles(text, markup_version=None):
    import re
    is_new = (markup_version == "26071300") or (not markup_version and "\x01" in text)
    if is_new:
        # Convert \x01[replace:原文\x01|替换词\x01] -> 原文
        text = re.sub(r'\x01\[replace:([^\x01]+)\x01\|[^\x01]+\x01\]', r'\1', text)
        # Convert \x01[汉字\x01|拼音\x01] -> 汉字
        text = re.sub(r'\x01\[([^\x01]+)\x01\|[^\x01]+\x01\]', r'\1', text)
        # Convert \x01[connect:文字\x01] -> 文字
        text = re.sub(r'\x01\[connect:([^\x01\]]+)\x01\]', r'\1', text)
    else:
        # Convert [replace:原文|替换词] -> 原文
        text = re.sub(r'\[replace:([^|\]]+)\|([^\]]+)\]', r'\1', text)
        # Convert [汉字|拼音] -> 汉字
        text = re.sub(r'\[([^|\]]+)\|([^\]]+)\]', r'\1', text)
        # Convert [connect:文字] -> 文字
        text = re.sub(r'\[connect:(.*?)\]', r'\1', text)
    return text


def split_text_for_synthesis(
    text: str,
    max_char_len: int,
    markup_version: str | None = None,
) -> list[ForcedSegment]:
    """Split text before synthesis into independently timed subtitle units."""
    return split_forced_segments(
        text,
        max_char_len=max_char_len,
        markup_version=markup_version,
    )


def _merge_forced_segments(units: list[ForcedSegment]) -> ForcedSegment:
    """Merge adjacent subtitle units into one continuous synthesis segment."""
    if not units:
        raise ValueError("A coherent synthesis group must contain subtitle units.")
    synthesis_parts: list[str] = []
    subtitle_parts: list[str] = []
    alignment_parts: list[str] = []
    alignment_offsets: list[int | None] = []
    connect_spans = []
    synthesis_offset = 0
    for unit in units:
        synthesis_parts.append(unit.synthesis_text)
        subtitle_parts.append(unit.subtitle_text)
        alignment_parts.append(unit.alignment_text)
        alignment_offsets.extend(
            None if offset is None else synthesis_offset + offset
            for offset in unit.alignment_source_offsets
        )
        connect_spans.extend(
            type(span)(
                text=span.text,
                start_char=synthesis_offset + span.start_char,
                end_char=synthesis_offset + span.end_char,
            )
            for span in unit.connect_spans
        )
        synthesis_offset += len(unit.synthesis_text)
    return ForcedSegment(
        synthesis_text="".join(synthesis_parts),
        model_text="".join(unit.model_text for unit in units).strip(),
        subtitle_text="".join(subtitle_parts),
        connect_spans=tuple(connect_spans),
        alignment_text="".join(alignment_parts),
        alignment_source_offsets=tuple(alignment_offsets),
    )


def _ends_english_sentence(text: str) -> bool:
    """Recognize a closing mark, excluding common titles and dotted initials."""
    tail = text.rstrip(" \t\r\n\"'”’)]}")
    if not tail.endswith((".", "!", "?", "。", "！", "？")):
        return False
    last = tail.rsplit(maxsplit=1)[-1].lower()
    if last in {"mr.", "mrs.", "ms.", "dr.", "prof."}:
        return False
    return not (last.endswith(".") and all(
        len(part) == 1 and part.isalpha() for part in last[:-1].split(".")
    ))


def _needs_language_boundary(left: str, right: str) -> bool:
    """Keep a Chinese CTC cut away from Latin words and trailing list numbers."""
    before, after = script_language(left), script_language(right)
    if before and after and before != after:
        return True
    if left.endswith(("。", "！", "？")) and re.fullmatch(r"\d+\.", right.strip()):
        return True
    if before == after == "zh":
        return bool(re.match(r"\s*[a-zA-Z]", right) or re.search(r"[a-zA-Z][。！？]$", left))
    return False


def build_coherent_synthesis_groups(
    units: list[ForcedSegment],
    max_synthesis_chars: int | None = None,
    tokenizer: SegmentEncoder | TextTokenCounter | None = None,
    max_tokens: int = MAX_TEXT_TOKENS_PER_SEGMENT,
) -> list[CoherentSynthesisGroup]:
    """Pack adjacent subtitle units and retain the final group's prefixed IDs."""
    if tokenizer is None:
        if max_synthesis_chars is None or max_synthesis_chars <= 0:
            raise ValueError("Maximum coherent synthesis length must be positive.")
        limit = max_synthesis_chars
    else:
        limit = max_tokens
        if isinstance(tokenizer, SegmentEncoder):
            limit = min(limit, MAX_TEXT_TOKENS_PER_SEGMENT, tokenizer.capacity - 2)
        if limit <= 0:
            raise ValueError("Maximum synthesis token count must be positive.")

    def measure(segment: ForcedSegment) -> tuple[ForcedSegment, int]:
        """Measure the complete candidate with one language prefix per group."""
        if isinstance(tokenizer, SegmentEncoder):
            ids = tokenizer.encode_segment(segment.model_text)
            if len(ids) <= limit:
                segment = replace(segment, token_ids=validate_token_ids(ids, limit))
            return segment, len(ids)
        if tokenizer is not None:
            return segment, count_model_tokens(tokenizer, segment.synthesis_text)
        return segment, len(segment.synthesis_text)

    groups: list[CoherentSynthesisGroup] = []
    pending = list(reversed(units))
    prefer_sentences = getattr(tokenizer, "lang", None) == "en"
    complete: CoherentSynthesisGroup | None = None
    current: CoherentSynthesisGroup | None = None
    while pending:
        unit = pending.pop()
        # Keep English years out of the Chinese normalizer and give each
        # language run its own audio timeline.
        if (
            current is not None
            and getattr(tokenizer, "lang", None) == "zh"
            and _needs_language_boundary(current.segment.model_text, unit.model_text)
        ):
            groups.append(current)
            current = None
        previous = current.subtitle_units if current is not None else ()
        candidate = [*previous, unit]
        merged, length = measure(_merge_forced_segments(candidate))
        if length <= limit:
            current = CoherentSynthesisGroup(merged, tuple(candidate))
            if prefer_sentences and _ends_english_sentence(unit.model_text):
                complete = current
            continue
        if current is not None:
            # Keep the last complete sentence and repack only the unfinished tail.
            # Without a fitting sentence end, split the long sentence as before.
            chosen = complete or current
            groups.append(chosen)
            pending.extend(reversed(candidate[len(chosen.subtitle_units) :]))
            complete = None
            current = None
            continue
        pieces = split_segment_at_boundary(unit)
        if not pieces:
            metric = "tokens" if tokenizer is not None else "characters"
            raise ValueError(
                f"Synthesis group {len(groups) + 1} contains an indivisible unit "
                f"of {length} {metric}, exceeding the limit of {limit}."
            )
        pending.extend(reversed(pieces))
    if current is not None:
        groups.append(current)
    return groups


def build_synthesis_action_plans(
    actions: Sequence[tuple[str, str | float]],
    tokenizer: SegmentEncoder | TextTokenCounter | None,
    max_char_len: int,
    markup_version: str | None,
    max_tokens: int,
) -> list[SynthesisActionPlan]:
    """Precompute coherent groups so connect resources can be prepared lazily."""
    plans: list[SynthesisActionPlan] = []
    for action_index, (action_type, value) in enumerate(actions):
        groups: tuple[CoherentSynthesisGroup, ...] = ()
        if action_type == "text":
            if not isinstance(value, str):
                raise ValueError("Text synthesis actions require a string value.")
            text_units = split_text_for_synthesis(
                value,
                max_char_len=max_char_len,
                markup_version=markup_version,
            )
            groups = tuple(
                build_coherent_synthesis_groups(
                    text_units,
                    max_synthesis_chars=(
                        None if tokenizer is not None else max_char_len * 3
                    ),
                    tokenizer=tokenizer,
                    max_tokens=max_tokens,
                )
            )
        plans.append(
            SynthesisActionPlan(
                action_index=action_index,
                action_type=action_type,
                value=value,
                groups=groups,
                synthesis_text=(
                    clean_text_for_synthesis(value, markup_version=markup_version)
                    if action_type == "text" and isinstance(value, str)
                    else None
                ),
            )
        )
    return plans


def build_presegmented_subtitles(
    text_units: list[ForcedSegment],
    model_timestamps,
    current_time: float,
    generated_duration: float,
):
    """Map forced model segments to display text without estimating timing."""
    import math

    if len(model_timestamps) != len(text_units):
        raise ValueError(
            "IndexTTS timestamp count does not match forced segment count."
        )
    subtitles = []
    previous_end = 0.0
    for index, (unit, timestamp) in enumerate(
        zip(text_units, model_timestamps), 1
    ):
        start = float(timestamp.get("start", 0.0))
        end = float(timestamp.get("end", start))
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < previous_end
            or end <= start
        ):
            raise ValueError(f"IndexTTS returned invalid timestamp #{index}.")
        subtitles.append(
            {
                "start": round(current_time + start, 3),
                "end": round(current_time + end, 3),
                "text": unit.subtitle_text,
            }
        )
        previous_end = end
    if abs(previous_end - generated_duration) > 0.002:
        raise ValueError(
            "IndexTTS timestamps do not match the generated WAV duration."
        )
    return subtitles


def build_coherent_group_subtitles(
    groups: list[CoherentSynthesisGroup],
    group_timestamps,
    current_time: float,
    generated_duration: float,
    audio_path: str,
    alignment_resolver: WhisperXAligner | None = None,
    round_timestamps: bool = True,
    audio=None,
):
    """Build readable subtitle boundaries from continuous group durations."""
    if len(groups) != len(group_timestamps):
        raise ValueError(
            "IndexTTS timestamp count does not match coherent synthesis groups."
        )
    subtitles = []
    previous_end = 0.0
    for index, (group, timestamp) in enumerate(zip(groups, group_timestamps), 1):
        group_start = float(timestamp.get("start", 0.0))
        group_end = float(timestamp.get("end", group_start))
        if (
            not math.isfinite(group_start)
            or not math.isfinite(group_end)
            or group_start < previous_end
            or group_end <= group_start
        ):
            raise ValueError(f"IndexTTS returned invalid group timestamp #{index}.")
        print(
            f">> [timing-debug] coherent_group={index} "
            f"model_start={group_start:.3f} model_end={group_end:.3f} "
            f"current_time={current_time:.3f} "
            f"subtitle_units={len(group.subtitle_units)}"
        )
        boundaries = None
        if alignment_resolver is not None and len(group.subtitle_units) > 1:
            alignment_texts = [
                unit.model_text for unit in group.subtitle_units
            ]
            if all(alignment_texts):
                try:
                    raw_boundaries = alignment_resolver.align_sentences(
                        audio_path,
                        alignment_texts,
                        group_start,
                        group_end,
                        audio=audio,
                    )
                    boundaries = raw_boundaries
                    leading_interval = raw_boundaries[0][0] - group_start
                    print(
                        f">> [timing-debug] coherent_group={index} "
                        f"raw_first_start={raw_boundaries[0][0]:.3f} "
                        f"raw_first_end={raw_boundaries[0][1]:.3f} "
                        f"raw_last_start={raw_boundaries[-1][0]:.3f} "
                        f"raw_last_end={raw_boundaries[-1][1]:.3f} "
                        f"leading_interval={leading_interval:.3f}"
                    )
                    print(
                        f">> WhisperX aligned coherent group {index} "
                        f"with {len(boundaries)} cues"
                    )
                except Exception as exc:
                    print(
                        f">> WhisperX alignment fallback for group {index}: {exc}"
                    )
        if boundaries is None:
            group_samples = round((group_end - group_start) * 1000)
            timings = build_weighted_sentence_timings(
                [unit.subtitle_text for unit in group.subtitle_units],
                group_samples,
                0,
                0,
            )
            boundaries = tuple(
                (
                    group_start + timing.start_sample / 1000,
                    group_start + timing.end_sample / 1000,
                )
                for timing in timings
            )
        for unit, (start, end) in zip(group.subtitle_units, boundaries):
            absolute_start = current_time + start
            absolute_end = current_time + end
            subtitles.append(
                {
                    "start": (
                        round(absolute_start, 3)
                        if round_timestamps
                        else absolute_start
                    ),
                    "end": (
                        round(absolute_end, 3)
                        if round_timestamps
                        else absolute_end
                    ),
                    "text": unit.subtitle_text,
                }
            )
        previous_end = group_end
    if abs(previous_end - generated_duration) > 0.002:
        raise ValueError(
            "IndexTTS group timestamps do not match the generated WAV duration."
        )
    return subtitles


def resolve_connect_debug_dir(
    output_path: str,
    explicit_path: str | None,
) -> str:
    """Resolve the persistent connect candidate debug directory."""
    if explicit_path is not None:
        return explicit_path
    output = os.path.abspath(output_path)
    stem, _extension = os.path.splitext(output)
    return f"{stem}_connect_debug"


def validate_connect_debug_path(
    debug_dir: str,
    protected_paths: list[str | None],
) -> None:
    """Reject connect debug paths that collide with inputs or outputs."""
    resolved_debug = os.path.realpath(debug_dir)
    for protected_path in protected_paths:
        if (
            protected_path is not None
            and resolved_debug == os.path.realpath(protected_path)
        ):
            raise ValueError(
                f"Connect debug directory collides with a protected path: {debug_dir}"
            )
    if os.path.exists(debug_dir) and not os.path.isdir(debug_dir):
        raise ValueError(
            f"Connect debug path exists and is not a directory: {debug_dir}"
        )


def allocate_connect_debug_dir(debug_dir: str) -> str:
    """Choose an unused debug directory so retries never reuse partial evidence."""
    if not os.path.exists(debug_dir):
        return debug_dir
    index = 1
    while True:
        candidate = f"{debug_dir}_run_{index:03d}"
        if not os.path.exists(candidate):
            return candidate
        index += 1


def prepare_connect_debug_dir(
    uses_connect: bool,
    output_path: str,
    configured_path: str | None,
    protected_paths: Sequence[str | None],
    subdirectory: str | None = None,
) -> str | None:
    """Resolve, validate, and allocate a debug root only when connect is used."""
    if not uses_connect:
        return None
    requested_root = resolve_connect_debug_dir(output_path, configured_path)
    validate_connect_debug_path(requested_root, list(protected_paths))
    requested_path = (
        os.path.join(requested_root, subdirectory)
        if subdirectory is not None
        else requested_root
    )
    if subdirectory is not None:
        validate_connect_debug_path(requested_path, list(protected_paths))
    return allocate_connect_debug_dir(requested_path)


def build_connect_selector(
    has_connect: bool,
    connect_candidates: int,
    connect_max_gap_ms: float | None,
    connect_aligner_model: str,
    connect_aligner_device: str,
    connect_aligner_revision: str,
    connect_processing: str,
    connect_max_shorten_ms: float,
) -> ConnectCandidateSelector | None:
    """Construct connect runtime components only for marked text."""
    if connect_processing not in {"conservative", "off"}:
        raise ValueError(
            "connect processing must be either conservative or off."
        )
    if (
        not math.isfinite(connect_max_shorten_ms)
        or connect_max_shorten_ms <= 0
    ):
        raise ValueError("connect maximum shortening must be positive and finite.")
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
            model_revision=connect_aligner_revision,
        ),
        options=ConnectSelectionOptions(
            candidate_count=connect_candidates,
            max_gap_ms=connect_max_gap_ms,
        ),
        processing_options=processing_options,
    )


def execute_synthesis_action_plan(
    plan: SynthesisActionPlan,
    tts: object,
    voice: str,
    emo: str | None,
    alpha: float,
    emo_text: bool,
    max_tokens: int,
    speed: float,
    temp_dir: str,
    need_timestamps: bool,
    connect_candidates: int,
    connect_max_gap_ms: float | None,
    connect_aligner_model: str,
    connect_aligner_device: str,
    connect_aligner_revision: str,
    connect_processing: str,
    connect_max_shorten_ms: float,
    connect_debug_root: str | None,
    whisperx_aligner: WhisperXAligner | None,
) -> SynthesisActionResult:
    """Execute one precomputed text or pause action without global timing shifts."""
    import torch
    import torchaudio

    if plan.action_type == "pause":
        pause_duration = float(plan.value)
        sample_rate = 22050
        waveform = torch.zeros(
            1,
            int(sample_rate * pause_duration),
            dtype=torch.float32,
        )
        return SynthesisActionResult(waveform, sample_rate, (), None)
    if plan.action_type != "text" or plan.synthesis_text is None:
        raise ValueError(f"Unsupported synthesis action: {plan.action_type}")

    coherent_groups = list(plan.groups)
    temp_segment_path = os.path.join(
        temp_dir,
        f"seg_{plan.action_index}.wav",
    )
    selector = build_connect_selector(
        has_connect=plan.has_connect,
        connect_candidates=connect_candidates,
        connect_max_gap_ms=connect_max_gap_ms,
        connect_aligner_model=connect_aligner_model,
        connect_aligner_device=connect_aligner_device,
        connect_aligner_revision=connect_aligner_revision,
        connect_processing=connect_processing,
        connect_max_shorten_ms=connect_max_shorten_ms,
    )
    action_debug_dir = (
        os.path.join(connect_debug_root, f"action_{plan.action_index + 1:03d}")
        if plan.has_connect and connect_debug_root is not None
        else None
    )
    inference_result = tts.infer(
        spk_audio_prompt=voice,
        text=plan.synthesis_text,
        output_path=temp_segment_path,
        emo_audio_prompt=emo,
        emo_alpha=alpha,
        use_emo_text=emo_text,
        max_text_tokens_per_segment=max_tokens,
        verbose=False,
        return_timestamps=need_timestamps,
        presegmented_segments=[group.segment for group in coherent_groups],
        connect_selector=selector,
        connect_speech_speed=speed,
        connect_debug_dir=action_debug_dir,
    )
    waveform, sample_rate = torchaudio.load(temp_segment_path)
    duration = waveform.shape[-1] / sample_rate
    activity = summarize_waveform_activity(waveform, sample_rate)
    print(
        f">> [timing-debug] generated_action={plan.action_index + 1} "
        f"samples={activity.sample_count} sample_rate={sample_rate} "
        f"duration={activity.duration_seconds:.3f} "
        f"peak={_format_activity_debug_value(activity.peak_amplitude)} "
        f"activity_threshold="
        f"{_format_activity_debug_value(activity.activity_threshold)} "
        f"active_start="
        f"{_format_timing_debug_value(activity.active_start_seconds)} "
        f"active_end={_format_timing_debug_value(activity.active_end_seconds)}"
    )
    timestamps: tuple[dict[str, object], ...] = ()
    if need_timestamps:
        if not isinstance(inference_result, tuple):
            raise ValueError("IndexTTS returned no segment timestamps.")
        timestamps = tuple(
            build_coherent_group_subtitles(
                coherent_groups,
                inference_result[1],
                plan.timeline_start_seconds,
                duration,
                temp_segment_path,
                whisperx_aligner,
                round_timestamps=False,
                audio=(waveform[0].numpy(), sample_rate) if whisperx_aligner else None,
            )
        )
        timestamps = tuple(
            {
                **timestamp,
                "start": (
                    float(timestamp["start"]) - plan.timeline_start_seconds
                ),
                "end": (
                    float(timestamp["end"]) - plan.timeline_start_seconds
                ),
            }
            for timestamp in timestamps
        )
    return SynthesisActionResult(
        waveform=waveform,
        sample_rate=sample_rate,
        timestamps=timestamps,
        active_start_seconds=activity.active_start_seconds,
    )


def assemble_action_waveforms(
    results: Sequence[SynthesisActionResult],
) -> tuple[torch.Tensor, int, list[dict[str, object]], float | None]:
    """Concatenate action audio and translate local timestamps to one timeline."""
    import torch

    if not results:
        raise ValueError("At least one synthesis action result is required.")
    current_time = 0.0
    timestamps: list[dict[str, object]] = []
    first_active_start: float | None = None
    for result in results:
        if first_active_start is None:
            first_active_start = result.active_start_seconds
        timestamps.extend(
            {
                **timestamp,
                "start": round(float(timestamp["start"]) + current_time, 3),
                "end": round(float(timestamp["end"]) + current_time, 3),
            }
            for timestamp in result.timestamps
        )
        current_time += result.waveform.shape[-1] / result.sample_rate
    return (
        torch.cat([result.waveform for result in results], dim=-1),
        results[-1].sample_rate,
        timestamps,
        first_active_start,
    )


def apply_playback_speed(
    output_path: str,
    waveform: torch.Tensor,
    sample_rate: int,
    speed: float,
    timestamps: Sequence[dict[str, object]],
    need_timestamps: bool,
) -> tuple[torch.Tensor, int, list[dict[str, object]]]:
    """Apply file-based playback speed and scale timestamps by measured duration."""
    import torchaudio

    adjusted_timestamps = [dict(timestamp) for timestamp in timestamps]
    diagnostic_waveform = waveform
    diagnostic_sample_rate = sample_rate
    if speed == 1.0:
        return (
            diagnostic_waveform,
            diagnostic_sample_rate,
            adjusted_timestamps,
        )

    original_duration = waveform.shape[-1] / sample_rate
    change_audio_speed(output_path, speed)
    if need_timestamps:
        diagnostic_waveform, diagnostic_sample_rate = torchaudio.load(output_path)
        stretched_duration = (
            diagnostic_waveform.shape[-1] / diagnostic_sample_rate
        )
        duration_scale = stretched_duration / original_duration
        for timestamp in adjusted_timestamps:
            timestamp["start"] = round(
                float(timestamp["start"]) * duration_scale,
                3,
            )
            timestamp["end"] = round(
                float(timestamp["end"]) * duration_scale,
                3,
            )
    return diagnostic_waveform, diagnostic_sample_rate, adjusted_timestamps


def apply_output_padding(
    waveform: torch.Tensor,
    sample_rate: int,
    leading_ms: float | None,
    trailing_ms: float | None,
    timestamps: Sequence[dict[str, object]],
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    """Pad output boundaries and shift subtitles by leading silence only."""
    leading_seconds = (
        300.0 if leading_ms is None else leading_ms
    ) / 1000.0
    trailing_seconds = (
        300.0 if trailing_ms is None else trailing_ms
    ) / 1000.0
    adjusted_timestamps = [dict(timestamp) for timestamp in timestamps]
    if leading_seconds <= 0 and trailing_seconds <= 0:
        return waveform, adjusted_timestamps
    padded_waveform = pad_waveform_boundaries(
        waveform,
        sample_rate,
        (leading_seconds, trailing_seconds),
    )
    if leading_seconds > 0:
        for timestamp in adjusted_timestamps:
            timestamp["start"] = round(
                float(timestamp["start"]) + leading_seconds,
                3,
            )
            timestamp["end"] = round(
                float(timestamp["end"]) + leading_seconds,
                3,
            )
    return padded_waveform, adjusted_timestamps


def adjust_subtitle_offsets(
    timestamps: Sequence[dict[str, object]],
    subtitle_offset: str,
    active_start_seconds: float | None,
    *,
    task_language: str | None = None,
) -> list[dict[str, object]]:
    """Apply the configured subtitle advance while preserving the first start."""
    adjusted_timestamps = [dict(timestamp) for timestamp in timestamps]
    # 中文任务的首段静音与后续句界无关，统一提前会切掉句尾。
    if subtitle_offset == "auto" and task_language == "zh":
        return adjusted_timestamps
    offset_seconds = (
        active_start_seconds or 0.0
        if subtitle_offset == "auto"
        else float(subtitle_offset) / 1000.0
    )
    if offset_seconds == 0.0:
        return adjusted_timestamps
    for index, timestamp in enumerate(adjusted_timestamps):
        if index == 0:
            timestamp["end"] = max(
                float(timestamp["start"]),
                round(float(timestamp["end"]) - offset_seconds, 3),
            )
            continue
        timestamp["start"] = max(
            0.0,
            round(float(timestamp["start"]) - offset_seconds, 3),
        )
        timestamp["end"] = max(
            float(timestamp["start"]),
            round(float(timestamp["end"]) - offset_seconds, 3),
        )
    return adjusted_timestamps


def concatenate_audio_actions(
    actions,
    tts,
    voice,
    emo,
    alpha,
    emo_text,
    max_tokens,
    speed,
    output_path,
    need_timestamps,
    max_char_len=80,
    markup_version=None,
    leading_silence=300.0,
    trailing_silence=300.0,
    connect_candidates=3,
    connect_max_gap_ms=None,
    connect_aligner_model="fa-zh",
    connect_aligner_device="cpu",
    connect_aligner_revision="v2.0.4",
    connect_debug_dir=None,
    connect_processing="conservative",
    connect_max_shorten_ms=120.0,
    whisperx_aligner=None,
    subtitle_offset="auto",
    connect_debug_protected_paths: Sequence[str | None] | None = None,
    connect_debug_output_path: str | None = None,
    connect_debug_subdirectory: str | None = None,
):
    import torch
    import torchaudio
    import tempfile
    
    action_results: list[SynthesisActionResult] = []

    effective_max_tokens = min(max_tokens, MAX_TEXT_TOKENS_PER_SEGMENT)
    tokenizer = getattr(tts, "tokenizer", None)
    plans = build_synthesis_action_plans(
        actions=actions,
        tokenizer=tokenizer,
        max_char_len=max_char_len,
        markup_version=markup_version,
        max_tokens=effective_max_tokens,
    )
    uses_connect = any(plan.has_connect for plan in plans)
    prepared_connect_debug_dir = prepare_connect_debug_dir(
        uses_connect=uses_connect,
        output_path=connect_debug_output_path or output_path,
        configured_path=connect_debug_dir,
        protected_paths=(
            connect_debug_protected_paths
            if connect_debug_protected_paths is not None
            else [output_path, voice, emo]
        ),
        subdirectory=connect_debug_subdirectory,
    )

    # Create temporary directory for segment synthesis
    execution_time = 0.0
    with tempfile.TemporaryDirectory() as temp_dir:
        for plan in plans:
            execution_plan = replace(
                plan,
                timeline_start_seconds=execution_time,
            )
            result = execute_synthesis_action_plan(
                plan=execution_plan,
                tts=tts,
                voice=voice,
                emo=emo,
                alpha=alpha,
                emo_text=emo_text,
                max_tokens=effective_max_tokens,
                speed=speed,
                temp_dir=temp_dir,
                need_timestamps=need_timestamps,
                connect_candidates=connect_candidates,
                connect_max_gap_ms=connect_max_gap_ms,
                connect_aligner_model=connect_aligner_model,
                connect_aligner_device=connect_aligner_device,
                connect_aligner_revision=connect_aligner_revision,
                connect_processing=connect_processing,
                connect_max_shorten_ms=connect_max_shorten_ms,
                connect_debug_root=prepared_connect_debug_dir,
                whisperx_aligner=whisperx_aligner,
            )
            if plan.action_type == "pause" and action_results:
                previous_result = action_results[-1]
                result = SynthesisActionResult(
                    waveform=torch.zeros(
                        previous_result.waveform.shape[0],
                        int(previous_result.sample_rate * float(plan.value)),
                        dtype=torch.float32,
                    ),
                    sample_rate=previous_result.sample_rate,
                    timestamps=(),
                    active_start_seconds=None,
                )
            action_results.append(result)
            execution_time += result.waveform.shape[-1] / result.sample_rate

    all_timestamps: list[dict[str, object]] = []
    if action_results:
        (
            final_waveform,
            sample_rate,
            all_timestamps,
            first_active_start,
        ) = assemble_action_waveforms(action_results)
        diagnostic_waveform = final_waveform
        diagnostic_sample_rate = sample_rate
        if os.path.dirname(output_path) != "":
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torchaudio.save(output_path, final_waveform, sample_rate)

        (
            diagnostic_waveform,
            diagnostic_sample_rate,
            all_timestamps,
        ) = apply_playback_speed(
            output_path=output_path,
            waveform=final_waveform,
            sample_rate=sample_rate,
            speed=speed,
            timestamps=all_timestamps,
            need_timestamps=need_timestamps,
        )

        pre_padding_duration = (
            diagnostic_waveform.shape[-1] / diagnostic_sample_rate
        )
        raw_leading = 300.0 if leading_silence is None else leading_silence
        raw_trailing = 300.0 if trailing_silence is None else trailing_silence
        eff_leading = raw_leading / 1000.0
        eff_trailing = raw_trailing / 1000.0

        first_subtitle_start = (
            all_timestamps[0]["start"] if all_timestamps else None
        )
        last_subtitle_end = (
            all_timestamps[-1]["end"] if all_timestamps else None
        )
        print(
            f">> [timing-debug] output_before_padding "
            f"audio_duration={pre_padding_duration:.3f} "
            f"leading_silence={eff_leading:.3f} trailing_silence={eff_trailing:.3f} "
            f"first_subtitle_start="
            f"{_format_timing_debug_value(first_subtitle_start)} "
            f"last_subtitle_end="
            f"{_format_timing_debug_value(last_subtitle_end)}"
        )

        if eff_leading > 0 or eff_trailing > 0:
            padded_waveform, sample_rate = torchaudio.load(output_path)
            padded_waveform, all_timestamps = apply_output_padding(
                waveform=padded_waveform,
                sample_rate=sample_rate,
                leading_ms=leading_silence,
                trailing_ms=trailing_silence,
                timestamps=all_timestamps,
            )
            torchaudio.save(output_path, padded_waveform, sample_rate)
            post_padding_duration = padded_waveform.shape[-1] / sample_rate
        else:
            post_padding_duration = pre_padding_duration

        if need_timestamps and all_timestamps:
            all_timestamps = adjust_subtitle_offsets(
                timestamps=all_timestamps,
                subtitle_offset=subtitle_offset,
                active_start_seconds=first_active_start,
                task_language=getattr(tokenizer, "lang", None),
            )
            previous = 0.0
            for item in all_timestamps:
                start, end = float(item["start"]), float(item["end"])
                if not previous <= start < end <= post_padding_duration + 0.001:
                    raise ValueError("Subtitle offset creates an invalid time interval.")
                previous = end

        first_subtitle_start = (
            all_timestamps[0]["start"] if all_timestamps else None
        )
        last_subtitle_end = (
            all_timestamps[-1]["end"] if all_timestamps else None
        )
        print(
            f">> [timing-debug] output_after_padding "
            f"audio_duration={post_padding_duration:.3f} "
            f"leading_silence={eff_leading:.3f} trailing_silence={eff_trailing:.3f} "
            f"first_subtitle_start="
            f"{_format_timing_debug_value(first_subtitle_start)} "
            f"last_subtitle_end="
            f"{_format_timing_debug_value(last_subtitle_end)}"
        )
                    
    return all_timestamps



def change_audio_speed(audio_path, speed):
    if speed == 1.0:
        return
    import torchaudio
    import librosa
    import torch
    
    wav, sr = torchaudio.load(audio_path)
    stretched_channels = []
    for c in range(wav.shape[0]):
        y = wav[c].numpy()
        y_stretched = librosa.effects.time_stretch(y, rate=speed)
        stretched_channels.append(torch.tensor(y_stretched, dtype=torch.float32))
    
    wav_stretched = torch.stack(stretched_channels, dim=0)
    torchaudio.save(audio_path, wav_stretched, sr)


def preload_runtime_config(argv: Sequence[str] | None) -> RuntimeConfig:
    """Load runtime YAML and apply offline settings before model imports."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--runtime_config",
        type=Path,
        default=DEFAULT_RUNTIME_CONFIG_PATH,
    )
    pre_args, _ = pre_parser.parse_known_args(argv)
    try:
        config = load_runtime_config(pre_args.runtime_config)
        apply_offline_environment(config)
    except (OSError, ValueError) as exc:
        pre_parser.error(f"运行时配置错误：{exc}")
    return config


def build_argument_parser(config: RuntimeConfig) -> argparse.ArgumentParser:
    """Build the complete CLI parser from YAML and environment defaults."""
    parser = argparse.ArgumentParser(description="IndexTTS2 CLI Inference Tool (V2)")
    parser.add_argument(
        "--runtime_config",
        type=Path,
        default=config.source_path,
        help="Path to the strict local runtime YAML configuration",
    )
    
    # Core arguments
    parser.add_argument("-t", "--text", type=str, default=None, help="Text to synthesize")
    parser.add_argument("-v", "--voice", type=str, required=True, help="Path to speaker reference audio (.wav)")
    parser.add_argument("-o", "--output", type=str, default="output_cli.wav", help="Output path for generated audio")
    parser.add_argument("--speed", type=float, default=1.0, help="Full-text audio playback speed factor (e.g. 1.2 or 0.8)")
    parser.add_argument("--leading_silence", type=float, default=300.0, help="Silence duration in milliseconds added before the generated audio (default: 300)")
    parser.add_argument("--trailing_silence", type=float, default=300.0, help="Silence duration in milliseconds added after the generated audio (default: 300)")
    parser.add_argument("--source_audio", type=str, default=None, help="Source MP3 for subtitle-aligned segment regeneration")
    parser.add_argument("--source_subtitle", type=str, default=None, help="Source SRT or JSON subtitle for segment regeneration")
    parser.add_argument("--regenerate_segments", type=str, default=None, help="JSON array of [start, end, replacement text, speechSpeed] items")
    parser.add_argument("--debug_segments_dir", type=str, default=None, help="Directory for generated replacement WAVs and metadata (default: output_stem_debug_segments)")
    parser.add_argument("--connect_candidates", type=int, default=3, help="Candidates generated for each connect segment (1-5)")
    parser.add_argument("--connect_max_gap_ms", type=float, default=None, help="Optional hard limit for the speed-adjusted internal connect gap in milliseconds")
    parser.add_argument(
        "--connect_aligner_model",
        type=str,
        default=os.environ.get("CONNECT_ALIGNER_MODEL", config.funasr.model),
        help="Path to a local FunASR timestamp model snapshot",
    )
    parser.add_argument(
        "--connect_aligner_device",
        type=str,
        default=os.environ.get("CONNECT_ALIGNER_DEVICE", config.funasr.device),
        help="Connect aligner device; first release supports cpu only",
    )
    parser.add_argument(
        "--connect_aligner_revision",
        type=str,
        default=os.environ.get(
            "CONNECT_ALIGNER_REVISION",
            config.funasr.model_revision,
        ),
        help="FunASR timestamp model revision",
    )
    parser.add_argument("--connect_debug_dir", type=str, default=None, help="Connect candidate debug directory (default: output_stem_connect_debug)")
    parser.add_argument(
        "--subtitle_offset",
        type=str,
        default="auto",
        help=(
            "Subtitle advance in milliseconds. Auto keeps Chinese and mixed task "
            "timestamps unchanged and compensates English tasks using active_start."
        ),
    )
    parser.add_argument(
        "--whisperx_runtime_dir",
        type=str,
        default=os.environ.get(
            "WHISPERX_RUNTIME_DIR", str(config.whisperx.runtime_dir)
        ),
        help="Prepared WhisperX runtime directory with a fixed local interpreter",
    )
    parser.add_argument(
        "--whisperx_language",
        type=str,
        default=os.environ.get(
            "WHISPERX_LANGUAGE",
            "auto" if config.whisperx.language == "zh" else config.whisperx.language,
        ),
        help="WhisperX language (auto follows the synthesis task, including edits)",
    )
    parser.add_argument(
        "--whisperx_device",
        choices=("cuda", "cpu"),
        default=os.environ.get("WHISPERX_DEVICE", config.whisperx.device),
        help="WhisperX forced-alignment device; use cpu when GPU memory is limited",
    )
    parser.add_argument(
        "--whisperx_model",
        type=str,
        default=os.environ.get(
            "WHISPERX_MODEL",
            None if config.whisperx.language == "zh" else str(config.whisperx.model_dir),
        ),
        help=(
            "Local WhisperX Wav2Vec2 alignment model directory. "
            f"Default: {config.whisperx.model_dir} (English uses sibling en)"
        ),
    )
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
    
    # Performance arguments
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 inference (Highly recommended for RTX GPUs)")
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile optimization",
    )
    
    # Emotion arguments
    parser.add_argument("--emo", type=str, default=None, help="Path to emotion reference audio (Optional)")
    parser.add_argument("--alpha", type=float, default=1.0, help="Emotion mix alpha (0.0 - 1.0)")
    parser.add_argument("--emo_text", action="store_true", help="Automatically guide emotion based on text content")
    
    # Subtitle arguments
    parser.add_argument("--srt", type=str, default=None, help="Output path for SRT subtitle file (Optional)")
    parser.add_argument("--json_subtitle", type=str, default=None, help="Output path for JSON subtitle file (Optional)")
    parser.add_argument("--max_tokens", type=int, default=80, help="Maximum model token limit; internal grouping never exceeds 120 tokens")
    parser.add_argument("--max_char_len", type=int, default=80, help="Maximum display length used to split text before synthesis")
    parser.add_argument("--markup_version", type=str, default=None, help="Markup format version")

    # Model configuration
    parser.add_argument("--model_dir", type=str, default="checkpoints", help="Directory containing model weights")
    parser.add_argument("--cfg", type=str, default="checkpoints/config.yaml", help="Path to config.yaml")

    return parser


def validate_synthesis_options(args: argparse.Namespace) -> None:
    """Reject invalid advances and collisions before loading model weights."""
    if args.subtitle_offset != "auto" and not math.isfinite(float(args.subtitle_offset)):
        raise ValueError("--subtitle_offset must be auto or finite milliseconds.")
    outputs = [Path(p) for p in (args.output, args.srt, args.json_subtitle) if p]
    inputs = {Path(p).resolve() for p in (args.voice, args.emo) if p}
    if len({p.resolve() for p in outputs}) != len(outputs):
        raise ValueError("Audio and subtitle output paths must be different.")
    for path in outputs:
        if path.resolve() in inputs or path.is_symlink() or path.is_dir():
            raise ValueError(f"Invalid synthesis output path: {path}")


def build_whisperx_aligner(
    args: argparse.Namespace, tokenizer: object, config: RuntimeConfig
) -> WhisperXAligner | None:
    """Use one offline language/model pair for full synthesis and local edits."""
    if not (args.srt or args.json_subtitle):
        return None
    language = args.whisperx_language
    if language == "auto":
        language = getattr(tokenizer, "lang", config.whisperx.language)
    model = config.whisperx.model_dir
    if language == "en" and config.whisperx.language == "zh":
        model = model.parent / "en"
    return WhisperXAligner(
        runtime_dir=args.whisperx_runtime_dir,
        language=language,
        device=args.whisperx_device,
        model_name=args.whisperx_model if args.whisperx_model is not None else str(model),
        normalize=getattr(tokenizer, "normalize_segment", str.lower),
        english_model=(
            model.parent / "en"
            if language == "zh" and args.whisperx_language == "auto"
            and args.whisperx_model is None
            else None
        ),
    )


def run_synthesis_mode(
    args: argparse.Namespace,
    tts: object,
    runtime_config: RuntimeConfig,
) -> None:
    """Publish a complete set only after validating the final subtitle timeline."""
    import tempfile

    validate_synthesis_options(args)
    with tempfile.TemporaryDirectory(prefix="indextts-full-") as directory:
        paths = (args.output, args.srt, args.json_subtitle)
        staged = {
            path: str(Path(directory) / f"{index}{Path(path).suffix}")
            for index, path in enumerate(paths)
            if path
        }
        _render_synthesis(args, tts, staged, runtime_config)
        _publish_outputs(staged, replace_existing=True)
    print(f"\n>> Success! Audio saved to: {args.output}")
    if args.srt:
        print(f">> SRT subtitle saved to: {args.srt}")
    if args.json_subtitle:
        print(f">> JSON subtitle saved to: {args.json_subtitle}")


def _render_synthesis(
    args: argparse.Namespace, tts: object, staged: dict[str, str], config: RuntimeConfig
) -> None:
    """Generate temporary audio and subtitles, preserving final debug paths."""
    import json

    print(">> Starting synthesis...")
    print(f"   Text: {args.text}")
    print(f"   Speaker Voice: {args.voice}")
    if args.emo:
        print(f"   Emotion Voice: {args.emo} (Alpha: {args.alpha})")
    if args.emo_text:
        print("   Emotion Mode: Auto (Guided by text)")

    need_timestamps = bool(args.srt or args.json_subtitle)
    whisperx_aligner = build_whisperx_aligner(
        args, getattr(tts, "tokenizer", None), config
    )
    actions = parse_text_actions(args.text, markup_version=args.markup_version)
    print(f">> Parsed actions: {actions}")
    # Decoding an intermediate MP3 can add encoder padding to the speech timeline.
    audio_path = staged[args.output]
    encode_mp3 = Path(audio_path).suffix.lower() == ".mp3"
    render_path = audio_path + ".wav" if encode_mp3 else audio_path
    timestamps = concatenate_audio_actions(
        actions=actions,
        tts=tts,
        voice=args.voice,
        emo=args.emo,
        alpha=args.alpha,
        emo_text=args.emo_text,
        max_tokens=args.max_tokens,
        speed=args.speed,
        output_path=render_path,
        connect_debug_output_path=args.output,
        need_timestamps=need_timestamps,
        max_char_len=args.max_char_len,
        markup_version=args.markup_version,
        leading_silence=args.leading_silence,
        trailing_silence=args.trailing_silence,
        subtitle_offset=args.subtitle_offset,
        connect_candidates=args.connect_candidates,
        connect_max_gap_ms=args.connect_max_gap_ms,
        connect_aligner_model=args.connect_aligner_model,
        connect_aligner_device=args.connect_aligner_device,
        connect_aligner_revision=args.connect_aligner_revision,
        connect_debug_dir=args.connect_debug_dir,
        connect_processing=args.connect_processing,
        connect_max_shorten_ms=args.connect_max_shorten_ms,
        whisperx_aligner=whisperx_aligner,
        connect_debug_protected_paths=[
            args.output,
            args.srt,
            args.json_subtitle,
            args.source_audio,
            args.source_subtitle,
            args.voice,
            args.emo,
        ],
    )
    if encode_mp3:
        import torchaudio

        from indextts.utils.common import reserve_headroom

        samples, rate = torchaudio.load(render_path)
        torchaudio.save(audio_path, reserve_headroom(samples), rate)
    if not need_timestamps:
        return
    if not timestamps:
        raise ValueError("No subtitles generated for the requested audio.")
    print("\n>> Generated Subtitles:")
    for timestamp in timestamps:
        print(
            f"   [{timestamp['start']:.3f}s -> "
            f"{timestamp['end']:.3f}s] {timestamp['text']}"
        )
    if args.srt:
        srt_content = generate_srt(timestamps)
        with open(staged[args.srt], "w", encoding="utf-8") as output_file:
            output_file.write(srt_content)
    if not args.json_subtitle:
        return
    try:
        import torchaudio

        info = torchaudio.info(staged[args.output])
        sample_rate = info.sample_rate
        total_seconds = round(info.num_frames / info.sample_rate, 2)
    except Exception:
        sample_rate = 22050
        total_seconds = round(float(timestamps[-1]["end"]), 2)
    json_data = {
        "audio_file": os.path.basename(args.output),
        "sample_rate": sample_rate,
        "total_seconds": total_seconds,
        "sentences": timestamps,
    }
    with open(staged[args.json_subtitle], "w", encoding="utf-8") as output_file:
        json.dump(json_data, output_file, ensure_ascii=False, indent=2)


def run_regeneration_mode(
    args: argparse.Namespace,
    tts: object,
    runtime_config: RuntimeConfig,
) -> None:
    """Run segment regeneration with current synthesis and alignment options."""
    replacement_requests = parse_replacements(args.regenerate_segments)
    requested_debug_segments_dir = resolve_debug_segments_dir(
        args.output,
        args.debug_segments_dir,
    )
    regeneration_options = RegenerationOptions(
        source_audio=args.source_audio,
        source_subtitle=args.source_subtitle,
        output_audio=args.output,
        output_srt=args.srt,
        output_json=args.json_subtitle,
        debug_segments_dir=allocate_connect_debug_dir(
            requested_debug_segments_dir
        ),
    )
    print(">> Starting segment regeneration...")
    print(f"   Source Audio: {args.source_audio}")
    print(f"   Source Subtitle: {args.source_subtitle}")
    print(f"   Replacement Count: {len(replacement_requests)}")
    print(f"   Speaker Voice: {args.voice}")
    if args.emo:
        print(f"   Emotion Voice: {args.emo} (Alpha: {args.alpha})")
    if args.emo_text:
        print("   Emotion Mode: Auto (Guided by text)")

    replacement_counter = {"value": 0}
    tokenizer = getattr(tts, "tokenizer", None)
    cue_separator = " " if getattr(tokenizer, "lang", None) == "en" else ""

    def generate_replacement_segment(
        request: ReplacementRequest,
        output_path: str,
    ) -> None:
        """Synthesize one replacement segment with current CLI options."""
        replacement_counter["value"] += 1
        text_to_synthesize = (
            cue_separator.join(request.text)
            if isinstance(request.text, list)
            else request.text
        )
        replacement_actions = parse_text_actions(
            text_to_synthesize,
            markup_version=args.markup_version,
        )
        concatenate_audio_actions(
            actions=replacement_actions,
            tts=tts,
            voice=args.voice,
            emo=args.emo,
            alpha=args.alpha,
            emo_text=args.emo_text,
            max_tokens=args.max_tokens,
            speed=request.speech_speed,
            output_path=output_path,
            need_timestamps=False,
            max_char_len=args.max_char_len,
            markup_version=args.markup_version,
            leading_silence=0.0,
            trailing_silence=0.0,
            connect_candidates=args.connect_candidates,
            connect_max_gap_ms=args.connect_max_gap_ms,
            connect_aligner_model=args.connect_aligner_model,
            connect_aligner_device=args.connect_aligner_device,
            connect_aligner_revision=args.connect_aligner_revision,
            connect_debug_dir=args.connect_debug_dir,
            connect_processing=args.connect_processing,
            connect_max_shorten_ms=args.connect_max_shorten_ms,
            connect_debug_protected_paths=[
                args.output,
                args.srt,
                args.json_subtitle,
                args.source_audio,
                args.source_subtitle,
                args.voice,
                args.emo,
            ],
            connect_debug_output_path=args.output,
            connect_debug_subdirectory=(
                f"replacement_{replacement_counter['value']:03d}"
            ),
        )

    def clean_alignment_text(text: str) -> str:
        """Exclude pauses and markup from multi-sentence WhisperX inputs."""
        return "".join(
            replacement_alignment_text(value, args.markup_version)
            for action, value in parse_text_actions(text, args.markup_version)
            if action == "text"
        )

    def clean_replacement_subtitle(text: str) -> str:
        """Remove synthesis markup from replacement subtitle text."""
        actions = parse_text_actions(text, markup_version=args.markup_version)
        return "".join(
            clean_text_for_subtitles(
                value,
                markup_version=args.markup_version,
            )
            for action_type, value in actions
            if action_type == "text"
        )

    whisperx_aligner = build_whisperx_aligner(args, tokenizer, runtime_config)

    def regeneration_alignment_resolver(
        segment_path: str,
        text: str,
        sentence_texts: Sequence[str],
        generated_samples: int,
        sample_rate: int,
    ) -> list[SentenceTiming]:
        """Resolve replacement sentence boundaries through WhisperX."""
        if whisperx_aligner is None:
            raise RuntimeError("WhisperX aligner is unavailable.")
        audio = None
        if whisperx_aligner.language == "zh":
            import torchaudio

            waveform, rate = torchaudio.load(segment_path)
            audio = (waveform[0].numpy(), rate)
        boundaries = whisperx_aligner.align_sentences(
            segment_path,
            sentence_texts,
            0.0,
            generated_samples / sample_rate,
            audio=audio,
        )
        return [
            SentenceTiming(
                round(start * sample_rate),
                round(end * sample_rate),
            )
            for start, end in boundaries
        ]

    result = regenerate_audio_segments(
        options=regeneration_options,
        requests=replacement_requests,
        segment_generator=generate_replacement_segment,
        subtitle_cleaner=clean_replacement_subtitle,
        alignment_cleaner=clean_alignment_text,
        alignment_resolver=(
            regeneration_alignment_resolver
            if whisperx_aligner is not None
            else None
        ),
    )
    print(f"\n>> Success! Audio saved to: {result.output_audio}")
    if result.output_srt:
        print(f">> SRT subtitle saved to: {result.output_srt}")
    if result.output_json:
        print(f">> JSON subtitle saved to: {result.output_json}")
    print(f">> Total duration: {result.total_seconds:.3f}s")
    print(f">> Subtitle count: {result.subtitle_count}")


def _task_language(args: argparse.Namespace) -> str:
    """Choose one model language from the complete script or original edit cues."""
    if args.source_subtitle is not None:
        cues = load_subtitles(args.source_subtitle)
        text = " ".join(
            " ".join(cue.text) if isinstance(cue.text, list) else cue.text
            for cue in cues
        )
    else:
        # Check both sides of pronunciation/replacement markup, excluding control names.
        text = " ".join(
            clean(value, args.markup_version)
            for action, value in parse_text_actions(args.text, args.markup_version)
            if action == "text"
            for clean in (clean_text_for_subtitles, clean_text_for_synthesis)
        )
    return script_language(text) or "zh"


def main(argv: Sequence[str] | None = None) -> None:
    """Run CLI inference after strict runtime configuration preloading."""
    config = preload_runtime_config(argv)
    parser = build_argument_parser(config)
    args = parser.parse_args(argv)

    try:
        mode = resolve_cli_mode(
            text=args.text,
            source_audio=args.source_audio,
            source_subtitle=args.source_subtitle,
            regenerate_segments=args.regenerate_segments,
            output_srt=args.srt,
            output_json=args.json_subtitle,
        )
        if mode == "regeneration":
            parse_replacements(args.regenerate_segments)
        else:
            validate_synthesis_options(args)
        requested_debug_segments_dir = resolve_debug_segments_dir(
            args.output, args.debug_segments_dir
        )
        debug_segments_dir = allocate_connect_debug_dir(
            requested_debug_segments_dir
        )
        regeneration_options = (
            RegenerationOptions(
                source_audio=args.source_audio,
                source_subtitle=args.source_subtitle,
                output_audio=args.output,
                output_srt=args.srt,
                output_json=args.json_subtitle,
                debug_segments_dir=debug_segments_dir,
            )
            if mode == "regeneration"
            else None
        )
        ConnectSelectionOptions(
            candidate_count=args.connect_candidates,
            max_gap_ms=args.connect_max_gap_ms,
        )
        ConservativeProcessingOptions(
            maximum_shorten_ms=args.connect_max_shorten_ms,
        )
        if args.connect_aligner_device != "cpu":
            raise ValueError("--connect_aligner_device currently supports cpu only.")
        if regeneration_options is not None:
            validate_regeneration_paths(regeneration_options)
            if args.speed != 1.0:
                raise ValueError(
                    "Regeneration mode uses per-segment speechSpeed; "
                    "do not pass --speed."
                )
            if not os.path.isfile(args.voice):
                raise ValueError(f"Speaker voice does not exist: {args.voice}")
            if args.emo is not None and not os.path.isfile(args.emo):
                raise ValueError(f"Emotion voice does not exist: {args.emo}")
        language = _task_language(args)
    except ValueError as exc:
        parser.error(str(exc))

    print(f">> Initializing IndexTTS2 (FP16={args.fp16}, Compile={args.compile}, lang={language})...")
    
    try:
        from indextts.infer_v2_5 import IndexTTS2

        tts = IndexTTS2(
            cfg_path=args.cfg,
            model_dir=args.model_dir,
            use_fp16=args.fp16,
            use_torch_compile=args.compile,
            use_qwen_emo=args.emo_text,
            lang=language,
        )

        if mode == "regeneration":
            run_regeneration_mode(args, tts, config)
        else:
            run_synthesis_mode(args, tts, config)

    except Exception as e:
        print(f"\n>> Error during inference: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
