import os
import argparse
import math
import sys

from audio_segment_regenerator import (
    RegenerationOptions,
    ReplacementRequest,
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
from connect_markup import ForcedSegment, split_forced_segments
from connect_waveform_processor import ConservativeProcessingOptions

# 1. 导入 IndexTTS2 (这会触发原脚本中的缓存路径设置)
from indextts.infer_v2 import IndexTTS2

# 2. 立即覆盖为系统默认路径，防止重复下载
# 这将确保 CLI 使用与 WebUI 相同的 /root/.cache/huggingface 目录
os.environ['HF_HUB_CACHE'] = '/root/.cache/huggingface/hub'
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 解决脚本在不同目录下运行时的模块导入问题
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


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
        ),
        options=ConnectSelectionOptions(
            candidate_count=connect_candidates,
            max_gap_ms=connect_max_gap_ms,
        ),
        processing_options=processing_options,
    )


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
    boundary_silence=0.3,
    connect_candidates=3,
    connect_max_gap_ms=None,
    connect_aligner_model="fa-zh",
    connect_aligner_device="cpu",
    connect_debug_dir=None,
    connect_processing="conservative",
    connect_max_shorten_ms=120.0,
):
    import torch
    import torchaudio
    import tempfile
    
    waveforms = []
    sample_rate = 22050
    current_time = 0.0
    all_timestamps = []
    
    # Create temporary directory for segment synthesis
    with tempfile.TemporaryDirectory() as temp_dir:
        for idx, action in enumerate(actions):
            action_type, val = action
            if action_type == 'text':
                text_units = split_text_for_synthesis(
                    val,
                    max_char_len=max_char_len,
                    markup_version=markup_version,
                )
                temp_segment_path = os.path.join(temp_dir, f"seg_{idx}.wav")
                synth_text = clean_text_for_synthesis(
                    val, markup_version=markup_version
                )
                has_connect = any(unit.connect_spans for unit in text_units)
                selector = build_connect_selector(
                    has_connect=has_connect,
                    connect_candidates=connect_candidates,
                    connect_max_gap_ms=connect_max_gap_ms,
                    connect_aligner_model=connect_aligner_model,
                    connect_aligner_device=connect_aligner_device,
                    connect_processing=connect_processing,
                    connect_max_shorten_ms=connect_max_shorten_ms,
                )
                action_debug_dir = (
                    os.path.join(
                        connect_debug_dir
                        or resolve_connect_debug_dir(output_path, None),
                        f"action_{idx + 1:03d}",
                    )
                    if has_connect
                    else None
                )
                inference_result = tts.infer(
                    spk_audio_prompt=voice,
                    text=synth_text,
                    output_path=temp_segment_path,
                    emo_audio_prompt=emo,
                    emo_alpha=alpha,
                    use_emo_text=emo_text,
                    max_text_tokens_per_segment=max_tokens,
                    verbose=False,
                    return_timestamps=need_timestamps,
                    presegmented_segments=text_units,
                    connect_selector=selector,
                    connect_speech_speed=speed,
                    connect_debug_dir=action_debug_dir,
                )
                waveform, sr = torchaudio.load(temp_segment_path)
                sample_rate = sr
                duration = waveform.shape[-1] / sr
                if need_timestamps:
                    if not isinstance(inference_result, tuple):
                        raise ValueError("IndexTTS returned no segment timestamps.")
                    all_timestamps.extend(
                        build_presegmented_subtitles(
                            text_units,
                            inference_result[1],
                            current_time,
                            duration,
                        )
                    )
                waveforms.append(waveform)
                current_time += duration
                
            elif action_type == 'pause':
                pause_duration = val
                num_channels = waveforms[-1].shape[0] if waveforms else 1
                silence_samples = int(sample_rate * pause_duration)
                silence_tensor = torch.zeros(num_channels, silence_samples, dtype=torch.float32)
                waveforms.append(silence_tensor)
                current_time += silence_samples / sample_rate
                
    if waveforms:
        final_waveform = torch.cat(waveforms, dim=-1)
        if os.path.dirname(output_path) != "":
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torchaudio.save(output_path, final_waveform, sample_rate)
        
        if speed != 1.0:
            original_duration = final_waveform.shape[-1] / sample_rate
            change_audio_speed(output_path, speed)
            if need_timestamps:
                stretched_waveform, stretched_sample_rate = torchaudio.load(
                    output_path
                )
                stretched_duration = (
                    stretched_waveform.shape[-1] / stretched_sample_rate
                )
                duration_scale = stretched_duration / original_duration
                for sub in all_timestamps:
                    sub["start"] = round(sub["start"] * duration_scale, 3)
                    sub["end"] = round(sub["end"] * duration_scale, 3)

        if boundary_silence > 0:
            padded_waveform, sample_rate = torchaudio.load(output_path)
            padded_waveform = pad_waveform_boundaries(
                padded_waveform,
                sample_rate,
                boundary_silence,
            )
            torchaudio.save(output_path, padded_waveform, sample_rate)
            if need_timestamps:
                for sub in all_timestamps:
                    sub["start"] = round(sub["start"] + boundary_silence, 3)
                    sub["end"] = round(sub["end"] + boundary_silence, 3)
                    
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


def main():
    parser = argparse.ArgumentParser(description="IndexTTS2 CLI Inference Tool (V2)")
    
    # Core arguments
    parser.add_argument("-t", "--text", type=str, default=None, help="Text to synthesize")
    parser.add_argument("-v", "--voice", type=str, required=True, help="Path to speaker reference audio (.wav)")
    parser.add_argument("-o", "--output", type=str, default="output_cli.wav", help="Output path for generated audio")
    parser.add_argument("--speed", type=float, default=1.0, help="Full-text audio playback speed factor (e.g. 1.2 or 0.8)")
    parser.add_argument("--boundary_silence", type=float, default=0.3, help="Silence duration in seconds added before and after the generated audio")
    parser.add_argument("--source_audio", type=str, default=None, help="Source MP3 for subtitle-aligned segment regeneration")
    parser.add_argument("--source_subtitle", type=str, default=None, help="Source SRT or JSON subtitle for segment regeneration")
    parser.add_argument("--regenerate_segments", type=str, default=None, help="JSON array of [start, end, replacement text, speechSpeed] items")
    parser.add_argument("--debug_segments_dir", type=str, default=None, help="Directory for generated replacement WAVs and metadata (default: output_stem_debug_segments)")
    parser.add_argument("--connect_candidates", type=int, default=3, help="Candidates generated for each connect segment (1-5)")
    parser.add_argument("--connect_max_gap_ms", type=float, default=None, help="Optional hard limit for the speed-adjusted internal connect gap in milliseconds")
    parser.add_argument("--connect_aligner_model", type=str, default="fa-zh", help="FunASR timestamp model name or local path")
    parser.add_argument("--connect_aligner_device", type=str, default="cpu", help="Connect aligner device; first release supports cpu only")
    parser.add_argument("--connect_debug_dir", type=str, default=None, help="Connect candidate debug directory (default: output_stem_connect_debug)")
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
    parser.add_argument("--max_tokens", type=int, default=120, help="Max tokens per segment (lower values like 20-30 force shorter subtitle segments)")
    parser.add_argument("--max_char_len", type=int, default=80, help="Maximum display length used to split text before synthesis")
    parser.add_argument("--markup_version", type=str, default=None, help="Markup format version")

    # Model configuration
    parser.add_argument("--model_dir", type=str, default="checkpoints", help="Directory containing model weights")
    parser.add_argument("--cfg", type=str, default="checkpoints/config.yaml", help="Path to config.yaml")

    args = parser.parse_args()

    try:
        mode = resolve_cli_mode(
            text=args.text,
            source_audio=args.source_audio,
            source_subtitle=args.source_subtitle,
            regenerate_segments=args.regenerate_segments,
            output_srt=args.srt,
            output_json=args.json_subtitle,
        )
        replacement_requests = (
            parse_replacements(args.regenerate_segments)
            if mode == "regeneration"
            else []
        )
        regeneration_options = (
            RegenerationOptions(
                source_audio=args.source_audio,
                source_subtitle=args.source_subtitle,
                output_audio=args.output,
                output_srt=args.srt,
                output_json=args.json_subtitle,
                debug_segments_dir=resolve_debug_segments_dir(
                    args.output, args.debug_segments_dir
                ),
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
        validate_connect_debug_path(
            resolve_connect_debug_dir(args.output, args.connect_debug_dir),
            [
                args.output,
                args.srt,
                args.json_subtitle,
                args.source_audio,
                args.source_subtitle,
                args.voice,
                args.emo,
            ],
        )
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
    except ValueError as exc:
        parser.error(str(exc))

    print(f">> Initializing IndexTTS2 (FP16={args.fp16}, Compile={args.compile})...")
    
    try:
        tts = IndexTTS2(
            cfg_path=args.cfg,
            model_dir=args.model_dir,
            use_fp16=args.fp16,
            use_torch_compile=args.compile
        )

        print(f">> Starting {'segment regeneration' if mode == 'regeneration' else 'synthesis'}...")
        if mode == "synthesis":
            print(f"   Text: {args.text}")
        else:
            print(f"   Source Audio: {args.source_audio}")
            print(f"   Source Subtitle: {args.source_subtitle}")
            print(f"   Replacement Count: {len(replacement_requests)}")
        print(f"   Speaker Voice: {args.voice}")
        if args.emo:
            print(f"   Emotion Voice: {args.emo} (Alpha: {args.alpha})")
        if args.emo_text:
            print(f"   Emotion Mode: Auto (Guided by text)")

        if mode == "regeneration":
            if regeneration_options is None:
                raise RuntimeError("Regeneration options were not initialized.")

            def generate_replacement_segment(
                request: ReplacementRequest, output_path: str
            ) -> None:
                """Synthesize one replacement segment with current CLI options."""
                replacement_counter["value"] += 1
                replacement_actions = parse_text_actions(
                    request.text, markup_version=args.markup_version
                )
                replacement_debug_dir = os.path.join(
                    connect_debug_root,
                    f"replacement_{replacement_counter['value']:03d}",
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
                    boundary_silence=0.0,
                    connect_candidates=args.connect_candidates,
                    connect_max_gap_ms=args.connect_max_gap_ms,
                    connect_aligner_model=args.connect_aligner_model,
                    connect_aligner_device=args.connect_aligner_device,
                    connect_debug_dir=replacement_debug_dir,
                    connect_processing=args.connect_processing,
                    connect_max_shorten_ms=args.connect_max_shorten_ms,
                )

            def clean_replacement_subtitle(text: str) -> str:
                """Remove synthesis markup from replacement subtitle text."""
                actions = parse_text_actions(text, markup_version=args.markup_version)
                return "".join(
                    clean_text_for_subtitles(
                        value, markup_version=args.markup_version
                    )
                    for action_type, value in actions
                    if action_type == "text"
                )

            replacement_counter = {"value": 0}
            connect_debug_root = resolve_connect_debug_dir(
                args.output,
                args.connect_debug_dir,
            )
            result = regenerate_audio_segments(
                options=regeneration_options,
                requests=replacement_requests,
                segment_generator=generate_replacement_segment,
                subtitle_cleaner=clean_replacement_subtitle,
            )
            print(f"\n>> Success! Audio saved to: {result.output_audio}")
            if result.output_srt:
                print(f">> SRT subtitle saved to: {result.output_srt}")
            if result.output_json:
                print(f">> JSON subtitle saved to: {result.output_json}")
            print(f">> Total duration: {result.total_seconds:.3f}s")
            print(f">> Subtitle count: {result.subtitle_count}")
            return

        need_timestamps = bool(args.srt or args.json_subtitle)

        # Parse text actions for pauses and pronunciation markup
        actions = parse_text_actions(args.text, markup_version=args.markup_version)
        print(f">> Parsed actions: {actions}")

        # Execute inference and audio concatenation
        timestamps = concatenate_audio_actions(
            actions=actions,
            tts=tts,
            voice=args.voice,
            emo=args.emo,
            alpha=args.alpha,
            emo_text=args.emo_text,
            max_tokens=args.max_tokens,
            speed=args.speed,
            output_path=args.output,
            need_timestamps=need_timestamps,
            max_char_len=args.max_char_len,
            markup_version=args.markup_version,
            boundary_silence=args.boundary_silence,
            connect_candidates=args.connect_candidates,
            connect_max_gap_ms=args.connect_max_gap_ms,
            connect_aligner_model=args.connect_aligner_model,
            connect_aligner_device=args.connect_aligner_device,
            connect_debug_dir=resolve_connect_debug_dir(
                args.output,
                args.connect_debug_dir,
            ),
            connect_processing=args.connect_processing,
            connect_max_shorten_ms=args.connect_max_shorten_ms,
        )

        print(f"\n>> Success! Audio saved to: {args.output}")

        if need_timestamps and timestamps:
            print("\n>> Generated Subtitles:")
            for ts in timestamps:
                print(f"   [{ts['start']:.3f}s -> {ts['end']:.3f}s] {ts['text']}")

            if args.srt:
                srt_content = generate_srt(timestamps)
                # Ensure parent directories exist
                if os.path.dirname(args.srt) != "":
                    os.makedirs(os.path.dirname(args.srt), exist_ok=True)
                with open(args.srt, "w", encoding="utf-8") as f:
                    f.write(srt_content)
                print(f">> SRT subtitle saved to: {args.srt}")

            if args.json_subtitle:
                import json
                
                # Fetch audio metadata using torchaudio, fallback to estimates if it fails
                try:
                    import torchaudio
                    info = torchaudio.info(args.output)
                    sample_rate = info.sample_rate
                    total_seconds = round(info.num_frames / info.sample_rate, 2)
                except Exception:
                    sample_rate = 22050
                    total_seconds = round(timestamps[-1]["end"], 2) if timestamps else 0.0

                json_data = {
                    "audio_file": os.path.basename(args.output),
                    "sample_rate": sample_rate,
                    "total_seconds": total_seconds,
                    "sentences": timestamps
                }

                # Ensure parent directories exist
                if os.path.dirname(args.json_subtitle) != "":
                    os.makedirs(os.path.dirname(args.json_subtitle), exist_ok=True)
                with open(args.json_subtitle, "w", encoding="utf-8") as f:
                    json.dump(json_data, f, ensure_ascii=False, indent=2)
                print(f">> JSON subtitle saved to: {args.json_subtitle}")

    except Exception as e:
        print(f"\n>> Error during inference: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
