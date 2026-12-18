"""Tests for normal synthesis subtitle timestamps."""

import argparse
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


infer_v2_stub = types.ModuleType("indextts.infer_v2")
infer_v2_stub.IndexTTS2 = object
sys.modules.setdefault("indextts.infer_v2", infer_v2_stub)


def passthrough_padding(waveform, *_args):
    """Return a waveform unchanged for dependency-free subtitle tests."""
    return waveform


audio_padding_stub = types.ModuleType("audio_padding")
audio_padding_stub.pad_waveform_boundaries = passthrough_padding
sys.modules.setdefault("audio_padding", audio_padding_stub)

import cli_v2  # noqa: E402
from audio_segment_regenerator import RegenerationResult  # noqa: E402
from whisperx_alignment import AlignedCharacter  # noqa: E402


RUNTIME_CONFIG = """\
huggingface:
  cache_dir: ../models/hf_cache
  offline: true

whisperx:
  runtime_dir: ../../whisperx-runtime
  model_dir: ../models/whisperx/zh
  language: yue
  device: cpu

funasr:
  model: local-fa-zh
  model_revision: yaml-revision
  device: cpu
"""


class CLIConfigurationTests(unittest.TestCase):
    """Verify runtime configuration precedence in the CLI parser."""

    def _write_runtime_config(self, directory: Path) -> Path:
        """Write one CLI runtime configuration fixture."""
        config_dir = directory / "configs"
        config_dir.mkdir()
        config_path = config_dir / "runtime.yaml"
        config_path.write_text(RUNTIME_CONFIG, encoding="utf-8")
        return config_path

    def _load_parser(self, config_path: Path) -> argparse.ArgumentParser:
        """Preload one fixture and construct its full CLI parser."""
        self.assertTrue(callable(getattr(cli_v2, "preload_runtime_config", None)))
        self.assertTrue(callable(getattr(cli_v2, "build_argument_parser", None)))
        config = cli_v2.preload_runtime_config(
            ["--runtime_config", str(config_path)]
        )
        return cli_v2.build_argument_parser(config)

    def test_yaml_supplies_cli_defaults_and_resolves_relative_model_path(self) -> None:
        """Use fully resolved YAML values when no higher-priority input exists."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_runtime_config(Path(temp_dir))
            with patch.dict(os.environ, {}, clear=True):
                parser = self._load_parser(config_path)
                args = parser.parse_args(["--voice", "voice.wav"])

        self.assertEqual(
            str((config_path.parent / "../models/whisperx/zh").resolve()),
            args.whisperx_model,
        )
        self.assertEqual("yue", args.whisperx_language)
        self.assertEqual("cpu", args.whisperx_device)
        self.assertEqual(
            str((config_path.parent / "../../whisperx-runtime").resolve()),
            args.whisperx_runtime_dir,
        )
        self.assertEqual("local-fa-zh", args.connect_aligner_model)
        self.assertEqual("cpu", args.connect_aligner_device)
        self.assertEqual("yaml-revision", args.connect_aligner_revision)

    def test_environment_overrides_yaml_whisperx_model(self) -> None:
        """Prefer an existing WhisperX environment model over the YAML default."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_runtime_config(Path(temp_dir))
            with patch.dict(
                os.environ,
                {"WHISPERX_MODEL": "/environment/whisperx"},
                clear=True,
            ):
                parser = self._load_parser(config_path)
                args = parser.parse_args(["--voice", "voice.wav"])

        self.assertEqual("/environment/whisperx", args.whisperx_model)

    def test_cli_whisperx_model_overrides_environment(self) -> None:
        """Prefer an explicit CLI WhisperX model over the environment."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_runtime_config(Path(temp_dir))
            with patch.dict(
                os.environ,
                {"WHISPERX_MODEL": "/environment/whisperx"},
                clear=True,
            ):
                parser = self._load_parser(config_path)
                args = parser.parse_args(
                    [
                        "--voice",
                        "voice.wav",
                        "--whisperx_model",
                        "/cli/whisperx",
                    ]
                )

        self.assertEqual("/cli/whisperx", args.whisperx_model)

    def test_whisperx_runtime_directory_uses_cli_environment_yaml_priority(self) -> None:
        """Resolve the fixed runtime with CLI taking precedence over environment."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_runtime_config(Path(temp_dir))
            with patch.dict(
                os.environ,
                {"WHISPERX_RUNTIME_DIR": "/environment/runtime"},
                clear=True,
            ):
                parser = self._load_parser(config_path)
                environment_args = parser.parse_args(["--voice", "voice.wav"])
                cli_args = parser.parse_args(
                    [
                        "--voice",
                        "voice.wav",
                        "--whisperx_runtime_dir",
                        "/cli/runtime",
                    ]
                )

        self.assertEqual("/environment/runtime", environment_args.whisperx_runtime_dir)
        self.assertEqual("/cli/runtime", cli_args.whisperx_runtime_dir)

    def test_main_formats_missing_runtime_config_without_traceback(self) -> None:
        """Report a missing preload YAML through the concise pre-parser path."""
        captured = StringIO()
        missing_path = "/definitely/missing/index-tts-runtime.yaml"
        with redirect_stderr(captured), self.assertRaises(SystemExit) as raised:
            cli_v2.main(["--runtime_config", missing_path])

        self.assertNotEqual(0, raised.exception.code)
        self.assertIn("运行时配置文件不存在", captured.getvalue())
        self.assertIn(missing_path, captured.getvalue())
        self.assertNotIn("Traceback", captured.getvalue())

    def test_main_formats_malformed_runtime_config_without_traceback(self) -> None:
        """Report malformed YAML through the concise pre-parser path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.yaml"
            config_path.write_text("huggingface: [\n", encoding="utf-8")
            captured = StringIO()
            with redirect_stderr(captured), self.assertRaises(SystemExit) as raised:
                cli_v2.main(["--runtime_config", str(config_path)])

        self.assertNotEqual(0, raised.exception.code)
        self.assertIn("YAML 解析失败", captured.getvalue())
        self.assertIn(str(config_path), captured.getvalue())
        self.assertNotIn("Traceback", captured.getvalue())

    def test_run_regeneration_mode_uses_generated_wav_for_whisperx_metadata(self) -> None:
        """Execute the real regeneration resolver for a multi-sentence group."""
        import json
        import torch
        import torchaudio

        aligned_paths: list[str] = []

        class FakeAligner(cli_v2.WhisperXAligner):
            """Return complete deterministic timings for the generated text."""

            def align(self, audio_path, text, start, end):
                """Capture the retained WAV path and align every input character."""
                self.assertTrue(Path(audio_path).is_file())
                self.assertEqual("replacement_1.wav", Path(audio_path).name)
                self.assertEqual("新一新二", text)
                self.assertEqual(0.0, start)
                self.assertEqual(2.0, end)
                aligned_paths.append(audio_path)
                return tuple(
                    AlignedCharacter(character, index * 0.25, (index + 1) * 0.25)
                    for index, character in enumerate(text)
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config_path = self._write_runtime_config(temp_path)
            config = cli_v2.preload_runtime_config(
                ["--runtime_config", str(config_path)]
            )
            source_audio = temp_path / "source.mp3"
            source_subtitle = temp_path / "source.srt"
            voice = temp_path / "voice.wav"
            output_audio = temp_path / "output.mp3"
            output_json = temp_path / "output.json"
            torchaudio.save(str(source_audio), torch.zeros(1, 32000), 16000)
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n旧一。\n\n"
                "2\n00:00:01,000 --> 00:00:02,000\n旧二。\n",
                encoding="utf-8",
            )
            torchaudio.save(str(voice), torch.zeros(1, 1600), 16000)
            parser = cli_v2.build_argument_parser(config)
            args = parser.parse_args(
                [
                    "--voice",
                    str(voice),
                    "--source_audio",
                    str(source_audio),
                    "--source_subtitle",
                    str(source_subtitle),
                    "--regenerate_segments",
                    '[["00:00:00.000","00:00:02.000",["新一。","新二。"],1.0]]',
                    "--output",
                    str(output_audio),
                    "--json_subtitle",
                    str(output_json),
                ]
            )

            def write_replacement(**kwargs):
                """Materialize the continuous replacement WAV."""
                torchaudio.save(kwargs["output_path"], torch.ones(1, 32000), 16000)

            fake_aligner = FakeAligner(".", "zh", "cpu", ".")
            fake_aligner.assertTrue = self.assertTrue
            fake_aligner.assertEqual = self.assertEqual
            with patch.object(
                cli_v2, "concatenate_audio_actions", side_effect=write_replacement
            ), patch.object(
                cli_v2, "WhisperXAligner", return_value=fake_aligner
            ), redirect_stdout(StringIO()):
                cli_v2.run_regeneration_mode(args, object(), config)

            metadata = json.loads(output_json.read_text(encoding="utf-8"))[
                "regeneration_groups"
            ][0]

        self.assertEqual(1, len(aligned_paths))
        self.assertEqual("whisperx_alignment", metadata["timing_method"])

    def test_cli_connect_aligner_revision_overrides_yaml(self) -> None:
        """Prefer an explicit connect aligner revision over the YAML default."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_runtime_config(Path(temp_dir))
            with patch.dict(os.environ, {}, clear=True):
                parser = self._load_parser(config_path)
                args = parser.parse_args(
                    [
                        "--voice",
                        "voice.wav",
                        "--connect_aligner_revision",
                        "custom-revision",
                    ]
                )

        self.assertEqual("custom-revision", args.connect_aligner_revision)


class PreSynthesisSubtitleTests(unittest.TestCase):
    """Verify semantic subtitle splitting happens before synthesis."""

    def _run_characterized_action_pipeline(
        self,
        *,
        actions,
        speed: float = 1.0,
        leading_silence: float = 0.0,
        trailing_silence: float = 0.0,
        active_start_seconds: float | None = 0.0,
        stretched_frames: int | None = None,
        subtitle_offset: str = "0",
        task_language: str | None = None,
    ) -> tuple[list[dict[str, object]], dict[str, object]]:
        """Run the legacy action pipeline with deterministic audio doubles."""

        class FakeWaveform:
            """Represent audio only by its channel and frame dimensions."""

            def __init__(self, frames: int, channels: int = 1) -> None:
                """Store deterministic dimensions for orchestration assertions."""
                self.shape = (channels, frames)

        generated_frames: dict[str, int] = {}
        saved_frames: dict[str, int] = {}
        padding_calls: list[tuple[float, float]] = []

        class FakeTTS:
            """Materialize one second of audio for every text action."""

            tokenizer = (
                types.SimpleNamespace(
                    lang=task_language, capacity=600, encode_segment=lambda text: (2, 3)
                )
                if task_language is not None
                else None
            )

            def infer(self, **kwargs):
                """Register the generated segment and its model timestamp."""
                generated_frames[kwargs["output_path"]] = 22050
                return None, [{"start": 0.0, "end": 1.0, "text": kwargs["text"]}]

        def concatenate_waveforms(waveforms, dim):
            """Combine fake frame counts along the requested audio dimension."""
            self.assertEqual(-1, dim)
            return FakeWaveform(
                sum(waveform.shape[-1] for waveform in waveforms),
                waveforms[0].shape[0],
            )

        def create_silence(channels, samples, dtype):
            """Create a fake silence waveform with the requested dimensions."""
            self.assertIs(torch_stub.float32, dtype)
            return FakeWaveform(samples, channels)

        def load_waveform(path):
            """Load generated or published fake frame counts at 22050 Hz."""
            frames = (
                saved_frames[path]
                if path in saved_frames
                else generated_frames[path]
            )
            return FakeWaveform(frames), 22050

        def save_waveform(path, waveform, sample_rate):
            """Record the latest published frame count."""
            self.assertEqual(22050, sample_rate)
            saved_frames[path] = waveform.shape[-1]

        def change_speed(path, requested_speed):
            """Replace the output with the characterized stretched duration."""
            self.assertEqual(speed, requested_speed)
            if stretched_frames is not None:
                saved_frames[path] = stretched_frames

        def pad_boundaries(waveform, sample_rate, padding):
            """Record asymmetric padding and extend the fake waveform."""
            padding_calls.append(padding)
            added_frames = round(sum(padding) * sample_rate)
            return FakeWaveform(waveform.shape[-1] + added_frames)

        torch_stub = types.ModuleType("torch")
        torch_stub.float32 = object()
        torch_stub.cat = concatenate_waveforms
        torch_stub.zeros = create_silence
        torchaudio_stub = types.ModuleType("torchaudio")
        torchaudio_stub.load = load_waveform
        torchaudio_stub.save = save_waveform
        activity = cli_v2.WaveformActivitySummary(
            sample_count=22050,
            duration_seconds=1.0,
            peak_amplitude=1.0,
            activity_threshold=0.01,
            active_start_seconds=active_start_seconds,
            active_end_seconds=1.0,
        )

        with patch.dict(
            sys.modules,
            {"torch": torch_stub, "torchaudio": torchaudio_stub},
        ), patch.object(
            cli_v2,
            "change_audio_speed",
            side_effect=change_speed,
        ), patch.object(
            cli_v2,
            "pad_waveform_boundaries",
            side_effect=pad_boundaries,
        ), patch.object(
            cli_v2,
            "summarize_waveform_activity",
            return_value=activity,
        ), redirect_stdout(StringIO()):
            timestamps = cli_v2.concatenate_audio_actions(
                actions=actions,
                tts=FakeTTS(),
                voice="voice.wav",
                emo=None,
                alpha=1.0,
                emo_text=False,
                max_tokens=120,
                speed=speed,
                output_path="output.wav",
                need_timestamps=True,
                leading_silence=leading_silence,
                trailing_silence=trailing_silence,
                subtitle_offset=subtitle_offset,
            )

        return timestamps, {
            "saved_frames": saved_frames,
            "padding_calls": padding_calls,
        }

    def test_characterizes_one_text_action_followed_by_pause(self) -> None:
        """Append pause audio without creating a subtitle for the pause."""
        timestamps, evidence = self._run_characterized_action_pipeline(
            actions=[("text", "第一句。"), ("pause", 0.5)],
        )

        self.assertEqual(
            [{"start": 0.0, "end": 1.0, "text": "第一句。"}],
            timestamps,
        )
        self.assertEqual(33075, evidence["saved_frames"]["output.wav"])

    def test_characterizes_playback_speed_timestamp_scaling(self) -> None:
        """Scale timestamps by the measured stretched waveform duration."""
        timestamps, _evidence = self._run_characterized_action_pipeline(
            actions=[("text", "第一句。")],
            speed=0.5,
            stretched_frames=44100,
        )

        self.assertEqual(
            [{"start": 0.0, "end": 2.0, "text": "第一句。"}],
            timestamps,
        )

    def test_characterizes_separate_leading_and_trailing_padding(self) -> None:
        """Shift subtitles by leading padding but not trailing padding."""
        timestamps, evidence = self._run_characterized_action_pipeline(
            actions=[("text", "第一句。")],
            leading_silence=100.0,
            trailing_silence=200.0,
        )

        self.assertEqual([(0.1, 0.2)], evidence["padding_calls"])
        self.assertEqual(28665, evidence["saved_frames"]["output.wav"])
        self.assertEqual(
            [{"start": 0.1, "end": 1.1, "text": "第一句。"}],
            timestamps,
        )

    def test_characterizes_auto_offset_preserving_first_subtitle_start(self) -> None:
        """Keep the first start fixed while shortening its end by active start."""
        timestamps, _evidence = self._run_characterized_action_pipeline(
            actions=[("text", "第一句。")],
            leading_silence=300.0,
            active_start_seconds=0.2,
            subtitle_offset="auto",
        )

        self.assertEqual(
            [{"start": 0.3, "end": 1.1, "text": "第一句。"}],
            timestamps,
        )

    def test_chinese_auto_keeps_internal_cuts_and_explicit_pause(self) -> None:
        """A 284 ms initial onset must not advance unrelated Chinese cue boundaries."""
        for second in ("步子怎么迈。", "Good morning."):
            with self.subTest(second=second):
                rows, evidence = self._run_characterized_action_pipeline(
                    actions=[("text", "面具。"), ("pause", 0.5), ("text", second)],
                    leading_silence=300.0,
                    trailing_silence=300.0,
                    active_start_seconds=0.284,
                    subtitle_offset="auto",
                    task_language="zh",
                )
                self.assertEqual(
                    [(0.3, 1.3), (1.8, 2.8)],
                    [(row["start"], row["end"]) for row in rows],
                )
                self.assertEqual([(0.3, 0.3)], evidence["padding_calls"])

    def test_english_auto_and_chinese_manual_still_advance(self) -> None:
        """English uses the measured onset and explicit milliseconds take precedence."""
        for language, offset, texts, expected in [
            ("en", "auto", ("Hello.", "Next."), [(0.3, 1.016), (1.016, 2.016)]),
            ("zh", "120", ("你好。", "再见。"), [(0.3, 1.18), (1.18, 2.18)]),
            ("zh", "-50", ("你好。", "再见。"), [(0.3, 1.35), (1.35, 2.35)]),
        ]:
            with self.subTest(language=language, offset=offset):
                rows, _ = self._run_characterized_action_pipeline(
                    actions=[("text", text) for text in texts],
                    leading_silence=300.0,
                    trailing_silence=300.0,
                    active_start_seconds=0.284,
                    subtitle_offset=offset,
                    task_language=language,
                )
                self.assertEqual(expected, [(r["start"], r["end"]) for r in rows])

    def test_summarizes_waveform_activity_for_timing_diagnostics(self) -> None:
        """Report actual non-silent waveform bounds without changing the audio."""
        import torch

        waveform = torch.zeros(1, 100)
        waveform[:, 20:80] = 0.5

        summary = cli_v2.summarize_waveform_activity(waveform, 100)

        self.assertEqual(100, summary.sample_count)
        self.assertAlmostEqual(1.0, summary.duration_seconds)
        self.assertAlmostEqual(0.5, summary.peak_amplitude)
        self.assertAlmostEqual(0.005, summary.activity_threshold)
        self.assertAlmostEqual(0.2, summary.active_start_seconds)
        self.assertAlmostEqual(0.8, summary.active_end_seconds)
        self.assertEqual(
            "0.000100",
            cli_v2._format_activity_debug_value(0.0001),
        )

    def test_splits_course_script_before_synthesis(self) -> None:
        """Create readable synthesis units without estimating audio time."""
        text = (
            "各位同学大家好。课程门户首页副屏组件-课程概述，"
            "课程简介新增封面图比例、自定义封面上传、封面与内容区布局、"
            "每行教师数量等配置项，封面图展示方式新增\"拉伸\"模式\n"
            "分析云南四川两地的非遗舞蹈文化，面临发展机遇、现实问题和创新路径。"
            "课程门户首页主屏组件-课程体系支持可视化配置、"
            "3D知识点布局及球体动效"
        )
        self.assertTrue(hasattr(cli_v2, "split_text_for_synthesis"))

        units = cli_v2.split_text_for_synthesis(
            text,
            max_char_len=40,
        )

        self.assertEqual(
            [
                "各位同学大家好。",
                "课程门户首页副屏组件-课程概述，",
                "课程简介新增封面图比例、自定义封面上传、封面与内容区布局、每行教师数量等配置项，",
                "封面图展示方式新增\"拉伸\"模式",
                "分析云南四川两地的非遗舞蹈文化，",
                "面临发展机遇、现实问题和创新路径。",
                "课程门户首页主屏组件-课程体系支持可视化配置、3D知识点布局及球体动效",
            ],
            [unit.subtitle_text for unit in units],
        )

    def test_preserves_connect_markup_inside_a_synthesis_unit(self) -> None:
        """Keep markup atomic while producing distinct synthesis/display text."""
        self.assertTrue(hasattr(cli_v2, "split_text_for_synthesis"))
        text = "分析非遗\x01[connect:舞蹈\x01]文化，面临机遇。"

        units = cli_v2.split_text_for_synthesis(
            text,
            max_char_len=40,
            markup_version="26071300",
        )

        self.assertEqual(
            ["分析非遗舞蹈文化，", "面临机遇。"],
            [unit.subtitle_text for unit in units],
        )
        self.assertEqual(
            ["分析非遗舞蹈文化，", "面临机遇。"],
            [unit.synthesis_text for unit in units],
        )

    def test_groups_continuous_units_into_one_generation_request(self) -> None:
        """Keep subtitle units while merging a bounded group for one TTS request."""
        units = cli_v2.split_text_for_synthesis(
            "课程门户首页，十一个\x01[connect:登录\x01]接口，改为免登录接口。",
            max_char_len=40,
            markup_version="26071300",
        )

        groups = cli_v2.build_coherent_synthesis_groups(
            units,
            max_synthesis_chars=120,
        )

        self.assertEqual(1, len(groups))
        self.assertEqual(
            "课程门户首页，十一个登录接口，改为免登录接口。",
            groups[0].segment.synthesis_text,
        )
        self.assertEqual(
            ["课程门户首页，", "十一个登录接口，", "改为免登录接口。"],
            [unit.subtitle_text for unit in groups[0].subtitle_units],
        )
        self.assertEqual(1, len(groups[0].segment.connect_spans))
        self.assertEqual(
            len("课程门户首页，十一个"),
            groups[0].segment.connect_spans[0].start_char,
        )

    def test_groups_use_token_limit_for_synthesis_not_subtitle_length(self) -> None:
        """Split generation groups by tokenizer tokens while keeping subtitles intact."""
        units = cli_v2.split_text_for_synthesis(
            "第一句。第二句。第三句。",
            max_char_len=40,
        )

        class CharacterTokenizer:
            """Use one token per character to make the boundary deterministic."""

            def tokenize(self, text):
                """Return one synthetic token for each character."""
                return list(text)

        groups = cli_v2.build_coherent_synthesis_groups(
            units,
            tokenizer=CharacterTokenizer(),
            max_tokens=8,
        )

        self.assertEqual(
            ["第一句。第二句。", "第三句。"],
            [group.segment.synthesis_text for group in groups],
        )

    def test_rejects_string_tokenizer_output(self) -> None:
        """Reject a tokenizer string instead of counting its characters."""
        class StringTokenizer:
            """Return one malformed string from tokenization."""

            def tokenize(self, _text):
                """Return a string that violates the token sequence contract."""
                return "token"

        units = cli_v2.split_text_for_synthesis("第一句。", max_char_len=40)

        with self.assertRaisesRegex(
            TypeError,
            r"^Tokenizer must return a sequence of token strings\.$",
        ):
            cli_v2.build_coherent_synthesis_groups(
                units,
                tokenizer=StringTokenizer(),
                max_tokens=120,
            )

    def test_rejects_dictionary_tokenizer_output(self) -> None:
        """Reject a tokenizer mapping instead of counting its keys."""
        class DictionaryTokenizer:
            """Return one malformed dictionary from tokenization."""

            def tokenize(self, _text):
                """Return a mapping that violates the token sequence contract."""
                return {"token": "value"}

        units = cli_v2.split_text_for_synthesis("第一句。", max_char_len=40)

        with self.assertRaisesRegex(
            TypeError,
            r"^Tokenizer must return a sequence of token strings\.$",
        ):
            cli_v2.build_coherent_synthesis_groups(
                units,
                tokenizer=DictionaryTokenizer(),
                max_tokens=120,
            )

    def test_rejects_non_string_tokenizer_item(self) -> None:
        """Reject a tokenizer sequence containing a non-string token."""
        class IntegerItemTokenizer:
            """Return one malformed integer token from tokenization."""

            def tokenize(self, _text):
                """Return a sequence that violates the token item contract."""
                return [1]

        units = cli_v2.split_text_for_synthesis("第一句。", max_char_len=40)

        with self.assertRaisesRegex(
            TypeError,
            r"^Tokenizer must return a sequence of token strings\.$",
        ):
            cli_v2.build_coherent_synthesis_groups(
                units,
                tokenizer=IntegerItemTokenizer(),
                max_tokens=120,
            )


    def test_whisperx_boundaries_preserve_raw_leading_time(self) -> None:
        """Preserve the acoustic leading interval reported by WhisperX."""
        groups = cli_v2.build_coherent_synthesis_groups(
            cli_v2.split_text_for_synthesis("第一句。第二句。", 40),
            max_synthesis_chars=120,
        )

        class OffsetFakeAligner(cli_v2.WhisperXAligner):
            """Return character timestamps with a measurable leading interval."""

            def align(self, *_args):
                """Return deterministic character timestamps from 0.3s to 1.7s."""
                return (
                    AlignedCharacter("第", 0.3, 0.5),
                    AlignedCharacter("一", 0.5, 0.7),
                    AlignedCharacter("句", 0.7, 0.9),
                    AlignedCharacter("第", 1.1, 1.3),
                    AlignedCharacter("二", 1.3, 1.5),
                    AlignedCharacter("句", 1.5, 1.7),
                )

        captured = StringIO()
        with redirect_stdout(captured):
            subtitles = cli_v2.build_coherent_group_subtitles(
                groups,
                [{"start": 0.0, "end": 1.7}],
                current_time=0.0,
                generated_duration=1.7,
                audio_path="generated.wav",
                alignment_resolver=OffsetFakeAligner(".", "zh", "cpu", "."),
            )

        self.assertEqual(
            [
                {"start": 0.3, "end": 0.9, "text": "第一句。"},
                {"start": 1.1, "end": 1.7, "text": "第二句。"},
            ],
            subtitles,
        )
        diagnostic_output = captured.getvalue()
        self.assertIn("[timing-debug] coherent_group=1", diagnostic_output)
        self.assertIn("model_start=0.000 model_end=1.700", diagnostic_output)
        self.assertIn("raw_first_start=0.300", diagnostic_output)
        self.assertIn("leading_interval=0.300", diagnostic_output)
        self.assertNotIn("normalization_applied", diagnostic_output)

    def test_uses_whisperx_boundaries_for_a_continuous_group(self) -> None:
        """Prefer external alignment timestamps over pronunciation-weight fallback."""
        groups = cli_v2.build_coherent_synthesis_groups(
            cli_v2.split_text_for_synthesis("第一句。第二句。", 40),
            max_synthesis_chars=120,
        )

        class FakeAligner(cli_v2.WhisperXAligner):
            """Return known character boundaries without starting WhisperX."""

            def align(self, *_args):
                """Return four aligned Chinese character timestamps."""
                return (
                    AlignedCharacter("第", 0.0, 0.2),
                    AlignedCharacter("一", 0.2, 0.4),
                    AlignedCharacter("句", 0.4, 0.6),
                    AlignedCharacter("第", 0.8, 1.0),
                    AlignedCharacter("二", 1.0, 1.2),
                    AlignedCharacter("句", 1.2, 1.4),
                )

        subtitles = cli_v2.build_coherent_group_subtitles(
            groups,
            [{"start": 0.0, "end": 1.5}],
            current_time=0.0,
            generated_duration=1.5,
            audio_path="generated.wav",
            alignment_resolver=FakeAligner(".", "zh", "cpu", "."),
        )

        self.assertEqual(
            [
                {"start": 0.0, "end": 0.6, "text": "第一句。"},
                {"start": 0.8, "end": 1.4, "text": "第二句。"},
            ],
            subtitles,
        )

    def test_generates_a_continuous_group_in_one_inference(self) -> None:
        """Generate adjacent readable subtitles through one continuous TTS group."""
        inference_calls = []

        class FakeWaveform:
            """Provide the minimal waveform shape used by the orchestrator."""

            def __init__(self, frames):
                """Store a deterministic frame count."""
                self.shape = (1, frames)

        class FakeTTS:
            """Record the forced segments passed to one inference."""

            def infer(self, **kwargs):
                """Return timestamps for forced segments in one generated WAV."""
                inference_calls.append(kwargs)
                forced_segments = kwargs.get("presegmented_segments")
                if forced_segments:
                    generated_frames[kwargs["output_path"]] = 22050 * 3
                    return None, [
                        {
                            "start": 0.0,
                            "end": 3.0,
                            "text": forced_segments[0].synthesis_text,
                        },
                    ]
                generated_frames[kwargs["output_path"]] = 22050
                return None

        generated_frames = {}
        torch_stub = types.ModuleType("torch")

        def concatenate_waveforms(waveforms, dim):
            """Combine fake waveform frame counts along the audio dimension."""
            del dim
            return FakeWaveform(
                sum(waveform.shape[-1] for waveform in waveforms)
            )

        def load_waveform(path):
            """Load a registered fake waveform at 22050 Hz."""
            return FakeWaveform(generated_frames[path]), 22050

        def save_waveform(*_args, **_kwargs):
            """Accept fake audio publication without filesystem output."""

        torch_stub.cat = concatenate_waveforms
        torchaudio_stub = types.ModuleType("torchaudio")
        torchaudio_stub.load = load_waveform
        torchaudio_stub.save = save_waveform

        captured = StringIO()
        with patch.dict(
            sys.modules,
            {"torch": torch_stub, "torchaudio": torchaudio_stub},
        ), patch.object(cli_v2, "change_audio_speed", return_value=None), redirect_stdout(
            captured
        ):
            timestamps = cli_v2.concatenate_audio_actions(
                actions=[("text", "第一句。第二句。")],
                tts=FakeTTS(),
                voice="voice.wav",
                emo=None,
                alpha=1.0,
                emo_text=False,
                max_tokens=120,
                speed=1.0,
                output_path="output.wav",
                need_timestamps=True,
                leading_silence=0.0,
                trailing_silence=0.0,
            )

        self.assertEqual(1, len(inference_calls))
        self.assertEqual(
            ["第一句。第二句。"],
            [
                segment.synthesis_text
                for segment in inference_calls[0]["presegmented_segments"]
            ],
        )
        self.assertIsNone(inference_calls[0]["connect_selector"])
        self.assertEqual(
            [
                {"start": 0.0, "end": 1.5, "text": "第一句。"},
                {"start": 1.5, "end": 3.0, "text": "第二句。"},
            ],
            timestamps,
        )
        diagnostic_output = captured.getvalue()
        self.assertIn("[timing-debug] output_before_padding", diagnostic_output)
        self.assertIn("leading_silence=0.000 trailing_silence=0.000", diagnostic_output)
        self.assertIn("[timing-debug] output_after_padding", diagnostic_output)
        self.assertIn("leading_silence=0.000 trailing_silence=0.000", diagnostic_output)

    def test_passes_connect_constraints_and_selector_to_model(self) -> None:
        """Create a selector only for text that contains connect markup."""
        inference_calls = []

        class FakeWaveform:
            """Provide a fixed one-second waveform shape."""

            shape = (1, 22050)

        class FakeTTS:
            """Record structured segments without running acoustic inference."""

            def infer(self, **kwargs):
                """Register a fake WAV and one model timestamp."""
                inference_calls.append(kwargs)
                generated_frames[kwargs["output_path"]] = 22050
                return None, [{"start": 0.0, "end": 1.0, "text": "课程门户首页副屏组件，"}]

        generated_frames = {}
        torch_stub = types.ModuleType("torch")

        def concatenate_waveforms(waveforms, dim):
            """Preserve both actions on the simulated output timeline."""
            self.assertEqual(dim, -1)
            result = FakeWaveform()
            result.shape = (1, sum(waveform.shape[-1] for waveform in waveforms))
            return result

        torch_stub.cat = concatenate_waveforms
        torchaudio_stub = types.ModuleType("torchaudio")
        saved = {}
        torchaudio_stub.load = lambda path: (saved.get(path, FakeWaveform()), 22050)
        torchaudio_stub.save = lambda path, waveform, rate: saved.update({path: waveform})

        with tempfile.TemporaryDirectory() as temp_dir:
            debug_root = Path(temp_dir) / "output_connect_debug"
            debug_root.mkdir()
            with patch.dict(
                sys.modules,
                {"torch": torch_stub, "torchaudio": torchaudio_stub},
            ), patch.object(cli_v2, "change_audio_speed", return_value=None):
                cli_v2.concatenate_audio_actions(
                    actions=[
                        ("text", "\x01[connect:课程门户首页\x01]副屏组件，"),
                        ("text", "\x01[connect:课程资源\x01]列表。"),
                    ],
                    tts=FakeTTS(),
                    voice="voice.wav",
                    emo=None,
                    alpha=1.0,
                    emo_text=False,
                    max_tokens=120,
                    speed=0.8,
                    output_path=str(Path(temp_dir) / "output.wav"),
                    need_timestamps=True,
                    markup_version="26071300",
                    leading_silence=0.0,
                    trailing_silence=0.0,
                    connect_aligner_revision="custom-revision",
                    connect_debug_dir=str(debug_root),
                )

        segment = inference_calls[0]["presegmented_segments"][0]
        self.assertEqual("课程门户首页", segment.connect_spans[0].text)
        self.assertEqual(3, inference_calls[0]["connect_selector"].options.candidate_count)
        self.assertEqual(
            "custom-revision",
            inference_calls[0]["connect_selector"].aligner.model_revision,
        )
        self.assertIsNone(
            inference_calls[0]["connect_selector"].options.max_gap_ms
        )
        self.assertEqual(0.8, inference_calls[0]["connect_speech_speed"])
        self.assertEqual(
            f"{debug_root}_run_001/action_001",
            inference_calls[0]["connect_debug_dir"],
        )
        self.assertEqual(
            f"{debug_root}_run_001/action_002",
            inference_calls[1]["connect_debug_dir"],
        )

    def test_no_connect_ignores_debug_path_collision(self) -> None:
        """Skip debug path preparation when no action contains connect markup."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "output.wav"
            debug_collision = Path(temp_dir) / "output_connect_debug"
            debug_collision.write_text("not a directory", encoding="utf-8")
            plans = cli_v2.build_synthesis_action_plans(
                actions=[("text", "普通文本。")],
                tokenizer=None,
                max_char_len=80,
                markup_version=None,
                max_tokens=120,
            )

            prepared = cli_v2.prepare_connect_debug_dir(
                uses_connect=any(plan.has_connect for plan in plans),
                output_path=str(output_path),
                configured_path=None,
                protected_paths=[str(output_path)],
            )

            self.assertIsNone(prepared)
            self.assertTrue(debug_collision.is_file())

    def test_regeneration_rejects_connect_debug_root_output_collision(self) -> None:
        """Reject a protected regeneration debug root before deriving its child."""
        inference_calls = []

        class FakeTTS:
            """Expose accidental inference after debug root validation."""

            def __init__(self, **_kwargs):
                """Accept the production model constructor arguments."""

            def infer(self, **kwargs):
                """Record and materialize an unsafe debug child if reached."""
                inference_calls.append(kwargs)
                Path(kwargs["connect_debug_dir"]).mkdir(parents=True)
                raise RuntimeError("Inference should not run.")

        def invoke_segment_generator(**kwargs):
            """Drive the real regeneration segment callback once."""
            kwargs["segment_generator"](
                kwargs["requests"][0],
                str(Path(temp_dir) / "replacement.wav"),
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            source_audio = temp_path / "source.mp3"
            source_subtitle = temp_path / "source.srt"
            voice = temp_path / "voice.wav"
            output_path = temp_path / "output.mp3"
            output_srt = temp_path / "output.srt"
            source_audio.write_bytes(b"audio")
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n测试。\n", encoding="utf-8"
            )
            voice.write_bytes(b"voice")
            config_path = temp_path / "runtime.yaml"
            config_path.write_text(RUNTIME_CONFIG, encoding="utf-8")
            infer_module = types.ModuleType("indextts.infer_v2_5")
            infer_module.IndexTTS2 = FakeTTS
            captured = StringIO()
            captured_errors = StringIO()

            with patch.dict(sys.modules, {"indextts.infer_v2_5": infer_module}), patch.object(
                cli_v2,
                "regenerate_audio_segments",
                side_effect=invoke_segment_generator,
            ), patch.object(cli_v2, "WhisperXAligner", return_value=object()), redirect_stdout(
                captured
            ), redirect_stderr(
                captured_errors
            ), self.assertRaises(SystemExit) as raised:
                cli_v2.main(
                    [
                        "--runtime_config",
                        str(config_path),
                        "--source_audio",
                        str(source_audio),
                        "--source_subtitle",
                        str(source_subtitle),
                        "--regenerate_segments",
                        '[["00:00:00.000","00:00:01.000","\\u0001[connect:测试\\u0001]。",1.0]]',
                        "--output",
                        str(output_path),
                        "--srt",
                        str(output_srt),
                        "--voice",
                        str(voice),
                        "--markup_version",
                        "26071300",
                        "--connect_debug_dir",
                        str(output_path),
                    ]
                )

            self.assertEqual(1, raised.exception.code)
            self.assertIn("collides with a protected path", captured.getvalue())
            self.assertEqual([], inference_calls)
            self.assertFalse(output_path.exists())

    def test_regeneration_passes_connect_aligner_revision_to_replacement(self) -> None:
        """Forward the CLI revision through the regeneration segment callback."""
        concatenate_calls = []

        class FakeTTS:
            """Avoid production model initialization during CLI orchestration."""

            def __init__(self, **_kwargs):
                """Accept the production model constructor arguments."""

        def capture_concatenate(**kwargs):
            """Capture the replacement synthesis boundary arguments."""
            concatenate_calls.append(kwargs)

        def invoke_segment_generator(**kwargs):
            """Drive the real replacement callback and return a complete result."""
            kwargs["segment_generator"](
                kwargs["requests"][0],
                str(Path(temp_dir) / "replacement.wav"),
            )
            return RegenerationResult(
                output_audio=kwargs["options"].output_audio,
                output_srt=kwargs["options"].output_srt,
                output_json=kwargs["options"].output_json,
                total_seconds=1.0,
                subtitle_count=1,
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            source_audio = temp_path / "source.mp3"
            source_subtitle = temp_path / "source.srt"
            voice = temp_path / "voice.wav"
            output_path = temp_path / "output.mp3"
            output_srt = temp_path / "output.srt"
            source_audio.write_bytes(b"audio")
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n测试。\n", encoding="utf-8"
            )
            voice.write_bytes(b"voice")
            config_path = temp_path / "runtime.yaml"
            config_path.write_text(RUNTIME_CONFIG, encoding="utf-8")
            infer_module = types.ModuleType("indextts.infer_v2_5")
            infer_module.IndexTTS2 = FakeTTS

            with patch.dict(sys.modules, {"indextts.infer_v2_5": infer_module}), patch.object(
                cli_v2,
                "concatenate_audio_actions",
                side_effect=capture_concatenate,
            ), patch.object(
                cli_v2,
                "regenerate_audio_segments",
                side_effect=invoke_segment_generator,
            ), patch.object(
                cli_v2,
                "WhisperXAligner",
                return_value=object(),
            ), redirect_stdout(StringIO()):
                cli_v2.main(
                    [
                        "--runtime_config",
                        str(config_path),
                        "--source_audio",
                        str(source_audio),
                        "--source_subtitle",
                        str(source_subtitle),
                        "--regenerate_segments",
                        '[["00:00:00.000","00:00:01.000","\\u0001[connect:测试\\u0001]。",1.0]]',
                        "--output",
                        str(output_path),
                        "--srt",
                        str(output_srt),
                        "--voice",
                        str(voice),
                        "--markup_version",
                        "26071300",
                        "--connect_aligner_revision",
                        "custom-revision",
                    ]
                )

        self.assertEqual(1, len(concatenate_calls))
        self.assertEqual(
            "custom-revision",
            concatenate_calls[0].get("connect_aligner_revision"),
        )

    def test_resolves_default_connect_debug_directory(self) -> None:
        """Derive a persistent sibling directory from the official output."""
        self.assertEqual(
            "/tmp/output_connect_debug",
            cli_v2.resolve_connect_debug_dir("/tmp/output.mp3", None),
        )

    def test_prepares_new_connect_debug_directory_for_retry(self) -> None:
        """Avoid reusing a partial debug tree left by an earlier execution."""
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "output_connect_debug"
            base.mkdir()
            allocated = cli_v2.prepare_connect_debug_dir(
                uses_connect=True,
                output_path=str(Path(temp_dir) / "output.wav"),
                configured_path=str(base),
                protected_paths=[str(Path(temp_dir) / "output.wav")],
            )
            self.assertEqual(
                str(Path(temp_dir) / "output_connect_debug_run_001"),
                allocated,
            )
            self.assertFalse(Path(allocated).exists())

    def test_rejects_connect_debug_output_collision(self) -> None:
        """Protect official outputs from debug directory publication."""
        with self.assertRaisesRegex(ValueError, "collides"):
            cli_v2.validate_connect_debug_path(
                "/tmp/output.mp3",
                ["/tmp/output.mp3"],
            )

    def test_rejects_connect_debug_file(self) -> None:
        """Require a directory when an explicit debug path already exists."""
        with tempfile.NamedTemporaryFile() as existing_file:
            with self.assertRaisesRegex(ValueError, "not a directory"):
                cli_v2.validate_connect_debug_path(
                    existing_file.name,
                    [],
                )

    def test_connect_defaults_to_conservative_processing(self) -> None:
        """Construct conservative processing for marked text by default."""
        selector = cli_v2.build_connect_selector(
            has_connect=True,
            connect_candidates=3,
            connect_max_gap_ms=None,
            connect_aligner_model="fa-zh",
            connect_aligner_device="cpu",
            connect_aligner_revision="custom-revision",
            connect_processing="conservative",
            connect_max_shorten_ms=120.0,
        )

        self.assertIsNotNone(selector)
        self.assertEqual("custom-revision", selector.aligner.model_revision)
        self.assertTrue(selector.processing_options.enabled)
        self.assertEqual(120.0, selector.processing_options.maximum_shorten_ms)

    def test_connect_processing_off_preserves_candidate_only_path(self) -> None:
        """Disable waveform editing while retaining candidate selection."""
        selector = cli_v2.build_connect_selector(
            has_connect=True,
            connect_candidates=3,
            connect_max_gap_ms=None,
            connect_aligner_model="fa-zh",
            connect_aligner_device="cpu",
            connect_aligner_revision="v2.0.4",
            connect_processing="off",
            connect_max_shorten_ms=120.0,
        )

        self.assertIsNotNone(selector)
        self.assertIsNone(selector.processing_options)

    def test_no_connect_does_not_construct_runtime_selector(self) -> None:
        """Keep ordinary synthesis independent from alignment and processing."""
        selector = cli_v2.build_connect_selector(
            has_connect=False,
            connect_candidates=3,
            connect_max_gap_ms=None,
            connect_aligner_model="fa-zh",
            connect_aligner_device="cpu",
            connect_aligner_revision="v2.0.4",
            connect_processing="conservative",
            connect_max_shorten_ms=120.0,
        )

        self.assertIsNone(selector)



    def test_splits_single_oversized_unit_exceeding_token_limit(self) -> None:
        """Split a single oversized subtitle unit when it exceeds the token limit."""
        units = cli_v2.split_text_for_synthesis(
            "这是特别特别长的一句话，中间包含逗号，但是没有句号。",
            max_char_len=100,
        )

        class CharacterTokenizer:
            def tokenize(self, text):
                return list(text)

        groups = cli_v2.build_coherent_synthesis_groups(
            units,
            tokenizer=CharacterTokenizer(),
            max_tokens=15,
        )

        self.assertGreater(len(groups), 1)
        for group in groups:
            self.assertLessEqual(len(group.segment.synthesis_text), 15)


if __name__ == "__main__":
    unittest.main()
