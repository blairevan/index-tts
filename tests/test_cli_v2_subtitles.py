"""Tests for normal synthesis subtitle timestamps."""

import sys
import tempfile
import types
import unittest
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

import cli_v2


class PreSynthesisSubtitleTests(unittest.TestCase):
    """Verify semantic subtitle splitting happens before synthesis."""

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

    def test_generates_pre_split_units_in_one_inference(self) -> None:
        """Force readable segments through one context-preserving TTS call."""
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
                    generated_frames[kwargs["output_path"]] = 22050 * 3.2
                    return None, [
                        {
                            "start": 0.0,
                            "end": 1.0,
                            "text": forced_segments[0].synthesis_text,
                        },
                        {
                            "start": 1.2,
                            "end": 3.2,
                            "text": forced_segments[1].synthesis_text,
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

        with patch.dict(
            sys.modules,
            {"torch": torch_stub, "torchaudio": torchaudio_stub},
        ), patch.object(cli_v2, "change_audio_speed", return_value=None):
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
                boundary_silence=0.0,
            )

        self.assertEqual(1, len(inference_calls))
        self.assertEqual(
            ["第一句。", "第二句。"],
            [
                segment.synthesis_text
                for segment in inference_calls[0]["presegmented_segments"]
            ],
        )
        self.assertIsNone(inference_calls[0]["connect_selector"])
        self.assertEqual(
            [
                {"start": 0.0, "end": 1.0, "text": "第一句。"},
                {"start": 1.2, "end": 3.2, "text": "第二句。"},
            ],
            timestamps,
        )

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
        torch_stub.cat = lambda waveforms, dim: waveforms[0]
        torchaudio_stub = types.ModuleType("torchaudio")
        torchaudio_stub.load = lambda path: (FakeWaveform(), 22050)
        torchaudio_stub.save = lambda *_args, **_kwargs: None

        with patch.dict(
            sys.modules,
            {"torch": torch_stub, "torchaudio": torchaudio_stub},
        ), patch.object(cli_v2, "change_audio_speed", return_value=None):
            cli_v2.concatenate_audio_actions(
                actions=[("text", "\x01[connect:课程门户首页\x01]副屏组件，")],
                tts=FakeTTS(),
                voice="voice.wav",
                emo=None,
                alpha=1.0,
                emo_text=False,
                max_tokens=120,
                speed=0.8,
                output_path="output.wav",
                need_timestamps=True,
                markup_version="26071300",
                boundary_silence=0.0,
                connect_debug_dir="/tmp/output_connect_debug",
            )

        segment = inference_calls[0]["presegmented_segments"][0]
        self.assertEqual("课程门户首页", segment.connect_spans[0].text)
        self.assertEqual(3, inference_calls[0]["connect_selector"].options.candidate_count)
        self.assertIsNone(
            inference_calls[0]["connect_selector"].options.max_gap_ms
        )
        self.assertEqual(0.8, inference_calls[0]["connect_speech_speed"])
        self.assertEqual(
            "/tmp/output_connect_debug/action_001",
            inference_calls[0]["connect_debug_dir"],
        )

    def test_resolves_default_connect_debug_directory(self) -> None:
        """Derive a persistent sibling directory from the official output."""
        self.assertEqual(
            "/tmp/output_connect_debug",
            cli_v2.resolve_connect_debug_dir("/tmp/output.mp3", None),
        )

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
            connect_processing="conservative",
            connect_max_shorten_ms=120.0,
        )

        self.assertIsNotNone(selector)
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
            connect_processing="conservative",
            connect_max_shorten_ms=120.0,
        )

        self.assertIsNone(selector)


if __name__ == "__main__":
    unittest.main()
