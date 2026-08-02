"""Tests for normal synthesis subtitle timestamps."""

import sys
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
                forced_segments = kwargs.get("presegmented_texts")
                if forced_segments:
                    generated_frames[kwargs["output_path"]] = 22050 * 3.2
                    return None, [
                        {"start": 0.0, "end": 1.0, "text": forced_segments[0]},
                        {"start": 1.2, "end": 3.2, "text": forced_segments[1]},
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
                boundary_silence=0.0,
            )

        self.assertEqual(1, len(inference_calls))
        self.assertEqual(
            ["第一句。", "第二句。"],
            inference_calls[0]["presegmented_texts"],
        )
        self.assertEqual(
            [
                {"start": 0.0, "end": 1.0, "text": "第一句。"},
                {"start": 1.2, "end": 3.2, "text": "第二句。"},
            ],
            timestamps,
        )


if __name__ == "__main__":
    unittest.main()
