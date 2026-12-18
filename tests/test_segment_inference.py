"""Validate candidate generation, selection, and exact frame timing."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import torch

from connect_markup import split_forced_segments
from indextts.segment_inference import group_bounds, synthesize_groups


class SegmentTests(unittest.TestCase):
    """Exercise the grouped inference boundary with actual tensors."""

    def test_bounds(self):
        """Use exclusive end and account for exactly one gap."""
        self.assertEqual(group_bounds(0, 19845, 4410), (0, 19845, 24255))
        self.assertEqual(group_bounds(24255, 11025, 0), (24255, 35280, 35280))
        for values in ((-1, 2, 0), (0, 0, 1), (0, 2, -1)):
            with self.assertRaises(ValueError):
                group_bounds(*values)

    def test_selected_frames_and_unmarked_group(self):
        """Only marked groups use the selector or consume additional candidates."""
        for count in (1, 3, 5):
            groups = [
                split_forced_segments(text, 80)[0]
                for text in ("[connect:今天学习]", "下一课")
            ]
            selector = Mock()
            selector.options.candidate_count = count
            selector.select.return_value = SimpleNamespace(
                waveform=torch.full((1, 19845), 25.0 / 32767)
            )
            generate = Mock(
                side_effect=[torch.zeros(1, 22050) for _ in range(count)]
                + [torch.ones(1, 11025)]
            )
            wav, stamps = synthesize_groups(groups, generate, selector, 1.2, "debug")
            self.assertEqual(generate.call_count, count + 1)
            selector.select.assert_called_once()
            args = selector.select.call_args.kwargs
            self.assertEqual(len(args["candidate_waveforms"]), count)
            self.assertEqual(args["speech_speed"], 1.2)
            self.assertEqual(wav.shape, (1, 35280))
            self.assertEqual(float(wav[0, 0]), 25.0)
            self.assertEqual(float(wav[0, -1]), 1.0)
            self.assertTrue(torch.all(wav[0, 19845:24255] == 0))
            self.assertEqual(
                [(s["start"], s["end"]) for s in stamps], [(0, 0.9), (1.1, 1.6)]
            )

    def test_quiet_pcm_has_consistent_metrics_and_wav_levels(self):
        """Score a one-count PCM signal as quiet and preserve volume on publication."""
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torchaudio
        from connect_candidate_pipeline import ConnectCandidateSelector
        from connect_candidate_selector import (
            CharacterTimestamp,
            ConnectSelectionOptions,
        )
        from indextts.utils.common import save_pcm_wav

        aligner = Mock()
        aligner.align.return_value = (
            CharacterTimestamp("课", 0, 40),
            CharacterTimestamp("程", 40, 80),
        )
        selector = ConnectCandidateSelector(aligner, ConnectSelectionOptions())
        groups = split_forced_segments("[connect:课程]", 80)
        quiet = torch.ones(1, 2205)
        audible = torch.full_like(quiet, 1500.0)
        generate = Mock(side_effect=[quiet, audible, audible])
        with TemporaryDirectory() as directory:
            waveform, _ = synthesize_groups(groups, generate, selector, 1, directory)
            segment = Path(directory) / "segment_001"
            report = json.loads((segment / "selection.json").read_text())
            first = report["candidates"][0]
            self.assertAlmostEqual(first["peakAbs"], 1 / 32767)
            self.assertAlmostEqual(first["rms"], 1 / 32767)
            self.assertIn("waveform is silent", first["reasons"])
            self.assertFalse(first["accepted"])
            self.assertEqual(report["selectedCandidateIndex"], 2)
            torch.testing.assert_close(waveform, audible)
            output = str(Path(directory) / "selected.wav")
            save_pcm_wav(output, waveform, 22050)
            final, _ = torchaudio.load(output)
            torch.testing.assert_close(final, audible / 32767, atol=1 / 32767, rtol=0)
            for index, expected in ((0, quiet / 32767), (1, final)):
                debug = str(segment / report["candidates"][index]["audioFile"])
                loaded, _ = torchaudio.load(debug)
                torch.testing.assert_close(loaded, expected, atol=1 / 32767, rtol=0)

    def test_invalid_candidate_scales(self):
        """Reject invalid PCM before scoring and invalid normalized selections."""
        groups = split_forced_segments("[connect:课程]", 80)
        selector = Mock()
        selector.options.candidate_count = 1
        for invalid in (32768.0, -32768.0, float("inf")):
            with self.subTest(pcm=invalid), self.assertRaises(ValueError):
                generate = Mock(return_value=torch.full((1, 4), invalid))
                synthesize_groups(groups, generate, selector, 1, "debug")
        selector.select.assert_not_called()
        for invalid in (1.01, -1.01, float("nan")):
            selector.select.return_value.waveform = torch.full((1, 4), invalid)
            with self.subTest(normalized=invalid), self.assertRaises(ValueError):
                generate = Mock(return_value=torch.ones(1, 4))
                synthesize_groups(groups, generate, selector, 1, "debug")

    def test_no_silent_candidate_substitution(self):
        """Propagate selection failure and reject invalid tensors."""
        groups = split_forced_segments("[connect:今天学习]", 80)
        with self.assertRaises(ValueError):
            synthesize_groups(groups, Mock(), None, 1, None)
        selector = Mock()
        selector.options.candidate_count = 1
        selector.select.side_effect = RuntimeError("invalid candidates")
        with self.assertRaisesRegex(RuntimeError, "invalid candidates"):
            synthesize_groups(
                groups, Mock(return_value=torch.ones(1, 32)), selector, 1, "debug"
            )
        for invalid in (
            torch.zeros(1, 0),
            torch.zeros(2, 10),
            torch.tensor([[float("nan")]]),
        ):
            with self.assertRaises(ValueError):
                synthesize_groups(
                    split_forced_segments("普通", 80),
                    Mock(return_value=invalid),
                    None,
                    1,
                    None,
                )


class CandidateTests(unittest.TestCase):
    """Check the actual acoustic parameter bindings without loading checkpoints."""

    def setUp(self):
        """Use CPU tensors and recording doubles for the acoustic networks."""
        from indextts.infer_v2_5 import IndexTTS2, SpeakerPrompt
        from connect_markup import ForcedSegment

        self.engine = IndexTTS2.__new__(IndexTTS2)
        self.engine.device = torch.device("cpu")
        self.engine.dtype = torch.float32
        self.engine.language = torch.tensor([1])
        self.engine.cfg = SimpleNamespace(gpt=SimpleNamespace(stop_mel_token=99))
        self.engine.gpt = Mock()
        self.engine.gpt.inference_speech.return_value = (
            torch.tensor([[5, 6, 99]]),
            None,
        )
        self.engine.codec = Mock()
        self.engine.codec.decode.return_value = torch.ones(1, 4, 8)
        self.regulator = Mock(return_value=(torch.ones(1, 6, 8),))
        self.cfm = Mock()
        self.cfm.inference.return_value = torch.ones(1, 80, 9)
        self.engine.s2mel = SimpleNamespace(
            models={"cfm": self.cfm, "length_regulator": self.regulator}
        )
        self.engine.vocoder = Mock(return_value=torch.ones(1, 1, 1024))
        self.prompt = SpeakerPrompt(
            torch.ones(1, 2, 1024),
            torch.ones(1, 192),
            torch.ones(1, 3, 8),
            torch.zeros(1, 80, 3),
        )
        self.group = ForcedSegment("课程", "课程", (), token_ids=(12, 13))

    def generate(self):
        """Run one candidate using only the supplied group and reference."""
        return self.engine._candidate(
            self.group,
            prompt=self.prompt,
            emotion=self.prompt.embedding,
            mix=torch.ones(1, 8),
        )

    def test_candidate_arguments_match_cfm_signature(self):
        """Distinguish GPT sampling temperature, CFM noise scale and CFG guidance."""
        from inspect import signature
        from indextts.s2mel.modules.flow_matching import BASECFM

        self.assertEqual(self.generate().shape, (1, 1024))
        call = self.cfm.inference.call_args
        bound = signature(BASECFM.inference).bind(self.cfm, *call.args, **call.kwargs)
        bound.apply_defaults()
        args = bound.arguments
        self.assertEqual(args["n_timesteps"], 25)
        self.assertEqual(args["temperature"], 1.0)
        self.assertEqual(args["inference_cfg_rate"], 0.7)
        self.assertIs(args["prompt"], self.prompt.mel)
        self.assertIs(args["style"], self.prompt.style)
        self.assertEqual(args["x_lens"].tolist(), [9])
        self.assertEqual(
            self.engine.gpt.inference_speech.call_args.kwargs["temperature"], 0.8
        )
        self.assertEqual(self.engine.codec.decode.call_args.args[0].tolist(), [[5, 6]])
        self.assertEqual(self.regulator.call_args.kwargs["ylens"].tolist(), [6])
        self.assertEqual(self.engine.vocoder.call_args.args[0].shape, (1, 80, 6))

    def test_unterminated_candidate_is_rejected_before_decoding(self):
        """A truncated candidate must never be published or passed to the codec."""
        self.engine.gpt.inference_speech.return_value = (torch.tensor([[5, 6]]), None)
        with self.assertRaisesRegex(RuntimeError, "结束标记"):
            self.generate()
        self.engine.codec.decode.assert_not_called()
        self.cfm.inference.assert_not_called()
