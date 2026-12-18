"""Exercise the actual text and audio boundaries from the release recordings."""

import unittest
from unittest.mock import patch

import torch

import cli_v2 as cli
from connect_markup import ConnectSpan, ForcedSegment
from indextts import infer_v2_5
from indextts.utils import common
from indextts.utils.front import TextNormalizer
from indextts.utils.tokenizer import ModelTokenizer


class ReleaseRegressions(unittest.TestCase):
    """Keep the Linux normalizer, subtitle packing and audio output in sync."""

    @classmethod
    def setUpClass(cls):
        """Load offline text processing without a GPU checkpoint."""
        cls.encoder = ModelTokenizer.__new__(ModelTokenizer)
        cls.encoder.lang = "zh"
        cls.encoder.capacity = 600
        cls.encoder.text_process = TextNormalizer()
        cls.encoder.text_process.load()

    def test_no_keeps_its_negative_meaning(self):
        """Do not allow WeText to expand a sentence-final negative as a number."""
        normalizer = self.encoder.text_process.en_normalizer
        with patch.object(normalizer, "normalize", wraps=normalizer.normalize) as tn:
            self.assertEqual(self.encoder.normalize_segment("No."), "no.")
            self.assertEqual(tn.call_args.args[0], "no.")
        self.assertIn("number", self.encoder.normalize_segment("No. 3"))
        self.assertEqual(self.encoder.normalize_segment("Nobody."), "nobody.")

    def test_bullets_only_affect_speech(self):
        """List markers stay visible without feeding symbols to the model."""
        text = 'Typical signposts include:●"Today" ●"The point"'
        self.assertEqual(
            self.encoder.normalize_segment(text),
            self.encoder.normalize_segment(text.replace("●", " ")),
        )
        self.assertEqual(cli.clean_text_for_subtitles(text), text)

    def test_language_switch_preserves_english_year(self):
        """English clauses share an English transcript even in a Chinese task."""
        source = "2024年有40名学生。In 2025, we have fifty students."
        with patch.object(self.encoder, "encode_segment", return_value=(2, 3)):
            groups = cli.build_coherent_synthesis_groups(
                cli.split_text_for_synthesis(source, 40), tokenizer=self.encoder
            )
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups[1].subtitle_units), 2)
        self.assertIn(
            "twenty twenty five",
            self.encoder.normalize_segment(groups[1].segment.model_text),
        )
        self.assertEqual(
            [u.subtitle_text for g in groups for u in g.subtitle_units],
            ["2024年有40名学生。", "In 2025,", "we have fifty students."],
        )

    def test_numbered_item_starts_its_own_group(self):
        """Keep a section number out of the preceding sentence's last CTC frame."""
        with patch.object(self.encoder, "encode_segment", return_value=(2, 3)):
            groups = cli.build_coherent_synthesis_groups(
                cli.split_text_for_synthesis("三个方面。1.描述和测量。", 40),
                tokenizer=self.encoder,
            )
        self.assertEqual(
            [g.segment.model_text for g in groups], ["三个方面。", "1.描述和测量。"]
        )

    def test_mixed_boundaries_are_timed_by_the_model(self):
        """Chinese CTC can attach a leading variable or final noun to another cue."""
        with patch.object(self.encoder, "encode_segment", return_value=(2, 3)):
            for left, right in (
                ("第一种：", "f 一撇 x 零，"),
                ("AI 是什么？", "AI 是人工智能。"),
                ("输入 SELECT。", "接着输入 FROM。"),
            ):
                groups = cli.build_coherent_synthesis_groups(
                    cli.split_text_for_synthesis(left + right, 40),
                    tokenizer=self.encoder,
                )
                self.assertEqual([g.segment.model_text for g in groups], [left, right])

    def test_peak_headroom_keeps_wave_shape(self):
        """Protect peaks before clipping while keeping quiet voices unchanged."""
        quiet = torch.tensor([[0.01, -0.3]])
        torch.testing.assert_close(common.reserve_headroom(quiet), quiet)
        loud = torch.tensor([[-1.2, 0.6, 0.1]])
        result = common.reserve_headroom(loud)
        self.assertLessEqual(result.abs().max().item(), 0.631)
        torch.testing.assert_close(result, loud * (0.63 / 1.2))
        with self.assertRaises(ValueError):
            common.reserve_headroom(torch.tensor([[float("inf")]]))

    def test_reference_duration_depends_on_whole_utterance(self):
        """A long task retains its prompt even when one subtitle is short."""
        for text, duration in (
            ("See you.", 2.5),
            ("第3章。", 2.5),
            ("Ten.", 2.5),
            ("上次课结束时，我们留下了一个问题。", 15),
        ):
            self.assertEqual(infer_v2_5.reference_seconds(text), duration)

    def test_variable_reading_does_not_sample_away_numbers(self):
        """Keep normal prose and multiple connect candidates stochastic."""
        for text, sample in (
            ("若当 x 趋近于 x 零时，f x 减 f x 零，", False),
            ("定义一，f 一撇 x 零。", False),
            ("Hello, I am here today.", True),
            ("学习 AI。", False),
            ("零。", False),
            ("One.", False),
            ("今天我们一起学习 AI。", True),
        ):
            group = ForcedSegment(text, text, (), model_text=text)
            self.assertEqual(infer_v2_5.decoding_options(group)["do_sample"], sample)
        connected = ForcedSegment(
            "课堂", "课堂", (ConnectSpan("课堂", 0, 2),), model_text="课堂"
        )
        self.assertTrue(infer_v2_5.decoding_options(connected)["do_sample"])
