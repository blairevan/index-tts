"""Check offline language selection and acoustic subtitle cuts."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import cli_v2 as cli
from whisperx_alignment import AlignedCharacter, WhisperXAligner


class BilingualAlignmentTests(unittest.TestCase):
    """Exercise real text preparation with deterministic CTC frames."""

    def make_aligner(self, language, *options):
        """Select the aligner using the shipped runtime settings."""
        cfg = cli.preload_runtime_config(
            ["--runtime_config", "configs/runtime.yaml.sample"]
        )
        with patch.dict(os.environ, {}, clear=True):
            parser = cli.build_argument_parser(cfg)
            args = parser.parse_args(["-v", "voice.wav", "--srt", "out.srt", *options])
        tokenizer = SimpleNamespace(lang=language, normalize_segment=str.lower)
        return cli.build_whisperx_aligner(args, tokenizer, cfg)

    def test_task_language_and_overrides(self):
        """Route English and preserve explicit language and model overrides."""
        for lang in ("zh", "en"):
            aligner = self.make_aligner(lang)
            self.assertEqual(aligner.language, lang)
            self.assertEqual(Path(aligner.model_name).name, lang)
        forced = self.make_aligner("en", "--whisperx_language", "zh")
        self.assertEqual((forced.language, Path(forced.model_name).name), ("zh", "zh"))
        custom = self.make_aligner("en", "--whisperx_model", "/custom/model")
        self.assertEqual((custom.language, custom.model_name), ("en", "/custom/model"))

    def test_english_interword_space_does_not_belong_to_either_word(self):
        """Join cues with one space, allowing untimed spaces between words."""
        aligner = self.make_aligner("en")
        chars = (
            AlignedCharacter("a", 0.1, 0.2),
            AlignedCharacter("b", 0.2, 0.4),
            AlignedCharacter(" ", 0.4, 0.8),
            AlignedCharacter("c", 0.8, 1.01),
        )
        with patch.object(aligner, "align", return_value=chars) as call:
            cuts = aligner.align_sentences("a.wav", ["A B.", "C?"], 0, 1)
        call.assert_called_once_with("a.wav", "a b c", 0, 1)
        self.assertAlmostEqual(cuts[0][1], 0.6)
        self.assertEqual(cuts[1], (cuts[0][1], 1))

    def test_normalized_year_reading_and_pronunciation(self):
        """Align spoken years and annotated words without changing printed cues."""
        aligner = self.make_aligner("zh")
        groups = cli.build_coherent_synthesis_groups(
            cli.split_text_for_synthesis("1947年，[replace:傩|挪]舞[行|xing2]。", 40),
            max_synthesis_chars=120,
        )
        chars = tuple(
            AlignedCharacter(c, i / 10, (i + 1) / 10)
            for i, c in enumerate("一九四七年挪舞行")
        )
        with (
            patch.object(
                aligner,
                "normalize",
                side_effect=lambda s: s.replace("1947", "一九四七"),
            ),
            patch.object(aligner, "align", return_value=chars) as call,
        ):
            rows = cli.build_coherent_group_subtitles(
                groups, [{"start": 0, "end": 0.8}], 0, 0.8, "a.wav", aligner
            )
        call.assert_called_once_with("a.wav", "一九四七年挪舞行", 0, 0.8)
        self.assertEqual([r["text"] for r in rows], ["1947年，", "傩舞行。"])
        self.assertEqual(rows[1]["start"], 0.5)

    def test_pause_near_chinese_onset(self):
        """Move a late onset into the pause, ignoring unrelated quiet regions."""
        aligner = self.make_aligner("zh")
        chars = (AlignedCharacter("甲", 0, 0.75), AlignedCharacter("乙", 0.75, 1.2))
        waveform = np.ones(1200, dtype=np.float32)
        with patch.object(aligner, "align", return_value=chars):
            for lo, hi, expected in (
                (400, 700, 0.55),
                (400, 560, 0.48),
                (620, 740, 0.75),
                (0, 180, 0.75),
                (700, 730, 0.75),
            ):
                waveform.fill(1)
                waveform[lo:hi] = 0
                cuts = aligner.align_sentences(
                    "a.wav", ["甲", "乙"], 0, 1.2, audio=(waveform, 1000)
                )
                self.assertAlmostEqual(cuts[0][1], expected)
                self.assertAlmostEqual(cuts[1][0], expected)

    def test_mandarin_onset_delayed_by_one_syllable(self):
        """Only accept sustained gaps close enough to the next Mandarin onset."""
        aligner = self.make_aligner("zh")
        chars = (AlignedCharacter("期", 0, 1.2), AlignedCharacter("何", 1.2, 2))
        waveform = np.ones(2000, dtype=np.float32)
        with patch.object(aligner, "align", return_value=chars):
            for hi, expected in ((900, 0.775), (840, 1.2)):
                waveform.fill(1)
                waveform[650:hi] = 0
                cuts = aligner.align_sentences(
                    "a.wav", ["期", "何"], 0, 2, audio=(waveform, 1000)
                )
                self.assertAlmostEqual(cuts[0][1], expected)

    def test_english_markup_and_number_normalization(self):
        """Keep apostrophes and spoken forms, without exposing phoneme codes."""
        aligner = self.make_aligner("en")
        with patch.object(
            aligner, "normalize", return_value="It’s <read|R IY1 D> ten."
        ):
            self.assertEqual(
                aligner._spoken_text("It’s <read|R IY1 D> 10."), "it's read ten"
            )

    def test_mixed_words_use_the_chinese_task_model(self):
        """Preserve Latin anchors in mixed speech instead of dropping whole cues."""
        aligner = self.make_aligner("zh")
        self.assertEqual(
            aligner._spoken_text("Welcome to class. 今天。"), "welcometoclass今天"
        )

    def test_english_run_in_a_chinese_task(self):
        """Use English CTC only for Latin runs in automatic model selection."""
        for options, lang, text in (
            ((), "en", "hi you"),
            (("--whisperx_language", "zh"), "zh", "hiyou"),
            (("--whisperx_model", "/custom/zh"), "zh", "hiyou"),
        ):
            aligner = self.make_aligner("zh", *options)
            chars = tuple(
                AlignedCharacter(c, i / 10, (i + 1) / 10) for i, c in enumerate("hiyou")
            )
            with patch.object(
                WhisperXAligner, "align", autospec=True, return_value=chars
            ) as call:
                aligner.align_sentences("a.wav", ["Hi", "you."], 0, 1)
            selected, _, transcript, *_ = call.call_args.args
            self.assertEqual((selected.language, transcript), (lang, text))
            self.assertEqual(Path(selected.model_name).name, lang)
            self.assertEqual(aligner.language, "zh")

    def test_incomplete_characters_still_rejected(self):
        """Never invent CTC characters for missing words."""
        aligner = self.make_aligner("en")
        with patch.object(
            WhisperXAligner, "align", return_value=(AlignedCharacter("a", 0, 1),)
        ):
            with self.assertRaisesRegex(ValueError, "coverage"):
                aligner.align_sentences("a.wav", ["a", "b"], 0, 1)
