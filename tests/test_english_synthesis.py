"""Check task-level language selection and English synthesis boundaries."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cli_v2 as cli


class LanguageTests(unittest.TestCase):
    """Exercise the real CLI without loading GPU weights."""

    def setUp(self):
        """Isolate input and output paths for both CLI modes."""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.voice = self.root / "voice.wav"
        self.voice.touch()

    def run_cli(self, *options):
        """Return the actual model constructor arguments and rendering call."""
        model = Mock()
        with (
            patch.dict(sys.modules, {"indextts.infer_v2_5": model}),
            patch.object(cli, "run_synthesis_mode") as synth,
            patch.object(cli, "run_regeneration_mode") as edit,
            redirect_stdout(StringIO()),
        ):
            cli.main(
                [
                    "--runtime_config",
                    "configs/runtime.yaml.sample",
                    "-v",
                    str(self.voice),
                    "-o",
                    str(self.root / "result.mp3"),
                    *options,
                ]
            )
        model.IndexTTS2.assert_called_once()
        self.assertEqual(synth.call_count + edit.call_count, 1)
        args = (synth if synth.called else edit).call_args.args[0]
        self.assertEqual(args.max_tokens, 80)
        return model.IndexTTS2.call_args.kwargs["lang"]

    def test_whole_task_language(self):
        """Ignore control labels, check all actions, and preserve mixed speech."""
        for text, lang in [
            ("Hello, everyone! In 2024 we grew by 25%.", "en"),
            ("[read|R IY1 D] it. [pause:1] Next.", "en"),
            ("\x01[replace:AI\x01|artificial intelligence\x01]", "en"),
            ("English first.[pause:1]中文在后。", "zh"),
            ("[行|xing2]。", "zh"),
            ("2024[pause:1]123", "zh"),
            ("中文 AI 课程", "zh"),
            ("Welcome [replace:China|中国].", "zh"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.run_cli("-t", text), lang)

    def test_original_subtitles_select_language_for_edits(self):
        """Use all original cues even when the replacement language differs."""
        audio = self.root / "source.mp3"
        audio.touch()
        for ext, second, replacement, expected in [
            ("srt", "Next.", "2025", "en"),
            ("json", "Next.", "2025", "en"),
            ("srt", "中文。", "Hello.", "zh"),
            ("json", "中文。", "Hello.", "zh"),
        ]:
            with self.subTest(ext=ext, expected=expected):
                source = self.root / f"in.{ext}"
                if ext == "srt":
                    data = (
                        "1\n00:00:00,000 --> 00:00:01,000\nWelcome.\n\n"
                        f"2\n00:00:01,000 --> 00:00:02,000\n{second}\n"
                    )
                else:
                    data = json.dumps(
                        {
                            "sentences": [
                                {"start": 0, "end": 1, "text": "Welcome."},
                                {"start": 1, "end": 2, "text": second},
                            ]
                        }
                    )
                source.write_text(data, encoding="utf-8")
                lang = self.run_cli(
                    "--source_audio",
                    str(audio),
                    "--source_subtitle",
                    str(source),
                    "--srt",
                    str(self.root / "result.srt"),
                    "--regenerate_segments",
                    json.dumps([["00:00:00.000", "00:00:01.000", replacement, 1.0]]),
                )
                self.assertEqual(lang, expected)

    def test_adjacent_edit_cues_keep_word_boundaries(self):
        """Keep words separated when a batch edit merges English subtitle cues."""
        config = cli.preload_runtime_config(
            ["--runtime_config", "configs/runtime.yaml.sample"]
        )
        args = cli.build_argument_parser(config).parse_args(
            [
                "-v",
                str(self.voice),
                "-o",
                str(self.root / "output.mp3"),
                "--source_audio",
                "input.mp3",
                "--source_subtitle",
                "input.srt",
                "--srt",
                str(self.root / "output.srt"),
                "--regenerate_segments",
                json.dumps(
                    [["00:00:00.000", "00:00:02.000", ["Count the", "masks."], 1.0]]
                ),
            ]
        )
        with (
            patch.object(cli, "regenerate_audio_segments") as regenerate,
            patch.object(cli, "concatenate_audio_actions") as render,
            redirect_stdout(StringIO()),
        ):
            regenerate.return_value.total_seconds = 2.0
            cli.run_regeneration_mode(args, Mock(tokenizer=WordEncoder()), config)
            call = regenerate.call_args.kwargs
            call["segment_generator"](
                call["requests"][0], str(self.root / "segment.wav")
            )
        self.assertEqual(
            render.call_args.kwargs["actions"], [("text", "Count the masks.")]
        )


class WordEncoder:
    """Use one prefix ID plus one ID per word for deterministic budgets."""

    lang = "en"
    capacity = 600

    def encode_segment(self, text: str) -> tuple[int, ...]:
        """Encode words with a stable prefix for group validation."""
        return (1, *map(len, text.split()))


class EnglishGroupTests(unittest.TestCase):
    """Cover sentence packing without changing subtitle text or ordering."""

    def pack(self, text, budget, lang="en"):
        """Return validated group texts made from the original subtitle cues."""
        encoder = WordEncoder()
        encoder.lang = lang
        units = cli.split_text_for_synthesis(text, 40)
        groups = cli.build_coherent_synthesis_groups(
            units, tokenizer=encoder, max_tokens=budget
        )
        self.assertEqual([u for g in groups for u in g.subtitle_units], units)
        for group in groups:
            segment = group.segment
            self.assertEqual(
                segment.token_ids, encoder.encode_segment(segment.model_text)
            )
            self.assertLessEqual(len(segment.token_ids), budget)
        return [g.segment.model_text for g in groups]

    def test_prefer_last_complete_sentence(self):
        """Move the whole next sentence, retaining earlier complete sentences."""
        for end in (".", "!", "?", "?”"):
            first = f"Look. Ready now{end}"
            second = "First, count the masks."
            with self.subTest(end=end):
                self.assertEqual(self.pack(first + " " + second, 5), [first, second])

    def test_oversized_sentence_keeps_order(self):
        """Split only the oversized sentence and keep the next one intact."""
        text = "Start here. One two, three four, five six. Done now."
        self.assertEqual(
            self.pack(text, 5),
            ["Start here.", "One two, three four,", "five six. Done now."],
        )

    def test_title_and_decimal_are_not_sentence_ends(self):
        """Keep a title with the name and preserve decimal notation."""
        text = "Listen. Dr. Smith paid 3.50 dollars."
        self.assertEqual(
            self.pack(text, 6), ["Listen.", "Dr. Smith paid 3.50 dollars."]
        )

    def test_chinese_mode_keeps_original_greedy_grouping(self):
        """Avoid changing segmentation for English passages in mixed lessons."""
        self.assertEqual(
            self.pack("Look. Ready now? First, count the masks.", 5, "zh"),
            ["Look. Ready now? First,", "count the masks."],
        )

    def test_over_budget_unit_splits_at_word_boundaries(self):
        """An isolated long sentence must preserve words and fit each budget."""
        groups = cli.build_coherent_synthesis_groups(
            cli.split_text_for_synthesis("One two three four five six.", 40),
            tokenizer=WordEncoder(),
            max_tokens=4,
        )
        self.assertEqual(
            " ".join(g.segment.model_text for g in groups),
            "One two three four five six.",
        )
        self.assertTrue(all(len(g.segment.token_ids) <= 4 for g in groups))
