"""Test the offline 2.5 encoding contract and forced synthesis budgets."""

import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cli_v2 import (
    build_coherent_synthesis_groups,
    build_synthesis_action_plans,
    parse_text_actions,
)
from connect_markup import split_forced_segments
from tokenizer_contract import validate_token_ids
from indextts.utils.front import TextNormalizer
from indextts.utils.tokenizer import ModelTokenizer, get_encoding, lang_to_token


class PrefixEncoder:
    """Produce two prefix IDs plus one ID per character, unlike tokenize()."""

    def __init__(self, capacity: int = 200):
        """Track encoded candidates to catch duplicate final encodes."""
        self.capacity = capacity
        self.calls: list[str] = []

    def tokenize(self, text: str) -> list[str]:
        """Return an unrelated legacy token count."""
        return [text]

    def encode_segment(self, text: str) -> tuple[int, ...]:
        """Return deterministic IDs for an entire group."""
        self.calls.append(text)
        return (8, 9, *map(ord, text))


class TokenBudgetTests(unittest.TestCase):
    """Verify the model consumes exactly the validated ID sequence."""

    def test_connect_boundaries_only_affect_group_encoding(self) -> None:
        """Keep both hints out of subtitles, alignment and source offsets."""
        for version, source in (
            (None, "鲁塘[connect:扦担舞]具体流传在什么地方呢？"),
            ("26071300", "鲁塘\x01[connect:扦担舞\x01]具体流传在什么地方呢？"),
        ):
            for width in (3, 40):
                with self.subTest(version=version, width=width):
                    (plan,) = build_synthesis_action_plans(
                        [("text", source)], PrefixEncoder(), width, version, 80
                    )
                    (group,) = plan.groups
                    segment = group.segment
                    plain = "鲁塘扦担舞具体流传在什么地方呢？"
                    hinted = "鲁塘 扦担舞 具体流传在什么地方呢？"
                    self.assertEqual(hinted, segment.model_text)
                    self.assertEqual((8, 9, *map(ord, hinted)), segment.token_ids)
                    self.assertEqual(plain, plan.synthesis_text)
                    self.assertEqual(plain, segment.subtitle_text)
                    self.assertEqual(plain, segment.synthesis_text)
                    self.assertEqual(plain[:-1], segment.alignment_text)
                    self.assertEqual(
                        plain, "".join(u.model_text for u in group.subtitle_units)
                    )
                    (span,) = segment.connect_spans
                    self.assertEqual((2, 5), (span.start_char, span.end_char))
                    self.assertEqual((2, 3, 4), segment.alignment_source_offsets[2:5])

    def test_connect_hints_respect_neighboring_tokens(self) -> None:
        """Limit hints to touching Chinese words and avoid double spacing."""
        for source, expected in (
            ("鲁塘扦担舞具体", "鲁塘扦担舞具体"),
            ("[connect:扦担舞]具体", "扦担舞 具体"),
            ("鲁塘[connect:扦担舞]", "鲁塘 扦担舞"),
            ("[connect:鲁塘][connect:扦担舞]", "鲁塘 扦担舞"),
            ("鲁塘，[connect:扦担舞]。", "鲁塘，扦担舞。"),
            ("鲁塘 [connect:扦担舞] 具体", "鲁塘 扦担舞 具体"),
            ("AI[connect:课堂]2026", "AI课堂2026"),
            ("读[connect:English]词", "读English词"),
            ("读[connect:课堂2首页]词", "读课堂2首页词"),
            ("读[connect:课]词", "读课词"),
            ("[replace:傩|挪][connect:课堂]上", "挪课堂 上"),
            ("[行|xing2]到[connect:课堂]上", "<行|XING2>到 课堂 上"),
            ("[行|xing2][connect:课堂][行|xing2]", "<行|XING2>课堂<行|XING2>"),
        ):
            with self.subTest(source=source):
                units = split_forced_segments(source, 40)
                (group,) = build_coherent_synthesis_groups(
                    units, tokenizer=PrefixEncoder()
                )
                self.assertEqual(expected, group.segment.model_text)

    def test_connect_hint_budget_is_recomputed_after_splitting(self) -> None:
        """Count both hints and drop outside hints at real synthesis edges."""
        units = split_forced_segments("甲[connect:扦担舞]乙", 40)
        for limit, expected in ((9, ["甲 扦担舞 乙"]), (6, ["甲", "扦担舞", "乙"])):
            with self.subTest(limit=limit):
                groups = build_coherent_synthesis_groups(
                    units, tokenizer=PrefixEncoder(), max_tokens=limit
                )
                self.assertEqual(expected, [g.segment.model_text for g in groups])
                self.assertTrue(all(len(g.segment.token_ids) <= limit for g in groups))

    def test_budget_includes_language_prefix(self) -> None:
        """Count prefix IDs and reject overflow or invalid elements."""
        ids = [8, 9] + [17] * 118
        self.assertEqual(validate_token_ids(ids, 120), tuple(ids))
        for invalid in (ids + [17], [], [True], [-1], [1.0], ["1"], b"test", {1: 2}):
            with self.subTest(ids=invalid), self.assertRaises(ValueError):
                validate_token_ids(invalid, 120)

    def test_real_ids_limit_and_capacity(self) -> None:
        """Bound 119/120/121-ID requests by all three applicable limits."""
        for length, limit, capacity, groups_expected in (
            (119, 120, 122, 1),
            (120, 120, 122, 1),
            (121, 150, 200, 2),
            (120, 119, 200, 2),
            (120, 120, 121, 2),
        ):
            with self.subTest(length=length, limit=limit, capacity=capacity):
                units = split_forced_segments(
                    "甲" * 59 + "。" + "乙" * (length - 62), 150
                )
                encoder = PrefixEncoder(capacity)
                groups = build_coherent_synthesis_groups(
                    units, tokenizer=encoder, max_tokens=limit
                )
                self.assertEqual(groups_expected, len(groups))
                for group in groups:
                    segment = group.segment
                    self.assertEqual(
                        (8, 9, *map(ord, segment.model_text)), segment.token_ids
                    )
                    self.assertEqual(1, encoder.calls.count(segment.model_text))
                    self.assertLessEqual(
                        len(segment.token_ids), min(limit, 120, capacity - 2)
                    )

    def test_punctuation_stays_with_speech_at_both_limits(self) -> None:
        """Keep quoted words and trailing punctuation with a spoken unit."""
        for source, display, tail in (
            ("甲" * 40 + "。", "甲" * 40 + "。", "甲。"),
            ("甲" * 39 + "“乙！？”", "甲" * 39 + "“乙！？”", "“乙！？”"),
            ("甲" * 39 + '"乙。"', "甲" * 39 + '"乙。"', '"乙。"'),
            ("甲" * 38 + "[connect:门户]。”", "甲" * 38 + "门户。”", "门户。”"),
        ):
            for width in (40, 80):
                with self.subTest(source=source, width=width):
                    units = split_forced_segments(source, width)
                    encoder = PrefixEncoder()
                    groups = build_coherent_synthesis_groups(
                        units, tokenizer=encoder, max_tokens=42
                    )
                    self.assertEqual(
                        display, "".join(g.segment.subtitle_text for g in groups)
                    )
                    self.assertTrue(groups[-1].segment.subtitle_text.endswith(tail))
                    for group in groups:
                        self.assertLessEqual(len(group.segment.token_ids), 42)
                        for unit in group.subtitle_units:
                            self.assertLessEqual(len(unit.subtitle_text), width)
                            self.assertTrue(
                                any(c.isalnum() for c in unit.subtitle_text)
                            )
                    self.assertTrue(
                        all(any(c.isalnum() for c in call) for call in encoder.calls)
                    )
                    if "[connect:" in source:
                        (span,) = groups[-1].segment.connect_spans
                        self.assertEqual(
                            "门户",
                            groups[-1].segment.synthesis_text[
                                span.start_char : span.end_char
                            ],
                        )

    def test_rejects_punctuation_only_speech(self) -> None:
        """Reject punctuation before encoding any group."""
        with self.assertRaisesRegex(ValueError, "no synthesizable"):
            split_forced_segments("……，“。”！？", 3)

        (unit,) = split_forced_segments("……，甲乙。", 40)
        self.assertEqual("……，甲乙。", unit.subtitle_text)
        with self.assertRaisesRegex(ValueError, "indivisible"):
            build_coherent_synthesis_groups(
                split_forced_segments("甲。", 40),
                tokenizer=PrefixEncoder(),
                max_tokens=3,
            )

    def test_pause_and_annotations_in_both_protocols(self) -> None:
        """Separate pauses and encode only the model representation."""
        for version, source in (
            (None, "[行|xing2][replace:傩|挪][pause:0.8][connect:门户]。"),
            (
                "26071300",
                "\x01[行\x01|xing2\x01]\x01[replace:傩\x01|挪\x01]\x01[pause:0.8\x01]\x01[connect:门户\x01]。",
            ),
        ):
            with self.subTest(version=version):
                encoder = PrefixEncoder()
                plans = build_synthesis_action_plans(
                    parse_text_actions(source, version), encoder, 40, version, 120
                )
                self.assertEqual(
                    ["text", "pause", "text"], [plan.action_type for plan in plans]
                )
                self.assertEqual((), plans[1].groups)
                self.assertEqual(0.8, plans[1].value)
                self.assertEqual(["<行|XING2>挪", "门户。"], encoder.calls)
                self.assertEqual("行傩", plans[0].groups[0].segment.subtitle_text)
                self.assertTrue(plans[2].has_connect)

    def test_overflow_preserves_annotations_spans_and_subtitles(self) -> None:
        """Only break a long phrase between original markup atoms."""
        units = split_forced_segments(
            "开场[行|xing2][replace:傩|挪][connect:鲁塘2008年后]结束。", 80
        )
        groups = build_coherent_synthesis_groups(
            units, tokenizer=PrefixEncoder(), max_tokens=13
        )
        self.assertGreater(len(groups), 1)
        self.assertEqual(
            "开场行傩鲁塘2008年后结束。",
            "".join(g.segment.subtitle_text for g in groups),
        )
        self.assertEqual(
            "开场<行|XING2>挪鲁塘2008年后结束。",
            "".join(g.segment.model_text for g in groups),
        )
        spans = []
        for group in groups:
            segment = group.segment
            self.assertLessEqual(len(segment.token_ids), 13)
            for span in segment.connect_spans:
                spans.append(segment.synthesis_text[span.start_char : span.end_char])
        self.assertEqual(["鲁塘", "年后"], spans)

    def test_paired_replacement_can_split_on_an_id_budget(self) -> None:
        """Keep display, speech and alignment for a matched sentence split."""
        for max_chars in (3, 40):
            with self.subTest(max_chars=max_chars):
                units = split_forced_segments(
                    "[replace:甲。乙。|第一句。第二句。]", max_chars
                )
                groups = build_coherent_synthesis_groups(
                    units, tokenizer=PrefixEncoder(), max_tokens=6
                )
                self.assertEqual(
                    ["甲。", "乙。"], [g.segment.subtitle_text for g in groups]
                )
                self.assertEqual(
                    ["第一句。", "第二句。"], [g.segment.model_text for g in groups]
                )
                for group in groups:
                    segment = group.segment
                    self.assertEqual(segment.model_text[:-1], segment.alignment_text)
                    self.assertEqual((0, 1, 2), segment.alignment_source_offsets)

    def test_indivisible_overflow_reports_group_and_length(self) -> None:
        """Never turn an overlong atomic token into partial spoken text."""
        for atom in (
            "[connect:甲乙丙丁戊己庚辛]",
            "[replace:甲|甲乙丙丁戊己庚辛]",
            "12345678",
        ):
            with (
                self.subTest(atom=atom),
                self.assertRaisesRegex(ValueError, r"group 2.*10.*7"),
            ):
                units = split_forced_segments("首句。" + atom, 2)
                build_coherent_synthesis_groups(
                    units, tokenizer=PrefixEncoder(), max_tokens=7
                )


class ModelTokenizerTests(unittest.TestCase):
    """Exercise the tiktoken adapter without network or model checkpoints."""

    def test_less_than_sign_cannot_swallow_a_later_annotation(self):
        """Keep numeric comparisons visible to the text encoder in both protocols."""
        from indextts.utils.tokenizer import apply_pronunciation_annotations

        for tag in ("[行|xing2]", "\x01[行\x01|xing2\x01]"):
            units = split_forced_segments(f"公式 1 < 2，请{tag}走。", 40)
            text = "".join(s.model_text for s in units)
            annotated = apply_pronunciation_annotations(text)
            self.assertIn("1 < 2，请<|SPECIAL_TOKEN_2|>XING2", annotated)

    def test_number_language_uses_annotated_words_without_phonemes(self) -> None:
        """Use visible words even when Chinese is hidden or ER1 resembles pinyin."""
        normalizer = TextNormalizer()
        normalizer.load()
        for source, expected in (
            ("<行|XING2>10%", "<行|XING2>百分之十"),
            ("AI<行|XING2>10%", "AI<行|XING2>百分之十"),
            ("<her|HH ER1> 10%", "<her|HH ER1> ten percent"),
            ("<go|G OW1>10%", "<go|G OW1> ten percent"),
            ("<go|G OW1>和10%", "<go|G OW1>和百分之十"),
            ("行10%", "行百分之十"),
            ("go 10%", "go ten percent"),
            ("10%", "百分之十"),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, normalizer.normalize(source))

    def test_placeholder_restoration_after_case_folding(self) -> None:
        """Preserve adjacent annotations, markers in source text and tone digits."""
        normalizer = TextNormalizer()
        original = "pronplaceholderapronplaceholder" + "<行|XING2><go|G OW1>" * 15
        protected, placeholders = normalizer._protect_pronunciation_annotations(
            original
        )
        self.assertEqual(30, len(placeholders))
        self.assertEqual(
            original,
            normalizer._restore_pronunciation_annotations(
                protected.lower(), placeholders
            ),
        )
        with self.assertRaises(ValueError):
            normalizer._restore_pronunciation_annotations("", placeholders)

    def test_local_vocabulary_and_pronunciation_tokens(self) -> None:
        """Use a byte-complete vocabulary to inspect exact special IDs and casing."""
        with TemporaryDirectory() as folder:
            name = "multilingual_zh_ja_yue_char_del"
            vocab = Path(folder, name + ".tiktoken")
            vocab.write_text(
                "".join(
                    f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256)
                )
            )
            encoding = get_encoding(name=name, model_dir=folder)
            tokenizer = ModelTokenizer(folder, 130)
            self.assertEqual("zh", tokenizer.lang)
            self.assertEqual(130, tokenizer.capacity)
            self.assertEqual(1, lang_to_token(tokenizer.lang))
            self.assertEqual(0, lang_to_token("EN"))
            self.assertEqual(259, encoding.encode_single_token("<|zh|>"))
            self.assertEqual(378, encoding.encode_single_token("<|SPECIAL_TOKEN_1|>"))
            self.assertEqual(379, encoding.encode_single_token("<|SPECIAL_TOKEN_2|>"))
            for text, body in (
                ("<行|xing2>", "<|SPECIAL_TOKEN_2|>XING2<|SPECIAL_TOKEN_2|>"),
                ("<going|G OW1>", "<|SPECIAL_TOKEN_1|>G OW1<|SPECIAL_TOKEN_1|>"),
                ("学习AI。", "学习ai."),
                ("完整仪程濒临失传——除了《跳土地》", "完整仪程濒临失传,除了'跳土地'"),
                ("一份非遗名录——读懂一支舞蹈", "一份非遗名录,读懂一支舞蹈"),
                ("3-2=1", "三减二等于一"),
                ("-10℃", "负十摄氏度"),
                ("2020—2025年", "二零二零到二零二五年"),
                ("AI-based", "ai-based"),
            ):
                with self.subTest(text=text):
                    self.assertEqual(
                        tuple(encoding.encode("<|zh|> " + body, allowed_special="all")),
                        tokenizer.encode_segment(text),
                    )
            english = ModelTokenizer(folder, 130, lang="EN")
            self.assertEqual(
                "<|en|> hello", encoding.decode(english.encode_segment("Hello"))
            )
            self.assertEqual(
                "<|en|> ten", encoding.decode(english.encode_segment("10"))
            )
            with self.assertRaises(ValueError):
                tokenizer.encode_segment("  ")
            with self.assertRaises(ValueError):
                ModelTokenizer(folder, 130, lang="ja")
            with self.assertRaises(ValueError):
                ModelTokenizer(folder, 2)
