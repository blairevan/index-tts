"""Tests for structured connect markup parsing."""

import unittest

from connect_candidate_selector import (
    CharacterTimestamp,
    _measure_connect_gaps,
    map_alignment_to_source_offsets,
)
from connect_markup import ConnectSpan, split_forced_segments


VALID_CONNECT = "\x01[connect:课程门户首页\x01]副屏组件，"
EMPTY_CONNECT = "[connect:]程。"
PAUSE_CONNECT = "\x01[connect:课程\x01[pause:0.2\x01]门户\x01]。"


class ConnectMarkupTests(unittest.TestCase):
    """Verify connect ranges survive normalization and splitting."""

    def test_preserves_model_pronunciation_independently_of_offsets(self) -> None:
        """Keep annotation syntax out of alignment and display strings."""
        (segment,) = split_forced_segments(
            "[行|xing2][replace:傩|挪][connect:门户]", 40
        )
        self.assertEqual("<行|XING2>挪门户", segment.model_text)
        self.assertEqual("行傩门户", segment.subtitle_text)
        self.assertEqual("行挪门户", segment.alignment_text)
        self.assertIsNone(segment.alignment_source_offsets[0])
        (span,) = segment.connect_spans
        self.assertEqual(
            "门户", segment.synthesis_text[span.start_char : span.end_char]
        )

    def test_numeric_and_english_replacements_survive_group_merging(self) -> None:
        """Separate adjacent ASCII words at replacement boundaries only."""
        from cli_v2 import _merge_forced_segments

        for source, expected in (
            ("共[replace:甲|12][replace:乙|34]人。", "共12 34人。"),
            ("共12[replace:乙|34]人。", "共12 34人。"),
            ("共[replace:甲|12]34人。", "共12 34人。"),
            ("共56[replace:甲。乙|12。34]78人。", "共56 12。34 78人。"),
            ("AI[replace:甲|tech]2026年。", "AI tech 2026年。"),
            ("AI [replace:甲|tech] 2026年。", "AI tech 2026年。"),
            ("[replace:甲|deep][replace:乙|learning]。", "deep learning。"),
            ("AI2026年[replace:甲|行]走。", "AI2026年行走。"),
        ):
            for version in (None, "26071300"):
                text = source
                if version:
                    for delimiter in "[|]":
                        text = text.replace(delimiter, "\x01" + delimiter)
                for width in (1, 40):
                    with self.subTest(source=source, version=version, width=width):
                        units = split_forced_segments(text, width, version)
                        merged = _merge_forced_segments(units)
                        self.assertEqual(expected, merged.model_text)
                        if len(units) == 1:
                            self.assertEqual(expected, units[0].model_text)

    def test_maps_new_connect_tag_to_synthesis_offsets(self) -> None:
        """Map the marked text to exact synthesis character offsets."""
        segments = split_forced_segments(
            VALID_CONNECT,
            max_char_len=40,
            markup_version="26071300",
        )

        self.assertEqual("课程门户首页副屏组件，", segments[0].synthesis_text)
        self.assertEqual("课程门户首页副屏组件，", segments[0].subtitle_text)
        self.assertEqual(
            (ConnectSpan("课程门户首页", 0, 6),),
            segments[0].connect_spans,
        )

    def test_maps_old_connect_tag_to_synthesis_offsets(self) -> None:
        """Support the legacy markup format without expanding its scope."""
        segments = split_forced_segments(
            "分析[connect:课程门户]首页。",
            max_char_len=40,
        )

        self.assertEqual(
            (ConnectSpan("课程门户", 2, 6),),
            segments[0].connect_spans,
        )

    def test_rejects_empty_connect(self) -> None:
        """Reject empty connect content instead of silently ignoring it."""
        with self.assertRaisesRegex(ValueError, "at least one visible character"):
            split_forced_segments(
                EMPTY_CONNECT,
                max_char_len=40,
                markup_version="26071300",
            )

    def test_rejects_pause_inside_connect(self) -> None:
        """Reject nested pause markup instead of silently changing scope."""
        with self.assertRaisesRegex(ValueError, "nested markup"):
            split_forced_segments(
                PAUSE_CONNECT,
                max_char_len=40,
                markup_version="26071300",
            )

    def test_accepts_mixed_text_connect_content(self) -> None:
        with self.assertLogs("connect_markup", level="WARNING") as logs:
            segments = split_forced_segments(
                "[connect:课程2]首页。",
                max_char_len=40,
            )
        self.assertEqual(
            (ConnectSpan("课程", 0, 2),),
            segments[0].connect_spans,
        )
        self.assertTrue(
            any(
                "splitting into 1 Chinese sub-span(s)" in entry for entry in logs.output
            )
        )

    def test_keeps_connect_token_atomic_at_length_boundary(self) -> None:
        """Never split a connect span to satisfy the display length limit."""
        segments = split_forced_segments(
            "前文[connect:课程门户首页]后文。",
            max_char_len=4,
        )

        self.assertEqual(
            ["前文", "课程门户首页", "后文。"],
            [segment.subtitle_text for segment in segments],
        )
        self.assertEqual(
            (ConnectSpan("课程门户首页", 0, 6),),
            segments[1].connect_spans,
        )

    def test_maps_multiple_connect_spans_after_pronunciation_markup(self) -> None:
        """Base offsets on actual synthesis text after pronunciation cleanup."""
        segments = split_forced_segments(
            "[前|qian2]文[connect:课程门户]与[connect:副屏组件]。",
            max_char_len=40,
        )

        self.assertEqual(2, len(segments[0].connect_spans))
        self.assertEqual("前文课程门户与副屏组件", segments[0].alignment_text)
        self.assertIsNone(segments[0].alignment_source_offsets[0])
        for span in segments[0].connect_spans:
            self.assertEqual(
                span.text,
                segments[0].synthesis_text[span.start_char : span.end_char],
            )

    def test_rejects_unclosed_connect_markup(self) -> None:
        """Fail before synthesis when a connect delimiter is incomplete."""
        with self.assertRaisesRegex(ValueError, "unclosed connect"):
            split_forced_segments(
                "前文[connect:课程门户。",
                max_char_len=40,
            )

    def test_connect_with_punctuation_splits_into_chinese_sub_spans(self) -> None:
        """Split punctuation-containing connect payload into >=2 Chinese sub-spans."""
        text = "它的来历，\x01[connect:还和“双龙戏珠”的传说有关\x01]。"
        with self.assertLogs("connect_markup", level="WARNING") as logs:
            segments = split_forced_segments(
                text,
                max_char_len=40,
                markup_version="26071300",
            )
        segment = segments[1]
        self.assertEqual("它的来历，", segments[0].synthesis_text)
        self.assertEqual("还和“双龙戏珠”的传说有关。", segment.synthesis_text)
        self.assertEqual("还和“双龙戏珠”的传说有关。", segment.subtitle_text)
        self.assertEqual(
            ["还和", "双龙戏珠", "的传说有关"],
            [span.text for span in segment.connect_spans],
        )
        for span in segment.connect_spans:
            self.assertEqual(
                span.text,
                segment.synthesis_text[span.start_char : span.end_char],
            )
        self.assertTrue(
            any(
                "splitting into 3 Chinese sub-span(s)" in entry for entry in logs.output
            )
        )
        timestamps = [
            CharacterTimestamp(char, idx * 100, idx * 100 + 80)
            for idx, char in enumerate(segment.alignment_text)
        ]
        mapping, reasons = map_alignment_to_source_offsets(segment, timestamps)
        self.assertEqual([], reasons)
        gaps, gap_reasons = _measure_connect_gaps(segment, mapping, speech_speed=1.0)
        self.assertEqual([], gap_reasons)
        self.assertEqual(
            [
                ("还", "和"),
                ("双", "龙"),
                ("龙", "戏"),
                ("戏", "珠"),
                ("的", "传"),
                ("传", "说"),
                ("说", "有"),
                ("有", "关"),
            ],
            [(gap.left_text, gap.right_text) for gap in gaps],
        )

    def test_connect_with_digits_without_chinese_pair_degrades(self) -> None:
        """Degrade payloads like '在2008年' to plain synthesis without dropping digits."""
        text = "鲁塘\x01[replace:傩\x01|挪\x01]舞\x01[connect:在2008年\x01]被列入名录。"
        with self.assertLogs("connect_markup", level="WARNING") as logs:
            segments = split_forced_segments(
                text,
                max_char_len=40,
                markup_version="26071300",
            )
        segment = segments[0]
        self.assertEqual("鲁塘 挪 舞在2008年被列入名录。", segment.synthesis_text)
        self.assertEqual("鲁塘傩舞在2008年被列入名录。", segment.subtitle_text)
        self.assertEqual((), segment.connect_spans)
        self.assertTrue(
            any("degrading to plain synthesis" in entry for entry in logs.output)
        )

    def test_connect_with_digits_preserves_surrounding_chinese_sub_spans(self) -> None:
        """Keep >=2-char Chinese sub-spans around digits without crossing digits."""
        with self.assertLogs("connect_markup", level="WARNING"):
            segments = split_forced_segments(
                "\x01[connect:鲁塘2008年后\x01]",
                max_char_len=40,
                markup_version="26071300",
            )
        segment = segments[0]
        self.assertEqual("鲁塘2008年后", segment.synthesis_text)
        self.assertEqual(
            ["鲁塘", "年后"],
            [
                segment.synthesis_text[s.start_char : s.end_char]
                for s in segment.connect_spans
            ],
        )

    def test_connect_single_chinese_with_non_cjk_degrades(self) -> None:
        """Degrade single CJK character plus non-CJK payload to plain synthesis."""
        with self.assertLogs("connect_markup", level="WARNING") as logs:
            segments = split_forced_segments(
                "[connect:第1]部分。",
                max_char_len=40,
            )
        self.assertEqual("第1部分。", segments[0].synthesis_text)
        self.assertEqual((), segments[0].connect_spans)
        self.assertTrue(
            any("degrading to plain synthesis" in entry for entry in logs.output)
        )

    def test_leading_and_trailing_whitespace_preserves_aligned_offsets(self) -> None:
        """Adjust connect offsets when leading/trailing whitespace is trimmed."""
        segments = split_forced_segments(
            "\n\x01[connect:同学们好\x01] ",
            max_char_len=40,
            markup_version="26071300",
        )
        segment = segments[0]
        self.assertEqual("同学们好", segment.synthesis_text)
        self.assertEqual((ConnectSpan("同学们好", 0, 4),), segment.connect_spans)
        self.assertEqual((0, 1, 2, 3), segment.alignment_source_offsets)

    def test_adjacent_connect_tags_remain_independent(self) -> None:
        """Keep adjacent connect tags as separate spans without merging."""
        text = "\x01[connect:非常有生命力的\x01]\x01[connect:地方非遗舞蹈\x01]"
        segments = split_forced_segments(
            text,
            max_char_len=40,
            markup_version="26071300",
        )
        segment = segments[0]
        self.assertEqual("非常有生命力的地方非遗舞蹈", segment.synthesis_text)
        self.assertEqual(
            (
                ConnectSpan("非常有生命力的", 0, 7),
                ConnectSpan("地方非遗舞蹈", 7, 13),
            ),
            segment.connect_spans,
        )

    def test_merged_forced_segments_preserve_split_connect_offsets(self) -> None:
        """Keep split connect spans aligned after cli_v2._merge_forced_segments."""
        from cli_v2 import _merge_forced_segments

        text = (
            "鲁塘\x01[replace:傩\x01|挪\x01]舞\x01[connect:在2008年\x01]被列入名录。"
            "它的来历，\x01[connect:还和“双龙戏珠”的传说有关\x01]。"
        )
        units = split_forced_segments(
            text,
            max_char_len=40,
            markup_version="26071300",
        )
        merged = _merge_forced_segments(units)
        self.assertEqual(
            ["还和", "双龙戏珠", "的传说有关"],
            [
                merged.synthesis_text[s.start_char : s.end_char]
                for s in merged.connect_spans
            ],
        )
        timestamps = [
            CharacterTimestamp(char, idx * 100, idx * 100 + 80)
            for idx, char in enumerate(merged.alignment_text)
        ]
        mapping, reasons = map_alignment_to_source_offsets(merged, timestamps)
        self.assertEqual([], reasons)
        gaps, gap_reasons = _measure_connect_gaps(merged, mapping, speech_speed=1.0)
        self.assertEqual([], gap_reasons)
        self.assertEqual(8, len(gaps))


if __name__ == "__main__":
    unittest.main()
