"""Tests for structured connect markup parsing."""

import unittest

from connect_markup import ConnectSpan, split_forced_segments


VALID_CONNECT = "\x01[connect:课程门户首页\x01]副屏组件，"
EMPTY_CONNECT = "[connect:]程。"
PAUSE_CONNECT = "\x01[connect:课程\x01[pause:0.2\x01]门户\x01]。"


class ConnectMarkupTests(unittest.TestCase):
    """Verify connect ranges survive normalization and splitting."""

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
        segments = split_forced_segments(
            "[connect:课程2]首页。",
            max_char_len=40,
        )
        self.assertEqual(
            (ConnectSpan("课程2", 0, 3),),
            segments[0].connect_spans,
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
                segments[0].synthesis_text[span.start_char:span.end_char],
            )

    def test_rejects_unclosed_connect_markup(self) -> None:
        """Fail before synthesis when a connect delimiter is incomplete."""
        with self.assertRaisesRegex(ValueError, "unclosed connect"):
            split_forced_segments(
                "前文[connect:课程门户。",
                max_char_len=40,
            )


if __name__ == "__main__":
    unittest.main()
