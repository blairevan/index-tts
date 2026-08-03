"""Tests for subtitle-aligned audio segment regeneration."""

import json
import tempfile
import unittest
from pathlib import Path

from audio_segment_regenerator import (
    RegenerationOptions,
    ReplacementRequest,
    SubtitleItem,
    _save_debug_segment,
    load_subtitles,
    parse_cli_timestamp,
    parse_replacements,
    rebuild_subtitle_timeline,
    regenerate_audio_segments,
    resolve_debug_segments_dir,
    resolve_cli_mode,
    validate_regeneration_inputs,
    validate_regeneration_paths,
)


class ParserTests(unittest.TestCase):
    """Verify timestamp, replacement, and subtitle input parsing."""

    def test_parse_cli_timestamp_accepts_strict_milliseconds(self) -> None:
        """Parse a strict CLI timestamp into seconds."""
        self.assertAlmostEqual(3661.009, parse_cli_timestamp("01:01:01.009"))

    def test_parse_cli_timestamp_rejects_invalid_format(self) -> None:
        """Reject timestamps without exactly three millisecond digits."""
        with self.assertRaisesRegex(ValueError, "HH:MM:SS.mmm"):
            parse_cli_timestamp("00:00:04.5")

    def test_parse_replacements_accepts_multiple_items(self) -> None:
        """Parse multiple replacement quadruples in their original order."""
        value = (
            '[["00:00:04.509","00:00:06.655",'
            '"第一，具有相同的度；",1.0],'
            '["00:00:19.537","00:00:21.899",'
            '"结果还是 n 度关系，",1.2]]'
        )
        requests = parse_replacements(value)
        self.assertEqual(2, len(requests))
        self.assertAlmostEqual(4.509, requests[0].start)
        self.assertEqual("结果还是 n 度关系，", requests[1].text)
        self.assertAlmostEqual(1.2, requests[1].speech_speed)

    def test_parse_replacements_rejects_empty_text(self) -> None:
        """Reject a replacement whose new script is blank."""
        with self.assertRaisesRegex(ValueError, "Replacement #1"):
            parse_replacements('[["00:00:01.000","00:00:02.000","  ",1.0]]')

    def test_parse_replacements_rejects_wrong_item_length(self) -> None:
        """Reject legacy replacement arrays without a speech speed."""
        with self.assertRaisesRegex(ValueError, "exactly four"):
            parse_replacements('[["00:00:01.000","00:00:02.000","text"]]')

    def test_parse_replacements_rejects_invalid_speech_speeds(self) -> None:
        """Reject boolean, non-positive, infinite, and non-numeric speeds."""
        invalid_values = ("true", "0", "-1", "1e999", '"fast"')
        for invalid_value in invalid_values:
            with self.subTest(speech_speed=invalid_value):
                value = (
                    '[["00:00:01.000","00:00:02.000","text",'
                    f"{invalid_value}]]"
                )
                with self.assertRaisesRegex(ValueError, "speechSpeed"):
                    parse_replacements(value)

    def test_resolve_debug_segments_dir_derives_from_output(self) -> None:
        """Derive a separate debug directory when no override is supplied."""
        self.assertEqual(
            "/tmp/repaired_debug_segments",
            resolve_debug_segments_dir("/tmp/repaired.mp3", None),
        )

    def test_resolve_debug_segments_dir_preserves_explicit_override(self) -> None:
        """Use the caller's debug directory override unchanged."""
        self.assertEqual(
            "/tmp/custom-debug",
            resolve_debug_segments_dir("/tmp/repaired.mp3", "/tmp/custom-debug"),
        )


    def test_load_srt_supports_multiline_text(self) -> None:
        """Load SRT blocks and retain multiline subtitle text."""
        content = (
            "1\n00:00:00,000 --> 00:00:01,500\n第一行\n第二行\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\n结束\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "source.srt"
            path.write_text(content, encoding="utf-8")
            subtitles = load_subtitles(str(path))
        self.assertEqual(2, len(subtitles))
        self.assertEqual("第一行\n第二行", subtitles[0].text)

    def test_load_json_supports_current_subtitle_shape(self) -> None:
        """Load the current JSON subtitle sentences structure."""
        payload = {
            "audio_file": "source.mp3",
            "sample_rate": 22050,
            "total_seconds": 3.0,
            "sentences": [
                {"start": 0.0, "end": 1.5, "text": "第一句。"},
                {"start": 2.0, "end": 3.0, "text": "第二句。"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "source.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            subtitles = load_subtitles(str(path))
        self.assertEqual("第二句。", subtitles[1].text)


class TimelineTests(unittest.TestCase):
    """Verify range validation and cumulative subtitle offsets."""

    def setUp(self) -> None:
        """Create a timeline with two replaceable subtitle intervals."""
        self.subtitles = [
            SubtitleItem(0.0, 4.0, "开场。"),
            SubtitleItem(4.509, 6.655, "旧句子一。"),
            SubtitleItem(6.700, 19.000, "中间内容。"),
            SubtitleItem(19.537, 21.899, "旧句子二。"),
            SubtitleItem(22.000, 28.554, "结尾。"),
        ]
        self.requests = [
            ReplacementRequest(4.509, 6.655, "新句子一。", 1.0),
            ReplacementRequest(19.537, 21.899, "新句子二。", 1.0),
        ]

    def test_validate_accepts_aligned_non_overlapping_ranges(self) -> None:
        """Accept ranges that exactly cover complete subtitle items."""
        validate_regeneration_inputs(self.subtitles, self.requests, 28.554)

    def test_validate_rejects_out_of_order_ranges(self) -> None:
        """Reject replacement ranges that are not strictly ascending."""
        with self.assertRaisesRegex(ValueError, "ascending"):
            validate_regeneration_inputs(self.subtitles, list(reversed(self.requests)), 28.554)

    def test_validate_rejects_overlapping_ranges(self) -> None:
        """Reject replacement ranges that overlap one another."""
        requests = [
            ReplacementRequest(4.509, 6.655, "one", 1.0),
            ReplacementRequest(6.000, 21.899, "two", 1.0),
        ]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_regeneration_inputs(self.subtitles, requests, 28.554)

    def test_validate_rejects_partial_subtitle_coverage(self) -> None:
        """Reject a range beginning inside an existing subtitle item."""
        requests = [ReplacementRequest(5.000, 6.655, "partial", 1.0)]
        with self.assertRaisesRegex(ValueError, "subtitle boundaries"):
            validate_regeneration_inputs(self.subtitles, requests, 28.554)

    def test_validate_accepts_boundary_difference_within_tolerance(self) -> None:
        """Accept subtitle boundary differences no larger than 10ms."""
        requests = [ReplacementRequest(4.514, 6.650, "tolerated", 1.0)]
        validate_regeneration_inputs(self.subtitles, requests, 28.554)

    def test_rebuild_timeline_applies_cumulative_offsets(self) -> None:
        """Shift later subtitles by the sum of all duration changes."""
        rebuilt = rebuild_subtitle_timeline(
            subtitles=self.subtitles,
            requests=self.requests,
            generated_durations=[2.5, 1.8],
            display_texts=["新句子一。", "新句子二。"],
        )
        self.assertEqual("新句子一。", rebuilt[1].text)
        self.assertAlmostEqual(4.509, rebuilt[1].start)
        self.assertAlmostEqual(7.009, rebuilt[1].end)
        self.assertAlmostEqual(21.792, rebuilt[-1].start)

    def test_rebuild_keeps_replacement_as_one_exact_interval(self) -> None:
        """Never split a generated replacement duration by character count."""
        rebuilt = rebuild_subtitle_timeline(
            subtitles=self.subtitles,
            requests=self.requests[:1],
            generated_durations=[2.5],
            display_texts=["新句子一。"],
        )

        replacement_items = [
            item for item in rebuilt if item.text.startswith("新句子")
        ]
        self.assertEqual(
            [SubtitleItem(4.509, 7.009, "新句子一。")],
            replacement_items,
        )

    def test_rebuild_rejects_mismatched_generated_results(self) -> None:
        """Reject generated duration arrays that do not match requests."""
        with self.assertRaisesRegex(ValueError, "one duration"):
            rebuild_subtitle_timeline(
                subtitles=self.subtitles,
                requests=self.requests,
                generated_durations=[2.5],
                display_texts=["one", "two"],
            )


class CliModeTests(unittest.TestCase):
    """Verify full synthesis and regeneration mode selection."""

    def test_resolve_cli_mode_preserves_text_mode(self) -> None:
        """Select synthesis mode when only text is provided."""
        self.assertEqual(
            "synthesis",
            resolve_cli_mode("hello", None, None, None, None, None),
        )

    def test_resolve_cli_mode_accepts_complete_regeneration_mode(self) -> None:
        """Select regeneration mode for all required source inputs."""
        self.assertEqual(
            "regeneration",
            resolve_cli_mode(
                None,
                "source.mp3",
                "source.srt",
                '[["00:00:01.000","00:00:02.000","new",1.0]]',
                "output.srt",
                None,
            ),
        )

    def test_resolve_cli_mode_rejects_mixed_modes(self) -> None:
        """Reject text together with regeneration inputs."""
        with self.assertRaisesRegex(ValueError, "cannot be used together"):
            resolve_cli_mode(
                "hello",
                "source.mp3",
                "source.srt",
                "[]",
                "output.srt",
                None,
            )

    def test_resolve_cli_mode_requires_subtitle_output(self) -> None:
        """Require at least one rebuilt subtitle output."""
        with self.assertRaisesRegex(ValueError, "subtitle output"):
            resolve_cli_mode(None, "source.mp3", "source.srt", "[]", None, None)


class PathValidationTests(unittest.TestCase):
    """Verify that source and output files are protected before inference."""

    @staticmethod
    def create_source_files(temp_dir: str) -> tuple[Path, Path]:
        """Create minimal files sufficient for path-only validation."""
        source_audio = Path(temp_dir) / "source.mp3"
        source_audio.write_bytes(b"path validation only")
        source_subtitle = Path(temp_dir) / "source.srt"
        source_subtitle.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nold\n",
            encoding="utf-8",
        )
        return source_audio, source_subtitle

    def test_validate_paths_rejects_existing_output(self) -> None:
        """Refuse to overwrite an existing regeneration output."""
        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio, source_subtitle = self.create_source_files(temp_dir)
            output_audio = Path(temp_dir) / "output.mp3"
            output_audio.write_bytes(b"existing")
            options = RegenerationOptions(
                source_audio=str(source_audio),
                source_subtitle=str(source_subtitle),
                output_audio=str(output_audio),
                output_srt=str(Path(temp_dir) / "output.srt"),
                output_json=None,
            )
            with self.assertRaisesRegex(ValueError, "already exists"):
                validate_regeneration_paths(options)

    def test_validate_paths_rejects_source_output_collision(self) -> None:
        """Refuse to publish audio over the source MP3."""
        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio, source_subtitle = self.create_source_files(temp_dir)
            options = RegenerationOptions(
                source_audio=str(source_audio),
                source_subtitle=str(source_subtitle),
                output_audio=str(source_audio),
                output_srt=str(Path(temp_dir) / "output.srt"),
                output_json=None,
            )
            with self.assertRaisesRegex(ValueError, "must not match"):
                validate_regeneration_paths(options)

    def test_save_debug_segment_writes_audio_and_metadata(self) -> None:
        """Save a generated segment and its identifying metadata."""
        from audio_segment_regenerator import _save_debug_segment

        with tempfile.TemporaryDirectory() as temp_dir:
            segment_path = Path(temp_dir) / "generated.wav"
            segment_path.write_bytes(b"wav placeholder")
            debug_dir = Path(temp_dir) / "debug"
            options = RegenerationOptions(
                source_audio=str(Path(temp_dir) / "source.mp3"),
                source_subtitle=str(Path(temp_dir) / "source.srt"),
                output_audio=str(Path(temp_dir) / "output.mp3"),
                output_srt=str(Path(temp_dir) / "output.srt"),
                output_json=None,
                debug_segments_dir=str(debug_dir),
            )
            request = ReplacementRequest(1.0, 2.0, "遇", 1.2)
            _save_debug_segment(options, 1, request, str(segment_path))

            self.assertEqual(
                b"wav placeholder",
                (debug_dir / "replacement_001.wav").read_bytes(),
            )
            metadata = json.loads(
                (debug_dir / "replacement_001.json").read_text(encoding="utf-8")
            )
            self.assertEqual(1.2, metadata["speechSpeed"])
            self.assertEqual("replacement_001.wav", metadata["audio_file"])


class AudioRegenerationTests(unittest.TestCase):
    """Verify real waveform splicing without initializing IndexTTS2."""

    @staticmethod
    def cleaner(text: str) -> str:
        """Return replacement display text unchanged for orchestration tests."""
        return text

    def test_regenerate_splices_clip_and_writes_matching_subtitles(self) -> None:
        """Replace one second with two seconds and shift the following subtitle."""
        import torch
        import torchaudio

        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio = Path(temp_dir) / "source.mp3"
            source_subtitle = Path(temp_dir) / "source.srt"
            output_audio = Path(temp_dir) / "output.mp3"
            output_srt = Path(temp_dir) / "output.srt"
            output_json = Path(temp_dir) / "output.json"
            source_waveform = torch.zeros(2, 16000 * 4, dtype=torch.float32)
            torchaudio.save(str(source_audio), source_waveform, 16000)
            source_audio_bytes = source_audio.read_bytes()
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nold\n\n"
                "2\n00:00:01,000 --> 00:00:04,000\ntail\n",
                encoding="utf-8",
            )

            def fake_segment_generator(
                request: ReplacementRequest, output_path: str
            ) -> None:
                """Write a two-second mono WAV as a deterministic TTS substitute."""
                self.assertEqual("new", request.text)
                self.assertAlmostEqual(1.25, request.speech_speed)
                waveform = torch.ones(1, 22050 * 2, dtype=torch.float32) * 0.01
                torchaudio.save(output_path, waveform, 22050)

            result = regenerate_audio_segments(
                options=RegenerationOptions(
                    source_audio=str(source_audio),
                    source_subtitle=str(source_subtitle),
                    output_audio=str(output_audio),
                    output_srt=str(output_srt),
                    output_json=str(output_json),
                ),
                requests=[ReplacementRequest(0.0, 1.0, "new", 1.25)],
                segment_generator=fake_segment_generator,
                subtitle_cleaner=self.cleaner,
            )

            payload = json.loads(output_json.read_text(encoding="utf-8"))
            self.assertTrue(output_audio.is_file())
            self.assertEqual(source_audio_bytes, source_audio.read_bytes())
            self.assertAlmostEqual(5.0, result.total_seconds, delta=0.1)
            self.assertEqual(16000, payload["sample_rate"])
            self.assertEqual("new", payload["sentences"][0]["text"])
            self.assertAlmostEqual(2.0, payload["sentences"][1]["start"], places=3)
            self.assertIn(
                "00:00:02,000 --> 00:00:05,000",
                output_srt.read_text(encoding="utf-8"),
            )

    def test_generator_failure_does_not_publish_outputs(self) -> None:
        """Leave no formal output when replacement synthesis raises an error."""
        import torch
        import torchaudio

        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio = Path(temp_dir) / "source.mp3"
            source_subtitle = Path(temp_dir) / "source.srt"
            output_audio = Path(temp_dir) / "output.mp3"
            output_srt = Path(temp_dir) / "output.srt"
            torchaudio.save(
                str(source_audio),
                torch.zeros(1, 22050, dtype=torch.float32),
                22050,
            )
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nold\n",
                encoding="utf-8",
            )

            def failing_generator(
                request: ReplacementRequest, output_path: str
            ) -> None:
                """Simulate a TTS inference failure before writing a segment."""
                del request, output_path
                raise RuntimeError("synthetic failure")

            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                regenerate_audio_segments(
                    options=RegenerationOptions(
                        source_audio=str(source_audio),
                        source_subtitle=str(source_subtitle),
                        output_audio=str(output_audio),
                        output_srt=str(output_srt),
                        output_json=None,
                    ),
                    requests=[ReplacementRequest(0.0, 1.0, "new", 1.0)],
                    segment_generator=failing_generator,
                    subtitle_cleaner=self.cleaner,
                )
            self.assertFalse(output_audio.exists())
            self.assertFalse(output_srt.exists())


if __name__ == "__main__":
    unittest.main()
