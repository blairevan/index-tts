"""Tests for subtitle-aligned audio segment regeneration."""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audio_segment_regenerator import (
    GeneratedReplacementSet,
    RegenerationOptions,
    ReplacementRequest,
    SubtitleItem,
    _build_splice_assembly,
    _publish_outputs,
    _rebuild_regeneration_subtitles,
    build_weighted_sentence_timings,
    SentenceTiming,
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

    def test_weighted_timings_close_over_the_crossfade_window(self) -> None:
        """Allocate multi-sentence fallback timing without overlapping source audio."""
        timings = build_weighted_sentence_timings(
            ["第一句。", "第二句！"],
            generated_samples=1000,
            left_overlap_samples=15,
            right_overlap_samples=15,
        )
        self.assertEqual(15, timings[0].start_sample)
        self.assertEqual(985, timings[-1].end_sample)
        self.assertEqual(timings[0].end_sample, timings[1].start_sample)

    def test_adjacent_replacements_count_shared_overlap_once(self) -> None:
        """Keep tail offset equal to the exact adjacent-piece assembly duration."""
        import torch

        sample_rate = 16000
        subtitles = [
            SubtitleItem(0.0, 1.0, "旧一。"),
            SubtitleItem(1.0, 2.0, "旧二。"),
            SubtitleItem(2.0, 4.0, "尾部。"),
        ]
        requests = [
            ReplacementRequest(0.0, 1.0, "新一。", 1.0),
            ReplacementRequest(1.0, 2.0, "新二。", 1.0),
        ]
        generated = GeneratedReplacementSet(
            waveforms=(torch.ones(1, sample_rate), torch.ones(1, sample_rate)),
            sentence_texts=(("新一。",), ("新二。",)),
            segment_paths=("replacement_1.wav", "replacement_2.wav"),
        )
        assembly = _build_splice_assembly(
            torch.zeros(1, sample_rate * 4),
            sample_rate,
            requests,
            generated,
        )

        rebuilt, metadata = _rebuild_regeneration_subtitles(
            subtitles,
            requests,
            generated,
            assembly,
            sample_rate,
            None,
        )

        tail_samples = round((rebuilt[-1].end - rebuilt[-1].start) * sample_rate)
        self.assertEqual(
            assembly.final_waveform.shape[-1] - tail_samples,
            round(rebuilt[-1].start * sample_rate),
        )
        self.assertEqual(
            -480,
            sum(int(group["delta_samples"]) for group in metadata),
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


class PublicationTests(unittest.TestCase):
    """Verify per-artifact atomic visibility and in-process rollback."""

    def test_publish_stages_in_destination_directory_before_replace(self) -> None:
        """Keep the formal path absent until its same-directory atomic replace."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            temporary_output = root / "temporary.mp3"
            destination = root / "published" / "output.mp3"
            temporary_output.write_bytes(b"complete audio")
            real_replace = os.replace
            replaced_sources: list[Path] = []

            def observing_replace(source: str | Path, target: str | Path) -> None:
                """Record staging location and perform the real atomic replace."""
                source_path = Path(source)
                target_path = Path(target)
                self.assertFalse(target_path.exists())
                self.assertEqual(target_path.parent, source_path.parent)
                replaced_sources.append(source_path)
                real_replace(source_path, target_path)

            with patch(
                "audio_segment_regenerator.os.replace",
                side_effect=observing_replace,
            ):
                _publish_outputs({str(destination): str(temporary_output)})

            self.assertEqual(1, len(replaced_sources))
            self.assertEqual(b"complete audio", destination.read_bytes())
            self.assertFalse(temporary_output.exists())
            self.assertEqual([], list(destination.parent.glob(".output.mp3.*.tmp")))

    def test_full_synthesis_restores_previous_set_on_interrupted_write(self) -> None:
        """A failure on the last output must restore both already replaced files."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {}
            for ext in ("mp3", "srt", "json"):
                target, source = root / f"track.{ext}", root / f"new.{ext}"
                target.write_text("old " + ext)
                source.write_text("new " + ext)
                files[str(target)] = str(source)
            replace = os.replace

            def interrupt(source, target):
                """Reject only the final publish, allowing restoration."""
                if Path(target).suffix == ".json":
                    raise OSError("publication interrupted")
                replace(source, target)

            with patch("audio_segment_regenerator.os.replace", side_effect=interrupt):
                with self.assertRaisesRegex(OSError, "publication interrupted"):
                    _publish_outputs(files, replace_existing=True)
            for path in map(Path, files):
                self.assertEqual(path.read_text(), "old " + path.suffix[1:])
            self.assertFalse(list(root.glob("*.bak")))
            self.assertFalse(list(root.glob(".*.tmp")))

    def test_interrupt_after_successful_rename_restores_output(self) -> None:
        """Cover interruption between a successful rename and Python control return."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp3"
            destination = root / "target.mp3"
            replace = os.replace

            def interrupt_after_replace(staged, target):
                """Allow the first rename and raise before the caller resumes."""
                replace(staged, target)
                if Path(staged).suffix == ".tmp":
                    raise KeyboardInterrupt

            for existing in (False, True):
                source.write_bytes(b"new")
                if existing:
                    destination.write_bytes(b"old")
                with (
                    self.subTest(existing=existing),
                    patch(
                        "audio_segment_regenerator.os.replace",
                        side_effect=interrupt_after_replace,
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    _publish_outputs(
                        {str(destination): str(source)}, replace_existing=existing
                    )
                self.assertEqual(existing, destination.exists())
                if existing:
                    self.assertEqual(destination.read_bytes(), b"old")

    def test_later_replace_failure_rolls_back_outputs_and_staging(self) -> None:
        """Remove earlier publications and every staging file after later failure."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_temporary = root / "temporary.mp3"
            second_temporary = root / "temporary.srt"
            first_destination = root / "audio" / "output.mp3"
            second_destination = root / "subtitle" / "output.srt"
            first_temporary.write_bytes(b"complete audio")
            second_temporary.write_text("complete subtitle", encoding="utf-8")
            real_replace = os.replace
            replace_count = 0

            def failing_replace(source: str | Path, target: str | Path) -> None:
                """Publish the first artifact and fail before publishing the second."""
                nonlocal replace_count
                replace_count += 1
                if replace_count == 2:
                    raise OSError("synthetic replace failure")
                real_replace(source, target)

            with patch(
                "audio_segment_regenerator.os.replace",
                side_effect=failing_replace,
            ):
                with self.assertRaisesRegex(OSError, "synthetic replace failure"):
                    _publish_outputs(
                        {
                            str(first_destination): str(first_temporary),
                            str(second_destination): str(second_temporary),
                        }
                    )

            self.assertFalse(first_destination.exists())
            self.assertFalse(second_destination.exists())
            self.assertEqual([], list(root.rglob(".*.tmp")))

    @unittest.skipUnless(os.name == "posix", "requires POSIX mode semantics")
    def test_publish_preserves_source_artifact_mode(self) -> None:
        """Publish a destination with the readable mode of its source artifact."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            temporary_output = root / "temporary.mp3"
            destination = root / "published" / "output.mp3"
            temporary_output.write_bytes(b"complete audio")
            temporary_output.chmod(0o644)
            source_mode = stat.S_IMODE(temporary_output.stat().st_mode)

            _publish_outputs({str(destination): str(temporary_output)})

            self.assertEqual(source_mode, stat.S_IMODE(destination.stat().st_mode))


class AudioRegenerationTests(unittest.TestCase):
    """Verify real waveform splicing without initializing IndexTTS2."""

    @staticmethod
    def cleaner(text: str) -> str:
        """Return replacement display text unchanged for orchestration tests."""
        return text

    def test_regenerate_preserves_nested_group_splice_and_fallback_contract(self) -> None:
        """Characterize nested generation, retained pieces, fallback, and publication."""
        import torch
        import torchaudio

        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio = Path(temp_dir) / "source.mp3"
            source_subtitle = Path(temp_dir) / "source.srt"
            output_audio = Path(temp_dir) / "output.mp3"
            output_json = Path(temp_dir) / "output.json"
            debug_dir = Path(temp_dir) / "debug"
            torchaudio.save(str(source_audio), torch.zeros(1, 16000 * 5), 16000)
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n保留开头。\n\n"
                "2\n00:00:01,000 --> 00:00:02,000\n旧一。\n\n"
                "3\n00:00:02,000 --> 00:00:03,000\n旧二。\n\n"
                "4\n00:00:03,000 --> 00:00:05,000\n保留结尾。\n",
                encoding="utf-8",
            )
            nested_text = ["新一，", "新二。"]
            generated_requests: list[ReplacementRequest] = []

            def fake_generator(
                request: ReplacementRequest, output_path: str
            ) -> None:
                """Write one exact three-second clip without boundary padding."""
                generated_requests.append(request)
                torchaudio.save(
                    output_path,
                    torch.ones(1, 16000 * 3, dtype=torch.float32) * 0.01,
                    16000,
                )

            def failing_resolver(
                segment_path: str,
                text: str,
                sentence_texts: list[str] | tuple[str, ...],
                generated_samples: int,
                sample_rate: int,
            ) -> list[SentenceTiming]:
                """Force the weighted fallback used when WhisperX cannot align."""
                self.assertTrue(Path(segment_path).is_file())
                del text, sentence_texts, generated_samples, sample_rate
                raise RuntimeError("synthetic alignment failure")

            result = regenerate_audio_segments(
                options=RegenerationOptions(
                    source_audio=str(source_audio),
                    source_subtitle=str(source_subtitle),
                    output_audio=str(output_audio),
                    output_srt=None,
                    output_json=str(output_json),
                    debug_segments_dir=str(debug_dir),
                ),
                requests=[ReplacementRequest(1.0, 3.0, nested_text, 1.0)],
                segment_generator=fake_generator,
                subtitle_cleaner=self.cleaner,
                alignment_resolver=failing_resolver,
            )

            payload = json.loads(output_json.read_text(encoding="utf-8"))
            manifest = json.loads(
                (debug_dir / "splice_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                [nested_text],
                [request.text for request in generated_requests],
            )
            self.assertEqual(
                ["source", "replacement", "source"],
                [item["kind"] for item in manifest],
            )
            self.assertEqual(3.0, manifest[1]["duration"])
            self.assertEqual(
                "pronunciation_weight_fallback",
                payload["regeneration_groups"][0]["timing_method"],
            )
            self.assertEqual(
                15520,
                payload["regeneration_groups"][0]["delta_samples"],
            )
            self.assertEqual("保留开头。", payload["sentences"][0]["text"])
            self.assertEqual("保留结尾。", payload["sentences"][-1]["text"])
            self.assertAlmostEqual(3.97, payload["sentences"][-1]["start"], places=3)
            self.assertTrue(output_audio.is_file())
            self.assertAlmostEqual(5.97, result.total_seconds, delta=0.02)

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
            self.assertAlmostEqual(4.985, result.total_seconds, delta=0.02)
            self.assertEqual(16000, payload["sample_rate"])
            self.assertEqual("new", payload["sentences"][0]["text"])
            self.assertAlmostEqual(1.985, payload["sentences"][1]["start"], places=3)
            self.assertIn(
                "00:00:01,985 --> 00:00:04,985",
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

    def test_multi_sentence_group_uses_one_clip_and_weighted_sentence_boundaries(self) -> None:
        """Replace two source subtitles with one continuous generated group."""
        import torch
        import torchaudio

        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio = Path(temp_dir) / "source.mp3"
            source_subtitle = Path(temp_dir) / "source.srt"
            output_audio = Path(temp_dir) / "output.mp3"
            output_srt = Path(temp_dir) / "output.srt"
            torchaudio.save(
                str(source_audio), torch.zeros(1, 16000 * 4), 16000
            )
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n旧一。\n\n"
                "2\n00:00:01,000 --> 00:00:02,000\n旧二。\n\n"
                "3\n00:00:02,000 --> 00:00:04,000\n尾部。\n",
                encoding="utf-8",
            )
            calls: list[str] = []

            def fake_segment_generator(
                request: ReplacementRequest, output_path: str
            ) -> None:
                """Write one continuous clip for the complete source group."""
                calls.append(request.text)
                torchaudio.save(
                    output_path, torch.ones(1, 16000 * 2) * 0.01, 16000
                )

            regenerate_audio_segments(
                options=RegenerationOptions(
                    source_audio=str(source_audio),
                    source_subtitle=str(source_subtitle),
                    output_audio=str(output_audio),
                    output_srt=str(output_srt),
                    output_json=None,
                ),
                requests=[ReplacementRequest(0.0, 2.0, "新一。新二。", 1.0)],
                segment_generator=fake_segment_generator,
                subtitle_cleaner=self.cleaner,
            )
            self.assertEqual(["新一。新二。"], calls)
            output_text = output_srt.read_text(encoding="utf-8")
            self.assertIn("新一。", output_text)
            self.assertIn("新二。", output_text)
            self.assertIn("00:00:01,985 --> 00:00:03,985", output_text)

    def test_alignment_resolver_can_supply_multi_sentence_boundaries(self) -> None:
        """Use an injected alignment result while retaining overlap-window clipping."""
        import torch
        import torchaudio

        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio = Path(temp_dir) / "source.mp3"
            source_subtitle = Path(temp_dir) / "source.srt"
            output_audio = Path(temp_dir) / "output.mp3"
            output_json = Path(temp_dir) / "output.json"
            torchaudio.save(str(source_audio), torch.zeros(1, 32000), 16000)
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n旧一。\n\n"
                "2\n00:00:01,000 --> 00:00:02,000\n旧二。\n",
                encoding="utf-8",
            )

            def fake_generator(request: ReplacementRequest, output_path: str) -> None:
                """Write a deterministic replacement group."""
                del request
                torchaudio.save(output_path, torch.ones(1, 32000) * 0.01, 16000)

            def resolver(
                segment_path: str,
                text: str,
                sentence_texts: list[str] | tuple[str, ...],
                generated_samples: int,
                sample_rate: int,
            ) -> list[SentenceTiming]:
                """Return two deliberately uneven aligned sentence spans."""
                self.assertTrue(Path(segment_path).is_file())
                self.assertEqual("replacement_1.wav", Path(segment_path).name)
                self.assertEqual("新一。新二。", text)
                self.assertEqual(2, len(sentence_texts))
                self.assertEqual(32000, generated_samples)
                self.assertEqual(16000, sample_rate)
                return [SentenceTiming(0, 12000), SentenceTiming(12000, 32000)]

            regenerate_audio_segments(
                options=RegenerationOptions(
                    source_audio=str(source_audio),
                    source_subtitle=str(source_subtitle),
                    output_audio=str(output_audio),
                    output_srt=None,
                    output_json=str(output_json),
                ),
                requests=[ReplacementRequest(0.0, 2.0, "新一。新二。", 1.0)],
                segment_generator=fake_generator,
                subtitle_cleaner=self.cleaner,
                alignment_resolver=resolver,
            )
            metadata = json.loads(output_json.read_text(encoding="utf-8"))[
                "regeneration_groups"
            ][0]
            self.assertEqual("whisperx_alignment", metadata["timing_method"])

    def test_generated_replacement_set_rejects_mismatched_segment_paths(self) -> None:
        """Require one retained WAV path for each replacement waveform."""
        import torch

        with self.assertRaisesRegex(ValueError, "segment path"):
            GeneratedReplacementSet(
                waveforms=(torch.ones(1, 10),),
                sentence_texts=(("新句。",),),
                segment_paths=(),
            )

    def test_alignment_resolver_type_error_is_not_silently_swallowed(self) -> None:
        """Let programming errors escape instead of using timing fallback."""
        import torch
        import torchaudio

        with tempfile.TemporaryDirectory() as temp_dir:
            source_audio = Path(temp_dir) / "source.mp3"
            source_subtitle = Path(temp_dir) / "source.srt"
            output_audio = Path(temp_dir) / "output.mp3"
            torchaudio.save(str(source_audio), torch.zeros(1, 32000), 16000)
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n旧一。\n\n"
                "2\n00:00:01,000 --> 00:00:02,000\n旧二。\n",
                encoding="utf-8",
            )

            def generator(_request: ReplacementRequest, output_path: str) -> None:
                """Write a deterministic multi-sentence replacement."""
                torchaudio.save(output_path, torch.ones(1, 32000), 16000)

            def broken_resolver(*_args) -> list[SentenceTiming]:
                """Represent a programming error that must remain visible."""
                raise TypeError("resolver signature bug")

            with self.assertRaisesRegex(TypeError, "resolver signature bug"):
                regenerate_audio_segments(
                    options=RegenerationOptions(
                        source_audio=str(source_audio),
                        source_subtitle=str(source_subtitle),
                        output_audio=str(output_audio),
                        output_srt=str(Path(temp_dir) / "output.srt"),
                        output_json=None,
                    ),
                    requests=[
                        ReplacementRequest(0.0, 2.0, "新一。新二。", 1.0)
                    ],
                    segment_generator=generator,
                    subtitle_cleaner=self.cleaner,
                    alignment_resolver=broken_resolver,
                )


if __name__ == "__main__":
    unittest.main()
