"""Offline unit tests for the production-CLI upgrade checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import validate_tts_upgrade as checks


class UpgradeChecks(unittest.TestCase):
    """Exercise acceptance failures without loading any model or contacting a GPU."""

    def setUp(self):
        """Prepare a local four-cue fixture."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [
            dict(start=i, end=i + 1, text=text) for i, text in enumerate("甲乙丙丁")
        ]
        self.source = dict(
            sentences=self.rows,
            total_seconds=4,
            sample_rate=24000,
            audio_file="audio.mp3",
        )

    def test_cases(self):
        """Select only the required source and explicitly chosen cases."""
        self.assertEqual(
            ["A01_voice01", "A07_single", "A07_multi", "A07_split"],
            [j.name for j in checks.plan("A07")],
        )
        self.assertEqual(2, len(checks.plan("A02")))
        self.assertEqual(9, len({job.name[:3] for job in checks.plan(checks.ALL)}))
        with self.assertRaises(ValueError):
            checks.plan("A10")

    def test_commands(self):
        """Ensure segment speed is in JSON and the entire source is never resent."""
        for job in checks.plan("A07,A08"):
            args = checks.command(job, self.root, self.root, self.source)
            self.assertIn("--fp16", args)
            self.assertIn("voice_01.wav", args[args.index("-v") + 1])
            if job.name.startswith("A07"):
                self.assertNotIn("--speed", args)
                self.assertNotIn("-t", args)
                payload = json.loads(args[args.index("--regenerate_segments") + 1])
                self.assertEqual("00:00:00.000", payload[0][0])
                if job.name == "A07_multi":
                    self.assertIsInstance(payload[0][2], list)
                if job.name == "A07_split":
                    self.assertEqual([0.8, 1.2], [r[3] for r in payload])
            else:
                self.assertIn("-t", args)
                self.assertNotIn("--source_audio", args)

    def test_srt(self):
        """Reject missing, reordered, contaminated and drifting subtitle cues."""
        srt = "".join(
            f"{i + 1}\n00:00:0{i},000 --> 00:00:0{i + 1},000\n{text}\n\n"
            for i, text in enumerate("甲乙丙丁")
        )
        checks.validate_cues(self.rows, srt, 4)
        for invalid in (
            "",
            srt.replace("甲", "乙"),
            srt.replace("01,000", "01,020"),
            srt.replace("甲", "[pause:1]"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                checks.validate_cues(self.rows, invalid, 4)
        with self.assertRaises(ValueError):
            checks.validate_cues(self.rows, srt, 3.5)
        self.rows[0]["text"] = "[connect:甲]"
        with self.assertRaises(ValueError):
            checks.validate_cues(self.rows, srt.replace("甲", "[connect:甲]"), 4)

    def test_delta(self):
        """Match retained cues to cumulative sample deltas, not whole-track scaling."""
        job = checks.plan("A07")[1]
        rows = [dict(start=0, end=1.25, text=job.edits[0][1])]
        rows += [
            dict(start=r["start"] + 0.25, end=r["end"] + 0.25, text=r["text"])
            for r in self.rows[1:]
        ]
        edited = dict(
            self.source,
            sentences=rows,
            total_seconds=4.25,
            regeneration_groups=[
                dict(
                    sentence_ids=[1],
                    generated_samples=30360,
                    left_overlap_samples=0,
                    right_overlap_samples=360,
                    delta_samples=6000,
                )
            ],
        )
        checks.validate_edit(job, self.source, edited)
        rows[1]["start"] += 0.03
        with self.assertRaises(ValueError):
            checks.validate_edit(job, self.source, edited)

    def test_wrong_overlap_delta_and_replacement_window(self):
        """Reject a forged zero delta independently of a tiny displaced cue."""
        job = checks.plan("A07")[1]
        group = dict(
            sentence_ids=[1],
            generated_samples=24000,
            left_overlap_samples=0,
            right_overlap_samples=360,
            delta_samples=0,
        )
        rows = [dict(start=0.75, end=0.76, text=job.edits[0][1]), *self.rows[1:]]
        edited = dict(self.source, sentences=rows, regeneration_groups=[group])
        with self.assertRaisesRegex(ValueError, "delta"):
            checks.validate_edit(job, self.source, edited)
        group["generated_samples"] = 24360
        with self.assertRaisesRegex(ValueError, "Replacement"):
            checks.validate_edit(job, self.source, edited)
        rows[0].update(start=0, end=1)
        checks.validate_edit(job, self.source, edited)
        rows[0]["end"] = 0.76
        with self.assertRaisesRegex(ValueError, "Replacement"):
            checks.validate_edit(job, self.source, edited)

    def test_multi_and_split_windows(self):
        """Validate contiguous multi-cue timing and cumulative shifts at two edits."""
        multi, split = checks.plan("A07")[2:]
        group = dict(
            sentence_ids=[1, 2],
            generated_samples=48360,
            left_overlap_samples=0,
            right_overlap_samples=360,
            delta_samples=0,
        )
        a, b = multi.edits[0][1]
        rows = [
            dict(start=0, end=0.75, text=a),
            dict(start=0.75, end=2, text=b),
            *self.rows[2:],
        ]
        edited = dict(self.source, sentences=rows, regeneration_groups=[group])
        checks.validate_edit(multi, self.source, edited)
        rows[1]["start"] = 0.85
        with self.assertRaises(ValueError):
            checks.validate_edit(multi, self.source, edited)
        rows = [
            dict(start=start, end=end, text=text)
            for start, end, text in [
                (0, 1.25, split.edits[0][1]),
                (1.25, 2.25, "乙"),
                (2.25, 3, split.edits[1][1]),
                (3, 4, "丁"),
            ]
        ]
        groups = [
            dict(group, sentence_ids=[1], generated_samples=30360, delta_samples=6000),
            dict(
                group,
                sentence_ids=[3],
                generated_samples=18720,
                left_overlap_samples=360,
                delta_samples=-6000,
            ),
        ]
        edited = dict(self.source, sentences=rows, regeneration_groups=groups)
        checks.validate_edit(split, self.source, edited)
        rows[2]["start"] = 2.5
        with self.assertRaises(ValueError):
            checks.validate_edit(split, self.source, edited)

    def test_retained_audio(self):
        """Compare independently encoded splice bytes and reject modified output."""
        import torch
        import torchaudio
        from tools.tts_upgrade_splice import check_splice

        original = self.root / "old.mp3"
        edited = self.root / "new.mp3"
        rate = 24000
        torchaudio.save(
            str(original),
            torch.sin(torch.arange(rate * 2) * 0.1).view(1, -1) * 0.2,
            rate,
        )
        audio, _ = torchaudio.load(str(original))
        wav = torch.zeros(1, 30000)
        torchaudio.save(str(self.root / "replacement_001.wav"), wav, rate)
        cues = [dict(start=0, end=1)]
        groups = [
            dict(
                sentence_ids=[1],
                generated_samples=30000,
                delta_samples=6000,
                left_overlap_samples=0,
                right_overlap_samples=0,
            )
        ]
        rendered = torch.cat((wav, audio[:, 24000:]), dim=1)
        torchaudio.save(str(edited), rendered, rate)
        report = check_splice(original, edited, self.root, cues, groups)
        self.assertEqual(report["samples"], 24000)
        rendered[:, 31000:43000] = 0
        torchaudio.save(str(edited), rendered, rate)
        with self.assertRaisesRegex(ValueError, "Re-encoded reference"):
            check_splice(original, edited, self.root, cues, groups)

    def test_negative(self):
        """A missing model, successful exit or leaked output cannot pass A09."""
        checks.validate_failure(self.root, 2, "expected", "error: expected")
        for code, log in [(0, "expected"), (1, "unrelated failure")]:
            with self.assertRaises(ValueError):
                checks.validate_failure(self.root, code, "expected", log)
        (self.root / "audio.json").write_text("{}")
        with self.assertRaises(ValueError):
            checks.validate_failure(self.root, 2, "expected", "error: expected")

    def test_failure_is_recorded(self):
        """Continue unrelated cases, persist a failing report and refuse output reuse."""
        for name in ("voice_01.wav", "voice_02.wav"):
            (self.root / name).write_bytes(name.encode())
        dest = self.root / "run"
        with patch.object(checks, "invoke", side_effect=OSError("no CLI")):
            self.assertEqual(1, checks.run(self.root, dest, "A01"))
            with self.assertRaises(FileExistsError):
                checks.run(self.root, dest, "A01")
        data = json.loads((dest / "results.json").read_text())
        self.assertEqual(2, len(data["results"]))
        self.assertTrue(all("no CLI" in r["error"] for r in data["results"]))

    def test_candidate_count(self):
        """A selected original and its edited variant still count as one candidate."""
        evidence = {
            "selectedCandidateIndex": 1,
            "selectedVersion": "original",
            "speechSpeed": 1.0,
            "connectSpans": [{"text": "课程门户首页"}],
            "candidates": [
                {
                    "candidateIndex": 1,
                    "version": v,
                    "accepted": True,
                    "score": [0, 0, 10, 50, 0, 1, int(v == "processed")],
                    "gaps": [
                        dict(leftText=a, rightText=b, rawGapMs=10, perceivedGapMs=10)
                        for a, b in zip("课程门户首页", "程门户首页")
                    ],
                }
                for v in ("original", "processed")
            ],
        }
        (self.root / "selection.json").write_text(json.dumps(evidence))
        jobs = checks.plan("A03")
        scores = checks.validate_selection(self.root, jobs[0])
        self.assertEqual(10, scores[0]["score"][2])
        evidence["candidates"][0]["gaps"][0]["rawGapMs"] = 100
        (self.root / "selection.json").write_text(json.dumps(evidence))
        with self.assertRaises(ValueError):
            checks.validate_selection(self.root, jobs[0])
        with self.assertRaises(ValueError):
            checks.validate_selection(self.root, jobs[1])

    def test_network_guard(self):
        """Exercise the child-only hook with a synthetic event and no socket I/O."""
        args = [
            checks.sys.executable,
            "-B",
            "-c",
            'import sys; sys.audit("socket.connect", None, ("127.0.0.1", 9999))',
        ]
        with patch.object(checks.shutil, "which", return_value=None):
            self.assertNotEqual(0, checks.invoke(args, self.root, {}))
        self.assertIn(
            "Offline upgrade checks prohibit", (self.root / "cli.log").read_text()
        )

    def test_swallowed_network_attempt_is_visible(self):
        """A library catching its socket error must not produce a passing result."""
        code = (
            'import sys\ntry: sys.audit("socket.connect",None,("127.0.0.1",9999))'
            "\nexcept PermissionError: pass"
        )
        with patch.object(checks.shutil, "which", return_value=None):
            with self.assertRaisesRegex(ValueError, "network attempt"):
                checks.invoke([checks.sys.executable, "-B", "-c", code], self.root, {})

    def test_source_mutation(self):
        """A damaged voice must invalidate an otherwise expected rejection."""
        for name in ("voice_01.wav", "voice_02.wav"):
            (self.root / name).write_bytes(name.encode())

        def corrupt(args, folder, record):
            """Simulate a process accidentally writing its input voice."""
            (self.root / "voice_01.wav").write_bytes(b"modified")
            return 0

        dest = self.root / "corrupt"
        with patch.object(checks, "invoke", side_effect=corrupt):
            self.assertEqual(1, checks.run(self.root, dest, "A01"))
        report = json.loads((dest / "results.json").read_text())
        self.assertIn("artifact changed", report["results"][0]["error"])

    def test_timing_metrics(self):
        """Use sample counts to distinguish 0.8x from an unchanged or double stretch."""
        job = checks.plan("A05")[1]
        log = """
>> [timing-debug] generated_action=1 samples=96000 sample_rate=24000 duration=4.000 active_start=0.100
>> [timing-debug] coherent_group=1 model_start=0.000 model_end=4.000 current_time=0.000 subtitle_units=2
>> [timing-debug] coherent_group=1 raw_first_start=0.000 raw_first_end=2.000 raw_last_start=2.000 raw_last_end=4.000 leading_interval=0.000
>> WhisperX aligned coherent group 1 with 5 characters
>> [timing-debug] output_before_padding audio_duration=5.000 leading_silence=0.300 trailing_silence=0.300 first_subtitle_start=0.000 last_subtitle_end=5.000
>> [timing-debug] output_after_padding audio_duration=5.600 leading_silence=0.300 trailing_silence=0.300 first_subtitle_start=0.300 last_subtitle_end=5.250
"""
        result = dict(
            total_seconds=5.6,
            sample_rate=24000,
            sentences=[dict(start=0.3, end=2.75), dict(start=2.75, end=5.25)],
        )
        record = {}
        checks.verify_metrics(job, result, log, record)
        self.assertAlmostEqual(0.8, record["timing"][0]["speed"])
        self.assertAlmostEqual(0.05, record["timing"][0]["offset_seconds"])
        self.assertEqual(1, record["alignment"]["aligned"])
        for invalid in (
            "",
            log.replace("samples=96000", "samples=120000"),
            log.replace("audio_duration=5.600", "audio_duration=5.300"),
            log.replace("last_subtitle_end=5.250", "last_subtitle_end=5.200"),
            log.replace("raw_last_end=4.000", "raw_last_end=3.000"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                checks.verify_metrics(job, result, invalid, {})
        fallback = log.replace(
            "aligned coherent group 1 with 5 characters",
            "alignment fallback for group 1: missing interpreter",
        )
        with self.assertRaises(ValueError):
            checks.verify_metrics(job, result, fallback, record)
        self.assertEqual(1, record["alignment"]["weighted"])
        self.assertEqual(1, record["alignment"]["failed"])

    def test_automatic_offset(self):
        """Reject an applied offset inconsistent with measured leading activity."""
        job = checks.plan("A01")[0]
        log = """
>> [timing-debug] generated_action=1 samples=96000 sample_rate=24000 duration=4.000 active_start=0.100
>> [timing-debug] coherent_group=1 model_start=0.000 model_end=4.000 current_time=0.000 subtitle_units=2
>> [timing-debug] coherent_group=1 raw_first_start=0.000 raw_first_end=2.000 raw_last_start=2.000 raw_last_end=4.000 leading_interval=0.000
>> WhisperX aligned coherent group 1 with 5 characters
>> [timing-debug] output_before_padding audio_duration=4.000 leading_silence=0.300 trailing_silence=0.300 first_subtitle_start=0.000 last_subtitle_end=4.000
>> [timing-debug] output_after_padding audio_duration=4.600 leading_silence=0.300 trailing_silence=0.300 first_subtitle_start=0.300 last_subtitle_end=4.200
"""
        result = dict(
            total_seconds=4.6,
            sample_rate=24000,
            sentences=[dict(start=0.3, end=2.2), dict(start=2.2, end=4.2)],
        )
        checks.verify_metrics(job, result, log, {})
        with self.assertRaises(ValueError):
            checks.verify_metrics(
                job, result, log.replace("active_start=0.100", "active_start=0.000"), {}
            )

    def test_segment_timing(self):
        """Read replacement timing from actual generated_samples, not unscaled debug output."""
        job = checks.plan("A07")[2]
        result = dict(
            self.source,
            regeneration_groups=[
                dict(
                    sentence_ids=[1, 2],
                    generated_samples=24000,
                    timing_method="whisperx_alignment",
                )
            ],
        )
        log = """
>> [timing-debug] generated_action=1 samples=24000 sample_rate=24000 duration=1.000 active_start=0.100
>> [timing-debug] output_before_padding audio_duration=1.000 leading_silence=0.000 trailing_silence=0.000 first_subtitle_start=unavailable last_subtitle_end=unavailable
>> [timing-debug] output_after_padding audio_duration=1.000 leading_silence=0.000 trailing_silence=0.000 first_subtitle_start=unavailable last_subtitle_end=unavailable
"""
        record = {}
        checks.verify_metrics(job, result, log, record)
        result["regeneration_groups"][0]["timing_method"] = (
            "pronunciation_weight_fallback"
        )
        with self.assertRaises(ValueError):
            checks.verify_metrics(job, result, log, record)
        self.assertEqual(1, record["alignment"]["weighted"])

    def test_read_only_recheck(self):
        """Recheck a recorded failure case, never mutate or trust the previous verdict."""
        case = self.root / "A09_count"
        case.mkdir()
        report = self.root / "results.json"
        report.write_text(
            json.dumps({"results": [dict(name=case.name, exit_code=2, passed=True)]})
        )
        log = case / "cli.log"
        log.write_text("candidate count must be between 1 and 5")
        before = checks.digest([report, log])
        with patch.object(
            checks, "invoke", side_effect=AssertionError("must not infer")
        ):
            self.assertTrue(checks.recheck(self.root)["passed"])
            self.assertEqual(before, checks.digest([report, log]))
            log.write_text("missing runtime")
            self.assertFalse(checks.recheck(self.root)["passed"])
        self.assertEqual(before[str(report)], checks.digest([report])[str(report)])
