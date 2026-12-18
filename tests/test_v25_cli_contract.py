"""Run the 2.5 adapter and CLI with deterministic acoustic model outputs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
import torchaudio

import cli_v2
from connect_markup import ForcedSegment
from indextts.infer_v2_5 import IndexTTS2


class AdapterTests(unittest.TestCase):
    """Check real WAV and timestamp handling without GPU model files."""

    def setUp(self):
        """Provide one known second per generation and explicit text IDs."""
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.model = IndexTTS2.__new__(IndexTTS2)
        self.model.dtype = torch.float32
        self.model.device = torch.device("cpu")
        self.model.tokenizer = Mock(capacity=600)
        self.model.tokenizer.encode_segment.return_value = (7, 9)
        self.model._reference = Mock()
        self.model._emotion_embedding = Mock()
        self.model._mix = Mock()
        self.model._candidate = Mock(return_value=torch.full((1, 22050), 500.0))

    def test_preencoded_long_group_consumed_once(self):
        """Forced text longer than 40 characters must survive small GPU memory."""
        text = "课程" * 31
        group = ForcedSegment(text, text, (), token_ids=(1, 2, 3))
        path = str(self.root / "out.wav")
        with patch("torch.cuda.mem_get_info", return_value=(2**30, 4 * 2**30)):
            output, stamps = self.model.infer(
                "voice.wav",
                text,
                path,
                presegmented_segments=[group],
                return_timestamps=True,
            )
        self.assertEqual(output, path)
        self.assertEqual(stamps, [{"start": 0, "end": 1, "text": text}])
        self.model.tokenizer.encode_segment.assert_not_called()
        self.model._candidate.assert_called_once()
        self.assertIs(self.model._candidate.call_args.args[0], group)
        audio, rate = torchaudio.load(path)
        self.assertEqual((rate, audio.shape), (22050, (1, 22050)))

    def test_mp3_is_encoded_only_after_padding_and_speed(self):
        """Preserve an odd candidate length until the final lossy encode."""
        config = cli_v2.preload_runtime_config(
            ["--runtime_config", "configs/runtime.yaml.sample"]
        )
        parser = cli_v2.build_argument_parser(config)
        self.model._candidate.return_value = torch.full((1, 74881), 500.0)
        for speed in (1.0, 1.2):
            output = self.root / f"case-{speed}.mp3"
            args = parser.parse_args(
                [
                    "-v",
                    "voice.wav",
                    "-o",
                    str(output),
                    "-t",
                    "测试。",
                    "--speed",
                    str(speed),
                ]
            )

            def pad(signal, rate, seconds):
                """Model exact silence lengths independently from other CLI test doubles."""
                return torch.nn.functional.pad(
                    signal, tuple(round(rate * s) for s in seconds)
                )

            with (
                patch.object(torchaudio, "save", wraps=torchaudio.save) as save,
                patch.object(cli_v2, "pad_waveform_boundaries", side_effect=pad),
            ):
                cli_v2.run_synthesis_mode(args, self.model, config)
            writes = [
                c.args[1].size(-1)
                for c in save.call_args_list
                if str(c.args[0]).endswith(".mp3")
            ]
            self.assertEqual(writes, [round(74881 / speed) + 13230])

    def test_text_emotion_preserves_reference_weight(self):
        """A calm or overconfident prediction must not eliminate the speaker mix."""
        self.model.qwen_emo = Mock()
        group = ForcedSegment("教学", "教学", (), token_ids=(2, 3))
        for values, alpha, expected in (
            ([0.0] * 7 + [1.0], 1.0, [0.0] * 7 + [0.5625]),
            ([0.0] * 7 + [1.0], 0.5, [0.0] * 7 + [0.2812]),
            ([0.0, 0.0, 1.0, 1.0] + [0.0] * 4, 1.0, [0.0, 0.0, 0.4, 0.4] + [0.0] * 4),
            ([1.0] * 8, 0.0, [0.0] * 8),
        ):
            self.model.qwen_emo.inference.return_value = dict(enumerate(values))
            self.model.infer(
                "speaker.wav",
                "教学",
                str(self.root / "test.wav"),
                presegmented_segments=[group],
                use_emo_text=True,
                emo_alpha=alpha,
            )
            self.assertEqual(self.model._mix.call_args.args[-1], expected)
        self.model.infer(
            "speaker.wav",
            "教学",
            str(self.root / "test.wav"),
            presegmented_segments=[group],
            emo_audio_prompt="reference.wav",
            emo_alpha=0.75,
        )
        self.assertEqual(self.model._mix.call_args.args[-2:], (0.75, None))
        self.assertEqual(self.model.qwen_emo.inference.call_count, 4)

    def test_invalid_offset_cannot_replace_published_files(self):
        """Reject malformed and out-of-bounds advances before publication."""
        config = cli_v2.preload_runtime_config(
            ["--runtime_config", "configs/runtime.yaml.sample"]
        )
        parser = cli_v2.build_argument_parser(config)
        audio, meta = self.root / "out.wav", self.root / "out.json"
        for offset in ("nan", "inf", "abc", "1100", "-500"):
            audio.write_bytes(b"old")
            meta.write_bytes(b"previous")
            with (
                self.subTest(offset=offset),
                self.assertRaises((ValueError, SystemExit)),
            ):
                args = parser.parse_args(
                    [
                        "-v",
                        "voice.wav",
                        "-o",
                        str(audio),
                        "-t",
                        "测试。",
                        "--json_subtitle",
                        str(meta),
                        "--leading_silence",
                        "0",
                        "--trailing_silence",
                        "0",
                        "--subtitle_offset",
                        offset,
                    ]
                )
                cli_v2.run_synthesis_mode(args, self.model, config)
            self.assertEqual(audio.read_bytes(), b"old")
            self.assertEqual(meta.read_bytes(), b"previous")

    def test_marked_multi_sentence_edit_aligns_spoken_words(self):
        """Keep alignment and display text separate on a real MP3 splice."""
        from whisperx_alignment import AlignedCharacter

        config = cli_v2.preload_runtime_config(
            ["--runtime_config", "configs/runtime.yaml.sample"]
        )
        audio, subs, out, metadata = [
            self.root / name for name in ("src.mp3", "src.srt", "out.mp3", "out.json")
        ]
        torchaudio.save(str(audio), torch.ones(1, 32000) * 0.02, 16000)
        subs.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n第一句。\n\n2\n00:00:01,000 --> 00:00:02,000\n第二句。\n"
        )
        request = [
            [
                "00:00:00.000",
                "00:00:02.000",
                ["[replace:傩|挪]舞。", "请[行|xing2]走。"],
                1.0,
            ]
        ]
        args = cli_v2.build_argument_parser(config).parse_args(
            [
                "-v",
                "voice.wav",
                "-o",
                str(out),
                "--json_subtitle",
                str(metadata),
                "--source_audio",
                str(audio),
                "--source_subtitle",
                str(subs),
                "--regenerate_segments",
                json.dumps(request),
            ]
        )
        self.model.tokenizer.lang = "zh"
        self.model.tokenizer.normalize_segment.side_effect = str.lower
        with patch.object(cli_v2.WhisperXAligner, "align") as align:
            align.return_value = tuple(
                AlignedCharacter(c, i / 8, (i + 1) / 8)
                for i, c in enumerate("挪舞请行走")
            )
            cli_v2.run_regeneration_mode(args, self.model, config)
            self.assertEqual(align.call_args.args[1], "挪舞请行走")
        data = json.loads(metadata.read_text())
        self.assertEqual([s["text"] for s in data["sentences"]], ["傩舞。", "请行走。"])
        self.assertEqual(
            data["regeneration_groups"][0]["timing_method"], "whisperx_alignment"
        )

    def test_optional_subtitles_and_manual_offset(self):
        """Pass the explicit advance through the CLI, with optional single or dual outputs."""
        config = cli_v2.preload_runtime_config(
            ["--runtime_config", "configs/runtime.yaml.sample"]
        )
        parser = cli_v2.build_argument_parser(config)
        for want_srt, want_json in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(srt=want_srt, metadata=want_json):
                name = self.root / f"out-{want_srt}-{want_json}"
                audio, srt, meta = (
                    name.with_suffix(ext) for ext in (".wav", ".srt", ".json")
                )
                opts = [
                    "-v",
                    "voice.wav",
                    "-o",
                    str(audio),
                    "-t",
                    "请[行|xing2]走。",
                    "--leading_silence",
                    "0",
                    "--trailing_silence",
                    "0",
                    "--subtitle_offset",
                    "50",
                ]
                if want_srt:
                    opts.extend(["--srt", str(srt)])
                if want_json:
                    opts.extend(["--json_subtitle", str(meta)])
                args = parser.parse_args(opts)
                cli_v2.run_synthesis_mode(args, self.model, config)
                self.assertEqual(
                    (audio.exists(), srt.exists(), meta.exists()),
                    (True, want_srt, want_json),
                )
                if want_srt:
                    self.assertIn("00:00:00,950", srt.read_text())
                if want_json:
                    self.assertEqual(
                        json.loads(meta.read_text())["sentences"],
                        [{"start": 0, "end": 0.95, "text": "请行走。"}],
                    )
