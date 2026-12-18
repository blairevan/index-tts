"""Exercise the IndexTTS 2.5 components on CPU without model downloads."""

import inspect
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from indextts.gpt.model_v2 import UnifiedVoice
from indextts.utils import common
from indextts.utils.checkpoint import load_checkpoint


class VoiceTests(unittest.TestCase):
    """Check conditioning and the legacy calling convention."""

    def setUp(self):
        """Build a small GPT with only the reference encoders stubbed out."""
        self.config = dict(
            output_size=8,
            linear_units=16,
            attention_heads=2,
            num_blocks=1,
            input_layer="linear",
            perceiver_mult=1,
        )
        with (
            patch("indextts.gpt.model_v2.ConformerEncoder"),
            patch("indextts.gpt.model_v2.PerceiverResampler"),
        ):
            self.voice = UnifiedVoice(
                layers=1,
                model_dim=8,
                heads=2,
                spk_cond_mode="campplus",
                emo_condition_module=self.config,
            )
        self.voice.inference_model = Mock()
        self.voice.inference_model.generate.return_value = torch.zeros((1, 10))
        self.audio = torch.ones((1, 1024, 2))
        self.text = torch.tensor([[2, 3, 1]])

    def test_legacy_positional_emotion(self):
        """New parameters must not intercept a legacy positional emotion prompt."""
        signature = inspect.signature(self.voice.inference_speech)
        bound = signature.bind(self.audio, self.text, self.audio)
        self.assertIs(bound.arguments["emo_speech_condition"], self.audio)
        for name in ("langs", "campplus_embedding"):
            self.assertEqual(
                signature.parameters[name].kind, inspect.Parameter.KEYWORD_ONLY
            )

    def test_legacy_conditioning_path(self):
        """Use the previous speed embedding and supplied emotion without CAMPPlus."""
        with (
            patch("indextts.gpt.model_v2.ConditioningEncoder"),
            patch("indextts.gpt.model_v2.ConformerEncoder"),
            patch("indextts.gpt.model_v2.PerceiverResampler"),
        ):
            voice = UnifiedVoice(
                layers=1,
                model_dim=8,
                heads=2,
                emo_condition_module=self.config,
            )
        self.assertFalse(hasattr(voice, "lang_embedding"))
        voice.inference_model = Mock()
        voice.inference_model.generate.return_value = torch.zeros((1, 10))
        voice.get_conditioning = Mock(return_value=torch.ones((1, 1, 8)))
        voice.get_emo_conditioning = Mock(return_value=torch.zeros((1, 1024)))
        emotion = torch.full_like(self.audio, 7.0)
        voice.inference_speech(self.audio, self.text, emotion)
        torch.testing.assert_close(
            voice.get_emo_conditioning.call_args.args[0], emotion.transpose(1, 2)
        )
        embedding = voice.inference_model.store_mel_emb.call_args.args[0]
        torch.testing.assert_close(embedding[0, 2:4], voice.speed_emb.weight.flip(0))

    def test_missing_condition_fails_before_generation(self):
        """No online speaker lookup or implicit language selection is permitted."""
        with self.assertRaisesRegex(ValueError, "campplus_embedding"):
            self.voice.inference_speech(self.audio, self.text, langs=torch.tensor([1]))
        with self.assertRaisesRegex(ValueError, "langs"):
            self.voice.inference_speech(
                self.audio, self.text, campplus_embedding=torch.ones((1, 192))
            )
        self.voice.inference_model.generate.assert_not_called()

    def test_campplus_input_and_language_embedding(self):
        """Add language only to text positions and keep the two zero duration slots."""
        from indextts.utils.tokenizer import LANGUAGE_DICT

        self.assertEqual(
            self.voice.lang_embedding.num_embeddings, len(LANGUAGE_DICT) + 1
        )
        self.assertFalse(hasattr(self.voice, "speed_emb"))
        style = torch.ones((1, 192))
        emo = torch.full((1, 8), 0.5)
        _, latent = self.voice.inference_speech(
            self.audio,
            self.text,
            emo_vec=emo,
            langs=torch.tensor([1]),
            campplus_embedding=style,
        )
        torch.testing.assert_close(latent, self.voice.spk_emb_proj(style).unsqueeze(1))
        embedding = self.voice.inference_model.store_mel_emb.call_args.args[0]
        torch.testing.assert_close(embedding[:, 1], latent[:, 0] + emo)
        self.assertTrue(torch.all(embedding[:, 2:4] == 0))
        text_embedding = (
            self.voice.text_embedding(torch.tensor([0, 2, 3, 1]))
            + self.voice.text_pos_embedding.emb(torch.arange(4))
            + self.voice.lang_embedding.weight[1]
        )
        torch.testing.assert_close(embedding[0, 4:], text_embedding)
        args = self.voice.inference_model.generate.call_args.kwargs
        self.assertNotIn("campplus_embedding", args)
        self.assertNotIn("langs", args)


class CheckpointTests(unittest.TestCase):
    """Fail explicitly on incomplete weights and load local metadata correctly."""

    def test_load_pt_and_missing_gpt_keys(self):
        """Handle non-pth filenames without parsing the binary file as YAML."""
        model = torch.nn.Linear(2, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"model": model.state_dict()}, path)
            path.with_suffix(".yaml").write_text("version: 2.5\n", encoding="utf-8")
            self.assertEqual(load_checkpoint(model, str(path)), {"version": 2.5})
            torch.save({"model": {"weight": model.weight}}, path)
            with self.assertRaisesRegex(RuntimeError, "bias"):
                load_checkpoint(model, str(path))

    def test_codec_roundtrip_and_strict_weights(self):
        """Quantize and decode locally, rejecting absent or incompatible tensors."""
        from indextts.codec.models import EnhancedCodec

        codec = EnhancedCodec(
            hidden_size=8,
            codebook_size=16,
            codebook_dim=2,
            vocos_dim=8,
            vocos_intermediate_dim=16,
            vocos_num_layers=1,
        ).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "codec.pth"
            with self.assertRaises(FileNotFoundError):
                codec.load_checkpoint(path)
            state = codec.state_dict()
            torch.save({"model": state}, path)
            codec.load_checkpoint(path)
            ids, _ = codec.quantize(torch.randn((1, 8, 8)))
            self.assertEqual(tuple(ids.shape), (1, 4))
            self.assertEqual(tuple(codec.decode(ids).shape), (1, 8, 8))
            del state["down.bias"]
            torch.save({"model": state}, path)
            with self.assertRaisesRegex(RuntimeError, "down.bias"):
                codec.load_checkpoint(path)
            state["down.bias"] = torch.zeros(1)
            torch.save({"model": state}, path)
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                codec.load_checkpoint(path)


class WaveformTests(unittest.TestCase):
    """Check PCM16 scaling and the terminal cosine ramp."""

    def test_pcm_save(self):
        """Write normalized floats exactly once through the pinned torchaudio."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "voice.wav"
            samples = torch.tensor([[-32767, 0, 16384, 32767]])
            common.save_pcm_wav(str(path), samples, 22050)
            with wave.open(str(path), "rb") as stream:
                self.assertEqual(stream.getframerate(), 22050)
                self.assertEqual(stream.getsampwidth(), 2)
                raw = bytearray(stream.readframes(stream.getnframes()))
            values = torch.frombuffer(raw, dtype=torch.int16).view(1, -1)
            torch.testing.assert_close(
                values.float() / 32768, samples / 32767, atol=1 / 32767, rtol=0
            )

    def test_tail_ramp(self):
        """Fade only the final 20 ms and leave the input unchanged."""
        samples = torch.ones((1, 40))
        faded = common.fade_out_tail(samples, 1000)
        self.assertTrue(torch.all(samples == 1))
        self.assertTrue(torch.all(faded[:, :21] == 1))
        self.assertEqual(faded[0, -1].item(), 0)
        self.assertTrue(torch.all(faded[:, 21:] < faded[:, 20:-1]))
