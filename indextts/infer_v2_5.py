"""Offline grouped inference adapted from index-tts/index-tts @ d9e41aac."""

from __future__ import annotations

import os
import math
import re
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch

from indextts.assets_v2_5 import load_s2mel_weights, validate_artifacts

if TYPE_CHECKING:
    from connect_candidate_pipeline import ConnectCandidateSelector
    from connect_markup import ForcedSegment

# Direct imports must obey the same offline policy as the CLI.
for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[key] = "1"


def _is_short_utterance(text: str) -> bool:
    """Count Latin words, individual digits and Chinese characters."""
    words = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|[^\W_]", text)
    return 0 < len(words) <= 4


def reference_seconds(text: str) -> float:
    """Limit prompt dominance for isolated words, numbers and short greetings."""
    return 2.5 if _is_short_utterance(text) else 15.0


def decoding_options(group: ForcedSegment) -> dict[str, float | bool]:
    """Avoid random continuations of short inputs and dropped variable indices."""
    text = group.model_text
    formula = re.search(r"[\u4e00-\u9fff]", text) and re.search(r"\b[a-zA-Z]\b", text)
    if not group.connect_spans and (_is_short_utterance(text) or formula):
        return {"do_sample": False}
    return {"do_sample": True, "top_p": 0.8, "top_k": 30, "temperature": 0.8}


def _text_emotion_weights(values: Sequence[float], alpha: float) -> list[float]:
    """Apply the pinned normalize_emo_vec calibration before scaling by CLI alpha."""
    # Qwen order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm.
    bias = (0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625)
    if not math.isfinite(alpha) or not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("Invalid text emotion weights")
    weights = [v * b for v, b in zip(values, bias, strict=True)]
    total = sum(weights)
    # Otherwise a neutral classification of 1.0 completely removes the reference.
    if total > 0.8:
        weights = [v * 0.8 / total for v in weights]
    scale = min(1.0, max(0.0, alpha))
    if scale == 1.0:
        return weights
    return [int(v * scale * 10000) / 10000 for v in weights]


@dataclass(frozen=True)
class SpeakerPrompt:
    """Hold only the acoustic features of one reference recording."""

    embedding: torch.Tensor
    style: torch.Tensor
    condition: torch.Tensor
    mel: torch.Tensor


class IndexTTS2:
    """Run the pinned 2.5 model with one explicit business group per GPT input."""

    def __init__(
        self,
        cfg_path: str,
        model_dir: str,
        use_fp16: bool = False,
        use_torch_compile: bool = False,
        use_qwen_emo: bool = False,
        device: str | None = None,
        use_bf16: bool = False,
        lang: str = "zh",
    ) -> None:
        """Validate local weights before importing model libraries or allocating CUDA."""
        root = Path(model_dir).resolve()
        self.cfg = validate_artifacts(Path(cfg_path), root, use_qwen_emo)
        from indextts.gpt.model_v2 import UnifiedVoice
        from indextts.utils.checkpoint import load_checkpoint
        from indextts.utils.tokenizer import ModelTokenizer, lang_to_token

        start = time.perf_counter()
        self.device = torch.device(
            device
            or (
                "cuda:0"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        )
        if use_fp16 and use_bf16:
            raise ValueError("FP16 和 BF16 不能同时启用")
        if (use_fp16 or use_bf16) and self.device.type != "cuda":
            raise ValueError("半精度推理需要 CUDA 设备")
        if use_bf16 and not torch.cuda.is_bf16_supported():
            raise ValueError("当前设备不支持 BF16")
        self.dtype = (
            torch.float16 if use_fp16 else torch.bfloat16 if use_bf16 else torch.float32
        )
        self.gpt = UnifiedVoice(
            **self.cfg.gpt, use_accel=False, spk_cond_mode="campplus"
        )
        load_checkpoint(self.gpt, str(root / self.cfg.gpt_checkpoint))
        self.gpt.eval().to(device=self.device, dtype=self.dtype)
        self.gpt.post_init_gpt2_config(
            use_deepspeed=False, kv_cache=True, half=use_fp16 or use_bf16
        )
        self.tokenizer = ModelTokenizer(
            str(root), self.gpt.text_pos_embedding.emb.num_embeddings, lang=lang
        )
        self.language = torch.tensor([lang_to_token(lang)], device=self.device)
        self._load_acoustic_models(root, use_torch_compile)
        self.qwen_emo = None
        if use_qwen_emo:
            from indextts.qwen_emotion import QwenEmotion

            self.qwen_emo = QwenEmotion(str(root / self.cfg.qwen_emo_path))
        self._speaker: tuple[tuple[str, float], SpeakerPrompt] | None = None
        self._emotion: tuple[tuple[str, float], torch.Tensor] | None = None
        print(
            f">> IndexTTS 2.5 {self.device} GPT={self.dtype} loaded in {time.perf_counter() - start:.2f}s"
        )

    def _load_acoustic_models(self, root: Path, compile_model: bool) -> None:
        """Load the reference encoder, codec, flow model and vocoder in full precision."""
        from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel
        from indextts.codec.models import EnhancedCodec
        from indextts.s2mel.modules.commons import MyModel
        from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
        from indextts.s2mel.modules.bigvgan.bigvgan import BigVGAN
        from indextts.s2mel.modules.audio import mel_spectrogram

        cache = root / "hf_cache"
        encoder = str(cache / "w2v-bert-2.0")
        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
            encoder, local_files_only=True
        )
        self.semantic_model = (
            Wav2Vec2BertModel.from_pretrained(encoder, local_files_only=True)
            .to(self.device)
            .eval()
        )
        stats = torch.load(root / self.cfg.w2v_stat, map_location=self.device)
        self.mean = stats["mean"]
        self.std = stats["var"].sqrt()
        self.codec = EnhancedCodec(
            **self.cfg.semantic_codec, cfg=self.cfg.semantic_codec
        )
        self.codec.load_checkpoint(str(root / "codec.pth"))
        self.codec.to(self.device).eval()
        self.s2mel = MyModel(self.cfg.s2mel)
        load_s2mel_weights(self.s2mel.models, root / self.cfg.s2mel_checkpoint)
        self.s2mel.to(self.device)
        self.s2mel.models["cfm"].estimator.setup_caches(
            max_batch_size=1, max_seq_length=8192
        )
        if compile_model:
            self.s2mel.enable_torch_compile()
        self.s2mel.eval()
        self.camp = CAMPPlus(feat_dim=80, embedding_size=192)
        self.camp.load_state_dict(
            torch.load(cache / "campplus_cn_common.bin", map_location="cpu")
        )
        self.camp.to(self.device).eval()
        self.vocoder = BigVGAN.from_pretrained(
            str(cache / "bigvgan"), local_files_only=True, use_cuda_kernel=False
        )
        self.vocoder.to(self.device)
        self.vocoder.remove_weight_norm()
        self.vocoder.eval()
        bins = list(self.cfg.emo_num)
        self.emo_matrix = torch.load(
            root / self.cfg.emo_matrix, map_location=self.device
        ).split(bins)
        self.spk_matrix = torch.load(
            root / self.cfg.spk_matrix, map_location=self.device
        ).split(bins)
        params = self.cfg.s2mel.preprocess_params
        spec = params.spect_params
        self.mel = partial(
            mel_spectrogram,
            n_fft=spec.n_fft,
            win_size=spec.win_length,
            hop_size=spec.hop_length,
            num_mels=spec.n_mels,
            sampling_rate=params.sr,
            fmin=spec.fmin,
            fmax=None if spec.fmax == "None" else spec.fmax,
            center=False,
        )

    def _encode(self, audio: torch.Tensor) -> torch.Tensor:
        """Normalize W2V-BERT layer 17 as expected by the released codec."""
        inputs = self.extract_features(audio, sampling_rate=16000, return_tensors="pt")
        result = self.semantic_model(
            input_features=inputs["input_features"].to(self.device),
            attention_mask=inputs["attention_mask"].to(self.device),
            output_hidden_states=True,
        )
        return (result.hidden_states[17] - self.mean) / self.std

    def _reference(self, path: str, seconds: float) -> SpeakerPrompt:
        """Compute and retain the most recent speaker prompt across calls."""
        import librosa
        import torchaudio

        key = (path, seconds)
        if self._speaker and self._speaker[0] == key:
            return self._speaker[1]
        samples, sr = librosa.load(path, sr=22050, duration=seconds)
        audio = torch.from_numpy(samples).unsqueeze(0)
        resampled = torchaudio.functional.resample(audio, sr, 16000)
        embedding = self._encode(resampled)
        mel = self.mel(audio.to(self.device))
        features = torchaudio.compliance.kaldi.fbank(
            resampled.to(self.device), num_mel_bins=80, dither=0, sample_frequency=16000
        )
        style = self.camp((features - features.mean(dim=0, keepdim=True)).unsqueeze(0))
        condition = self._regulate(embedding, mel.size(2))
        prompt = SpeakerPrompt(embedding, style, condition, mel)
        self._speaker = (key, prompt)
        return prompt

    def _regulate(self, features: torch.Tensor, length: int) -> torch.Tensor:
        """Produce acoustic conditioning at a known mel frame count."""
        lengths = torch.tensor([length], device=self.device)
        return self.s2mel.models["length_regulator"](
            features, ylens=lengths, n_quantizers=3, f0=None
        )[0]

    def _emotion_embedding(self, path: str, seconds: float) -> torch.Tensor:
        """Encode the emotion recording at 16 kHz, including the default speaker reference."""
        import librosa

        key = (path, seconds)
        if self._emotion is None or self._emotion[0] != key:
            samples, _ = librosa.load(path, sr=16000, duration=seconds)
            self._emotion = (key, self._encode(torch.from_numpy(samples).unsqueeze(0)))
        return self._emotion[1]

    def _mix(
        self,
        prompt: SpeakerPrompt,
        emotion: torch.Tensor,
        alpha: float,
        vector: list[float] | None,
    ) -> torch.Tensor:
        """Apply ordered text emotion weights or the reference mix."""
        embedding = self.gpt.merge_emovec(
            prompt.embedding,
            emotion,
            torch.tensor([prompt.embedding.shape[-1]], device=self.device),
            torch.tensor([emotion.shape[-1]], device=self.device),
            alpha=alpha,
        )
        if vector is None:
            return embedding
        weights = torch.tensor(vector, device=self.device)
        indices = [
            torch.nn.functional.cosine_similarity(
                prompt.style.float(), row.float(), dim=1
            ).argmax()
            for row in self.spk_matrix
        ]
        selected = torch.stack(
            [row[index] for row, index in zip(self.emo_matrix, indices)]
        )
        return (weights[:, None] * selected).sum(0, keepdim=True) + (
            1 - weights.sum()
        ) * embedding

    def _candidate(
        self,
        group: ForcedSegment,
        *,
        prompt: SpeakerPrompt,
        emotion: torch.Tensor,
        mix: torch.Tensor,
    ) -> torch.Tensor:
        """Generate one mono PCM16-scale candidate without splitting text."""
        from indextts.utils.common import fade_out_tail, reserve_headroom

        tokens = torch.tensor(
            [[*group.token_ids, 1]], dtype=torch.int32, device=self.device
        )
        with torch.amp.autocast(
            self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            codes, _ = self.gpt.inference_speech(
                prompt.embedding,
                tokens,
                emotion,
                langs=self.language,
                cond_lengths=torch.tensor(
                    [prompt.embedding.shape[-1]], device=self.device
                ),
                emo_cond_lengths=torch.tensor([emotion.shape[-1]], device=self.device),
                emo_vec=mix,
                campplus_embedding=prompt.style,
                **decoding_options(group),
                num_return_sequences=1,
                length_penalty=0.0,
                num_beams=3,
                repetition_penalty=10.0,
                max_generate_length=1500,
            )
        stops = (codes[0] == self.cfg.gpt.stop_mel_token).nonzero()
        if not stops.numel() or stops[0, 0].item() == 0:
            raise RuntimeError("模型返回空音频或未在长度限制内生成结束标记")
        semantic = self.codec.decode(codes[:, : int(stops[0, 0])])
        # IndexTTS 2.5 native duration_factor stays at 1.0; CLI owns playback speed.
        cond = self._regulate(semantic, int(semantic.size(1) * 1.72))
        combined = torch.cat((prompt.condition, cond), dim=1)
        target = self.s2mel.models["cfm"].inference(
            combined,
            torch.tensor([combined.size(1)], device=self.device),
            prompt.mel,
            prompt.style,
            None,
            25,
            inference_cfg_rate=0.7,
        )
        signal = self.vocoder(target[:, :, prompt.mel.size(-1) :].float()).reshape(
            1, -1
        )
        pcm = (reserve_headroom(signal.float(), limit=1.0) * 32767).cpu()
        fade = min(int(0.005 * 22050), pcm.size(-1))
        pcm[:, :fade] *= torch.linspace(0, 1, fade)
        return fade_out_tail(pcm, 22050)

    @torch.no_grad()
    def infer(
        self,
        spk_audio_prompt: str,
        text: str,
        output_path: str,
        *,
        presegmented_segments: Sequence[ForcedSegment],
        emo_audio_prompt: str | None = None,
        emo_alpha: float = 1.0,
        use_emo_text: bool = False,
        max_text_tokens_per_segment: int = 120,
        verbose: bool = False,
        return_timestamps: bool = False,
        connect_selector: ConnectCandidateSelector | None = None,
        connect_speech_speed: float = 1.0,
        connect_debug_dir: str | None = None,
    ):
        """Emit precisely one timestamp per caller group, regardless of device memory."""
        from indextts.segment_inference import SAMPLE_RATE, synthesize_groups
        from indextts.utils.common import save_pcm_wav
        from tokenizer_contract import validate_token_ids

        limit = min(max_text_tokens_per_segment, 120, self.tokenizer.capacity - 2)
        for group in presegmented_segments:
            validate_token_ids(group.token_ids, limit)
        vector = None
        if use_emo_text:
            if self.qwen_emo is None:
                raise ValueError("文本情感模型未加载")
            weights = self.qwen_emo.inference(text)
            vector = _text_emotion_weights(tuple(weights.values()), emo_alpha)
            emo_audio_prompt = None
        seconds = reference_seconds(text)
        prompt = self._reference(spk_audio_prompt, seconds)
        emotion = self._emotion_embedding(
            emo_audio_prompt or spk_audio_prompt, 15 if emo_audio_prompt else seconds
        )
        with torch.amp.autocast(
            self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            mix = self._mix(
                prompt, emotion, emo_alpha if emo_audio_prompt else 1.0, vector
            )
        generate = partial(self._candidate, prompt=prompt, emotion=emotion, mix=mix)
        waveform, stamps = synthesize_groups(
            presegmented_segments,
            generate,
            connect_selector,
            connect_speech_speed,
            connect_debug_dir,
        )
        save_pcm_wav(output_path, waveform, SAMPLE_RATE)
        if verbose:
            print(f">> {len(stamps)} groups, {waveform.size(-1)} samples")
        return (output_path, stamps) if return_timestamps else output_path
