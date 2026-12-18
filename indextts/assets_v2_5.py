"""Validate the complete release directory before allocating GPU memory."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    from torch.nn import ModuleDict


def load_s2mel_weights(models: ModuleDict, path: Path) -> None:
    """Require complete inference weights while ignoring training-only networks."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("net"), dict):
        raise RuntimeError(f"S2Mel 权重缺少 net 字典: {path}")
    for name, model in models.items():
        source = checkpoint["net"].get(name)
        if not isinstance(source, dict):
            raise RuntimeError(f"S2Mel 权重缺少子模型 {name}: {path}")
        state = {}
        for key, tensor in source.items():
            normalized = key.removeprefix("module.")
            if normalized in state:
                raise RuntimeError(f"S2Mel {name} 权重键重复: {normalized}")
            state[normalized] = tensor
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(f"S2Mel {name} 权重不匹配 ({path}): {exc}") from exc


def validate_artifacts(
    cfg_path: Path, model_dir: Path, use_qwen_emo: bool
) -> DictConfig:
    """Read only explicit, nonempty local artifacts for the pinned 2.5 model."""
    config = OmegaConf.load(cfg_path)
    if not isinstance(config, DictConfig) or str(config.get("version")) != "2.5":
        raise ValueError(f"需要 IndexTTS 2.5 模型配置文件: {cfg_path}")
    if config.s2mel.preprocess_params.sr != 22050:
        raise ValueError("IndexTTS 2.5 输出采样率必须为 22050 Hz")
    required = [
        config.gpt_checkpoint,
        config.w2v_stat,
        config.s2mel_checkpoint,
        config.emo_matrix,
        config.spk_matrix,
        "codec.pth",
        "multilingual_zh_ja_yue_char_del.tiktoken",
        "hf_cache/campplus_cn_common.bin",
        "hf_cache/bigvgan/config.json",
        "hf_cache/bigvgan/bigvgan_generator.pt",
        "hf_cache/w2v-bert-2.0/config.json",
        "hf_cache/w2v-bert-2.0/preprocessor_config.json",
        "hf_cache/w2v-bert-2.0/model.safetensors",
    ]
    if use_qwen_emo:
        required.extend(
            str(Path(config.qwen_emo_path) / name)
            for name in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            )
        )
    for name in required:
        path = model_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"离线模型文件缺失或为空: {path}")
    return config
