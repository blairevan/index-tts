"""Strict runtime configuration loading for local model execution."""

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
from typing import cast

from omegaconf import OmegaConf


@dataclass(frozen=True)
class HuggingFaceRuntimeConfig:
    """Configure Hugging Face cache and offline behavior."""

    cache_dir: Path
    offline: bool


@dataclass(frozen=True)
class WhisperXRuntimeConfig:
    """Configure the local WhisperX model and execution device."""

    runtime_dir: Path
    model_dir: Path
    language: str
    device: str


@dataclass(frozen=True)
class FunASRRuntimeConfig:
    """Configure the FunASR model revision and execution device."""

    model: str
    model_revision: str
    device: str


@dataclass(frozen=True)
class RuntimeConfig:
    """Hold one fully resolved runtime configuration."""

    source_path: Path
    huggingface: HuggingFaceRuntimeConfig
    whisperx: WhisperXRuntimeConfig
    funasr: FunASRRuntimeConfig


def _require_mapping(value: object, section: str) -> Mapping[str, object]:
    """Return a mapping or raise a section-specific configuration error."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{section} 必须是映射")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{section} 的字段名必须是字符串")
    return cast(Mapping[str, object], value)


def _require_exact_keys(
    mapping: Mapping[str, object],
    expected: set[str],
    section: str,
) -> None:
    """Reject missing and unknown keys in one configuration section."""
    actual = set(mapping)
    missing = expected - actual
    unknown = actual - expected
    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append(f"缺少字段：{', '.join(sorted(missing))}")
        if unknown:
            details.append(f"未知字段：{', '.join(sorted(unknown))}")
        raise ValueError(f"{section} 配置字段无效（{'；'.join(details)}）")


def _require_string(value: object, section: str, field: str) -> str:
    """Return a non-blank string or raise a field-specific error."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{section}.{field} 必须是非空字符串")
    return value


def _require_bool(value: object, section: str, field: str) -> bool:
    """Return a real boolean without accepting integer lookalikes."""
    if type(value) is not bool:
        raise ValueError(f"{section}.{field} 必须是布尔值")
    return value


def _require_device(value: object, section: str) -> str:
    """Return a supported execution device name."""
    device = _require_string(value, section, "device")
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"{section}.device 仅支持 cpu 或 cuda")
    return device


def _resolve_path(
    value: object,
    source_path: Path,
    section: str,
    field: str,
) -> Path:
    """Resolve a non-blank path relative to the configuration directory."""
    raw_path = _require_string(value, section, field)
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = source_path.parent / candidate
    return candidate.resolve()


def _parse_huggingface(
    value: object,
    source_path: Path,
) -> HuggingFaceRuntimeConfig:
    """Parse the Hugging Face configuration section."""
    section = "huggingface"
    mapping = _require_mapping(value, section)
    _require_exact_keys(mapping, {"cache_dir", "offline"}, section)
    offline = _require_bool(mapping["offline"], section, "offline")
    if not offline:
        raise ValueError("huggingface.offline 必须为 true，以启用严格离线模式")
    return HuggingFaceRuntimeConfig(
        cache_dir=_resolve_path(mapping["cache_dir"], source_path, section, "cache_dir"),
        offline=offline,
    )


def _parse_whisperx(value: object, source_path: Path) -> WhisperXRuntimeConfig:
    """Parse the WhisperX configuration section."""
    section = "whisperx"
    mapping = _require_mapping(value, section)
    _require_exact_keys(
        mapping,
        {"runtime_dir", "model_dir", "language", "device"},
        section,
    )
    return WhisperXRuntimeConfig(
        runtime_dir=_resolve_path(
            mapping["runtime_dir"], source_path, section, "runtime_dir"
        ),
        model_dir=_resolve_path(mapping["model_dir"], source_path, section, "model_dir"),
        language=_require_string(mapping["language"], section, "language"),
        device=_require_device(mapping["device"], section),
    )


def _resolve_model_reference(
    value: object,
    source_path: Path,
    section: str,
    field: str,
) -> str:
    """Resolve path-like model references while preserving symbolic model IDs."""
    model = _require_string(value, section, field)
    path_separators = tuple(
        separator for separator in (os.sep, os.altsep) if separator is not None
    )
    relative_prefixes = tuple(
        prefix
        for separator in path_separators
        for prefix in (f".{separator}", f"..{separator}")
    )
    path_like = (
        Path(model).is_absolute()
        or model.startswith("~")
        or model.startswith(relative_prefixes)
    )
    if not path_like:
        return model
    return str(_resolve_path(model, source_path, section, field))


def _parse_funasr(
    value: object,
    source_path: Path,
) -> FunASRRuntimeConfig:
    """Parse the FunASR configuration section."""
    section = "funasr"
    mapping = _require_mapping(value, section)
    _require_exact_keys(mapping, {"model", "model_revision", "device"}, section)
    return FunASRRuntimeConfig(
        model=_resolve_model_reference(
            mapping["model"],
            source_path,
            section,
            "model",
        ),
        model_revision=_require_string(
            mapping["model_revision"],
            section,
            "model_revision",
        ),
        device=_require_device(mapping["device"], section),
    )


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    """Load and validate one runtime YAML file."""
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"运行时配置文件不存在：{source_path}")

    try:
        loaded = OmegaConf.load(source_path)
    except Exception as exc:
        raise ValueError(f"运行时配置文件 YAML 解析失败：{source_path}") from exc

    try:
        raw = OmegaConf.to_container(loaded, resolve=True)
    except Exception as exc:
        raise ValueError(f"运行时配置文件插值解析失败：{source_path}") from exc

    mapping = _require_mapping(raw, "runtime configuration")
    _require_exact_keys(
        mapping,
        {"huggingface", "whisperx", "funasr"},
        "runtime configuration",
    )
    return RuntimeConfig(
        source_path=source_path,
        huggingface=_parse_huggingface(mapping["huggingface"], source_path),
        whisperx=_parse_whisperx(mapping["whisperx"], source_path),
        funasr=_parse_funasr(mapping["funasr"], source_path),
    )


def apply_offline_environment(config: RuntimeConfig) -> None:
    """Apply strict offline environment variables for one runtime config."""
    if not config.huggingface.offline:
        raise ValueError("huggingface.offline 必须为 true，以启用严格离线模式")
    if not os.environ.get("HF_HUB_CACHE"):
        os.environ["HF_HUB_CACHE"] = str(config.huggingface.cache_dir)
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
    )


def initialize_runtime_environment(path: str | Path) -> RuntimeConfig:
    """Load runtime configuration, apply offline settings, and return it."""
    config = load_runtime_config(path)
    apply_offline_environment(config)
    return config
