"""Tests for strict runtime configuration loading."""

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from runtime_config import (
    apply_offline_environment,
    initialize_runtime_environment,
    load_runtime_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


VALID_CONFIG = """\
huggingface:
  cache_dir: ../checkpoints/hf_cache
  offline: true

whisperx:
  runtime_dir: ../../whisperx
  model_dir: ../checkpoints/whisperx/zh
  language: zh
  device: cuda

funasr:
  model: fa-zh
  model_revision: v2.0.4
  device: cpu
"""


class RuntimeConfigTests(unittest.TestCase):
    """Verify strict runtime configuration loading."""

    def assert_runtime_initialization_precedes_model_import(
        self,
        relative_path: str,
        model_module: str,
    ) -> None:
        """Require one runtime initializer call before a selected model import."""
        source_path = PROJECT_ROOT / relative_path
        tree = ast.parse(source_path.read_text(encoding="utf-8"), source_path.name)
        initializer_lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "initialize_runtime_environment"
        ]
        model_import_lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == model_module
        ]
        self.assertTrue(initializer_lines, f"{relative_path} lacks runtime initialization")
        self.assertTrue(model_import_lines, f"{relative_path} lacks {model_module} import")
        self.assertLess(min(initializer_lines), min(model_import_lines))

    def test_importing_cli_does_not_import_indextts_runtime(self) -> None:
        """Keep model libraries unloaded until YAML environment is applied."""
        command = [
            sys.executable,
            "-c",
            "import sys, cli_v2; print(any(name in sys.modules for name in "
            "('indextts.infer_v2', 'indextts.infer_v2_5')))",
        ]

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertEqual("False", result.stdout.strip())

    def test_cli_initializes_offline_environment_before_25_only(self) -> None:
        """Check the real CLI import boundary without loading weights or downloading."""
        script = """
import builtins
import cli_v2
import os
import sys

original_import = builtins.__import__
def observe(name, *args, **kwargs):
    \"\"\"Stop at the exact point where a heavy model would be imported.\"\"\"
    if name == "indextts.infer_v2":
        raise AssertionError("Unexpected legacy engine import")
    if name == "indextts.infer_v2_5":
        assert os.environ["HF_HUB_CACHE"] == "/custom/hf-cache"
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            assert os.environ[key] == "1"
        print("verified 2.5")
        raise SystemExit(0)
    return original_import(name, *args, **kwargs)

builtins.__import__ = observe
cli_v2.main(["--runtime_config", sys.argv[1], "-v", "voice.wav", "-t", "测试。"])
raise AssertionError("Missing model import")
"""
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "runtime.yaml"
            config.write_text(VALID_CONFIG, encoding="utf-8")
            env = dict(
                os.environ,
                HF_HUB_CACHE="/custom/hf-cache",
                HF_HUB_OFFLINE="0",
                TRANSFORMERS_OFFLINE="0",
                HF_DATASETS_OFFLINE="0",
            )
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(config)],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            self.assertIn("verified 2.5", result.stdout)

    def test_importing_infer_v2_forces_offline_flags_over_external_zeroes(
        self,
    ) -> None:
        """Prevent external zero values from disabling strict offline imports."""
        offline_names = (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
        )
        environment = os.environ.copy()
        environment.update({name: "0" for name in offline_names})
        environment["PYTHONPATH"] = str(PROJECT_ROOT)
        command = [
            sys.executable,
            "-c",
            (
                "import json, os; import indextts.infer_v2; "
                f"print(json.dumps({{name: os.environ[name] for name in {offline_names!r}}}, sort_keys=True))"
            ),
        ]

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertEqual(
            {name: "1" for name in offline_names},
            json.loads(result.stdout.strip().splitlines()[-1]),
        )

    def test_webui_initializes_runtime_before_importing_model(self) -> None:
        """Apply offline runtime configuration before WebUI model imports."""
        self.assert_runtime_initialization_precedes_model_import(
            "webui.py",
            "indextts.infer_v2",
        )

    def test_legacy_cli_initializes_runtime_before_importing_model(self) -> None:
        """Apply offline runtime configuration before legacy CLI model imports."""
        self.assert_runtime_initialization_precedes_model_import(
            "indextts/cli.py",
            "indextts.infer",
        )

    def test_legacy_infer_does_not_hardcode_huggingface_cache(self) -> None:
        """Leave Hugging Face cache selection to shared runtime initialization."""
        source = (PROJECT_ROOT / "indextts/infer.py").read_text(encoding="utf-8")

        self.assertNotIn("HF_HUB_CACHE", source)

    def _write_config(self, directory: Path, content: str = VALID_CONFIG) -> Path:
        """Write one runtime configuration fixture and return its path."""
        config_path = directory / "runtime.yaml"
        config_path.write_text(content, encoding="utf-8")
        return config_path

    def test_loads_runtime_config_and_resolves_relative_paths(self) -> None:
        """Resolve cache and model paths relative to the YAML file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "configs"
            config_dir.mkdir()
            config_path = self._write_config(config_dir)

            config = load_runtime_config(config_path)

            self.assertEqual(
                (config_dir / "../checkpoints/hf_cache").resolve(),
                config.huggingface.cache_dir,
            )
            self.assertEqual(
                (config_dir / "../../whisperx").resolve(),
                config.whisperx.runtime_dir,
            )
            self.assertEqual("v2.0.4", config.funasr.model_revision)

    def test_preserves_symbolic_funasr_model_id(self) -> None:
        """Keep symbolic FunASR model IDs unchanged."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir))

            config = load_runtime_config(config_path)

            self.assertEqual("fa-zh", config.funasr.model)

    def test_preserves_namespaced_funasr_model_id(self) -> None:
        """Keep slash-delimited FunASR model IDs unchanged."""
        content = VALID_CONFIG.replace(
            "  model: fa-zh\n",
            "  model: iic/nlp-model\n",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            config = load_runtime_config(config_path)

            self.assertEqual("iic/nlp-model", config.funasr.model)

    def test_resolves_native_explicit_relative_funasr_model_path(self) -> None:
        """Resolve explicit relative paths using the running platform separator."""
        relative_model = f".{os.sep}models{os.sep}funasr"
        content = VALID_CONFIG.replace(
            "  model: fa-zh\n",
            f"  model: {relative_model}\n",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "configs"
            config_dir.mkdir()
            config_path = self._write_config(config_dir, content)

            config = load_runtime_config(config_path)

            self.assertEqual(
                str((config_dir / relative_model).resolve()),
                config.funasr.model,
            )

    @unittest.skipUnless(os.sep == "/", "requires POSIX path semantics")
    def test_resolves_relative_funasr_model_path_from_yaml_directory(self) -> None:
        """Resolve an explicit POSIX parent-relative FunASR model path."""
        content = VALID_CONFIG.replace(
            "  model: fa-zh\n",
            "  model: ../checkpoints/funasr/fa-zh\n",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "configs"
            config_dir.mkdir()
            config_path = self._write_config(config_dir, content)

            config = load_runtime_config(config_path)

            self.assertEqual(
                str((config_dir / "../checkpoints/funasr/fa-zh").resolve()),
                config.funasr.model,
            )

    def test_rejects_missing_file(self) -> None:
        """Report the resolved path when the YAML file is missing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / "missing.yaml"

            with self.assertRaisesRegex(FileNotFoundError, "运行时配置文件不存在"):
                load_runtime_config(missing_path)

    def test_wraps_yaml_parse_error_with_path_and_cause(self) -> None:
        """Wrap malformed YAML without discarding its technical cause."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), "huggingface: [\n")

            with self.assertRaises(ValueError) as caught:
                load_runtime_config(config_path)

            self.assertIn("运行时配置文件 YAML 解析失败", str(caught.exception))
            self.assertIn(str(config_path.resolve()), str(caught.exception))
            self.assertIsNotNone(caught.exception.__cause__)

    def test_wraps_interpolation_error_with_path_and_cause(self) -> None:
        """Wrap unresolved interpolation without discarding its technical cause."""
        content = VALID_CONFIG.replace(
            "  cache_dir: ../checkpoints/hf_cache\n",
            "  cache_dir: ${missing.cache_dir}\n",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaises(ValueError) as caught:
                load_runtime_config(config_path)

            self.assertIn("运行时配置文件插值解析失败", str(caught.exception))
            self.assertIn(str(config_path.resolve()), str(caught.exception))
            self.assertIsNotNone(caught.exception.__cause__)

    def test_rejects_unknown_top_level_field(self) -> None:
        """Reject fields outside the exact top-level schema."""
        content = f"{VALID_CONFIG}\nunexpected: true\n"
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaisesRegex(ValueError, "runtime configuration"):
                load_runtime_config(config_path)

    def test_rejects_unknown_funasr_field(self) -> None:
        """Reject fields outside the exact FunASR schema."""
        content = VALID_CONFIG.replace(
            "  device: cpu\n",
            "  device: cpu\n  unexpected: true\n",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaisesRegex(ValueError, "funasr"):
                load_runtime_config(config_path)

    def test_rejects_non_boolean_offline_value(self) -> None:
        """Reject string values masquerading as booleans."""
        content = VALID_CONFIG.replace("  offline: true\n", '  offline: "true"\n')
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaisesRegex(ValueError, "huggingface.offline"):
                load_runtime_config(config_path)

    def test_rejects_blank_model_revision(self) -> None:
        """Reject a blank FunASR model revision."""
        content = VALID_CONFIG.replace("  model_revision: v2.0.4\n", '  model_revision: " "\n')
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaisesRegex(ValueError, "funasr.model_revision"):
                load_runtime_config(config_path)

    def test_rejects_invalid_whisperx_device(self) -> None:
        """Restrict WhisperX execution to CPU or CUDA."""
        content = VALID_CONFIG.replace("  device: cuda\n", "  device: mps\n")
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaisesRegex(ValueError, "whisperx.device"):
                load_runtime_config(config_path)

    def test_rejects_invalid_funasr_device(self) -> None:
        """Restrict FunASR execution to CPU or CUDA."""
        content = VALID_CONFIG.replace("  device: cpu\n", "  device: mps\n")
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaisesRegex(ValueError, "funasr.device"):
                load_runtime_config(config_path)

    def test_rejects_online_huggingface_configuration(self) -> None:
        """Require strict offline execution for Hugging Face clients."""
        content = VALID_CONFIG.replace("  offline: true\n", "  offline: false\n")
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir), content)

            with self.assertRaisesRegex(ValueError, "huggingface.offline"):
                load_runtime_config(config_path)

    def test_applies_offline_environment_without_removing_unrelated_values(self) -> None:
        """Set offline variables while preserving unrelated environment state."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir))
            config = load_runtime_config(config_path)

            with patch.dict(os.environ, {"UNRELATED_RUNTIME_VALUE": "keep"}, clear=True):
                apply_offline_environment(config)

                self.assertEqual(
                    str(config.huggingface.cache_dir),
                    os.environ["HF_HUB_CACHE"],
                )
                self.assertEqual("1", os.environ["HF_HUB_OFFLINE"])
                self.assertEqual("1", os.environ["TRANSFORMERS_OFFLINE"])
                self.assertEqual("1", os.environ["HF_DATASETS_OFFLINE"])
                self.assertEqual("keep", os.environ["UNRELATED_RUNTIME_VALUE"])

    def test_initialize_runtime_environment_loads_config_and_applies_offline_flags(
        self,
    ) -> None:
        """Load one runtime config and apply its strict offline environment."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_config(Path(temp_dir))
            with patch.dict(os.environ, {}, clear=True):
                config = initialize_runtime_environment(config_path)

                self.assertEqual(config_path.resolve(), config.source_path)
                self.assertEqual(
                    str(config.huggingface.cache_dir),
                    os.environ["HF_HUB_CACHE"],
                )
                self.assertEqual("1", os.environ["HF_HUB_OFFLINE"])
                self.assertEqual("1", os.environ["TRANSFORMERS_OFFLINE"])
                self.assertEqual("1", os.environ["HF_DATASETS_OFFLINE"])

    def test_preserves_existing_non_empty_huggingface_cache(self) -> None:
        """Prefer a non-empty process cache over the YAML fallback."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_runtime_config(self._write_config(Path(temp_dir)))
            with patch.dict(
                os.environ,
                {
                    "HF_HUB_CACHE": "/external/cache",
                    "HF_HUB_OFFLINE": "0",
                    "TRANSFORMERS_OFFLINE": "0",
                    "HF_DATASETS_OFFLINE": "0",
                },
                clear=True,
            ):
                apply_offline_environment(config)

                self.assertEqual("/external/cache", os.environ["HF_HUB_CACHE"])
                self.assertEqual("1", os.environ["HF_HUB_OFFLINE"])
                self.assertEqual("1", os.environ["TRANSFORMERS_OFFLINE"])
                self.assertEqual("1", os.environ["HF_DATASETS_OFFLINE"])

    def test_replaces_empty_huggingface_cache_with_yaml_fallback(self) -> None:
        """Treat an empty process cache as absent and use the YAML value."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_runtime_config(self._write_config(Path(temp_dir)))
            with patch.dict(os.environ, {"HF_HUB_CACHE": ""}, clear=True):
                apply_offline_environment(config)

                self.assertEqual(
                    str(config.huggingface.cache_dir),
                    os.environ["HF_HUB_CACHE"],
                )


if __name__ == "__main__":
    unittest.main()
