"""Protect the model import and the strict local artifact contract."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from indextts.assets_v2_5 import validate_artifacts

CONFIG = """version: 2.5
gpt_checkpoint: gpt.pth
w2v_stat: stats.pt
s2mel_checkpoint: s2mel.pth
emo_matrix: feat2.pt
spk_matrix: feat1.pt
qwen_emo_path: qwen
s2mel:
  preprocess_params:
    sr: 22050
"""


class OfflineTests(unittest.TestCase):
    """Exercise missing assets without initializing a GPU."""

    def test_offline_before_model_import(self):
        """Keep the explicit cache location even with disabled external flags."""
        env = dict(os.environ, HF_HUB_CACHE="/custom/cache")
        keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
        env.update(dict.fromkeys(keys, "0"))
        script = (
            "import os, sys, indextts.infer_v2_5; "
            "assert os.environ['HF_HUB_CACHE']=='/custom/cache'; "
            "assert 'indextts.infer_v2' not in sys.modules; "
            f"assert all(os.environ[k]=='1' for k in {keys!r})"
        )
        subprocess.run([sys.executable, "-B", "-c", script], env=env, check=True)

    def test_preflight_required_and_optional_assets(self):
        """Require every acoustic component and load Qwen only on demand."""
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "socket.socket.connect", side_effect=AssertionError("network attempted")
            ),
        ):
            root = Path(directory)
            config = root / "config.yaml"
            config.write_text(CONFIG)
            files = [
                "gpt.pth",
                "stats.pt",
                "s2mel.pth",
                "feat2.pt",
                "feat1.pt",
                "codec.pth",
                "multilingual_zh_ja_yue_char_del.tiktoken",
                "hf_cache/campplus_cn_common.bin",
                "hf_cache/bigvgan/config.json",
                "hf_cache/bigvgan/bigvgan_generator.pt",
                "hf_cache/w2v-bert-2.0/config.json",
                "hf_cache/w2v-bert-2.0/preprocessor_config.json",
                "hf_cache/w2v-bert-2.0/model.safetensors",
            ]
            for name in files:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"x")
            validate_artifacts(config, root, False)
            with self.assertRaisesRegex(FileNotFoundError, "qwen"):
                validate_artifacts(config, root, True)
            for name in files:
                path = root / name
                path.write_bytes(b"")
                with (
                    self.subTest(name=name),
                    self.assertRaises(FileNotFoundError) as error,
                ):
                    validate_artifacts(config, root, False)
                self.assertIn(name, str(error.exception))
                path.write_bytes(b"x")
            config.write_text(CONFIG.replace("2.5", "2.0"))
            with self.assertRaisesRegex(ValueError, "2.5"):
                validate_artifacts(config, root, False)
