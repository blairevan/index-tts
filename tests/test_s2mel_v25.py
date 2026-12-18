"""Verify strict loading of the two inference networks in a 2.5 S2Mel release."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from indextts.assets_v2_5 import load_s2mel_weights


class S2MelTests(unittest.TestCase):
    """Exercise real CPU state dictionaries with small stand-in layers."""

    def setUp(self):
        """Create the deployed net structure including the training-only layer."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "s2mel.pth"
        self.models = torch.nn.ModuleDict(
            {"cfm": torch.nn.Linear(2, 3), "length_regulator": torch.nn.Linear(3, 4)}
        )
        self.net = {
            name: {
                f"module.{key}": torch.full_like(value, 0.25)
                for key, value in model.state_dict().items()
            }
            for name, model in self.models.items()
        }
        self.net["gpt_layer"] = {"weight": torch.ones(2)}

    def test_loads_once_and_accepts_unused_gpt_layer(self):
        """Strip DDP prefixes and load only the submodels used at inference."""
        torch.save({"net": self.net}, self.path)
        with patch("torch.load", wraps=torch.load) as read:
            load_s2mel_weights(self.models, self.path)
            read.assert_called_once()
        for tensor in self.models.state_dict().values():
            self.assertTrue(torch.all(tensor == 0.25))

    def test_rejects_missing_submodel(self):
        """Neither required submodel can be left randomly initialized."""
        for name in self.models:
            net = dict(self.net)
            del net[name]
            torch.save({"net": net}, self.path)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, name):
                load_s2mel_weights(self.models, self.path)

    def test_rejects_missing_incompatible_or_ambiguous_weights(self):
        """Refuse incomplete tensor sets, wrong shapes and duplicate DDP names."""
        for name in self.models:
            state = self.net[name]
            for issue, invalid in (
                ("missing", {"module.bias": state["module.bias"]}),
                ("shape", {**state, "module.weight": torch.ones(1)}),
                ("duplicate", {**state, "weight": state["module.weight"]}),
            ):
                torch.save({"net": {**self.net, name: invalid}}, self.path)
                with (
                    self.subTest(name=name, issue=issue),
                    self.assertRaisesRegex(RuntimeError, f"(?s){name}.*weight"),
                ):
                    load_s2mel_weights(self.models, self.path)
