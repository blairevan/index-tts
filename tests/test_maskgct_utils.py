"""Regression tests for MaskGCT utility model initialization."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from indextts.utils import maskgct_utils


class MaskGCTUtilityTests(unittest.TestCase):
    """Verify utility functions can validate local model artifacts."""

    def test_build_semantic_model_checks_stats_path(self) -> None:
        """Check the stats path without raising a missing os import error."""
        with tempfile.TemporaryDirectory() as temp_dir:
            stats_path = Path(temp_dir) / "stats.pt"
            stats_path.write_bytes(b"placeholder")
            semantic_model = Mock()
            semantic_model.eval.return_value = semantic_model
            with (
                patch.object(
                    maskgct_utils.Wav2Vec2BertModel,
                    "from_pretrained",
                    return_value=semantic_model,
                ),
                patch.object(
                    maskgct_utils.torch,
                    "load",
                    return_value={
                        "mean": torch.zeros(1),
                        "var": torch.ones(1),
                    },
                ),
            ):
                model, mean, std = maskgct_utils.build_semantic_model(str(stats_path))

        self.assertIs(semantic_model, model)
        self.assertTrue(torch.equal(mean, torch.zeros(1)))
        self.assertTrue(torch.equal(std, torch.ones(1)))


if __name__ == "__main__":
    unittest.main()
