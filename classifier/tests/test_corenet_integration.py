"""Smoke test for CoReNet integration with barista and coffea4bees.

Verifies that:
1. ``corenet`` and its dependencies (e.g. ``h5py``) import cleanly.
2. ``coffea4bees/classifier/config/corenet/HH4b.yml`` resolves through
   ``src.classifier.ml.models.HCR.resolve_corenet_spec``.
3. ``CoReNet`` builds, initializes ghost-batch statistics, runs a forward +
   backward pass, and round-trips its ``state_dict`` cleanly.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml


class TestCoReNetIntegration(unittest.TestCase):
    def test_hh4b_spec_forward_backward_and_state_roundtrip(self):
        from corenet import CoReNet
        from src.classifier.ml.models.HCR import HCRArch, resolve_corenet_spec

        cfg_path = Path("coffea4bees/classifier/config/corenet/HH4b.yml")
        network_cfg = yaml.safe_load(cfg_path.read_text())

        arch = HCRArch(network=network_cfg)
        labels = ["d4", "d3", "t4", "t3"]
        ancillary = ["xW", "nSelJets", "xbW", "year"]
        spec, resolved = resolve_corenet_spec(arch, labels, ancillary)

        self.assertEqual(resolved["labels"], labels)
        self.assertEqual(resolved["event"], ancillary)

        torch.manual_seed(0)
        model = CoReNet(spec)
        model.train()

        n = 32
        inputs = {
            "b": torch.randn(n, 4, 4).abs() + torch.tensor([20.0, 0.0, 0.0, 5.0]),
            "other": torch.cat(
                [
                    torch.randn(n, 8, 4).abs() + torch.tensor([15.0, 0.0, 0.0, 4.0]),
                    torch.ones(n, 8, 1),
                ],
                dim=-1,
            ),
            "event": torch.randn(n, len(ancillary)),
        }
        inputs["b"][:, :, 1:3] = torch.randn(n, 4, 2) * 0.5
        inputs["other"][:, :, 1:3] = torch.randn(n, 8, 2) * 0.5

        with torch.no_grad():
            model.updateMeanStd(inputs)
        model.initMeanStd()
        model.setGhostBatches(4)

        out = model(inputs)
        logits = out["logits"]
        self.assertEqual(logits.shape, (n, len(labels)))
        self.assertTrue(torch.isfinite(logits).all())

        targets = torch.randint(0, len(labels), (n,))
        loss = F.cross_entropy(logits, targets)
        loss.backward()

        reloaded = CoReNet(spec)
        reloaded.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        reloaded.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(inputs)["logits"], reloaded(inputs)["logits"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
