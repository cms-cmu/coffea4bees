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
        ancillary = ["xW", "nSelJets", "xbW", "year_UL16_preVFP", "year_UL17", "year_UL18"]
        spec, resolved = resolve_corenet_spec(arch, labels, ancillary)

        self.assertEqual(resolved["labels"], labels)
        self.assertEqual(resolved["event"], ancillary)

        torch.manual_seed(0)
        model = CoReNet(spec)
        self.assertIsNotNone(model.head_era)
        model.train()

        n = 32
        b_kin = torch.randn(n, 4, 4).abs() + torch.tensor([20.0, 0.0, 0.0, 5.0]).view(1, 4, 1)
        b_kin[:, 1:3, :] = torch.randn(n, 2, 4) * 0.5
        o_kin = torch.randn(n, 4, 8).abs() + torch.tensor([15.0, 0.0, 0.0, 4.0]).view(1, 4, 1)
        o_kin[:, 1:3, :] = torch.randn(n, 2, 8) * 0.5
        inputs = {
            "b": torch.cat([b_kin, torch.ones(n, 1, 4)], dim=1),
            "other": torch.cat([o_kin, torch.ones(n, 1, 8)], dim=1),
            "event": torch.randn(n, len(ancillary)),
        }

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

    def test_view_names_finetune_and_plot_inputs_dataprep_parity(self):
        from src.classifier.nn.blocks.HCR import HCR as LegacyHCR
        from src.classifier.ml.models.HCR import (
            HCRArch,
            _CoReNetNetwork,
            resolve_corenet_spec,
        )
        from src.classifier.plot_inputs import _build_model, _run_dataprep

        cfg_path = Path("coffea4bees/classifier/config/corenet/HH4b.yml")
        network_cfg = yaml.safe_load(cfg_path.read_text())

        labels = ["d4", "d3", "t4", "t3"]
        ancillary = ["xW", "nSelJets", "xbW", "year_UL16_preVFP", "year_UL17", "year_UL18"]
        arch = HCRArch(network=network_cfg)
        spec, resolved = resolve_corenet_spec(arch, labels, ancillary)
        arch.resolved = resolved

        corenet = _CoReNetNetwork(device="cpu", inputs=arch.inputs, spec=spec)
        self.assertEqual(corenet.view_names(), ["q_1234", "q_1324", "q_1423"])

        # Fine-tuning freeze leaves only head_parameters() (head_main + head_era) trainable
        prev = corenet.freeze_for_finetuning()
        trainable = {name for name, p in corenet.nn.named_parameters() if p.requires_grad}
        self.assertTrue(any(n.startswith("head_main.") for n in trainable))
        self.assertTrue(any(n.startswith("head_era.") for n in trainable))
        self.assertTrue(all(n.startswith(("head_main.", "head_era.")) for n in trainable))
        corenet.unfreeze(prev)
        self.assertEqual(
            {name: p.requires_grad for name, p in corenet.nn.named_parameters()},
            prev,
        )

        # Build synthetic inputs matching _build_tensors layout
        torch.manual_seed(42)
        n = 16
        j_pt = torch.rand(n, 4) * 150.0 + 40.0
        j_eta = (torch.rand(n, 4) - 0.5) * 4.0
        j_phi = (torch.rand(n, 4) - 0.5) * 6.0
        j_mass = torch.rand(n, 4) * 25.0 + 5.0
        j_flat = torch.cat([j_pt, j_eta, j_phi, j_mass], dim=1)

        o_pt = torch.rand(n, 8) * 80.0 + 25.0
        o_eta = (torch.rand(n, 8) - 0.5) * 4.0
        o_phi = (torch.rand(n, 8) - 0.5) * 6.0
        o_mass = torch.rand(n, 8) * 15.0 + 3.0
        o_flag = torch.ones(n, 8)
        o_flag[:, 5:] = -1.0
        o_pt[:, 5:] = -1.0
        o_eta[:, 5:] = -1.0
        o_phi[:, 5:] = -1.0
        o_mass[:, 5:] = -1.0
        o_flat = torch.cat([o_pt, o_eta, o_phi, o_mass, o_flag], dim=1)

        a = torch.zeros(n, len(ancillary))
        a[:, 0] = torch.randn(n)
        a[:, 1] = torch.randint(4, 10, (n,)).float()
        a[:, 2] = torch.randn(n)
        a[:, 3] = 1.0

        # CoReNet checkpoint round-trip via plot_inputs._build_model + _run_dataprep
        input_cfg = {
            "feature_CanJet": ["CanJet_pt", "CanJet_eta", "CanJet_phi", "CanJet_mass"],
            "feature_NotCanJet": [
                "NotCanJet_pt",
                "NotCanJet_eta",
                "NotCanJet_phi",
                "NotCanJet_mass",
                "NotCanJet_isSelJet",
            ],
            "feature_ancillary": ancillary,
            "n_NotCanJet": 8,
        }
        saved_corenet = {
            "label": labels,
            "input": input_cfg,
            "arch": arch.save(),
            "model": corenet.nn.state_dict(),
        }
        rebuilt_corenet = _build_model(saved_corenet)
        dp_corenet = _run_dataprep(rebuilt_corenet, j_flat, o_flat, a)

        # Legacy HCR checkpoint round-trip via plot_inputs._build_model + _run_dataprep
        legacy_arch = HCRArch()
        legacy_nn = LegacyHCR(
            dijetFeatures=legacy_arch.n_features,
            quadjetFeatures=legacy_arch.n_features,
            ancillaryFeatures=ancillary,
            canJetFeatures=input_cfg["feature_CanJet"],
            useOthJets="attention",
            device="cpu",
            nClasses=len(labels),
        )
        saved_legacy = {
            "label": labels,
            "input": input_cfg,
            "arch": legacy_arch.save(),
            "model": legacy_nn.state_dict(),
        }
        rebuilt_legacy = _build_model(saved_legacy)
        dp_legacy = _run_dataprep(rebuilt_legacy, j_flat, o_flat, a)

        # Shapes and numerical parity of transformed features (j, d, q, a, o).
        # Note: legacy coffea4bees/classifier/nn/blocks/HCR.py has a known
        # _idx_d2_dst = [1, 3, 4] typo (instead of [1, 3, 5]) that corrupts
        # d[:, 2, 4:6] (deltaPhi for the last two dijets); everything else is bit-exact.
        for key in ("j", "d", "q", "a", "o"):
            self.assertEqual(dp_corenet[key].shape, dp_legacy[key].shape, f"shape mismatch for {key}")
            c_t = torch.from_numpy(dp_corenet[key])
            l_t = torch.from_numpy(dp_legacy[key])
            if key == "d":
                self.assertTrue(
                    torch.allclose(c_t[:, [0, 1, 3], :], l_t[:, [0, 1, 3], :], atol=1e-4, rtol=1e-4),
                    "dataPrep parity mismatch for d (pt/eta/mass)",
                )
                self.assertTrue(
                    torch.allclose(c_t[:, 2, :4], l_t[:, 2, :4], atol=1e-4, rtol=1e-4),
                    "dataPrep parity mismatch for d (deltaPhi[:4])",
                )
            else:
                self.assertTrue(
                    torch.allclose(c_t, l_t, atol=1e-4, rtol=1e-4),
                    f"dataPrep parity mismatch for {key}",
                )

    def test_hh4b_lowpt_spec_and_dataprep_parity(self):
        from coffea4bees.classifier.nn.blocks.HCR import HCR as LegacyHCR
        from src.classifier.ml.models.HCR import (
            HCRArch,
            _CoReNetNetwork,
            resolve_corenet_spec,
        )
        from src.classifier.plot_inputs import _run_dataprep

        cfg_path = Path("coffea4bees/classifier/config/corenet/HH4b_lowpt.yml")
        network_cfg = yaml.safe_load(cfg_path.read_text())

        labels = ["d4", "d3", "t4", "t3"]
        ancillary = ["xW", "nSelJets_lowpt", "xbW", "year_UL16_preVFP", "year_UL17", "year_UL18"]
        arch = HCRArch(
            network=network_cfg,
            architecture={"n_features": 8, "use_kv_proj": True, "use_attention_gate": True},
        )
        spec, resolved = resolve_corenet_spec(arch, labels, ancillary)
        self.assertEqual(spec.min_jets, 1)
        self.assertTrue(spec.training.kv_projection)
        self.assertTrue(spec.training.attention_gate)

        corenet = _CoReNetNetwork(device="cpu", inputs=arch.inputs, spec=spec)
        legacy = LegacyHCR(
            dijetFeatures=8,
            quadjetFeatures=8,
            ancillaryFeatures=ancillary,
            canJetFeatures=("pt", "eta", "phi", "mass"),
            useOthJets="attention",
            device="cpu",
            nClasses=len(labels),
            use_attention_gate=True,
            use_kv_proj=True,
        )

        torch.manual_seed(7)
        n = 16
        j_flat = torch.cat(
            [
                torch.rand(n, 4) * 80.0 + 15.0,
                (torch.rand(n, 4) - 0.5) * 4.0,
                (torch.rand(n, 4) - 0.5) * 6.0,
                torch.rand(n, 4) * 15.0 + 3.0,
            ],
            dim=1,
        )
        o_flat = torch.cat(
            [
                torch.rand(n, 8) * 50.0 + 15.0,
                (torch.rand(n, 8) - 0.5) * 4.0,
                (torch.rand(n, 8) - 0.5) * 6.0,
                torch.rand(n, 8) * 10.0 + 2.0,
                torch.ones(n, 8),
            ],
            dim=1,
        )
        # Include nSelJets_lowpt == 1 to verify min_jets: 1 -> log(1) = 0 (no NaN)
        a = torch.zeros(n, len(ancillary))
        a[:, 0] = torch.randn(n)
        a[:, 1] = torch.arange(1, n + 1, dtype=torch.float32)
        a[:, 2] = torch.randn(n)
        a[:, 3] = 1.0

        dp_corenet = _run_dataprep(corenet, j_flat, o_flat, a)
        dp_legacy = _run_dataprep(legacy, j_flat, o_flat, a)

        a_c = torch.from_numpy(dp_corenet["a"])
        a_l = torch.from_numpy(dp_legacy["a"])
        self.assertTrue(torch.isfinite(a_c).all())
        self.assertTrue(torch.allclose(a_c, a_l, atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
