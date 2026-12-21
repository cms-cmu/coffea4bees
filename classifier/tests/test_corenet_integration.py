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

    def test_fold_mask_parity_with_skimmer(self):
        import numpy as np
        from src.classifier.ml.skimmer import KFold, RandomKFold
        from src.classifier.config.setting.ml import KFold as KFoldCfg, SplitterKeys
        from coffea4bees.analysis.helpers.classifier.CoReNet import _FoldMask

        event_ids = np.arange(1000, 1128, dtype=np.uint64)
        batch = {KFoldCfg.offset: torch.from_numpy(event_ids.view(np.int64))}

        for offset in range(3):
            ref_kf = KFold(3, offset).split(batch)[SplitterKeys.validation].numpy()
            got_kf = _FoldMask(3, offset)(event_ids)
            self.assertTrue(np.array_equal(ref_kf, got_kf))

            seed = (12345, "kfold", 0)
            ref_rkf = RandomKFold(seed=seed, kfolds=3, offset=offset).split(batch)[SplitterKeys.validation].numpy()
            got_rkf = _FoldMask(3, offset, seed=seed)(event_ids)
            self.assertTrue(np.array_equal(ref_rkf, got_rkf))

    def test_onnx_export_and_corenet_ensemble_parity(self):
        import importlib.util
        import json
        import pickle
        import tempfile
        import awkward as ak
        import numpy as np

        if not (importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime")):
            self.skipTest("onnx and onnxruntime are required for ONNX export + parity test")

        from src.classifier.ml.models.HCR import (
            HCRArch,
            _CoReNetNetwork,
            export_corenet_onnx,
            resolve_corenet_spec,
        )
        from coffea4bees.analysis.helpers.classifier.CoReNet import (
            CoReNetEnsemble,
            is_corenet_onnx,
        )
        from coffea4bees.analysis.helpers.SvB_helpers import compute_SvB
        from coffea4bees.analysis.helpers.SvB_helpers_ttHbb import compute_SvB_ttHbb

        cfg_path = Path("coffea4bees/classifier/config/corenet/HH4b.yml")
        network_cfg = yaml.safe_load(cfg_path.read_text())
        labels = ["multijet", "ttbar", "ZZ", "ZH", "ggF"]
        ancillary = ["xW", "nSelJets", "xbW", "year_UL16_preVFP", "year_UL17", "year_UL18"]

        arch = HCRArch(network=network_cfg)
        spec, resolved = resolve_corenet_spec(arch, labels, ancillary)
        arch.resolved = resolved

        input_meta = {
            "feature_ancillary": ancillary,
            "feature_CanJet": ["pt", "eta", "phi", "mass"],
            "feature_NotCanJet": ["pt", "eta", "phi", "mass", "isSelJet"],
            "n_NotCanJet": 8,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            models_pt = []
            history_entries = []
            for fold in range(3):
                torch.manual_seed(10 + fold)
                cn = _CoReNetNetwork(torch.device("cpu"), arch.inputs, spec)
                cn.nn.train()
                # Initialize GBN stats on a valid batch
                n_init = 32
                b_init = torch.cat(
                    [
                        torch.rand(n_init, 4, 4) * 40.0 + 15.0,
                        torch.ones(n_init, 1, 4),
                    ],
                    dim=1,
                )
                o_init = torch.cat(
                    [
                        torch.rand(n_init, 4, 8) * 30.0 + 15.0,
                        torch.ones(n_init, 1, 8),
                    ],
                    dim=1,
                )
                a_init = torch.zeros(n_init, len(ancillary))
                a_init[:, 0] = torch.randn(n_init)
                a_init[:, 1] = torch.randint(4, 10, (n_init,)).float()
                a_init[:, 2] = torch.randn(n_init)
                a_init[:, 5] = 1.0
                with torch.no_grad():
                    cn.nn.updateMeanStd({"b": b_init, "other": o_init, "event": a_init})
                cn.nn.initMeanStd()
                cn.nn.eval()
                models_pt.append(cn)

                onnx_path = tmp / f"model_fold{fold}.onnx"
                meta = export_corenet_onnx(
                    cn,
                    input_meta=input_meta,
                    onnx_path=onnx_path,
                    opset=17,
                    atol=1e-4,
                    require_onnx=True,
                )
                self.assertIsNotNone(meta)
                self.assertLess(meta["max_abs_diff"], 1e-4)
                self.assertEqual(meta["views"], ["q_1234", "q_1324", "q_1423"])
                history_entries.append(
                    {
                        "metadata": {"kfolds": 3, "offset": fold, "seed": [42, "kfold", 0]},
                        "history": [
                            {"stage": "Output", "name": "Final", "path": f"model_fold{fold}.pkl", "relative": True},
                            {"stage": "Output", "name": "Final_onnx", "path": f"model_fold{fold}.onnx", "relative": True},
                        ],
                    }
                )

            result_json = tmp / "result.json"
            result_json.write_text(json.dumps({"models": history_entries}))

            # Auto-detection works for both name="Final" (sibling .onnx) and name="Final_onnx"
            cfg_final = [{"path": str(result_json), "name": "Final"}]
            cfg_onnx = [{"path": str(result_json), "name": "Final_onnx"}]
            self.assertTrue(is_corenet_onnx(cfg_final))
            self.assertTrue(is_corenet_onnx(cfg_onnx))

            ensemble = CoReNetEnsemble(cfg_final)
            # Verify pickle round-trip (lazy session init for Dask/Condor workers)
            ensemble = pickle.loads(pickle.dumps(ensemble))

            # Build synthetic awkward events (variable-length notCanJet_coffea including 0-jet events)
            rng = np.random.default_rng(123)
            n = 25
            can_pt = rng.uniform(30.0, 150.0, size=(n, 4)).astype(np.float32)
            can_eta = rng.uniform(-2.0, 2.0, size=(n, 4)).astype(np.float32)
            can_phi = rng.uniform(-3.0, 3.0, size=(n, 4)).astype(np.float32)
            can_mass = rng.uniform(5.0, 25.0, size=(n, 4)).astype(np.float32)

            nc_counts = [0 if i % 5 == 0 else int(rng.integers(1, 10)) for i in range(n)]
            nc_pt = ak.Array([rng.uniform(20.0, 80.0, size=c).astype(np.float32) for c in nc_counts])
            nc_eta = ak.Array([rng.uniform(-2.4, 2.4, size=c).astype(np.float32) for c in nc_counts])
            nc_phi = ak.Array([rng.uniform(-3.1, 3.1, size=c).astype(np.float32) for c in nc_counts])
            nc_mass = ak.Array([rng.uniform(4.0, 15.0, size=c).astype(np.float32) for c in nc_counts])
            nc_sel = ak.Array([np.ones(c, dtype=np.float32) for c in nc_counts])

            events = ak.zip(
                {
                    "event": np.arange(100, 100 + n, dtype=np.uint64),
                    "nJet_selected": rng.integers(4, 9, size=n).astype(np.int32),
                    "xW": rng.normal(0.0, 1.0, size=n).astype(np.float32),
                    "xbW": rng.normal(0.0, 1.0, size=n).astype(np.float32),
                    "canJet": ak.zip({"pt": can_pt, "eta": can_eta, "phi": can_phi, "mass": can_mass}),
                    "notCanJet_coffea": ak.zip(
                        {"pt": nc_pt, "eta": nc_eta, "phi": nc_phi, "mass": nc_mass, "isSelJet": nc_sel}
                    ),
                },
                depth_limit=1,
            )
            events = ak.with_parameter(events, "metadata", {"year": "UL18"})
            # Mimic coffea NanoEventsArray .metadata attribute
            class _EventView:
                def __init__(self, arr, metadata):
                    self._arr = arr
                    self.metadata = metadata
                def __len__(self):
                    return len(self._arr)
                def __getattr__(self, item):
                    return getattr(self._arr, item)
                def __getitem__(self, item):
                    res = self._arr[item]
                    if isinstance(item, (np.ndarray, slice)):
                        return _EventView(res, self.metadata)
                    return res
                @property
                def fields(self):
                    return self._arr.fields

            ev = _EventView(events, {"year": "UL18"})
            c_ort, q_ort = ensemble(ev)
            self.assertEqual(c_ort.shape, (n, len(labels)))
            self.assertEqual(q_ort.shape, (n, 3))

            # Compare against PyTorch CoReNet per fold
            feeds = ensemble._build_inputs(ev)
            ev_ids = np.arange(100, 100 + n, dtype=np.uint64)
            c_ref = np.zeros_like(c_ort)
            q_ref = np.zeros_like(q_ort)
            for fold, cn in enumerate(models_pt):
                mask = ensemble._folds[fold](ev_ids)
                if not np.any(mask):
                    continue
                pt_in = {k: torch.from_numpy(v[mask]) for k, v in feeds.items()}
                with torch.no_grad():
                    c_log, q_log = cn.forward(pt_in)
                    c_ref[mask] = F.softmax(c_log, dim=1).numpy()
                    q_ref[mask] = F.softmax(q_log, dim=1).numpy()

            max_c = float(np.max(np.abs(c_ort - c_ref)))
            max_q = float(np.max(np.abs(q_ort - q_ref)))
            self.assertLess(max_c, 1e-4, f"class prob diff {max_c}")
            self.assertLess(max_q, 1e-4, f"view prob diff {max_q}")

    def test_tthbb_spec_dataprep_and_onnx_ensemble_parity(self):
        import importlib.util
        import json
        import tempfile
        import awkward as ak
        import numpy as np

        from src.classifier.nn.blocks.HCR import HCR as LegacyHCR
        from src.classifier.ml.models.HCR import (
            HCRArch,
            _CoReNetNetwork,
            export_corenet_onnx,
            resolve_corenet_spec,
        )
        from src.classifier.plot_inputs import _run_dataprep
        from coffea4bees.classifier.config.model.HCR.SvB.ttHbb.baseline import Eval as SvBttHbbEval

        cfg_path = Path("coffea4bees/classifier/config/corenet/HH4b.yml")
        network_cfg = yaml.safe_load(cfg_path.read_text())
        labels = ["multijet", "ttbar", "ttHbb"]
        ancillary = [
            "xW",
            "nSelJets",
            "xbW",
            "year_UL16_preVFP",
            "year_UL16_postVFP",
            "year_UL17",
            "year_UL18",
        ]

        arch = HCRArch(
            network=network_cfg,
            architecture={"n_features": 8, "use_kv_proj": False, "use_attention_gate": False},
        )
        spec, resolved = resolve_corenet_spec(arch, labels, ancillary)
        arch.resolved = resolved
        self.assertEqual(resolved["labels"], labels)
        self.assertEqual(resolved["event"], ancillary)

        # 1) dataPrep parity vs legacy HCR for ttHbb 3-class + 4-year ancillary layout
        corenet = _CoReNetNetwork(device="cpu", inputs=arch.inputs, spec=spec)
        self.assertEqual(corenet.view_names(), ["q_1234", "q_1324", "q_1423"])
        legacy = LegacyHCR(
            dijetFeatures=8,
            quadjetFeatures=8,
            ancillaryFeatures=ancillary,
            canJetFeatures=("pt", "eta", "phi", "mass"),
            useOthJets="attention",
            device="cpu",
            nClasses=len(labels),
            use_attention_gate=False,
            use_kv_proj=False,
        )

        torch.manual_seed(99)
        n_dp = 16
        j_flat = torch.cat(
            [
                torch.rand(n_dp, 4) * 140.0 + 40.0,
                (torch.rand(n_dp, 4) - 0.5) * 4.0,
                (torch.rand(n_dp, 4) - 0.5) * 6.0,
                torch.rand(n_dp, 4) * 20.0 + 5.0,
            ],
            dim=1,
        )
        o_flat = torch.cat(
            [
                torch.rand(n_dp, 8) * 70.0 + 25.0,
                (torch.rand(n_dp, 8) - 0.5) * 4.0,
                (torch.rand(n_dp, 8) - 0.5) * 6.0,
                torch.rand(n_dp, 8) * 15.0 + 3.0,
                torch.ones(n_dp, 8),
            ],
            dim=1,
        )
        a_dp = torch.zeros(n_dp, len(ancillary))
        a_dp[:, 0] = torch.randn(n_dp)
        a_dp[:, 1] = torch.randint(4, 10, (n_dp,)).float()
        a_dp[:, 2] = torch.randn(n_dp)
        a_dp[:, 6] = 1.0  # UL18

        dp_c = _run_dataprep(corenet, j_flat, o_flat, a_dp)
        dp_l = _run_dataprep(legacy, j_flat, o_flat, a_dp)
        for key in ("j", "q", "a", "o"):
            self.assertTrue(
                torch.allclose(torch.from_numpy(dp_c[key]), torch.from_numpy(dp_l[key]), atol=1e-4, rtol=1e-4),
                f"ttHbb dataPrep parity mismatch for {key}",
            )

        # 2) Verify ttHbb SvB Eval.output_definition keys
        dummy_batch = {
            "q_1234": np.ones(4),
            "q_1324": np.ones(4),
            "q_1423": np.ones(4),
            "p_multijet": np.full(4, 0.5),
            "p_ttbar": np.full(4, 0.3),
            "p_ttHbb": np.full(4, 0.2),
        }
        out_def = SvBttHbbEval.output_definition(dummy_batch)
        for k in ("q_1234", "q_1324", "q_1423", "p_multijet", "p_ttbar", "p_ttHbb", "p_bkg", "p_sig"):
            self.assertIn(k, out_def)

        # 3) 3-fold ONNX export + CoReNetEnsemble + compute_SvB_ttHbb parity
        if not (importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime")):
            self.skipTest("onnx and onnxruntime are required for ttHbb ONNX export + parity test")

        from coffea4bees.analysis.helpers.classifier.CoReNet import CoReNetEnsemble
        from coffea4bees.analysis.helpers.SvB_helpers_ttHbb import compute_SvB_ttHbb

        input_meta = {
            "feature_ancillary": ancillary,
            "feature_CanJet": ["pt", "eta", "phi", "mass"],
            "feature_NotCanJet": ["pt", "eta", "phi", "mass", "isSelJet"],
            "n_NotCanJet": 8,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            models_pt = []
            history_entries = []
            for fold in range(3):
                torch.manual_seed(200 + fold)
                cn = _CoReNetNetwork(torch.device("cpu"), arch.inputs, spec)
                cn.nn.train()
                n_init = 32
                b_init = torch.cat([torch.rand(n_init, 4, 4) * 40.0 + 15.0, torch.ones(n_init, 1, 4)], dim=1)
                o_init = torch.cat([torch.rand(n_init, 4, 8) * 30.0 + 15.0, torch.ones(n_init, 1, 8)], dim=1)
                a_init = torch.zeros(n_init, len(ancillary))
                a_init[:, 0] = torch.randn(n_init)
                a_init[:, 1] = torch.randint(4, 10, (n_init,)).float()
                a_init[:, 2] = torch.randn(n_init)
                a_init[:, 6] = 1.0
                with torch.no_grad():
                    cn.nn.updateMeanStd({"b": b_init, "other": o_init, "event": a_init})
                cn.nn.initMeanStd()
                cn.nn.eval()
                models_pt.append(cn)

                onnx_path = tmp / f"tthbb_fold{fold}.onnx"
                meta = export_corenet_onnx(
                    cn, input_meta=input_meta, onnx_path=onnx_path, opset=17, atol=1e-4, require_onnx=True
                )
                self.assertLess(meta["max_abs_diff"], 1e-4)
                history_entries.append(
                    {
                        "metadata": {"kfolds": 3, "offset": fold, "seed": [77, "kfold", 0]},
                        "history": [
                            {"stage": "Output", "name": "Final_onnx", "path": f"tthbb_fold{fold}.onnx", "relative": True},
                        ],
                    }
                )

            result_json = tmp / "result.json"
            result_json.write_text(json.dumps({"models": history_entries}))
            ensemble = CoReNetEnsemble([{"path": str(result_json), "name": "Final_onnx"}])
            self.assertEqual(ensemble.classes, labels)

            rng = np.random.default_rng(456)
            n = 20
            nc_counts = [int(rng.integers(1, 9)) for _ in range(n)]
            events = ak.zip(
                {
                    "event": np.arange(500, 500 + n, dtype=np.uint64),
                    "nJet_selected": rng.integers(4, 10, size=n).astype(np.int32),
                    "xW": rng.normal(0.0, 1.0, size=n).astype(np.float32),
                    "xbW": rng.normal(0.0, 1.0, size=n).astype(np.float32),
                    "canJet": ak.zip(
                        {
                            "pt": rng.uniform(30.0, 150.0, size=(n, 4)).astype(np.float32),
                            "eta": rng.uniform(-2.0, 2.0, size=(n, 4)).astype(np.float32),
                            "phi": rng.uniform(-3.0, 3.0, size=(n, 4)).astype(np.float32),
                            "mass": rng.uniform(5.0, 25.0, size=(n, 4)).astype(np.float32),
                        }
                    ),
                    "notCanJet_coffea": ak.zip(
                        {
                            "pt": ak.Array([rng.uniform(20.0, 80.0, size=c).astype(np.float32) for c in nc_counts]),
                            "eta": ak.Array([rng.uniform(-2.4, 2.4, size=c).astype(np.float32) for c in nc_counts]),
                            "phi": ak.Array([rng.uniform(-3.1, 3.1, size=c).astype(np.float32) for c in nc_counts]),
                            "mass": ak.Array([rng.uniform(4.0, 15.0, size=c).astype(np.float32) for c in nc_counts]),
                            "isSelJet": ak.Array([np.ones(c, dtype=np.float32) for c in nc_counts]),
                        }
                    ),
                },
                depth_limit=1,
            )

            class _EventView:
                def __init__(self, arr, metadata):
                    self._arr = arr
                    self.metadata = metadata
                def __len__(self):
                    return len(self._arr)
                def __getattr__(self, item):
                    return getattr(self._arr, item)
                def __getitem__(self, item):
                    res = self._arr[item]
                    if isinstance(item, (np.ndarray, slice)):
                        return _EventView(res, self.metadata)
                    return res
                def __setitem__(self, key, val):
                    self._arr[key] = val
                @property
                def fields(self):
                    return self._arr.fields

            ev = _EventView(events, {"year": "UL18"})
            c_ort, q_ort = ensemble(ev)
            feeds = ensemble._build_inputs(ev)
            ev_ids = np.arange(500, 500 + n, dtype=np.uint64)
            c_ref = np.zeros_like(c_ort)
            q_ref = np.zeros_like(q_ort)
            for fold, cn in enumerate(models_pt):
                mask = ensemble._folds[fold](ev_ids)
                if not np.any(mask):
                    continue
                pt_in = {k: torch.from_numpy(v[mask]) for k, v in feeds.items()}
                with torch.no_grad():
                    c_log, q_log = cn.forward(pt_in)
                    c_ref[mask] = F.softmax(c_log, dim=1).numpy()
                    q_ref[mask] = F.softmax(q_log, dim=1).numpy()

            self.assertLess(float(np.max(np.abs(c_ort - c_ref))), 1e-4)
            self.assertLess(float(np.max(np.abs(q_ort - q_ref))), 1e-4)

            # Verify compute_SvB_ttHbb populates SvB_MA fields cleanly
            compute_SvB_ttHbb(ev, np.ones(n, dtype=bool), doCheck=False, SvB_MA=ensemble)
            for field in ("pmj", "ptt", "pttHbb", "ps_ttHbb", "tt_vs_mj"):
                self.assertIn(field, ev["SvB_MA"].fields)

    def test_extra_canjet_features_sync_in_resolve_corenet_spec(self):
        from src.classifier.config.setting.HCR import Input
        from src.classifier.ml.models.HCR import (
            HCRArch,
            _CoReNetNetwork,
            resolve_corenet_spec,
        )

        network_cfg = yaml.safe_load(
            Path("coffea4bees/classifier/config/corenet/HH4b.yml").read_text()
        )
        extra_can = ["pt", "eta", "phi", "mass", "btagScore", "btagPNetCvB"]
        arch = HCRArch(network=network_cfg)
        spec, resolved = resolve_corenet_spec(
            arch,
            ["d4", "d3", "t4", "t3"],
            ["xW", "nSelJets", "xbW"],
            canjet_features=extra_can,
        )
        self.assertEqual(resolved["objects"]["canjets"]["features"], extra_can)
        corenet = _CoReNetNetwork(device="cpu", inputs=arch.inputs, spec=spec)

        n = 8
        batch = {
            Input.CanJet: torch.rand(n, len(extra_can), 4) + 1.0,
            Input.NotCanJet: torch.ones(n, 5, 8),
            Input.ancillary: torch.tensor([[0.5, 5.0, 0.5]] * n, dtype=torch.float32),
        }
        inputs = corenet.inputs(batch, device="cpu")
        corenet.nn.eval()
        with torch.no_grad():
            c, q = corenet.forward(inputs)
        self.assertEqual(c.shape, (n, 4))
        self.assertEqual(q.shape, (n, 3))
        self.assertTrue(torch.isfinite(c).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
