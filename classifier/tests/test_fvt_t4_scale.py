from types import SimpleNamespace

import numpy as np
import pytest
import torch

from coffea4bees.classifier.config.model.HCR.FvT.baseline import Eval, rescale_t4_probs
from src.classifier.config.setting.HCR import Input, MassRegion, Output
from src.classifier.config.state.label import MultiClass
from src.classifier.ml.benchmarks.fit_quality import FvTFitQuality


def test_rescale_t4_probs_recovers_unscaled_bayes_optimum():
    # True unscaled weights for classes (d4, d3, t4, t3)
    w_true = torch.tensor(
        [
            [4.0, 10.0, 0.5, 1.5],
            [2.0, 8.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    k = 5.0
    w_scaled = w_true.clone()
    w_scaled[:, 2] *= k

    p_true = w_true / w_true.sum(dim=1, keepdim=True)
    p_scaled = w_scaled / w_scaled.sum(dim=1, keepdim=True)

    batch = {
        "q_1234": torch.tensor([0.5, 0.2]),
        "q_1324": torch.tensor([0.3, 0.5]),
        "q_1423": torch.tensor([0.2, 0.3]),
        "p_d4": p_scaled[:, 0],
        "p_d3": p_scaled[:, 1],
        "p_t4": p_scaled[:, 2],
        "p_t3": p_scaled[:, 3],
    }

    rescaled = rescale_t4_probs(batch, k)
    assert torch.allclose(rescaled["p_d4"], p_true[:, 0], atol=1e-6)
    assert torch.allclose(rescaled["p_d3"], p_true[:, 1], atol=1e-6)
    assert torch.allclose(rescaled["p_t4"], p_true[:, 2], atol=1e-6)
    assert torch.allclose(rescaled["p_t3"], p_true[:, 3], atol=1e-6)

    # Eval.output_definition with --ttbar-4b-scale 5 should produce unscaled p_t4, p_m4, FvT
    ev = Eval.__new__(Eval)
    ev.opts = SimpleNamespace(ttbar_4b_scale=k)
    out = ev.output_definition(batch)

    expected_m4 = p_true[:, 0] - p_true[:, 2]
    expected_fvt = expected_m4 / p_true[:, 1]
    assert torch.allclose(out["p_t4"], p_true[:, 2], atol=1e-6)
    assert torch.allclose(out["p_m4"], expected_m4, atol=1e-6)
    assert torch.allclose(out["FvT"], expected_fvt, atol=1e-6)
    assert torch.allclose(out["p_4b"], p_true[:, 0] + p_true[:, 2], atol=1e-6)
    assert torch.allclose(out["p_3b"], p_true[:, 1] + p_true[:, 3], atol=1e-6)


def test_fit_quality_unscales_t4_probs_and_weights(monkeypatch):
    monkeypatch.setattr(MultiClass, "labels", ("d4", "d3", "t4", "t3"))

    k = 5.0
    # Construct 4 events (one per class) with Bayes-optimal scaled probabilities
    # True weights: d4=4, d3=10, t4=1, t3=2 -> sum=17
    w_true = torch.tensor([4.0, 10.0, 1.0, 2.0])
    w_scaled = w_true.clone()
    w_scaled[2] *= k  # t4 weight multiplied by k during dataset preprocessing

    p_true = (w_true / w_true.sum()).unsqueeze(0).repeat(4, 1)
    p_scaled = (w_scaled / w_scaled.sum()).unsqueeze(0).repeat(4, 1)

    batch = {
        Output.class_prob: p_scaled,
        Input.label: torch.tensor([0, 1, 2, 3]),
        Input.weight: w_scaled,
        Input.region: torch.tensor([MassRegion.SB] * 4),
    }

    fq = FvTFitQuality(source="d3", source_floor=1e-6, t4_scale=k)
    fq.update(batch)
    summary = fq.to_json()

    assert summary["ttbar_mc_comparison"]["true_mc_t4_weight"] == pytest.approx(1.0, abs=1e-4)
    assert summary["ttbar_mc_comparison"]["calib_t4_prob_to_mc"] == pytest.approx(1.0, abs=1e-4)
    assert summary["ttbar_mc_comparison"]["transfer_d3_to_t4_to_mc"] == pytest.approx(1.0, abs=1e-4)
    assert fq.sum_w_t4_pred == pytest.approx(float((w_true * p_true[:, 2]).sum()), rel=1e-5)
