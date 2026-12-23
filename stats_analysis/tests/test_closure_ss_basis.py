"""Unit tests verifying spurious-signal evaluation uses max(variance, bias) basis."""

import os
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

# Ensure coffea4bees root is importable when run directly
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from stats_analysis.two_stage_closure import config as tsc_config
from stats_analysis.two_stage_closure.fitter import closure


class _FakeSignal:
    def __init__(self, values):
        self._values = values

    def GetBinContent(self, b):
        return self._values[b - 1]


class _FakeMultijet:
    def __init__(self, basis, c_up, h, sig_vals):
        self.basis = basis
        self.cUp = {basis: c_up}
        self.cDown = {basis: [-v for v in c_up]}
        self.h = np.array(h, dtype=float)
        self.signal = _FakeSignal(sig_vals)


class _FakeClosure:
    def __init__(self, channel, mj_basis, bias_basis, fprob_ss, ss_val, ss_err, c_up_by_basis):
        self.channel = channel
        self.nBins_rebin = 2
        self.basis = bias_basis
        self.ss_basis = max(mj_basis, bias_basis)
        self.multijet = _FakeMultijet(
            basis=mj_basis,
            c_up=[0.1] * (mj_basis + 1),
            h=[100.0, 100.0],
            sig_vals=[10.0, 20.0],
        )
        self.basis_element = {i: np.array([1.0, -1.0]) for i in range(self.ss_basis + 1)}
        self.cUp = {b: dict(vals) for b, vals in c_up_by_basis.items()}
        self.cDown = {b: {k: -v for k, v in vals.items()} for b, vals in c_up_by_basis.items()}
        self.fProb_ss = dict(fprob_ss)
        self.spuriousSignal = dict(ss_val)
        self.spuriousSignalError = dict(ss_err)


class TestClosureSpuriousSignalBasis(unittest.TestCase):
    def _run_write(self, fake_obj):
        with tempfile.TemporaryDirectory() as tmp:
            pkl_path = os.path.join(tmp, "closure.pkl")
            with patch.object(tsc_config, "closure_file_out_pkl", pkl_path), \
                 patch.object(tsc_config, "channel", fake_obj.channel), \
                 patch.object(tsc_config, "HAS_MPL", False):
                closure.writeClosureResults(fake_obj, basis=fake_obj.basis)
            with open(pkl_path, "rb") as f:
                return pickle.load(f)

    def test_ss_gate_uses_max_basis_not_bias_basis_when_bias_lower(self):
        """bias=-1 trips fProb_ss=0.96, but max(4, -1)=4 has fProb_ss=0.80 -> SS must stay OFF."""
        fake = _FakeClosure(
            channel="ttHbb",
            mj_basis=4,
            bias_basis=-1,
            fprob_ss={-1: 0.96, 4: 0.80},
            ss_val={-1: 0.49, 4: 0.10},
            ss_err={-1: 0.10, 4: 0.10},
            c_up_by_basis={
                -1: {i: 0.1 for i in range(5)},
                4: {i: 0.2 for i in range(5)},
            },
        )
        systs = self._run_write(fake)
        self.assertNotIn("spurious_signal_ttHbbUp", systs)
        self.assertNotIn("spurious_signal_ttHbbDown", systs)
        # Variance terms come from multijet.basis, and bias terms stay from self.basis=-1 (none inflated here)
        self.assertIn("basis0_vari_ttHbbUp", systs)
        self.assertNotIn("basis0_bias_ttHbbUp", systs)

    def test_ss_gate_turns_on_when_max_basis_trips(self):
        """bias=-1 has fProb_ss=0.80, but max(4, -1)=4 has fProb_ss=0.97 -> SS uses basis 4."""
        fake = _FakeClosure(
            channel="ttHbb",
            mj_basis=4,
            bias_basis=-1,
            fprob_ss={-1: 0.80, 4: 0.97},
            ss_val={-1: 0.05, 4: 0.30},
            ss_err={-1: 0.05, 4: 0.40},
            c_up_by_basis={
                -1: {i: 0.1 for i in range(5)},
                4: {i: 0.2 for i in range(5)},
            },
        )
        systs = self._run_write(fake)
        self.assertIn("spurious_signal_ttHbbUp", systs)
        self.assertIn("spurious_signal_ttHbbDown", systs)
        # ss_tot = sqrt(0.3^2 + 0.4^2) = 0.5; sig_rel = [0.1, 0.2] -> [1.05, 1.10]
        np.testing.assert_allclose(systs["spurious_signal_ttHbbUp"], [1.05, 1.10])
        np.testing.assert_allclose(systs["spurious_signal_ttHbbDown"], [0.95, 0.90])

    def test_bias_terms_still_taken_from_selected_bias_basis(self):
        """When bias_basis=1 < multijet.basis=4, bias nuisances still reflect cUp[1], not cUp[4]."""
        c_up_1 = {0: 0.1, 1: 0.2, 2: 0.1, 3: 0.1, 4: 0.1}
        c_up_4 = {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5}
        fake = _FakeClosure(
            channel="ttHbb",
            mj_basis=4,
            bias_basis=1,
            fprob_ss={1: 0.96, 4: 0.50},
            ss_val={1: 0.40, 4: 0.05},
            ss_err={1: 0.10, 4: 0.05},
            c_up_by_basis={1: c_up_1, 4: c_up_4},
        )
        systs = self._run_write(fake)
        self.assertNotIn("spurious_signal_ttHbbUp", systs)
        self.assertIn("basis1_bias_ttHbbUp", systs)
        self.assertNotIn("basis0_bias_ttHbbUp", systs)
        self.assertNotIn("basis2_bias_ttHbbUp", systs)
        expected_bias_1 = (0.2**2 - 0.1**2) ** 0.5
        np.testing.assert_allclose(systs["basis1_bias_ttHbbUp"], [1.0 + expected_bias_1, 1.0 - expected_bias_1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
