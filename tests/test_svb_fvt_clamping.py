import unittest
import numpy as np
import pandas as pd


class TestSvBFvTClamping(unittest.TestCase):
    def test_clamp_ttbar_fvt(self):
        from coffea4bees.classifier.config.dataset.HCR.SvB import _clamp_ttbar_fvt

        df = pd.DataFrame({
            "weight": [1.0, 2.0, 3.0, 4.0],
            "p_d4":   [0.5, 0.2, 0.0, 0.4],
            "p_t4":   [0.3, 0.8, 0.5, 0.0],
        })
        out = _clamp_ttbar_fvt(df.copy())
        # row 0: pt4 <= pd4 -> 1.0 * 1.0 = 1.0
        # row 1: pt4 > pd4  -> 2.0 * (0.2 / 0.8) = 0.5
        # row 2: pd4 == 0   -> 3.0 * 0.0 = 0.0
        # row 3: pt4 == 0   -> 4.0 * 1.0 = 4.0 (safe no div-by-zero)
        np.testing.assert_allclose(out["weight"].to_numpy(), [1.0, 0.5, 0.0, 4.0])

    def test_reweight_bkg_total(self):
        from coffea4bees.classifier.config.dataset.HCR.SvB import _reweight_bkg_total

        df = pd.DataFrame({
            "weight": [2.0, 3.0, 4.0],
            "p_d4":   [0.4, 0.5, 0.2],
            "p_d3":   [0.8, 0.001, 0.5],
        })
        out_no_floor = _reweight_bkg_total(df.copy(), pd3_floor=0.0)
        np.testing.assert_allclose(
            out_no_floor["weight"].to_numpy(),
            [2.0 * 0.4 / 0.8, 3.0 * 0.5 / 0.001, 4.0 * 0.2 / 0.5],
        )

        out_floor = _reweight_bkg_total(df.copy(), pd3_floor=0.01)
        np.testing.assert_allclose(
            out_floor["weight"].to_numpy(),
            [2.0 * 0.4 / 0.8, 3.0 * 0.5 / 0.01, 4.0 * 0.2 / 0.5],
        )

    def test_tthbb_eval_output_definition_2class_and_3class(self):
        from coffea4bees.classifier.config.model.HCR.SvB.ttHbb.baseline import Eval

        batch_3c = {
            "p_multijet": np.array([0.5, 0.2]),
            "p_ttbar": np.array([0.3, 0.1]),
            "p_ttHbb": np.array([0.2, 0.7]),
        }
        out_3c = Eval.output_definition(batch_3c)
        self.assertIn("p_ttbar", out_3c)
        np.testing.assert_allclose(out_3c["p_bkg"], [0.8, 0.3])
        np.testing.assert_allclose(out_3c["p_sig"], [0.2, 0.7])

        batch_2c = {
            "p_multijet": np.array([0.8, 0.3]),
            "p_ttHbb": np.array([0.2, 0.7]),
        }
        out_2c = Eval.output_definition(batch_2c)
        self.assertNotIn("p_ttbar", out_2c)
        np.testing.assert_allclose(out_2c["p_bkg"], [0.8, 0.3])
        np.testing.assert_allclose(out_2c["p_sig"], [0.2, 0.7])


if __name__ == "__main__":
    unittest.main()
