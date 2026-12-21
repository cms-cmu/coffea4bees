import unittest
import sys
import os
import awkward as ak
from coffea.nanoevents.methods import vector

sys.path.insert(0, os.getcwd())
from coffea4bees.analysis.helpers.candidates_selection_ttHbb import create_cand_jet_dijet_quadjet_ttHbb
from coffea4bees.analysis.helpers.candidates_selection import load_candidates_selection_config


class quadJetTTHbbTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        jets = {
            'pt': [[128.5, 137.2, 102.9, 77.4, 71.3, 62.1], [216.8, 111.1, 56.3, 60.3, 59.5, 12.9]],
            'eta': [[-0.47, 0.41, 2.29, -0.44, -3.07, 1.74], [1.09, 0.61, 0.49, 1.81, -0.16, 3.43]],
            'phi': [[-1.02, 1.61, 0.86, 2.96, -2.46, -1.00], [1.56, -1.58, -2.14, -1.45, -1.16, 2.35]],
            'mass': [[10.8, 13.9, 11.9, 7.6, 12.1, 11.7], [34.2, 13.6, 6.3, 9.2, 11.4, 0.0]],
            'btagScore': [[0.99, 0.99, 0.004, 0.99, -1.0, 0.019], [0.99, 0.004, 0.99, 0.81, 0.99, -1.0]],
            'bRegCorr': [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
            'puId': [[10, 10, 10, 10, 10, 10], [10, 10, 10, 10, 10, 10]],
            'jetId': [[6, 6, 6, 6, 6, 6], [6, 6, 6, 6, 6, 4]],
            'selected': [[True, True, True, True, False, True], [True, True, True, True, True, False]],
            'selected_loose': [[True, True, True, True, True, True], [True, True, True, True, True, False]],
        }

        cls.input_jets = ak.zip(
            {
                "pt": jets["pt"],
                "eta": jets["eta"],
                "phi": jets["phi"],
                "mass": jets["mass"],
                "btagScore": jets["btagScore"],
                "bRegCorr": jets["bRegCorr"],
                "puId": jets["puId"],
                "jetId": jets["jetId"],
                "selected": jets["selected"],
                "selected_loose": jets["selected_loose"],
            },
            with_name="PtEtaPhiMLorentzVector",
            behavior=vector.behavior,
        )

        class DictToClass:
            def __init__(self, data):
                for key, value in data.items():
                    setattr(self, key, value)
            def __setitem__(self, key, value):
                setattr(self, key, value)
            def __getitem__(self, key):
                return getattr(self, key)
            @property
            def fields(self):
                return list(self.__dict__.keys())

        event_dict = {
            "Jet": cls.input_jets,
            "event": ak.Array([1, 2]),
        }
        cls.event = DictToClass(event_dict)

    def test_quadJets_ttHbb(self):
        selev = create_cand_jet_dijet_quadjet_ttHbb(self.event)
        self.assertIn("quadJet_selected", selev.fields)
        self.assertIn("leadStM_selected", selev.fields)
        self.assertIn("sublStM_selected", selev.fields)
        self.assertIn("region", selev.fields)
        self.assertTrue(ak.all(selev.passDiJetMass))
        self.assertTrue(len(selev.quadJet_selected.lead.mass) == 2)

    def test_quadJets_ttHbb_optimal_balance(self):
        cand_cfg = {"sr_ttHbb": {"mode": "optimal_balance"}}
        selev = create_cand_jet_dijet_quadjet_ttHbb(self.event, cand_cfg=cand_cfg)
        self.assertIn("quadJet_selected", selev.fields)
        self.assertIn("SR", selev.region.fields)
        self.assertIn("SB", selev.region.fields)

    def test_quadJets_ttHbb_sr_mode_flag(self):
        cand_cfg = {"sr_mode": "optimal_balance"}
        selev = create_cand_jet_dijet_quadjet_ttHbb(self.event, cand_cfg=cand_cfg)
        self.assertIn("quadJet_selected", selev.fields)
        self.assertIn("SR", selev.region.fields)
        self.assertIn("SB", selev.region.fields)

    def test_quadJets_ttHbb_corner_veto_config(self):
        # Test loading the nominal thresholds (corner_veto is False by default)
        nom_cfg = load_candidates_selection_config("coffea4bees/analysis/metadata/candidates_selection_thresholds_ttHbb.yml")
        self.assertFalse(nom_cfg.get("sb_ttHbb", {}).get("corner_veto", False))
        selev_nom = create_cand_jet_dijet_quadjet_ttHbb(self.event, cand_cfg=nom_cfg)
        self.assertIn("SB", selev_nom.region.fields)

        # Test loading the corner veto thresholds option
        cv_cfg = load_candidates_selection_config("coffea4bees/analysis/metadata/candidates_selection_thresholds_ttHbb_corner_veto.yml")
        self.assertTrue(cv_cfg.get("sb_ttHbb", {}).get("corner_veto", False))
        self.assertEqual(cv_cfg.get("sb_ttHbb", {}).get("corner_m_lead", 250.0), 250.0)
        self.assertEqual(cv_cfg.get("sb_ttHbb", {}).get("corner_m_subl", 250.0), 250.0)
        selev_cv = create_cand_jet_dijet_quadjet_ttHbb(self.event, cand_cfg=cv_cfg)
        self.assertIn("SB", selev_cv.region.fields)

        from coffea4bees.analysis.helpers.candidates_selection_ttHbb import _assign_SR_SB_ttHbb

        # Test point in the corner: (280, 280) -> within [25, 500] but > 250 in both dijets
        qj_nom = ak.Array([{"lead": {"mass": 280.0}, "subl": {"mass": 280.0}}])
        _assign_SR_SB_ttHbb(qj_nom, cand_cfg=nom_cfg)
        self.assertFalse(bool(qj_nom["SR"][0]))
        self.assertTrue(bool(qj_nom["SB"][0]))  # In nominal SB

        qj_cv = ak.Array([{"lead": {"mass": 280.0}, "subl": {"mass": 280.0}}])
        _assign_SR_SB_ttHbb(qj_cv, cand_cfg=cv_cfg)
        self.assertFalse(bool(qj_cv["SR"][0]))
        self.assertFalse(bool(qj_cv["SB"][0]))  # Excluded from SB by corner veto!

        # Test point outside corner: (280, 50) -> within [25, 500], one dijet > 250 but not both
        qj_nom2 = ak.Array([{"lead": {"mass": 280.0}, "subl": {"mass": 50.0}}])
        _assign_SR_SB_ttHbb(qj_nom2, cand_cfg=nom_cfg)
        self.assertTrue(bool(qj_nom2["SB"][0]))

        qj_cv2 = ak.Array([{"lead": {"mass": 280.0}, "subl": {"mass": 50.0}}])
        _assign_SR_SB_ttHbb(qj_cv2, cand_cfg=cv_cfg)
        self.assertTrue(bool(qj_cv2["SB"][0]))  # Retained in both!

    def test_quadJets_ttHbb_sob100_polygon(self):
        from coffea4bees.analysis.helpers.candidates_selection_ttHbb import _assign_SR_SB_ttHbb

        sob_cfg = load_candidates_selection_config(
            "coffea4bees/analysis/metadata/candidates_selection_thresholds_ttHbb_sob100.yml"
        )
        self.assertEqual(sob_cfg.get("sr_ttHbb", {}).get("mode"), "sob_100")

        selev_sob = create_cand_jet_dijet_quadjet_ttHbb(self.event, cand_cfg=sob_cfg)
        self.assertIn("SR", selev_sob.region.fields)
        self.assertIn("SB", selev_sob.region.fields)

        # (130, 130) core Higgs peak -> SR
        # (200, 200) inner bulge -> SR
        # (130, 60) low-mass lobe -> SR
        # (50, 50) low-mass QCD corner -> SB
        # (400, 175) outer arm corner -> SB (trimmed by SoB_100)
        # (280, 280) corner veto -> neither SR nor SB
        pts = ak.Array([
            {"lead": {"mass": 130.0}, "subl": {"mass": 130.0}},
            {"lead": {"mass": 200.0}, "subl": {"mass": 200.0}},
            {"lead": {"mass": 130.0}, "subl": {"mass": 60.0}},
            {"lead": {"mass": 50.0},  "subl": {"mass": 50.0}},
            {"lead": {"mass": 400.0}, "subl": {"mass": 175.0}},
            {"lead": {"mass": 280.0}, "subl": {"mass": 280.0}},
        ])
        _assign_SR_SB_ttHbb(pts, cand_cfg=sob_cfg)
        self.assertEqual([bool(v) for v in pts["SR"]], [True, True, True, False, False, False])
        self.assertEqual([bool(v) for v in pts["SB"]], [False, False, False, True, True, False])

    def test_quadJets_ttHbb_sob100_njets5(self):
        from coffea4bees.analysis.helpers.candidates_selection_ttHbb import _assign_SR_SB_ttHbb

        nj5_cfg = load_candidates_selection_config(
            "coffea4bees/analysis/metadata/candidates_selection_thresholds_ttHbb_sob100_njets5.yml"
        )
        self.assertEqual(nj5_cfg.get("sr_ttHbb", {}).get("n_jets_min"), 5)
        self.assertTrue(nj5_cfg.get("sb_ttHbb", {}).get("include_sr_low_njets", False))

        ev_nj5 = type(self.event)({
            "Jet": self.input_jets,
            "event": ak.Array([1, 2]),
            "nJet_selected": ak.Array([4, 5]),
        })
        selev_nj5 = create_cand_jet_dijet_quadjet_ttHbb(ev_nj5, cand_cfg=nj5_cfg)
        self.assertIn("SR", selev_nj5.region.fields)
        self.assertIn("SB", selev_nj5.region.fields)
        # No nJet_selected == 4 event should be in SR
        self.assertFalse(bool(ak.any(selev_nj5.region.SR & (selev_nj5.nJet_selected == 4))))

        # 6 test points:
        # 0: (130, 130), nJets=5 -> SR
        # 1: (130, 130), nJets=4 -> moved from old SR into SB
        # 2: (200, 200), nJets=6 -> SR
        # 3: (50, 50),   nJets=4 -> SB
        # 4: (50, 50),   nJets=5 -> SB
        # 5: (280, 280), nJets=4 -> corner veto (neither SR nor SB)
        pts = ak.Array([
            {"lead": {"mass": 130.0}, "subl": {"mass": 130.0}},
            {"lead": {"mass": 130.0}, "subl": {"mass": 130.0}},
            {"lead": {"mass": 200.0}, "subl": {"mass": 200.0}},
            {"lead": {"mass": 50.0},  "subl": {"mass": 50.0}},
            {"lead": {"mass": 50.0},  "subl": {"mass": 50.0}},
            {"lead": {"mass": 280.0}, "subl": {"mass": 280.0}},
        ])
        njets = ak.Array([5, 4, 6, 4, 5, 4])
        _assign_SR_SB_ttHbb(pts, cand_cfg=nj5_cfg, nJet_selected=njets)
        self.assertEqual([bool(v) for v in pts["SR"]], [True, False, True, False, False, False])
        self.assertEqual([bool(v) for v in pts["SB"]], [False, True, False, True, True, False])


if __name__ == '__main__':
    unittest.main()

