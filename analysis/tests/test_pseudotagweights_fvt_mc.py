"""Unit tests for add_pseudotagweights FvT reweighting guard on MC vs data."""
import sys
from pathlib import Path
import unittest

import awkward as ak
import numpy as np
from coffea.analysis_tools import Weights

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coffea4bees.analysis.helpers.event_weights import add_pseudotagweights


def _make_dummy_event(n_events: int = 4):
    """Build a minimal awkward event array with Jet, tagJet, Jet_untagged_loose, threeTag, and FvT."""
    jets = ak.Array(
        [
            [{"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": False}],
            [{"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": False}],
            [{"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}],
            [{"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}, {"selected": True, "tagged_loose": True}],
        ]
    )
    return ak.Array(
        {
            "event": np.arange(n_events, dtype=np.int64),
            "weight": np.ones(n_events, dtype=float),
            "threeTag": np.array([True, True, False, False]),
            "Jet": jets,
            "tagJet": jets[:, :3],
            "tagJet_loose": jets[:, :3],
            "Jet_untagged_loose": ak.Array([[{"pt": 30.0}, {"pt": 25.0}], [{"pt": 40.0}], [], [{"pt": 20.0}]]),
            "FvT": ak.zip(
                {
                    "FvT": np.array([0.6, 0.5, 1.2, 1.3]),
                    "d3_to_t4": np.array([0.1, 0.2, 0.0, 0.0]),
                    "d3_to_t3": np.array([0.3, 0.4, 0.0, 0.0]),
                }
            ),
        }
    )


def _dummy_jcm(n_untagged, event_numbers):
    """Return deterministic pseudoTagWeight=2.0 and nJet_pseudotagged=1."""
    n = len(n_untagged)
    return np.full(n, 2.0, dtype=float), np.ones(n, dtype=int)


class TestPseudoTagWeightsFvTGuard(unittest.TestCase):
    def test_mc_three_tag_does_not_apply_fvt(self):
        event = _make_dummy_event()
        weights = Weights(len(event), storeIndividual=True)
        list_weight_names = []

        weights, list_weight_names = add_pseudotagweights(
            event,
            weights,
            JCM=_dummy_jcm,
            apply_FvT=True,
            isDataForMixed=False,
            list_weight_names=list_weight_names,
            len_event=len(event),
            isMC=True,
        )

        self.assertIn("no_FvT", list_weight_names)
        self.assertNotIn("FvT", list_weight_names)
        np.testing.assert_allclose(weights.weight(), [2.0, 2.0, 1.0, 1.0])
        # event.FvT must remain available for FvT.* histogram filling
        self.assertIn("FvT", event.fields)
        np.testing.assert_allclose(ak.to_numpy(event.FvT.FvT), [0.6, 0.5, 1.2, 1.3])

    def test_data_three_tag_applies_fvt(self):
        event = _make_dummy_event()
        weights = Weights(len(event), storeIndividual=True)
        list_weight_names = []

        weights, list_weight_names = add_pseudotagweights(
            event,
            weights,
            JCM=_dummy_jcm,
            apply_FvT=True,
            isDataForMixed=False,
            list_weight_names=list_weight_names,
            len_event=len(event),
            isMC=False,
        )

        self.assertIn("FvT", list_weight_names)
        self.assertNotIn("no_FvT", list_weight_names)
        np.testing.assert_allclose(weights.weight(), [2.0 * 0.6, 2.0 * 0.5, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
