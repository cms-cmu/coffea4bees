import awkward as ak
import numpy as np

from coffea4bees.analysis.processors.processor_HH4b import HH4bBaseProcessor


def _make_dummy_processor():
    proc = HH4bBaseProcessor.__new__(HH4bBaseProcessor)
    proc._fourtag_label = lambda: "fourTag"
    return proc


def test_mask_blinded_svb_preserves_events_and_masks_scores():
    proc = _make_dummy_processor()

    # Events:
    # 0: fourTag, SR, ps_hh = 0.90 -> BLINDED (scores -> -4.0)
    # 1: fourTag, SR, ps_hh = 0.50 -> UNBLINDED
    # 2: fourTag, SR, ps_hh = -2.0 -> UNBLINDED (< 0.01 sentinel stays -2.0)
    # 3: fourTag, SB, ps_hh = 0.95 -> UNBLINDED (not SR)
    # 4: threeTag, SR, ps_hh = 0.95 -> UNBLINDED (not fourTag)
    selev = ak.Array({
        "fourTag": [True, True, True, True, False],
        "quadJet_selected": ak.zip({"SR": [True, True, True, False, True]}),
        "SvB_MA": ak.zip({
            "ps_hh": [0.90, 0.50, -2.0, 0.95, 0.95],
            "ps": [0.90, 0.50, -2.0, 0.95, 0.95],
            "phh": [0.85, 0.40, 0.005, 0.92, 0.92],
            "ptt": [0.05, 0.30, 0.50, 0.03, 0.03],
            "tt_vs_mj": [0.90, 0.43, 0.99, 0.03, 0.03],
            "passMinPs": [True, True, False, True, True],
        }),
        "SvB": ak.zip({
            "ps_hh": [0.20, 0.10, -2.0, 0.30, 0.40],
            "ps_zz": [0.10, 0.10, -2.0, 0.10, 0.10],
        }),
    })

    blind_flag = proc._get_blind_flag(selev)
    assert blind_flag is not None
    assert blind_flag.tolist() == [False, True, True, True, True]

    proc._mask_blinded_svb(selev, ~blind_flag)

    # All 5 events preserved
    assert len(selev) == 5

    # Event 0 masked to -4.0 only for SvB*.ps* fields; non-ps fields stay untouched
    assert selev["SvB_MA", "ps_hh"].tolist() == [-4.0, 0.50, -2.0, 0.95, 0.95]
    assert selev["SvB_MA", "ps"].tolist() == [-4.0, 0.50, -2.0, 0.95, 0.95]
    assert selev["SvB", "ps_hh"].tolist() == [-4.0, 0.10, -2.0, 0.30, 0.40]
    assert selev["SvB", "ps_zz"].tolist() == [-4.0, 0.10, -2.0, 0.10, 0.10]
    assert np.allclose(selev["SvB_MA", "phh"].tolist(), [0.85, 0.40, 0.005, 0.92, 0.92])
    assert np.allclose(selev["SvB_MA", "ptt"].tolist(), [0.05, 0.30, 0.50, 0.03, 0.03])
    assert np.allclose(selev["SvB_MA", "tt_vs_mj"].tolist(), [0.90, 0.43, 0.99, 0.03, 0.03])

    # Boolean fields untouched
    assert selev["SvB_MA", "passMinPs"].tolist() == [True, True, False, True, True]
