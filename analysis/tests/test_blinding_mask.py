import awkward as ak

from coffea4bees.analysis.processors.processor_HH4b import HH4bBaseProcessor


def _make_dummy_processor():
    proc = HH4bBaseProcessor.__new__(HH4bBaseProcessor)
    proc._fourtag_label = lambda: "fourTag"
    return proc


def test_mask_blinded_svb_masks_each_ps_distribution_independently():
    proc = _make_dummy_processor()

    # Events:
    # 0: fourTag, SR, SvB_MA.ps_hh=0.90, SvB_MA.ps=0.75, SvB.ps_hh=0.20 -> ONLY SvB_MA.ps_hh masked
    # 1: fourTag, SR, SvB_MA.ps_hh=0.50, SvB_MA.ps=0.50, SvB.ps_hh=0.85 -> ONLY SvB.ps_hh masked
    # 2: fourTag, SR, ps=-2.0 -> UNBLINDED (< 0.01 sentinel stays -2.0)
    # 3: fourTag, SB, ps=0.95 -> UNBLINDED (not SR)
    # 4: threeTag, SR, ps=0.95 -> UNBLINDED (not fourTag)
    selev = ak.Array({
        "fourTag": [True, True, True, True, False],
        "quadJet_selected": ak.zip({"SR": [True, True, True, False, True]}),
        "SvB_MA": ak.zip({
            "ps_hh": [0.90, 0.50, -2.0, 0.95, 0.95],
            "ps": [0.75, 0.50, -2.0, 0.95, 0.95],
            "phh": [0.85, 0.40, 0.005, 0.92, 0.92],
            "ptt": [0.05, 0.30, 0.50, 0.03, 0.03],
            "tt_vs_mj": [0.90, 0.43, 0.99, 0.03, 0.03],
            "passMinPs": [True, True, False, True, True],
        }),
        "SvB": ak.zip({
            "ps_hh": [0.20, 0.85, -2.0, 0.90, 0.90],
            "ps_zz": [0.10, 0.10, -2.0, 0.10, 0.10],
        }),
    })

    proc._mask_blinded_svb(selev)

    # All 5 events preserved
    assert len(selev) == 5

    # Each SvB*.ps* distribution masked strictly on its own > 0.8 condition in fourTag SR
    assert selev["SvB_MA", "ps_hh"].tolist() == [-4.0, 0.50, -2.0, 0.95, 0.95]
    assert selev["SvB_MA", "ps"].tolist() == [0.75, 0.50, -2.0, 0.95, 0.95]
    assert selev["SvB", "ps_hh"].tolist() == [0.20, -4.0, -2.0, 0.90, 0.90]
    assert selev["SvB", "ps_zz"].tolist() == [0.10, 0.10, -2.0, 0.10, 0.10]

    # Non-ps* fields completely untouched
    assert selev["SvB_MA", "phh"].tolist() == [0.85, 0.40, 0.005, 0.92, 0.92]
    assert selev["SvB_MA", "ptt"].tolist() == [0.05, 0.30, 0.50, 0.03, 0.03]
    assert selev["SvB_MA", "passMinPs"].tolist() == [True, True, False, True, True]
