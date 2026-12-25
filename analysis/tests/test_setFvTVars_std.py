"""setFvTVars: FvT.std comes from the FvT friend tree and is never invented.

    python -m pytest coffea4bees/analysis/tests/test_setFvTVars_std.py
"""
import logging
import sys
from pathlib import Path

import awkward as ak
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coffea4bees.analysis.helpers import SvB_helpers  # noqa: E402
from coffea4bees.analysis.helpers.SvB_helpers import fvt_hist_skip, setFvTVars  # noqa: E402

FVT = {
    "p_d4": np.array([0.40, 0.30, 0.20]),
    "p_d3": np.array([0.40, 0.50, 0.50]),
    "p_t4": np.array([0.10, 0.05, 0.25]),  # last event: pt4 > pd4, clamped
    "p_t3": np.array([0.10, 0.15, 0.05]),
}


def _event(**extra):
    return ak.Array({"event": np.arange(3), "FvT": ak.zip(FVT | extra)})


def test_std_from_friend_tree():
    std = np.array([0.05, 0.02, 0.01])
    event = _event(std=std)
    setFvTVars("FvT", event)
    fvt = (FVT["p_d4"] - np.minimum(FVT["p_t4"], FVT["p_d4"])) / FVT["p_d3"]
    np.testing.assert_allclose(event.FvT.FvT, fvt)
    np.testing.assert_allclose(event.FvT.std, std)
    np.testing.assert_allclose(event.FvT.frac_err, np.where(fvt > 0, std / np.maximum(fvt, 1e-7), 0.0))
    assert "std" not in fvt_hist_skip(event.FvT)


def test_missing_std_is_not_invented(caplog):
    SvB_helpers._warned_missing_fvt_std.discard("FvT")
    event = _event()
    with caplog.at_level(logging.WARNING):
        setFvTVars("FvT", event)
        setFvTVars("FvT", _event())
    assert "std" not in event.FvT.fields
    assert "frac_err" not in event.FvT.fields
    assert "FvT" in event.FvT.fields and "d3_to_t3" in event.FvT.fields
    assert sum("no 'std' branch" in r.getMessage() for r in caplog.records) == 1  # warned once
    assert {"std", "frac_err"} <= set(fvt_hist_skip(event.FvT))
