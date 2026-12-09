"""ttbar MC with FvT (evaluated on the fly) and SvB_MA (friend), for the ttbar MC vs FvT-prediction plots.

In a stat-only roast the ttbar MC side of plots_ttbar_MC_vs_d3 / plots_ttbar3b_MC_vs_d3 has no FvT or
SvB variables: the ttbar MC histograms come from Phase B (no classifiers), the FvT friend only covers
data, and Phase F does not run ttbar MC. This processor is processor_ttHbb.py for ttbar MC with
  - FvT evaluated per event with the nominal FvT model (`fvt_model`: [{path, name}]); the k-fold
    ensemble picks the fold from the event number, so each event is scored out-of-fold;
  - SvB_MA from the roast's SvB friend (config.friends.SvB_MA, run_SvB: true).
The FvT score is only histogrammed (FvTHists); it is never applied to the MC event weights.
Merge the output with the TTbar4b_from_d3 / TTbar3b_from_d3 histograms of Phase F (histAll_ttHbb.coffea).
"""
from __future__ import annotations

import inspect

import awkward as ak
import numpy as np

from coffea4bees.analysis.helpers.FvT_helpers import compute_FvT
from coffea4bees.analysis.helpers.SvB_helpers import setFvTVars
from coffea4bees.analysis.processors.processor_HH4b import _init_classfier_FvT
from coffea4bees.analysis.processors.processor_ttHbb import ttHbbProcessor


class ttHbbTTbarMCFvTProcessor(ttHbbProcessor):
    def __init__(self, *args, fvt_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not fvt_model:
            raise ValueError("fvt_model ([{path, name}]) is required")
        self.fvt_model = _init_classfier_FvT(fvt_model)

    def histograms(self, event, selev, weights, analysis_selections, shift_name):
        # apply_FvT is switched on only while filling: left on, the next chunk's process() would
        # load the FvT friend named in friend_file (data-only production) before histograms().
        apply_FvT = self.apply_FvT
        try:
            return self._histograms(event, selev, weights, analysis_selections, shift_name)
        finally:
            self.apply_FvT = apply_FvT

    def _histograms(self, event, selev, weights, analysis_selections, shift_name):
        if len(selev) and not self.run_systematics:
            compute_FvT(selev, np.ones(len(selev), dtype=bool), FvT=self.fvt_model)
            setFvTVars("FvT", selev)  # std, pm4, d*_to_t* as for the friend-tree FvT
            selev["FvT", "pt"] = selev.FvT.pt3 + selev.FvT.pt4
            selev["FvT", "pm3"] = selev.FvT.pd3 - selev.FvT.pt3
            if "weight_noFvT" not in selev.fields:  # MC: no FvT weight, so noFvT == nominal
                selev["weight_noFvT"] = selev.weight
            for qj in ("quadJet_selected", "quadJet_min_dr"):  # pairing q-scores are not studied here
                if qj in selev.fields and "FvT_q_score" not in selev[qj].fields:
                    selev[qj, "FvT_q_score"] = np.zeros(len(selev))
            self.apply_FvT = True
        return super().histograms(event, selev, weights, analysis_selections, shift_name)


def _extended_signature():
    # runner.py picks the config keys to pass from the processor's __init__ signature
    sig = inspect.signature(ttHbbProcessor.__init__)
    params = [p for p in sig.parameters.values() if p.kind is not inspect.Parameter.VAR_KEYWORD]
    params += [inspect.Parameter("fvt_model", inspect.Parameter.KEYWORD_ONLY, default=None)]
    params += [p for p in sig.parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD]
    return sig.replace(parameters=params)


ttHbbTTbarMCFvTProcessor.__init__.__signature__ = _extended_signature()

analysis = ttHbbTTbarMCFvTProcessor
