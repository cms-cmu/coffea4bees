# Specialized subclass for 4b analysis
from hist import Hist
import numpy as np
import awkward as ak
from src.skimmer.cutflow import cutflow

class cutflow_4b(cutflow):
    def __init__(self, do_truth_hists=False, truth_var="truth_v4b.mass",
                 truth_bins=(120, 0, 1200), truth_label="Values"):

        self._cutFlowTwoTag = {}
        self._cutFlowThreeTag = {}
        self._cutFlowFourTag  = {}
        self._truth_var = truth_var
        self._truth_bins = tuple(truth_bins)
        self._truth_label = truth_label

        if do_truth_hists:
            self._hists  = {}
        else:
            self._hists  = None

    def _get_truth_values(self, ev):
        """Extract the configured 1D truth variable from an event array, or None if missing."""
        cur = ev
        for attr in self._truth_var.split("."):
            if attr not in cur.fields:
                return None
            cur = cur[attr]
        return cur

    def fill(self, cut, event, allTag=False, wOverride=None):
        if cut not in self._cutFlowFourTag:
            self._cutFlowTwoTag  [cut] = (0, 0)    # weighted, raw
            self._cutFlowThreeTag[cut] = (0, 0)    # weighted, raw
            self._cutFlowFourTag [cut] = (0, 0)    # weighted, raw
        truth_vals = None
        if allTag:
            if self._hists is not None:
                truth_vals = self._get_truth_values(event)
            if isinstance(wOverride, ak.Array):
                sumw = float(np.sum(wOverride))
                truth_weights = wOverride
            else:
                sumw = float(np.sum(event.weight))
                truth_weights = event.weight
            sumn_2, sumn_3, sumn_4 = len(event), len(event), len(event)
            sumw_2, sumw_3, sumw_4 = sumw, sumw, sumw
        else:
            e2, e3, e4 = event[event.twoTag], event[event.threeTag], event[event.fourTag]
            if isinstance(wOverride, ak.Array):
                e2["weight"] = wOverride[event.twoTag]
                e3["weight"] = wOverride[event.threeTag]
                e4["weight"] = wOverride[event.fourTag]
            if self._hists is not None:
                truth_vals = self._get_truth_values(e4)
            truth_weights = e4.weight
            sumw_2 = float(np.sum(e2.weight))
            sumn_2 = len(e2.weight)
            sumw_3 = float(np.sum(e3.weight))
            sumn_3 = len(e3.weight)
            sumw_4 = float(np.sum(e4.weight))
            sumn_4 = len(e4.weight)

        self._cutFlowTwoTag  [cut] = (sumw_2, sumn_2)     # weighted, raw
        self._cutFlowThreeTag[cut] = (sumw_3, sumn_3)     # weighted, raw
        self._cutFlowFourTag [cut] = (sumw_4, sumn_4)     # weighted, raw
        if self._hists is not None and truth_vals is not None:
            nbins, lo, hi = self._truth_bins
            self._hists[cut] = Hist.new.Reg(nbins, lo, hi, name="mass", label=self._truth_label).Weight()
            self._hists[cut].fill(mass=truth_vals, weight=truth_weights)

    def addOutput(self, o, dataset):
        o.setdefault("cutFlowFourTag", {})
        o.setdefault("cutFlowFourTagUnitWeight", {})
        o["cutFlowFourTag"][dataset] = {}
        o["cutFlowFourTagUnitWeight"][dataset] = {}
        for k, v in  self._cutFlowFourTag.items():
            o["cutFlowFourTag"][dataset][k] = v[0]
            o["cutFlowFourTagUnitWeight"][dataset][k] = v[1]

        o.setdefault("cutFlowThreeTag", {})
        o.setdefault("cutFlowThreeTagUnitWeight", {})
        o["cutFlowThreeTag"][dataset] = {}
        o["cutFlowThreeTagUnitWeight"][dataset] = {}
        for k, v in  self._cutFlowThreeTag.items():
            o["cutFlowThreeTag"][dataset][k] = v[0]
            o["cutFlowThreeTagUnitWeight"][dataset][k] = v[1]

        o.setdefault("cutFlowTwoTag", {})
        o.setdefault("cutFlowTwoTagUnitWeight", {})
        o["cutFlowTwoTag"][dataset] = {}
        o["cutFlowTwoTagUnitWeight"][dataset] = {}
        for k, v in  self._cutFlowTwoTag.items():
            o["cutFlowTwoTag"][dataset][k] = v[0]
            o["cutFlowTwoTagUnitWeight"][dataset][k] = v[1]


        if self._hists is not None:
            o["cutflow_hists"] = {}
            o["cutflow_hists"][dataset] = {}
            for k, v in  self._hists.items():
                o["cutflow_hists"][dataset][k] = v
        return

    def addOutputSkim(self, o, dataset):
        o[dataset]["cutFlowFourTag"]           = {}
        o[dataset]["cutFlowFourTagUnitWeight"] = {}
        for k, v in  self._cutFlowFourTag.items():
            o[dataset]["cutFlowFourTag"][k]           = v[0]
            o[dataset]["cutFlowFourTagUnitWeight"][k] = v[1]

        o[dataset]["cutFlowThreeTag"] = {}
        o[dataset]["cutFlowThreeTagUnitWeight"] = {}
        for k, v in  self._cutFlowThreeTag.items():
            o[dataset]["cutFlowThreeTag"][k] = v[0]
            o[dataset]["cutFlowThreeTagUnitWeight"][k] = v[1]

        o[dataset]["cutFlowTwoTag"] = {}
        o[dataset]["cutFlowTwoTagUnitWeight"] = {}
        for k, v in  self._cutFlowTwoTag.items():
            o[dataset]["cutFlowTwoTag"][k] = v[0]
            o[dataset]["cutFlowTwoTagUnitWeight"][k] = v[1]

        return
