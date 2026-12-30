"""Classify the additional (non-candidate) jets of an event as ISR-like or FSR-like.

The definition is the JetDeClustering one, applied on the fly so that it is the same for every
sample (four-tag data, mixed data, declustered data of either method, MC): the candidate jets
(flavour "b") and the other selected jets (flavour "j") are clustered with cluster_bs, which
stops before a cluster would hold more than two b jets, and clean_ISR undoes clusters that only
attach light jets to each other; a light jet left unclustered is ISR-like, a light jet that ends
up inside a b-seeded cluster is FSR-like.

Off by default: processor_HH4b(isr_fsr_jets=True) (analysis config key `isr_fsr_jets`) adds
othJets_ISR / othJets_FSR (and their multiplicities) to the selected events; filling_histograms
then fills Jet plots for both.
"""
import awkward as ak

from coffea4bees.jet_clustering.clustering import cluster_bs
from coffea4bees.jet_clustering.declustering import clean_ISR


def attach_isr_fsr_jets(selev):
    other = selev.notCanJet_coffea
    if len(selev) == 0:
        none = ak.zeros_like(other.pt, dtype=bool)
        selev["othJets_ISR"] = other[none]
        selev["othJets_FSR"] = other[none]
    else:
        can = selev.canJet
        can["jet_flavor"] = "b"
        oth = other
        oth["jet_flavor"] = "j"
        jets = ak.concatenate([can, oth], axis=1)
        jets = jets[ak.argsort(jets.pt, axis=1, ascending=False)]
        clustered, splittings = cluster_bs(jets, debug=False)
        clustered = clean_ISR(clustered, splittings)
        isr = clustered[clustered.jet_flavor == "j"]
        # the unclustered jets are the input jets themselves: match them back by pT (float64 of
        # the input float32, so exact)
        pairs = ak.cartesian([other.pt, isr.pt], axis=1, nested=True)
        is_isr = ak.any(pairs["0"] == pairs["1"], axis=2)
        selev["othJets_ISR"] = other[is_isr]
        selev["othJets_FSR"] = other[~is_isr]
    selev["nOthJets_ISR"] = ak.num(selev.othJets_ISR, axis=1)
    selev["nOthJets_FSR"] = ak.num(selev.othJets_FSR, axis=1)
    return selev
