"""Jets for the MC b-tagging efficiency maps of the fixed-WP b-tag SF.

Runs on MC NanoAOD (the picoAODs already contain a b-tag requirement) and saves, for events with
>= 4 selected jets and NO b-tag requirement, the columns of the selected jets that the BTV
function compute_btagging_efficiency() reads:

    pt, eta, hadronFlavour, <b-tag discriminator of the era>

The jets are the ones entering the b-tag SF in the analysis (selJet_no_bRegCorr), with the same
object selection and jet calibration. src/tools/compute_btag_efficiency.py concatenates them per
sample and era and turns them into the efficiency maps (one correctionlib file per sample and
era). The efficiencies count jets without event weights, as compute_btagging_efficiency() does.

No trigger selection is applied: the 4b triggers contain online b-tagging.

Size of the output: 13 bytes per jet, i.e. about 1 GB for 12M selected events. `maxchunks` of
the runner config (events per sample = chunksize x maxchunks) bounds it.
"""

import logging
import warnings

import awkward as ak
import numpy as np
from coffea import processor
from coffea.nanoevents import NanoAODSchema

from coffea4bees.analysis.helpers.event_selection import apply_4b_selection
from coffea4bees.analysis.helpers.object_selection import apply_jet_calibration, load_object_selection_config
from coffea4bees.analysis.helpers.processor_config import processor_config
from src.physics.event_selection import apply_event_selection
from src.physics.event_weights import add_weights

NanoAODSchema.warn_missing_crossrefs = False
warnings.filterwarnings("ignore")

# Events with |w - mean| / std above this, within a chunk, are removed (as in the analysis)
GENWEIGHT_MAX_ZSCORE = 30

# Separator of process and year in the keys of the output
KEY_SEPARATOR = "|"


def sample_key(process: str, year: str) -> str:
    return f"{process}{KEY_SEPARATOR}{year}"


class analysis(processor.ProcessorABC):
    def __init__(
        self,
        *,
        corrections_metadata: dict = None,
        object_selection_cfg: str = "coffea4bees/analysis/metadata/object_selection_thresholds.yml",
        **kwargs,
    ):
        self.corrections_metadata = corrections_metadata
        self.sel_cfg = load_object_selection_config(object_selection_cfg) if object_selection_cfg else None

    def process(self, event):
        dataset = event.metadata["dataset"]
        year = event.metadata["year"]
        processName = event.metadata["processName"]
        year_meta = self.corrections_metadata[year]
        config = processor_config(processName, dataset, event)
        nEvent = len(event)

        if not config["isMC"]:
            raise ValueError(f"The b-tagging efficiency is derived on MC only (got dataset {dataset})")
        btag_algo = year_meta["btag_algo"]

        #
        # Same objects as in the analysis
        #
        event = apply_event_selection(event, year_meta, cut_on_lumimask=config["cut_on_lumimask"])
        event["Jet"] = apply_jet_calibration(
            event, corrections_metadata=year_meta, isMC=True, run_systematics=False, dataset=dataset
        )
        event = apply_4b_selection(event, year_meta, config=config, dataset=dataset, sel_cfg=self.sel_cfg)

        #
        # Selection: >= 4 selected jets, no b-tag requirement, and the generator-weight outlier
        # veto of the analysis (HH4bBaseProcessor.add_genweight_check)
        #
        weights, _ = add_weights(
            event,
            do_MC_weights=True,
            dataset=dataset,
            year_label=year_meta["year_label"],
            corrections_metadata=year_meta,
            run_systematics=False,
        )
        weight = weights.weight()
        w_std = np.std(weight)
        pass_clean = (
            np.abs(weight - np.mean(weight)) / w_std < GENWEIGHT_MAX_ZSCORE
            if w_std > 0 else np.full(len(event), True)
        )
        if not np.all(pass_clean):
            logging.warning(f"{dataset}: {int(np.sum(~pass_clean))} event(s) removed by the generator-weight outlier veto")
        sel = ak.to_numpy(event.passNoiseFilter & event.passJetMult) & pass_clean

        jets = event.selJet_no_bRegCorr[sel]  # the jets entering the b-tag SF
        column = lambda field, dtype: processor.column_accumulator(  # noqa: E731
            np.asarray(ak.to_numpy(ak.flatten(jets[field])), dtype=dtype)
        )
        columns = {
            "pt": column("pt", np.float32),
            "eta": column("eta", np.float32),
            "hadronFlavour": column("hadronFlavour", np.uint8),
            "btagScore": column(btag_algo, np.float32),
        }

        return {
            "jets": {sample_key(processName, year): columns},
            "nEvent": {dataset: nEvent},
            "nEventSelected": {dataset: int(np.sum(sel))},
            "nJet": {dataset: len(columns["pt"].value)},
            "nGenWeightOutliers": {dataset: int(np.sum(~pass_clean))},
        }

    def postprocess(self, accumulator):
        return accumulator
