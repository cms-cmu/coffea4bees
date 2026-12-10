"""Jets for the MC b-tagging efficiency maps of the fixed-WP b-tag SF.

Runs on MC NanoAOD (the picoAODs already contain a b-tag requirement) and saves, for events
passing the HLT triggers of the analysis with >= 4 selected jets and NO offline b-tag
requirement, the columns of the selected jets that the BTV function
compute_btagging_efficiency() reads:

    pt, eta, hadronFlavour, <b-tag discriminator of the era>

The jets are the ones entering the b-tag SF in the analysis (selJet_no_bRegCorr), with the same
object selection and jet calibration. src/tools/compute_btag_efficiency.py concatenates them per
sample and era and turns them into the efficiency maps (one correctionlib file per sample and
era). The efficiencies count jets without event weights, as compute_btagging_efficiency() does.

ttbar samples (process name starting with "TT", with genTtbarId) are split in the categories
of ttbar_categories.py: their jets are saved as the samples "<process>_ttB", "<process>_ttC" and
"<process>_ttLF", each of which gets its own efficiency map. The stitched ttbar samples of the
analysis take the ttB events from the TTbb samples and ttC, ttLF from the inclusive ones, so
each component finds the map derived on the same events. `ttbar_categories: []` disables the
split.

The HLT requirement is the OR of the triggers of the era (metadata triggers, the decision
`passHLT` of apply_event_selection), as in the analysis; `cut_on_HLT_decision: false` removes it.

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
from coffea4bees.analysis.helpers.ttbar_categories import ttbar_category_mask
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
        cut_on_HLT_decision: bool = True,
        ttbar_categories: list = ("ttB", "ttC", "ttLF"),
        **kwargs,
    ):
        self.ttbar_categories = list(ttbar_categories or [])
        self.cut_on_HLT_decision = bool(cut_on_HLT_decision)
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
        # Selection: HLT, >= 4 selected jets, no b-tag requirement, and the generator-weight outlier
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
        if self.cut_on_HLT_decision:
            triggers = event.metadata.get("trigger") or []
            if not triggers or "HLT" not in event.fields:
                # passHLT would be all False (or all True without HLT branches): do not
                # silently produce an empty or untriggered map
                raise ValueError(f"{dataset}: HLT requirement requested but no trigger list or HLT branches for {year}")
            pass_hlt = np.asarray(ak.to_numpy(event.passHLT), dtype=bool)
        else:
            pass_hlt = np.full(len(event), True)
        sel = ak.to_numpy(event.passNoiseFilter & event.passJetMult) & pass_hlt & pass_clean

        jets = event.selJet_no_bRegCorr[sel]  # the jets entering the b-tag SF
        def columns(sample_jets):
            column = lambda field, dtype: processor.column_accumulator(  # noqa: E731
                np.asarray(ak.to_numpy(ak.flatten(sample_jets[field])), dtype=dtype)
            )
            return {
                "pt": column("pt", np.float32),
                "eta": column("eta", np.float32),
                "hadronFlavour": column("hadronFlavour", np.uint8),
                "btagScore": column(btag_algo, np.float32),
            }

        # (sample label, jets): the sample itself or, for ttbar, its ttB / ttC / ttLF events
        if self.ttbar_categories and processName.startswith("TT"):
            if "genTtbarId" not in event.fields:
                raise KeyError(f"{dataset}: genTtbarId is needed to split the ttbar sample in {self.ttbar_categories}")
            gen_ttbar_id = event.genTtbarId[sel]
            masks = {
                category: np.asarray(ak.to_numpy(ttbar_category_mask(gen_ttbar_id, category)), dtype=bool)
                for category in self.ttbar_categories
            }
            if not np.all(sum(m.astype(int) for m in masks.values()) == 1):
                raise ValueError(f"{dataset}: the ttbar categories {self.ttbar_categories} are not a partition of the events")
            subsets = {f"{processName}_{category}": jets[mask] for category, mask in masks.items()}
        else:
            subsets = {processName: jets}

        return {
            "jets": {sample_key(label, year): columns(sample_jets) for label, sample_jets in subsets.items()},
            "nEvent": {dataset: nEvent},
            "nEventPassHLT": {dataset: int(np.sum(pass_hlt))},
            "nEventSelected": {dataset: int(np.sum(sel))},
            "nEventSample": {sample_key(label, year): len(sample_jets) for label, sample_jets in subsets.items()},
            "nJet": {dataset: int(ak.sum(ak.num(jets)))},
            "nGenWeightOutliers": {dataset: int(np.sum(~pass_clean))},
        }

    def postprocess(self, accumulator):
        return accumulator
