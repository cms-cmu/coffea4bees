import logging
import awkward as ak

import numpy as np
import yaml
from coffea4bees.analysis.helpers.object_selection import apply_jet_calibration
from src.skimmer.mc_weight_outliers import OutlierByMedian
from coffea4bees.analysis.helpers.processor_config import processor_config
from coffea4bees.analysis.helpers.event_selection import apply_4b_selection
from coffea4bees.analysis.helpers.object_selection import load_object_selection_config
from src.physics.event_selection import apply_event_selection
from coffea4bees.analysis.helpers.jetCombinatoricModel import jetCombinatoricModel

from coffea.analysis_tools import PackedSelection, Weights
from coffea4bees.skimmer.processor.skimmer_4b_base import Skimmer4b
from coffea4bees.hemisphere_mixing.mixing_helpers import assign_mixed_subsamples, update_pseudoTagWeight_of_mixed_data

class MixedDataSplitter(Skimmer4b):
    def __init__(
            self,
            skim4b=False,
            n_subsamples=16,
            mixed_subsample=0,
            apply_JCM: bool = True,
            JCM_file: str = "coffea4bees/skimmer/metadata/jetCombinatoricModel_for_mixed_splitting.txt",
            subsample_partition: str = "cyclic",
            *args, **kwargs
        ):

        super().__init__(*args, **kwargs)
        logging.info(f"\nLoading JCM from file: {JCM_file} , apply_JCM = {apply_JCM}")
        self.apply_JCM = None
        if apply_JCM:
            if isinstance(JCM_file, dict):
                self.apply_JCM = {yr: jetCombinatoricModel(p) for yr, p in JCM_file.items() if p}
            elif isinstance(JCM_file, str):
                self.apply_JCM = {"default": jetCombinatoricModel(JCM_file)}
        self.n_subsamples = n_subsamples
        self.subsample_partition = subsample_partition
        self.mixed_subsample = mixed_subsample
        self.skim4b = skim4b
        self.histCuts = ["passPreSel"] #, "pass0OthJets", "pass1OthJets", "pass2OthJets"]

    def select(self, events):
        m = self._parse_event_metadata(events)
        year, dataset, processName, config, chunk_str = m.year, m.dataset, m.processName, m.config, m.chunk

        logging.debug(f'Processing dataset: {dataset}, processName: {processName}, year: {year}\n')
        logging.debug(f'config={config}\n')

        events = apply_event_selection(
            events,
            self.corrections_metadata[year],
            cut_on_lumimask=config["cut_on_lumimask"]
        )

        if False and config["do_jet_calibration"]:
            jets = apply_jet_calibration(events,
                                          corrections_metadata=self.corrections_metadata[year],
                                          isMC=config["isMC"],
                                          run_systematics=False,
                                          dataset=dataset
                                          )
            events["Jet"] = jets

        config["isSyntheticData"] = True if config["isRun3"] else False # HACK!!!
        events = apply_4b_selection(
            events,
            self.corrections_metadata[year],
            config=config,
            dataset=dataset,
            loosePtForSkim=False,
            sel_cfg=self.sel_cfg,
        )

        weights = Weights(len(events), storeIndividual=True)
        events["weight"] = weights.weight()

        #
        # Update pseudoTagWeight for mixed data
        #
        logging.debug(f"{chunk_str} event.pseudoTagWeight was {events.pseudoTagWeight[:10]} \n")
        jcm_model = (
            self.apply_JCM.get(year)
            or self.apply_JCM.get(year.replace("2016", "UL16").replace("2017", "UL17").replace("2018", "UL18"))
            or self.apply_JCM.get("default")
            if isinstance(self.apply_JCM, dict)
            else self.apply_JCM
        )
        update_pseudoTagWeight_of_mixed_data( events, jcm_model )
        logging.debug(f"{chunk_str} event.pseudoTagWeight is now {events.pseudoTagWeight[:10]} \n")


        #
        #  Assign mixed data subsamples
        #
        assign_mixed_subsamples(events, n_subsamples=self.n_subsamples, partition=self.subsample_partition)
        events["passSubSample"] = events[f"pass_mixedSubSample_v{self.mixed_subsample}"]

        # general event weights
        if config["isMC"]:
            weights.add("genweight_", events.genWeight)

        selections = PackedSelection()
        selections.add("lumimask", events.lumimask)
        selections.add("passNoiseFilter", events.passNoiseFilter)
        selections.add("passHLT", (events.passHLT if config["cut_on_HLT_decision"] else np.full(len(events), True)))

        #if self.loosePtForSkim:
        #    selections.add('passJetMult_lowpt_forskim', events.passJetMult_lowpt_forskim)
        #    selections.add("passPreSel_lowpt_forskim", events.passPreSel_lowpt_forskim)
        #    final_selection = selections.require(lumimask=True, passNoiseFilter=True, passHLT=True, passJetMult_lowpt_forskim=True, passPreSel_lowpt_forskim=True)
        #elif self.skim4b:
        #    selections.add('passJetMult', events.passJetMult)
        #    selections.add("passPreSel", events.passPreSel)
        #    selections.add("passFourTag", events.fourTag)
        #    final_selection = selections.require(lumimask=True, passNoiseFilter=True, passHLT=True, passJetMult=True, passPreSel=True, passFourTag=True)
        #else:
        selections.add('passJetMult', events.passJetMult)
        selections.add("passPreSel", events.passPreSel)
        selections.add("passSubSample", events.passSubSample)

        final_selection = selections.require(lumimask=True, passNoiseFilter=True, passHLT=True, passJetMult=True, passPreSel=True, passSubSample=True)



        self._cutFlow.fill("all", events, allTag=True)
        cumulative_cuts = []
        for cut in selections.names:
            cumulative_cuts.append(cut)
            self._cutFlow.fill(cut, events[selections.all(*cumulative_cuts)], allTag=True)




        processOutput = {}
        return final_selection, None, processOutput
