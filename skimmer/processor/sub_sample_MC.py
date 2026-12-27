import yaml
from src.skimmer.picoaod import PicoAOD #, fetch_metadata, resize
from coffea4bees.analysis.helpers.event_selection import apply_4b_selection
from coffea4bees.analysis.helpers.object_selection import load_object_selection_config
from src.physics.event_selection import apply_event_selection
from coffea.nanoevents import NanoEventsFactory

from src.friendtrees.FriendTreeSchema import FriendTreeSchema
from src.math_tools.random import Squares
from coffea4bees.analysis.helpers.event_weights import add_btagweights
from coffea4bees.analysis.helpers.processor_config import processor_config
from coffea4bees.analysis.helpers.event_weights import add_weights

from coffea.analysis_tools import Weights, PackedSelection
import numpy as np
from coffea4bees.analysis.helpers.object_selection import apply_jet_calibration
from src.physics.common import update_events
from copy import copy
import logging
import awkward as ak
import uproot

from coffea4bees.analysis.helpers.cutflow import cutflow_4b
from src.data_formats.root import Chunk
from coffea4bees.analysis.helpers.load_friend import (
    FriendTemplate,
    parse_friends,
)


from coffea4bees.skimmer.processor.skimmer_4b_base import Skimmer4b


class SubSampler(Skimmer4b):
    def __init__(self, sub_sampling_rand_seed=5, apply_trigWeight: bool = True,
                 require_trigWeight: bool = False, friends: dict = None, *args,
                 ttbb_scale: float = 1.0, ttbar_scale: float = 1.0, **kwargs):
        # `friends` is named here, not left to **kwargs for Skimmer4b: runner.py injects the per-year
        # friends (the trigWeight friend) only into processors whose own __init__ takes `friends`.
        # Without it the ttbar pseudodata was built with no trigger weight, and add_weights only
        # warned inside the workers. require_trigWeight makes that a hard error.
        kwargs.setdefault("pico_base_name", "picoAOD_PSData")
        super().__init__(*args, friends=friends, **kwargs)

        logging.info(
            f"\nRunning SubSampler with these parameters: sub_sampling_rand_seed = {sub_sampling_rand_seed}, "
            f"ttbb_scale = {ttbb_scale}, ttbar_scale = {ttbar_scale}, args = {args}, kwargs = {kwargs}"
        )
        self.sub_sampling_rand_seed = sub_sampling_rand_seed
        self.apply_trigWeight = apply_trigWeight
        self.require_trigWeight = require_trigWeight
        self.ttbb_scale = float(ttbb_scale)
        self.ttbar_scale = float(ttbar_scale)

    def select(self, event):
        m = self._parse_event_metadata(event)
        year, dataset, fname, estart, estop = m.year, m.dataset, m.fname, m.estart, m.estop
        processName, nEvent, year_label, chunk, config = m.processName, m.nEvent, m.year_label, m.chunk, m.config
        logging.debug(f"{chunk} file is {fname}\n")

        ### target is for new friend trees
        target = Chunk.from_coffea_events(event)
        logging.debug(f'{chunk} config={config}, for file {fname}\n')

        path = fname.replace(fname.split("/")[-1], "")

        #
        # Event selection
        #
        event = apply_event_selection( event, self.corrections_metadata[year], cut_on_lumimask=config["cut_on_lumimask"] )

        ## adds all the event mc weights and 1 for data
        weights, list_weight_names = add_weights( event, dataset=dataset, year_label=year_label,
                                                  corrections_metadata = self.corrections_metadata[year],
                                                  target = target,
                                                  friend_trigWeight=self.friends.get("trigWeight"),
                                                  apply_trigWeight = self.apply_trigWeight,
                                                  require_trigWeight = self.require_trigWeight,
                                                  config=config
                                                 )

        #
        # Calculate and apply Jet Energy Calibration
        #
        if config["do_jet_calibration"]:
            jets = apply_jet_calibration(event,
                                    corrections_metadata=self.corrections_metadata[year],
                                    isMC=config["isMC"],
                                    dataset=dataset
                                    )
        else:
            jets = event.Jet


        event = update_events(event, {"Jet": jets})

        # Apply object selection (function does not remove events, adds content to objects)
        event = apply_4b_selection( event,
                                    self.corrections_metadata[year],
                                    config=config,
                                    dataset=dataset,
                                    apply_mixeddata_sel=False,
                                    sel_cfg=self.sel_cfg,
                                   )

        selections = PackedSelection()
        selections.add( "lumimask", event.lumimask)
        selections.add( "passNoiseFilter", event.passNoiseFilter)
        selections.add( "passHLT", ( event.passHLT if config["cut_on_HLT_decision"] else np.full(len(event), True)  ) )
        selections.add( 'passJetMult',   event.passJetMult )
        selections.add( "passFourTag", event.fourTag)
        event["weight"] = weights.weight()

        cumulative_cuts = ["lumimask"]
        self._cutFlow.fill( "all",             event[selections.all(*cumulative_cuts)], allTag=True )

        other_cuts = ["passNoiseFilter", "passHLT", "passJetMult","passFourTag"]

        for cut in other_cuts:
            cumulative_cuts.append(cut)
            self._cutFlow.fill( cut, event[selections.all(*cumulative_cuts)], allTag=True )


        #
        # Calculate and apply btag scale factors
        #### AGE to add btag JES
        # 2024 and 2025 (= Summer24 MC) use UParT, which has only WP-based SFs (no shape SF) yet: skip it,
        # as processor_HH4b does.
        #
        if config["isMC"] and year not in ("2024", "2025"):

            weights, list_weight_names = add_btagweights( event, weights,
                                                          list_weight_names=list_weight_names,
                                                          corrections_metadata=self.corrections_metadata[year],
                                                          isRun3=config["isRun3"],
            )
            logging.debug( f"Btag weight {weights.partial_weight(include=['CMS_btag'])[:10]}\n" )
            event["weight"] = weights.weight()

            self._cutFlow.fill( "passJetMult_btagSF", event[selections.all(*cumulative_cuts)], allTag=True )


        selev = event[selections.all(*cumulative_cuts)]

        #
        #  Pass Pseudo data subsampling...
        #
        rng = Squares("sub_sample_MC", dataset, year, self.sub_sampling_rand_seed)
        counter = np.empty((len(selev), 2), dtype=np.uint64)
        counter[:, 0] = np.asarray(selev.event).view(np.uint64)
        counter[:, 1] = np.asarray(selev.run).view(np.uint32)
        counter[:, 1] <<= 32
        counter[:, 1] |= np.asarray(selev.luminosityBlock).view(np.uint32)
        sample_rand = rng.uniform(counter, low=0, high=1.0).astype(np.float32)
        scale_ttbb = getattr(self, "ttbb_scale", 1.0)
        if scale_ttbb == 1.0 and "ttbb_scale" in config:
            scale_ttbb = float(config["ttbb_scale"])

        scale_ttbar = getattr(self, "ttbar_scale", 1.0)
        if scale_ttbar == 1.0 and "ttbar_scale" in config:
            scale_ttbar = float(config["ttbar_scale"])

        weight_for_subsample = selev.weight
        if scale_ttbb != 1.0 and "genTtbarId" in selev.fields:
            from coffea4bees.analysis.helpers.ttbar_categories import is_ttB
            ttb_mask = np.asarray(ak.to_numpy(is_ttB(selev.genTtbarId)))
            weight_for_subsample = np.where(ttb_mask, weight_for_subsample * scale_ttbb, weight_for_subsample)
        if scale_ttbar != 1.0:
            weight_for_subsample = weight_for_subsample * scale_ttbar

        pass_sub_sample_filter_selev = (sample_rand < weight_for_subsample)

        pass_sub_sample_filter = np.full( len(event), True)
        pass_sub_sample_filter[ selections.all(*cumulative_cuts) ] = pass_sub_sample_filter_selev
        selections.add( "passSubSample", pass_sub_sample_filter)
        cumulative_cuts.append("passSubSample")
        self._cutFlow.fill( "passSubSample", event[selections.all(*cumulative_cuts)], allTag=True )

        #logging.info(f"Weigthts are {selev.weight}\n")
        selev = event[selections.all(*cumulative_cuts)]

        out_branches = {
            # Update jets with new kinematics
            "Jet_pt":              selev.Jet.pt,
            "Jet_eta":             selev.Jet.eta,
            "Jet_phi":             selev.Jet.phi,
            }

        branches = ak.Array(out_branches)

        processOutput = {}
        processOutput["total_event"] = len(event)
        processOutput["pass_skim"]   = len(selev)

        return (selections.all(*cumulative_cuts),
                branches,
                processOutput)
