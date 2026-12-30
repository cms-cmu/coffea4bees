import yaml
from coffea4bees.skimmer.processor.skimmer_4b_base import Skimmer4b
from coffea4bees.analysis.helpers.event_selection import apply_4b_selection
from src.compat import nano_from_root
from coffea.nanoevents.methods import vector

from coffea4bees.analysis.helpers.SvB_helpers import setFvTVars, subtract_ttbar_with_FvT
from src.friendtrees.FriendTreeSchema import FriendTreeSchema
from src.math_tools.random import Squares
from coffea4bees.analysis.helpers.event_weights import add_btagweights
from src.physics.event_selection import apply_event_selection
from coffea4bees.analysis.helpers.event_weights import add_weights

from src.data_formats.root import Chunk, TreeReader
from coffea4bees.analysis.helpers.load_friend import (
    FriendTemplate,
    rename_FvT_friend,
)

from coffea.analysis_tools import Weights, PackedSelection
import numpy as np
from coffea4bees.analysis.helpers.object_selection import apply_jet_calibration
from src.physics.common import update_events
from copy import copy
import logging
import awkward as ak
import uproot


from coffea4bees.hemisphere_mixing.mixing_helpers   import build_hemi_kdtrees, compute_hemi_vars
from coffea4bees.hemisphere_mixing.mixing_helpers   import split_events_into_hemispheres, replace_hemis, replace_hemis_load_kdTrees, replace_hemis_topk_kdTrees, init_hemi_data, transverse_thrust_awkward_fast
from coffea4bees.analysis.helpers.jetCombinatoricModel import jetCombinatoricModel
from coffea4bees.analysis.helpers.event_weights import add_pseudotagweights


class HemiMixer(Skimmer4b):
    def __init__(self,
                subtract_ttbar_with_weights = False,
                friends: dict[str, str|FriendTemplate] = None,
                apply_JCM: bool = True,
                JCM_file: str | None = None,
                weights: str | None = None,
                hemi_library_yaml: str = None,
                hemi_stats_path: str = None,
                corrections_metadata: dict = None,
                use_boost_corrected_matching: bool = False,
                use_topk_matching: bool = False,
                k_neighbors: int = 10,
                collision_mode: str = "retry",
                default_rank = 0,                 # int or [rp, rn] / (rp, rn) for per-side ranks
                hemi_year_key: str = "merge_ul16",  # "year": one library per data year; "merge_ul16": UL16_pre/postVFP share UL16 (legacy)
                mix_tags: str = "threeTag",       # events to mix: "threeTag" (the mixed data) | "fourTag" (4b mixing) | "threeTag_fourTag" (signal check)
                exclude_source_event: bool | None = None,  # never match a hemi to its own event's library hemis (default: on for fourTag)
                rank_selection: str = "fixed",    # "fixed": default_rank | "random": uniform in [0, k_random), keyed on mixing_seed
                k_random: int | None = None,
                mixing_seed: int = 0,
                boost_acceptance_eta: float | None = None,  # boost-corrected matching: skip candidates whose boost moves a jet across |eta| = this
                require_trigWeight: bool = True,  # MC only: without a trigWeight friend, fail or write unit weights
                event_subsample: int = 1,         # mix only events with event % N == 0 (M.7 signal check); 1: all
                object_selection_cfg: str = "coffea4bees/analysis/metadata/object_selection_thresholds.yml",
                *args, **kwargs):
        super().__init__(
            corrections_metadata=corrections_metadata,
            object_selection_cfg=object_selection_cfg,
            friends=friends,
            *args, **kwargs,
        )

        logging.info(f"\nRunning HemiMixer with these parameters: , subtract_ttbar_with_weights = {subtract_ttbar_with_weights}, args = {args}, kwargs = {kwargs}")
        
        import os
        self.weights_data = {}
        if weights and os.path.exists(weights):
            logging.info(f"Loading weights metadata in skimmer from: {weights}")
            self.weights_data = yaml.safe_load(open(weights, 'r')).get('weights', {})

        self.apply_JCM = {}
        if apply_JCM:
            if isinstance(JCM_file, str):
                self.apply_JCM = {"default": jetCombinatoricModel(JCM_file)}
            elif self.weights_data:
                for year, year_cfg in self.weights_data.items():
                    jcm_path = year_cfg.get("JCM_file") or year_cfg.get("JCM")
                    if jcm_path:
                        self.apply_JCM[year] = jetCombinatoricModel(jcm_path)
                if not self.apply_JCM:
                    raise ValueError("apply_JCM is True, but no JCM_file found in weights file.")
            else:
                raise ValueError("apply_JCM is True, but JCM_file is not specified and no weights file is provided.")
        else:
            self.apply_JCM = None

        self.subtract_ttbar_with_weights = subtract_ttbar_with_weights

        self.skip_collections = kwargs["skip_collections"]
        self.skip_branches    = kwargs["skip_branches"]

        # Boost-corrected matching: match on 3 variables (no pz), then boost to correct pz
        self.use_boost_corrected_matching = use_boost_corrected_matching
        logging.info(f"use_boost_corrected_matching = {self.use_boost_corrected_matching}")

        # Top-K matching with rank selection: parallel implementation, opt-in via flag.
        # collision_mode: "ignore" | "drop" | "retry"; default_rank=0 reproduces nearest-neighbor.
        self.use_topk_matching = use_topk_matching
        self.k_neighbors       = k_neighbors
        self.collision_mode    = collision_mode
        self.default_rank      = default_rank
        if hemi_year_key not in ("year", "merge_ul16"):
            raise ValueError(f"hemi_year_key must be 'year' or 'merge_ul16', got {hemi_year_key!r}")
        self.hemi_year_key     = hemi_year_key
        # "threeTag_fourTag": every preselected event (3b and 4b) is mixed -- the MakeMixedData M.7
        # signal check, which asks what the mixing does to all the signal the data can contain. The
        # 3b events get the JCM pseudo-tags as in the data; the 4b ones keep their real tags.
        # "fourTag": 4b mixing -- 4b events, real tags, no JCM needed. Their own hemis are in the
        # library, so the source-event veto defaults on.
        if mix_tags not in ("threeTag", "fourTag", "threeTag_fourTag"):
            raise ValueError(f"mix_tags must be 'threeTag', 'fourTag' or 'threeTag_fourTag', got {mix_tags!r}")
        self.mix_tags          = mix_tags
        self.exclude_source_event = exclude_source_event if exclude_source_event is not None else (mix_tags == "fourTag")
        self.rank_selection    = rank_selection
        self.k_random          = k_random
        self.mixing_seed       = int(mixing_seed)
        self.ttbar_var = {"threeTag": "d3_to_t3", "fourTag": "d4_to_t4"}.get(mix_tags)
        # Unbiased, reproducible thinning by event number. Whoever builds the dataset from the output
        # must divide the sample's sumw by N (MakeMixedData M7_dataset_yml does).
        self.event_subsample   = int(event_subsample)
        if self.event_subsample < 1:
            raise ValueError(f"event_subsample must be >= 1, got {event_subsample!r}")
        if self.apply_JCM is None and mix_tags != "fourTag":
            raise ValueError(f"mix_tags={mix_tags!r} mixes 3b events, which need the JCM pseudo-tags (apply_JCM)")
        # ttbar subtraction uses the FvT probability of the events being mixed; the default of
        # subtract_ttbar_with_FvT is d3_to_t3, wrong for 4b events.
        self.ttbar_var = {"threeTag": "d3_to_t3", "fourTag": "d4_to_t4"}.get(mix_tags)
        if subtract_ttbar_with_weights and self.ttbar_var is None:
            raise ValueError(f"subtract_ttbar_with_weights with mix_tags={mix_tags!r}: no single FvT variable for 3b and 4b events")
        self.exclude_source_event = (mix_tags == "fourTag") if exclude_source_event is None else bool(exclude_source_event)
        if rank_selection != "fixed" and not use_topk_matching:
            raise ValueError("rank_selection='random' needs use_topk_matching=True")
        if self.exclude_source_event and not use_topk_matching:
            raise ValueError("exclude_source_event needs use_topk_matching=True")
        self.rank_selection    = rank_selection
        self.k_random          = k_random
        self.mixing_seed       = int(mixing_seed)
        if boost_acceptance_eta is not None and not use_boost_corrected_matching:
            raise ValueError("boost_acceptance_eta only applies with use_boost_corrected_matching=True")
        if boost_acceptance_eta is not None and not use_topk_matching:
            raise ValueError("boost_acceptance_eta needs use_topk_matching=True")
        self.boost_acceptance_eta = None if boost_acceptance_eta is None else float(boost_acceptance_eta)
        self.require_trigWeight = require_trigWeight
        logging.info(f"use_topk_matching = {self.use_topk_matching}, k_neighbors = {self.k_neighbors}, collision_mode = {self.collision_mode}, default_rank = {self.default_rank}, "
                     f"mix_tags = {self.mix_tags}, exclude_source_event = {self.exclude_source_event}, rank_selection = {self.rank_selection}, "
                     f"k_random = {self.k_random}, mixing_seed = {self.mixing_seed}, boost_acceptance_eta = {self.boost_acceptance_eta}")

        # Conditional matching variables based on boost correction mode
        if self.use_boost_corrected_matching:
            self.hemi_summary_vars = ["sumPt_T_minor", "sumPt_T", "combinedMass"]  # 3D matching
            self.hemi_load_vars    = self.hemi_summary_vars + ["pz"]               # also load pz for boost
        else:
            self.hemi_summary_vars = ["sumPt_T_minor", "sumPt_T", "combinedMass", "pz"]  # 4D matching
            self.hemi_load_vars    = self.hemi_summary_vars

        self.hemi_library_yaml = hemi_library_yaml
        self.hemi_stats_path = hemi_stats_path
        self._hemi_cache = {}


    def select(self, event):
        m = self._parse_event_metadata(event)
        year, dataset, fname, estart, estop = m.year, m.dataset, m.fname, m.estart, m.estop
        nEvent, year_label, chunk, processName, config = m.nEvent, m.year_label, m.chunk, m.processName, m.config
        logging.debug(f'{chunk} config={config}, for file {fname}\n')

        self.jet_branches = ["Jet_phi", "Jet_pt", "Jet_eta", "Jet_mass", "Jet_jetId", "Jet_puId"]
        if '202' in dataset:
            self.jet_branches += ["Jet_btagPNetB", "Jet_PNetRegPtRawCorr", "Jet_PNetRegPtRawCorrNeutrino", "Jet_PNetRegPtRawRes"]
            # Extra per-jet features forwarded into the mixed picoAOD so that the
            # mixed-data HCR classifier inputs match the real-data/ttbar inputs
            # (see candidates_selection.cand_jet_selection / dump_input_friend).
            self.jet_branches += [
                "Jet_btagPNetCvB", "Jet_btagPNetCvL", "Jet_btagPNetQvG", "Jet_btagPNetTauVJet",
                "Jet_nSVs", "Jet_nConstituents", "Jet_area", "Jet_rawFactor",
                "Jet_chHEF", "Jet_neHEF", "Jet_chEmEF", "Jet_neEmEF", "Jet_muEF",
            ]
            # 2024 tags with UParT (corrections.yml btag_algo), and the hemisphere library counted
            # nTagJet with it: carry its score and pt regression too, or jet_selection on the mixed
            # data finds no b-tag branch.
            if self.corrections_metadata[year].get("btag_algo") == "btagUParTAK4B":
                self.jet_branches += ["Jet_btagUParTAK4B", "Jet_UParTAK4RegPtRawCorr",
                                      "Jet_UParTAK4RegPtRawCorrNeutrino", "Jet_UParTAK4RegPtRawRes"]
        else:
            self.jet_branches += ["Jet_btagDeepFlavB", "Jet_bRegCorr"]

        ### target is for new friend trees
        target = Chunk.from_coffea_events(event)

        #
        #  Load the hemisphere libraries
        #
        year_str = year if self.hemi_year_key == "year" else year.replace("_preVFP", "").replace("_postVFP", "")

        test_load_hemi_kdTrees = True
        if test_load_hemi_kdTrees:
            if year_str not in self._hemi_cache:
                yaml_file = f'{self.hemi_stats_path}/hemi_statistics_{year_str}.yml'
                logging.info(f"\nLoading hemisphere libraries = {yaml_file}\n")
                logging.info(f"\nLoading hemisphere library file: {self.hemi_library_yaml} for year {year_str}\n")
                self._hemi_cache[year_str] = init_hemi_data(
                    hemi_metadata_yaml = yaml_file,
                    hemi_files_yaml = self.hemi_library_yaml,
                    year = year_str,
                    hemi_summary_vars = self.hemi_load_vars,
                    jet_branches = self.jet_branches,
                )
            hemi_data, hemi_jet_ranges, hemi_stats = self._hemi_cache[year_str]

        else:
            if year_str not in self._hemi_cache:
                yaml_file = f'{self.hemi_stats_path}/hemi_statistics_{year_str}.yml'
                self._hemi_cache[year_str] = build_hemi_kdtrees(
                    hemi_metadata_yaml = yaml_file,
                    hemi_files_yaml = self.hemi_library_yaml,
                    year = year_str,
                    hemi_summary_vars = self.hemi_summary_vars,
                    jet_branches = self.jet_branches,
                )
            hemi_kd_trees, _, hemi_jet_ranges, hemi_stats, hemi_data = self._hemi_cache[year_str]



        path = fname.replace(fname.split("/")[-1], "")

        if self.subtract_ttbar_with_weights:

            if "FvT" in self.friends:
                event["FvT"] = rename_FvT_friend(target, self.friends["FvT"])
            else:

                FvT_file = f'{fname.replace("picoAOD", "FvT")}'
                event["FvT"] = ( nano_from_root( {FvT_file: "Events"},
                                                              entry_start=estart, entry_stop=estop, schemaclass=FriendTreeSchema).events().FvT )

                if not ak.all(event.FvT.event == event.event):
                    raise ValueError("ERROR: FvT events do not match events ttree")

            setFvTVars("FvT", event)


        event = apply_event_selection( event, self.corrections_metadata[year], cut_on_lumimask=config["cut_on_lumimask"] )


        ## adds all the event mc weights and 1 for data
        weights, list_weight_names = add_weights( event, dataset, year_label,
                                                  self.corrections_metadata[year],
                                                  target=target,
                                                  friend_trigWeight=self.friends.get("trigWeight"),
                                                  config=config,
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

        event = apply_4b_selection( event, self.corrections_metadata[year], config=config,
                                           dataset=dataset,
                                           sel_cfg=self.sel_cfg,
                                           )


        #
        # Apply JCM
        #
        event["weight"] = weights.weight()
        # An explicit JCM_file is stored under "default" (__init__); the weights-file path is per year.
        # Looking up only `year` returned None for the former, silently skipped the pseudo-tag
        # weights, and every chunk then failed on the missing nJet_ps_and_tag.
        if isinstance(self.apply_JCM, dict):
            jcm_model = self.apply_JCM.get(year, self.apply_JCM.get("default"))
            if jcm_model is None:
                raise ValueError(f"apply_JCM is set but no JCM for year {year!r} (have {list(self.apply_JCM)})")
        else:
            jcm_model = self.apply_JCM
        if jcm_model is None:
            # 4b mixing (checked in __init__): real tags only, unit pseudo-tag weight
            event["pseudoTagWeight"]   = np.ones(len(event), dtype=float)
            event["nJet_pseudotagged"] = np.zeros(len(event), dtype=int)
            event["nJet_ps_and_tag"]   = ak.num(event.tagJet, axis=1)
        else:
            weights, list_weight_names = add_pseudotagweights(
                event,
                weights,
                JCM=jcm_model,
                apply_FvT=False,
                isDataForMixed=False,
                list_weight_names=list_weight_names,
                event_metadata=event.metadata,
                year_label=year_label,
                len_event=len(event),
                )


        #
        # Get the trigger weights
        #
        if config["isMC"]:
            if "GluGlu" in dataset:
                ### this is temporary until trigWeight is computed in new code
                # trigWeight_file = uproot.open(f'{event.metadata["filename"].replace("picoAOD", "trigWeight")}')['Events']
                # trigWeight = trigWeight_file.arrays(['event', 'trigWeight_Data', 'trigWeight_MC'], entry_start=estart,entry_stop=estop)
                # if not ak.all(trigWeight.event == event.event):
                #     raise ValueError('trigWeight events do not match events ttree')
                friend = self.friends.get("trigWeight")
                # a friend index that does not cover this sample returns None (or raises)
                try:
                    trigWeight = friend.arrays(target) if friend is not None else None
                except Exception as e:
                    logging.warning(f"trigWeight friend lookup failed for {target}: {e}")
                    trigWeight = None
                if trigWeight is not None:
                    event["trigWeight_Data"] = trigWeight.Data
                    event["trigWeight_MC"]   = trigWeight.MC
                elif self.require_trigWeight:
                    raise ValueError(f"no trigWeight friend for {dataset} (set require_trigWeight: false to write unit weights)")
                else:
                    # e.g. the Run 3 ggF signal, which no trigger-weight friend covers yet
                    logging.warning(f"no trigWeight friend for {dataset}: writing unit trigger weights")
                    event["trigWeight_Data"] = np.ones(len(event))
                    event["trigWeight_MC"]   = np.ones(len(event))


        selections = PackedSelection()
        selections.add( "lumimask", event.lumimask)
        selections.add( "passNoiseFilter", event.passNoiseFilter)
        selections.add( "passHLT", ( event.passHLT if config["cut_on_HLT_decision"] else np.full(len(event), True)  ) )
        selections.add( 'passJetMult',   event.passJetMult )
        mix_tag = {"threeTag": event.threeTag, "fourTag": event.fourTag}.get(self.mix_tags, event.threeTag | event.fourTag)
        if self.event_subsample > 1:
            mix_tag = mix_tag & (ak.to_numpy(event.event) % self.event_subsample == 0)
        selections.add( "passThreeTag", mix_tag)

        cumulative_cuts = ["lumimask"]
        self._cutFlow.fill( "all",             event[selections.all(*cumulative_cuts)], allTag=True )

        other_cuts = ["passNoiseFilter", "passHLT", "passJetMult"]

        for cut in other_cuts:
            cumulative_cuts.append(cut)
            self._cutFlow.fill( cut, event[selections.all(*cumulative_cuts)], allTag=True )

        event["weight"] = weights.weight()

        cumulative_cuts.append( "passThreeTag")
        self._cutFlow.fill( "passThreeTag", event[selections.all(*cumulative_cuts)], allTag=False  )

        #
        # Add Btag SF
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


            self._cutFlow.fill( "passNTag_btagSF", event[selections.all(*cumulative_cuts)], allTag=True )

        # The same cuts as selev below. The old `& passHLT only for data` disagreed with it for Run 3
        # MC, where cut_on_HLT_decision is on: "additional branches do not match the selected events".
        selection = selections.all(*cumulative_cuts)

        selev = event[selections.all(*cumulative_cuts)]

        #
        #  TTbar subtractions using weights
        #
        if self.subtract_ttbar_with_weights:

            pass_ttbar_filter_selev = subtract_ttbar_with_FvT(selev, dataset, year, tt_vs_mj_var=self.ttbar_var)

            pass_ttbar_filter = np.full( len(event), True)
            pass_ttbar_filter[ selections.all(*cumulative_cuts) ] = pass_ttbar_filter_selev
            selections.add( 'pass_ttbar_filter', pass_ttbar_filter )
            cumulative_cuts.append("pass_ttbar_filter")
            self._cutFlow.fill( "pass_ttbar_filter", event[selections.all(*cumulative_cuts)], allTag=True )

            selection = selection & pass_ttbar_filter
            selev = selev[pass_ttbar_filter_selev]

        #
        #  Nothing to mix in this chunk: save no events (the chunk's source range is still recorded, so
        #  the integrity check passes). With 25k-event chunks 6 of 4,052 2025 chunks got here and the
        #  mixer raised "no jet_mult bins fired" (mixeddata_run3_2025_20261016_daa12d2-1f6f43d).
        #
        if len(selev) == 0:
            return (np.zeros(len(event), dtype=bool), None, {})


        #
        # Identify tagged and pstagged jets
        #
        selected_jets             = selev.Jet[selev.Jet.selected]
        sorted_selected_jets      = selected_jets[ak.argsort(selected_jets.btagScore, axis=1, ascending=False)]
        sorted_selected_local_idx = ak.local_index(sorted_selected_jets, axis=1)
        selected_jets["tagged_or_pstagged"] = (sorted_selected_local_idx < selev.nJet_ps_and_tag)
        selev["tag_or_psTag_Jet"] = selected_jets[selected_jets.tagged_or_pstagged]


        #
        #  Split event into hemispheres
        #
        pos_hemi, neg_hemi = split_events_into_hemispheres(selev, tagged_key="tag_or_psTag_Jet")


        #
        #  Do Hemisphere replacement
        #
        all_hemis = ak.concatenate([pos_hemi, neg_hemi], axis=0)
        all_hemis["replaced"] = 0
        all_hemis["match_dist"] = -1

        topk_kept = None
        if self.use_topk_matching:
            if not test_load_hemi_kdTrees:
                raise RuntimeError("use_topk_matching=True requires the load-kdTrees code path (test_load_hemi_kdTrees=True).")
            all_hemis, topk_kept = replace_hemis_topk_kdTrees(
                all_hemis=all_hemis, hemi_jet_ranges=hemi_jet_ranges,
                hemi_stats=hemi_stats, hemi_data=hemi_data,
                hemi_summary_vars=self.hemi_summary_vars, jet_branches=self.jet_branches,
                k_neighbors=self.k_neighbors,
                default_rank=self.default_rank,
                collision_mode=self.collision_mode,
                use_boost_corrected_matching=self.use_boost_corrected_matching,
                exclude_source_event=self.exclude_source_event,
                rank_selection=self.rank_selection,
                k_random=self.k_random,
                mixing_seed=self.mixing_seed,
                boost_acceptance_eta=self.boost_acceptance_eta,
            )
        elif test_load_hemi_kdTrees:
            all_hemis = replace_hemis_load_kdTrees(all_hemis=all_hemis, hemi_jet_ranges=hemi_jet_ranges,
                                                   hemi_stats=hemi_stats, hemi_data=hemi_data, hemi_summary_vars=self.hemi_summary_vars, jet_branches=self.jet_branches,
                                                   use_boost_corrected_matching=self.use_boost_corrected_matching
                                                   )

        else:
            all_hemis = replace_hemis(all_hemis=all_hemis, hemi_kd_trees=hemi_kd_trees, hemi_jet_ranges=hemi_jet_ranges,
                                      hemi_stats=hemi_stats, hemi_data=hemi_data, hemi_summary_vars=self.hemi_summary_vars, jet_branches=self.jet_branches)



        n_event = len(selev)
        pos_hemi_new = all_hemis[:n_event]
        neg_hemi_new = all_hemis[n_event:]

        #
        #  Drop events where the pos and neg replacement hemispheres came from the
        #  same library source event: that degenerately reconstructs a real 4-tag event
        #  and defeats the inter-hemisphere decorrelation mixing is meant to provide.
        #  Topk path: collisions are retried internally; topk_kept is False only for
        #  events whose collision could not be resolved within K. Legacy path: detect
        #  here and drop.
        #
        if self.use_topk_matching:
            not_same_event_selev = np.asarray(topk_kept, dtype=bool)
            n_same_event = int(np.sum(~not_same_event_selev))
            if n_same_event:
                logging.info(f"Dropping {n_same_event}/{n_event} events with unresolvable same-library-event hemisphere pairs (after K={self.k_neighbors})")
        else:
            same_event_selev = ak.to_numpy(
                (pos_hemi_new.event             == neg_hemi_new.event)
                & (pos_hemi_new.run             == neg_hemi_new.run)
                & (pos_hemi_new.luminosityBlock == neg_hemi_new.luminosityBlock)
            )
            not_same_event_selev = ~same_event_selev
            n_same_event = int(np.sum(same_event_selev))
            if n_same_event:
                logging.info(f"Dropping {n_same_event}/{n_event} events with same-library-event hemisphere pairs")

            # Legacy path doesn't emit match_rank; fill zeros so the picoAOD schema is consistent across A/B runs.
            pos_hemi_new = ak.with_field(pos_hemi_new, ak.zeros_like(pos_hemi_new.event), "match_rank")
            neg_hemi_new = ak.with_field(neg_hemi_new, ak.zeros_like(neg_hemi_new.event), "match_rank")

        not_same_event = np.full(len(event), True)
        not_same_event[selections.all(*cumulative_cuts)] = not_same_event_selev
        selections.add("pass_not_same_event_hemi", not_same_event)
        cumulative_cuts.append("pass_not_same_event_hemi")
        self._cutFlow.fill("pass_not_same_event_hemi", event[selections.all(*cumulative_cuts)], allTag=True)

        selection    = selection & not_same_event
        selev        = selev[not_same_event_selev]
        pos_hemi     = pos_hemi[not_same_event_selev]
        neg_hemi     = neg_hemi[not_same_event_selev]
        pos_hemi_new = pos_hemi_new[not_same_event_selev]
        neg_hemi_new = neg_hemi_new[not_same_event_selev]
        n_event      = len(selev)

        #
        #  Signal check (mix_tags threeTag_fourTag): record where each mixed event came from, before
        #  its jets are replaced -- its input tag, and its untagged loose-jet count (the JCM argument).
        #  processor_HH4b reads the files as two datasets by origin and weights the 3b-origin events
        #  by the JCM (MakeMixedData M.7).
        #
        origin_vars = []
        if self.mix_tags != "threeTag":
            selev["mixInputFourTag"] = ak.values_astype(selev.fourTag, np.int8)
            selev["mixInputNUntagged"] = ak.num(selev.Jet[selev.Jet.selected & ~selev.Jet.tagged_loose], axis=1)
            origin_vars = ["mixInputFourTag", "mixInputNUntagged"]


        old_hemi_output_vars = ["thrust_phi",  "event", "run", "luminosityBlock", "weight", "hemisphereId"]
        # delta_rapidity: the z-boost applied to the matched hemisphere (0 without the p_z-boost matching)
        new_hemi_output_vars = old_hemi_output_vars + ["match_dist", "match_rank", "delta_rapidity", "nSelJet", "nTagJet", "nJet"]
        output_vars = list(origin_vars)

        for var_name in old_hemi_output_vars:
            selev[f"posHemiOld_{var_name}"] = pos_hemi[var_name]
            output_vars.append(f"posHemiOld_{var_name}")

            selev[f"negHemiOld_{var_name}"] = neg_hemi[var_name]
            output_vars.append(f"negHemiOld_{var_name}")

        for var_name in new_hemi_output_vars:
            selev[f"posHemiNew_{var_name}"] = pos_hemi_new[var_name]
            output_vars.append(f"posHemiNew_{var_name}")

            selev[f"negHemiNew_{var_name}"] = neg_hemi_new[var_name]
            output_vars.append(f"negHemiNew_{var_name}")


        mixed_Jet = ak.concatenate([pos_hemi_new.Jet, neg_hemi_new.Jet], axis=1)
        selev["Jet"] = mixed_Jet


        #
        #  Sanity check: compute transverse thrust of new jets
        #
        new_thrust = transverse_thrust_awkward_fast(selev.Jet, n_steps=720, refine_rounds=2)
        selev["newThrustPhi"] = new_thrust.phi
        output_vars.append("newThrustPhi")

        #
        #  Add pseudoTagWeight
        #
        output_vars.append("pseudoTagWeight")

        processOutput = {}


        out_branches = {}


        #
        #  Add Jet branches
        #
        for var_name in self.jet_branches:
            var_key = var_name.replace("Jet_", "")
            out_branches[var_name] = selev.Jet[var_key]


        #
        #  Add hemi branches
        #
        for var_name in output_vars:
            out_branches[var_name] = selev[var_name]

        if config["isMC"]:
            out_branches["trigWeight_Data"] = selev.trigWeight_Data
            out_branches["trigWeight_MC"]   = selev.trigWeight_MC
            out_branches["CMSbtag"]        = weights.partial_weight(include=["CMS_btag"])[selections.all(*cumulative_cuts)]


        #
        #  Need to skip all the other jet branches to make sure they have the same number of jets
        #
        if not hasattr(self, "_branch_filter_initialized") or not self._branch_filter_initialized:
            skip_branches = set(self.skip_branches or [])
            for f in event.Jet.fields:
                bname = f"Jet_{f}"
                if bname not in out_branches:
                    skip_branches.add(bname)
            self.skip_branches = list(skip_branches)
            self.update_branch_filter(self.skip_collections, self.skip_branches)
            self._branch_filter_initialized = True
        branches = ak.Array(out_branches)


        return (selection,
                branches,
                processOutput,
                )
