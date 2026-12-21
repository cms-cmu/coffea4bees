from src.physics.common import apply_btag_sf
from src.physics.objects.btag_calibration import evaluate_btag_sf_calibration
from src.physics.objects.btag_fixedwp import apply_btag_sf_fixedwp
from src.physics.event_weights import add_weights as base_add_weights
import correctionlib
import awkward as ak
import numpy as np
import uproot
import logging

def add_weights(
        event,
        dataset: str = None,
        year_label: str = None,
        corrections_metadata: dict = None,
        apply_trigWeight: bool = True,
        friend_trigWeight: callable = None,
        target: callable = None,
        run_systematics: bool = False,
        config : dict = {"do_MC_weights": True, "isTTForMixed": False},
        require_trigWeight: bool = False,
    ):
    """Add the MC event weights.

    require_trigWeight: if True and apply_trigWeight is requested for MC but no trigger
    weight source is available (no `trigWeight` event field and no usable trigWeight friend),
    raise instead of silently skipping the trigger SF. The skip only logged a warning inside
    the dask workers, which let a whole Phase B production run without trigger weights.
    """

    weights, list_weight_names = base_add_weights(
        event,
        do_MC_weights=config["do_MC_weights"],
        dataset=dataset,
        year_label=year_label,
        corrections_metadata=corrections_metadata,
        isTTForMixed=config["isTTForMixed"],
        run_systematics=run_systematics
    )

    if apply_trigWeight and config["do_MC_weights"]:

        reason = None
        if "trigWeight" in event.fields:
            trigWeight = event.trigWeight
        elif friend_trigWeight:
            try:
                trigWeight = friend_trigWeight.arrays(target)
                if trigWeight is None:
                    reason = f"the trigWeight friend has no entry for this file/chunk ({target}); regenerate the trigger-weight friend index for it"
            except Exception as e:
                reason = f"trigWeight friend lookup failed for {target}: {e}"
                trigWeight = None
        else:
            reason = "no `trigWeight` event field and no trigWeight friend configured (friend_file missing or null?)"
            trigWeight = None

        if trigWeight is None:
            msg = (f"apply_trigWeight is True but no trigger weight is available for dataset '{dataset}' "
                   f"({year_label}): {reason}.")
            if require_trigWeight:
                raise RuntimeError(msg + " Provide the trigWeight friend (friend_file), or set "
                                   "require_trigWeight: false / apply_trigWeight: false in the config to run without it.")
            logging.warning(msg + " Skipping trigger weight.")
            return weights, list_weight_names

        if run_systematics:
            hlt = ak.where(event.passHLT, 1., 0.) # type: ignore
            # Symmetrize around nominal trigWeight.Data using 0.5 * (MC - HLT)
            # so histogram variations and cutflow_systematics match the Combine datacard.
            variation = 0.5 * (trigWeight.MC - hlt)
            weights.add(
                "CMS_bbbb_resolved_ggf_triggerEffSF",
                trigWeight.Data,
                trigWeight.Data + variation,
                trigWeight.Data - variation,
            )
        else:
            if config["isRun3"]:

                safe_m_total = ak.where(trigWeight.MC > 0, trigWeight.MC, 1.0)
                raw_sf = trigWeight.Data / safe_m_total
                sf = ak.where(trigWeight.MC > 0, raw_sf, 1.0)


                weights.add(
                    "CMS_bbbb_resolved_ggf_triggerEffSF",
                    sf, #trigWeight.Data
                )

            else:
                weights.add(
                    "CMS_bbbb_resolved_ggf_triggerEffSF",
                    trigWeight.Data
                )
        list_weight_names.append('CMS_bbbb_resolved_ggf_triggerEffSF')
        logging.debug( f"trigWeight {weights.partial_weight(include=['CMS_bbbb_resolved_ggf_triggerEffSF'])[:10]}\n" )

    return weights, list_weight_names

def add_pseudotagweights(
    event,
    weights,
    JCM: callable = None,
    JCM_lowpt: callable = None,
    apply_FvT: bool = False,
    isDataForMixed: bool = False,
    apply_MvD: bool = False,
    apply_MvD_weight: bool = False,
    isMixedDataAll: bool = False,
    list_weight_names: list = [],
    event_metadata: dict = {},
    year_label: str = None,
    len_event: int = None,
    label3b: str = "threeTag",
    lowpt: bool = False,
    subsample_jcms: dict = None,
    year: str = None,
    isMC: bool = False,
):
    """
    Add pseudo-tagging weights to the selected events and update the weights object.

    Args:
        event (awkward.Array): Selected events.
        weights (Weights): Weights object to store the calculated weights.
        JCM (callable, optional): Jet Combinatoric Model function for pseudo-tagging. Defaults to None.
        apply_FvT (bool, optional): Whether to apply FvT weights. Defaults to False.
        JCM_lowpt (callable, optional): Jet Combinatoric Model function for low-pt jets. Defaults to None.
        isDataForMixed (bool, optional): Whether the data is for mixed events. Defaults to False.
        list_weight_names (list, optional): List to store the names of added weights. Defaults to an empty list.
        event_metadata (dict, optional): Metadata for the event. Defaults to an empty dictionary.
        year_label (str, optional): Year label for the dataset. Defaults to None.
        len_event (int, optional): Total number of events. Defaults to None.
        label3b (str, optional): Label for three-tag events. Defaults to "threeTag".

    Returns:
        tuple: Updated weights object and list of weight names.
    """

    # Calculate weight without JCM and FvT
    all_weights = ['genweight', 'CMS_bbbb_resolved_ggf_triggerEffSF', f'CMS_pileup_{year_label}', 'CMS_btag', f'CMS_prefire_{year_label}']
    for w_name in ('ttbb_scale', 'ttbar_scale'):
        if w_name in list_weight_names or (hasattr(weights, '_weights') and w_name in weights._weights):
            all_weights.append(w_name)
    logging.debug( f"noJCM_noFVT partial {weights.partial_weight(include=all_weights)[:10]}" )
    event["weight_noJCM_noFvT"] = weights.partial_weight(include=all_weights)

    # MvD path for mixeddata_all: apply JCM to fourTag events, then MvD weight
    if apply_MvD:
        if not JCM:
            logging.error("Need JCM to use apply_MvD!!!")

        selected_jets = event.Jet.selected_lowpt if lowpt else event.Jet.selected
        tagged_loose  = event.Jet.tagged_loose_lowpt if lowpt else event.Jet.tagged_loose
        event["Jet_untagged_loose"] = event.Jet[selected_jets & ~tagged_loose]
        fourTag = ak.to_numpy(event["fourTag"]).astype(bool)
        jcm_weight = np.ones(len(event), dtype=float)
        # The mixed-data JCM is fit per selected-jet multiplicity (make_jcm_weights.py on
        # selJets_noJCM.n, mixeddata_all four-tag as the "3b" sample) and the MvD / SvB trainings
        # apply it by nSelJets (apply_JCM_from_list); JCM(k) is that fit's weight for nSelJets = k+3.
        # So the argument is nSelJets - 3, NOT nUntaggedLoose + 1 (the 3b-data definition, below):
        # the two agree only with exactly four loose tags, and a mixed event carrying five or more
        # was under-weighted (-4.7 % of the four-tag SB yield in the Run 3 MvD roast, 2026-09-27).
        n_selected = ak.sum(selected_jets[fourTag], axis=1)
        jcm_weight[fourTag], _ = JCM(
            n_selected - 3,
            event.event[fourTag],
        )


        # Calculate weight without FvT

        if isMixedDataAll:
            weight_noMvD = ak.where(
                fourTag,
                event.weight * jcm_weight,
                event.weight
            )

            if apply_MvD_weight:
                weight = np.where(
                    fourTag,
                    jcm_weight * event.MvD.MvD,
                    1.0,
                )
            else:
                weight = np.where(
                    fourTag,
                    jcm_weight,
                    1.0,
                )
        else:
            weight_noMvD = np.ones(len(event), dtype=float)
            weight       = np.ones(len(event), dtype=float)

        event["weight_noMvD"] = weight_noMvD
        logging.debug( f"weight_noMvD {event.weight_noMvD[:10]}\n" )

        if apply_MvD_weight:
            event["highMvD"] = event.MvD.MvD > 10

        weights.add("MvD", weight)
        list_weight_names.append("MvD")
        logging.debug(f"MvD {weights.partial_weight(include=['MvD'])[:10]}")

        if apply_MvD_weight:
            # Store per-event weight for TTbar4b_from_MvD histogram filling.
            # Use weights excluding MvD (includes JCM) multiplied by p_t4/p_mix4 for fourTag events.
            p_t4   = ak.to_numpy(event.MvD.p_t4).astype(float)
            p_mix4 = ak.to_numpy(event.MvD.p_mix4).astype(float)
            mix4_to_t4 = np.where(p_mix4 == 0, 0.0, p_t4 / p_mix4)
            # Clamp the per-event TTbar reweight factor (p_t4/p_mix4) to avoid
            # pathologically large weights from small p_mix4 in the tails.
            TTBAR_REWEIGHT_CLAMP = 3.0
            mix4_to_t4 = np.minimum(mix4_to_t4, TTBAR_REWEIGHT_CLAMP)
            base_weight = weights.partial_weight(exclude=["MvD"])
            w_mix4_to_t4 = np.where(fourTag, base_weight * jcm_weight * mix4_to_t4, base_weight)

            # w_mix4_to_t4 is a flat per-event numpy array (depth 1); assign it
            # directly. ak.from_regular defaults to axis=1, which doesn't exist
            # on a depth-1 array and raised AxisError under awkward-v2/coffea-2025.
            event["weight_mix4_to_t4_MvD"] = w_mix4_to_t4
            logging.debug(f"weight_mix4_to_t4_MvD {event['weight_mix4_to_t4_MvD'][:10]}")

            # Alias for _noMvD histogram TTbar filling: mix4_to_t4 conversion, no MvD classifier
            event["weight_mix4_to_t4_MvD_noMvD"] = w_mix4_to_t4

        # Multi-subsample MvD weights (bkg_syst closure of the MvD method, Stage F_1): for each
        # subsample v, its own mixed-data JCM (by nSelJets - 3, as above) times its own MvD_v
        # classifier, on the four-tag events of the mixed_all sample.
        if subsample_jcms and isMixedDataAll:
            base_event_weight = np.array(event.weight, dtype=float, copy=True)
            n_selected_all = ak.to_numpy(ak.sum(selected_jets, axis=1))
            for v_name, jcm_entry in subsample_jcms.items():
                jcm_v = _resolve_subsample_jcm(jcm_entry, year, year_label, v_name)
                mvd_field = f"MvD_{v_name}"
                if mvd_field not in event.fields:
                    raise RuntimeError(f"apply_MvD with subsample {v_name}: no friend '{mvd_field}' loaded")
                mvd_v = getattr(event, mvd_field)
                w_jcm_v = np.ones(len(event), dtype=float)
                if np.any(fourTag):
                    w_jcm_v[fourTag], _ = jcm_v(n_selected_all[fourTag] - 3, event.event[fourTag])
                mvd_val = ak.to_numpy(mvd_v.MvD).astype(float)
                event[f"weight_{v_name}"] = np.where(fourTag, base_event_weight * w_jcm_v * mvd_val,
                                                     base_event_weight)
                p_t4_v = ak.to_numpy(mvd_v.p_t4).astype(float)
                p_mix4_v = ak.to_numpy(mvd_v.p_mix4).astype(float)
                ratio_v = np.minimum(np.where(p_mix4_v == 0, 0.0, p_t4_v / np.where(p_mix4_v == 0, 1.0, p_mix4_v)), 3.0)
                event[f"weight_mix4_to_t4_MvD_{v_name}"] = np.where(fourTag, base_event_weight * w_jcm_v * ratio_v,
                                                                    base_event_weight)

        return weights, list_weight_names

    logging.debug(f"three 3b events flag: {event[label3b][:10]}")
    # logging.debug(f"three 4b events flag: {event['lowpt_fourTag'][:10]}")

    if JCM:

        # Calculate pseudo-tagging weights
        selected_jets = event.Jet.selected_lowpt if lowpt else event.Jet.selected
        # selected_jets = event.Jet.selected
        tagged_loose = event.Jet.tagged_loose_lowpt if lowpt else event.Jet.tagged_loose
        # tagged_loose = event.Jet.tagged_loose
        event["Jet_untagged_loose"] = event.Jet[selected_jets & ~tagged_loose]
        pseudoTagWeight = np.ones(len(event), dtype=float)
        nJet_pseudotagged = np.zeros(len(event), dtype=int)

        # Debug logging: Log JCM inputs
        n_3tag_events = np.sum(event[label3b])
        logging.debug(f"\n*** Total {label3b} events in this chunk: {n_3tag_events} ***")
        if n_3tag_events > 0:
            nUntagged_jets_3tag = ak.num(event[event[label3b]]['Jet_untagged_loose'], axis=1)
            event_numbers_3tag = event.event[event[label3b]]

            logging.debug(f"\n{'='*80}")
            logging.debug(f"JCM Debug - Processing {n_3tag_events} events with label '{label3b}'")
            logging.debug(f"Lowpt mode: {lowpt}")
            logging.debug(f"Total events in chunk: {len(event)}")
            logging.debug(f"Number of {label3b} events: {n_3tag_events}")
            logging.debug(f"{'='*80}")

            # Show first 10 events
            n_show = min(10, n_3tag_events)
            logging.debug(f"\nFirst {n_show} {label3b} events being sent to JCM:")
            logging.debug(f"{'Idx':<6} | {'EventNum':<12} | {'nUntagged':<10} | {'nSelected':<10} | {'nTagged':<10}")
            logging.debug("-" * 70)

            for i in range(n_show):
                evt_idx = np.where(event[label3b])[0][i]
                n_untagged = nUntagged_jets_3tag[i]
                n_selected = ak.num(event.Jet[evt_idx][selected_jets[evt_idx]], axis=0)
                n_tagged = ak.num(event.Jet[evt_idx][tagged_loose[evt_idx]], axis=0)
                logging.debug(f"{i:<6} | {event_numbers_3tag[i]:<12} | {n_untagged:<10} | {n_selected:<10} | {n_tagged:<10}")

            # Show distribution of untagged jets
            unique, counts = np.unique(nUntagged_jets_3tag.to_numpy(), return_counts=True)
            logging.debug(f"\nDistribution of nUntagged jets in {label3b} events:")
            for nj, count in zip(unique, counts):
                logging.debug(f"  nUntagged={nj}: {count} events ({100*count/n_3tag_events:.1f}%)")

        pseudoTagWeight[event[label3b]], nJet_pseudotagged[event[label3b]] = JCM(
            ak.num(event[event[label3b]]['Jet_untagged_loose'], axis=1),
            event.event[event[label3b]]
        )

        # Debug logging: Log JCM outputs
        if n_3tag_events > 0:
            logging.debug(f"\nJCM Output:")
            logging.debug(f"{'Idx':<6} | {'EventNum':<12} | {'nUntagged':<10} | {'Weight':<15} | {'nPseudotag':<12}")
            logging.debug("-" * 70)

            for i in range(n_show):
                evt_idx = np.where(event[label3b])[0][i]
                logging.debug(f"{i:<6} | {event_numbers_3tag[i]:<12} | {nUntagged_jets_3tag[i]:<10} | "
                             f"{pseudoTagWeight[evt_idx]:<15.6f} | {nJet_pseudotagged[evt_idx]:<12}")

            # Statistics on weights
            weights_3tag = pseudoTagWeight[event[label3b]]
            weighted_sum = np.sum(weights_3tag)
            logging.debug(f"\nWeight statistics for {label3b} events:")
            logging.debug(f"  Min weight: {np.min(weights_3tag):.6f}")
            logging.debug(f"  Max weight: {np.max(weights_3tag):.6f}")
            logging.debug(f"  Mean weight: {np.mean(weights_3tag):.6f}")
            logging.debug(f"  Median weight: {np.median(weights_3tag):.6f}")
            logging.debug(f"  Weights = 1.0: {np.sum(weights_3tag == 1.0)} events")
            logging.debug(f"  Weights < 1.0: {np.sum(weights_3tag < 1.0)} events")
            logging.debug(f"  Weights > 1.0: {np.sum(weights_3tag > 1.0)} events")
            logging.debug(f"  *** WEIGHTED SUM: {weighted_sum:.1f} (unweighted: {n_3tag_events}) ***")
            logging.debug(f"  *** Effective weight factor: {weighted_sum/n_3tag_events:.6f} ***")
            logging.debug(f"{'='*80}\n")

        event["nJet_pseudotagged"] = nJet_pseudotagged
        event["pseudoTagWeight"] = pseudoTagWeight
        logging.debug( f"pseudoTagWeight {event.pseudoTagWeight[:10]}\n" )
        logging.debug( f"nJet_pseudotagged {event.nJet_pseudotagged[:10]}\n" )

        # Update number of tagged jets
        tagJet = event.tagJet_lowpt if lowpt else event.tagJet
        # tagJet = event.tagJet
        tagJet_loose = event.tagJet_loose_lowpt if lowpt else event.tagJet_loose
        # tagJet_loose = event.tagJet_loose
        nTagJets = ak.num(tagJet, axis=1).to_numpy()
        nTagJets[event[label3b]] = ak.num(tagJet_loose[event[label3b]], axis=1)
        event["nJet_ps_and_tag"] = nJet_pseudotagged + nTagJets

        # event["pseudoTagWeight_lowpt"] = np.ones(len(event), dtype=float)  # Initialize dummy lowpt pseudoTagWeight

        # if 'lowpt' in label3b:
        #     event["weight_noJCM_lowpt_noFvT"] = event.weight_noJCM_noFvT * event.pseudoTagWeight

        #     if JCM_lowpt:

        #         event["Jet_untagged_loose_lowpt"] = event.Jet[event.Jet.selected_lowpt & ~event.Jet.tagged_loose_lowpt]
        #         pseudoTagWeight_lowpt = np.ones(len(event), dtype=float)
        #         nJet_pseudotagged_lowpt = np.zeros(len(event), dtype=int)

        #         pseudoTagWeight_lowpt[event[label3b]], nJet_pseudotagged_lowpt[event[label3b]] = JCM_lowpt(
        #             ak.num(event[event[label3b]]['Jet_untagged_loose_lowpt'], axis=1),
        #             event.event[event[label3b]]
        #         )
        #         event["nJet_pseudotagged_lowpt"] = nJet_pseudotagged_lowpt
        #         event["pseudoTagWeight_lowpt"] = pseudoTagWeight_lowpt
        #         logging.debug( f"pseudoTagWeight_lowpt {event.pseudoTagWeight_lowpt[:10]}\n" )
        #         logging.debug( f"nJet_pseudotagged_lowpt {event.nJet_pseudotagged_lowpt[:10]}\n" )

        #         # Update number of tagged jets
        #         nTagJets_lowpt = ak.num(event.Jet.tagged_lowpt, axis=1).to_numpy()
        #         nTagJets_lowpt[event[label3b]] = ak.num(event.Jet.tagged_loose_lowpt[event[label3b]], axis=1)
        #         event["nJet_ps_and_tag_lowpt"] = nJet_pseudotagged_lowpt + nTagJets_lowpt

        # Calculate weight without FvT
        weight_noFvT = ak.where(
            event[label3b],
            event.weight * event.pseudoTagWeight, # * event.pseudoTagWeight_lowpt,
            event.weight
        )

        event["weight_noFvT"] = weight_noFvT
        logging.debug( f"weight_noFvT {event.weight_noFvT[:10]}\n" )

        # Apply FvT weights if required (never apply FvT.FvT reweighting to MC;
        # MC threeTag only gets pseudoTagWeight, while keeping event.FvT for FvT.* histograms)
        if apply_FvT and ("FvT" in event.fields) and not isMC:
            if isDataForMixed:
                for _JCM_load, _FvT_name in zip(event_metadata["JCM_loads"], event_metadata["FvT_names"]):
                    event[f"weight_{_FvT_name}"] = np.where(
                        event[label3b],
                        event.weight * getattr(event, f"{_JCM_load}") * getattr(getattr(event, _FvT_name), _FvT_name),
                        event.weight,
                    )

                weight_JCM = np.where(
                    event[label3b],
                    getattr(event, f"{event_metadata['JCM_loads'][0]}"),
                    1.0
                )
                weights.add("JCM", weight_JCM)
                list_weight_names.append("JCM")
                logging.debug( f"JCM {weights.partial_weight(include=['JCM'])[:10]}\n" )

                weight_FvT = np.where(
                    event[label3b],
                    event.FvT.FvT,
                    1.0
                )
                weights.add("FvT", weight_FvT)
                list_weight_names.append("FvT")
                logging.debug( f"FvT {weights.partial_weight(include=['FvT'])[:10]}\n" )

            else:
                # Audit-only NaN check on the FvT friend-tree branches in the
                # selected threeTag region. Scope to preselection cuts so
                # events rejected before HCR-input dumping (e.g. failing
                # lumimask/passNoiseFilter/passHLT/passJetMult) do not trigger
                # false-positive warnings.
                threeTag_mask = ak.to_numpy(event[label3b])
                for field in ("lumimask", "passNoiseFilter", "passJetMult", "passHLT"):
                    if field in event.fields:
                        threeTag_mask = threeTag_mask & ak.to_numpy(event[field])
                n_threeTag = int(threeTag_mask.sum())
                for branch in ("FvT", "d3_to_t4", "d3_to_t3", "d3_to_d4"):
                    if not hasattr(event.FvT, branch):
                        continue
                    vals = ak.to_numpy(getattr(event.FvT, branch))
                    n_nan = int((np.isnan(vals) & threeTag_mask).sum())
                    if n_nan:
                        logging.warning(
                            f"[FvT NaN check] {n_nan} NaN values in FvT.{branch} "
                            f"over {n_threeTag} threeTag events"
                        )

                weight = np.where(
                    event[label3b],
                    # event["pseudoTagWeight"] * event["pseudoTagWeight_lowpt"] * event.FvT.FvT,
                    event["pseudoTagWeight"] * event.FvT.FvT,
                    1.0
                )
                weights.add("FvT", weight)
                list_weight_names.append("FvT")
                logging.debug( f"FvT {weights.partial_weight(include=['FvT'])[:10]}\n" )


                weight_d3_to_t4 = ak.where(
                    event[label3b],
                    event.weight * event.pseudoTagWeight * event.FvT.d3_to_t4,
                    event.weight
                )
                # weight_d3_to_t4 = ak.where(event[label3b], event.weight * event.pseudoTagWeight * event.pseudoTagWeight_lowpt * event.FvT.d3_to_t4, event.weight)
                event["weight_d3_to_t4"] = weight_d3_to_t4
                event["weight_d3_to_t4_noFvT"] = weight_d3_to_t4  # alias for _noFvT histogram TTbar4b filling
                logging.debug( f"weight_d3_to_t4 {event.weight_d3_to_t4[:10]}\n" )

                weight_d3_to_t3 = ak.where(
                    event[label3b],
                    event.weight * event.pseudoTagWeight * event.FvT.d3_to_t3,
                    event.weight
                )
                # weight_d3_to_t3 = ak.where(event[label3b], event.weight * event.pseudoTagWeight * event.pseudoTagWeight_lowpt * event.FvT.d3_to_t3, event.weight)
                event["weight_d3_to_t3"] = weight_d3_to_t3
                event["weight_d3_to_t3_noFvT"] = weight_d3_to_t3  # alias for _noFvT histogram TTbar3b filling
                logging.debug( f"weight_d3_to_t3 {event.weight_d3_to_t3[:10]}\n" )

                if hasattr(event.FvT, "d3_to_d4"):
                    weight_d3_to_d4 = ak.where(
                        event[label3b],
                        event.weight * event.pseudoTagWeight * event.FvT.d3_to_d4,
                        event.weight
                    )
                    event["weight_d3_to_d4"] = weight_d3_to_d4
                    event["weight_d3_to_d4_noFvT"] = weight_d3_to_d4  # alias for _noFvT histogram Bkg4b filling
                    logging.debug( f"weight_d3_to_d4 {event.weight_d3_to_d4[:10]}\n" )

        else:
            weight_noFvT = ak.where(
                event[label3b],
                event["pseudoTagWeight"], # * event["pseudoTagWeight_lowpt"],
                1.0
            )
            weights.add("no_FvT", weight_noFvT)
            list_weight_names.append("no_FvT")
            logging.debug( f"no_FvT {weights.partial_weight(include=['no_FvT'])[:10]}\n" )

        # Multi-subsample weights (Stage F_1 single-pass background model)
        if subsample_jcms:
            n_3tag_events = int(np.sum(event[label3b]))
            nUntagged_jets_3tag = ak.num(event[event[label3b]]['Jet_untagged_loose'], axis=1) if n_3tag_events > 0 else []
            event_numbers_3tag = event.event[event[label3b]] if n_3tag_events > 0 else []

            weights_era = year
            if weights_era == "2018":
                weights_era = "UL18"
            elif weights_era == "2017":
                weights_era = "UL17"
            elif weights_era == "2016":
                weights_era = "UL16_preVFP"

            base_event_weight = np.array(event.weight, dtype=float, copy=True)
            for v_name, jcm_entry in subsample_jcms.items():
                if isinstance(jcm_entry, dict):
                    jcm_v = jcm_entry.get(weights_era) or jcm_entry.get(year_label) or jcm_entry.get(year) or jcm_entry.get("default")
                else:
                    jcm_v = jcm_entry

                if jcm_v is not None and n_3tag_events > 0:
                    if hasattr(jcm_v, "JCM_weights") and len(jcm_v.JCM_weights) > 0:
                        w_arr = np.array(jcm_v.JCM_weights, dtype=float)
                        w_table = np.zeros(len(w_arr) + 1, dtype=float)
                        w_table[1:] = w_arr
                        n_untagged_np = ak.to_numpy(nUntagged_jets_3tag).astype(int)
                        clamped_idx = np.clip(n_untagged_np, 0, len(w_table) - 1)
                        w_jcm_v = w_table[clamped_idx]
                    else:
                        w_jcm_v, _ = jcm_v(nUntagged_jets_3tag, event_numbers_3tag)
                elif n_3tag_events > 0:
                    available = list(jcm_entry.keys()) if isinstance(jcm_entry, dict) else str(jcm_entry)
                    raise RuntimeError(f"Missing JCM model for subsample {v_name} era '{weights_era}' (available: {available})")
                else:
                    w_jcm_v = np.empty(0, dtype=float)

                fvt_field = f"FvT_{v_name}" if f"FvT_{v_name}" in event.fields else "FvT"
                fvt_obj = getattr(event, fvt_field) if fvt_field in event.fields else None

                w_data_v = np.copy(base_event_weight)
                w_t4_v = np.copy(base_event_weight)
                w_t3_v = np.copy(base_event_weight)
                w_d4_v = np.copy(base_event_weight)

                if n_3tag_events > 0 and fvt_obj is None and apply_FvT and not isMC:
                    raise RuntimeError(
                        f"Missing {fvt_field} friend tree for {n_3tag_events} three-tag events in subsample "
                        f"'{v_name}' (year={year}, year_label={year_label}); refusing to leave weight_{v_name} unweighted."
                    )

                if n_3tag_events > 0 and fvt_obj is not None:
                    mask3 = np.asarray(event[label3b]).astype(bool)
                    base_w = base_event_weight[mask3]
                    fvt_val = np.asarray(fvt_obj.FvT[mask3])
                    w_data_v[mask3] = base_w * w_jcm_v * fvt_val
                    if hasattr(fvt_obj, "d3_to_t4"):
                        w_t4_v[mask3] = base_w * w_jcm_v * np.asarray(fvt_obj.d3_to_t4[mask3])
                    if hasattr(fvt_obj, "d3_to_t3"):
                        w_t3_v[mask3] = base_w * w_jcm_v * np.asarray(fvt_obj.d3_to_t3[mask3])
                    if hasattr(fvt_obj, "d3_to_d4"):
                        w_d4_v[mask3] = base_w * w_jcm_v * np.asarray(fvt_obj.d3_to_d4[mask3])

                event[f"weight_{v_name}"] = w_data_v
                event[f"weight_d3_to_t4_{v_name}"] = w_t4_v
                event[f"weight_d3_to_t3_{v_name}"] = w_t3_v
                event[f"weight_d3_to_d4_{v_name}"] = w_d4_v

    # Without a JCM there is no pseudo-tag weight to leave out, so the no-FvT weight is the event weight
    # (what the JCM branch above gives four-tag events). Setting it keeps the *_noFvT histograms
    # (SvB_MA_noFvT, ...) in no-JCM runs, e.g. the bkg_syst A_3 pass over the four-tag closure
    # subsamples, which the A_3 no-FvT validation plots compare with the nominal 3b x JCM model.
    if not JCM and "weight_noFvT" not in event.fields:
        event["weight_noFvT"] = event.weight

    return weights, list_weight_names

def _resolve_subsample_jcm(jcm_entry, year, year_label, v_name):
    """The JCM callable of one subsample, from a per-era dict (as the FvT subsample path reads it)."""
    weights_era = {"2018": "UL18", "2017": "UL17", "2016": "UL16_preVFP"}.get(year, year)
    if isinstance(jcm_entry, dict):
        jcm_v = (jcm_entry.get(weights_era) or jcm_entry.get(year_label) or jcm_entry.get(year)
                 or jcm_entry.get("default"))
    else:
        jcm_v = jcm_entry
    if jcm_v is None:
        available = list(jcm_entry.keys()) if isinstance(jcm_entry, dict) else str(jcm_entry)
        raise RuntimeError(f"Missing JCM model for subsample {v_name} era '{weights_era}' (available: {available})")
    return jcm_v


def add_btagweights( event, weights,
                    list_weight_names: list = [],
                    shift_name: str = None,
                    run_systematics: bool = False,
                    use_prestored_btag_SF: bool = False,
                    corrections_metadata: dict = None,
                    isRun3: bool = False,
                    btag_calibration = None,
                    btag_calibration_sample: str = None,
                    btag_sf_mode: str = "shape",
                    btag_efficiency = None,
                    btag_working_points: list = None,
                    btag_fixedwp_uncertainties: dict = None,
                    ):
    """Add the b-tagging SF as the weight `CMS_btag`.

    btag_sf_mode: "shape" (SF as a function of the discriminant, `<tagger>_shape`) or "fixedwp"
    (fixed working point SFs, `<tagger>_comb` and `<tagger>_light`, for the one or several
    working points of `btag_working_points`). The fixed-WP mode needs `btag_efficiency`, the MC
    b-tagging efficiency map of the sample (src.physics.objects.btag_fixedwp.BtagEfficiency.get) or a
    list of (efficiency map, event mask) for samples whose events use different maps, and
    gives the variations `CMS_btag_hf_<source>` and `CMS_btag_lf_<source>`;
    `btag_fixedwp_uncertainties` ({"heavy": [...], "light": [...]}) restricts the sources.

    btag_calibration: evaluator of the b-tag SF calibration (src.physics.objects.btag_calibration),
    or None. If given, the SF and each of its variations are multiplied by the (Njet, HT)
    calibration of `btag_calibration_sample` derived for that same variation, which removes the
    normalization effect of the SF. The product is stored under the same weight name `CMS_btag`.
    """

    if btag_sf_mode not in ("shape", "fixedwp"):
        raise ValueError(f"Unknown b-tag SF mode '{btag_sf_mode}' (expected 'shape' or 'fixedwp')")

    if use_prestored_btag_SF:
        if btag_calibration is not None:
            logging.warning("b-tag SF calibration is not applied to the pre-stored b-tag SF (CMSbtag)")
        weights.add( "CMS_btag", event.CMSbtag )
    elif btag_sf_mode == "fixedwp":
        if btag_calibration is not None:
            raise ValueError("The (Njet, HT) b-tag SF calibration is meant for the shape SF: it cannot be combined with the fixed-WP SF")
        if btag_efficiency is None:
            raise ValueError("The fixed-WP b-tag SF needs the MC b-tagging efficiency map of the sample (btag_efficiency)")

        # On JES/JER shifts only the central SF is computed, with the shifted jets (as for the shape SF)
        do_variations = (not shift_name) & run_systematics
        btag_SF_weights, btag_variations = apply_btag_sf_fixedwp(
            event.selJet_no_bRegCorr,
            btag_algo=corrections_metadata["btag_algo"],
            correction_file=corrections_metadata["btagSF"],
            efficiency_map=btag_efficiency,
            working_points=btag_working_points,
            analysis_wps=corrections_metadata.get("btagWP"),
            run_systematics=do_variations,
            uncertainties=btag_fixedwp_uncertainties,
        )
        if do_variations:
            weights.add_multivariation( "CMS_btag", ak.to_numpy(btag_SF_weights["btagSF_central"]),
                                        btag_variations,
                                        [ ak.to_numpy(btag_SF_weights[f"btagSF_up_{name}"]) for name in btag_variations ],
                                        [ ak.to_numpy(btag_SF_weights[f"btagSF_down_{name}"]) for name in btag_variations ], )
        else:
            weights.add( "CMS_btag", ak.to_numpy(btag_SF_weights["btagSF_central"]) )
    else:

        sys_value = "central"
        if shift_name and ( 'CMS_scale_j_' in shift_name ):
            if 'Down' in shift_name:
                sys_value = f"down_jes{shift_name.replace('CMS_scale_j_', '').replace('Down', '')}"
            elif 'Up' in shift_name:
                sys_value = f"up_jes{shift_name.replace('CMS_scale_j_', '').replace('Up', '')}"
        logging.debug(f"shift_name: {shift_name}, sys_value: {sys_value}\n\n")

        btag_SF_weights = apply_btag_sf(
            event.selJet_no_bRegCorr,
            correction_type="particleNet_shape" if isRun3 else "deepJet_shape",
            sys_value="central",
            correction_file=corrections_metadata["btagSF"],
            btag_uncertainties=corrections_metadata["btag_uncertainties"] if (not shift_name) & run_systematics else None
        )

        if btag_calibration is not None:
            # Same jets as the ones entering the SF product. On JES/JER shifts only the central
            # SF is computed, so the central map is evaluated at the shifted (Njet, HT).
            calib_njet = ak.num(event.selJet_no_bRegCorr)
            calib_ht = ak.sum(event.selJet_no_bRegCorr.pt, axis=1)
            for name in btag_SF_weights:
                btag_SF_weights[name] = btag_SF_weights[name] * evaluate_btag_sf_calibration(
                    btag_calibration, btag_calibration_sample, name.replace("btagSF_", "", 1), calib_njet, calib_ht
                )

        if (not shift_name) & run_systematics:
            weights.add_multivariation( f"CMS_btag", btag_SF_weights["btagSF_central"],
                                        corrections_metadata["btag_uncertainties"],
                                        [ var.to_numpy() for name, var in btag_SF_weights.items() if "_up" in name ],
                                        [ var.to_numpy() for name, var in btag_SF_weights.items() if "_down" in name ], )
        else:
            weights.add( "CMS_btag", btag_SF_weights["btagSF_central"] )

    list_weight_names.append(f"CMS_btag")

    return weights, list_weight_names
