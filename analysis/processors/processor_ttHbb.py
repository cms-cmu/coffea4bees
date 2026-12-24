from __future__ import annotations

import logging
import numpy as np
import awkward as ak
from coffea.analysis_tools import PackedSelection
from coffea import processor
from coffea4bees.analysis.processors.processor_HH4b import HH4bBaseProcessor, _UNSET
from coffea4bees.analysis.helpers.filling_histograms import (
    filling_ttHbb_histograms,
    filling_syst_histograms,
)
from coffea4bees.analysis.helpers.SvB_helpers_ttHbb import set_ttHbb_SvB_vars
from coffea4bees.analysis.helpers.candidates_selection_ttHbb import create_cand_jet_dijet_quadjet_ttHbb
from coffea4bees.analysis.helpers.truth_tools import label_jet_truth_parent
from coffea4bees.analysis.helpers.ttbar_decay import GROUPED_CATEGORIES, classify_ttbar_decays

class ttHbbProcessor(HH4bBaseProcessor):
    """
    Fully decoupled Coffea processor for ttH(bb) analysis workflows.
    Inherits core event/object selection and corrections from HH4bBaseProcessor
    while isolating ttHbb SvB score derivation and histogram filling (skipping HH mass plots).

    pairing selects the candidate pairing: 'nominal' (default, 3 st/pt-sorted lead/subl pairings)
    or 'can_ttH' (6 ordered canH/canTT pairings, see create_cand_jet_dijet_quadjet_ttHbb).

    On ttHbb MC (processName starting with "ttHbb") jets are also truth-labeled (H/t/o),
    quadJet_truth (the truth H-H / t-t pairing) is stored and the truth histograms are filled.
    Truth labels never filter events, so quadJet/quadJet_selected and all other histograms are
    unaffected; quadJet_truth is None for events without a full H,H,t,t candidate-jet match.
    quadJet_truth and its histograms need the canH/canTT slots, so only exist for pairing='can_ttH'.
    """
    def __init__(
        self,
        *,
        friends=None,
        weights=None,
        SvB_MA=_UNSET,
        SvB=None,
        blind=False,
        apply_JCM=True,
        JCM_file=None,
        apply_FvT=True,
        apply_trigWeight=True,
        apply_btagSF=True,
        apply_boosted_veto=False,
        run_SvB=True,
        top_reconstruction="fast",
        plot_ttbar_with_weights=True,
        hist_cuts=[],
        classify_Z_decay=False,
        pairing="nominal",
        FvT_max_clamp=None,
        corrections_metadata: dict = None,
        ttbb_scale: float = 1.0,
        ttbar_scale: float = 1.0,
        fill_histograms=True,
        svb_binning=None,
        svb_binning_file=None,
        **kwargs,
    ):
        logging.info("Initializing decoupled ttHbbProcessor")
        self.classify_Z_decay = classify_Z_decay
        self.pairing = pairing
        self.ttbb_scale = float(ttbb_scale)
        self.ttbar_scale = float(ttbar_scale)
        self.fill_histograms = fill_histograms
        self.cutflow_truth_var = "genHT"
        self.cutflow_truth_bins = (100, 0, 2000)
        self.cutflow_truth_label = "$H_T^{gen}$ [GeV]"

        binning_source = svb_binning or svb_binning_file or kwargs.get("svb_binning") or kwargs.get("svb_binning_file")
        self.svb_binning = {}
        if binning_source:
            if isinstance(binning_source, str):
                import json, os
                try:
                    if binning_source.startswith("root://"):
                        import fsspec
                        with fsspec.open(binning_source, "r") as f:
                            self.svb_binning = json.load(f)
                        logging.info(f"Loaded dynamic SvB binning from {binning_source}")
                    elif os.path.exists(binning_source):
                        with open(binning_source, "r") as f:
                            self.svb_binning = json.load(f)
                        logging.info(f"Loaded dynamic SvB binning from {binning_source}")
                    else:
                        logging.warning(f"svb_binning file not found: {binning_source}, falling back to default")
                except Exception as e:
                    logging.warning(f"Failed to load svb_binning from {binning_source}: {e}, falling back to default")
            elif isinstance(binning_source, dict):
                self.svb_binning = binning_source
            elif isinstance(binning_source, (list, np.ndarray)):
                self.svb_binning = {"bin_edges": binning_source}

        if weights is None:
            weights = "coffea4bees/metadata/weights/weights_ttHbb.yml"
        super().__init__(
            friends=friends,
            weights=weights,
            SvB_MA=SvB_MA,
            SvB=SvB,
            blind=blind,
            apply_JCM=apply_JCM,
            JCM_file=JCM_file,
            apply_FvT=apply_FvT,
            apply_trigWeight=apply_trigWeight,
            apply_btagSF=apply_btagSF,
            apply_boosted_veto=apply_boosted_veto,
            run_SvB=run_SvB,
            top_reconstruction=top_reconstruction,
            plot_ttbar_with_weights=plot_ttbar_with_weights,
            hist_cuts=hist_cuts,
            corrections_metadata=corrections_metadata,
            fill_histograms=fill_histograms,
            FvT_max_clamp=FvT_max_clamp,
            **kwargs,
        )

    def _is_ttHbb_MC(self):
        return self.config["isMC"] and self.processName.startswith("ttHbb")

    def _is_ttbar_MC(self):
        return (
            self.config.get("isMC", False)
            and not self._is_ttHbb_MC()
            and (
                self.processName.startswith("TTTo")
                or self.processName.startswith("TT_")
                or self.processName.startswith("TTbar")
                or self.processName.startswith("TTbb")
            )
        )

    def process_shift(self, event, shift_name, weights, list_weight_names):
        """Process one systematic shift (or nominal), applying ttbb_scale or ttbar_scale if requested."""
        scale = getattr(self, "ttbb_scale", 1.0)
        if scale == 1.0 and "ttbb_scale" in self.config:
            scale = float(self.config["ttbb_scale"])

        if (
            scale != 1.0
            and self.config.get("isMC", False)
            and not self._is_ttHbb_MC()
            and "genTtbarId" in event.fields
            and "ttbb_scale" not in list_weight_names
        ):
            from coffea4bees.analysis.helpers.ttbar_categories import is_ttB
            ttb_mask = np.asarray(ak.to_numpy(is_ttB(event.genTtbarId)))
            scale_factor = np.where(ttb_mask, scale, 1.0)
            weights.add("ttbb_scale", scale_factor)
            list_weight_names.append("ttbb_scale")
            logging.info(
                f"Applied ttbb_scale={scale} to {int(np.sum(ttb_mask))} / {len(event)} ttB events in {self.dataset}"
            )

        scale_ttbar = getattr(self, "ttbar_scale", 1.0)
        if scale_ttbar == 1.0 and "ttbar_scale" in self.config:
            scale_ttbar = float(self.config["ttbar_scale"])

        if (
            scale_ttbar != 1.0
            and self._is_ttbar_MC()
            and "ttbar_scale" not in list_weight_names
        ):
            weights.add("ttbar_scale", np.full(len(event), scale_ttbar))
            list_weight_names.append("ttbar_scale")
            logging.info(
                f"Applied ttbar_scale={scale_ttbar} to {len(event)} events in {self.dataset}"
            )

        return super().process_shift(event, shift_name, weights, list_weight_names)

    def _compute_ttHbb_decay_code(self, genpart):
        """Return integer array (0..len(GROUPED_CATEGORIES)-1) for ttbar decay modes."""
        decay_info = classify_ttbar_decays(genpart)
        code = np.full(len(genpart), len(GROUPED_CATEGORIES) - 1, dtype=np.int32)
        for idx, cat in enumerate(GROUPED_CATEGORIES):
            mask = np.asarray(ak.to_numpy(decay_info["grouped_masks"][cat]), dtype=bool)
            code[mask] = idx
        return code

    def apply_selection(self, event):
        """On ttHbb MC, attach truth parent labels and ttbar decay mode before object selection so selJet/canJet/selev inherit them."""
        self._ttHbb_decay_inclusive_hist = None
        if self._is_ttHbb_MC():
            if "GenPart" in event.fields:
                for name, values in label_jet_truth_parent(event.Jet, event.GenPart).items():
                    event["Jet", name] = values
                decay_code = self._compute_ttHbb_decay_code(event.GenPart)
                event["ttHbb_decay_mode"] = decay_code
            else:
                event["Jet", "truthParent"] = ak.unflatten(np.full(ak.sum(ak.num(event.Jet)), "o"), ak.num(event.Jet))
        return super().apply_selection(event)

    def load_SvB(self, event):
        """Load SvB scores and derive native ttHbb fields without running HH4b setSvBVars."""
        for k in self.friends:
            if k.startswith("SvB") and not k.startswith("SvB_FeynNet"):
                if k in getattr(self, "_skip_svb_legacy", set()):
                    continue
                logging.debug(f"Loading ttHbb SvB friend tree for {k}")
                try:
                    result = self.friends[k].arrays(self.target)
                    if result is not None:
                        event[k] = result
                        set_ttHbb_SvB_vars(k, event)
                except Exception as e:
                    logging.warning(f"Failed loading SvB friend tree {k} in ttHbbProcessor: {e}")

    @staticmethod
    def _truth_pairing(diJet, quadJet):
        """Return the truth quadJet pairing per event: the pairing whose canH dijet (lead,
        slot 0) is the 2 truth-H canJets and whose canTT dijet (subl, slot 1) is the 2
        truth-t canJets. Events where canJet.truthParent is not exactly {H, H, t, t} get
        None. quadJet itself (incl. 'selected') is not modified, so quadJet_selected stays
        the algorithm's choice.

        Args:
            diJet: dijet array, shape [event][6 pairings][2 dijets], as built by
                _build_can_ttH_dijets (slot 0 = canH, slot 1 = canTT, unsorted).
                diJet.lead / diJet.subl are the two constituent jets of each dijet.
            quadJet: quadJet array, shape [event][6 pairings], as built by _build_can_ttH_quadjets.

        Returns:
            quadJet_truth: shape [event], option type (None for events with no truth pairing).
        """
        # A dijet is H-H (t-t) if both of its constituent jets are H (t); shape [event][6][2].
        dijet_is_HH = (diJet.lead.truthParent == "H") & (diJet.subl.truthParent == "H")
        dijet_is_tt = (diJet.lead.truthParent == "t") & (diJet.subl.truthParent == "t")

        # The 6 pairings are ordered, so exactly one has H-H in slot 0 and t-t in slot 1.
        pairing_is_truth = dijet_is_HH[:, :, 0] & dijet_is_tt[:, :, 1]
        event_has_truth_pairing = ak.any(pairing_is_truth, axis=1)

        quadJet_truth = quadJet[ak.argmax(pairing_is_truth, axis=1, keepdims=True)][:, 0]
        return ak.mask(quadJet_truth, event_has_truth_pairing)

    def build_candidates(self, selev, weights, list_weight_names, analysis_selections, processOutput, shift_name=None):
        """Build canH/canTT di-jet and quad-jet candidates for ttHbb (same algorithm for data
        and MC). On ttHbb MC also store quadJet_truth: the truth H-H (lead) / t-t (subl) pairing,
        for events where canJet.truthParent is exactly {H, H, t, t} (None otherwise).
        """
        selev = create_cand_jet_dijet_quadjet_ttHbb(
            selev,
            apply_FvT=self.apply_FvT,
            classifier_FvT=self.clf_FvT,
            run_SvB=self.run_SvB,
            run_systematics=self.run_systematics,
            classifier_SvB=self.clf_SvB,
            classifier_SvB_MA=self.clf_SvB_MA,
            classifier_SvB_FeynNet=self.classifier_SvB_FeynNet,
            processOutput=processOutput,
            isRun3=self.config["isRun3"],
            weights=weights,
            list_weight_names=list_weight_names,
            analysis_selections=analysis_selections,
            cand_cfg=self.cand_cfg,
            pairing=self.pairing,
            svb_binning=self.svb_binning,
            shift_name=shift_name,
            isMC=self.config["isMC"],
        )

        if self._is_ttHbb_MC() and self.pairing == "can_ttH":
            ### truth H-H/t-t pairing; quadJet_selected stays the algorithm's choice
            selev["quadJet_truth"] = self._truth_pairing(selev.diJet, selev.quadJet)

        return selev

    def fill_detailed_cutflows(self, selev):
        """Fill detailed cutflow histograms after ttHbb candidate building."""
        self.fill_cutflow_with_and_without_trig("passPreSel", selev)
        self.fill_cutflow_with_and_without_trig("passDiJetMass", selev[selev.passDiJetMass])
        self.fill_cutflow_with_and_without_trig("boosted_veto_passPreSel", selev[selev.notInBoostedSel])
        self._cutFlow.fill("boosted_veto_SR", selev[selev.notInBoostedSel & selev["quadJet_selected"].SR])

        selev['passSR'] = selev.passDiJetMass & selev["quadJet_selected"].SR
        self.fill_cutflow_with_and_without_trig("SR", selev[selev.passSR])

        selev['passSB'] = selev.passDiJetMass & selev["quadJet_selected"].SB
        self.fill_cutflow_with_and_without_trig("SB", selev[selev.passSB])

        self._cutFlow.fill("passVBFSel", selev[selev.passVBFSel])

        if self.run_SvB and "pass_ps_min" in selev.fields:
            self.fill_cutflow_with_and_without_trig("pass_ps_min", selev[selev.pass_ps_min])

        if self.run_SvB and "passSvB" in selev.fields:
            self.fill_cutflow_with_and_without_trig("passSvB", selev[selev.passSvB])
            self.fill_cutflow_with_and_without_trig("failSvB", selev[selev.failSvB])

        # TTbar_from_d3 cutflow entries (the FvT-derived ttbar the closure tables subtract), as in
        # HH4bBaseProcessor.fill_detailed_cutflows; without them those entries are left empty
        if self.plot_ttbar_with_weights:
            self._fill_ttbar_detailed_cutflows(selev)

        if self.plot_ttbar_with_MvD_weights:
            self._fill_ttbar_MvD_detailed_cutflows(selev)

    def build_selections(self, event, weights):
        """Build PackedSelection object with all cuts and add selJets.n > 6 categorization."""
        selections, allcuts = super().build_selections(event, weights)

        # Define jet multiplicity pass mask
        n_selJets = ak.num(event.selJets) if "selJets" in event.fields else ak.num(event.selJet)
        event["pass_nSelJets_gt6"] = n_selJets > 6
        event["fail_nSelJets_le6"] = n_selJets <= 6
        # exclusive jet-multiplicity slices, for hist_cuts (e.g. the two-stage closure per nSelJets)
        event["pass_nSelJets_eq4"] = n_selJets == 4
        event["pass_nSelJets_eq5"] = n_selJets == 5
        event["pass_nSelJets_gt5"] = n_selJets > 5
        event["all_selJets"] = np.full(len(event), True)
        event["passLeptonVeto"] = event.passLeptonVeto if "passLeptonVeto" in event.fields else np.full(len(event), True)

        selections.add("pass_nSelJets_gt6", event.pass_nSelJets_gt6)
        selections.add("fail_nSelJets_le6", event.fail_nSelJets_le6)
        selections.add("pass_nSelJets_eq4", event.pass_nSelJets_eq4)
        selections.add("pass_nSelJets_eq5", event.pass_nSelJets_eq5)
        selections.add("pass_nSelJets_gt5", event.pass_nSelJets_gt5)
        selections.add("all_selJets", event.all_selJets)
        if "passLeptonVeto" not in selections.names:
            selections.add("passLeptonVeto", event.passLeptonVeto)

        return selections, allcuts

    def histograms(self, event, selev, weights, analysis_selections, shift_name):
        """Fill nominal ttHbb histograms as well as pass selJets.n > 6 sub-category."""
        n_selJets = ak.num(selev.selJets) if "selJets" in selev.fields else ak.num(selev.selJet)
        selev["pass_nSelJets_gt6"] = n_selJets > 6
        selev["fail_nSelJets_le6"] = n_selJets <= 6
        selev["pass_nSelJets_eq4"] = n_selJets == 4
        selev["pass_nSelJets_eq5"] = n_selJets == 5
        selev["pass_nSelJets_gt5"] = n_selJets > 5
        selev["passLeptonVeto"] = selev.passLeptonVeto if "passLeptonVeto" in selev.fields else np.full(len(selev), True)


        if "passSR" not in selev.fields:
            selev["passSR"] = selev.passDiJetMass & selev["quadJet_selected"].SR
        if "passSB" not in selev.fields:
            selev["passSB"] = selev.passDiJetMass & selev["quadJet_selected"].SB

        selev["SR"] = selev.passSR
        selev["SB"] = selev.passSB
        selev["region"] = ak.zip({"SR": selev.passSR, "SB": selev.passSB})
        selev["tag"] = ak.zip({"threeTag": selev.threeTag, "fourTag": selev.fourTag})

        if self.classifier_FvT:
            apply_FvT = True
        else:
            apply_FvT = self.apply_FvT

        hist_dict = {}

        if not self.run_systematics:
            # 1. Fill default (all events) ttHbb histograms
            hist_nom = filling_ttHbb_histograms(
                selev,
                self.jcm_model,
                processName=self.processName,
                year=self.year,
                isMC=self.config["isMC"],
                histCuts=self.histCuts,
                apply_FvT=apply_FvT,
                run_SvB=self.run_SvB,
                top_reconstruction=self.top_reconstruction,
                isDataForMixed=self.config['isDataForMixed'],
                tag_list=self.tag_list,
                event_metadata=event.metadata,
                year_override=self.year_override,
                can_ttH=self.pairing == "can_ttH",
                classify_Z_decay=self.classify_Z_decay,
                truth_pairing_forced=self._is_ttHbb_MC() and self.pairing == "can_ttH",
                subsample_names=getattr(self, "subsample_names", None),
                fill_histograms=self.fill_histograms,
                run_dilep_ttbar_crosscheck=self.run_dilep_ttbar_crosscheck,
            )

            if not self.plot_ttbar_with_weights or self.processName != "data":
                if (
                    self._is_ttHbb_MC()
                    and "ttHbb_decay_mode" in event.fields
                    and shift_name is None
                ):
                    import hist as hist_pkg
                    w_all = event["weight"] if "weight" in event.fields else np.ones(len(event), dtype=np.float64)
                    proc_ax = hist_pkg.axis.StrCategory([self.processName], name="process", label="Process", growth=True)
                    year_ax = hist_pkg.axis.StrCategory([self.year], name="year", label="Year", growth=True)
                    mode_ax = hist_pkg.axis.Regular(
                        len(GROUPED_CATEGORIES), -0.5, len(GROUPED_CATEGORIES) - 0.5,
                        name="decay_mode", label="ttbar decay mode",
                    )
                    h_inc = hist_pkg.Hist(proc_ax, year_ax, mode_ax, storage=hist_pkg.storage.Weight())
                    h_inc.fill(
                        process=self.processName,
                        year=self.year,
                        decay_mode=np.asarray(ak.to_numpy(event["ttHbb_decay_mode"])),
                        weight=np.asarray(ak.to_numpy(w_all)),
                    )
                    hist_nom.setdefault("hists", {})["ttHbb_decay_mode_inclusive"] = h_inc
                return hist_nom

            hists = [hist_nom]

            hist_t4 = filling_ttHbb_histograms(
                selev,
                self.jcm_model,
                processName="TTbar4b_from_d3",
                year=self.year,
                isMC=self.config["isMC"],
                histCuts=self.histCuts,
                apply_FvT=apply_FvT,
                run_SvB=self.run_SvB,
                top_reconstruction=self.top_reconstruction,
                isDataForMixed=self.config['isDataForMixed'],
                tag_list=self.tag_list,
                event_metadata=event.metadata,
                weight_name="weight_d3_to_t4",
                year_override=self.year_override,
                can_ttH=self.pairing == "can_ttH",
                subsample_names=getattr(self, "subsample_names", None),
                fill_histograms=self.fill_histograms,
                run_dilep_ttbar_crosscheck=self.run_dilep_ttbar_crosscheck,
            )

            hist_t3 = filling_ttHbb_histograms(
                selev,
                self.jcm_model,
                processName="TTbar3b_from_d3",
                year=self.year,
                isMC=self.config["isMC"],
                histCuts=self.histCuts,
                apply_FvT=apply_FvT,
                run_SvB=self.run_SvB,
                top_reconstruction=self.top_reconstruction,
                isDataForMixed=self.config['isDataForMixed'],
                tag_list=self.tag_list,
                event_metadata=event.metadata,
                weight_name="weight_d3_to_t3",
                year_override=self.year_override,
                can_ttH=self.pairing == "can_ttH",
                subsample_names=getattr(self, "subsample_names", None),
                fill_histograms=self.fill_histograms,
                run_dilep_ttbar_crosscheck=self.run_dilep_ttbar_crosscheck,
            )

            hists.append(hist_t4)
            hists.append(hist_t3)

            if "weight_d3_to_d4" in selev.fields or getattr(self, "subsample_names", None):
                hist_d4 = filling_ttHbb_histograms(
                    selev,
                    self.jcm_model,
                    processName="Bkg4b_from_d3",
                    year=self.year,
                    isMC=self.config["isMC"],
                    histCuts=self.histCuts,
                    apply_FvT=apply_FvT,
                    run_SvB=self.run_SvB,
                    top_reconstruction=self.top_reconstruction,
                    isDataForMixed=self.config['isDataForMixed'],
                    tag_list=self.tag_list,
                    event_metadata=event.metadata,
                    weight_name="weight_d3_to_d4",
                    year_override=self.year_override,
                    can_ttH=self.pairing == "can_ttH",
                    subsample_names=getattr(self, "subsample_names", None),
                    fill_histograms=self.fill_histograms,
                    run_dilep_ttbar_crosscheck=self.run_dilep_ttbar_crosscheck,
                )
                hists.append(hist_d4)

            return processor.accumulate(hists)

        else:
            return filling_syst_histograms(
                selev,
                weights,
                analysis_selections,
                shift_name=shift_name,
                processName=self.processName,
                year=self.year,
                histCuts=self.histCuts,
            )

# Alias for standard runner entry point
analysis = ttHbbProcessor
