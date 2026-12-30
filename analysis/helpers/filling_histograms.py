import awkward as ak
import re
from coffea4bees.analysis.helpers.hist_templates import (
    FvTHists,
    MvDHists,
    QuadJetHistsSelected,
    QuadJetHistsMinDr,
    QuadJetHistsSRSingle,
    SvBHists,
    ttHbbSvBHists,
    FeynNetSvBHists,
    TopCandHists,
    WCandHists,
    TrigEmHists,
)
from coffea4bees.analysis.helpers.SvB_helpers import fvt_hist_skip
from coffea4bees.analysis.helpers.ttbar_decay import classify_z_decays
from src.hist_tools import Collection, Fill
from src.hist_tools.object import Elec, Jet, LorentzVector, Muon
import logging
from memory_profiler import profile

YEAR_OVERRIDE_MAP = {
    "201": "Run2",
    "202": "Run3",
}

def _apply_year_override(year: str) -> str:
    for prefix, era in YEAR_OVERRIDE_MAP.items():
        if year.startswith(prefix):
            return era
    return year

# @profile
def filling_nominal_histograms(
    selev,
    JCM,
    processName: str = None,
    year: str = 'UL18',
    isMC: bool = False,
    histCuts: list = [],
    apply_FvT: bool = False,
    apply_MvD: bool = False,
    apply_MvD_weight: bool = False,
    run_SvB: bool = False,
    run_SvB_FeynNet_comparison: bool = False,
    top_reconstruction: bool = False,
    isDataForMixed: bool = False,
    tag_list: list = ["threeTag", "fourTag"],
    run_dilep_ttbar_crosscheck: bool = False,
    event_metadata: dict = {},
    weight_name = "weight",
    year_override: bool = False,
    weight_noMvD_override: str = None,
    weight_noFvT_override: str = None,
    compute_hemi_mixing_diagnostics: bool = False,
    plot_extra_canjet_vars: bool = False,
    fill_histograms = True,
    subsample_names: list = None,
):
    """Fills baseline event/object histograms and HH4b classifiers.

    fill_histograms can be:
      - True / 'all': fills all histogram categories (kinematics, fvt, svb)
      - False / None / 'none': skips filling and returns empty dict
      - 'jcm': minimal jet-multiplicity histograms only (selJets/tagJets .n, plus lowpt equivalents) for Phase B noJCM fitting
      - 'kinematics': basic event and object kinematics, 1D quadjets, leptons, top cands
      - 'fvt': FvT and MvD classifier distributions
      - 'SvB': SvB discriminants + minimal checks (selJets.n, v4j.mass, v4j.pt)
      - Composed lists/strings: e.g. 'kinematics+FvT', ['kinematics', 'SvB']
    """
    categories = parse_fill_histograms(fill_histograms)
    if not categories:
        return {}

    if year_override:
        year = _apply_year_override(year)

    noMvD_weight = weight_noMvD_override or "weight_noMvD"
    noFvT_weight = weight_noFvT_override or "weight_noFvT"

    fill = Fill(process=processName, year=year, weight=weight_name)

    hist = Collection(
        process=[processName],
        year=[year],
        tag=tag_list,
        region=['SR', "SB"],
        **dict((s, ...) for s in histCuts)
    )

    skip_jet_list = ['energy', 'deepjet_c']
    skip_all_but_n = [
        "deepjet_b", "energy", "eta", "id_jet", "id_pileup", "mass", "phi", "pt", "pz", "deepjet_c",
    ]

    # 0. MINIMAL JCM CATEGORY (only jet-multiplicity histograms needed for JCM fitting)
    if "jcm" in categories and "kinematics" not in categories:
        fill += Jet.plot(("selJets", "Selected Jets"), "selJet", skip=skip_all_but_n)
        fill += Jet.plot(("tagJets", "Tag Jets"), "tagJet", skip=skip_all_but_n)
        fill += Jet.plot(("selJets_noJCM", "Selected Jets"), "selJet", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
        fill += Jet.plot(("tagJets_noJCM", "Tag Jets"), "tagJet", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
        if any('lowpt' in tag for tag in tag_list):
            fill += Jet.plot(("selJets_noJCM_lowpt", "Selected lowpt Jets"), "selJet_lowpt", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
            fill += Jet.plot(("tagJets_noJCM_lowpt", "Tag lowpt Jets"), "tagJet_lowpt", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
            fill += Jet.plot(("tagJets_loose_noJCM_lowpt", "Loose Tag lowpt Jets"), "tagJet_loose_lowpt", weight="weight_noJCM_noFvT", skip=skip_all_but_n)

    # 1. KINEMATICS CATEGORY
    if "kinematics" in categories:
        fill += hist.add("trigWeight", (40, 0, 2, ("trigWeight", 'Trigger weight')), weight='no_weight')
        fill += hist.add("total_weight", (110, -10, 100, ("event_weight", "Total weight")), weight='no_weight', event_weight="weight")
        fill += hist.add("nPVs", (101, -0.5, 100.5, ("PV.npvs", "Number of Primary Vertices")))
        fill += hist.add("nPVsGood", (101, -0.5, 100.5, ("PV.npvsGood", "Number of Good Primary Vertices")))
        fill += hist.add("hT", (50, 0, 1500, ("hT", "h_{T} [GeV]")))
        fill += hist.add("hT_selected", (50, 0, 1500, ("hT_selected", "h_{T} [GeV]")))

        fill += TrigEmHists(("trigEm", "Trigger Emulation"), "trigEm")

        # Jets
        fill += Jet.plot(("selJets", "Selected Jets"), "selJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("selJetsRun2", "Selected Jets (Run 2 criteria)"), "selJetRun2", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("tagJets", "Tag Jets"), "tagJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("tagJetsRun2", "Tag Jets (Run 2 criteria)"), "tagJetRun2", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        canJet_plot = Jet.plot_extra if plot_extra_canjet_vars else Jet.plot
        fill += canJet_plot(("canJets", "Higgs Candidate Jets"), "canJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("othJets", "Other Jets"), "notCanJet_coffea", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        if "othJets_ISR" in selev.fields:     # processor_HH4b(isr_fsr_jets=True), helpers/isr_fsr_jets.py
            fill += Jet.plot(("othJets_ISR", "Other Jets, ISR-like"), "othJets_ISR", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
            fill += Jet.plot(("othJets_FSR", "Other Jets, FSR-like"), "othJets_FSR", skip=skip_jet_list, bins={"mass": (50, 0, 100)})

        # Make quad jet hists
        fill += LorentzVector.plot_pair(("v4j", R"$HH_{4b}$"), "v4j", skip=["n", "dr", "dphi", "st"], bins={"mass": (120, 0, 1200)})
        fill += QuadJetHistsSelected(("quadJet_selected", "Selected Quad Jet"), "quadJet_selected")
        fill += QuadJetHistsMinDr(("quadJet_min_dr", "Min dR Quad Jet"), "quadJet_min_dr")

        fill += hist.add("m4j", (120, 0, 1200, ("m4j", "m4j [GeV]")))
        fill += hist.add("m4j_hh", (120, 0, 1200, ("m4j_HHSR", "m4j HHSR [GeV]")))
        fill += hist.add("m4j_zh", (120, 0, 1200, ("m4j_ZHSR", "m4j ZHSR [GeV]")))
        fill += hist.add("m4j_zz", (120, 0, 1200, ("m4j_ZZSR", "m4j ZZSR [GeV]")))

        fill += hist.add("vbf_mjj", (100, 0, 2000, ("vbfJets_mjj", "VBF DiJet Mass [GeV]")))
        fill += hist.add("vbf_deta", (50, 0, 10, ("vbfJets_deta", "VBF DiJet #Delta#eta")))

        fill += QuadJetHistsSRSingle(("dijet_HHSR", "DiJet Mass HHSR"), "dijet_HHSR")
        fill += QuadJetHistsSRSingle(("dijet_ZHSR", "DiJet Mass ZHSR"), "dijet_ZHSR")
        fill += QuadJetHistsSRSingle(("dijet_ZZSR", "DiJet Mass ZZSR"), "dijet_ZZSR")

        fill += Jet.plot(("selJets_noJCM", "Selected Jets"), "selJet", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
        fill += Jet.plot(("tagJets_noJCM", "Tag Jets"), "tagJet", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
        fill += Jet.plot(("tagJets_loose_noJCM", "Loose Tag Jets"), "tagJet_loose", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
        if JCM:
            fill += hist.add("nPSJets", (20, -0.5, 19.5, ("nJet_pseudotagged", "nPseudoTag Jets")))
            fill += hist.add("nPSplusTagJets", (20, -0.5, 19.5, ("nJet_ps_and_tag", "nPseudoTag + nTag Jets")))

        for iJ in range(4):
            fill += Jet.plot((f"canJet{iJ}", f"Higgs Candidate Jets {iJ}"), f"canJet{iJ}", skip=["n", "deepjet_c"], bins={"mass": (50, 0, 100)})

        # Leptons
        skip_muons = ["charge"] + Muon.skip_detailed_plots
        if not isMC:
            skip_muons += ["genPartFlav"]
        fill += Muon.plot(("selMuons", "Selected Muons"), "selMuon", skip=skip_muons)

        if "Elec" in selev.fields:
            skip_elecs = ["charge"] + Elec.skip_detailed_plots
            if not isMC:
                skip_elecs += ["genPartFlav"]
            fill += Elec.plot(("selElecs", "Selected Elecs"), "selElec", skip=skip_elecs)

        # Top Candidates
        if top_reconstruction in ["slow", "fast"]:
            fill += TopCandHists(("top_cand", "Top Candidate"), "top_cand")
            fill += hist.add("xW", (100, -12, 12, ("xW", "xW")))
            fill += hist.add("xbW", (100, -15, 15, ("xbW", "xbW")))

        if isDataForMixed and "FvT_names" in event_metadata:
            for _FvT_name in event_metadata["FvT_names"]:
                fill += hist.add(f"m4j_{_FvT_name}", (120, 0, 1200, ("m4j", "m4j [GeV]")), weight=f"weight_{_FvT_name}")
                fill += hist.add(f"m4j_hh_{_FvT_name}", (120, 0, 1200, ("m4j_HHSR", "m4j HHSR [GeV]")), weight=f"weight_{_FvT_name}")
                fill += hist.add(f"m4j_zh_{_FvT_name}", (120, 0, 1200, ("m4j_ZHSR", "m4j ZHSR [GeV]")), weight=f"weight_{_FvT_name}")
                fill += hist.add(f"m4j_zz_{_FvT_name}", (120, 0, 1200, ("m4j_ZZSR", "m4j ZZSR [GeV]")), weight=f"weight_{_FvT_name}")

        # MC Truth
        if "truth_v4b" in selev.fields:
            fill += LorentzVector.plot_pair(("truth_v4b", R"$HH_{4b}$"), "truth_v4b", skip=["n", "dr", "dphi", "st"], bins={"mass": (120, 0, 1200)})

        # low pt
        if any('lowpt' in tag for tag in tag_list):
            fill += hist.add('lowpt_categories', (21, -0.5, 20.5, ('lowpt_categories', 'lowpt_categories')))
            fill += Jet.plot(("allselJets", "All Selected Jets"), "allSelJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
            fill += Jet.plot(("alltagJets", "All Tag Jets"), "allTagJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
            fill += Jet.plot(("selJets_lowpt", "Selected lowpt Jets"), "selJet_lowpt", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
            fill += Jet.plot(("tagJets_lowpt", "Selected lowpt tagged Jets"), "tagJet_lowpt", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
            fill += Jet.plot(("selJets_noJCM_lowpt", "Selected lowpt Jets"), "selJet_lowpt", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
            fill += Jet.plot(("tagJets_noJCM_lowpt", "Tag lowpt Jets"), "tagJet_lowpt", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
            fill += Jet.plot(("tagJets_loose_noJCM_lowpt", "Loose Tag lowpt Jets"), "tagJet_loose_lowpt", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
            if "matched_lowpt_jet_rank" in selev.fields:
                fill += hist.add('matched_lowpt_jet_rank', (6, -1.5, 4.5, ('matched_lowpt_jet_rank', 'Matched lowpt jet rank (-1: no match, 0: lead, 1: sublead...)')))

    # 2. FvT AND MvD CLASSIFIER CATEGORY
    if "fvt" in categories:
        if apply_FvT and ("FvT" in selev.fields):
            FvT_skip = fvt_hist_skip(selev.FvT)

            fill += FvTHists(("FvT", "FvT Classifier"), "FvT", skip=FvT_skip)
            #fill += FvTHists(("FvT_noFvT_noJCM", "FvT Classifier (NoJCM, NO FVT"), "FvT", weight="weight_noJCM_noFvT", skip=FvT_skip)
            fill += hist.add("quadJet_selected.FvT_score", (100, 0, 1, ("quadJet_selected.FvT_q_score", "Selected Quad Jet Diboson FvT q score")))
            fill += hist.add("quadJet_min_dr.FvT_score", (100, 0, 1, ("quadJet_min_dr.FvT_q_score", "Min dR Quad Jet Diboson FvT q score")))

            if JCM:
                fill += hist.add("FvT_noFvT", (100, 0, 5, ("FvT.FvT", "FvT reweight")), weight=noFvT_weight)

        if apply_MvD and ("MvD" in selev.fields):
            if apply_MvD_weight:
                fill += MvDHists(("MvD", "MvD Classifier"), "MvD")
                #fill += hist.add("quadJet_selected.MvD_score", (100, 0, 1, ("quadJet_selected.MvD_q_score", "Selected Quad Jet Diboson MvD q score")))
                #fill += hist.add("quadJet_min_dr.MvD_score", (100, 0, 1, ("quadJet_min_dr.MvD_q_score", "Min dR Quad Jet Diboson MvD q score")))

                if JCM:
                    fill += hist.add("MvD_noMvD", (100, 0, 5, ("MvD.MvD", "MvD reweight")), weight=noMvD_weight)
            fill += Jet.plot(("selJets_noMvD", "Selected Jets"), "selJet", weight=noMvD_weight, skip=skip_all_but_n)

    # 3. SvB CLASSIFIER CATEGORY
    if "svb" in categories:
        if run_SvB:
            has_SvB = "SvB" in selev.fields
            has_SvB_MA = "SvB_MA" in selev.fields
            # Auto-discover every SvB-like record on selev (SvB, SvB_MA, and any
            # extra SvB_* friend trees configured in the `friends:` list). load_SvB
            # attaches each friend whose key starts with "SvB" (FeynNet excluded)
            # and runs setSvBVars, so the friend's config key becomes the histogram
            # name here. Add a friend -> get its histograms, no second config list.
            svb_fields = [
                f for f in selev.fields
                if f.startswith("SvB") and not f.startswith("SvB_FeynNet")
            ]
            for name in svb_fields:
                # Full (fine-binned) hists only for the nominal SvB/SvB_MA (the
                # final-fit discriminant). The extra SvB_mixedMvD study classifiers
                # get the coarse hists only — drop the 5 240-bin _fine hists (large
                # storage, not needed for classifier comparison).
                fine_skip = [] if name in ("SvB", "SvB_MA") else [
                    "ps_zz_fine", "ps_zh_fine", "ps_hh_fine", "phh_hh_fine", "phh_fine"]
                fill += SvBHists((name, f"{name} Classifier"), name, skip=fine_skip)
            if has_SvB_MA:
                #fill += SvBHists(("SvB_noFvT", "SvB Classifier"), "SvB", weight="weight_noFvT")
                fill += SvBHists(("SvB_MA_noFvT", "SvB MA Classifier"), "SvB_MA", weight=noFvT_weight)
                #fill += SvBHists(("SvB_MA_noFvT_noJCM", "SvB MA Classifier"), "SvB_MA", weight="weight_noJCM_noFvT")
            if "SvB_FeynNet" in selev.fields:
                fill += FeynNetSvBHists(("SvB_FeynNet", "FeynNet SvB Classifier"), "SvB_FeynNet")
            if has_SvB:
                fill += hist.add("quadJet_selected.SvB_q_score", (100, 0, 1, ("quadJet_selected.SvB_q_score", "Selected Quad Jet Diboson SvB q score")))
            if has_SvB_MA:
                fill += hist.add("quadJet_min_dr.SvB_MA_q_score", (100, 0, 1, ("quadJet_min_dr.SvB_MA_q_score", "Min dR Quad Jet Diboson SvB MA q score")))
            if isDataForMixed and "FvT_names" in event_metadata:
                for _FvT_name in event_metadata["FvT_names"]:
                    if has_SvB:
                        fill += SvBHists((f"SvB_{_FvT_name}", "SvB Classifier"), "SvB", weight=f"weight_{_FvT_name}")
                    if has_SvB_MA:
                        fill += SvBHists((f"SvB_MA_{_FvT_name}", "SvB MA Classifier"), "SvB_MA", weight=f"weight_{_FvT_name}")

            # ── SvB_MA vs SvB_FeynNet comparison study ────────────────────────────
            # Gated, off by default. Adds 2D correlations and 3D
            # (feature × ps_hh × p_ggHH_vs_bkg) histograms used by
            # coffea4bees/plots/SvB_FeynNet_comparison.py.
            if run_SvB_FeynNet_comparison and has_SvB_MA and "SvB_FeynNet" in selev.fields:
                # Derived FeynNet "total signal" probability: p_signal = 1 - p_bkg.
                # Used to compare against SvB_MA.ps (sum across channels).
                if "p_signal" not in selev.SvB_FeynNet.fields:
                    selev["SvB_FeynNet", "p_signal"] = 1.0 - selev.SvB_FeynNet.p_bkg

                # 2D correlations per channel (50×50 — fine enough to project at any cut)
                fill += hist.add("SvB_vs_FeynNet.ps_hh_vs_p_ggHH",
                                 (50, 0, 1, ("SvB_MA.ps_hh",             "SvB_MA P(HH)")),
                                 (50, 0, 1, ("SvB_FeynNet.p_ggHH_vs_bkg", "FeynNet P(ggHH vs bkg)")))
                fill += hist.add("SvB_vs_FeynNet.ps_zh_vs_p_ZH",
                                 (50, 0, 1, ("SvB_MA.ps_zh",             "SvB_MA P(ZH)")),
                                 (50, 0, 1, ("SvB_FeynNet.p_ZH_vs_bkg",   "FeynNet P(ZH vs bkg)")))
                fill += hist.add("SvB_vs_FeynNet.ps_zz_vs_p_ZZ",
                                 (50, 0, 1, ("SvB_MA.ps_zz",             "SvB_MA P(ZZ)")),
                                 (50, 0, 1, ("SvB_FeynNet.p_ZZ_vs_bkg",   "FeynNet P(ZZ vs bkg)")))

                # Total-signal comparisons — SvB_MA.ps is the unconditional sum-of-signal
                # probability (HH+ZH+ZZ together), which doesn't suffer from the
                # channel-attribution effect that ps_hh has.
                fill += hist.add("SvB_vs_FeynNet.ps_vs_p_ggHH",
                                 (50, 0, 1, ("SvB_MA.ps",                "SvB_MA P(any signal)")),
                                 (50, 0, 1, ("SvB_FeynNet.p_ggHH_vs_bkg", "FeynNet P(ggHH vs bkg)")))
                fill += hist.add("SvB_vs_FeynNet.ps_vs_p_signal",
                                 (50, 0, 1, ("SvB_MA.ps",                "SvB_MA P(any signal)")),
                                 (50, 0, 1, ("SvB_FeynNet.p_signal",     "FeynNet P(any signal) = 1-p_bkg")))

                # 3D feature × ps_hh × p_ggHH_vs_bkg for disagreement studies.
                # Coarse 20×20 classifier binning to keep storage in check
                # (60×20×20 ≈ 24k bins per feature; ~10MB per feature across
                # processes/years/tags/regions).
                cls_axes = (
                    (20, 0, 1, ("SvB_MA.ps_hh",             "SvB_MA P(HH)")),
                    (20, 0, 1, ("SvB_FeynNet.p_ggHH_vs_bkg", "FeynNet P(ggHH vs bkg)")),
                )
                # Derive forward-jet kinematics on the fly (FeynNet uses these,
                # SvB_MA does not — the prime suspect for the disagreement).
                if "n_fwd_jets" not in selev.fields:
                    fwd_jets = selev.Jet[selev.Jet.fwd_feynnet]
                    selev["n_fwd_jets"]   = ak.num(fwd_jets, axis=1)
                    selev["lead_fwd_pt"]  = ak.fill_none(ak.firsts(fwd_jets.pt,  axis=1), 0.0)
                    selev["lead_fwd_eta"] = ak.fill_none(ak.firsts(fwd_jets.eta, axis=1), 0.0)
                # Leading selected jet (could be a non-tagged jet harder than canJet0)
                if "lead_selJet_pt" not in selev.fields:
                    selev["lead_selJet_pt"]  = ak.fill_none(ak.firsts(selev.selJet.pt,  axis=1), 0.0)
                    selev["lead_selJet_eta"] = ak.fill_none(ak.firsts(selev.selJet.eta, axis=1), 0.0)
                # n_othJet — non-candidate jet count per event
                if "n_othJet" not in selev.fields:
                    selev["n_othJet"] = ak.num(selev.notCanJet_coffea, axis=1)

                event_features = [
                    (60, 0, 1500,  ("m4j",              "m4j [GeV]")),
                    (10, -0.5, 9.5, ("nJet_selected",   "n selected jets")),
                    (15, -0.5, 14.5, ("nJet_tagged",    "n b-tagged jets")),
                    (15, -0.5, 14.5, ("n_othJet",       "n non-candidate jets")),
                    (50,    0, 1500, ("hT_selected",    "h_T (selected) [GeV]")),
                    (50,    0,  500, ("v4j.pt",         "v4j pT [GeV]")),
                    (50, 50, 250,  ("leadStM_selected", "lead Higgs M [GeV]")),
                    (50, 50, 250,  ("sublStM_selected", "subl Higgs M [GeV]")),
                    (50, -12, 12,  ("xW",               "xW")),
                    (50, -15, 15,  ("xbW",              "xbW")),
                    (10, -0.5, 9.5, ("n_fwd_jets",      "n forward jets (FeynNet input)")),
                    (50,    0,  500, ("lead_fwd_pt",    "leading fwd-jet pT [GeV]")),
                    (50, -5.0, 5.0,  ("lead_fwd_eta",   "leading fwd-jet eta")),
                    (50,    0, 1000, ("lead_selJet_pt", "leading selJet pT [GeV]")),
                    (50, -5.0, 5.0,  ("lead_selJet_eta", "leading selJet eta")),
                ]
                # canJet kinematics (4 candidate jets × pt/eta/mass)
                canjet_features = []
                for iJ in range(4):
                    canjet_features += [
                        (50,    0, 500, (f"canJet{iJ}.pt",   f"canJet{iJ} pT [GeV]")),
                        (50, -3.0, 3.0, (f"canJet{iJ}.eta",  f"canJet{iJ} eta")),
                        (50,    0, 100, (f"canJet{iJ}.mass", f"canJet{iJ} mass [GeV]")),
                    ]
                # Per-jet kinematics for selJets and othJet (notCanJet_coffea):
                # event-level classifier scores broadcast across jets per event.
                per_jet_features = [
                    (50,    0,  500, ("selJet.pt",            "selJet pT [GeV]")),
                    (50,    0,  100, ("selJet.mass",          "selJet mass [GeV]")),
                    (50,    0,  500, ("notCanJet_coffea.pt",   "othJet pT [GeV]")),
                    (50,    0,  100, ("notCanJet_coffea.mass", "othJet mass [GeV]")),
                ]
                for feat in event_features + canjet_features + per_jet_features:
                    feat_name = feat[3][0].replace(".", "_")
                    fill += hist.add(f"SvB_vs_FeynNet.{feat_name}_vs_2cls", feat, *cls_axes)

                # FvT-weighted variants for the mixed-data background path
                if isDataForMixed and "FvT_names" in event_metadata:
                    for _FvT_name in event_metadata["FvT_names"]:
                        fill += hist.add(f"SvB_vs_FeynNet.ps_hh_vs_p_ggHH_{_FvT_name}",
                                         (50, 0, 1, ("SvB_MA.ps_hh",             "SvB_MA P(HH)")),
                                         (50, 0, 1, ("SvB_FeynNet.p_ggHH_vs_bkg", "FeynNet P(ggHH vs bkg)")),
                                         weight=f"weight_{_FvT_name}")

        # Minimal control checks when kinematics category is not already filled
        if "kinematics" not in categories:
            fill += Jet.plot(("selJets", "Selected Jets"), "selJet", skip=skip_all_but_n)
            fill += hist.add("v4j.mass", (120, 0, 1200, ("v4j.mass", "m_{4j} [GeV]")))
            fill += hist.add("v4j.pt", (100, 0, 1000, ("v4j.pt", "p_{T}^{4j} [GeV]")))

    # Hemisphere-mixing closure diagnostics: 2D joint distributions of
    # (+hemi, -hemi) per-hemi 4-vector-sum kinematics, for three jet
    # collections (can / sel / other = notCanJet). From these joint
    # histograms we recover, offline, the per-sample marginals, moments,
    # covariance, and correlation. Mechanism: see
    # ~/ClaudeBrain/physics/hemisphere-mixing-toy/README.md.
    if "kinematics" in categories and compute_hemi_mixing_diagnostics:
        # 'all' is event.Jet (what the matching pins);
        # 'can' is canJet (4 HH cand jets, observable);
        # 'other' is notCanJet (selJet minus canJet, slack carrier).
        for coll, coll_label in (('can',   'cand'),
                                 ('all',   'all'),
                                 ('other', 'other')):
            fill += hist.add(
                f"hemi_{coll}_eta_2d",
                (50, -5, 5,
                 (f"hemi_{coll}_pos_eta",
                  rf"$\eta$ {coll_label}-jet sum, + hemi")),
                (50, -5, 5,
                 (f"hemi_{coll}_neg_eta",
                  rf"$\eta$ {coll_label}-jet sum, $-$ hemi")),
            )
            fill += hist.add(
                f"hemi_{coll}_pz_2d",
                (40, -800, 800,
                 (f"hemi_{coll}_pos_pz",
                  rf"$p_z$ {coll_label}-jet sum, + hemi [GeV]")),
                (40, -800, 800,
                 (f"hemi_{coll}_neg_pz",
                  rf"$p_z$ {coll_label}-jet sum, $-$ hemi [GeV]")),
            )
            fill += hist.add(
                f"hemi_{coll}_mass_2d",
                (30, 0, 500,
                 (f"hemi_{coll}_pos_mass",
                  rf"$m$ {coll_label}-jet sum, + hemi [GeV]")),
                (30, 0, 500,
                 (f"hemi_{coll}_neg_mass",
                  rf"$m$ {coll_label}-jet sum, $-$ hemi [GeV]")),
            )
            fill += hist.add(
                f"hemi_{coll}_pt_2d",
                (40, 0, 500,
                 (f"hemi_{coll}_pos_pt",
                  rf"$p_T$ {coll_label}-jet sum, + hemi [GeV]")),
                (40, 0, 500,
                 (f"hemi_{coll}_neg_pt",
                  rf"$p_T$ {coll_label}-jet sum, $-$ hemi [GeV]")),
            )

    # Pre-region (inclusive) hemi-mixing diagnostics: same 12 2D histograms,
    # but on a Collection without the region axis -- so every event passing
    # the analysis selection contributes, regardless of SR/SB membership.
    # The SR/SB-cut joint correlations can be biased by the region cuts on
    # HH-like quantities; the inclusive set is the clean measurement of what
    # the mixing algorithm itself does.
    hist_inclusive = None
    fill_inclusive = None
    if "kinematics" in categories and compute_hemi_mixing_diagnostics:
        hist_inclusive = Collection(
            process=[processName],
            year=[year],
            tag=tag_list,
            **dict((s, ...) for s in histCuts),
        )
        fill_inclusive = Fill(process=processName, year=year, weight=weight_name)
        for coll, coll_label in (('can',   'cand'),
                                 ('all',   'all'),
                                 ('other', 'other')):
            fill_inclusive += hist_inclusive.add(
                f"hemi_{coll}_eta_2d_inclusive",
                (50, -5, 5,
                 (f"hemi_{coll}_pos_eta",
                  rf"$\eta$ {coll_label}-jet sum, + hemi (inclusive)")),
                (50, -5, 5,
                 (f"hemi_{coll}_neg_eta",
                  rf"$\eta$ {coll_label}-jet sum, $-$ hemi (inclusive)")),
            )
            fill_inclusive += hist_inclusive.add(
                f"hemi_{coll}_pz_2d_inclusive",
                (40, -800, 800,
                 (f"hemi_{coll}_pos_pz",
                  rf"$p_z$ {coll_label}-jet sum, + hemi (inclusive) [GeV]")),
                (40, -800, 800,
                 (f"hemi_{coll}_neg_pz",
                  rf"$p_z$ {coll_label}-jet sum, $-$ hemi (inclusive) [GeV]")),
            )
            fill_inclusive += hist_inclusive.add(
                f"hemi_{coll}_mass_2d_inclusive",
                (30, 0, 500,
                 (f"hemi_{coll}_pos_mass",
                  rf"$m$ {coll_label}-jet sum, + hemi (inclusive) [GeV]")),
                (30, 0, 500,
                 (f"hemi_{coll}_neg_mass",
                  rf"$m$ {coll_label}-jet sum, $-$ hemi (inclusive) [GeV]")),
            )
            fill_inclusive += hist_inclusive.add(
                f"hemi_{coll}_pt_2d_inclusive",
                (40, 0, 500,
                 (f"hemi_{coll}_pos_pt",
                  rf"$p_T$ {coll_label}-jet sum, + hemi (inclusive) [GeV]")),
                (40, 0, 500,
                 (f"hemi_{coll}_neg_pt",
                  rf"$p_T$ {coll_label}-jet sum, $-$ hemi (inclusive) [GeV]")),
            )

    # 5. PER-SUBSAMPLE BACKGROUND MODELS (bkg_syst F_1: 3b data x JCM_v x FvT_v in one pass). The
    # weights weight_<v>, weight_d3_to_t{4,3}_<v> come from event_weights (subsample_jcms); the closure
    # (convert_closure_coffea_to_root.py) reads <SvB>_<v>.<ps> per subsample. SvB_MA keeps the 240-bin
    # ps_*_fine (the HH4b fit variable, ps_hh_fine); SvB gets the coarse hists only.
    if subsample_names and run_SvB and "svb" in categories:
        sub_weight = {"weight_d3_to_t4": "weight_d3_to_t4_{}", "weight_d3_to_t3": "weight_d3_to_t3_{}",
                      "weight_d3_to_d4": "weight_d3_to_d4_{}",
                      "weight_mix4_to_t4_MvD": "weight_mix4_to_t4_MvD_{}"}.get(weight_name, "weight_{}")
        phh_fine = ["phh_hh_fine", "phh_fine"]
        sub_skip = {"SvB_MA": phh_fine, "SvB": ["ps_zz_fine", "ps_zh_fine", "ps_hh_fine"] + phh_fine}
        for v_name in subsample_names:
            w_var = sub_weight.format(v_name)
            if w_var not in selev.fields:
                continue
            for name, skip in sub_skip.items():
                if name in selev.fields:
                    fill += SvBHists((f"{name}_{v_name}", f"{name} {v_name} Classifier"), name, weight=w_var, skip=skip)

    # fill histograms
    fill(selev, hist)
    if fill_inclusive is not None:
        fill_inclusive(selev, hist_inclusive)

    if "kinematics" in categories and run_dilep_ttbar_crosscheck:
        result = hist.to_dict(nonempty=True) | _fill_dilep_ttbar_histograms(
            selev, processName, year, tag_list, skip_jet_list
        )
    else:
        result = hist.to_dict(nonempty=True)

    # Merge inclusive (no-region) hemi-mixing diagnostic histograms in-place.
    if hist_inclusive is not None:
        inc = hist_inclusive.to_dict(nonempty=True)
        result['hists'].update(inc['hists'])
    return result


def filling_syst_histograms(selev, weights, analysis_selections,
                            shift_name: str = 'nominal',
                            processName: str = None,
                            year: str = 'UL18',
                            histCuts: list = [],
                            year_override: bool = False,
                            ):

    shift_name = "nominal" if not shift_name else shift_name
    if year_override:
        year = _apply_year_override(year)
    hist_SvB = Collection( process=[processName],
                            year=[year],
                            variation=[shift_name],
                            tag=["threeTag", "fourTag"],
                            region=['SR', "SB"],
                            **dict((s, ...) for s in histCuts),
                            )

    fill_SvB = Fill( process=processName, year=year)
    # Auto-discover every SvB-like record on selev (SvB, SvB_MA, and any extra
    # SvB_* friend trees configured in the `friends:` list). load_SvB attaches
    # each friend whose key starts with "SvB" (FeynNet excluded) and runs
    # setSvBVars, so the friend's config key becomes the histogram name here.
    svb_fields = [
        f for f in selev.fields
        if f.startswith("SvB") and not f.startswith("SvB_FeynNet")
    ]
    for name in svb_fields:
        if "ps_ttHbb" in selev[name].fields:
            fill_SvB += ttHbbSvBHists((name, f"{name} Classifier"), name)
        else:
            # Coarse-only for the extra SvB_mixedMvD study classifiers (drop the 5
            _skip = ["ps", "ptt"] if name in ("SvB", "SvB_MA") else [
                "ps", "ptt", "ps_zz_fine", "ps_zh_fine", "ps_hh_fine", "phh_hh_fine", "phh_fine"
            ]
            fill_SvB += SvBHists((name, f"{name} Classifier"), name, skip=_skip)

    fill_SvB(selev, hist_SvB, variation=shift_name, weight="weight")

    if "nominal" in shift_name:
        logging.info(f"Weight variations {weights.variations}")

        for ivar in list(weights.variations):
            selev[f"weight_{ivar}"] = weights.weight(modifier=ivar)[ analysis_selections ]
            logging.debug(f"{ivar} {selev['weight']}")
            fill_SvB(selev, hist_SvB, variation=ivar, weight=f"weight_{ivar}")

    return hist_SvB.to_dict(nonempty=True)


def parse_fill_histograms(fill_histograms) -> set[str]:
    """
    Parses fill_histograms into a set of enabled categories:
    {'kinematics', 'pairing', 'fvt', 'svb'}

    Accepted inputs:
      - True / "all": all categories enabled
      - False / None / "" / "none": empty set (fill nothing)
      - "kinematics": event and object kinematics, 1D quadjets
      - "pairing": heavy 2D planes, ranking categories, quadJet_all (all 6 pairings)
      - "kinematics+FvT" / "fvt": kinematics + FvT classifier
      - "SvB" / "stat_only": SvB discriminants + minimal checks (selJets.n, v4j.mass, v4j.pt)
      - Composed lists/strings: e.g. ["kinematics", "SvB"], "kinematics+pairing", etc.
    """
    if fill_histograms is True or fill_histograms == "all":
        return {"kinematics", "pairing", "fvt", "svb"}
    if not fill_histograms or fill_histograms == "none":
        return set()

    if isinstance(fill_histograms, str):
        tokens = {t.strip().lower() for t in fill_histograms.replace("+", ",").split(",") if t.strip()}
    elif isinstance(fill_histograms, (list, tuple, set)):
        tokens = {str(t).strip().lower() for t in fill_histograms if str(t).strip()}
    else:
        return {"kinematics", "pairing", "fvt", "svb"} if fill_histograms else set()

    if "all" in tokens:
        return {"kinematics", "pairing", "fvt", "svb"}

    categories = set()
    if "kinematics" in tokens or "kin" in tokens or "kinematics_minimal" in tokens:
        categories.add("kinematics")
    if "jcm" in tokens:
        categories.add("jcm")
    if "pairing" in tokens or "quadjet_all" in tokens or "quadjets_all" in tokens:
        categories.add("pairing")
    if "fvt" in tokens:
        categories.add("fvt")
    if "svb" in tokens or "stat_only" in tokens:
        categories.add("svb")

    return categories


def _fill_dilep_ttbar_histograms(
    selev,
    processName: str,
    year: str,
    tag_list: list,
    skip_jet_list: list,
) -> dict:
    """Fill dilepton ttbar control region histograms (`hists_ttbar`) with weight_noJCM_noFvT."""
    fill_ttbar = Fill(process=processName, year=year, weight="weight_noJCM_noFvT")
    hist_ttbar = Collection(
        process=[processName],
        year=[year],
        tag=tag_list,
        **dict((s, ...) for s in ['passMuMu', 'passElMu'])
    )

    fill_ttbar += TrigEmHists(("trigEm_ll", "Trigger Emulation"), "trigEm")
    fill_ttbar += Jet.plot(("selJets_ll", "Selected Jets"), "selJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
    fill_ttbar += Jet.plot(("tagJets_ll", "Tag Jets dilep ttbar"), "tagJet", skip=skip_jet_list)

    skip_muons = ["charge"] + Muon.skip_detailed_plots
    fill_ttbar += Muon.plot(("selMuons_ll", "Selected Muons"), "selMuon", skip=skip_muons)

    skip_elecs = ["charge"] + Elec.skip_detailed_plots
    fill_ttbar += Elec.plot(("selElecs_ll", "Selected Elecs"), "selElec", skip=skip_elecs)

    fill_ttbar += LorentzVector.plot(('MET_ll', R'MeT'), 'MET', skip=['n', 'eta', 'mass', 'pz', 'energy'], bins={"pt": (60, 0, 300)})
    fill_ttbar += hist_ttbar.add('mll_ll', (100, 0, 300, ('mll', 'mll [GeV]')))

    fill_ttbar(selev, hist_ttbar)
    ttbar_dict = hist_ttbar.to_dict(nonempty=True)
    return {"hists_ttbar": ttbar_dict["hists"], "categories_ttbar": ttbar_dict["categories"]}


def filling_ttHbb_histograms(
    selev,
    JCM,
    processName: str = None,
    year: str = 'UL18',
    isMC: bool = False,
    histCuts: list = [],
    apply_FvT: bool = False,
    run_SvB: bool = True,
    top_reconstruction: bool = False,
    isDataForMixed: bool = False,
    tag_list: list = ["threeTag", "fourTag"],
    event_metadata: dict = {},
    weight_name = "weight",
    year_override: bool = False,
    classify_Z_decay: bool = False,
    truth_pairing_forced: bool = False,
    can_ttH: bool = False,
    subsample_names: list = None,
    fill_histograms = True,
    run_dilep_ttbar_crosscheck: bool = False,
):
    """Fills baseline event/object histograms and ttHbb-specific discriminants.
    Skips all HH4b mass window plots (xHH, dijet_HHSR, m4j_hh).

    """
    categories = parse_fill_histograms(fill_histograms)
    if not categories:
        return {}

    if year_override:
        year = _apply_year_override(year)

    fill = Fill(process=processName, year=year, weight=weight_name)

    hist = Collection(
        process=[processName],
        year=[year],
        tag=tag_list,
        region=['SR', "SB"],
        **dict((s, ...) for s in histCuts)
    )

    skip_jet_list = ['energy', 'deepjet_c']
    skip_all_but_n = [
        "deepjet_b", "energy", "eta", "id_jet", "id_pileup", "mass", "phi", "pt", "pz", "deepjet_c",
    ]

    # Dijet histogram names and axis labels: canH/canTT for the can_ttH pairing (lead = canH, subl = canTT),
    # lead/subl otherwise. The filled fields are always quadJet.lead/subl.
    n1, n2 = ("canH", "canTT") if can_ttH else ("lead", "subl")
    L1, L2 = ("canH", "canTT") if can_ttH else ("Lead", "Subl")

    # 0. MINIMAL JCM CATEGORY (only jet-multiplicity histograms needed for JCM fitting)
    if "jcm" in categories and "kinematics" not in categories:
        fill += Jet.plot(("selJets", "Selected Jets"), "selJet", skip=skip_all_but_n)
        fill += Jet.plot(("tagJets", "Tag Jets"), "tagJet", skip=skip_all_but_n)
        fill += Jet.plot(("selJets_noJCM", "Selected Jets"), "selJet", weight="weight_noJCM_noFvT", skip=skip_all_but_n)
        fill += Jet.plot(("tagJets_noJCM", "Tag Jets"), "tagJet", weight="weight_noJCM_noFvT", skip=skip_all_but_n)

    # 1. KINEMATICS CATEGORY
    if "kinematics" in categories:
        fill += hist.add("trigWeight", (40, 0, 2, ("trigWeight", 'Trigger weight')), weight='no_weight')
        fill += hist.add("total_weight", (110, -10, 100, ("event_weight", "Total weight")), weight='no_weight', event_weight="weight")
        fill += hist.add("nPVs", (101, -0.5, 100.5, ("PV.npvs", "Number of Primary Vertices")))
        fill += hist.add("nPVsGood", (101, -0.5, 100.5, ("PV.npvsGood", "Number of Good Primary Vertices")))
        fill += hist.add("hT", (50, 0, 1500, ("hT", "h_{T} [GeV]")))
        fill += hist.add("hT_selected", (50, 0, 1500, ("hT_selected", "h_{T} [GeV]")))

        fill += Jet.plot(("selJets", "Selected Jets"), "selJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("tagJets", "Tag Jets"), "tagJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("selJets_noJCM", "Selected Jets"), "selJet", weight="weight_noJCM_noFvT", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("tagJets_noJCM", "Tag Jets"), "tagJet", weight="weight_noJCM_noFvT", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("canJets", "Higgs Candidate Jets"), "canJet", skip=skip_jet_list, bins={"mass": (50, 0, 100)})
        fill += Jet.plot(("othJets", "Other Jets"), "notCanJet_coffea", skip=skip_jet_list, bins={"mass": (50, 0, 100)})

        if top_reconstruction:
            fill += TopCandHists(("top_cand", "Top Candidate"), "top_cand")

        fill += Muon.plot(("selMuons", "Selected Muons"), "selMuon")

        quadJet_template_skip = ["lead_vs_subl_m"] if can_ttH else []
        fill += QuadJetHistsSelected(("quadJet_selected", "Selected Quad Jet"), "quadJet_selected", skip=quadJet_template_skip)
        fill += QuadJetHistsMinDr(("quadJet_min_dr", "Min dR Quad Jet"), "quadJet_min_dr", skip=quadJet_template_skip)
        if can_ttH:
            # The template lead_vs_subl_m plane is skipped above: the can_ttH pairing fills it as canH vs canTT instead
            fill += hist.add(
                f"quadJet_selected.{n1}_vs_{n2}_m",
                (100, 0, 1000, ("quadJet_selected.lead.mass", f"{L1} Boson Candidate Mass")),
                (100, 0, 1000, ("quadJet_selected.subl.mass", f"{L2} Boson Candidate Mass")),
            )
        fill += hist.add("v4j.mass", (120, 0, 1200, ("v4j.mass", "m_{4j} [GeV]")))
        fill += hist.add("v4j.pt", (100, 0, 1000, ("v4j.pt", "p_{T}^{4j} [GeV]")))

    # 2. PAIRING CATEGORY (Generic 2D pairing diagnostics + all-pairing permutations)
    if "pairing" in categories:
        # Binning proportional to the ttHbb SR+SB region (sb_max = 500 GeV) and coarser
        # than the legacy 100x100 up-to-1-TeV planes to keep coffea outputs small.
        mass_bins_2d = (30, 0, 600)
        pt_bins_2d = (30, 0, 600)
        dr_bins_2d = (25, 0, 5)
        m4j_bins_2d = (40, 100, 900)
        n_max_pairs = 6 if can_ttH else 3

        # Generic pairing-stage masks (works for both nominal 3-pairing MDR and can_ttH 6-pairing PtDR)
        if can_ttH:
            p_all = ak.ones_like(selev.quadJet.rank, dtype=bool)
            p_one = selev.quadJet.pass_canH_PtDR ^ selev.quadJet.pass_canTT_PtDR
            p_both = selev.quadJet.pass_canH_PtDR & selev.quadJet.pass_canTT_PtDR
        else:
            p_all = selev.quadJet.rank > 0
            p_one = selev.quadJet.lead.passMDR ^ selev.quadJet.subl.passMDR
            p_both = selev.quadJet.lead.passMDR & selev.quadJet.subl.passMDR

        pairing_stages = [
            ("all", p_all),
            ("passOneMDR", p_one),
            ("passMDR", p_both),
            ("selected", selev.quadJet.selected),
        ]

        for stage, mask in pairing_stages:
            qj_name = f"quadJet_p_{stage}"
            np_name = f"nPairs_p_{stage}"
            qj_sub = selev.quadJet[mask]
            selev[qj_name] = ak.with_field(
                qj_sub,
                ak.broadcast_arrays(selev.v4j.mass, qj_sub.lead.mass)[0],
                "v4jmass",
            )
            selev[np_name] = ak.num(qj_sub, axis=1)

            fill += hist.add(
                f"pairing.{stage}.npairs_vs_m4j",
                (*m4j_bins_2d, ("v4j.mass", "m_{4j} [GeV]")),
                (n_max_pairs + 1, -0.5, n_max_pairs + 0.5, (np_name, "Number of Pairings")),
            )
            fill += hist.add(
                f"pairing.{stage}.{n1}_vs_{n2}_m",
                (*mass_bins_2d, (f"{qj_name}.lead.mass", f"{L1} Dijet Mass [GeV]")),
                (*mass_bins_2d, (f"{qj_name}.subl.mass", f"{L2} Dijet Mass [GeV]")),
            )
            fill += hist.add(
                f"pairing.{stage}.{n1}_dr_vs_m4j",
                (*m4j_bins_2d, (f"{qj_name}.v4jmass", "m_{4j} [GeV]")),
                (*dr_bins_2d, (f"{qj_name}.lead.dr", f"{L1} Boson Candidate $\\Delta$R(j,j)")),
            )
            fill += hist.add(
                f"pairing.{stage}.{n2}_dr_vs_m4j",
                (*m4j_bins_2d, (f"{qj_name}.v4jmass", "m_{4j} [GeV]")),
                (*dr_bins_2d, (f"{qj_name}.subl.dr", f"{L2} Boson Candidate $\\Delta$R(j,j)")),
            )

        if can_ttH:
            # template lead_vs_subl_m, renamed
            for qj in ["quadJet_selected", "quadJet_min_dr"]:
                if qj == "quadJet_selected" and "kinematics" in categories:
                    continue  # already filled by the kinematics category
                fill += hist.add(
                    f"{qj}.{n1}_vs_{n2}_m",
                    (*mass_bins_2d, (f"{qj}.lead.mass", f"{L1} Boson Candidate Mass")),
                    (*mass_bins_2d, (f"{qj}.subl.mass", f"{L2} Boson Candidate Mass")),
                )

        # Dijet pT (x) vs dR between the two jets of that same dijet (y), selected pairing
        fill += hist.add(
            f"quadJet_selected.{n1}_pt_vs_dr_jj",
            (*pt_bins_2d, ("quadJet_selected.lead.pt", f"{L1} Dijet p_{{T}} [GeV]")),
            (*dr_bins_2d, ("quadJet_selected.lead.dr", f"{L1} Dijet $\\Delta$R(j,j)")),
        )
        fill += hist.add(
            f"quadJet_selected.{n2}_pt_vs_dr_jj",
            (*pt_bins_2d, ("quadJet_selected.subl.pt", f"{L2} Dijet p_{{T}} [GeV]")),
            (*dr_bins_2d, ("quadJet_selected.subl.dr", f"{L2} Dijet $\\Delta$R(j,j)")),
        )

        # Same plots for each canH/canTT ranking category from _select_can_ttH_quadjet.
        for cat in ["rank_pass_canH_PtDr", "rank_pass_canTT_PtDr", "rank_pass_canH_canTT_PtDr"]:
            if cat not in selev.quadJet.fields:
                continue
            qj = f"quadJet_{cat}"
            selev[qj] = selev.quadJet[selev.quadJet[cat]]
            fill += hist.add(
                f"{qj}.{n1}_vs_{n2}_m",
                (*mass_bins_2d, (f"{qj}.lead.mass", f"{L1} Dijet Mass [GeV]")),
                (*mass_bins_2d, (f"{qj}.subl.mass", f"{L2} Dijet Mass [GeV]")),
            )
            fill += hist.add(
                f"{qj}.{n1}_pt_vs_dr_jj",
                (*pt_bins_2d, (f"{qj}.lead.pt", f"{L1} Dijet p_{{T}} [GeV]")),
                (*dr_bins_2d, (f"{qj}.lead.dr", f"{L1} Dijet $\\Delta$R(j,j)")),
            )
            fill += hist.add(
                f"{qj}.{n2}_pt_vs_dr_jj",
                (*pt_bins_2d, (f"{qj}.subl.pt", f"{L2} Dijet p_{{T}} [GeV]")),
                (*dr_bins_2d, (f"{qj}.subl.dr", f"{L2} Dijet $\\Delta$R(j,j)")),
            )
            fill += hist.add(
                f"{qj}.{n1}_vs_{n2}_dr",
                (*dr_bins_2d, (f"{qj}.lead.dr", f"{L1} Dijet $\\Delta$R(j,j)")),
                (*dr_bins_2d, (f"{qj}.subl.dr", f"{L2} Dijet $\\Delta$R(j,j)")),
            )

        # Number of pairings per event (0-6) passing each canH/canTT cut
        if "nPairs" in selev.fields:
            for cut, label in [("pass_canH_PtDR",  "canH p_{T}-$\\Delta$R"),
                               ("pass_canTT_PtDR", "canTT p_{T}-$\\Delta$R"),
                               ("pass_canH_canTT_PtDR", "canH p_{T}-$\\Delta$R & canTT p_{T}-$\\Delta$R")]:
                fill += hist.add(
                    f"nPairs.{cut}",
                    (7, -0.5, 6.5, (f"nPairs.{cut}", f"Number of pairings passing {label}")),
                )

        # All pairings per event (one entry per pairing, each filled with the full event weight)
        fill += hist.add(
            f"quadJet_all.{n1}_vs_{n2}_m",
            (*mass_bins_2d, ("quadJet.lead.mass", f"{L1} Dijet Mass [GeV]")),
            (*mass_bins_2d, ("quadJet.subl.mass", f"{L2} Dijet Mass [GeV]")),
        )
        fill += hist.add(
            f"quadJet_all.{n1}_vs_{n2}_dr",
            (*dr_bins_2d, ("quadJet.lead.dr", f"{L1} Dijet $\\Delta$R(j,j)")),
            (*dr_bins_2d, ("quadJet.subl.dr", f"{L2} Dijet $\\Delta$R(j,j)")),
        )
        fill += hist.add(
            f"quadJet_all.{n1}_vs_{n2}_pt",
            (*pt_bins_2d, ("quadJet.lead.pt", f"{L1} Dijet p_{{T}} [GeV]")),
            (*pt_bins_2d, ("quadJet.subl.pt", f"{L2} Dijet p_{{T}} [GeV]")),
        )
        fill += hist.add(
            f"quadJet_all.{n1}_pt_vs_dr_jj",
            (*pt_bins_2d, ("quadJet.lead.pt", f"{L1} Dijet p_{{T}} [GeV]")),
            (*dr_bins_2d, ("quadJet.lead.dr", f"{L1} Dijet $\\Delta$R(j,j)")),
        )
        fill += hist.add(
            f"quadJet_all.{n2}_pt_vs_dr_jj",
            (*pt_bins_2d, ("quadJet.subl.pt", f"{L2} Dijet p_{{T}} [GeV]")),
            (*dr_bins_2d, ("quadJet.subl.dr", f"{L2} Dijet $\\Delta$R(j,j)")),
        )
        lead_vs_subl_vars = [
            ("pt",   pt_bins_2d, "p_{T} [GeV]"),
            ("dr",   dr_bins_2d, "$\\Delta$R(j,j)"),
            ("deta", (40, -5, 5),   "$\\Delta\\eta$(j,j)"),
            ("dphi", (32, -3.2, 3.2), "$\\Delta\\phi$(j,j)"),
        ]
        for var, (nb, lo, hi), label in lead_vs_subl_vars:
            fill += hist.add(
                f"quadJet_selected.{n1}_vs_{n2}_{var}",
                (nb, lo, hi, (f"quadJet_selected.lead.{var}", f"{L1} Dijet {label}")),
                (nb, lo, hi, (f"quadJet_selected.subl.{var}", f"{L2} Dijet {label}")),
            )
        fill += hist.add(
            f"quadJet_all.m_{n1}_vs_dr_jj",
            (*mass_bins_2d, ("quadJet.lead.mass", f"{L1} Dijet Mass [GeV]")),
            (*dr_bins_2d, ("quadJet.lead.dr", f"{L1} Dijet $\\Delta$R(j,j)")),
        )
        fill += hist.add(
            f"quadJet_all.m_{n2}_vs_dr_jj",
            (*mass_bins_2d, ("quadJet.subl.mass", f"{L2} Dijet Mass [GeV]")),
            (*dr_bins_2d, ("quadJet.subl.dr", f"{L2} Dijet $\\Delta$R(j,j)")),
        )

        if classify_Z_decay:
            z_result = classify_z_decays(selev.GenPart)
            is_Zbb = z_result["hadronic_masks"]["Z -> bb"]
            selev["weight_Zbb"] = ak.where(is_Zbb, selev[weight_name], 0.0)
            fill += hist.add(
                f"quadJet_selected.{n1}_vs_{n2}_m_Zbb",
                (100, 0, 1000, ("quadJet_selected.lead.mass", f"{L1} Boson Candidate Mass")),
                (100, 0, 1000, ("quadJet_selected.subl.mass", f"{L2} Boson Candidate Mass")),
                weight="weight_Zbb",
            )
            fill += hist.add(
                f"quadJet_min_dr.{n1}_vs_{n2}_m_Zbb",
                (100, 0, 1000, ("quadJet_min_dr.lead.mass", f"{L1} Boson Candidate Mass")),
                (100, 0, 1000, ("quadJet_min_dr.subl.mass", f"{L2} Boson Candidate Mass")),
                weight="weight_Zbb",
            )

        if truth_pairing_forced:
            fill += hist.add(
                "quadJet_truth.pt_H_vs_dr_bb",
                (50, 0, 1000, ("quadJet_truth.lead.pt", "H Dijet p_{T} [GeV]")),
                (50, 0, 5, ("quadJet_truth.lead.dr", "$\\Delta$R(b,b)")),
            )
            fill += hist.add(
                "quadJet_truth.pt_tt_vs_dr_bb",
                (50, 0, 1000, ("quadJet_truth.subl.pt", "tt Dijet p_{T} [GeV]")),
                (50, 0, 5, ("quadJet_truth.subl.dr", "$\\Delta$R(b,b)")),
            )
            fill += hist.add(
                "quadJet_truth.m_H_vs_dr_bb",
                (100, 0, 1000, ("quadJet_truth.lead.mass", "H Dijet Mass [GeV]")),
                (50, 0, 5, ("quadJet_truth.lead.dr", "$\\Delta$R(b,b)")),
            )
            fill += hist.add(
                "quadJet_truth.m_tt_vs_dr_bb",
                (100, 0, 1000, ("quadJet_truth.subl.mass", "tt Dijet Mass [GeV]")),
                (50, 0, 5, ("quadJet_truth.subl.dr", "$\\Delta$R(b,b)")),
            )
            H_vs_tt_vars = [("mass", (100, 0, 1000), "Mass [GeV]")] + [
                ("pt",   (50, 0, 1000), "p_{T} [GeV]"),
                ("dr",   (50, 0, 5),    "$\\Delta$R(j,j)"),
                ("deta", (50, -5, 5),   "$\\Delta\\eta$(j,j)"),
                ("dphi", (64, -3.2, 3.2), "$\\Delta\\phi$(j,j)"),
            ]
            for var, (nb, lo, hi), label in H_vs_tt_vars:
                fill += hist.add(
                    f"quadJet_truth.H_vs_tt_{var}",
                    (nb, lo, hi, (f"quadJet_truth.lead.{var}", f"H Dijet {label}")),
                    (nb, lo, hi, (f"quadJet_truth.subl.{var}", f"tt Dijet {label}")),
                )

    # 3. FvT CLASSIFIER CATEGORY
    if "fvt" in categories:
        if apply_FvT and ("FvT" in selev.fields):
            FvT_skip = fvt_hist_skip(selev.FvT)

            fill += FvTHists(("FvT", "FvT Classifier"), "FvT", skip=FvT_skip)
            fill += hist.add("quadJet_selected.FvT_score", (100, 0, 1, ("quadJet_selected.FvT_q_score", "Selected Quad Jet Diboson FvT q score")))
            fill += hist.add("quadJet_min_dr.FvT_score", (100, 0, 1, ("quadJet_min_dr.FvT_q_score", "Min dR Quad Jet Diboson FvT q score")))

            if JCM:
                fill += hist.add("FvT_noFvT", (100, 0, 5, ("FvT.FvT", "FvT reweight")), weight="weight_noFvT")

    # 4. SvB CLASSIFIER CATEGORY
    if "svb" in categories:
        svb_fields = [f for f in selev.fields if f.startswith("SvB") and not f.startswith("SvB_FeynNet")]
        for name in svb_fields:
            if "ps_ttHbb" in selev[name].fields:
                fill += ttHbbSvBHists((name, f"{name} Classifier"), name)

        # SvB without the FvT reweighting (3b: JCM only; also fill for Bkg4b_from_d3 so F.1 plot sets match)
        if "weight_noFvT" in selev.fields and (weight_name == "weight" or processName == "Bkg4b_from_d3"):
            if "SvB_MA" in selev.fields and "ps_ttHbb" in selev.SvB_MA.fields:
                fill += ttHbbSvBHists(("SvB_MA_noFvT", "SvB MA Classifier (no FvT)"), "SvB_MA", weight="weight_noFvT")
            if "SvB" in selev.fields and "ps_ttHbb" in selev.SvB.fields:
                fill += ttHbbSvBHists(("SvB_noFvT", "SvB Classifier (no FvT)"), "SvB", weight="weight_noFvT")

        # Minimal control checks when kinematics category is not already filled:
        # only run for nominal/v0 to verify execution without overhead
        is_subsample_gt0 = bool(re.search(r"mix_v([1-9]|1[0-5])$", str(processName)))
        if "kinematics" not in categories and not is_subsample_gt0:
            fill += Jet.plot(("selJets", "Selected Jets"), "selJet", skip=skip_all_but_n)
            fill += hist.add("v4j.mass", (120, 0, 1200, ("v4j.mass", "m_{4j} [GeV]")))
            fill += hist.add("v4j.pt", (100, 0, 1000, ("v4j.pt", "p_{T}^{4j} [GeV]")))

    # 4b. ttHbb truth ttbar decay mode (tiny 5-bin 1D hist, filled whenever present on ttHbb MC)
    if "ttHbb_decay_mode" in selev.fields:
        fill += hist.add("ttHbb_decay_mode", (5, -0.5, 4.5, ("ttHbb_decay_mode", "t#bar{t} decay mode")))

    # 5. SUBSAMPLE HISTOGRAMS (conditioned on categories)
    if subsample_names:
        for v_name in subsample_names:
            if weight_name == "weight_d3_to_t4":
                w_var = f"weight_d3_to_t4_{v_name}"
            elif weight_name == "weight_d3_to_t3":
                w_var = f"weight_d3_to_t3_{v_name}"
            elif weight_name == "weight_d3_to_d4":
                w_var = f"weight_d3_to_d4_{v_name}"
            else:
                w_var = f"weight_{v_name}"

            if w_var in selev.fields:
                # 1. SvB discriminants (for Combine closure fits)
                if "svb" in categories:
                    if "SvB_MA" in selev.fields and "ps_ttHbb" in selev["SvB_MA"].fields:
                        fill += ttHbbSvBHists((f"SvB_MA_{v_name}", f"SvB_MA {v_name} Classifier"), "SvB_MA", weight=w_var)
                    if "SvB" in selev.fields and "ps_ttHbb" in selev["SvB"].fields:
                        fill += ttHbbSvBHists((f"SvB_{v_name}", f"SvB {v_name} Classifier"), "SvB", weight=w_var)

                # For TTbar backgrounds, only SvB discriminants are needed by closure fits
                if processName != "data":
                    continue

                # 2. FvT diagnostics
                if "fvt" in categories:
                    fvt_field = f"FvT_{v_name}" if f"FvT_{v_name}" in selev.fields else "FvT"
                    if fvt_field in selev.fields:
                        if v_name in ("v0", "0"):
                            fvt_skip = fvt_hist_skip(selev[fvt_field])
                        else:
                            fvt_skip = ["pt", "pm3", "pm4", "FvT_l", "pd4", "pd3", "pt4", "pt3", "std", "frac_err", "d3_to_t3", "d4_to_t4", "d3_to_t4", "d3_to_d4"]
                        fill += FvTHists((f"FvT_{v_name}", f"FvT {v_name} Classifier"), fvt_field, skip=fvt_skip, weight=w_var)

                # 3. selJets & tagJets diagnostics
                if "kinematics" in categories:
                    jet_skip = skip_jet_list if v_name in ("v0", "0") else skip_all_but_n
                    fill += Jet.plot((f"selJets_{v_name}", f"Selected Jets {v_name}"), "selJet", weight=w_var, skip=jet_skip, bins={"mass": (50, 0, 100)})
                    fill += Jet.plot((f"tagJets_{v_name}", f"Tag Jets {v_name}"), "tagJet", weight=w_var, skip=jet_skip, bins={"mass": (50, 0, 100)})

    fill(selev, hist)
    if "kinematics" in categories and run_dilep_ttbar_crosscheck:
        return hist.to_dict(nonempty=True) | _fill_dilep_ttbar_histograms(
            selev, processName, year, tag_list, skip_jet_list
        )
    return hist.to_dict(nonempty=True)

