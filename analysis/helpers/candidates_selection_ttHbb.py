import numpy as np
import awkward as ak
import logging
import yaml
from src.math_tools.random import Squares
from coffea.nanoevents.methods import vector
from coffea.analysis_tools import Weights

from coffea4bees.analysis.helpers.candidates_selection import (
    cand_jet_selection,
    _compute_vbf_variables,
)
from coffea4bees.analysis.helpers.SvB_helpers import compute_SvB_FeynNet
from coffea4bees.analysis.helpers.SvB_helpers_ttHbb import compute_SvB_ttHbb
from coffea4bees.analysis.helpers.FvT_helpers import compute_FvT
from coffea4bees.analysis.helpers.hist_templates import ttHbbSvBHists


def _build_can_ttH_dijets(selev, cand_cfg=None, isRun3=False):
    canJet = selev["canJet"]
    pairing = [np.array([[0, 2], [0, 1], [0, 1], [2, 0], [1, 0], [1, 0]]), 
                np.array([[1, 3], [2, 3], [3, 2], [3, 1], [3, 2], [2, 3]])]
    diJet = canJet[:, pairing[0]] + canJet[:, pairing[1]]    ### contains [[82.8, -1.18], [-1.11, 82.8], [79, 2.63]] per event for each value and represents the two dijets in the three possible pairing
    diJet["lead"] = canJet[:, pairing[0]]  ### represents in lead "jet" in the two dijets in each of the three possible pairing
    diJet["subl"] = canJet[:, pairing[1]]  ### represents in subl "jet" in the two dijets in each of the three possible pairing
    diJet["st"] = diJet["lead"].pt + diJet["subl"].pt
    diJet["dr"] = diJet["lead"].delta_r(diJet["subl"])
    diJet["dphi"] = diJet["lead"].delta_phi(diJet["subl"])
    diJet["deta"] = diJet["lead"].eta - diJet["subl"].eta
    diJetDr = diJet[ak.argsort(diJet.dr, axis=2, ascending=True)]

    del canJet, pairing
    return diJet, diJetDr

def _build_can_ttH_quadjets(selev, diJet, diJetDr, cand_cfg=None, isRun3=False):
    """Build quadjet candidates and assign signal regions for ttHbb."""
    rng_0 = Squares("quadJetSelection")
    rng_1 = rng_0.shift(1)
    rng_2 = rng_0.shift(2)
    rng_3 = rng_0.shift(3)
    rng_4 = rng_0.shift(4)
    rng_5 = rng_0.shift(5)
    counter = selev.event

    quadJet = ak.zip({
        "canH": diJet[:, :, 0],
        "canTT": diJet[:, :, 1],
        ### lead/subl/close/other/passDiJetMass kept so downstream (_assign_output_vars_ttHbb, processors) works unchanged
        "lead": diJet[:, :, 0],
        "subl": diJet[:, :, 1],
        "close": diJetDr[:, :, 0],
        "other": diJetDr[:, :, 1],
        "passDiJetMass": ak.all((0. < diJet.mass) & (diJet.mass < 2000.), axis=2),
        "random": np.concatenate([
            rng_0.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
            rng_1.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
            rng_2.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
            rng_3.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
            rng_4.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
            rng_5.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
        ], axis=1),
    })

    quadJet["dr"] = quadJet["canH"].delta_r(quadJet["canTT"])
    quadJet["dphi"] = quadJet["canH"].delta_phi(quadJet["canTT"])
    quadJet["deta"] = quadJet["canH"].eta - quadJet["canTT"].eta
    quadJet["v4jmass"] = selev["v4j"].mass[:, np.newaxis]   ### pairings axis is regular (no sort), so broadcast explicitly

    ### one quadJet entry per pairing: canH is slot 0, canTT is slot 1 of each pairing
    ### (pt, dR) bounds: dR = dr_offset + pt_scale / (pt - pt_offset)
    canH_min_mass, canH_max_mass = 80, 170
    canH_min_pt_offset, canH_min_pt_scale, canH_min_dr_offset = -64.74, 218.09, 0.06
    canH_max_pt_offset, canH_max_pt_scale, canH_max_dr_offset = -219.10, 1026.19, -0.85
    canTT_min_pt_offset, canTT_min_pt_scale, canTT_min_dr_offset = 226.68, 442.11, 4.83
    ### canTT max is two branches meeting at dR = 2.7 (pt ~ 295): the upper one (dR >= 2.7) is a max dR at given pt,
    ### the lower one (dR < 2.7) rises with pt and closes the region on the right (canTT must lie above it)
    canTT_max_split_dr = 2.7
    canTT_max_pt_offset, canTT_max_pt_scale, canTT_max_dr_offset = 409.32, 203.30, 4.48
    canTT_maxlow_pt_offset, canTT_maxlow_pt_scale, canTT_maxlow_dr_offset = 394.38, -527.02, -2.62


    canH, canTT = quadJet["canH"], quadJet["canTT"]

    quadJet["pass_canH_mass"] = (canH_min_mass < canH.mass) & (canH.mass < canH_max_mass)

    quadJet["pass_canH_PtDR"] = (
        (canH_min_dr_offset + (canH_min_pt_scale / (canH.pt - canH_min_pt_offset)) < canH.dr) &
        (canH.dr < np.minimum(canH_max_dr_offset + (canH_max_pt_scale / (canH.pt - canH_max_pt_offset))  , 4)) &   ### minimum: 4 is a cap, not a floor
        (canH.pt >= canH_min_pt_offset)
    )

    ### every canTT curve is used only left of its pole (pt < pt_offset); right of the TTmin pole there is no min dR
    canTT_min_dr = canTT_min_dr_offset + (canTT_min_pt_scale / (canTT.pt - canTT_min_pt_offset))
    canTT_min_dr = ak.where(canTT.pt < canTT_min_pt_offset, canTT_min_dr, -np.inf)
    ### cand_cfg canTT_min_is_canH_max: true -> canTT min dR = the canH max curve, so the canH and canTT envelopes do not overlap
    if (cand_cfg or {}).get("canTT_min_is_canH_max", False):
        canTT_min_dr = canH_max_dr_offset + (canH_max_pt_scale / (canTT.pt - canH_max_pt_offset))
    canTT_pass_max_upper = (
        (canTT.pt < canTT_max_pt_offset) &
        (canTT.dr < np.minimum(canTT_max_dr_offset + (canTT_max_pt_scale / (canTT.pt - canTT_max_pt_offset)), 4))
    )
    canTT_pass_max_lower = (
        (canTT.pt < canTT_maxlow_pt_offset) &
        (canTT.dr > canTT_maxlow_dr_offset + (canTT_maxlow_pt_scale / (canTT.pt - canTT_maxlow_pt_offset)))
    )
    quadJet["pass_canTT_PtDR"] = (
        (canTT_min_dr < canTT.dr) &
        ak.where(canTT.dr >= canTT_max_split_dr, canTT_pass_max_upper, canTT_pass_max_lower)
    )

    ### above the line canTT_dR = -0.768 + 1.28 * canH_dR (dR between the two jets within each dijet)
    quadJet["pass_canH_canTT_DR"] = canTT.dr > (-0.768 + 1.28 * canH.dr)

    ### number of pairings (of 6) passing each PtDR cut, and both together
    selev["nPairs"] = ak.zip({
        "pass_canH_PtDR": ak.sum(quadJet.pass_canH_PtDR, axis=1),
        "pass_canTT_PtDR": ak.sum(quadJet.pass_canTT_PtDR, axis=1),
        "pass_canH_canTT_PtDR": ak.sum(quadJet.pass_canH_PtDR & quadJet.pass_canTT_PtDR, axis=1),
    })

    _select_can_ttH_quadjet(quadJet, cand_cfg)
    # _assign_SR_SB_ttHbb_oblong(quadJet, cand_cfg, full_space=True, nJet_selected=selev["nJet_selected"])   ### SR = whole (canH, canTT) mass plane, SB empty
    _assign_SR_SB_ttHbb_asymetric_ellipse(quadJet, cand_cfg, full_space=True, nJet_selected=selev["nJet_selected"])   ### SR = whole (canH, canTT) mass plane, SB empty

    return quadJet

def _select_can_ttH_quadjet(quadJet, cand_cfg=None):
    m_lead = quadJet["canH"].mass
    m_subl = quadJet["canTT"].mass

    # Ranking: prioritize (pt, dR)-passing pairings, with random tie-breaker (< 1); only the ORDER of the two weights
    # matters (20/10: canH first, 10/10: equal, 10/20: canTT first). cand_cfg: can_ttH_rank_weights: {canH: .., canTT: ..}
    rank_w = (cand_cfg or {}).get("can_ttH_rank_weights", {})
    quadJet["rank"] = (
        quadJet.random
        + (quadJet.pass_canH_PtDR * rank_w.get("canH", 20))
        + (quadJet.pass_canTT_PtDR * rank_w.get("canTT", 10))
        # + quadJet.pass_canH_mass
    )
    quadJet["selected"] = quadJet.rank == ak.max(quadJet.rank, axis=1, keepdims=True)

    rank_canH_PtDR = quadJet.pass_canH_PtDR
    rank_canTT_PtDR = quadJet.pass_canTT_PtDR
    rank_canH_canTT = (rank_canH_PtDR * 20) + (rank_canTT_PtDR * 10)    
    quadJet["rank_pass_canH_PtDr"] = (rank_canH_PtDR == ak.max(rank_canH_PtDR, axis=1, keepdims=True)) & (rank_canH_PtDR > 0)
    quadJet["rank_pass_canTT_PtDr"] = (rank_canTT_PtDR == ak.max(rank_canTT_PtDR, axis=1, keepdims=True)) & (rank_canTT_PtDR > 0)
    quadJet["rank_pass_canH_canTT_PtDr"] = (rank_canH_canTT == ak.max(rank_canH_canTT, axis=1, keepdims=True)) & (rank_canH_canTT > 0)
    
def _assign_output_vars_can_ttH(selev, diJet, quadJet, run_SvB=False, cand_cfg=None, svb_binning=None):
    """Assign the standard ttHbb candidate fields plus canH/canTT-specific fields to selev."""
    _assign_output_vars_ttHbb(selev, diJet, quadJet, run_SvB, cand_cfg, svb_binning=svb_binning)

    selev["canH_mass_selected"] = selev.quadJet_selected.canH.mass
    selev["canTT_mass_selected"] = selev.quadJet_selected.canTT.mass

    selev["pass_canH_mass"] = selev.quadJet_selected.pass_canH_mass
    selev["pass_canH_PtDR"] = selev.quadJet_selected.pass_canH_PtDR
    selev["pass_canTT_PtDR"] = selev.quadJet_selected.pass_canTT_PtDR


def _build_dijets_ttHbb(selev, cand_cfg=None, isRun3=False):
    """Build dijet pairs and compute dijet-level variables for ttHbb.
    
    Removes the [50, 170] GeV hard dijet mass window to allow exploring the
    entire 2D mass phase space.
    """
    canJet = selev["canJet"]
    pairing = [np.array([[0, 2], [0, 1], [0, 1]]), np.array([[1, 3], [2, 3], [3, 2]])]
    diJet = canJet[:, pairing[0]] + canJet[:, pairing[1]]
    diJet["lead"] = canJet[:, pairing[0]]
    diJet["subl"] = canJet[:, pairing[1]]
    diJet["st"] = diJet["lead"].pt + diJet["subl"].pt
    diJet["dr"] = diJet["lead"].delta_r(diJet["subl"])
    diJet["dphi"] = diJet["lead"].delta_phi(diJet["subl"])

    # Sort diJets within views to be lead/subl by st (Run 2) or pt (Run 3)
    if isRun3:
        diJet = diJet[ak.argsort(diJet.pt, axis=2, ascending=False)]
    else:
        diJet = diJet[ak.argsort(diJet.st, axis=2, ascending=False)]
    diJetDr = diJet[ak.argsort(diJet.dr, axis=2, ascending=True)]

    # Unconstrained dijet mass window for full phase space (0 to 2000 GeV)
    minDiJetMass = np.array([[[0.0, 0.0]]])
    maxDiJetMass = np.array([[[2000.0, 2000.0]]])
    diJet["passDiJetMass"] = (minDiJetMass < diJet.mass) & (diJet.mass < maxDiJetMass)

    # Mass-to-dR ratio (MDR) cuts
    mdr_cfg = (cand_cfg or {}).get('mdr', {})
    min_m4j_scale = np.array([mdr_cfg.get('min_m4j_scale', [360, 235])])
    min_dr_offset = np.array([mdr_cfg.get('min_dr_offset', [-0.5, 0.0])])
    max_m4j_scale = np.array([mdr_cfg.get('max_m4j_scale', [650, 650])])
    max_dr_offset = np.array([mdr_cfg.get('max_dr_offset', [0.5,  0.7])])
    max_dr = np.array([mdr_cfg.get('max_dr', [1.5, 1.5])])
    m4j = selev["v4j"].mass[:, np.newaxis, np.newaxis]
    diJet["passMDR"] = (
        (min_m4j_scale / m4j + min_dr_offset < diJet.dr) &
        (diJet.dr < np.maximum(max_m4j_scale / m4j + max_dr_offset, max_dr))
    )

    # Consistency with Higgs mass (mH = 125 GeV)
    mH = 125.0
    diJet["xH"] = (diJet.mass - mH) / (0.1 * diJet.mass)

    del canJet, pairing
    return diJet, diJetDr


def _select_quadjet_ttHbb(quadJet, cand_cfg=None):
    """Pick best quadjet pairing and assign ttHbb SR/SB regions (see _assign_SR_SB_ttHbb)."""
    _assign_SR_SB_ttHbb(quadJet, cand_cfg)

    # Ranking: prioritize MDR passing pairings, with random tie-breaker
    quadJet["rank"] = (
        10 * quadJet.passDiJetMass
        + quadJet.lead.passMDR
        + quadJet.subl.passMDR
        + quadJet.random
    )
    quadJet["selected"] = quadJet.rank == np.max(quadJet.rank, axis=1)


def _assign_SR_SB_ttHbb_oblong(quadJet, cand_cfg=None, full_space=False, nJet_selected=None):
    m_lead = quadJet["lead"].mass
    m_subl = quadJet["subl"].mass

    ### SR = inside ellipse centered at (m_lead, m_subl) = (125, 300); width/height are full axis lengths
    center_lead, center_subl = 125., 300.
    width, height = 110., 700.
    in_ellipse = (((m_lead - center_lead) / (width / 2))**2 + ((m_subl - center_subl) / (height / 2))**2) <= 1
    ### SR additionally requires nJet_selected >= n_jets_min (default 5)
    n_jets_min = (cand_cfg or {}).get("sr_ttHbb", {}).get("n_jets_min", 5)
    if nJet_selected is None:
        quadJet["SR"] = in_ellipse
    else:
        quadJet["SR"] = in_ellipse & (nJet_selected >= n_jets_min)[:, np.newaxis]
    ### SB = outside the SR ellipse (mass only, so events failing nJets are not moved into SB), bounded by canH mass <= 350 and canTT mass <= 700
    quadJet["SB"] = (~in_ellipse) & (m_lead <= 350.) & (m_subl <= 700.)

    # Compute Euclidean radial distance for monitoring
    quadJet["rH"] = np.sqrt((m_lead - 125.0)**2 + (m_subl - 125.0)**2)


def _assign_SR_SB_ttHbb_asymetric_ellipse(quadJet, cand_cfg=None, full_space=False, nJet_selected=None):
    """Assign ttHbb SR/SB with an asymmetric ellipse in the (m_lead, m_subl) plane.

    The SR is two half-ellipses sharing the center (center_lead, center_subl) and the width, joined
    at m_subl = center_subl: the upper half (m_subl >= center_subl) has full height h1 and the lower
    half (m_subl < center_subl) has full height h2. Widths/heights are full axis lengths.
        center = 200, h1 = (500 - center) * 2 -> upper half reaches m_subl = 500
        h2 = (center - 100) * 2               -> lower half reaches m_subl = 100
    """
    m_lead = quadJet["lead"].mass
    m_subl = quadJet["subl"].mass

    center_lead, center_subl = 120., 200.
    width = 110.
    h1 = (500. - center_subl) * 2
    h2 = (center_subl - 100.) * 2
    half_height = ak.where(m_subl >= center_subl, h1 / 2, h2 / 2)
    in_ellipse = (((m_lead - center_lead) / (width / 2))**2 + ((m_subl - center_subl) / half_height)**2) <= 1
    ### SR additionally requires nJet_selected >= n_jets_min (default 5)
    # n_jets_min = (cand_cfg or {}).get("sr_ttHbb", {}).get("n_jets_min", 5)
    # if nJet_selected is None:
    #     quadJet["SR"] = in_ellipse
    #     quadJet["SB"] = ((~in_ellipse) & (m_lead <= 230.) & (m_subl <= 700.))
    # else:
    sb_m_lead_max = (cand_cfg or {}).get("sb_ttHbb", {}).get("m_lead_max", 230.)
    quadJet["SR"] = in_ellipse ## & (nJet_selected >= 5)[:, np.newaxis]
    quadJet["SB"] = ((~in_ellipse) & (m_lead <= sb_m_lead_max) & (m_subl <= 700.)) ## | (in_ellipse & (nJet_selected == 4)[:, np.newaxis])

    # Compute Euclidean radial distance for monitoring
    quadJet["rH"] = np.sqrt((m_lead - 125.0)**2 + (m_subl - 125.0)**2)


_SOB_100_SR_POLYGON = [
    [125.0, 24.3], [142.3, 25.0], [165.0, 59.0], [185.0, 75.0], [204.5, 85.0],
    [233.8, 95.0], [275.0, 100.0], [355.0, 105.1], [495.0, 110.0], [497.9, 125.0],
    [495.0, 150.3], [399.8, 155.0], [308.7, 165.0], [286.0, 175.0], [274.9, 185.0],
    [235.0, 208.6], [217.5, 225.0], [208.6, 235.0], [185.0, 274.9], [175.0, 286.0],
    [165.0, 308.7], [155.0, 399.8], [150.3, 495.0], [135.0, 497.8], [110.0, 495.0],
    [109.4, 445.0], [100.0, 275.0], [92.4, 225.0], [85.0, 204.5], [65.0, 171.1],
    [46.4, 155.0], [25.0, 142.3], [24.3, 135.0], [25.0, 119.4], [75.0, 99.5],
    [93.0, 85.0], [104.1, 65.0], [119.4, 25.0],
]


def _points_in_polygon(x, y, polygon):
    """Vectorized ray-casting point-in-polygon check for (m_lead, m_subl) awkward arrays."""
    x_np = np.asarray(ak.to_numpy(ak.flatten(x, axis=None)), dtype=np.float64)
    y_np = np.asarray(ak.to_numpy(ak.flatten(y, axis=None)), dtype=np.float64)
    poly = np.asarray(polygon, dtype=np.float64)
    vx, vy = poly[:, 0], poly[:, 1]
    vx2 = np.roll(vx, -1)
    vy2 = np.roll(vy, -1)

    inside = np.zeros(len(x_np), dtype=bool)
    for i in range(len(poly)):
        x1, y1 = vx[i], vy[i]
        x2, y2 = vx2[i], vy2[i]
        cond = (y1 > y_np) != (y2 > y_np)
        denom = y2 - y1
        x_int = np.where(
            cond,
            (x2 - x1) * (y_np - y1) / np.where(denom != 0.0, denom, 1.0) + x1,
            0.0,
        )
        inside ^= cond & (x_np < x_int)

    if x.ndim == 1:
        return ak.Array(inside)
    return ak.unflatten(inside, ak.num(x, axis=1))


def _assign_SR_SB_ttHbb(quadJet, cand_cfg=None, full_space=False):
    """Assign ttHbb SR/SB regions in the (m_lead, m_subl) plane.

    full_space=True: SR is the whole (m_lead, m_subl) plane, SB is empty (no arm selection).

    SR Modes:
        - 'baseline' (default): Original cross [85, 185] / [90, 185] GeV up to 1000 GeV
            Horizontal arm: m_subl in [85, 185] GeV, m_lead in [25, 1000] GeV
            Vertical arm:   m_lead in [90, 185] GeV, m_subl in [25, 1000] GeV
            
        - 'optimal_balance': Optimal balanced L-shape ([95, 180] GeV, arm <= 400 GeV, m_min >= 25 GeV)
            Horizontal arm: m_subl in [95, 180] GeV, m_lead in [25, 400] GeV
            Vertical arm:   m_lead in [95, 180] GeV, m_subl in [25, 400] GeV
            
    SB: Full preselection phase space excluding SR:
        m_lead in [25, 1000] GeV and m_subl in [25, 1000] GeV and (~SR)
    """
    m_lead = quadJet["lead"].mass
    m_subl = quadJet["subl"].mass

    sr_cfg = (cand_cfg or {}).get("sr_ttHbb", {})
    mode = (cand_cfg or {}).get("sr_mode") or sr_cfg.get("mode", "optimal_balance")

    if mode in ["polygon", "sob_100"]:
        polygon = sr_cfg.get("polygon") or _SOB_100_SR_POLYGON
        quadJet["SR"] = _points_in_polygon(m_lead, m_subl, polygon)
    else:
        if mode in ["optimal_balance", "optimal"]:
            h_min = sr_cfg.get("h_min", 95.0)
            h_max = sr_cfg.get("h_max", 180.0)
            m_min = sr_cfg.get("m_min", 25.0)
            arm_max = sr_cfg.get("arm_max", 400.0)

            in_h_arm = (m_subl >= h_min) & (m_subl <= h_max) & (m_lead >= m_min) & (m_lead <= arm_max)
            in_v_arm = (m_lead >= h_min) & (m_lead <= h_max) & (m_subl >= m_min) & (m_subl <= arm_max)
        else:
            # Default baseline
            in_h_arm = (m_subl >= 85.0) & (m_subl <= 185.0) & (m_lead >= 25.0) & (m_lead <= 1000.0)
            in_v_arm = (m_lead >= 90.0) & (m_lead <= 185.0) & (m_subl >= 25.0) & (m_subl <= 1000.0)

        quadJet["SR"] = in_h_arm | in_v_arm
    sb_cfg = (cand_cfg or {}).get("sb_ttHbb", {})
    sb_min = (cand_cfg or {}).get("sb_min") or sb_cfg.get("sb_min", 25.0)
    sb_max = (cand_cfg or {}).get("sb_max") or sb_cfg.get("sb_max", 500.0)
    sb_mode = (cand_cfg or {}).get("sb_mode") or sb_cfg.get("mode", "box")
    corner_veto = (
        (cand_cfg or {}).get("corner_veto", False)
        or sb_cfg.get("corner_veto", False)
        or (sb_mode in ["corner_veto", "sb_corner_veto", "corner_veto_250"])
    )
    corner_m_lead = (cand_cfg or {}).get("corner_m_lead", sb_cfg.get("corner_m_lead", 250.0))
    corner_m_subl = (cand_cfg or {}).get("corner_m_subl", sb_cfg.get("corner_m_subl", 250.0))
    diag_sum_max = (cand_cfg or {}).get("diag_sum_max", sb_cfg.get("diag_sum_max", None))

    in_analysis_box = (m_lead >= sb_min) & (m_lead <= sb_max) & (m_subl >= sb_min) & (m_subl <= sb_max)
    if corner_veto:
        in_analysis_box = in_analysis_box & ~((m_lead > corner_m_lead) & (m_subl > corner_m_subl))
    if diag_sum_max is not None:
        in_analysis_box = in_analysis_box & ((m_lead + m_subl) <= diag_sum_max)

    quadJet["SB"] = in_analysis_box & (~quadJet["SR"])

    # Compute Euclidean radial distance for monitoring
    quadJet["rH"] = np.sqrt((m_lead - 125.0)**2 + (m_subl - 125.0)**2)


def _build_quadjets_ttHbb(selev, diJet, diJetDr, cand_cfg=None, isRun3=False):
    """Build quadjet candidates and assign signal regions for ttHbb."""
    rng_0 = Squares("quadJetSelection")
    rng_1 = rng_0.shift(1)
    rng_2 = rng_0.shift(2)
    counter = selev.event

    quadJet = ak.zip({
        "lead": diJet[:, :, 0],
        "subl": diJet[:, :, 1],
        "close": diJetDr[:, :, 0],
        "other": diJetDr[:, :, 1],
        "passDiJetMass": ak.all(diJet.passDiJetMass, axis=2),
        "random": np.concatenate([
            rng_0.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
            rng_1.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
            rng_2.uniform(counter, low=0.1, high=0.9)[:, np.newaxis],
        ], axis=1),
    })

    quadJet["dr"] = quadJet["lead"].delta_r(quadJet["subl"])
    quadJet["dphi"] = quadJet["lead"].delta_phi(quadJet["subl"])
    quadJet["deta"] = quadJet["lead"].eta - quadJet["subl"].eta
    quadJet["v4jmass"] = selev["v4j"].mass

    _select_quadjet_ttHbb(quadJet, cand_cfg)

    return quadJet


# Classifier q scores are per jet partition (12|34, 13|24, 14|23). The 3 nominal pairings are these
# partitions in order; the 6 can_ttH pairings are the same 3 partitions with canH = (01), (02), (03)
# (pairings 0-2) and with the canH/canTT slots swapped (pairings 3-5), so pairing i uses partition i % 3.
_Q_PARTITIONS = ("q_1234", "q_1324", "q_1423")
_CAN_TTH_Q_INDEX = [0, 1, 2, 0, 1, 2]


def _pairing_q_scores(clf_out, quadJet):
    """Per-pairing q scores [event][pairing] from a classifier output record (FvT/SvB/SvB_MA)."""
    q_scores = np.concatenate([clf_out[q][:, np.newaxis] for q in _Q_PARTITIONS], axis=1)
    if "canH" in quadJet.fields:
        q_scores = q_scores[:, _CAN_TTH_Q_INDEX]
    return q_scores


def _assign_output_vars_ttHbb(selev, diJet, quadJet, run_SvB=False, cand_cfg=None, svb_binning=None):
    """Assign all derived candidate fields to selev."""
    selev["diJet"] = diJet
    selev["quadJet"] = quadJet
    selev["quadJet_selected"] = quadJet[quadJet.selected][:, 0]
    selev["passDiJetMass"] = ak.any(quadJet.passDiJetMass, axis=1)

    arg_min_close_dr = ak.argmin(quadJet.close.dr, axis=1, keepdims=True)
    selev["quadJet_min_dr"] = quadJet[arg_min_close_dr][:, 0]

    selev["m4j"] = selev.v4j.mass
    selev['leadStM_selected'] = selev.quadJet_selected.lead.mass
    selev['sublStM_selected'] = selev.quadJet_selected.subl.mass

    # Single-Higgs SR dijet mass monitoring
    selev['dijet_SR'] = ak.zip({
        "lead_m": ak.where(~selev.quadJet_selected.SR, -2, selev.leadStM_selected),
        "subl_m": ak.where(~selev.quadJet_selected.SR, -2, selev.sublStM_selected),
    })

    selev["region"] = ak.zip({
        "inclusive": np.full(len(selev.event), True),
        "SR": selev["quadJet_selected"].SR,
        "SB": selev["quadJet_selected"].SB,
    })

    svb_cfg = (cand_cfg or {}).get('svb', {})
    if run_SvB:
        # Generic SvB classifier discovery: find all SvB classifiers (e.g. SvB, SvB_MA, etc.)
        svb_names = [f for f in selev.fields if f.startswith("SvB") and not f.startswith("SvB_FeynNet")]
        primary_svb = None
        if "SvB_MA" in selev.fields:
            primary_svb = "SvB_MA"
        elif "SvB" in selev.fields:
            primary_svb = "SvB"
        elif svb_names:
            primary_svb = svb_names[0]

        if primary_svb is not None:
            if "ps" in selev[primary_svb].fields:
                svb_ps = selev[primary_svb].ps
            elif "ps_ttHbb" in selev[primary_svb].fields:
                svb_ps = selev[primary_svb].ps_ttHbb
            elif "pttHbb" in selev[primary_svb].fields:
                svb_ps = selev[primary_svb].pttHbb
            else:
                svb_ps = None
        elif "SvB_FeynNet" in selev.fields:
            svb_ps = 1.0 - selev["SvB_FeynNet"].p_bkg
        else:
            svb_ps = None

        if svb_ps is not None:
            ps_min_threshold = svb_cfg.get('ps_min', 0.01)
            selev["pass_ps_min"] = svb_ps >= ps_min_threshold
            selev["passSvB"] = svb_ps > svb_cfg.get('passSvB_min', 0.90)
            selev["failSvB"] = (svb_ps >= 0.0) & (svb_ps < svb_cfg.get('failSvB_max', 0.05))

            # Clamp all SvB classifiers at ps < ps_min_threshold -> -2.0 (underflow sentinel)
            # and compute cumulative quantile distributions for both inclusive and gt6
            for sname in svb_names:
                if "ps" in selev[sname].fields:
                    selev[sname, "ps"] = ak.where(selev[sname].ps < ps_min_threshold, -2.0, selev[sname].ps)
                    s_ps = selev[sname].ps
                elif "ps_ttHbb" in selev[sname].fields:
                    selev[sname, "ps_ttHbb"] = ak.where(selev[sname].ps_ttHbb < ps_min_threshold, -2.0, selev[sname].ps_ttHbb)
                    s_ps = selev[sname].ps_ttHbb
                elif "pttHbb" in selev[sname].fields:
                    selev[sname, "pttHbb"] = ak.where(selev[sname].pttHbb < ps_min_threshold, -2.0, selev[sname].pttHbb)
                    s_ps = selev[sname].pttHbb
                else:
                    s_ps = None

                if s_ps is not None:
                    ps_np = ak.to_numpy(s_ps)
                    edges = None
                    if isinstance(svb_binning, dict):
                        edges = svb_binning.get(sname, svb_binning.get("bin_edges", None))
                    elif isinstance(svb_binning, (list, np.ndarray)):
                        edges = svb_binning
                    if edges is None:
                        edges = ttHbbSvBHists.var_binning_ps_ttHbb
                    edges = np.asarray(edges, dtype=np.float64)

                    # Inclusive cumulative signal quantiles (240 bins)
                    n_bins = len(edges) - 1
                    bin_idx = np.clip(np.digitize(ps_np, edges) - 1, 0, n_bins - 1)
                    ps_quantile = (bin_idx + 0.5) / float(n_bins)
                    ps_quantile = np.where(ps_np < ps_min_threshold, -2.0, ps_quantile)
                    selev[sname, "ps_ttHbb"] = ak.Array(ps_quantile)

                    # gt6 cumulative signal quantiles (240 bins)
                    edges_gt6 = ttHbbSvBHists.var_binning_ps_ttHbb_gt6
                    edges_gt6 = np.asarray(edges_gt6, dtype=np.float64)
                    n_bins_gt6 = len(edges_gt6) - 1
                    bin_idx_gt6 = np.clip(np.digitize(ps_np, edges_gt6) - 1, 0, n_bins_gt6 - 1)
                    ps_quantile_gt6 = (bin_idx_gt6 + 0.5) / float(n_bins_gt6)
                    ps_quantile_gt6 = np.where(ps_np < ps_min_threshold, -2.0, ps_quantile_gt6)
                    selev[sname, "ps_ttHbb_gt6"] = ak.Array(ps_quantile_gt6)

            pass_mask = selev.passSvB
            m_lead = selev.leadStM_selected
            m_subl = selev.sublStM_selected

            counts = ak.where(pass_mask, 2, 0)
            pairs = ak.concatenate([m_lead[:, np.newaxis], m_subl[:, np.newaxis]], axis=1)
            flat_m = ak.flatten(pairs[pass_mask])
            dijet_both = ak.unflatten(flat_m, counts)

            selev["dijet_SvB_gt_0p9"] = ak.zip({
                "lead_m": ak.where(~pass_mask, -2.0, m_lead),
                "subl_m": ak.where(~pass_mask, -2.0, m_subl),
            })
            selev["dijet_both_SvB_gt_0p9"] = ak.zip({
                "mass": dijet_both,
            })

            # Also retain 0.8 threshold for comparison
            pass_mask_0p8 = svb_ps > 0.80
            counts_0p8 = ak.where(pass_mask_0p8, 2, 0)
            flat_m_0p8 = ak.flatten(pairs[pass_mask_0p8])
            selev["dijet_SvB_gt_0p8"] = ak.zip({
                "lead_m": ak.where(~pass_mask_0p8, -2.0, m_lead),
                "subl_m": ak.where(~pass_mask_0p8, -2.0, m_subl),
            })
            selev["dijet_both_SvB_gt_0p8"] = ak.zip({
                "mass": ak.unflatten(flat_m_0p8, counts_0p8),
            })

            # Single dedicated monitoring plot: dijet mass using network q-score best pairing (both pairs)
            q_scores = None
            if "SvB_MA_q_score" in quadJet.fields:
                q_scores = quadJet.SvB_MA_q_score
            elif "SvB_MA" in selev.fields and "q_1234" in selev["SvB_MA"].fields:
                q_scores = _pairing_q_scores(selev.SvB_MA, quadJet)

            if q_scores is not None:
                best_q_idx = ak.argmax(q_scores, axis=1, keepdims=True)
                quadJet_best_q = quadJet[best_q_idx][:, 0]
                m_lead_q = quadJet_best_q.lead.mass
                m_subl_q = quadJet_best_q.subl.mass
                pairs_q = ak.concatenate([m_lead_q[:, np.newaxis], m_subl_q[:, np.newaxis]], axis=1)
                flat_m_q = ak.flatten(pairs_q[pass_mask])
                selev["dijet_both_qscore_SvB_gt_0p9"] = ak.zip({
                    "mass": ak.unflatten(flat_m_q, counts),
                })


def _apply_ml_scores_ttHbb(
    selev,
    quadJet,
    apply_FvT: bool,
    classifier_FvT,
    run_SvB: bool,
    run_systematics: bool,
    classifier_SvB,
    classifier_SvB_MA,
    classifier_SvB_FeynNet,
    weights: Weights,
    list_weight_names: list[str],
    analysis_selections: ak.Array,
    label3b: str,
    shift_name: str = None,
    isMC: bool = False,
):
    if classifier_FvT is not None:
        compute_FvT(
            selev,
            FvT=classifier_FvT,
            weights=None if isMC else weights,
            list_weight_names=None if isMC else list_weight_names,
            analysis_selections=analysis_selections,
            label3b=label3b,
        )
        apply_FvT = True

    if apply_FvT and ("FvT" in selev.fields):
        quadJet["FvT_q_score"] = _pairing_q_scores(selev.FvT, quadJet)

    if run_SvB:
        is_kinematic_shift = bool(shift_name)
        need_svb = (classifier_SvB is not None and ("SvB" not in selev.fields or is_kinematic_shift))
        need_svb_ma = (classifier_SvB_MA is not None and ("SvB_MA" not in selev.fields or is_kinematic_shift))
        if need_svb or need_svb_ma:
            clf_svb = classifier_SvB if need_svb else None
            clf_svb_ma = classifier_SvB_MA if need_svb_ma else None
            tmp_mask = (
                (selev.fourTag & quadJet[quadJet.selected][:, 0].SR)
                if (run_systematics or is_kinematic_shift)
                else np.full(len(selev), True)
            )
            compute_SvB_ttHbb(selev, tmp_mask, SvB=clf_svb, SvB_MA=clf_svb_ma, doCheck=False)

        if "SvB" in selev.fields:
            quadJet["SvB_q_score"] = _pairing_q_scores(selev.SvB, quadJet)
        if "SvB_MA" in selev.fields:
            quadJet["SvB_MA_q_score"] = _pairing_q_scores(selev.SvB_MA, quadJet)

    if run_SvB and classifier_SvB_FeynNet is not None:
        is_kinematic_shift = bool(shift_name)
        if "SvB_FeynNet" not in selev.fields or is_kinematic_shift:
            tmp_mask_fn = (
                (selev.fourTag & quadJet[quadJet.selected][:, 0].SR)
                if (run_systematics or is_kinematic_shift)
                else np.full(len(selev), True)
            )
            compute_SvB_FeynNet(
                selev,
                tmp_mask_fn,
                SvB_FeynNet=classifier_SvB_FeynNet,
                doCheck=False,
            )

    return apply_FvT


def create_cand_jet_dijet_quadjet_ttHbb(
    selev,
    apply_FvT: bool = False,
    classifier_FvT=None,
    run_SvB: bool = False,
    run_systematics: bool = False,
    classifier_SvB=None,
    classifier_SvB_MA=None,
    classifier_SvB_FeynNet=None,
    processOutput=None,
    isRun3=False,
    include_lowptjets=False,
    label3b: str = "threeTag",
    weights: Weights = None,
    list_weight_names: list[str] = None,
    analysis_selections: ak.Array = None,
    cand_cfg: dict = None,
    pairing: str = "nominal",
    svb_binning=None,
    shift_name: str = None,
    isMC: bool = False,
):
    """Creates candidate jets, dijets, and quadjets for ttHbb analysis.

    pairing:
        'nominal' (default): 3 st/pt-sorted lead/subl pairings (_build_dijets_ttHbb/_build_quadjets_ttHbb).
        'can_ttH': 6 ordered canH/canTT pairings (_build_can_ttH_dijets/_build_can_ttH_quadjets).
    """
    selev = cand_jet_selection(selev, include_lowptjets, cand_cfg=cand_cfg)
    selev["v4j"] = selev.canJet.sum(axis=1)

    _compute_vbf_variables(selev, cand_cfg)

    if pairing == "nominal":
        diJet, diJetDr = _build_dijets_ttHbb(selev, cand_cfg, isRun3)
        quadJet = _build_quadjets_ttHbb(selev, diJet, diJetDr, cand_cfg, isRun3)
        del diJetDr

        _apply_ml_scores_ttHbb(
            selev, quadJet, apply_FvT, classifier_FvT,
            run_SvB, run_systematics, classifier_SvB, classifier_SvB_MA, classifier_SvB_FeynNet,
            weights, list_weight_names, analysis_selections, label3b,
            shift_name=shift_name,
            isMC=isMC,
        )

        _assign_output_vars_ttHbb(selev, diJet, quadJet, run_SvB, cand_cfg, svb_binning=svb_binning)
        del diJet, quadJet
        return selev

    if pairing != "can_ttH":
        raise ValueError(f"Unknown ttHbb pairing '{pairing}', expected 'can_ttH' or 'nominal'")

    diJet, diJetDr = _build_can_ttH_dijets(selev, cand_cfg, isRun3)
    quadJet = _build_can_ttH_quadjets(selev, diJet, diJetDr, cand_cfg, isRun3)   ### also runs _select_can_ttH_quadjet
    del diJetDr

    _apply_ml_scores_ttHbb(
        selev, quadJet, apply_FvT, classifier_FvT,
        run_SvB, run_systematics, classifier_SvB, classifier_SvB_MA, classifier_SvB_FeynNet,
        weights, list_weight_names, analysis_selections, label3b,
        shift_name=shift_name,
        isMC=isMC,
    )

    _assign_output_vars_can_ttH(selev, diJet, quadJet, run_SvB, cand_cfg, svb_binning=svb_binning)
    del diJet, quadJet

    return selev
