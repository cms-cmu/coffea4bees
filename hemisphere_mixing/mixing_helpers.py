import numpy as np
import awkward as ak
from coffea.nanoevents.methods import vector as v
import uproot
import yaml
import fsspec
ak.behavior.update(v.behavior)
import ast
import numba as nb
import numpy as np
from scipy.spatial import cKDTree  # "c" = C-optimized
from src.data_formats.root import Chunk, TreeReader
from coffea.nanoevents.methods import vector
from src.math_tools.random import Squares


@nb.njit(cache=True)
def _thrust_all_events_numba(px_flat, py_flat, offsets, n_steps):
    # Coarse transverse-thrust scan for every event in one compiled pass.
    # px_flat/py_flat are the jets of all events concatenated; offsets[e]:offsets[e+1]
    # delimits event e. Per-event math is identical to the old per-event kernel
    # (build |px*cos + py*sin|, sum over jets, argmax over angles) so results are
    # bit-for-bit unchanged — this just removes the Python-level per-event loop.
    n_events = len(offsets) - 1
    phis  = np.linspace(0.0, 2.0*np.pi, n_steps)
    cos_t = np.cos(phis)
    sin_t = np.sin(phis)

    out_phi = np.empty(n_events)
    out_nx  = np.empty(n_events); out_ny = np.empty(n_events)
    out_mx  = np.empty(n_events); out_my = np.empty(n_events)

    for e in range(n_events):
        start = offsets[e]; stop = offsets[e + 1]
        if stop == start:
            out_phi[e] = np.nan
            out_nx[e] = np.nan; out_ny[e] = np.nan
            out_mx[e] = np.nan; out_my[e] = np.nan
            continue

        px_i = px_flat[start:stop]
        py_i = py_flat[start:stop]
        proj = np.abs(px_i[:, None]*cos_t[None, :] + py_i[:, None]*sin_t[None, :])
        sums = proj.sum(axis=0)
        best_idx = np.argmax(sums)
        best_phi = phis[best_idx]

        out_phi[e] = best_phi
        out_nx[e] = np.cos(best_phi); out_ny[e] =  np.sin(best_phi)
        out_mx[e] = -np.sin(best_phi); out_my[e] = np.cos(best_phi)

    return out_phi, out_nx, out_ny, out_mx, out_my


def transverse_thrust_awkward_fast(p4, n_steps=720, refine_rounds=0, refine_factor=6):
    """
    Coarse transverse-thrust axis for jagged Momentum4D objects (e.g. events.Jet).

    n_steps: number of coarse angular steps (default 720 -> 0.5 degree granularity).
    refine_rounds/refine_factor: accepted for signature compatibility but unused
    (this "fast" path is coarse-only; see transverse_thrust_awkward for refinement).

    Vectorized over events: the per-event scan runs in a single numba pass over the
    flattened jets instead of a Python loop, with identical numerics.
    """
    px, py = p4.px, p4.py

    # Flatten jagged jets to 1D + per-event offsets for the numba kernel. Keep the
    # native float dtype (no cast) so the scan is bit-identical to the old path.
    counts  = ak.to_numpy(ak.num(px, axis=1)).astype(np.int64)
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    px_flat = np.ascontiguousarray(ak.to_numpy(ak.flatten(px, axis=1)))
    py_flat = np.ascontiguousarray(ak.to_numpy(ak.flatten(py, axis=1)))

    out_phi, out_nx, out_ny, out_mx, out_my = _thrust_all_events_numba(
        px_flat, py_flat, offsets, n_steps
    )

    # pack back into an Awkward array of records
    return ak.zip({
        "phi": out_phi,
        "axis": ak.zip({"nx": out_nx, "ny": out_ny}),
        "minor": ak.zip({"nx": out_mx, "ny": out_my}),
    })




def transverse_thrust_awkward(p4, n_steps=720, refine_rounds=0, refine_factor=6):
    """
    Fully Awkward-1.x–compatible computation of transverse thrust (T)
    and thrust minor (T_minor) for jagged Momentum4D objects.
    Works directly on e.g. events.Jet.

    n_steps number of coarse angular steps (default: 720->0.5 degree granularity)
    refine_rounds: how many times to zoom in around the best angle (optional)
    refine_factor: how much denser each refinement grid is
    """
    #if not (hasattr(p4, "px") and hasattr(p4, "py")):
    #    raise ValueError("Input must have Momentum4D behavior (with .px/.py).")

    px, py = p4.px, p4.py

    # Precompute angular grid
    phis = np.linspace(0.0, 2.0 * np.pi, num=n_steps, endpoint=False)
    cos_t = np.cos(phis)
    sin_t = np.sin(phis)

    # loop on events
    all_phi, all_nx, all_ny, all_mx, all_my = [], [], [], [], []
    for px_i, py_i in zip(px, py):
        # handle empty events
        if len(px_i) == 0:
            all_phi.append(np.nan)
            all_nx.append(np.nan); all_ny.append(np.nan)
            all_mx.append(np.nan); all_my.append(np.nan)
            continue

        pTi = np.hypot(px_i, py_i)

        # --- coarse scan ---
        proj = np.abs(px_i[:, None] * cos_t[None, :] + py_i[:, None] * sin_t[None, :])
        sums = np.sum(proj, axis=0)
        best_idx = int(np.argmax(sums))
        best_phi = phis[best_idx]
        best_sum = sums[best_idx]

        # --- optional refinement ---
        if refine_rounds > 0:
            window = 2.0 * np.pi / n_steps
            for _ in range(refine_rounds):
                half_w = 0.6 * window
                local_steps = max(24, refine_factor * 12)
                loc_phis = np.linspace(best_phi - half_w,
                                         best_phi + half_w,
                                         num=local_steps, endpoint=True)
                px_i = np.asarray(px_i)
                py_i = np.asarray(py_i)
                projL = np.abs(px_i[:, None] * np.cos(loc_phis)[None, :]
                               + py_i[:, None] * np.sin(loc_phis)[None, :]).sum(axis=0)
                best_phi = loc_phis[int(np.argmax(projL))]
                best_sum = np.max(projL)
                window *= 0.35
            best_phi = float(np.mod(best_phi, 2.0 * np.pi))

        # Axes
        nx, ny = np.cos(best_phi), np.sin(best_phi)
        mx, my = -ny, nx

        all_phi.append(best_phi)
        all_nx.append(nx); all_ny.append(ny)
        all_mx.append(mx); all_my.append(my)

    # pack back into an Awkward array of records
    return ak.zip({
        "phi": np.array(all_phi),
        "axis": ak.zip({"nx": np.array(all_nx), "ny": np.array(all_ny)}),
        "minor": ak.zip({"nx": np.array(all_mx), "ny": np.array(all_my)}),
    })


def split_hemispheres(p4, thrust):
    """
    Split per-event jets into 'aligned' and 'anti-aligned' hemispheres
    based on the transverse thrust axis.

    Parameters
    ----------
    p4 : ak.Array (Momentum4D)
        Jagged per-event jet four-vectors.
    thrust : ak.Array
        Output of transverse_thrust_awkward() for the same events.

    Returns
    -------
    aligned, anti : ak.Array, ak.Array
        Two jagged Momentum4D arrays with jets partitioned by hemisphere.
    """
    px, py = p4.px, p4.py
    nx, ny = thrust.axis.nx, thrust.axis.ny

    # Compute projection of each jet pT onto the thrust axis
    d = px * nx[:, None] + py * ny[:, None]

    # Masks
    aligned_mask = d >= 0
    anti_mask = ~aligned_mask

    aligned = p4[aligned_mask]
    anti = p4[anti_mask]

    return aligned, anti


def compute_hemi_vars(hemis):
    hemis_sumJet = hemis.Jet.sum(axis=1)
    hemis["pz"]  = hemis_sumJet.pz
    hemis["combinedMass"] = hemis_sumJet.mass

    cos_t = np.cos(hemis.thrust_phi)
    sin_t = np.sin(hemis.thrust_phi)

    hemis["sumPt_T"]       = ak.sum(np.abs(  hemis.Jet.px * cos_t + hemis.Jet.py * sin_t), axis=1)
    hemis["sumPt_T_minor"] = ak.sum(np.abs( -hemis.Jet.px * sin_t + hemis.Jet.py * cos_t), axis=1)
    return hemis


def boost_jets_along_z(jets, pz_target, pz_matched, E_matched):
    """
    Apply Lorentz boost along z to jets so their combined pz matches target.

    Parameters
    ----------
    jets : ak.Array
        Jagged array of jets with PtEtaPhiMLorentzVector behavior
    pz_target : ak.Array
        Target pz values (one per hemisphere), shape (n_hemis,)
    pz_matched : ak.Array
        Matched hemisphere pz values (one per hemisphere), shape (n_hemis,)
    E_matched : ak.Array
        Matched hemisphere energy values (one per hemisphere), shape (n_hemis,)

    Returns
    -------
    boosted_jets : ak.Array
        Jets with boosted 4-momenta, same structure as input
    delta_rapidity : ak.Array
        Rapidity shift applied (for diagnostics), shape (n_hemis,)
    """
    # Compute rapidity shift using exact formula: arcsinh(pz / M_T)
    # where M_T = sqrt(E^2 - pz^2) is the transverse mass of the matched hemisphere.
    # This gives exact pz matching after the boost (unlike the arctanh(pz/E) approximation,
    # which is only exact for massless objects).
    M_T             = np.sqrt(E_matched**2 - pz_matched**2)
    y_matched       = np.arcsinh(pz_matched / M_T)
    y_target_approx = np.arcsinh(pz_target  / M_T)

    delta_y = y_target_approx - y_matched

    # Boost velocity: beta_z = tanh(delta_y)
    beta_z = np.tanh(delta_y)

    # Create boost vector (0, 0, beta_z) for each hemisphere
    boost_vec = ak.zip(
        {
            "x": ak.zeros_like(beta_z),
            "y": ak.zeros_like(beta_z),
            "z": beta_z,
        },
        with_name="ThreeVector",
        behavior=vector.behavior,
    )

    # Apply boost to jets using coffea's built-in method
    # Need to broadcast boost_vec to match jet structure (one boost per hemisphere)
    boosted_jets = jets.boost(boost_vec)

    # Manually create pt, eta, phi, mass representation.
    # Use jets.mass (original mass) rather than boosted_jets.mass:
    # mass is Lorentz-invariant, so it is unchanged by the boost.
    # Recomputing it as sqrt(E^2 - |p|^2) after the boost causes NaN for
    # soft/forward jets where floating-point cancellation makes m^2 slightly negative.
    boosted_jets_cylind = ak.zip(
        {
            "pt": boosted_jets.pt,
            "eta": boosted_jets.eta,
            "phi": boosted_jets.phi,
            "mass": jets.mass,
        },
        with_name="PtEtaPhiMLorentzVector",
        behavior=vector.behavior,
    )

    # # Copy over other jet branches (btagScore, etc.) that aren't part of the 4-vector
    # for field in jets.fields:
    #     if field not in ["pt", "eta", "phi", "mass", "x", "y", "z", "t"]:
    #         boosted_jets_cylind[field] = jets[field]

    return boosted_jets_cylind, delta_y


def split_events_into_hemispheres(event, tagged_key="tagJet"):

    #
    #  Get Thrust axis
    #
    thrust = transverse_thrust_awkward_fast(event.Jet, n_steps=720, refine_rounds=2)

    #
    # Thin out unneeded branches from jets
    #
    jets = event.Jet
    drop = {"muonIdxG", "electronIdxG","NOTTHERE",'electronIdx1G', 'electronIdx2G','muonIdx1G', 'muonIdx2G'}
    keep = [f for f in jets.fields if f not in drop]

    # Field selection drops the __record__ name, so restore the Lorentz-vector
    # behavior. ak.with_name reattaches both the record name and behavior in one
    # step (no need to round-trip through ak.Array(layout, behavior=...)).
    thinned_jets = ak.with_name(jets[keep], "PtEtaPhiMLorentzVector", behavior=jets.behavior)

    #
    #  For outputs
    #
    jet_posHemi, jet_negHemi   = split_hemispheres(thinned_jets, thrust)


    #
    #  For mutltiplicity counting
    #
    tagJet_posHemi, tagJet_negHemi = split_hemispheres(event[tagged_key], thrust)
    selJet_posHemi, selJet_negHemi = split_hemispheres(event.selJet, thrust)


    #
    #  Create hemispere objects
    #
    pos_hemi = ak.zip({"thrust_phi": thrust.phi,
                       "event": event.event,
                       "run": event.run,
                       "luminosityBlock" : event.luminosityBlock,
                       "hemisphereId": np.full(len(event.run), +1),
                       "weight": event.weight,
                       "nSelJet": ak.num(selJet_posHemi, axis=1),
                       "nTagJet": ak.num(tagJet_posHemi, axis=1),
                       "nJet" : ak.num(jet_posHemi, axis=1),
                       "Jet": jet_posHemi,
                       },
                      depth_limit=1
                      )
    pos_hemi = compute_hemi_vars(pos_hemi)

    neg_hemi = ak.zip({"thrust_phi": thrust.phi,
                       "event": event.event,
                       "run" : event.run,
                       "luminosityBlock" : event.luminosityBlock,
                       "hemisphereId": np.full(len(event.run), -1),
                       "weight": event.weight,
                       "nSelJet": ak.num(selJet_negHemi, axis=1),
                       "nTagJet": ak.num(tagJet_negHemi, axis=1),
                       "nJet" : ak.num(jet_negHemi, axis=1),
                       "Jet": jet_negHemi,
                       },
                      depth_limit=1
                      )
    neg_hemi = compute_hemi_vars(neg_hemi)

    return pos_hemi, neg_hemi



def read_hemi_files(hemi_files_yaml, year, tree_name="Events", branch_list=None):

    # fsspec, not open(): this runs in the condor workers, and a roast publishes the library
    # registry to EOS (root://...) rather than into the checkout the workers are shipped.
    with fsspec.open(hemi_files_yaml, 'r') as f:
        hemi_library_data = yaml.safe_load(f)
        # print("Keys",hemi_library_data.keys())
        hemi_files = hemi_library_data[year]
        # print("Hemi files:", type(hemi_files), hemi_files)


    # Read with library="ak" so jagged jet branches come back as native awkward
    # arrays (not numpy object-dtype). This lets the matchers index them with a
    # vectorized gather (hemi_data["Jet_pt"][match_idx]) instead of the slow
    # per-chunk ak.from_iter conversion the object-dtype path required.
    source = f"{hemi_files}:{tree_name}" if isinstance(hemi_files, str) else {f: tree_name for f in hemi_files}

    batches = { var_name: [] for var_name in branch_list }
    for batch in uproot.iterate(
            source,
            branch_list,
            step_size=200_000,  # entries per chunk
            library="ak",
    ):
        for var_name in branch_list:
            batches[var_name].append(batch[var_name])

    hemi_vars = { var_name: ak.concatenate(batches[var_name]) for var_name in branch_list }
    print(f"\tread_hemi_files: Read n hemispheres: {len(hemi_vars[branch_list[0]])}")

    return hemi_vars


def get_filter(data, key, val, low_edge=False, high_edge=False):

    if low_edge and high_edge:
        this_filter = True
    elif low_edge:
        this_filter = (data[key] <= val)
    elif high_edge:
        this_filter = (data[key] >= val)
    else:
        this_filter = (data[key] == val)

    return this_filter




def iter_hemi_filters(hemi_ranges, hemi_data):
    """
    Iterate through (tag, sel, jet) bins and yield:
        (tag, sel, jet, mask, tag_filter, sel_filter, jet_filter)
    where jet = -1 indicates the special 'no jet bins' case.
    """
    # Use only POPULATED tag bins. A tag that passed the tag-count threshold but
    # whose sel sub-bins were all pruned ends up as an empty dict (e.g. tag=5).
    # If left in the key list it would be the last key and steal the `>=`
    # high_edge overflow, then get `continue`d — so every hemisphere with
    # nTagJet above the last populated tag is dropped instead of folding into it.
    # Filtering empties here puts the overflow back on the last populated tag, so
    # high-multiplicity hemispheres merge into the nearest populated bin.
    tag_keys = [t for t in hemi_ranges.keys() if hemi_ranges[t]]

    for itag, tag in enumerate(tag_keys):


        # Tag selection
        tag_filter = get_filter(
            hemi_data, "nTagJet", tag,
            low_edge=(itag == 0),
            high_edge=(itag == len(tag_keys) - 1)
        )

        # Selected-jet multiplicity loop
        sel_keys = list(hemi_ranges[tag].keys())
        for isel, sel in enumerate(sel_keys):

            sel_filter = get_filter(
                hemi_data, "nSelJet", sel,
                low_edge=(isel == 0),
                high_edge=(isel == len(sel_keys) - 1)
            )

            jet_bins = hemi_ranges[tag][sel]

            # Special case: no jet bins
            if not jet_bins:
                mask = tag_filter & sel_filter
                yield ( (tag, sel, -1), mask )
                continue

            # Jet loop
            for ijet, jet in enumerate(jet_bins):
                jet_filter = get_filter(
                    hemi_data, "nJet", jet,
                    low_edge=(ijet == 0),
                    high_edge=(ijet == len(jet_bins) - 1)
                )
                mask = tag_filter & sel_filter & jet_filter
                yield ( (tag, sel, jet), mask )


def get_hemispheres_data(mask, hemi_data, hemi_vars, hemi_stats=None):
    hemi_data_jet_bin = {}

    for var_name in hemi_vars:
        if hemi_stats and var_name in hemi_stats:
            this_var = hemi_stats[var_name]
            hemi_data_jet_bin[var_name] = (hemi_data[var_name][mask] - this_var["mean"]) / this_var["RMS"]
        else:
            hemi_data_jet_bin[var_name] = hemi_data[var_name][mask]
    return hemi_data_jet_bin


def get_grouped_hemispheres_data(hemi_ranges, hemi_data, hemi_vars, hemi_stats=None):
    grouped_hemi_data = {}

    for jet_mult_key, mask in iter_hemi_filters(hemi_ranges, hemi_data):

        _hemi_stats = hemi_stats[jet_mult_key] if hemi_stats else None
        grouped_hemi_data[jet_mult_key] = get_hemispheres_data(mask, hemi_data, hemi_vars, hemi_stats=_hemi_stats)


    return grouped_hemi_data




def convert_yaml_dict(raw_dict):
    output = {}
    for k, v in raw_dict.items():
        try:
            key = ast.literal_eval(k) if isinstance(k, str) else k
        except Exception:
            key = k  # leave as string if not a tuple

        #print(f"Key: {key} ({type(key)}) Value: {v} ({type(v)})")
        output[key] = convert_yaml_dict(v) if isinstance(v, dict) else v

    return output


def init_hemi_data(hemi_metadata_yaml, hemi_files_yaml, year, hemi_summary_vars, jet_branches, event_branches=["event", "run", "luminosityBlock", "thrust_phi", "hemisphereId", "weight"]):

    # Read in hemisphere library metadata (local path or root:// URL, see read_hemi_files)
    with fsspec.open(hemi_metadata_yaml, 'r') as f:
        hemi_stats_raw = yaml.safe_load(f)

    hemi_stats = convert_yaml_dict(hemi_stats_raw["hemi_summary_vars"])
    jet_ranges = convert_yaml_dict(hemi_stats_raw["jet_mult_ranges"])

    #
    #  Read in Hemisphere library data
    #
    branch_list = ["nJet", "nSelJet", "nTagJet"] + event_branches + hemi_summary_vars + jet_branches

    hemi_data = read_hemi_files(hemi_files_yaml, year, branch_list=branch_list)

    return hemi_data, jet_ranges, hemi_stats


def build_hemi_kdtrees(hemi_metadata_yaml, hemi_files_yaml, year, hemi_summary_vars, jet_branches):


    #
    #  Readin the hemisphere data
    #
    event_branches = ["event", "run", "luminosityBlock", "thrust_phi", "hemisphereId", "weight"]
    hemi_data, jet_ranges, hemi_stats = init_hemi_data(hemi_metadata_yaml, hemi_files_yaml, year, hemi_summary_vars, jet_branches, event_branches)

    #
    #  Group hemisphere data by jet multiplicity bins
    #
    grouped_hemi_data = get_grouped_hemispheres_data(jet_ranges, hemi_data, hemi_vars= event_branches + hemi_summary_vars + jet_branches, hemi_stats=hemi_stats)

    #
    #  Make the Kd-Trees
    #
    kd_trees = {}
    points   = {}
    for jet_mult_key in hemi_stats.keys():
        points  [jet_mult_key] = np.column_stack([ grouped_hemi_data[jet_mult_key][name] for name in hemi_summary_vars])
        kd_trees[jet_mult_key] = cKDTree(points[jet_mult_key])

    return kd_trees, points, jet_ranges, hemi_stats, grouped_hemi_data





def replace_hemis(*, all_hemis, hemi_kd_trees, hemi_stats, hemi_data, hemi_jet_ranges, hemi_summary_vars, jet_branches):

    mixed_hemis = []
    all_hemis["local_idx"] = ak.local_index(all_hemis, axis=0)

    #
    #  Loop on hemisphere multiplcity bins
    #
    for jet_mult_key, mask in iter_hemi_filters(hemi_jet_ranges, all_hemis):

        if np.sum(mask) < 1:
            continue

        subset_hemis = all_hemis[mask]

        #
        #  Prepare the hemisphere summary variable points for kd-tree query
        #
        subset_hemis_points = np.column_stack([ (subset_hemis[name] - hemi_stats[jet_mult_key][name]["mean"]) / hemi_stats[jet_mult_key][name]["RMS"] for name in hemi_summary_vars])

        #
        #  Get the nearest neighbor hemisphere from the kd-tree (multi-threaded query)
        #
        match_dist, match_idx = hemi_kd_trees[jet_mult_key].query(subset_hemis_points, k=1, workers=-1)

        #
        # Rotate Jets to match thrust axis
        #
        new_thrust = hemi_data[jet_mult_key]["thrust_phi"][match_idx]
        dphi = subset_hemis["thrust_phi"] - new_thrust

        # determine if we need to flip the hemispheres
        do_flip_hemi = (hemi_data[jet_mult_key]["hemisphereId"][match_idx]   * subset_hemis.hemisphereId) < 0
        dphi = ak.where(do_flip_hemi, dphi + np.pi, dphi)


        #
        #  Construct the new jets
        #
        new_Jets = ak.zip(
            {
                "pt":   hemi_data[jet_mult_key]["Jet_pt"]  [match_idx],
                "eta":  hemi_data[jet_mult_key]["Jet_eta"] [match_idx],
                "phi": (hemi_data[jet_mult_key]["Jet_phi"] [match_idx] + dphi[:, None] + np.pi) % (2 * np.pi) - np.pi,
                "mass": hemi_data[jet_mult_key]["Jet_mass"][match_idx],
            },
            with_name="PtEtaPhiMLorentzVector",
            behavior=vector.behavior,
        )

        # fill other jet branches
        for var_name in jet_branches:
            var_key = var_name.replace("Jet_", "")
            if var_key in ["pt", "eta", "phi", "mass"]:
                continue
            new_Jets[var_key] = hemi_data[jet_mult_key][var_name][match_idx]

        # fill event data
        subset_hemis_new = ak.zip({"thrust_phi":       hemi_data[jet_mult_key]["thrust_phi"]     [match_idx],
                                   "event":            hemi_data[jet_mult_key]["event"]          [match_idx],
                                   "run":              hemi_data[jet_mult_key]["run"]            [match_idx],
                                   "luminosityBlock" : hemi_data[jet_mult_key]["luminosityBlock"][match_idx],
                                   "hemisphereId":     hemi_data[jet_mult_key]["hemisphereId"]   [match_idx],
                                   "weight":           hemi_data[jet_mult_key]["weight"]         [match_idx],
                                   "nSelJet":          subset_hemis["nSelJet"],
                                   "nTagJet":          subset_hemis["nTagJet"],
                                   "nJet" :            ak.num(new_Jets, axis=1),
                                   "Jet":              new_Jets,
                                   "match_dist":       ak.Array(match_dist),
                                   "local_idx":        subset_hemis["local_idx"],
                                   },
                                  depth_limit=1
                                  )

        mixed_hemis.append(subset_hemis_new)

    if len(mixed_hemis) == 0:
        return all_hemis

    all_hemis_new = ak.concatenate(mixed_hemis, axis=0)
    sort_idx = ak.argsort(all_hemis_new.local_idx)
    return all_hemis_new[sort_idx]



def replace_hemis_load_kdTrees(*, all_hemis, hemi_stats, hemi_data, hemi_jet_ranges, hemi_summary_vars, jet_branches, use_boost_corrected_matching=False, event_branches=["event", "run", "luminosityBlock", "thrust_phi", "hemisphereId", "weight"]):

    mixed_hemis = []
    all_hemis["local_idx"] = ak.local_index(all_hemis, axis=0)

    #
    #  Loop on hemisphere multiplcity bins
    #
    if "_kd_trees" not in hemi_data:
        hemi_data["_kd_trees"] = {}

    for (jet_mult_key, mask_3b), (jet_mult_key_4b, mask_4b) in zip(iter_hemi_filters(hemi_jet_ranges, all_hemis),
                                                                   iter_hemi_filters(hemi_jet_ranges, hemi_data)):

        if np.sum(mask_3b) < 1:
            continue

        subset_hemis = all_hemis[mask_3b]

        #
        #  Prepare the hemisphere summary variable points for kd-tree query
        #
        subset_hemis_points = np.column_stack([ (subset_hemis[name] - hemi_stats[jet_mult_key][name]["mean"]) / hemi_stats[jet_mult_key][name]["RMS"] for name in hemi_summary_vars])

        # Check for NaN values
        has_bad_values = np.any(~np.isfinite(subset_hemis_points))
        if has_bad_values:
            print(f"Warning: Found bad values in subset_hemis_points for {jet_mult_key}! Replacing with 0.\n")
            subset_hemis_points = np.nan_to_num(subset_hemis_points, nan=0.0)

        #
        #  Get or build cached KD-tree for this multiplicity bin
        #
        if jet_mult_key not in hemi_data["_kd_trees"]:
            load_vars = event_branches + hemi_summary_vars + jet_branches
            if use_boost_corrected_matching and "pz" not in hemi_summary_vars:
                load_vars = load_vars + ["pz"]

            hemi_lib_data = get_hemispheres_data(mask_4b, hemi_data, load_vars, hemi_stats=hemi_stats[jet_mult_key])
            hemi_lib_points = np.column_stack([ hemi_lib_data[name] for name in hemi_summary_vars])

            if np.any(~np.isfinite(hemi_lib_points)):
                print(f"Warning: Found bad values in hemi_lib_points for {jet_mult_key}! Filtering rows.\n")
                hemi_lib_points = hemi_lib_points[~np.any(np.isnan(hemi_lib_points), axis=1)]

            kd_tree = cKDTree(hemi_lib_points)
            hemi_data["_kd_trees"][jet_mult_key] = (kd_tree, hemi_lib_data)
        else:
            kd_tree, hemi_lib_data = hemi_data["_kd_trees"][jet_mult_key]

        match_dist, match_idx = kd_tree.query(subset_hemis_points, k=1, workers=-1)

        #
        # Rotate Jets to match thrust axis
        #
        new_thrust = hemi_lib_data["thrust_phi"][match_idx]
        dphi = subset_hemis["thrust_phi"] - new_thrust

        # determine if we need to flip the hemispheres
        do_flip_hemi = (hemi_lib_data["hemisphereId"][match_idx]   * subset_hemis.hemisphereId) < 0
        dphi = ak.where(do_flip_hemi, dphi + np.pi, dphi)


        #
        #  Construct the new jets
        #
        new_Jets = ak.zip(
            {
                "pt":   hemi_lib_data["Jet_pt"]  [match_idx],
                "eta":  hemi_lib_data["Jet_eta"] [match_idx],
                "phi": (hemi_lib_data["Jet_phi"] [match_idx] + dphi[:, None] + np.pi) % (2 * np.pi) - np.pi,
                "mass": hemi_lib_data["Jet_mass"][match_idx],
            },
            with_name="PtEtaPhiMLorentzVector",
            behavior=vector.behavior,
        )

        #
        # Apply boost correction if enabled
        #
        if use_boost_corrected_matching:
            # Get target hemisphere pz (from 3-tag event being processed)
            pz_target = subset_hemis["pz"]

            # Get matched hemisphere pz (from library, unnormalized)
            # Note: hemi_lib_data["pz"] is normalized, need to get raw value from hemi_data
            pz_matched_normalized = hemi_lib_data["pz"][match_idx]
            pz_matched = pz_matched_normalized * hemi_stats[jet_mult_key]["pz"]["RMS"] + hemi_stats[jet_mult_key]["pz"]["mean"]

            # Compute matched hemisphere energy from summed jets
            matched_hemi_sum = new_Jets.sum(axis=1)
            E_matched = matched_hemi_sum.energy

            # Apply boost
            new_Jets, delta_rapidity = boost_jets_along_z(new_Jets, pz_target, pz_matched, E_matched)
        else:
            delta_rapidity = np.zeros(len(subset_hemis))


        # fill other jet branches
        for var_name in jet_branches:
            var_key = var_name.replace("Jet_", "")
            if var_key in ["pt", "eta", "phi", "mass"]:
                continue
            new_Jets[var_key] = hemi_lib_data[var_name][match_idx]


        # fill event data
        subset_hemis_new = ak.zip({"thrust_phi":       hemi_lib_data["thrust_phi"]     [match_idx],
                                   "event":            hemi_lib_data["event"]          [match_idx],
                                   "run":              hemi_lib_data["run"]            [match_idx],
                                   "luminosityBlock" : hemi_lib_data["luminosityBlock"][match_idx],
                                   "hemisphereId":     hemi_lib_data["hemisphereId"]   [match_idx],
                                   "weight":           hemi_lib_data["weight"]         [match_idx],
                                   "nSelJet":          subset_hemis["nSelJet"],
                                   "nTagJet":          subset_hemis["nTagJet"],
                                   "nJet" :            ak.num(new_Jets, axis=1),
                                   "Jet":              new_Jets,
                                   "match_dist":       ak.Array(match_dist),
                                   "delta_rapidity":   ak.Array(delta_rapidity),
                                   "local_idx":        subset_hemis["local_idx"],
                                   },
                                  depth_limit=1
                                  )

        mixed_hemis.append(subset_hemis_new)

    if len(mixed_hemis) == 0:
        return all_hemis

    all_hemis_new = ak.concatenate(mixed_hemis, axis=0)
    sort_idx = ak.argsort(all_hemis_new.local_idx)
    return all_hemis_new[sort_idx]


def _full_lib_data(rec, hemi_data, hemi_stats, event_branches, hemi_summary_vars, jet_branches,
                   use_boost_corrected_matching):
    """The full library payload (jets + summary) of one jet-multiplicity bin, cached in hemi_data."""
    cache = hemi_data.setdefault("_full_lib_data", {})
    if rec["jet_mult_key"] not in cache:
        load_vars_full = list(event_branches) + list(hemi_summary_vars) + list(jet_branches)
        if use_boost_corrected_matching and "pz" not in hemi_summary_vars:
            load_vars_full = load_vars_full + ["pz"]
        cache[rec["jet_mult_key"]] = get_hemispheres_data(
            rec["mask_4b"], hemi_data, load_vars_full, hemi_stats=hemi_stats[rec["jet_mult_key"]]
        )
    return cache[rec["jet_mult_key"]]


def replace_hemis_topk_kdTrees(
    *,
    all_hemis,
    hemi_stats,
    hemi_data,
    hemi_jet_ranges,
    hemi_summary_vars,
    jet_branches,
    k_neighbors=10,
    default_rank=0,
    collision_mode="retry",
    use_boost_corrected_matching=False,
    event_branches=["event", "run", "luminosityBlock", "thrust_phi", "hemisphereId", "weight"],
    exclude_source_event=False,
    rank_selection="fixed",
    k_random=None,
    mixing_seed=0,
    boost_acceptance_eta=None,
):
    """Top-K kd-tree matcher with per-hemi rank selection.

    Parallel implementation to replace_hemis_load_kdTrees. Queries the top-K
    nearest neighbors per hemi, then chooses a rank per hemi based on
    `collision_mode`. `default_rank` is either an int (same rank for both
    pos and neg hemis) or a (rp, rn) pair (independent per side); the pair
    form expands the available "alternative datasets" from K to K^2 for
    multi-rank dataset expansion runs.

    - "ignore": every hemi uses its configured default rank.
    - "drop":   pos/neg pairs whose default-rank library hemis come from the
       same source event are flagged in kept_event_mask=False.
    - "retry":  for colliding pairs, search (rp, rn) in
       [rp_default..K-1] x [rn_default..K-1] for the smallest-distance
       non-colliding pair; if none, kept=False.

    `exclude_source_event`: library hemis from the hemi's own event (same run, lumi, event) are
    never candidates. Needed when the mixed events are themselves in the library (4b mixing):
    otherwise each hemi's nearest neighbour is itself and the "mixed" event is the original.
    The veto covers both of the source event's hemis.

    `rank_selection="random"`: each hemi's rank is drawn uniformly from [0, k_random) with a
    counter-based RNG keyed on `mixing_seed` (counters: event, run, lumi; separate streams for the
    pos and neg sides), so different seeds give exchangeable samples. default_rank is ignored.
    Collisions: "retry" takes the smallest-distance non-colliding pair within [0, k_random)^2,
    "drop" drops the event.

    `boost_acceptance_eta` (with use_boost_corrected_matching): a candidate is only usable if the z
    boost leaves the set of its jets inside |eta| <= boost_acceptance_eta unchanged -- no jet pushed
    out of (or pulled into) the tracker acceptance. Without it the boost moved ~4.5% of tagged jets
    beyond |eta| 2.4 and ~15% of 4b-mixed events lost a tag. Unusable candidates are skipped exactly
    like vetoed ones: fixed rank -> the smallest-distance usable pair from default_rank on, random ->
    uniform among the usable ranks in [0, k_random), none usable -> the event is dropped.

    Returns
    -------
    all_hemis_new : ak.Array
        Length 2*n_event record array, one row per input hemi (pos then neg
        block, mirroring legacy). Same fields as legacy + `match_rank`.
    kept_event_mask : np.ndarray of bool, shape (n_event,)
        False for events whose pos/neg collision could not be resolved within K.
        Caller is responsible for filtering selev / pos_hemi / etc.
    """
    if k_neighbors < 1:
        raise ValueError(f"k_neighbors must be >= 1, got {k_neighbors}")
    if isinstance(default_rank, (tuple, list)):
        if len(default_rank) != 2:
            raise ValueError(f"default_rank as a sequence must have length 2 (rp, rn); got {default_rank!r}")
        rp_default, rn_default = int(default_rank[0]), int(default_rank[1])
    else:
        rp_default = rn_default = int(default_rank)
    if not (0 <= rp_default < k_neighbors and 0 <= rn_default < k_neighbors):
        raise ValueError(f"default_rank ({default_rank}) entries must be in [0, k_neighbors={k_neighbors})")
    if collision_mode not in ("ignore", "drop", "retry"):
        raise ValueError(f"collision_mode must be one of ignore/drop/retry, got {collision_mode!r}")
    if rank_selection not in ("fixed", "random"):
        raise ValueError(f"rank_selection must be 'fixed' or 'random', got {rank_selection!r}")
    if rank_selection == "random":
        k_random = k_neighbors if k_random is None else int(k_random)
        if not (1 <= k_random <= k_neighbors):
            raise ValueError(f"k_random ({k_random}) must be in [1, k_neighbors={k_neighbors}]")

    all_hemis = ak.with_field(all_hemis, ak.local_index(all_hemis, axis=0), "local_idx")

    K = k_neighbors
    N = len(all_hemis)
    if N % 2 != 0:
        raise ValueError(f"all_hemis length must be 2*n_event (got {N}); expecting concat of pos+neg.")
    n_event = N // 2

    # A chunk with no selected events (all_hemis empty) has nothing to mix: return it unchanged rather
    # than raising "no jet_mult bins fired" below. Smaller chunks make this reachable -- with 25k-event
    # chunks, 6 of 4,052 2025 chunks selected no events and failed the M.2 integrity check
    # (mixeddata_run3_2025_20261016_daa12d2-1f6f43d).
    if N == 0:
        return all_hemis, np.ones(0, dtype=bool)

    # ─── Stage 1: per-bin top-K query (no jet fetch) ──────────────────────
    bin_records = []

    if "_topk_kd_trees" not in hemi_data:
        hemi_data["_topk_kd_trees"] = {}

    for (jet_mult_key, mask_3b), (jet_mult_key_4b, mask_4b) in zip(
            iter_hemi_filters(hemi_jet_ranges, all_hemis),
            iter_hemi_filters(hemi_jet_ranges, hemi_data)):

        if np.sum(mask_3b) < 1:
            continue

        subset_hemis = all_hemis[mask_3b]
        subset_hemis_points = np.column_stack([
            (subset_hemis[name] - hemi_stats[jet_mult_key][name]["mean"]) / hemi_stats[jet_mult_key][name]["RMS"]
            for name in hemi_summary_vars
        ])

        if np.any(~np.isfinite(subset_hemis_points)):
            print(f"Warning (topk): bad values in subset_hemis_points for {jet_mult_key}; replacing with 0.")
            subset_hemis_points = np.nan_to_num(subset_hemis_points, nan=0.0)

        # Stage-1 only needs summary fields; jet branches deferred to Stage 3.
        if jet_mult_key not in hemi_data["_topk_kd_trees"]:
            load_vars_summary = list(event_branches) + list(hemi_summary_vars)
            if use_boost_corrected_matching and "pz" not in hemi_summary_vars:
                load_vars_summary = load_vars_summary + ["pz"]

            hemi_lib_data_summary = get_hemispheres_data(
                mask_4b, hemi_data, load_vars_summary, hemi_stats=hemi_stats[jet_mult_key]
            )
            hemi_lib_points = np.column_stack([hemi_lib_data_summary[name] for name in hemi_summary_vars])

            if np.any(~np.isfinite(hemi_lib_points)):
                print(f"Warning (topk): bad values in hemi_lib_points for {jet_mult_key}; filtering rows.")
                hemi_lib_points = hemi_lib_points[~np.any(np.isnan(hemi_lib_points), axis=1)]

            kd_tree = cKDTree(hemi_lib_points)
            hemi_data["_topk_kd_trees"][jet_mult_key] = (kd_tree, hemi_lib_data_summary, len(hemi_lib_points))
        else:
            kd_tree, hemi_lib_data_summary, n_points = hemi_data["_topk_kd_trees"][jet_mult_key]

        # cap K at library size; pad later so per-hemi shape stays (N, K).
        n_lib = len(hemi_lib_data_summary[hemi_summary_vars[0]])
        # With the source-event veto, ask for 2 more: a library event contributes at most two hemis.
        K_query = min(K + 2 if exclude_source_event else K, n_lib)
        match_dist, match_idx = kd_tree.query(subset_hemis_points, k=K_query, workers=-1)

        if K_query == 1:
            match_dist = match_dist[:, None]
            match_idx = match_idx[:, None]

        K_eff = min(K, K_query)
        if exclude_source_event:
            veto = (
                (np.asarray(hemi_lib_data_summary["event"])[match_idx]           == ak.to_numpy(subset_hemis["event"])[:, None])
                & (np.asarray(hemi_lib_data_summary["run"])[match_idx]             == ak.to_numpy(subset_hemis["run"])[:, None])
                & (np.asarray(hemi_lib_data_summary["luminosityBlock"])[match_idx] == ak.to_numpy(subset_hemis["luminosityBlock"])[:, None])
            )
            # stable sort puts the allowed candidates first, in distance order; keep K of them
            order = np.argsort(veto, axis=1, kind="stable")[:, :K_eff]
            match_idx  = np.take_along_axis(match_idx,  order, axis=1)
            match_dist = np.take_along_axis(match_dist, order, axis=1)
            # only possible for a library with <= K+2 hemis in this bin: never pick those
            match_dist = np.where(np.take_along_axis(veto, order, axis=1), np.inf, match_dist)
        if K_eff < K:
            pad_d = np.tile(match_dist[:, -1:], (1, K - K_eff))
            pad_i = np.tile(match_idx[:, -1:], (1, K - K_eff))
            match_dist = np.concatenate([match_dist, pad_d], axis=1)
            match_idx = np.concatenate([match_idx, pad_i], axis=1)

        bin_records.append({
            "jet_mult_key": jet_mult_key,
            "mask_3b": mask_3b,
            "mask_4b": mask_4b,
            "subset_hemis": subset_hemis,
            "match_idx": match_idx,
            "match_dist": match_dist,
            "lib_event": np.asarray(hemi_lib_data_summary["event"])[match_idx],
            "lib_run":   np.asarray(hemi_lib_data_summary["run"])[match_idx],
            "lib_lumi":  np.asarray(hemi_lib_data_summary["luminosityBlock"])[match_idx],
        })

    if not bin_records:
        raise RuntimeError("replace_hemis_topk_kdTrees: no jet_mult bins fired (empty all_hemis or hemi_jet_ranges miss).")

    # ─── Scatter per-bin top-K identities into per-hemi arrays ────────────
    lib_event_per_hemi  = np.zeros((N, K), dtype=np.int64)
    lib_run_per_hemi    = np.zeros((N, K), dtype=np.int64)
    lib_lumi_per_hemi   = np.zeros((N, K), dtype=np.int64)
    match_dist_per_hemi = np.full((N, K), np.inf, dtype=np.float64)

    for rec in bin_records:
        m = np.asarray(rec["mask_3b"])
        lib_event_per_hemi[m]  = rec["lib_event"]
        lib_run_per_hemi[m]    = rec["lib_run"]
        lib_lumi_per_hemi[m]   = rec["lib_lumi"]
        match_dist_per_hemi[m] = rec["match_dist"]

    # ─── Stage 1b: boost acceptance of every candidate ────────────────────
    check_acceptance = bool(use_boost_corrected_matching and boost_acceptance_eta is not None)
    usable_per_hemi = np.ones((N, K), dtype=bool)
    if check_acceptance:
        eta_max = float(boost_acceptance_eta)
        for rec in bin_records:
            m = np.asarray(rec["mask_3b"])
            lib = _full_lib_data(rec, hemi_data, hemi_stats, event_branches, hemi_summary_vars,
                                 jet_branches, use_boost_corrected_matching)
            stats_pz = hemi_stats[rec["jet_mult_key"]]["pz"]
            pz_target = rec["subset_hemis"]["pz"]
            usable = np.ones(rec["match_idx"].shape, dtype=bool)
            for k in range(rec["match_idx"].shape[1]):
                idx = rec["match_idx"][:, k]
                jets = ak.zip({"pt": lib["Jet_pt"][idx], "eta": lib["Jet_eta"][idx],
                               "phi": lib["Jet_phi"][idx], "mass": lib["Jet_mass"][idx]},
                              with_name="PtEtaPhiMLorentzVector", behavior=vector.behavior)
                pz_matched = lib["pz"][idx] * stats_pz["RMS"] + stats_pz["mean"]
                boosted, _ = boost_jets_along_z(jets, pz_target, pz_matched, jets.sum(axis=1).energy)
                before = np.abs(jets.eta) <= eta_max
                after = np.abs(boosted.eta) <= eta_max
                usable[:, k] = ak.to_numpy(ak.all(before == after, axis=1))
            usable_per_hemi[m] = usable

    # ─── Stage 2: pick rank per hemi ──────────────────────────────────────
    chosen_rank = np.empty(N, dtype=np.int32)
    if rank_selection == "random":
        # one uniform per hemi, keyed on the seed; pos and neg sides are separate streams
        src_event = ak.to_numpy(all_hemis["event"])
        src_run   = ak.to_numpy(all_hemis["run"])
        src_lumi  = ak.to_numpy(all_hemis["luminosityBlock"])
        counter = np.empty((N, 2), dtype=np.uint64)
        counter[:, 0] = np.asarray(src_event).astype(np.int64).view(np.uint64)
        counter[:, 1] = np.asarray(src_run).astype(np.uint32).astype(np.uint64) << np.uint64(32)
        counter[:, 1] |= np.asarray(src_lumi).astype(np.uint32).astype(np.uint64)
        # uniform among the usable ranks of the pool (all of them without the acceptance check)
        pool = usable_per_hemi[:, :k_random] & np.isfinite(match_dist_per_hemi[:, :k_random])
        n_pool = pool.sum(axis=1)
        for side, sl in (("pos", slice(0, n_event)), ("neg", slice(n_event, N))):
            rng = Squares("hemi_mixing_rank", int(mixing_seed), side)
            u = rng.uniform(counter[sl], low=0, high=1.0)
            if not check_acceptance:
                chosen_rank[sl] = np.minimum((u * k_random).astype(np.int32), k_random - 1)
                continue
            target = np.minimum((u * n_pool[sl]).astype(np.int64), np.maximum(n_pool[sl] - 1, 0))
            # the target-th usable rank (0-based); hemis with an empty pool keep rank 0 and are retried
            chosen_rank[sl] = np.argmax(np.cumsum(pool[sl], axis=1) > target[:, None], axis=1)
        rank_lo_p = rank_lo_n = 0
        rank_hi = k_random
    else:
        chosen_rank[:n_event] = rp_default
        chosen_rank[n_event:] = rn_default
        rank_lo_p, rank_lo_n = rp_default, rn_default
        rank_hi = K
    kept_event_mask = np.ones(n_event, dtype=bool)
    # Candidates removed by the source-event veto carry infinite distance and are never chosen;
    # candidates the boost would move across the acceptance edge are never chosen either.
    check_finite = exclude_source_event or check_acceptance
    if check_acceptance:
        match_dist_per_hemi = np.where(usable_per_hemi, match_dist_per_hemi, np.inf)

    if collision_mode != "ignore" or check_finite:
        pos_e = lib_event_per_hemi[:n_event]; neg_e = lib_event_per_hemi[n_event:]
        pos_r = lib_run_per_hemi[:n_event];   neg_r = lib_run_per_hemi[n_event:]
        pos_l = lib_lumi_per_hemi[:n_event];  neg_l = lib_lumi_per_hemi[n_event:]
        pos_d = match_dist_per_hemi[:n_event]; neg_d = match_dist_per_hemi[n_event:]
        ev = np.arange(n_event)
        rp_c, rn_c = chosen_rank[:n_event], chosen_rank[n_event:]

        if collision_mode != "ignore":
            collision = (
                (pos_e[ev, rp_c] == neg_e[ev, rn_c])
                & (pos_r[ev, rp_c] == neg_r[ev, rn_c])
                & (pos_l[ev, rp_c] == neg_l[ev, rn_c])
            )
        else:
            collision = np.zeros(n_event, dtype=bool)
        bad = collision.copy()
        if check_finite:
            bad |= ~(np.isfinite(pos_d[ev, rp_c]) & np.isfinite(neg_d[ev, rn_c]))

        if collision_mode == "drop":
            kept_event_mask = ~bad
        elif collision_mode == "ignore":
            kept_event_mask = ~bad          # only the non-finite (vetoed) picks
        else:  # retry
            coll_idx = np.where(bad)[0]
            for i in coll_idx:
                best = None  # (sum_dist, rp, rn)
                for rp in range(rank_lo_p, rank_hi):
                    pe, pr, pl = pos_e[i, rp], pos_r[i, rp], pos_l[i, rp]
                    pd = pos_d[i, rp]
                    for rn in range(rank_lo_n, rank_hi):
                        if pe == neg_e[i, rn] and pr == neg_r[i, rn] and pl == neg_l[i, rn]:
                            continue
                        d = pd + neg_d[i, rn]
                        if check_finite and not np.isfinite(d):
                            continue
                        if best is None or d < best[0]:
                            best = (d, rp, rn)
                if best is None:
                    kept_event_mask[i] = False
                else:
                    chosen_rank[i] = best[1]
                    chosen_rank[n_event + i] = best[2]

    # ─── Stage 3: build matched hemis at chosen rank ──────────────────────
    mixed_hemis = []
    if "_full_lib_data" not in hemi_data:
        hemi_data["_full_lib_data"] = {}

    for rec in bin_records:
        m = np.asarray(rec["mask_3b"])
        subset_hemis      = rec["subset_hemis"]
        chosen_rank_sub   = chosen_rank[m]
        match_idx_sub     = rec["match_idx"]
        match_dist_sub    = rec["match_dist"]

        match_idx_chosen  = np.take_along_axis(match_idx_sub,  chosen_rank_sub[:, None], axis=1).reshape(-1)
        match_dist_chosen = np.take_along_axis(match_dist_sub, chosen_rank_sub[:, None], axis=1).reshape(-1)

        # Now fetch full library payload (jets + summary) for this bin.
        hemi_lib_data = _full_lib_data(rec, hemi_data, hemi_stats, event_branches, hemi_summary_vars,
                                       jet_branches, use_boost_corrected_matching)

        new_thrust = hemi_lib_data["thrust_phi"][match_idx_chosen]
        dphi = subset_hemis["thrust_phi"] - new_thrust
        do_flip_hemi = (hemi_lib_data["hemisphereId"][match_idx_chosen] * subset_hemis.hemisphereId) < 0
        dphi = ak.where(do_flip_hemi, dphi + np.pi, dphi)

        new_Jets = ak.zip(
            {
                "pt":   hemi_lib_data["Jet_pt"]  [match_idx_chosen],
                "eta":  hemi_lib_data["Jet_eta"] [match_idx_chosen],
                "phi": (hemi_lib_data["Jet_phi"] [match_idx_chosen] + dphi[:, None] + np.pi) % (2 * np.pi) - np.pi,
                "mass": hemi_lib_data["Jet_mass"][match_idx_chosen],
            },
            with_name="PtEtaPhiMLorentzVector",
            behavior=vector.behavior,
        )

        if use_boost_corrected_matching:
            pz_target = subset_hemis["pz"]
            pz_matched_normalized = hemi_lib_data["pz"][match_idx_chosen]
            pz_matched = pz_matched_normalized * hemi_stats[rec["jet_mult_key"]]["pz"]["RMS"] + hemi_stats[rec["jet_mult_key"]]["pz"]["mean"]
            E_matched = new_Jets.sum(axis=1).energy
            new_Jets, delta_rapidity = boost_jets_along_z(new_Jets, pz_target, pz_matched, E_matched)
        else:
            delta_rapidity = np.zeros(len(subset_hemis))

        for var_name in jet_branches:
            var_key = var_name.replace("Jet_", "")
            if var_key in ["pt", "eta", "phi", "mass"]:
                continue
            new_Jets[var_key] = hemi_lib_data[var_name][match_idx_chosen]

        subset_hemis_new = ak.zip(
            {
                "thrust_phi":      hemi_lib_data["thrust_phi"]     [match_idx_chosen],
                "event":           hemi_lib_data["event"]          [match_idx_chosen],
                "run":             hemi_lib_data["run"]            [match_idx_chosen],
                "luminosityBlock": hemi_lib_data["luminosityBlock"][match_idx_chosen],
                "hemisphereId":    hemi_lib_data["hemisphereId"]   [match_idx_chosen],
                "weight":          hemi_lib_data["weight"]         [match_idx_chosen],
                "nSelJet":         subset_hemis["nSelJet"],
                "nTagJet":         subset_hemis["nTagJet"],
                "nJet":            ak.num(new_Jets, axis=1),
                "Jet":             new_Jets,
                "match_dist":      ak.Array(match_dist_chosen),
                "match_rank":      ak.Array(chosen_rank_sub.astype(np.uint8)),
                "delta_rapidity":  ak.Array(delta_rapidity),
                "local_idx":       subset_hemis["local_idx"],
            },
            depth_limit=1,
        )

        mixed_hemis.append(subset_hemis_new)

    all_hemis_new = ak.concatenate(mixed_hemis, axis=0)
    sort_idx = ak.argsort(all_hemis_new.local_idx)
    all_hemis_new = all_hemis_new[sort_idx]

    return all_hemis_new, kept_event_mask


def assign_mixed_subsamples(event, n_subsamples=16, partition="cyclic"):
    """Put each mixed event (pseudo-tag weight w) in unweighted subsamples pass_mixedSubSample_v<v>:
    one per-event uniform u picks one of the event's n = floor(1/w) slots [m*w, (m+1)*w) (none if
    u >= n*w), and every subsample keeps the event with probability w. When N*w > 1 an event must
    enter about N*w subsamples; `partition` decides which:

    - "cyclic" (default, as in all productions so far): subsample v uses slot v for (v+1)*w <= 1,
      else slot (event + v) mod n. The copies of an event go to subsamples spaced by n, and since w
      takes only a few values (it depends on the jet multiplicity) the same pairs of subsamples
      share all the duplicates: block-like overlaps up to ~30% for a ~7% mean.
    - "permuted": subsample v uses slot rank_e(v) mod n, with rank_e a per-event random permutation
      of the N labels (seeded by the event number). Same keep probability w per subsample and the
      same (minimal) number of copies per event, but the duplicates land on random pairs, so every
      pair of subsamples shares about the mean fraction. Events with N*w <= 1 stay disjoint.
    """
    if partition not in ("cyclic", "permuted"):
        raise ValueError(f"partition must be 'cyclic' or 'permuted', got {partition!r}")

    # Get Random Numbers uniform 0 - 1 for each event
    rng       = Squares("subsample_mixed_data")
    counter   = event.event
    rand_vals = rng.uniform(counter, low=0, high=1.0)

    w = ak.to_numpy(event.pseudoTagWeight)
    n_valid_slices = np.maximum(np.floor(1.0 / np.maximum(w, 1e-12)), 1).astype(np.int64)

    if partition == "permuted":
        ev = ak.to_numpy(event.event).astype(np.uint64)
        ctrs = ev[:, None] * np.uint64(n_subsamples) + np.arange(n_subsamples, dtype=np.uint64)[None, :]
        keys = Squares("subsample_mixed_data_permutation").uniform(ctrs.ravel()).reshape(ctrs.shape)
        rank = np.argsort(np.argsort(keys, axis=1), axis=1)          # rank_e(v): a permutation of 0..N-1
        slot = rank % n_valid_slices[:, None]
        u = ak.to_numpy(rand_vals)
        for mixed_sub_sample in range(n_subsamples):
            lo = slot[:, mixed_sub_sample] * w
            event[f"pass_mixedSubSample_v{mixed_sub_sample}"] = (u > lo) & (u < lo + w)
        return

    for mixed_sub_sample in range(n_subsamples):

        # Set upper and lower limits based on pseudoTagWeight
        upperLimit = ((mixed_sub_sample+1) * event.pseudoTagWeight)
        lowerLimit = ( mixed_sub_sample    * event.pseudoTagWeight);

        # Handle overflow cases: when (v+1)*w > 1, reuse one of the event's floor(1/w) VALID slices
        # [m*w, (m+1)*w) inside [0, 1). The index used to be `% 9`, fixed: for w > 1/9 some of those
        # nine slices lie above 1, the event could never land there, and high-v subsamples lost high
        # jet-multiplicity (large-w) events -- unequal sizes (Run 3: v0-v3 2.02 M, v6-v15 1.77 M) and
        # a composition bias. With floor(1/w) every subsample keeps every event with probability w.
        overflow = upperLimit > 1.0
        overflow_sub_sample_index = (ak.to_numpy(event.event).astype(np.int64) + mixed_sub_sample) % n_valid_slices
        upperLimit = ak.where( overflow, ((overflow_sub_sample_index + 1) * event.pseudoTagWeight), upperLimit )
        lowerLimit = ak.where( overflow, ((overflow_sub_sample_index    ) * event.pseudoTagWeight), lowerLimit )

        pass_subsample = ( (rand_vals > lowerLimit) & (rand_vals < upperLimit) )
        event[f"pass_mixedSubSample_v{mixed_sub_sample}"] = pass_subsample


def update_pseudoTagWeight_of_mixed_data(event, JCM):

    event["Jet_untagged_loose"] = event.Jet[event.Jet.selected & ~event.Jet.tagged_loose]
    # num_tagged_loose_plus_one = ak.sum(event.Jet.tagged_loose, axis=1) + 1

    fourTagFilter = event['fourTag']
    fourTagEvents = event[fourTagFilter]
    new_pseudoTagWeight = np.full(len(event), event.weight)
    new_nJet_pseudotagged = np.zeros(len(event), dtype=int)

    # nSelJets - 3, the mixed-data JCM fit's variable (JCM(k) = the fit's weight for nSelJets = k+3),
    # not nUntaggedLoose + 1: the two agree only with exactly four loose tags, and a mixed event with
    # five or more was given too small a weight -- here, too small a subsample probability (Run 3
    # subsamples ~4 % light vs mixed x JCM). Same fix as event_weights.py's MvD branch (a7de466da).
    n_selected = ak.sum(fourTagEvents.Jet.selected, axis=1)
    new_pseudoTagWeight[fourTagFilter], new_nJet_pseudotagged[fourTagFilter] = JCM( n_selected - 3, fourTagEvents.event)
    event["nJet_pseudotagged"] = new_nJet_pseudotagged
    event["pseudoTagWeight"] = new_pseudoTagWeight
