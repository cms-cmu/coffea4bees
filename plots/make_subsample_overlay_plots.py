#!/usr/bin/env python3
"""
Generate multi-subsample overlay comparison plots across the 16 background variants
(v0..v15) from Stage F_1 histAll_mixeddata_bkgs.coffea using the repository's CMS
plotting conventions (mplhep CMS style, src.plotting.helpers, and plotModifiers.yml).
"""

import os
import sys
import argparse
import tempfile
import yaml
import numpy as np
import hist as hist_pkg

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

sys.path.insert(0, os.getcwd())
from coffea.util import load
import src.plotting.helpers as plot_helpers

plt.style.use([hep.style.CMS, {"font.size": 16}])

# 16-color cycle for subsamples
COLORS = [
    "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
    "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
    "#e377c2", "#f7b6d2", "#7f7f7f", "#bcbd22"
]

CHANNEL_PS = {"ttHbb": ["ps_ttHbb"], "HH4b": ["ps_hh", "ps_zh", "ps_zz"]}


def _load_plot_modifiers(modifiers_path):
    if modifiers_path and os.path.exists(modifiers_path):
        with open(modifiers_path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


def slice_1d(h, process, region, tag="threeTag"):
    """Extract 1D slice from coffea Hist summed across years."""
    if h is None:
        return None
    if process not in h.axes["process"]:
        return None
    if region not in h.axes["region"]:
        return None
    if tag not in h.axes["tag"]:
        return None

    sel = {
        "process": process,
        "tag": tag,
        "region": region,
    }
    for ax in h.axes:
        if ax.name.startswith(("pass", "fail")) and ax.name not in sel:
            sel[ax.name] = sum
    try:
        h_sel = h[sel]
        if "year" in h_sel.axes.name:
            h_sel = h_sel[{"year": sum}]
        var_axes = [ax.name for ax in h_sel.axes if ax.name not in ["process", "year", "tag", "region"]]
        if var_axes:
            return h_sel.project(var_axes[-1])
        return h_sel
    except Exception:
        return None


def plot_overlay(
    hists_per_subsample,
    var_name,
    region,
    out_dir,
    xlabel="Variable",
    yscale="linear",
    xlim=None,
    rebin=None,
    year="RunII",
    sub_names=None,
):
    """Plot overlaid CMS-styled curves for all subsamples with a ratio-to-v0 panel."""
    os.makedirs(out_dir, exist_ok=True)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08}
    )

    if sub_names is None:
        sub_names = [f"v{m}" for m in range(len(hists_per_subsample))]

    ref_vals = None
    ref_vars = None
    first_sub = next((s for s, h in zip(sub_names, hists_per_subsample) if h is not None), "v0")

    for m, (sub_label, h_1d) in enumerate(zip(sub_names, hists_per_subsample)):
        if h_1d is None:
            continue
        if rebin and rebin > 1 and h_1d.axes[0].size % rebin == 0:
            h_1d = h_1d[::hist_pkg.rebin(rebin)]
        edges = np.asarray(h_1d.axes[0].edges, dtype=np.float64)
        vals = np.asarray(h_1d.values(), dtype=np.float64)
        variances = np.asarray(h_1d.variances(), dtype=np.float64) if h_1d.variances() is not None else np.maximum(vals, 0.0)
        color = COLORS[m % len(COLORS)]

        if ref_vals is None:
            ref_vals = vals
            ref_vars = variances

        ax_top.stairs(vals, edges, color=color, label=sub_label, linewidth=1.4, alpha=0.88)

        if ref_vals is not None and len(ref_vals) == len(vals):
            ratio, _ = plot_helpers.make_ratio(vals, variances, ref_vals, ref_vars)
            ax_bot.stairs(np.asarray(ratio, dtype=np.float64), edges, color=color, linewidth=1.3, alpha=0.88)

    year_str = plot_helpers.get_year_str(year)
    hep.cms.label("Internal", data=False, year=year_str, loc=0, ax=ax_top)

    n_active = sum(1 for h in hists_per_subsample if h is not None)
    ax_top.set_ylabel("Events / bin")
    ax_top.set_yscale(yscale)
    ax_top.text(
        0.02, 0.94, f"{region} ({n_active} subsamples)",
        transform=ax_top.transAxes, fontsize=12, va="top", ha="left",
    )
    ax_top.legend(ncol=4, fontsize=9, loc="upper right", frameon=False)
    ax_top.grid(True, linestyle="--", alpha=0.3)

    ax_bot.set_xlabel(xlabel)
    ax_bot.set_ylabel(f"v / {first_sub}")
    ax_bot.axhline(1.0, color="k", linestyle="--", linewidth=1.0)
    ax_bot.set_ylim(0.7, 1.3)
    ax_bot.grid(True, linestyle="--", alpha=0.3)

    if xlim is not None:
        ax_top.set_xlim(*xlim)
        ax_bot.set_xlim(*xlim)

    out_file = os.path.join(out_dir, f"overlay_{var_name}_{region}.png")
    fig.savefig(out_file, bbox_inches="tight", dpi=140)
    plt.close(fig)
    print(f"[Overlay] Saved {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate subsample overlay plots from Stage F_1 background coffea.")
    parser.add_argument("-i", "--input", required=True, help="Input histAll_mixeddata_bkgs.coffea")
    parser.add_argument("-o", "--output_dir", required=True, help="Output directory for plots")
    parser.add_argument("--channel", default="ttHbb", help="Channel name")
    parser.add_argument("--year", default="RunII", help="Year label (default: RunII)")
    parser.add_argument("--modifiers", default="coffea4bees/plots/metadata/plotModifiers.yml",
                        help="Path to plotModifiers.yml")
    parser.add_argument("--n_subsamples", type=int, default=16, help="Number of subsamples")
    parser.add_argument("--subsamples", "--subsample_indices", nargs="+", default=None,
                        help="Explicit list of subsample indices or labels to plot (e.g. 0 1 2 ...)")
    parser.add_argument("--regions", nargs="+", default=["SR", "SB"], help="Regions to plot")
    args = parser.parse_args()

    modifiers = _load_plot_modifiers(args.modifiers)
    data = load(args.input)
    hists = data.get("hists", {})

    if args.subsamples:
        subsamples = [f"v{m}" if not str(m).startswith("v") else str(m) for m in args.subsamples]
    else:
        subsamples = [f"v{m}" for m in range(args.n_subsamples)]

    ps_variants = CHANNEL_PS.get(args.channel, [f"ps_{args.channel}"])
    targets = [
        {"key_template": f"SvB_MA_{{sub}}.{ps}", "name": f"SvB_MA_{ps}", "mod_key": f"SvB_MA.{ps}", "xlabel": "SvB MA P(Signal)", "yscale": "log"}
        for ps in ps_variants
    ] + [
        {"key_template": "SvB_MA_{sub}.ps", "name": "SvB_MA_ps", "mod_key": "SvB_MA.ps", "xlabel": "SvB MA P(Signal)", "yscale": "log"},
    ] + [
        {"key_template": f"SvB_{{sub}}.{ps}", "name": f"SvB_{ps}", "mod_key": f"SvB.{ps}", "xlabel": "SvB P(Signal)", "yscale": "log"}
        for ps in ps_variants
    ] + [
        {"key_template": "SvB_{sub}.ps", "name": "SvB_ps", "mod_key": "SvB.ps", "xlabel": "SvB P(Signal)", "yscale": "log"},
        {"key_template": "FvT_{sub}.FvT", "name": "FvT", "mod_key": "FvT.FvT", "xlabel": "FvT weight", "yscale": "log"},
        {"key_template": "selJets_{sub}.pt", "name": "selJets_pt", "mod_key": "selJets.pt", "xlabel": "Selected Jet $p_T$ [GeV]", "yscale": "log"},
        {"key_template": "selJets_{sub}.n", "name": "selJets_n", "mod_key": "selJets.n", "xlabel": "Number of Selected Jets", "yscale": "log"},
    ]

    for reg in args.regions:
        for tgt in targets:
            sub_hists = []
            for sub in subsamples:
                k = tgt["key_template"].format(sub=sub)
                h = hists.get(k)
                if h is not None:
                    h_data = slice_1d(h, "data", reg, tag="threeTag")
                    h_tt = slice_1d(h, "TTbar4b_from_d3", reg, tag="threeTag")
                    if h_data is not None and h_tt is not None:
                        try:
                            sub_hists.append(h_data + h_tt)
                        except Exception:
                            sub_hists.append(h_data)
                    elif h_data is not None:
                        sub_hists.append(h_data)
                    else:
                        sub_hists.append(None)
                else:
                    sub_hists.append(None)

            if any(h is not None for h in sub_hists):
                mod = modifiers.get(tgt["mod_key"], {}) if isinstance(modifiers.get(tgt["mod_key"]), dict) else {}
                plot_overlay(
                    sub_hists,
                    tgt["name"],
                    reg,
                    args.output_dir,
                    xlabel=tgt["xlabel"],
                    yscale=mod.get("yscale", tgt["yscale"]),
                    xlim=mod.get("xlim"),
                    rebin=mod.get("rebin"),
                    year=args.year,
                    sub_names=subsamples,
                )


if __name__ == "__main__":
    main()
