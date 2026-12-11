import argparse
import json
import logging

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

# Load CMS style
plt.style.use(hep.style.CMS)


def _load_limit(path):
    """Load the 120.0 mass-point limit dictionary from a Combine JSON file."""
    with open(path, "r") as f:
        data = json.load(f)
    if "120.0" in data:
        return data["120.0"]
    # Fallback to first key if mass point differs
    first_key = next(iter(data))
    return data[first_key]


def _load_significance(path):
    """Load expected and observed significance from a Combine significance JSON."""
    with open(path, "r") as f:
        data = json.load(f)
    exp_sig = data.get("expected", {}).get("significance")
    obs_sig = data.get("observed", {}).get("significance")
    return exp_sig, obs_sig


def make_limit_plot(
    input_files,
    labels,
    output,
    x_label="X",
    stat_only=False,
    significance_files=None,
    compare_configs=None,
    cms_label="Work in Progress",
    rlabel=r"138 fb$^{-1}$ (13 TeV)",
    brazil_colors=False,
    xlim=None,
    sig_xlim=None,
):
    """Create a CMS-style horizontal Brazilian-flag limit plot with optional
    comparison points and a side-by-side expected significance panel.
    """
    n_channels = len(input_files)
    if n_channels == 0:
        raise ValueError("At least one input limit JSON file must be provided.")

    has_sig = bool(significance_files)
    if has_sig and len(significance_files) != n_channels:
        raise ValueError(
            f"Number of significance files ({len(significance_files)}) must match "
            f"number of input limit files ({n_channels})."
        )

    # Order channels top-to-bottom: first input at top (highest y)
    y_positions = [n_channels - 1 - i for i in range(n_channels)]

    if has_sig:
        fig = plt.figure(figsize=(13.0, 2.2 + 1.35 * n_channels))
        gs = fig.add_gridspec(1, 2, width_ratios=[2.45, 1.0], wspace=0.05)
        ax = fig.add_subplot(gs[0, 0])
        ax_sig = fig.add_subplot(gs[0, 1], sharey=ax)
    else:
        fig, ax = plt.subplots(figsize=(9.5, 2.2 + 1.35 * n_channels))
        ax_sig = None

    color_95 = "#33b848" if brazil_colors else "#85D1FB"
    color_68 = "#ffdf33" if brazil_colors else "#FFDF7F"

    limits = [_load_limit(f) for f in input_files]

    has_any_obs = False
    band_half_h_95 = 0.28
    band_half_h_68 = 0.28

    # Vertical reference line at r = 1
    ax.axvline(1.0, color="0.35", linestyle="--", linewidth=1.2, zorder=1)

    for i, limit in enumerate(limits):
        y = y_positions[i]
        has_obs = "obs" in limit and not stat_only
        if has_obs:
            has_any_obs = True

        # 95% and 68% expected bands
        ax.fill_betweenx(
            [y - band_half_h_95, y + band_half_h_95],
            [limit["exp-2"], limit["exp-2"]],
            [limit["exp+2"], limit["exp+2"]],
            color=color_95,
            alpha=0.92,
            zorder=2,
        )
        ax.fill_betweenx(
            [y - band_half_h_68, y + band_half_h_68],
            [limit["exp-1"], limit["exp-1"]],
            [limit["exp+1"], limit["exp+1"]],
            color=color_68,
            alpha=0.98,
            zorder=3,
        )

        # Expected median
        ax.vlines(
            limit["exp0"],
            y - band_half_h_95,
            y + band_half_h_95,
            color="k",
            linestyle="--",
            linewidth=2.0,
            zorder=4,
        )

        # Observed limit if present
        if has_obs:
            ax.vlines(
                limit["obs"],
                y - band_half_h_95,
                y + band_half_h_95,
                color="k",
                linestyle="-",
                linewidth=1.8,
                zorder=5,
            )
            ax.plot(
                [limit["obs"]],
                [y],
                color="k",
                marker="o",
                markersize=6,
                linestyle="",
                zorder=6,
            )

    # Overlay comparison points or vertical lines
    compare_handles = []
    default_styles = [
        {"marker": "o", "color": "#1f77b4", "markersize": 8.5, "linestyle": "-"},
        {"marker": "s", "color": "#d62728", "markersize": 8.0, "linestyle": "-"},
        {"marker": "D", "color": "#7b2cbf", "markersize": 8.0, "linestyle": "-."},
        {"marker": "^", "color": "#ff7f0e", "markersize": 8.5, "linestyle": ":"},
        {"marker": "v", "color": "#17becf", "markersize": 8.5, "linestyle": "--"},
    ]

    if compare_configs:
        point_indices = [
            idx for idx, cfg in enumerate(compare_configs) if cfg.get("style", "line") != "line"
        ]
        n_pts = len(point_indices)
        pt_offsets = (
            {
                idx: off
                for idx, off in zip(
                    point_indices,
                    np.linspace(0.11, -0.11, n_pts) if n_pts > 1 else [0.0],
                )
            }
            if n_pts > 0
            else {}
        )

        for idx, cfg in enumerate(compare_configs):
            style = default_styles[idx % len(default_styles)].copy()
            for k in ("marker", "color", "markersize", "linestyle"):
                if k in cfg:
                    style[k] = cfg[k]
            draw_mode = cfg.get("style", "line")

            vals = cfg["values"]
            anns = cfg.get("annotations", [])
            dy = pt_offsets.get(idx, 0.0)
            for i in range(min(n_channels, len(vals))):
                if vals[i] is None:
                    continue
                y = y_positions[i] + dy
                if draw_mode == "line":
                    ax.vlines(
                        vals[i],
                        y_positions[i] - band_half_h_95,
                        y_positions[i] + band_half_h_95,
                        color=style["color"],
                        linestyle=style["linestyle"],
                        linewidth=2.2,
                        zorder=10 + idx,
                    )
                else:
                    ax.plot(
                        [vals[i]],
                        [y],
                        marker=style["marker"],
                        color=style["color"],
                        markersize=style["markersize"],
                        markeredgecolor="white",
                        markeredgewidth=0.9,
                        linestyle="",
                        zorder=10 + idx,
                    )
                if i < len(anns) and anns[i]:
                    ann_ha = cfg.get("ha", "right")
                    ann_dx = 6 if ann_ha == "left" else -6
                    ax.annotate(
                        anns[i],
                        xy=(vals[i], y),
                        xytext=(ann_dx, 0),
                        textcoords="offset points",
                        ha=ann_ha,
                        va="center",
                        fontsize=11,
                        color=style["color"],
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8),
                        zorder=15,
                    )

            if draw_mode == "line":
                handle = plt.Line2D(
                    [],
                    [],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=2.2,
                    label=cfg["label"],
                )
            else:
                handle = plt.Line2D(
                    [],
                    [],
                    marker=style["marker"],
                    color=style["color"],
                    markersize=style["markersize"],
                    markeredgecolor="white",
                    markeredgewidth=0.8,
                    linestyle="",
                    label=cfg["label"],
                )
            compare_handles.append(handle)

    # Y-axis formatting
    tick_labels = []
    for i, limit in enumerate(limits):
        lbl = labels[i] if i < len(labels) and labels[i] else input_files[i]
        safe_label = lbl.replace("_", r"\_")
        has_obs = "obs" in limit and not stat_only
        obs_line = f"\nObs: {limit['obs']:.2f}" if has_obs else ""
        tick_labels.append(f"$\\bf\\mathrm{{{safe_label}}}${obs_line}\nExp: {limit['exp0']:.2f}")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(tick_labels, fontsize=15)
    ax.tick_params(axis="y", which="minor", left=False, right=False)

    # Extra headroom at top for legend
    y_top = (n_channels - 1) + 1.15
    ax.set_ylim(-0.55, y_top)

    if xlim is not None:
        ax.set_xlim(xlim)
    else:
        max_x = max(lim["exp+2"] for lim in limits)
        if compare_configs:
            for cfg in compare_configs:
                for v in cfg["values"]:
                    if v is not None:
                        max_x = max(max_x, v)
        ax.set_xlim(0, max_x * 1.08)

    ax.set_xlabel(
        rf"95% CL upper limit on $\sigma(\mathrm{{pp}} \to \mathrm{{{x_label}}}) / \sigma_{{\mathrm{{SM}}}}$",
        fontsize=18,
    )

    # Build legend in left panel (bands + optional obs + comparison points)
    band_handles = [
        plt.Line2D([], [], color="k", linestyle="--", linewidth=2.0, label="Expected median"),
        mpatches.Patch(facecolor=color_68, edgecolor="none", label=r"Expected $\pm 1\sigma$ (68%)"),
        mpatches.Patch(facecolor=color_95, edgecolor="none", label=r"Expected $\pm 2\sigma$ (95%)"),
    ]
    if has_any_obs:
        band_handles.insert(
            0,
            plt.Line2D([], [], color="k", marker="o", markersize=6, linewidth=1.6, label="Observed"),
        )

    all_handles = band_handles + compare_handles
    ncol = 2 if len(all_handles) > 3 else 1
    ax.legend(
        handles=all_handles,
        loc="upper left",
        ncol=ncol,
        frameon=False,
        fontsize=12.5,
        columnspacing=1.2,
        handletextpad=0.6,
    )

    hep.cms.label(cms_label, data=True, loc=0, ax=ax, rlabel=rlabel, fontsize=20)

    # Right panel: Significance
    if ax_sig is not None:
        exp_sigs = []
        obs_sigs = []
        for sf in significance_files:
            e_sig, o_sig = _load_significance(sf)
            exp_sigs.append(e_sig if e_sig is not None else 0.0)
            obs_sigs.append(o_sig)

        has_obs_sig = any(o is not None for o in obs_sigs) and not stat_only
        bar_h = 0.28 if has_obs_sig else 0.40

        for i in range(n_channels):
            y = y_positions[i]
            if has_obs_sig:
                y_exp = y + bar_h / 2.0
                y_obs = y - bar_h / 2.0
                ax_sig.barh(y_exp, exp_sigs[i], height=bar_h, color="#bdbdbd", zorder=3)
                ax_sig.text(
                    exp_sigs[i] + 0.015 * (sig_xlim[1] if sig_xlim else max(exp_sigs) * 1.45),
                    y_exp,
                    f"{exp_sigs[i]:.2f}",
                    va="center",
                    ha="left",
                    fontsize=13,
                    color="0.35",
                )
                if obs_sigs[i] is not None:
                    ax_sig.barh(y_obs, obs_sigs[i], height=bar_h, color="#f0505c", zorder=3)
                    ax_sig.text(
                        obs_sigs[i] + 0.015 * (sig_xlim[1] if sig_xlim else max(exp_sigs) * 1.45),
                        y_obs,
                        f"{obs_sigs[i]:.2f}",
                        va="center",
                        ha="left",
                        fontsize=13,
                        color="k",
                    )
            else:
                ax_sig.barh(y, exp_sigs[i], height=bar_h, color="#bdbdbd", zorder=3)
                x_max_est = sig_xlim[1] if sig_xlim else max(max(exp_sigs) * 1.45, 0.75)
                ax_sig.text(
                    exp_sigs[i] + 0.025 * x_max_est,
                    y,
                    f"{exp_sigs[i]:.2f}",
                    va="center",
                    ha="left",
                    fontsize=14,
                    color="0.35",
                )

        if sig_xlim is not None:
            ax_sig.set_xlim(sig_xlim)
        else:
            max_s = max(exp_sigs + [o for o in obs_sigs if o is not None] + [0.5])
            ax_sig.set_xlim(0, max_s * 1.45)

        ax_sig.set_xlabel("Significance", fontsize=18)
        ax_sig.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)

        sig_handles = [mpatches.Patch(facecolor="#bdbdbd", edgecolor="none", label="Expected")]
        if has_obs_sig:
            sig_handles.append(
                mpatches.Patch(facecolor="#f0505c", edgecolor="none", label="Observed")
            )
        ax_sig.legend(
            handles=sig_handles,
            loc="upper left",
            frameon=False,
            fontsize=13,
            handletextpad=0.6,
        )

    fig.subplots_adjust(left=0.12, right=0.98, top=0.91, bottom=0.14)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    logging.info(f"Saved limit plot to {output}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot CMS Brazilian-flag expected/observed limits with optional comparison points and significance panel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-o", "--output", dest="output", default="limit_plot.png", help="Output file path."
    )
    parser.add_argument(
        "-i", "--input_files", dest="input_files", nargs="+", default=[], help="JSON files with limits."
    )
    parser.add_argument(
        "-s",
        "--significance_files",
        dest="significance_files",
        nargs="+",
        default=None,
        help="Optional JSON files with significance values (matching order of input_files).",
    )
    parser.add_argument(
        "-l", "--labels", dest="labels", nargs="+", default=[], help="Labels for each channel."
    )
    parser.add_argument(
        "-x", "--x-label", dest="x_label", default="X", help="Signal process label for x-axis."
    )
    parser.add_argument(
        "--stat-only",
        dest="stat_only",
        action="store_true",
        help="Suppress observed limits/significance.",
    )
    parser.add_argument(
        "--compare-json",
        dest="compare_json",
        default=None,
        help="Path to JSON file with list of comparison configs: [{label, values, annotations?, marker?, color?}].",
    )
    parser.add_argument(
        "--cms-label", dest="cms_label", default="Work in Progress", help="CMS label text."
    )
    parser.add_argument(
        "--rlabel", dest="rlabel", default=None, help="Top-right lumi/energy label."
    )
    parser.add_argument(
        "--era",
        dest="era",
        choices=["run2", "run3", "run3_22_23"],
        default="run2",
        help="Dataset era preset for top-right lumi/energy label when --rlabel is omitted.",
    )
    parser.add_argument(
        "--brazil",
        dest="brazil",
        action="store_true",
        help="Use classic green/yellow Brazilian flag colors instead of CMS light-blue/yellow bands.",
    )
    parser.add_argument(
        "--xlim", dest="xlim", nargs=2, type=float, default=None, help="x-axis limits for limit panel."
    )
    parser.add_argument(
        "--sig-xlim",
        dest="sig_xlim",
        nargs=2,
        type=float,
        default=None,
        help="x-axis limits for significance panel.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logging.info(f"Running with parameters: {args}")

    if len(args.labels) == 1 and "," in args.labels[0]:
        args.labels = args.labels[0].split(",")

    compare_configs = None
    if args.compare_json:
        with open(args.compare_json, "r") as f:
            compare_configs = json.load(f)

    era_labels = {
        "run2": r"138 fb$^{-1}$ (13 TeV)",
        "run3": r"172 fb$^{-1}$ (13.6 TeV)",
        "run3_22_23": r"62 fb$^{-1}$ (13.6 TeV)",
    }
    rlabel = args.rlabel if args.rlabel is not None else era_labels[args.era]

    make_limit_plot(
        input_files=args.input_files,
        labels=args.labels,
        output=args.output,
        x_label=args.x_label,
        stat_only=args.stat_only,
        significance_files=args.significance_files,
        compare_configs=compare_configs,
        cms_label=args.cms_label,
        rlabel=rlabel,
        brazil_colors=args.brazil,
        xlim=tuple(args.xlim) if args.xlim else None,
        sig_xlim=tuple(args.sig_xlim) if args.sig_xlim else None,
    )
