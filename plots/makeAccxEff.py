# From
# https://github.com/patrickbryant/ZZ4b/blob/master/nTupleAnalysis/scripts/makeAccxEff.py
#


import os
import time
import sys
import yaml
import hist
import argparse
import tempfile
os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp()
import matplotlib.pyplot as plt
from coffea.util import load
import numpy as np
import yaml
import mplhep as hep  # HEP (CMS) extensions/styling on top of mpl

sys.path.insert(0, os.getcwd())
from coffea4bees.plots.plots import load_config_4b
from src.plotting.plots import makePlot, make2DPlot, load_hists, read_axes_and_cuts, parse_args
from src.plotting.iPlot_config import plot_config
cfg = plot_config()

import src.plotting.helpers as plot_helpers
import copy
np.seterr(divide='ignore', invalid='ignore')


colors = ["DFDAFDSADS",
          "xkcd:pinkish purple",
          "blue",
          "green",
          "red",
          "black",
          "xkcd:light purple"]


cuts_flow = [("passCleanGenWeight",0, "Denominator"),
             ("passJetMult",0, "$\geq4$ selected jets" ), # purple
             ("passPreSel_woTrig",1, "4 b-tagged jets"),  # blue
             ("passDiJetMass_woTrig",1, "m(j,j)"), # green
             ("SR_woTrig",1 , "Signal region"),     #
             ("SR",1, "Trigger")
             ]



def _get_hist_data(input_hist):
    config = {}
    config["values"]     = input_hist.values().tolist()
    config["variances"]  = input_hist.variances().tolist() if input_hist.variances() is not None else input_hist.values().tolist()
    config["centers"]    = input_hist.axes[0].centers.tolist()
    config["edges"]      = input_hist.axes[0].edges.tolist()
    config["x_label"]    = input_hist.axes[0].label
    return config


def get_hist_data(in_file, hist_name, hist_key, rebin):
    input_hist = None
    for hk in hist_key:
        if hk not in in_file.get('cutflow_hists', {}):
            continue
        if hist_name not in in_file['cutflow_hists'][hk]:
            continue
        if input_hist is None:
            input_hist = copy.deepcopy(in_file['cutflow_hists'][hk][hist_name])
        else:
            input_hist += in_file['cutflow_hists'][hk][hist_name]

    if input_hist is None:
        return None

    if rebin > 1 and input_hist.axes[0].size % rebin == 0:
        input_hist = input_hist[::hist.rebin(rebin)]

    return _get_hist_data(input_hist)


def _save_fig(fig, path_stem, fmts):
    for ext in fmts:
        out = f"{path_stem}.{ext.strip()}"
        fig.savefig(out)
    plt.close(fig)


def _makeMhhPlot(name, data_to_plot, output_dir, **kwargs):
    if data_to_plot is None:
        return
    fig = plt.figure()
    fig.add_axes((0.1, 0.15, 0.85, 0.8))
    main_ax = fig.gca()

    year_str = plot_helpers.get_year_str(kwargs.get("year", "Run2"))
    xlabel = kwargs.get("xlabel") or data_to_plot.get("x_label") or "$m_{4b}^{gen}$ [GeV]"
    signal_label = kwargs.get("signal_label", "Inclusive signal shape")
    fmts = kwargs.get("fmts", ["pdf"])

    hep.cms.label("Internal", data=False,
                  year=year_str, loc=0, ax=main_ax)

    bin_centers = np.array(data_to_plot["centers"])
    bin_width = bin_centers[1] - bin_centers[0]
    bin_edges = [bin_centers[0] - bin_width / 2] + [center + bin_width / 2 for center in bin_centers]

    signal_shape = np.array(data_to_plot["values"], dtype=float)
    signal_shape_norm = np.sum(signal_shape)
    if signal_shape_norm > 0:
        signal_shape /= signal_shape_norm

    plt.hist(
        bin_centers,
        bins=bin_edges,
        weights=signal_shape,
        histtype='stepfilled',
        edgecolor='gray',
        color="gray",
        alpha=0.3,
        linewidth=2,
        label=signal_label,
    )

    plt.hist(
        bin_centers,
        bins=bin_edges,
        weights=signal_shape,
        histtype='step',
        edgecolor='gray',
        linewidth=2,
    )

    xlim = kwargs.get("xlim") or [data_to_plot["edges"][0], data_to_plot["edges"][-1]]
    plt.plot(xlim, [1, 1], color="k", linestyle=":")
    plt.xlim(xlim)
    plt.ylim(kwargs.get("ylim", [0, 1.3]))
    plt.yscale(kwargs.get("yscale", "linear"))
    plt.xlabel(xlabel)
    plt.ylabel("Normalized")
    plt.legend(loc="upper left", ncol=2,
               bbox_to_anchor=(0.025, .975),
               fontsize="large")

    _save_fig(fig, f"{output_dir}/{name}_{year_str}", fmts)


def _detect_process_and_years(in_file, process=None, years=None):
    ch = in_file.get("cutflow_hists", {})
    all_keys = sorted(ch.keys())
    if not all_keys:
        return None, []

    if process is None:
        sig_prefixes = []
        for k in all_keys:
            if k.startswith(("data", "TT", "mix", "syn")):
                continue
            parts = k.rsplit("_", 1)
            # Handle UL16_preVFP / UL16_postVFP suffixes
            for sfx in ("_UL16_preVFP", "_UL16_postVFP", "_UL17", "_UL18",
                        "_2022_preEE", "_2022_EE", "_2023_preBPix", "_2023_BPix", "_2024", "_2025"):
                if k.endswith(sfx):
                    sig_prefixes.append(k[:-len(sfx)])
                    break
            else:
                sig_prefixes.append(parts[0] if len(parts) > 1 else k)
        # Prefer standard signal names if present
        for pref in ("ttHbb", "GluGluToHHTo4B_cHHH1"):
            if pref in sig_prefixes:
                process = pref
                break
        if process is None:
            process = sig_prefixes[0] if sig_prefixes else None

    if process is None:
        return None, []

    matching_years = [k[len(process) + 1:] for k in all_keys if k.startswith(f"{process}_")]
    if years:
        run_years = years
    else:
        run_years = list(matching_years)
        if len(matching_years) > 1:
            combined = "Run3" if any(y.startswith("202") for y in matching_years) else "RunII"
            run_years.append(combined)

    return process, run_years


def _year_to_keys(process, year, in_file):
    ch = in_file.get("cutflow_hists", {})
    if year in ("Run2", "RunII", "Run3"):
        return [k for k in sorted(ch.keys()) if k.startswith(f"{process}_")]
    k = f"{process}_{year}"
    return [k] if k in ch else []


def makeMhhPlots(cfg, year, output_dir, process="GluGluToHHTo4B_cHHH1",
                 xlabel=None, signal_label=None, fmts=None, xlim=None):
    hist_key = _year_to_keys(process, year, cfg.hists[0])
    if not hist_key:
        return

    rebin = 1
    data_all   = get_hist_data(cfg.hists[0], "all", hist_key, rebin)
    data_clean = get_hist_data(cfg.hists[0], "passCleanGenWeight", hist_key, rebin)

    kw = dict(year=year, output_dir=output_dir, ylim=[1e-3, 1e-1],
              xlabel=xlabel, signal_label=signal_label or f"Inclusive {process} shape",
              fmts=fmts or ["pdf"], xlim=xlim)
    _makeMhhPlot("mHH_all",   data_all,   **kw)
    _makeMhhPlot("mHH_clean", data_clean, **kw)



def makeEffPlot(name, data_to_plot, active_cuts, output_dir, **kwargs):
    if not active_cuts:
        return
    fig = plt.figure()
    fig.add_axes((0.1, 0.15, 0.85, 0.8))
    main_ax = fig.gca()

    year_str = plot_helpers.get_year_str(kwargs.get("year", "Run2"))
    xlabel = kwargs.get("xlabel", "$m_{4b}^{gen}$ [GeV]")
    signal_label = kwargs.get("signal_label", "Inclusive signal shape (Normalization Arbitrary)")
    fmts = kwargs.get("fmts", ["pdf"])
    x_min_mask = kwargs.get("x_min_mask", 200 if "m_{4b}" in xlabel else 0)

    hep.cms.label("Internal", data=False,
                  year=year_str, loc=0, ax=main_ax)

    plot_mask = None
    last_cut_name = None
    for idx, (cut_name, _, cut_label) in enumerate(active_cuts, start=1):
        centers = np.array(data_to_plot[cut_name]["centers"])
        plot_mask = centers > x_min_mask
        color = colors[idx % len(colors)] if idx < len(colors) else None
        plt.plot(centers[plot_mask],
                 np.array(data_to_plot[cut_name]["ratio"])[plot_mask],
                 marker='o', markersize=8, linestyle='-', linewidth=2,
                 color=color, label=cut_label)
        last_cut_name = cut_name

    if kwargs.get("signal_shape") is not None and last_cut_name is not None and plot_mask is not None:
        bin_centers = np.array(data_to_plot[last_cut_name]["centers"])[plot_mask]
        if len(bin_centers) > 1:
            bin_width = bin_centers[1] - bin_centers[0]
            bin_edges = [bin_centers[0] - bin_width / 2] + [center + bin_width / 2 for center in bin_centers]
            signal_shape = np.array(kwargs["signal_shape"], dtype=float)[plot_mask]
            signal_shape_norm = np.sum(signal_shape)
            if signal_shape_norm > 0:
                signal_shape /= signal_shape_norm

            plt.hist(
                bin_centers,
                bins=bin_edges,
                weights=signal_shape,
                histtype='stepfilled',
                edgecolor='gray',
                color="gray",
                alpha=0.3,
                linewidth=2
            )
            plt.hist(
                bin_centers,
                bins=bin_edges,
                weights=signal_shape,
                histtype='step',
                edgecolor='gray',
                linewidth=2
            )
            xlim_txt = kwargs.get("xlim") or [bin_edges[0], bin_edges[-1]]
            plt.text(xlim_txt[0] + 0.15 * (xlim_txt[1] - xlim_txt[0]), 1.25e-3,
                     signal_label, fontsize=14, color='k', ha='left', va='bottom')

    xlim = kwargs.get("xlim") or ([200, 1200] if "m_{4b}" in xlabel else [0, 2000])
    plt.plot(xlim, [1, 1], color="k", linestyle=":")
    plt.xlim(xlim)
    plt.ylim(kwargs.get("ylim", [0, 1.3]))
    plt.yscale(kwargs.get("yscale", "linear"))
    plt.xlabel(xlabel)
    plt.ylabel("Acceptance x Efficiency")
    plt.legend(loc="upper left", ncol=2,
               bbox_to_anchor=(0.025, .975),
               fontsize="large")

    _save_fig(fig, f"{output_dir}/{name}_{year_str}", fmts)





def calculate_ratios(num_data, den_data, thisSF):
    """Calculate ratios and uncertainties for efficiency plots.

    Args:
        num_data: Numerator data
        den_data: Denominator data
        thisSF: Scale factor to apply

    Returns:
        Tuple of (ratios, ratio_uncertainties)
    """
    ratios, ratio_uncert = plot_helpers.make_ratio(
        np.array(num_data["values"]) * thisSF,
        np.array(num_data["variances"]) * thisSF**2,
        np.array(den_data["values"]),
        np.array(den_data["variances"])
    )
    return ratios, ratio_uncert

def calculate_total_ratios(num_data, den_data, thisSF):
    """Calculate total ratios and uncertainties for efficiency plots.

    Args:
        num_data: Numerator data
        den_data: Denominator data
        thisSF: Scale factor to apply

    Returns:
        Tuple of (ratios, ratio_uncertainties)
    """
    ratios_tot, ratio_tot_uncert = plot_helpers.make_ratio(
        np.array(num_data["values"]) * thisSF,
        np.array(num_data["variances"]) * thisSF**2,
        np.array(den_data["values"]),
        np.array(den_data["variances"])
    )
    return ratios_tot, ratio_tot_uncert

def makePlot(cfg, year, output_dir, process="GluGluToHHTo4B_cHHH1",
             rebin=10, xlabel=None, signal_label=None, fmts=None, xlim=None, debug=False):
    hist_key = _year_to_keys(process, year, cfg.hists[0])
    if not hist_key:
        if debug:
            print(f"Skipping {year}: no cutflow_hists keys matching {process}_{year}")
        return

    two_file_mode = len(cfg.hists) > 1
    def _file_idx(idx):
        return idx if two_file_mode else 0

    tot_eff = {}
    rel_eff = {}

    den_cut_name = cuts_flow[0][0]
    den_tot_data = get_hist_data(cfg.hists[_file_idx(cuts_flow[0][1])], den_cut_name, hist_key, rebin)
    if den_tot_data is None:
        print(f"Warning: denominator cut '{den_cut_name}' not found for {process} ({year}); skipping.")
        return

    if xlabel is None:
        xlabel = den_tot_data.get("x_label") if den_tot_data.get("x_label") not in (None, "", "Values") else "$m_{4b}^{gen}$ [GeV]"
    if signal_label is None:
        signal_label = f"Inclusive {process} signal shape (Normalization Arbitrary)"
    if xlim is None:
        edges = den_tot_data["edges"]
        xlim = [200, 1200] if "m_{4b}" in xlabel else [edges[0], edges[-1]]

    # Compute the SF between two input files when running legacy two-file mode
    scalefactor = 1.0
    if two_file_mode:
        data_0 = get_hist_data(cfg.hists[0], "SR_woTrig", hist_key, rebin)
        data_1 = get_hist_data(cfg.hists[1], "SR_woTrig", hist_key, rebin)
        if data_0 is not None and data_1 is not None and np.sum(data_1['values']) > 0:
            scalefactor = np.sum(data_0['values']) / np.sum(data_1['values'])
            print(f"\tnorm file0 {np.sum(data_0['values'])} vs file1: {np.sum(data_1['values'])} ratio {scalefactor}")

    prev_data = den_tot_data
    prev_file_idx = _file_idx(cuts_flow[0][1])
    active_cuts = []
    for ic in range(1, len(cuts_flow)):
        num_cut_name, raw_file_idx, cut_label = cuts_flow[ic]
        num_file_idx = _file_idx(raw_file_idx)
        num_data = get_hist_data(cfg.hists[num_file_idx], num_cut_name, hist_key, rebin)
        if num_data is None:
            if debug:
                print(f"  Skipping missing cut '{num_cut_name}' for {process} ({year})")
            continue

        # Relative efficiency (vs previous available cut)
        rel_sf = scalefactor if (prev_file_idx != num_file_idx) else 1.0
        ratios, ratio_uncert = calculate_ratios(num_data, prev_data, rel_sf)
        rel_eff[num_cut_name] = {"ratio": ratios, "error": ratio_uncert, "centers": num_data["centers"]}

        # Total efficiency (vs overall denominator den_tot_data)
        tot_sf = scalefactor if (num_file_idx != 0) else 1.0
        ratios_tot, ratio_tot_uncert = calculate_total_ratios(num_data, den_tot_data, tot_sf)
        tot_eff[num_cut_name] = {"ratio": ratios_tot, "error": ratio_tot_uncert, "centers": num_data["centers"]}

        active_cuts.append((num_cut_name, num_file_idx, cut_label))
        prev_data = num_data
        prev_file_idx = num_file_idx

    makeEffPlot("total_eff",    tot_eff, active_cuts, output_dir=output_dir, yscale="log", year=year,
                ylim=[1e-3, 10], signal_shape=den_tot_data["values"],
                xlabel=xlabel, signal_label=signal_label, fmts=fmts or ["pdf"], xlim=xlim)
    makeEffPlot("relative_eff", rel_eff, active_cuts, output_dir=output_dir, year=year,
                xlabel=xlabel, signal_label=signal_label, fmts=fmts or ["pdf"], xlim=xlim)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Make acceptance x efficiency plots from cutflow_hists.")
    parser.add_argument('inputFile', nargs='+', help='One coffea file (all cuts) or two coffea files (pre-skim, post-skim).')
    parser.add_argument('-o', '--outputFolder', default='.', help='Output directory.')
    parser.add_argument('-m', '--metadata', default='coffea4bees/plots/metadata/plotsAll.yml', help='Plot metadata YAML (optional).')
    parser.add_argument('--modifiers', default='coffea4bees/plots/metadata/plotModifiers.yml', help='Plot modifiers YAML (optional).')
    parser.add_argument('--combine_input_files', action='store_true', default=False)
    parser.add_argument('--fileLabels', nargs='+', default=[])
    parser.add_argument('--process', default=None, help='Signal process prefix (auto-detected if omitted).')
    parser.add_argument('--years', nargs='+', default=None, help='Years to plot (auto-detected + combined RunII/Run3 if omitted).')
    parser.add_argument('--rebin', type=int, default=10, help='Rebin factor for the truth variable (default: 10).')
    parser.add_argument('--xlabel', default=None, help='Override x-axis label (default: from histogram axis label).')
    parser.add_argument('--signal-label', default=None, help='Override legend/text label for the signal shape.')
    parser.add_argument('--xlim', nargs=2, type=float, default=None, help='Override x-axis limits [xmin xmax].')
    parser.add_argument('-f', '--format', dest='fmt', default='pdf', help='Output format(s), comma-separated (e.g. pdf,png).')
    parser.add_argument('--debug', action='store_true', default=False)
    args = parser.parse_args()

    fmts = [e.strip() for e in args.fmt.split(',') if e.strip()]

    if os.path.exists(args.metadata):
        cfg.plotConfig = load_config_4b(args.metadata)
    cfg.outputFolder = args.outputFolder
    cfg.combine_input_files = args.combine_input_files
    if os.path.exists(args.modifiers):
        cfg.plotModifiers = yaml.safe_load(open(args.modifiers, 'r'))

    if cfg.outputFolder and not os.path.exists(cfg.outputFolder):
        os.makedirs(cfg.outputFolder, exist_ok=True)

    cfg.hists = load_hists(args.inputFile)
    cfg.fileLabels = args.fileLabels

    process, years = _detect_process_and_years(cfg.hists[0], process=args.process, years=args.years)
    if not process or not years:
        print("Warning: no signal cutflow_hists found in input file(s); skipping accXEff plots.")
        sys.exit(0)

    print(f"Making accXEff plots for process={process}, years={years}, formats={fmts}")
    for y in years:
        makePlot(cfg, year=y, output_dir=cfg.outputFolder, process=process,
                 rebin=args.rebin, xlabel=args.xlabel, signal_label=args.signal_label,
                 fmts=fmts, xlim=args.xlim, debug=args.debug)
        makeMhhPlots(cfg, year=y, output_dir=cfg.outputFolder, process=process,
                     xlabel=args.xlabel, signal_label=args.signal_label,
                     fmts=fmts, xlim=args.xlim)
