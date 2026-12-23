"""Plotter script for ttHbb 2D pairing study distributions with SR/SB overlays.
Produces both PDF and PNG formats across all 12 candidate selection stages.

How to run:
  1. Signal (ttHbb):
     ./run_container python coffea4bees/plots/makePlots_ttHbb_2Dplots.py \
         output/ttHbb_pairing/hists_ttHbb_pairing_UL18.coffea \
         -o output/ttHbb_pairing/plots/ --year UL18 -f pdf,png

  2. Background (TT_stitched):
     ./run_container python coffea4bees/plots/makePlots_ttHbb_2Dplots.py \
         output/ttHbb_pairing/hists_TT_stitched_pairing_UL18.coffea \
         -o output/ttHbb_pairing/plots/ --year UL18 -f pdf,png

  3. Control Data (data 3b):
     ./run_container python coffea4bees/plots/makePlots_ttHbb_2Dplots.py \
         output/ttHbb_pairing/hists_data3b_pairing_UL18.coffea \
         -o output/ttHbb_pairing/plots/ --year UL18 -f pdf,png

  Optional flags:
     -f, --format     Output formats comma-separated (e.g. -f pdf,png)
     --cuts           Subset of cuts to plot (e.g. --cuts none selected_SR)
     --mode           SR mode: optimal_balance (default) or baseline
"""

import os
import sys
import yaml
import tempfile
import argparse
from typing import Union, List, Tuple
import numpy as np

os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp()
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
import src.plotting.numpy2_pickle_compat  # noqa: F401
from src.plotting.plots import make2DPlot, load_hists, init_arg_parser
from coffea4bees.plots.plots import load_config_4b
import src.plotting.iPlot_config as cfg

np.seterr(divide='ignore', invalid='ignore')


def load_sr_thresholds(thresholds_path: str, mode_override: str = None) -> dict:
    """Load ttHbb SR/SB thresholds from candidate selection yaml."""
    if not os.path.exists(thresholds_path):
        print(f"Warning: {thresholds_path} not found, using default optimal_balance thresholds.")
        return {
            'h_min': 95.0,
            'h_max': 180.0,
            'm_min': 25.0,
            'arm_max': 400.0,
            'sb_max': 500.0,
            'corner_veto': False,
            'corner_m_lead': 250.0,
            'corner_m_subl': 250.0,
        }

    with open(thresholds_path, 'r') as f:
        cfg_thresh = yaml.safe_load(f)

    sr_cfg = (cfg_thresh or {}).get('sr_ttHbb', {})
    sb_cfg = (cfg_thresh or {}).get('sb_ttHbb', {})
    mode = mode_override or sr_cfg.get('mode', 'optimal_balance')
    sb_mode = (cfg_thresh or {}).get('sb_mode') or sb_cfg.get('mode', 'box')
    corner_veto = (
        (cfg_thresh or {}).get('corner_veto', False)
        or sb_cfg.get('corner_veto', False)
        or (sb_mode in ['corner_veto', 'sb_corner_veto', 'corner_veto_250'])
    )
    sb_max = float((cfg_thresh or {}).get('sb_max') or sb_cfg.get('sb_max', 500.0))
    corner_m_lead = float((cfg_thresh or {}).get('corner_m_lead') or sb_cfg.get('corner_m_lead', 250.0))
    corner_m_subl = float((cfg_thresh or {}).get('corner_m_subl') or sb_cfg.get('corner_m_subl', 250.0))

    if mode in ['optimal_balance', 'optimal']:
        return {
            'h_min': float(sr_cfg.get('h_min', 95.0)),
            'h_max': float(sr_cfg.get('h_max', 180.0)),
            'm_min': float(sr_cfg.get('m_min', 25.0)),
            'arm_max': float(sr_cfg.get('arm_max', 400.0)),
            'sb_max': sb_max,
            'corner_veto': corner_veto,
            'corner_m_lead': corner_m_lead,
            'corner_m_subl': corner_m_subl,
        }
    else:  # baseline
        return {
            'h_min': float(sr_cfg.get('h_min', 85.0)),
            'h_max': float(sr_cfg.get('h_max', 185.0)),
            'm_min': float(sr_cfg.get('m_min', 25.0)),
            'arm_max': float(sr_cfg.get('arm_max', 1000.0)),
            'sb_max': sb_max,
            'corner_veto': corner_veto,
            'corner_m_lead': corner_m_lead,
            'corner_m_subl': corner_m_subl,
        }


def doPlots(varList, sr_params: dict, proc_tag_pairs: List[Tuple[str, str]], regions: list = None,
            draw_sb: bool = True, xlim=(0, 1000), ylim=(0, 1000),
            sr_color='red', sr_linestyle='--', sr_linewidth=2.5,
            sb_color='cyan', sb_linestyle=':', sb_linewidth=2.0,
            output_folder=None, year='UL18', selection='none',
            fmt: Union[str, List[str]] = "png", debug=False):
    """Generate 2D plots with ttHbb SR and SB boundary overlays."""
    ttHbb_sr_kwargs = {
        'h_min': sr_params.get('h_min', 95.0),
        'h_max': sr_params.get('h_max', 180.0),
        'm_min': sr_params.get('m_min', 25.0),
        'arm_max': sr_params.get('arm_max', 400.0),
        'sb_max': sr_params.get('sb_max', 500.0),
        'corner_veto': sr_params.get('corner_veto', False),
        'corner_m_lead': sr_params.get('corner_m_lead', 250.0),
        'corner_m_subl': sr_params.get('corner_m_subl', 250.0),
        'draw_sb': draw_sb,
        'sr_color': sr_color,
        'sr_linestyle': sr_linestyle,
        'sr_linewidth': sr_linewidth,
        'sb_color': sb_color,
        'sb_linestyle': sb_linestyle,
        'sb_linewidth': sb_linewidth,
    }

    if not regions:
        regions = ['inclusive']

    out_folder = output_folder or cfg.outputFolder

    for v in varList:
        print(f"Plotting 2D variable: {v}")

        is_mass_plane = ('lead_vs_subl_m' in v or 'canH_vs_canTT_m' in v or 'leadstmass_vs_sublstmass' in v or
                         'close_vs_other_m' in v)

        for proc, tag in proc_tag_pairs:
            for region in regions:
                plot_args = {
                    "var": v,
                    "outputFolder": out_folder,
                    "year": year,
                    "ylabel": "Entries",
                    "doRatio": False,
                    "legend": True,
                    "fmt": fmt,
                    "axis_opts": {"region": region, "tag": tag, "selection": selection},
                    "plot_ttHbb_sr": is_mass_plane,
                    "ttHbb_sr_params": ttHbb_sr_kwargs if is_mass_plane else None,
                }

                if is_mass_plane:
                    plot_args["xlim"] = tuple(xlim) if xlim else (0, 600)
                    plot_args["ylim"] = tuple(ylim) if ylim else (0, 600)
                elif 'leadstdr_vs_m4j' in v or 'lead_dr_vs_m4j' in v or 'canH_dr_vs_m4j' in v:
                    plot_args["plot_leadst_lines"] = ('canH' not in v)
                    plot_args["xlim"] = (100, 900)
                    plot_args["ylim"] = (0, 5)
                elif 'sublstdr_vs_m4j' in v or 'subl_dr_vs_m4j' in v or 'canTT_dr_vs_m4j' in v:
                    plot_args["plot_sublst_lines"] = ('canTT' not in v)
                    plot_args["xlim"] = (100, 900)
                    plot_args["ylim"] = (0, 5)
                elif 'npairs_vs_m4j' in v:
                    plot_args["xlim"] = (100, 900)
                    plot_args["ylim"] = (0, 4)
                elif '_vs_leadstmass' in v or '_vs_leadstpt' in v or '_vs_sublstmass' in v or '_vs_sublstpt' in v:
                    plot_args["xlim"] = (0, 600)
                    plot_args["ylim"] = (0, 5)
                else:
                    if xlim:
                        plot_args["xlim"] = tuple(xlim)
                    if ylim:
                        plot_args["ylim"] = tuple(ylim)

                if debug:
                    print(f"  process: {proc}, tag: {tag}, region: {region}, plot_args: {plot_args}")

                try:
                    fig, ax = make2DPlot(cfg, proc, **plot_args)
                    plt.close('all')
                except Exception as e:
                    if debug:
                        print(f"  Warning: failed to make 2D plot for {v} (proc={proc}, tag={tag}, reg={region}): {e}")
                    plt.close('all')


def doPairingStudyPlots(sr_params: dict, output_folder: str = '.', year: str = 'RunII',
                        regions: List[str] = None, xlim=(0, 600), ylim=(0, 600),
                        sr_color='red', sr_linestyle='--', sr_linewidth=2.5,
                        sb_color='cyan', sb_linestyle=':', sb_linewidth=2.0,
                        draw_sb: bool = True, fmt: Union[str, List[str]] = 'png'):
    """Plot generic pairing.<stage>.* 2D diagnostics produced by the main processor."""
    from matplotlib.colors import LogNorm
    from src.plotting.helpers_make_plot import plot_border_ttHbb_SR, plot_leadst_lines, plot_sublst_lines

    if not regions:
        regions = ['SR+SB', 'SR']

    hists_dict = {}
    for inp in cfg.hists:
        if 'hists' in inp and isinstance(inp['hists'], dict):
            hists_dict.update(inp['hists'])

    pairing_keys = sorted(k for k in hists_dict if k.startswith('pairing.'))
    if not pairing_keys:
        print("Warning: no 'pairing.*' histograms found in input file; skipping pairing study plots.")
        return

    ttHbb_sr_kwargs = {
        'h_min': sr_params.get('h_min', 95.0),
        'h_max': sr_params.get('h_max', 180.0),
        'm_min': sr_params.get('m_min', 25.0),
        'arm_max': sr_params.get('arm_max', 400.0),
        'sb_max': sr_params.get('sb_max', 500.0),
        'corner_veto': sr_params.get('corner_veto', False),
        'corner_m_lead': sr_params.get('corner_m_lead', 250.0),
        'corner_m_subl': sr_params.get('corner_m_subl', 250.0),
        'draw_sb': draw_sb,
        'sr_color': sr_color,
        'sr_linestyle': sr_linestyle,
        'sr_linewidth': sr_linewidth,
        'sb_color': sb_color,
        'sb_linestyle': sb_linestyle,
        'sb_linewidth': sb_linewidth,
        'sr_polygon': sr_params.get('sr_polygon'),
    }

    os.makedirs(output_folder, exist_ok=True)
    fmts = [e.strip() for e in (fmt.split(',') if isinstance(fmt, str) else list(fmt)) if e.strip()]

    for key in pairing_keys:
        h_full = hists_dict[key]
        parts = key.split('.', 2)
        if len(parts) != 3:
            continue
        _, stage, var_name = parts
        ax_names = [a.name for a in h_full.axes]
        x_ax, y_ax = h_full.axes[-2], h_full.axes[-1]
        x_edges, y_edges = x_ax.edges, y_ax.edges

        # Build process groups from what exists in this histogram
        # Blinding invariant: for collision data, only plot threeTag (multijet model), never fourTag SR.
        avail_procs = list(h_full.axes['process']) if 'process' in ax_names else []
        proc_specs = []
        ttH_procs = [p for p in avail_procs if p == 'ttHbb' or p.startswith('ttH')]
        if ttH_procs:
            proc_specs.append(('ttHbb', ttH_procs, 'fourTag'))
        tt_procs = [p for p in avail_procs if p.startswith('TTTo') or p == 'TT']
        if tt_procs:
            proc_specs.append(('TT', tt_procs, 'fourTag'))
        data_procs = [p for p in avail_procs if p.lower() == 'data' or p == 'data_3b']
        if data_procs:
            proc_specs.append(('data3b', data_procs, 'threeTag'))

        is_mass_plane = var_name.endswith('_m')
        is_lead_dr = var_name in ('lead_dr_vs_m4j', 'leadstdr_vs_m4j')
        is_subl_dr = var_name in ('subl_dr_vs_m4j', 'sublstdr_vs_m4j')

        for proc_label, procs, tag in proc_specs:
            for reg in regions:
                sel = {}
                if 'process' in ax_names:
                    sel['process'] = procs
                if 'tag' in ax_names:
                    if tag not in list(h_full.axes['tag']):
                        continue
                    sel['tag'] = tag
                if 'year' in ax_names:
                    avail_years = list(h_full.axes['year'])
                    sel['year'] = year if year in avail_years else sum
                if 'region' in ax_names:
                    avail_regs = list(h_full.axes['region'])
                    if reg in ('SR+SB', 'SBSR'):
                        regs = [r for r in ('SR', 'SB') if r in avail_regs]
                        if not regs:
                            continue
                        sel['region'] = regs
                    else:
                        if reg not in avail_regs:
                            continue
                        sel['region'] = reg

                h_sub = h_full[sel]
                for extra_ax in [a.name for a in h_sub.axes if a.name not in (x_ax.name, y_ax.name)]:
                    h_sub = h_sub[{extra_ax: sum}]
                vals = h_sub.values()
                if vals.ndim != 2 or np.nansum(vals) <= 0:
                    continue

                fig, ax = plt.subplots(figsize=(7.2, 5.8))
                masked = np.ma.masked_where(vals.T <= 0, vals.T)
                vmax = float(np.nanmax(masked)) if masked.count() > 0 else 1.0
                vmin = max(vmax * 1e-4, float(np.nanmin(masked))) if masked.count() > 0 else 1e-2
                norm = LogNorm(vmin=vmin, vmax=vmax) if vmax > vmin else None
                mesh = ax.pcolormesh(x_edges, y_edges, masked, cmap='turbo', shading='flat', norm=norm)
                cbar = fig.colorbar(mesh, ax=ax)
                cbar.set_label('Entries / bin', fontsize=11)

                ax.set_xlabel(x_ax.label or x_ax.name, fontsize=11)
                ax.set_ylabel(y_ax.label or y_ax.name, fontsize=11)
                reg_tag = 'SBSR' if reg in ('SR+SB', 'SBSR') else reg
                ax.set_title(f"{proc_label} ({stage}, {reg_tag}, {year})", fontsize=12)

                if is_mass_plane:
                    ax.set_xlim(*xlim)
                    ax.set_ylim(*ylim)
                    plot_border_ttHbb_SR(ax=ax, **ttHbb_sr_kwargs)
                elif is_lead_dr:
                    ax.set_xlim(100, 900)
                    ax.set_ylim(0, 5)
                    plot_leadst_lines()
                elif is_subl_dr:
                    ax.set_xlim(100, 900)
                    ax.set_ylim(0, 5)
                    plot_sublst_lines()
                elif 'dr_vs_m4j' in var_name:
                    ax.set_xlim(100, 900)
                    ax.set_ylim(0, 5)
                elif var_name == 'npairs_vs_m4j':
                    ax.set_xlim(100, 900)

                fig.tight_layout()
                for ext in fmts:
                    out_path = os.path.join(output_folder, f"{stage}_{proc_label}_{reg_tag}_{var_name}.{ext}")
                    fig.savefig(out_path, dpi=150)
                plt.close(fig)


def main():
    default_cuts = [
        'none', 'none_SBSR', 'none_SR',
        'passOneMDR', 'passOneMDR_SBSR', 'passOneMDR_SR',
        'passMDR', 'passMDR_SBSR', 'passMDR_SR',
        'selected', 'selected_SBSR', 'selected_SR',
    ]

    parser = init_arg_parser()
    parser.description = "Create 2D distribution plots with ttHbb SR/SB boundary overlays."
    parser.set_defaults(
        inputFile=['output/ttHbb_pairing/hists_ttHbb_pairing_UL18.coffea'],
        metadata='coffea4bees/plots/metadata/plotsAll_ttHbb.yml',
        modifiers='coffea4bees/plots/metadata/plotModifiers.yml',
        outputFolder='output/ttHbb_pairing/plots/',
        list_of_hists=[
            'leadstmass_vs_sublstmass',
            'leadstdr_vs_m4j',
            'sublstdr_vs_m4j',
            'npairs_vs_m4j',
            'leadstdr_vs_leadstmass',
            'leadstdr_vs_leadstpt',
            'sublstdr_vs_sublstmass',
            'sublstdr_vs_sublstpt',
        ],
        fmt='pdf,png',
    )

    parser.add_argument('--thresholds', default='coffea4bees/analysis/metadata/candidates_selection_thresholds_ttHbb.yml',
                        help='Path to candidate selection thresholds YAML.')
    parser.add_argument('--mode', choices=['optimal_balance', 'baseline'], default=None,
                        help='Override ttHbb SR mode (default: from thresholds file).')
    parser.add_argument('--pairing-study', action='store_true', default=False,
                        help='Plot generic pairing.<stage>.* 2D diagnostics from main processor outputs (e.g. histAll_wJCM.coffea).')
    parser.add_argument('--no-draw-sb', dest='draw_sb', action='store_false', default=True,
                        help='Disable drawing the outer sideband (SB) boundary box.')
    parser.add_argument('--sr-color', default='red',
                        help='Color for ttHbb SR boundary lines (default: red).')
    parser.add_argument('--sr-linestyle', default='--',
                        help='Line style for ttHbb SR boundary lines (default: --).')
    parser.add_argument('--sr-linewidth', type=float, default=2.5,
                        help='Line width for ttHbb SR boundary lines (default: 2.5).')
    parser.add_argument('--sb-color', default='cyan',
                        help='Color for ttHbb SB boundary box (default: cyan).')
    parser.add_argument('--sb-linestyle', default=':',
                        help='Line style for ttHbb SB boundary box (default: :).')
    parser.add_argument('--sb-linewidth', type=float, default=2.0,
                        help='Line width for ttHbb SB boundary box (default: 2.0).')
    parser.add_argument('--processes', nargs='+', default=None,
                        help='Processes to plot (e.g. ttHbb TT data_3b).')
    parser.add_argument('--regions', nargs='+', default=['inclusive'],
                        help='Regions to plot (default: inclusive).')
    parser.add_argument('--tags', nargs='+', default=None,
                        help='Explicit tags to pair with processes (optional).')
    parser.add_argument('--xlim', nargs=2, type=float, default=[0, 600],
                        help='X-axis limits [xmin, xmax] (default: 0 600).')
    parser.add_argument('--ylim', nargs=2, type=float, default=[0, 600],
                        help='Y-axis limits [ymin, ymax] (default: 0 600).')
    parser.add_argument('--cuts', '--categories', dest='cuts', nargs='+', default=default_cuts,
                        help='List of selections/categories to iterate over.')

    args = parser.parse_args()

    # Load thresholds
    sr_params = load_sr_thresholds(args.thresholds, mode_override=args.mode)
    print(f"Loaded ttHbb SR parameters: {sr_params}")

    # Configure plotting environment
    year = args.year or 'UL18'
    cfg.plotConfig = load_config_4b(args.metadata)
    cfg.plotConfig['hist_dict'] = {'process': sum, 'selection': 'none', 'year': year}
    cfg.outputFolder = args.outputFolder
    cfg.plotModifiers = yaml.safe_load(open(args.modifiers, 'r')) if os.path.exists(args.modifiers) else {}

    if cfg.outputFolder and not os.path.exists(cfg.outputFolder):
        os.makedirs(cfg.outputFolder, exist_ok=True)

    print(f"Loading input histograms from {args.inputFile}...")
    cfg.hists = load_hists(args.inputFile)
    cfg.fileLabels = args.fileLabels

    varList = args.list_of_hists
    print(f"Plotting variable(s): {varList}")

    # Determine (process, tag) pairs to plot
    proc_tag_pairs = []
    if args.processes:
        for p in args.processes:
            # Check metadata for default tag for this process if not overridden
            if args.tags:
                for t in args.tags:
                    proc_tag_pairs.append((p, t))
            else:
                tag = 'fourTag'
                if 'hists' in cfg.plotConfig and p in cfg.plotConfig['hists']:
                    tag = cfg.plotConfig['hists'][p].get('tag', 'fourTag')
                elif 'stack' in cfg.plotConfig and p in cfg.plotConfig['stack']:
                    tag = cfg.plotConfig['stack'][p].get('tag', 'threeTag')
                elif p.lower() in ['multijet', '3b', 'data_3b']:
                    tag = 'threeTag'
                proc_tag_pairs.append((p, tag))
    else:
        # Auto-detect processes present in the input histogram file
        available_processes = set()
        for v in varList:
            for input_dict in cfg.hists:
                if 'hists' in input_dict and v in input_dict['hists']:
                    h = input_dict['hists'][v]
                    if 'process' in [ax.name for ax in h.axes]:
                        available_processes.update(list(h.axes['process']))
        print(f"Detected processes in histograms: {available_processes}")

        if available_processes:
            for p in sorted(available_processes):
                tag = 'threeTag' if ('3b' in p.lower() or 'three' in p.lower()) else 'fourTag'
                proc_tag_pairs.append((p, tag))
        else:
            if 'hists' in cfg.plotConfig and 'ttHbb' in cfg.plotConfig['hists']:
                proc_tag_pairs.append(('ttHbb', cfg.plotConfig['hists']['ttHbb'].get('tag', 'fourTag')))
            else:
                proc_tag_pairs.append(('ttHbb', 'fourTag'))

    print(f"Processes and tags to plot: {proc_tag_pairs}")
    regions = args.regions
    cuts = args.cuts

    if args.pairing_study:
        doPairingStudyPlots(
            sr_params=sr_params,
            output_folder=cfg.outputFolder,
            year=year,
            regions=regions if regions != ['inclusive'] else ['SR+SB', 'SR'],
            xlim=tuple(args.xlim),
            ylim=tuple(args.ylim),
            sr_color=args.sr_color,
            sr_linestyle=args.sr_linestyle,
            sr_linewidth=args.sr_linewidth,
            sb_color=args.sb_color,
            sb_linestyle=args.sb_linestyle,
            sb_linewidth=args.sb_linewidth,
            draw_sb=args.draw_sb,
            fmt=args.fmt,
        )
        return

    # Iterate over selections
    for isel in cuts:
        print(f"\n=== Processing category/selection: {isel} ===")
        cfg.plotConfig['hist_dict']['selection'] = isel
        doPlots(
            varList=varList,
            sr_params=sr_params,
            proc_tag_pairs=proc_tag_pairs,
            regions=regions,
            draw_sb=args.draw_sb,
            xlim=args.xlim,
            ylim=args.ylim,
            sr_color=args.sr_color,
            sr_linestyle=args.sr_linestyle,
            sr_linewidth=args.sr_linewidth,
            sb_color=args.sb_color,
            sb_linestyle=args.sb_linestyle,
            sb_linewidth=args.sb_linewidth,
            output_folder=cfg.outputFolder,
            year=year,
            selection=isel,
            fmt=args.fmt,
            debug=args.debug,
        )

    print(f"\nSaved plots to: {cfg.outputFolder}")


if __name__ == '__main__':
    main()
