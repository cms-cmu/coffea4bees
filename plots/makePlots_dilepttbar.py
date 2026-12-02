import os
import sys
import copy
import logging
import tempfile
os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import warnings

sys.path.insert(0, os.getcwd())
from coffea4bees.plots.plots import load_config_4b
from src.plotting.plots import makePlot, load_hists, read_axes_and_cuts, init_arg_parser
from src.plotting.iPlot_config import plot_config

np.seterr(divide='ignore', invalid='ignore')
warnings.filterwarnings('ignore', message='.*All sumw are zero.*')


def _filter_available_processes(plot_cfg, hists_dict):
    """Restrict plotConfig entries to processes present in hists_ttbar."""
    available = []
    for h in hists_dict.values():
        if "process" in h.axes.name:
            available.extend(list(h.axes["process"]))
    available = list(dict.fromkeys(available))
    if not available:
        return

    for key in ["hists", "stack"]:
        if key not in plot_cfg:
            continue
        new_dict = {}
        for name, p_cfg in plot_cfg[key].items():
            proc = p_cfg.get("process")
            if isinstance(proc, list):
                valid = [p for p in proc if p in available]
                if valid:
                    p_cfg["process"] = valid if len(valid) > 1 else valid[0]
                    new_dict[name] = p_cfg
            elif proc in available:
                new_dict[name] = p_cfg
        plot_cfg[key] = new_dict


def _infer_year(hists_dict):
    if not hists_dict:
        return "RunII"
    first_hist = next(iter(hists_dict.values()))
    if "year" not in first_hist.axes.name:
        return "RunII"
    years = list(first_hist.axes["year"])
    if len(years) == 1:
        return str(years[0])
    return "Run3" if any("202" in str(y) for y in years) else "RunII"


_GLOBAL_CFG = None


def _init_worker(shared_cfg):
    global _GLOBAL_CFG
    _GLOBAL_CFG = shared_cfg


def _render_task(task):
    global _GLOBAL_CFG
    plot_args, v, cut, tag = task
    try:
        makePlot(copy.copy(_GLOBAL_CFG), **plot_args)
        return True
    except Exception as e:
        logging.warning(f"Skipping {v} {cut} {tag}: {e}")
        return False
    finally:
        plt.close("all")


def doPlots(cfg, var_list, args):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    cuts = [c for c in ["passMuMu", "passElMu"] if c in (cfg.cutList or [])]
    if not cuts:
        logging.warning(f"No dilepton ttbar cuts found in cutList={cfg.cutList}")
        return

    first_hist = next(iter(cfg.hists[0]['hists_ttbar'].values()))
    tags = list(first_hist.axes["tag"]) if "tag" in first_hist.axes.name else [None]

    tasks = []
    for cut in cuts:
        for tag in tags:
            for v in var_list:
                v_dict = copy.deepcopy(cfg.plotModifiers.get(v, {}))
                if v_dict.get("2d", False):
                    continue
                plot_args = {
                    "var": v,
                    "cut": cut,
                    "axis_opts": {"tag": tag} if tag else {},
                    "outputFolder": args.outputFolder,
                    "ylabel": "Entries",
                    "doRatio": cfg.plotConfig.get("doRatio", True),
                    "legend": True,
                    "fmt": args.fmt,
                    "year": args.year,
                    "debug": args.debug,
                }
                if args.doTest:
                    plot_args["write_yaml"] = True
                plot_args = plot_args | v_dict
                tasks.append((plot_args, v, cut, tag))

    num_workers = min(8, os.cpu_count() or 1)
    if num_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=mp.get_context("fork"),
            initializer=_init_worker,
            initargs=(cfg,),
        ) as executor:
            list(executor.map(_render_task, tasks))
    else:
        _init_worker(cfg)
        for t in tasks:
            _render_task(t)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    parser = init_arg_parser()
    args = parser.parse_args()

    cfg = plot_config()
    cfg.plotConfig = load_config_4b(args.metadata)
    cfg.outputFolder = args.outputFolder or "plots_dilepttbar"
    os.makedirs(cfg.outputFolder, exist_ok=True)

    cfg.plotModifiers = {
        'tagJets_ll.n': {"xlim": [0, 6], 'xlabel': 'Number of b-tagged jets'},
        'selJets_ll.n': {"xlim": [0, 12], 'xlabel': 'Number of selected jets'},
    }

    cfg.hists = load_hists(args.inputFile)
    cfg.fileLabels = args.fileLabels
    cfg.combine_input_files = len(args.inputFile) > 1 and not args.fileLabels

    hists_ttbar = cfg.hists[0].get('hists_ttbar', {})
    if not hists_ttbar:
        raise RuntimeError(f"No 'hists_ttbar' found in {args.inputFile}. Run processor with run_dilep_ttbar_crosscheck=True.")

    _filter_available_processes(cfg.plotConfig, hists_ttbar)
    if not args.year:
        args.year = _infer_year(hists_ttbar)

    cfg.axisLabelsDict, cfg.cutListDict = read_axes_and_cuts(cfg.hists, cfg.plotConfig, hist_keys=['hists', 'hists_ttbar'])
    cfg.set_hist_key("hists_ttbar")

    if args.list_of_hists:
        var_list = args.list_of_hists
    else:
        var_list = [h for h in hists_ttbar.keys() if not any(skip in h for skip in args.skip_hists)]

    logging.info(f"Plotting {len(var_list)} dilepton ttbar variables for year={args.year} -> {cfg.outputFolder}")
    doPlots(cfg, var_list, args)
