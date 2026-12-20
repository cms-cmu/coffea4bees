# coffea4bees/workflows/Snakefile_PhaseC_4_FvT_closure.smk
# Phase C.4 (cmslpc): FvT closure check.
#
# After the FvT has been trained and evaluated (C.1-C.3 on falcon), rerun the analysis processor on
# data + ttbar with the JCM *and* the new FvT applied (no SvB), then plot, dump/compare the cutflow
# and build the background-closure table -- the same check Phase B.1 does for the JCM, so the
# 3b -> 4b model is validated before anything (SvB, Phase D) trains on top of it.
#
# ttbar: reused from Phase B.1's wJCM singlefiles by default (fvt_closure.reuse_wJCM_ttbar, jcm_output_path),
#   because the FvT weight only applies to data; set reuse_wJCM_ttbar: false to reprocess MC here.
#   A roast without its own B.1 sets fvt_closure.wJCM_ttbar_from to another roast's archived
#   computeJCM/histAll_wJCM.coffea instead (TT processes read from it over xrootd).
#   The plots (plotsAll_FvTClosure.yml) stack the FvT-derived ttbar from 3b data instead
#   (TTbar4b_from_d3; plot_ttbar_with_weights is forced on), as Phase F does.
# Inputs (per roast, from the master config):
#   - JCM:   fvt_closure.JCM_file, default coffea4bees/metadata/weights/JCM/{roast_id}/jetCombinatoricModel_SB_{tag}.yml
#   - FvT:   analysis_config.config.friends.FvT (this roast's Phase C friend; runner.py merges it over friend_file)
# Outputs: {output_path}PhaseC_4_FvT_closure/{singlefiles/, histAll_FvT_closure.coffea, plots_FvT_closure/ (+index.html),
#           cutflow_FvT_closure.{yml,html}, cutflow_validation_FvT_closure*.txt,
#           plots_ttbar_MC_vs_d3/ (+index.html), plots_ttbar3b_MC_vs_d3/ (+index.html),
#           ttbar_MC_vs_d3_cutflow.{html,txt}}
#   The last three compare the ttbar MC with the FvT-derived estimate from 3b data: 4b MC vs
#   TTbar4b_from_d3 (d3 -> t4) and 3b MC vs TTbar3b_from_d3 (d3 -> t3) (target all_ttbar_MC_vs_d3).
#
# roast: step "C4" (cmslpc) in src/tools/roast.py.

include: "helpers/resolve_base.smk"
import os
import copy
import yaml

config.setdefault('label', "FvT_closure")
base_output = config.get('output_path', 'output/PhaseC_4_FvT_closure/')
if not base_output.endswith('/'):
    base_output += '/'
if base_output.rstrip('/').endswith('FvT_closure') or base_output.rstrip('/').endswith('PhaseC_4_FvT_closure'):
    CLOSURE_PATH = base_output
else:
    CLOSURE_PATH = os.path.join(base_output, 'PhaseC_4_FvT_closure/')
if not CLOSURE_PATH.endswith('/'):
    CLOSURE_PATH += '/'

config.setdefault('test', False)
is_test = config.get('test', False)
if isinstance(is_test, str):
    is_test = is_test.lower() in ("true", "1", "yes")
config['test'] = is_test
if is_test and isinstance(config.get('test_year_eras'), dict):
    config['year_eras'] = config['test_year_eras']
elif config.get('years') and isinstance(config.get('year_eras'), dict):
    _allowed_years = {str(y) for y in (config['years'] if isinstance(config['years'], (list, tuple)) else [config['years']])}
    config['year_eras'] = {y: eras for y, eras in config['year_eras'].items() if str(y) in _allowed_years}

container_wrapper = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or not os.path.exists("./run_container")) else "./run_container"
config.setdefault('container_wrapper', container_wrapper)
config.setdefault('analysis_container_wrapper', config.get('container_wrapper', container_wrapper))
config.setdefault('python_bin', os.getenv("CONTAINER_PYTHON", "python"))

if config.get('test', False) or os.getenv("CI"):
    config.setdefault('additional_parameters', "")
else:
    import shutil as _shutil
    _default_condor = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or _shutil.which("condor_submit") is None) else "--shared-dask --condor "
    config.setdefault('additional_parameters', f"{_default_condor}--run-performance".strip())

include: "helpers/common.smk"   # resolves {roast_id}, provides resolve_config_section

closure_cfg = config.get('fvt_closure') or {}
if not isinstance(closure_cfg, dict):
    closure_cfg = {}
CLOSURE_OPTION_KEYS = ('datasets', 'plot_config', 'JCM_file', 'known_counts', 'known_counts_test', 'cutflow_list',
                       'reuse_wJCM_ttbar', 'jcm_output_path', 'closure_ttbar', 'ttbar_compare_plot_config', 'ttbar3b_compare_plot_config',
                       'wJCM_ttbar_from', 'known_counts_fatal')

default_ttbar = config.get('ttbar_processes', ['TTToSemiLeptonic', 'TTTo2L2Nu', 'TTToHadronic'])
datasets = closure_cfg.get('datasets', ['data'] + list(default_ttbar))
if isinstance(datasets, str):
    datasets = [d.strip() for d in datasets.split(",") if d.strip()]
DATA_YEAR_ERA = [(str(yr), era) for yr, eras in config['year_eras'].items() for era in eras] if 'data' in datasets else []
DATA_YEARS = [str(y) for y in config['year_eras'].keys()]
MC_DATASETS = [d for d in datasets if d != 'data']

# The FvT weight is only applied to files with an entry in the FvT friend, i.e. data (see
# event_weights.py: `apply_FvT and "FvT" in event.fields`; rename_FvT_friend returns None for MC).
# MC histograms are therefore identical to Phase B.1's wJCM pass, so by default the ttbar
# singlefiles from there are merged in instead of being reprocessed (saves the 12 MC jobs).
REUSE_WJCM_TTBAR = closure_cfg.get('reuse_wJCM_ttbar', config.get('reuse_wJCM_ttbar', True))
if isinstance(REUSE_WJCM_TTBAR, str):
    REUSE_WJCM_TTBAR = REUSE_WJCM_TTBAR.lower() in ("true", "1", "yes")
jcm_out = closure_cfg.get('jcm_output_path')
if not jcm_out:
    cand_b1 = os.path.join(base_output, 'PhaseB_1_computeJCM/')
    cand_old = os.path.join(base_output, 'computeJCM/')
    jcm_out = cand_b1 if os.path.exists(cand_b1) else (cand_old if os.path.exists(cand_old) else cand_b1)
JCM_OUTPUT_PATH = jcm_out
if not JCM_OUTPUT_PATH.endswith('/'):
    JCM_OUTPUT_PATH += '/'

# A roast without its own Phase B (C.4 only) takes the ttbar from ANOTHER roast's B.1 instead:
# wJCM_ttbar_from = that roast's merged computeJCM/histAll_wJCM.coffea (its singlefiles are not
# archived), read in place over xrootd and cut down to the TT processes (select_ttbar_upstream).
WJCM_TTBAR_FROM = closure_cfg.get('wJCM_ttbar_from') or config.get('wJCM_ttbar_from')
if not WJCM_TTBAR_FROM and REUSE_WJCM_TTBAR:
    cand_singlefiles = [f"{JCM_OUTPUT_PATH}singlefiles/hist__{ds}__{yr}_wJCM.coffea" for ds in MC_DATASETS if ds.startswith('TT') for yr in DATA_YEARS]
    if not all(os.path.exists(f) for f in cand_singlefiles):
        upstream = (config.get('inputs', {}).get('upstream_roasts', {}).get('upstream')
                    or config.get('roast', {}).get('upstream'))
        if upstream:
            eos_prod = config.get('eos_prod', 'root://cmseos.fnal.gov//store/user/algomez/HH4b_prod')
            channel = config.get('channel', 'ttHbb')
            cand_url = f"{eos_prod}/{upstream}/output/{channel}/PhaseB_1_computeJCM/histAll_wJCM.coffea"
            WJCM_TTBAR_FROM = cand_url
TT_DATASETS = [ds for ds in MC_DATASETS if ds.startswith('TT')]
UPSTREAM_TTBAR = f"{CLOSURE_PATH}singlefiles/hist__TTbar_upstream_wJCM.coffea"

def mc_singlefiles():
    if WJCM_TTBAR_FROM and TT_DATASETS:
        other = [f"{CLOSURE_PATH}singlefiles/hist__{ds}__{yr}_FvT_closure.coffea"
                 for ds in MC_DATASETS if ds not in TT_DATASETS for yr in DATA_YEARS]
        return [UPSTREAM_TTBAR] + other
    return [mc_singlefile(ds, yr) for ds in MC_DATASETS for yr in DATA_YEARS]

def mc_singlefile(ds, yr):
    if REUSE_WJCM_TTBAR and ds.startswith('TT'):
        return f"{JCM_OUTPUT_PATH}singlefiles/hist__{ds}__{yr}_wJCM.coffea"
    return f"{CLOSURE_PATH}singlefiles/hist__{ds}__{yr}_FvT_closure.coffea"

tag = config.get('tag', "2024_v2")
per_year_jcm = bool(config.get('per_year_jcm', False))
if per_year_jcm:
    if isinstance(closure_cfg.get('JCM_file'), dict):
        jcm_file = closure_cfg['JCM_file']
    elif isinstance((config.get('inputs') or {}).get('JCM'), dict):
        jcm_file = dict(config['inputs']['JCM'])
    else:
        jcm_file = {
            yr: f"coffea4bees/metadata/weights/JCM/{config['roast_id']}/jetCombinatoricModel_SB_{tag}_{yr}.yml"
            for yr in DATA_YEARS
        }
    jcm_input = [p for p in jcm_file.values() if isinstance(p, str) and "://" not in p]
else:
    jcm_file = closure_cfg.get('JCM_file', f"coffea4bees/metadata/weights/JCM/{config['roast_id']}/jetCombinatoricModel_SB_{tag}.yml")
    # A remote JCM (e.g. an earlier production's EOS handoff, for a roast that skips Phase B) is read
    # through fsspec by the processor, but is no file Snakemake can see, so it gets no input edge.
    jcm_input = [] if "://" in jcm_file else jcm_file
plot_config = closure_cfg.get('plot_config', "coffea4bees/plots/metadata/plotsAll_FvTClosure.yml")
CUTFLOW_LIST = closure_cfg.get('cutflow_list', "passJetMult,passPreSel,passDiJetMass,SR_woTrig,SR,SB_woTrig,SB")

# Four-tag ttbar MC vs the FvT-derived estimate from 3b data (TTbar4b_from_d3), from the same merged
# file and cutflow dump: a plot gallery and a cut-by-cut table. Needs ttbar MC in `datasets`.
ttbar_compare_plot_config = closure_cfg.get('ttbar_compare_plot_config', "coffea4bees/plots/metadata/plotsTTbar_MCvsFromD3.yml")
# Three-tag ttbar MC vs 3b data with the FvT d3 -> t3 weight applied (TTbar3b_from_d3): same file, own gallery.
ttbar3b_compare_plot_config = closure_cfg.get('ttbar3b_compare_plot_config', "coffea4bees/plots/metadata/plotsTTbar3b_MCvsFromD3.yml")
TTBAR_COMPARISON_OUTPUTS = [
    f"{CLOSURE_PATH}plots_ttbar_MC_vs_d3/plots_done.txt",
    f"{CLOSURE_PATH}plots_ttbar3b_MC_vs_d3/plots_done.txt",
    f"{CLOSURE_PATH}ttbar_MC_vs_d3_cutflow.html",   # not cutflow_{label}.html: FvT_cutflow_closure_table owns that pattern
] if any(ds.startswith('TT') for ds in MC_DATASETS) else []

def known_cutflow_flag():
    if config.get("test", False):
        f = closure_cfg.get('known_counts_test') or "coffea4bees/analysis/tests/known_Counts_FvT_closure.yml"
    else:
        f = closure_cfg.get('known_counts') or "coffea4bees/analysis/tests/known_fullCounts_FvT_closure.yml"
    return f'--known-cutflow "{f}"' if os.path.exists(f) else '--known-cutflow "none"'

def get_raw_closure_config():
    res = resolve_config_section(config, primary_key='fvt_closure', fallback_keys=['analysis_config', 'analysis'])
    for k in CLOSURE_OPTION_KEYS:      # workflow options, not processor settings
        res.pop(k, None)
    if 'config' not in res or not isinstance(res['config'], dict):
        res['config'] = {}
    res['config']['apply_JCM'] = True
    res['config']['JCM_file'] = jcm_file
    res['config']['apply_FvT'] = True
    # TTbar{4b,3b}_from_d3 histograms: the ttbar stacked by plotsAll_FvTClosure.yml
    res['config']['plot_ttbar_with_weights'] = True
    res['config']['run_SvB'] = False
    res['config']['fill_histograms'] = closure_cfg.get('fill_histograms', 'kinematics+FvT')
    for k in list(res['config'].keys()):
        if k.startswith('SvB'):
            res['config'][k] = None
    if config.get("test", False):
        res.setdefault('runner', {})
        res['runner']['condor'] = False
        res['runner']['shared_dask'] = False
        res['runner']['run_performance'] = False
        if config.get('test_chunksize'):
            res['runner']['chunksize'] = int(config['test_chunksize'])
        _roast_id = config.get('roast_id') or config.get('label') or 'TEST'
        _fvt_label = (config.get('fvt') or {}).get('label', 'FvT_nominal')
        _local_fvt = f"output/{_roast_id}/friend/{_fvt_label}/result.json"
        if os.path.exists(_local_fvt):
            res['config']['friends'] = {'FvT': f"{_local_fvt}@@analysis.0.merged"}
            res['config']['FvT_pd3_floor'] = res['config'].get('FvT_pd3_floor') or 0.01
            res['runner']['chunksize'] = int(config.get('test_chunksize', 30000))
    return res

closure_config_path = f"{CLOSURE_PATH}analysis_config_FvT_closure.yml"

module analysis:
    snakefile: "rules/analysis.smk"
    config: config

# default_target, not position: Snakemake takes the first rule of the top-level Snakefile
# as the default, so adding a rule above this one would silently shrink the DAG to that
# rule's own inputs.
rule all_FvT_closure:
    default_target: True
    input:
        f"{CLOSURE_PATH}histAll_FvT_closure.coffea",
        f"{CLOSURE_PATH}plots_FvT_closure/plots_done.txt",
        f"{CLOSURE_PATH}cutflow_validation_FvT_closure.txt",
        f"{CLOSURE_PATH}cutflow_FvT_closure.html",
        TTBAR_COMPARISON_OUTPUTS

# ttbar MC vs the FvT-derived estimate alone (e.g. on an existing C.4 output):
#   snakemake -s ... all_ttbar_MC_vs_d3
rule all_ttbar_MC_vs_d3:
    input: TTBAR_COMPARISON_OUTPUTS

rule create_FvT_closure_config:
    input:
        jcm_file = jcm_input,
        configfiles = workflow.configfiles if workflow.configfiles else []
    output: closure_config_path
    run:
        import yaml, os
        cfg = get_raw_closure_config()
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

use rule analysis_processor from analysis as analysis_data_FvT_closure with:
    input:
        runner_script = "runner.py",
        config_file = closure_config_path
    output: f"{CLOSURE_PATH}singlefiles/hist_data__{{year}}_{{era}}_FvT_closure.coffea"
    log: f"{CLOSURE_PATH}logs/analysis_data__{{year}}_{{era}}_FvT_closure.log"
    params:
        datasets = "data",
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            f"--era {wildcards.era}",
            "-t" if config.get("test", False) else "",
            config.get("additional_parameters", "")
        ])),
        run_container_wrapper = config['analysis_container_wrapper']

use rule analysis_processor from analysis as analysis_MC_FvT_closure with:
    input:
        runner_script = "runner.py",
        config_file = closure_config_path
    output: f"{CLOSURE_PATH}singlefiles/hist__{{dataset}}__{{year}}_FvT_closure.coffea"
    log: f"{CLOSURE_PATH}logs/analysis__{{dataset}}_{{year}}_FvT_closure.log"
    params:
        datasets = lambda wildcards: wildcards.dataset,
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-t" if config.get("test", False) else "",
            config.get("additional_parameters", "")
        ])),
        run_container_wrapper = config['analysis_container_wrapper']

# Upstream roast's B.1 ttbar (fvt_closure.wJCM_ttbar_from): the TT processes of its merged
# histAll_wJCM.coffea, read over xrootd (src/tools/select_processes_coffea.py in barista). Its 3b
# data is JCM-only and must not be merged, hence the process cut.
rule select_ttbar_upstream:
    output: UPSTREAM_TTBAR
    log: f"{CLOSURE_PATH}logs/select_ttbar_upstream.log"
    params:
        url = WJCM_TTBAR_FROM or "",
        processes = " ".join(TT_DATASETS),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        {params.run_container_wrapper} {params.python_bin} src/tools/select_processes_coffea.py "{params.url}" \
            -o {output} -p {params.processes} 2>&1 | tee {log}
        """

use rule merging_coffea_files from analysis as merge_FvT_closure with:
    input:
        files = [f"{CLOSURE_PATH}singlefiles/hist_data__{yr}_{era}_FvT_closure.coffea" for yr, era in DATA_YEAR_ERA] + mc_singlefiles(),
        script = "src/tools/merge_coffea_files.py"
    output: f"{CLOSURE_PATH}histAll_FvT_closure.coffea"
    log: f"{CLOSURE_PATH}logs/merge_FvT_closure.log"
    params:
        run_performance = False,
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python"),
        input_files = lambda wildcards, input: " ".join([f for f in (input.files if hasattr(input, 'files') else input) if not f.endswith('.py')])

use rule make_plots from analysis as make_plots_FvT_closure with:
    input:
        coffea_file = f"{CLOSURE_PATH}histAll_FvT_closure.coffea",
        metadata_file = plot_config,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{CLOSURE_PATH}plots_FvT_closure/plots_done.txt"
    params:
        output_dir = f"{CLOSURE_PATH}plots_FvT_closure/",
        metadata = plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-s xW -f png",
            "--year " + (DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII")),
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    log: f"{CLOSURE_PATH}logs/make_plots_FvT_closure.log"

use rule check_cutflow from analysis as check_cutflow_FvT_closure with:
    input:
        coffea_file = f"{CLOSURE_PATH}histAll_FvT_closure.coffea"
    output:
        validation_txt = f"{CLOSURE_PATH}cutflow_validation_FvT_closure.txt",
        cutflow_yml = f"{CLOSURE_PATH}cutflow_FvT_closure.yml"
    log: f"{CLOSURE_PATH}logs/cutflow_validation_FvT_closure.log"
    params:
        known_flag = lambda wildcards: known_cutflow_flag(),
        # known_counts_fatal: false flags a mismatch instead of failing (counts depend on the FvT training)
        fatal = lambda wildcards: "true" if config.get("test", False) else str(closure_cfg.get("known_counts_fatal", True)).lower(),
        error_threshold = lambda wildcards: config.get("error_threshold", "0.001"),
        cutflow_list = lambda wildcards: CUTFLOW_LIST,
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    container: None

# 3b data already carries JCM x FvT, which models multijet + 3b ttbar: Multijet = data 3b.
# tt = the FvT-derived estimate from 3b data (TTbar_from_d3_<era> cutflow entries), as in the
# plots and Phase F; fvt_closure.closure_ttbar: "TTToHadronic TTToSemiLeptonic TTTo2L2Nu" for MC.
use rule cutflow_closure_table from analysis as FvT_cutflow_closure_table with:
    params:
        title = lambda wildcards: f"{config.get('label', 'FvT_closure')}_cutflow_{wildcards.label}",
        multijet = "data3b",
        ttbar = lambda wildcards: closure_cfg.get('closure_ttbar', "TTbar_from_d3"),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")

use rule make_plots from analysis as make_plots_ttbar_MC_vs_d3 with:
    input:
        coffea_file = f"{CLOSURE_PATH}histAll_FvT_closure.coffea",
        metadata_file = ttbar_compare_plot_config,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{CLOSURE_PATH}plots_ttbar_MC_vs_d3/plots_done.txt"
    params:
        output_dir = f"{CLOSURE_PATH}plots_ttbar_MC_vs_d3/",
        metadata = ttbar_compare_plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-s xW -f png",
            "--year " + (DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII")),
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    log: f"{CLOSURE_PATH}logs/make_plots_ttbar_MC_vs_d3.log"

# 3b ttbar MC vs 3b data with FvT d3 -> t3 applied (TTbar3b_from_d3), the three-tag counterpart of the above
use rule make_plots from analysis as make_plots_ttbar3b_MC_vs_d3 with:
    input:
        coffea_file = f"{CLOSURE_PATH}histAll_FvT_closure.coffea",
        metadata_file = ttbar3b_compare_plot_config,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{CLOSURE_PATH}plots_ttbar3b_MC_vs_d3/plots_done.txt"
    params:
        output_dir = f"{CLOSURE_PATH}plots_ttbar3b_MC_vs_d3/",
        metadata = ttbar3b_compare_plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-s xW -f png",
            "--year " + (DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII")),
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    log: f"{CLOSURE_PATH}logs/make_plots_ttbar3b_MC_vs_d3.log"

# Cut-by-cut ttbar 4b (and 3b) MC vs TTbar_from_d3 (src/tools/cutflow_ttbar_compare.py in barista)
rule ttbar_MC_vs_d3_cutflow:
    input:
        cutflow_yml = f"{CLOSURE_PATH}cutflow_FvT_closure.yml"
    output:
        html = f"{CLOSURE_PATH}ttbar_MC_vs_d3_cutflow.html",
        txt = f"{CLOSURE_PATH}ttbar_MC_vs_d3_cutflow.txt"
    log: f"{CLOSURE_PATH}logs/ttbar_MC_vs_d3_cutflow.log"
    params:
        # no spaces/parentheses: run_container re-joins its arguments for `bash -c`
        title = lambda wildcards: f"{config.get('label', 'FvT_closure')}_ttbar_MC_vs_d3",
        mc = " ".join(ds for ds in MC_DATASETS if ds.startswith('TT')),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        # a barista checkout that predates the tool (e.g. CI against master) gets placeholder outputs
        if [ -f src/tools/cutflow_ttbar_compare.py ]; then
            {params.run_container_wrapper} {params.python_bin} src/tools/cutflow_ttbar_compare.py {input.cutflow_yml} \
                -o {output.html} --txt {output.txt} --title {params.title} --mc {params.mc} \
                --estimate TTbar_from_d3 2>&1 | tee {log}
        else
            echo "src/tools/cutflow_ttbar_compare.py not found in this barista checkout; skipping" 2>&1 | tee {log}
            echo "<p>ttbar MC vs TTbar_from_d3 table not available (barista checkout predates src/tools/cutflow_ttbar_compare.py)</p>" > {output.html}
            cp {log} {output.txt}
        fi
        """

if os.getenv("KUBERNETES_SERVICE_HOST"):
    localrules: create_FvT_closure_config, all_FvT_closure
else:
    localrules: create_FvT_closure_config, select_ttbar_upstream, merge_FvT_closure, make_plots_FvT_closure, check_cutflow_FvT_closure, FvT_cutflow_closure_table, make_plots_ttbar_MC_vs_d3, make_plots_ttbar3b_MC_vs_d3, ttbar_MC_vs_d3_cutflow, all_FvT_closure
