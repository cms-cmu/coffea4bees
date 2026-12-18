# coffea4bees/workflows/Snakefile_btag_efficiency.smk
# MC b-tagging efficiency maps for the fixed-WP b-tag SF (btagSF_mode: fixedwp): efficiency of
# each working point for b, c and light jets in (|eta|, pT), per sample and era, measured in the
# analysis phase space before any b-tag requirement (HLT triggers of the analysis, >= 4 selected
# jets).
#
#   1. processor_btag_efficiency.py on MC NanoAOD, one job per dataset x year: columns of the
#      selected jets in events passing the HLT and >= 4 jets (the picoAODs already contain a
#      b-tag requirement and cannot be used)
#   2. src/tools/compute_btag_efficiency.py: the BTV functions compute_btagging_efficiency() and
#      validate_efficiency_map(), one correctionlib JSON per year with one map per sample
#      (ttbar samples: one map per ttB / ttC / ttLF category), efficiency plots
#   3. copy the maps to coffea4bees/metadata/weights/btag_efficiency/<tag>/ (not in test mode)
#
# The maps are used in the analysis processors with
#   btagSF_mode: fixedwp
#   btagSF_working_points: [M, T]        # one or several
#   btag_efficiency_file: coffea4bees/metadata/weights/btag_efficiency/<tag>/btagEff_{year}.json
#
#   ./run_container snakemake -s coffea4bees/workflows/Snakefile_btag_efficiency.smk \
#       --configfile coffea4bees/workflows/config/btag_efficiency_run3.yml --cores 4

include: "helpers/resolve_base.smk"
import os
import copy
import yaml

config.setdefault('label', "btag_efficiency")
base_output = config.get('output_path', 'output/btag_efficiency/')
if not base_output.endswith('/'):
    base_output += '/'
BTAGEFF_OUTPUT_PATH = base_output

is_test = config.get('test', False)
if isinstance(is_test, str):
    is_test = is_test.lower() in ("true", "1", "yes")
config['test'] = is_test

container_wrapper = "" if (os.getenv("CI") or not os.path.exists("./run_container")) else "./run_container"
config.setdefault('container_wrapper', container_wrapper)
config.setdefault('analysis_container_wrapper', config.get('container_wrapper', container_wrapper))
config.setdefault('python_bin', os.getenv("CONTAINER_PYTHON", "python"))

if config['test'] or os.getenv("CI"):
    config.setdefault('additional_parameters', "")
else:
    import shutil as _shutil
    _default_condor = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or _shutil.which("condor_submit") is None) else "--shared-dask --condor "
    config.setdefault('additional_parameters', f"{_default_condor}--run-performance".strip())

include: "helpers/common.smk"

BTAGEFF_CFG = resolve_config_section(config, primary_key='btag_efficiency')
BTAGEFF_DATASETS = BTAGEFF_CFG.get('datasets') or []
BTAGEFF_YEARS = [str(y) for y in (BTAGEFF_CFG.get('years') or [])]
if isinstance(BTAGEFF_DATASETS, str):
    BTAGEFF_DATASETS = [d.strip() for d in BTAGEFF_DATASETS.split(",") if d.strip()]
if not BTAGEFF_DATASETS or not BTAGEFF_YEARS:
    raise ValueError("btag_efficiency.datasets and btag_efficiency.years must be set in the config")
if config['test']:
    _test_ds = config.get('test_datasets')
    if _test_ds:
        BTAGEFF_DATASETS = [d.strip() for d in _test_ds.split(",")] if isinstance(_test_ds, str) else list(_test_ds)
    else:
        BTAGEFF_DATASETS = [d for d in BTAGEFF_DATASETS if d in ('ttHbb', 'TTToSemiLeptonic')] or BTAGEFF_DATASETS[:2]
    _test_yrs = config.get('test_years')
    if _test_yrs:
        BTAGEFF_YEARS = [str(y).strip() for y in (_test_yrs.split(",") if isinstance(_test_yrs, str) else _test_yrs)]
    else:
        BTAGEFF_YEARS = [y for y in BTAGEFF_YEARS if y in ('2022_EE', '2024')] or BTAGEFF_YEARS[:1]
BTAGEFF_TAG = str(BTAGEFF_CFG.get('tag', 'v1'))
BTAGEFF_EXTRA_ARGS = BTAGEFF_CFG.get('extra_arguments', "")
# working points the maps are checked for (the maps hold all the working points of the tagger)
BTAGEFF_CHECK_WPS = BTAGEFF_CFG.get('working_points') or []
if isinstance(BTAGEFF_CHECK_WPS, str):
    BTAGEFF_CHECK_WPS = [wp.strip() for wp in BTAGEFF_CHECK_WPS.split(",") if wp.strip()]
BTAGEFF_INSTALL_DIR = BTAGEFF_CFG.get('install_dir', f"coffea4bees/metadata/weights/btag_efficiency/{BTAGEFF_TAG}/")
if not BTAGEFF_INSTALL_DIR.endswith('/'):
    BTAGEFF_INSTALL_DIR += '/'

btageff_config_path = f"{BTAGEFF_OUTPUT_PATH}processor_config.yml"
# one file per dataset x year: they are not merged, the jet columns are large and the maps are
# computed one sample and year at a time
BTAGEFF_JETS = [f"{BTAGEFF_OUTPUT_PATH}singlefiles/jets__{ds}__{yr}.coffea" for ds in BTAGEFF_DATASETS for yr in BTAGEFF_YEARS]
btageff_maps_dir = f"{BTAGEFF_OUTPUT_PATH}efficiency_{BTAGEFF_TAG}/"
# one file per year, with one map per sample (ttbar samples: one per ttB / ttC / ttLF category)
BTAGEFF_MAP_NAMES = [f"btagEff_{yr}.json" for yr in BTAGEFF_YEARS]
BTAGEFF_MAPS = [f"{btageff_maps_dir}{name}" for name in BTAGEFF_MAP_NAMES]
BTAGEFF_INSTALLED_MAPS = [f"{BTAGEFF_INSTALL_DIR}{name}" for name in BTAGEFF_MAP_NAMES]


def get_btageff_processor_config():
    """runner.py config: the btag_efficiency section without the workflow-only keys."""
    res = {k: copy.deepcopy(v) for k, v in BTAGEFF_CFG.items() if k in ('processor', 'dataset_location', 'runner', 'config')}
    res.setdefault('runner', {})
    res['runner']['data_tier'] = 'nanoAOD'
    if config['test']:
        res['dataset_location'] = str(config.get('test_dataset_location', 'coffea4bees/metadata/datasets_ci/btag_efficiency.yml'))
        res['runner']['condor'] = False
        res['runner']['shared_dask'] = False
        res['runner']['run_performance'] = False
        res['runner']['workers'] = 2
        res['runner']['test_files'] = 1
        res['runner']['chunksize'] = int(config.get('test_chunksize', 50000))
        res['runner']['maxchunks'] = int(config.get('test_maxchunks', 4))
    return res


module analysis:
    snakefile: "rules/analysis.smk"
    config: config


rule all_btag_efficiency:
    input:
        BTAGEFF_MAPS,
        f"{btageff_maps_dir}btag_efficiency_summary.yml",
        [] if config['test'] else BTAGEFF_INSTALLED_MAPS

rule create_btag_efficiency_config:
    input: workflow.configfiles if workflow.configfiles else []
    output: btageff_config_path
    run:
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], 'w') as f:
            yaml.dump(get_btageff_processor_config(), f, default_flow_style=False)

use rule analysis_processor from analysis as btag_efficiency_processor with:
    input:
        runner_script = "runner.py",
        config_file = btageff_config_path
    output: f"{BTAGEFF_OUTPUT_PATH}singlefiles/jets__{{dataset}}__{{year}}.coffea"
    log: f"{BTAGEFF_OUTPUT_PATH}logs/processor__{{dataset}}__{{year}}.log"
    params:
        datasets = lambda wildcards: wildcards.dataset,
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-t" if config.get("test", False) else "",
            config.get("additional_parameters", "")
        ])),
        run_container_wrapper = config['analysis_container_wrapper']

rule compute_btag_efficiency:
    input:
        jets = BTAGEFF_JETS,
        script = "src/tools/compute_btag_efficiency.py"
    output:
        maps = BTAGEFF_MAPS,
        summary = f"{btageff_maps_dir}btag_efficiency_summary.yml"
    params:
        output_dir = btageff_maps_dir,
        extra_arguments = BTAGEFF_EXTRA_ARGS,
        working_points = ("--working-points " + " ".join(BTAGEFF_CHECK_WPS)) if BTAGEFF_CHECK_WPS else "",
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    log: f"{BTAGEFF_OUTPUT_PATH}logs/compute_btag_efficiency.log"
    shell:
        """
        set -eo pipefail
        export MPLCONFIGDIR="/tmp/matplotlib_btag_efficiency"
        mkdir -p $MPLCONFIGDIR {params.output_dir}
        {params.run_container_wrapper} {params.python_bin} -m src.tools.compute_btag_efficiency \
            -i {input.jets} -o {params.output_dir} {params.working_points} {params.extra_arguments} 2>&1 | tee {log}
        """

rule install_btag_efficiency:
    input: BTAGEFF_MAPS
    output: BTAGEFF_INSTALLED_MAPS
    params:
        install_dir = BTAGEFF_INSTALL_DIR
    shell:
        """
        set -eo pipefail
        mkdir -p {params.install_dir}
        cp -f {input} {params.install_dir}
        """
