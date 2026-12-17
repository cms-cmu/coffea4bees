# coffea4bees/workflows/Snakefile_PhaseB_4_dilepttbar.smk
# Phase B.4: Independent Dilepton ttbar Control Region Workflow
# Runs the analysis processor with run_dilep_ttbar_crosscheck=True on data + ttbar MC,
# generates dilepton ttbar CR plots (passMuMu, passElMu), and builds an HTML gallery.

include: "helpers/resolve_base.smk"
import os
import yaml

config.setdefault('label', "dilepttbar")
base_output = config.get('output_path', 'output/PhaseB_4_dilepttbar/')
if not base_output.endswith('/'):
    base_output += '/'
if base_output.rstrip('/').endswith('PhaseB_4_dilepttbar') or base_output.rstrip('/').endswith('dilepttbar'):
    B4_OUTPUT_PATH = base_output
else:
    B4_OUTPUT_PATH = os.path.join(base_output, 'PhaseB_4_dilepttbar/')
if not B4_OUTPUT_PATH.endswith('/'):
    B4_OUTPUT_PATH += '/'

config.setdefault('test', False)
is_test = config.get('test', False)
if isinstance(is_test, str):
    is_test = is_test.lower() in ("true", "1", "yes")
config['test'] = is_test
if is_test:
    os.environ["MKL_CBWR"] = "COMPATIBLE"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

container_wrapper = "" if (os.getenv("CI") or not os.path.exists("./run_container")) else "./run_container"
config.setdefault('container_wrapper', container_wrapper)
config.setdefault('analysis_container_wrapper', config.get('container_wrapper', container_wrapper))
python_bin = os.getenv("CONTAINER_PYTHON", "python")
config.setdefault('python_bin', python_bin)

if config.get('test', False) or os.getenv("CI"):
    config.setdefault('additional_parameters', "")
else:
    import shutil as _shutil
    _default_condor = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or _shutil.which("condor_submit") is None) else "--shared-dask --condor "
    config.setdefault('additional_parameters', f"{_default_condor}--run-performance".strip())

if is_test and isinstance(config.get('test_year_eras'), dict):
    config['year_eras'] = config['test_year_eras']
elif config.get('years') and isinstance(config.get('year_eras'), dict):
    _allowed_years = {str(y) for y in (config['years'] if isinstance(config['years'], (list, tuple)) else [config['years']])}
    config['year_eras'] = {y: eras for y, eras in config['year_eras'].items() if str(y) in _allowed_years}

years = list(config['year_eras'].keys()) if 'year_eras' in config and isinstance(config['year_eras'], dict) else config.get('years', config.get('year', ['UL18']))
if isinstance(years, str):
    years = [years]

year_eras = config.get('year_eras') if isinstance(config.get('year_eras'), dict) else {}
DATA_YEAR_ERA = [(str(yr), era) for yr, eras in year_eras.items() for era in eras]
DATA_YEARS = [str(y) for y in year_eras.keys()] if year_eras else [str(y) for y in years]

raw_datasets = (
    config.get('dilepttbar_datasets')
    or config.get('dataset')
    or config.get('datasets')
    or ['data', 'TTToSemiLeptonic', 'TTTo2L2Nu', 'TTToHadronic']
)
if isinstance(raw_datasets, str):
    raw_datasets = [d.strip() for d in raw_datasets.split(",") if d.strip()]

DILEP_DATASETS = [d for d in raw_datasets if d == 'data' or d.startswith('TT')]
if not DILEP_DATASETS:
    DILEP_DATASETS = ['data', 'TTToSemiLeptonic', 'TTTo2L2Nu', 'TTToHadronic']
HAS_DATA = 'data' in DILEP_DATASETS
MC_DATASETS = [d for d in DILEP_DATASETS if d != 'data']

include: "helpers/common.smk"

dilepttbar_config_path = f"{B4_OUTPUT_PATH}config/dilepttbar_config.yml"
dilepttbar_plot_config = config.get('dilepttbar_plot_config', "coffea4bees/plots/metadata/plots_dilepttbar.yml")

def get_dilepttbar_config():
    res = resolve_config_section(config, primary_key='dilepttbar', fallback_keys=['analysis_config', 'analysis', 'jcm'])
    if 'config' not in res or not isinstance(res['config'], dict):
        res['config'] = {}
    res['config']['apply_JCM'] = False
    res['config']['apply_FvT'] = False
    res['config']['run_SvB'] = False
    res['config']['run_dilep_ttbar_crosscheck'] = True
    res['config']['fill_histograms'] = 'kinematics'
    res['config']['plot_ttbar_with_weights'] = False
    res['config']['subtract_ttbar_with_weights'] = False
    for k in list(res['config'].keys()):
        if k.startswith('SvB') or k == 'FvT':
            res['config'][k] = None
    res['config']['friends_include'] = ['trigWeight']
    res['config'].pop('friends', None)
    res['config'].pop('svb_binning_file', None)

    if config.get("test", False):
        if 'runner' not in res or not isinstance(res['runner'], dict):
            res['runner'] = {}
        res['runner']['condor'] = False
        res['runner']['shared_dask'] = False
        res['runner']['run_performance'] = False
        res['runner'].setdefault('test_files', 1)
        res['runner']['maxchunks'] = 1
        res['runner']['chunksize'] = int(config.get('test_chunksize', 30000))
        res['runner'].setdefault('workers', 4)

    if config.get('processor'):
        res['processor'] = config['processor']
    if config.get('dataset_location'):
        res['dataset_location'] = config['dataset_location']
    elif 'dataset_location' not in res or not res['dataset_location']:
        res['dataset_location'] = "coffea4bees/metadata/datasets/"

    return res

module analysis:
    snakefile: "rules/analysis.smk"
    config: config

rule all_dilepttbar:
    input:
        f"{B4_OUTPUT_PATH}histAll_dilepttbar.coffea",
        f"{B4_OUTPUT_PATH}plots_dilepttbar/plots_done.txt"

rule create_dilepttbar_config:
    input: workflow.configfiles if workflow.configfiles else []
    output: dilepttbar_config_path
    run:
        import os, yaml
        cfg = get_dilepttbar_config()
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

DATA_FILES = [f"{B4_OUTPUT_PATH}singlefiles/hist_data__{yr}_{era}.coffea" for yr, era in DATA_YEAR_ERA] if HAS_DATA else []

if HAS_DATA:
    use rule analysis_processor from analysis as analysis_data_dilepttbar with:
        input:
            runner_script = "runner.py",
            config_file = dilepttbar_config_path
        output: f"{B4_OUTPUT_PATH}singlefiles/hist_data__{{year}}_{{era}}.coffea"
        log: f"{B4_OUTPUT_PATH}logs/analysis_data__{{year}}_{{era}}.log"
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

if is_test:
    MC_FILES = [f"{B4_OUTPUT_PATH}singlefiles/hist__MC__{yr}.coffea" for yr in DATA_YEARS] if MC_DATASETS else []
    if MC_DATASETS:
        use rule analysis_processor from analysis as analysis_MC_dilepttbar with:
            input:
                runner_script = "runner.py",
                config_file = dilepttbar_config_path
            output: f"{B4_OUTPUT_PATH}singlefiles/hist__MC__{{year}}.coffea"
            log: f"{B4_OUTPUT_PATH}logs/analysis__MC_{{year}}.log"
            params:
                datasets = " ".join(MC_DATASETS),
                years = lambda wildcards: wildcards.year,
                config = lambda wildcards, input: input.config_file,
                extra_arguments = lambda wildcards: " ".join(filter(None, [
                    "-t",
                    config.get("additional_parameters", "")
                ])),
                run_container_wrapper = config['analysis_container_wrapper']
else:
    MC_FILES = [f"{B4_OUTPUT_PATH}singlefiles/hist__{ds}__{yr}.coffea" for ds in MC_DATASETS for yr in DATA_YEARS]
    if MC_DATASETS:
        use rule analysis_processor from analysis as analysis_MC_dilepttbar with:
            input:
                runner_script = "runner.py",
                config_file = dilepttbar_config_path
            output: f"{B4_OUTPUT_PATH}singlefiles/hist__{{dataset}}__{{year}}.coffea"
            log: f"{B4_OUTPUT_PATH}logs/analysis__{{dataset}}_{{year}}.log"
            params:
                datasets = lambda wildcards: wildcards.dataset,
                years = lambda wildcards: wildcards.year,
                config = lambda wildcards, input: input.config_file,
                extra_arguments = lambda wildcards: config.get("additional_parameters", ""),
                run_container_wrapper = config['analysis_container_wrapper']

use rule merging_coffea_files from analysis as merge_dilepttbar with:
    input:
        files = DATA_FILES + MC_FILES
    output: f"{B4_OUTPUT_PATH}histAll_dilepttbar.coffea"
    log: f"{B4_OUTPUT_PATH}logs/merge_dilepttbar.log"
    params:
        run_performance = False,
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python"),
        input_files = lambda wildcards, input: " ".join([f for f in (input.files if hasattr(input, 'files') else input) if not f.endswith('.py')])

rule make_plots_dilepttbar:
    input:
        coffea_file = f"{B4_OUTPUT_PATH}histAll_dilepttbar.coffea",
        metadata_file = dilepttbar_plot_config,
        plot_script = "coffea4bees/plots/makePlots_dilepttbar.py"
    output: f"{B4_OUTPUT_PATH}plots_dilepttbar/plots_done.txt"
    log: f"{B4_OUTPUT_PATH}logs/make_plots_dilepttbar.log"
    params:
        output_dir = f"{B4_OUTPUT_PATH}plots_dilepttbar/",
        year_arg = lambda wildcards: DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII"),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        export MPLCONFIGDIR="/tmp/matplotlib"
        mkdir -p $MPLCONFIGDIR $(dirname {output}) $(dirname {log})

        echo "Making dilepton ttbar CR plots" 2>&1 | tee {log}
        {params.run_container_wrapper} {params.python_bin} {input.plot_script} {input.coffea_file} \
            -o {params.output_dir} -m {input.metadata_file} -f png --year {params.year_arg} 2>&1 | tee -a {log}

        if [ -f src/plotting/make_gallery.py ]; then
            echo "Making dilepton ttbar CR gallery" 2>&1 | tee -a {log}
            {params.run_container_wrapper} {params.python_bin} src/plotting/make_gallery.py {params.output_dir} \
                -m {input.metadata_file} --title Dilepton_ttbar_CR 2>&1 | tee -a {log}
        else
            echo "src/plotting/make_gallery.py not found; skipping gallery" 2>&1 | tee -a {log}
        fi
        touch {output}
        """

localrules: all_dilepttbar, create_dilepttbar_config, merge_dilepttbar, make_plots_dilepttbar
