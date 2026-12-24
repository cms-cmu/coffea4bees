# coffea4bees/workflows/Snakefile_PhaseB_1_computeJCM.smk
# Phase B.1: Jet Combinatoric Model Computation Workflow

include: "helpers/resolve_base.smk"
import os
import copy
import yaml
import re

# Fallback defaults for backwards compatibility or running direct
config.setdefault('label', "computeJCM")
base_output = config.get('output_path', 'output/PhaseB_1_computeJCM/')
if not base_output.endswith('/'):
    base_output += '/'
if base_output.rstrip('/').endswith('computeJCM') or base_output.rstrip('/').endswith('PhaseB_1_computeJCM'):
    JCM_OUTPUT_PATH = base_output
else:
    JCM_OUTPUT_PATH = os.path.join(base_output, 'PhaseB_1_computeJCM/')
if not JCM_OUTPUT_PATH.endswith('/'):
    JCM_OUTPUT_PATH += '/'

config.setdefault('test', False)

datasets = config.get('jcm_datasets', config.get('jcm', {}).get('datasets', ['data', 'TTToSemiLeptonic', 'TTTo2L2Nu', 'TTToHadronic']))
if isinstance(datasets, str):
    datasets = [d.strip() for d in datasets.split(",") if d.strip()]
JCM_DATASETS = datasets

# Parse boolean for test flag
is_test = config.get('test', False)
if isinstance(is_test, str):
    is_test = is_test.lower() in ("true", "1", "yes")
config['test'] = is_test
if is_test:
    os.environ["MKL_CBWR"] = "COMPATIBLE"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

# Container and python bin
container_wrapper = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or not os.path.exists("./run_container")) else "./run_container"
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

DATA_YEAR_ERA = [(str(yr), era) for yr, eras in config['year_eras'].items() for era in eras]
DATA_YEARS = [str(y) for y in config['year_eras'].keys()] if 'year_eras' in config and isinstance(config['year_eras'], dict) else [str(y) for y in years]
MC_DATASETS = [d for d in JCM_DATASETS if d != 'data']

ci_base = config.get('output_path', base_output)
if not ci_base.endswith('/'):
    ci_base += '/'
if ci_base.rstrip('/').endswith('classifier_inputs') or ci_base.rstrip('/').endswith('PhaseB_2_classifier_inputs'):
    CI_OUTPUT_PATH = ci_base
else:
    CI_OUTPUT_PATH = os.path.join(ci_base, 'PhaseB_2_classifier_inputs/')
if not CI_OUTPUT_PATH.endswith('/'):
    CI_OUTPUT_PATH += '/'

raw_ci_datasets = (
    config.get('classifier_inputs', {}).get('datasets')
    or config.get('classifier_inputs_datasets')
    or config.get('dataset')
    or config.get('datasets', JCM_DATASETS)
)
if isinstance(raw_ci_datasets, str):
    raw_ci_datasets = [d.strip() for d in raw_ci_datasets.split(",") if d.strip()]

if is_test and config.get('dataset'):
    _allowed_ds = set(config['dataset'] if isinstance(config['dataset'], list) else [d.strip() for d in str(config['dataset']).split(",") if d.strip()]) | set(JCM_DATASETS)
    raw_ci_datasets = [d for d in raw_ci_datasets if d in _allowed_ds]

PASS2_MC_DATASETS = list(dict.fromkeys([d for d in raw_ci_datasets if d != 'data'] + MC_DATASETS))

tag = config.get('tag', "2024_v2")
per_year_jcm = bool(config.get('per_year_jcm', False))

include: "helpers/common.smk"

def _get_base_jcm_config():
    res = resolve_config_section(config, primary_key='jcm', fallback_keys=['analysis_config', 'analysis'])
    
    if 'config' not in res or not isinstance(res['config'], dict):
        res['config'] = {}
    res['config']['apply_JCM'] = False
    res['config']['apply_FvT'] = False
    res['config']['run_SvB'] = False
    for k in list(res['config'].keys()):
        if k.startswith('SvB') or k == 'FvT':
            res['config'][k] = None
    # Keep friend_file: it also carries the trigWeight friend (trigger efficiency SFs for MC).
    # Nulling it here silently dropped the trigger weight for all ttbar MC (the warning only
    # shows in the dask workers) and inflated the 3b ttbar subtraction, worst for UL17/UL18.
    # FvT/SvB friends are not loaded because apply_FvT / run_SvB are False (same as Phase B.2).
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
        if res['config'].get('top_reconstruction') == 'slow':
            res['config']['top_reconstruction'] = 'fast'

    return res


def get_raw_jcm_config():
    res = _get_base_jcm_config()
    jcm_cfg = (config.get('jcm', {}) or {}).get('config', {}) or {}
    # Pass 1 (NoJCM) only needs jet-multiplicity histograms for JCM fitting and cutflows.
    # Override via jcm.config.fill_histograms='kinematics' (and top_reconstruction='fast') if full NoJCM plots are desired.
    res['config']['fill_histograms'] = jcm_cfg.get('fill_histograms', 'jcm')
    res['config']['top_reconstruction'] = jcm_cfg.get('top_reconstruction', None)
    return res

jcm_config_path = f"{JCM_OUTPUT_PATH}analysis_config_noJCM.yml"
jcm_file_path = f"{JCM_OUTPUT_PATH}JCM_{tag}/jetCombinatoricModel_SB_{tag}.yml"

if per_year_jcm:
    ALL_JCM_FILES = [f"{JCM_OUTPUT_PATH}JCM_{tag}/jetCombinatoricModel_SB_{tag}_{yr}.yml" for yr in DATA_YEARS]
else:
    ALL_JCM_FILES = [jcm_file_path]

# Second pass: rerun the same datasets with the freshly fitted JCM applied
# (still no FvT / SvB — those come from Phases C/D), then plot with the NoFvT config.
wjcm_config_path = f"{JCM_OUTPUT_PATH}analysis_config_wJCM.yml"
wjcm_plot_config = config.get('jcm_plot_config', config.get('jcm', {}).get('plot_config', "coffea4bees/plots/metadata/plotsAllNoFvT.yml"))

def get_raw_wjcm_config():
    res = _get_base_jcm_config()
    jcm_cfg = (config.get('jcm', {}) or {}).get('config', {}) or {}
    res['config']['fill_histograms'] = jcm_cfg.get('fill_histograms', 'kinematics')
    res['config']['apply_JCM'] = True
    if per_year_jcm:
        res['config']['JCM_file'] = {
            yr: f"{JCM_OUTPUT_PATH}JCM_{tag}/jetCombinatoricModel_SB_{tag}_{yr}.yml"
            for yr in DATA_YEARS
        }
    else:
        res['config']['JCM_file'] = jcm_file_path

    res['config']['fill_histograms'] = (config.get('jcm', {}) or {}).get('config', {}).get('fill_histograms_wJCM', 'kinematics+pairing')
    res['config']['run_dilep_ttbar_crosscheck'] = bool(jcm_cfg.get('run_dilep_ttbar_crosscheck', True))

    # Merge classifier_inputs settings into the second pass so friend tree generation
    # runs in the exact same processor execution as histogram filling
    ci_block = resolve_config_section(config, primary_key='classifier_inputs', fallback_keys=['analysis_config', 'analysis'])
    ci_cfg = (config.get('classifier_inputs', {}) or {}).get('config', {})
    default_ci_out = CI_OUTPUT_PATH
    if config.get("test", False):
        make_ci = default_ci_out
    else:
        make_ci = ci_cfg.get('make_classifier_input') or (ci_block.get('config', {}) if isinstance(ci_block, dict) else {}).get('make_classifier_input') or default_ci_out
    res['config']['make_classifier_input'] = make_ci

    # Ensure processor and dataset_location match classifier_inputs if specified
    if config.get('classifier_inputs_dataset_location'):
        res['dataset_location'] = config['classifier_inputs_dataset_location']
    elif 'dataset_location' not in res or not res['dataset_location']:
        res['dataset_location'] = config.get('dataset_location', "coffea4bees/metadata/datasets/")
    if config.get('processor'):
        res['processor'] = config['processor']

    return res

### Including modules
module analysis:
    snakefile: "rules/analysis.smk"
    config: config

# Cutflow references (like the CI known counts): production compares against
# coffea4bees/analysis/tests/known_fullCounts_JCM_<pass>.yml, test mode against
# known_Counts_JCM_<pass>.yml; override with jcm_known_counts_<pass>[_test] in the config.
# A missing reference only dumps the cutflow (no comparison), so the first run of a new
# baseline produces the file to bless.
# SR/SB also before the MC trigger weight (`*_woTrig`), so the closure table shows what the
# trigger SF does to the 3b ttbar subtraction per region (a missing trigger weight is then
# visible as identical rows instead of hiding in the worker logs).
JCM_CUTFLOW_LIST = "passJetMult,passPreSel,passDiJetMass,SR_woTrig,SR,SB_woTrig,SB"

def jcm_known_cutflow_flag(pass_name):
    if config.get("test", False):
        label = config.get("label", "TEST")
        cand = f"coffea4bees/analysis/tests/known_Counts_JCM_{pass_name}_{label}.yml"
        f = config.get(f"jcm_known_counts_{pass_name}_test") or (
            cand if os.path.exists(cand) else f"coffea4bees/analysis/tests/known_Counts_JCM_{pass_name}.yml"
        )
    else:
        f = config.get(f"jcm_known_counts_{pass_name}") or f"coffea4bees/analysis/tests/known_fullCounts_JCM_{pass_name}.yml"
    return f'--known-cutflow "{f}"' if (f and f != "none" and os.path.exists(f)) else '--known-cutflow "none"'

rule output_computeJCM:
    input:
        ALL_JCM_FILES,
        f"{JCM_OUTPUT_PATH}JCM_{tag}/index.html",
        f"{JCM_OUTPUT_PATH}histAll_wJCM.coffea",
        f"{JCM_OUTPUT_PATH}plots_wJCM/plots_done.txt",
        f"{JCM_OUTPUT_PATH}plots_pairing_wJCM/index.html",
        f"{JCM_OUTPUT_PATH}plots_dilepttbar/plots_done.txt",
        f"{JCM_OUTPUT_PATH}cutflow_validation_NoJCM.txt",
        f"{JCM_OUTPUT_PATH}cutflow_validation_wJCM.txt",
        f"{JCM_OUTPUT_PATH}cutflow_NoJCM.html",
        f"{JCM_OUTPUT_PATH}cutflow_wJCM.html",
        f"{CI_OUTPUT_PATH}classifier_inputs_friends.json"
    run:
        import os
        legacy_jcm = os.path.join(base_output, 'computeJCM')
        if os.path.abspath(legacy_jcm) != os.path.abspath(JCM_OUTPUT_PATH.rstrip('/')):
            if not os.path.exists(legacy_jcm) and not os.path.islink(legacy_jcm):
                try:
                    os.symlink(os.path.basename(JCM_OUTPUT_PATH.rstrip('/')), legacy_jcm)
                except OSError:
                    pass
        legacy_ci = os.path.join(base_output, 'classifier_inputs')
        if os.path.abspath(legacy_ci) != os.path.abspath(CI_OUTPUT_PATH.rstrip('/')):
            if not os.path.exists(legacy_ci) and not os.path.islink(legacy_ci):
                try:
                    os.symlink(os.path.basename(CI_OUTPUT_PATH.rstrip('/')), legacy_ci)
                except OSError:
                    pass

rule create_noJCM_config:
    input: workflow.configfiles if workflow.configfiles else []
    output: jcm_config_path
    run:
        import yaml, os
        cfg = get_raw_jcm_config()
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

use rule analysis_processor from analysis as analysis_data_noJCM with:
    input: 
        runner_script = "runner.py",
        config_file = jcm_config_path
    output: f"{JCM_OUTPUT_PATH}singlefiles/hist_data__{{year}}_{{era}}_NoJCM.coffea"
    log: f"{JCM_OUTPUT_PATH}logs/analysis_data__{{year}}_{{era}}.log"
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
    NOJCM_MC_FILES = [f"{JCM_OUTPUT_PATH}singlefiles/hist__MC__{yr}_NoJCM.coffea" for yr in DATA_YEARS] if MC_DATASETS else []
    if MC_DATASETS:
        use rule analysis_processor from analysis as analysis_MC_noJCM with:
            input:
                runner_script = "runner.py",
                config_file = jcm_config_path
            output: f"{JCM_OUTPUT_PATH}singlefiles/hist__MC__{{year}}_NoJCM.coffea"
            log: f"{JCM_OUTPUT_PATH}logs/analysis__MC_{{year}}.log"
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
    NOJCM_MC_FILES = [f"{JCM_OUTPUT_PATH}singlefiles/hist__{ds}__{yr}_NoJCM.coffea" for ds in MC_DATASETS for yr in DATA_YEARS]
    use rule analysis_processor from analysis as analysis_MC_noJCM with:
        input: 
            runner_script = "runner.py",
            config_file = jcm_config_path
        output: f"{JCM_OUTPUT_PATH}singlefiles/hist__{{dataset}}__{{year}}_NoJCM.coffea"
        log: f"{JCM_OUTPUT_PATH}logs/analysis__{{dataset}}_{{year}}.log"
        params:
            datasets = lambda wildcards: wildcards.dataset,
            years = lambda wildcards: wildcards.year,
            config = lambda wildcards, input: input.config_file,
            extra_arguments = lambda wildcards: " ".join(filter(None, [
                config.get("additional_parameters", "")
            ])),
            run_container_wrapper = config['analysis_container_wrapper']

use rule merging_coffea_files from analysis as merge_noJCM with:
    input:
        files = [f"{JCM_OUTPUT_PATH}singlefiles/hist_data__{yr}_{era}_NoJCM.coffea" for yr, era in DATA_YEAR_ERA] + NOJCM_MC_FILES,
        script = "src/tools/merge_coffea_files.py"
    output: f"{JCM_OUTPUT_PATH}histAll_NoJCM.coffea"
    log: f"{JCM_OUTPUT_PATH}logs/merge_noJCM.log"
    params:
        run_performance = False,
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python"),
        input_files = lambda wildcards, input: " ".join([f for f in (input.files if hasattr(input, 'files') else input) if not f.endswith('.py')])

if per_year_jcm:
    rule make_new_JCM_per_year:
        input: f"{JCM_OUTPUT_PATH}histAll_NoJCM.coffea"
        output: f"{JCM_OUTPUT_PATH}JCM_{tag}/jetCombinatoricModel_SB_{tag}_{{year}}.yml"
        params:
            extra_arguments = (
                config.get('jcm_extra_arguments', "")
                if (not config.get("test", False) or "--jcm_config" in config.get('jcm_extra_arguments', ""))
                else (config.get('jcm_extra_arguments', "") + " --jcm_config coffea4bees/analysis/jcm_tools/metadata/test_jcm_config.yml").strip()
            ),
            tag = lambda wildcards: f"{tag}_{wildcards.year}",
            region = "SB",
            output_dir = f"{JCM_OUTPUT_PATH}JCM_{tag}/plots_{{year}}/",
            run_container_wrapper = config['analysis_container_wrapper'],
            python_bin = lambda wildcards: config.get("python_bin", "python")
        log: f"{JCM_OUTPUT_PATH}logs/make_JCM_{{year}}.log"
        shell:
            """
            set -eo pipefail
            export MPLCONFIGDIR="/tmp/matplotlib_{wildcards.year}"
            mkdir -p $MPLCONFIGDIR {params.output_dir}
            echo "Computing JCM for year {wildcards.year}" 2>&1 | tee -a {log}
            {params.run_container_wrapper} {params.python_bin} coffea4bees/analysis/jcm_tools/make_jcm_weights.py \
                -o {params.output_dir} \
                -r {params.region} \
                -i {input} \
                -y {wildcards.year} \
                -w {params.tag} \
                {params.extra_arguments} 2>&1 | tee -a {log}
            cp -f {params.output_dir}jetCombinatoricModel_{params.region}_{params.tag}.yml {output}
            """
else:
    use rule make_JCM from analysis as make_new_JCM with:
        input: f"{JCM_OUTPUT_PATH}histAll_NoJCM.coffea"
        output: jcm_file_path
        params:
            extra_arguments = (
                config.get('jcm_extra_arguments', "")
                if (not config.get("test", False) or "--jcm_config" in config.get('jcm_extra_arguments', ""))
                else (config.get('jcm_extra_arguments', "") + " --jcm_config coffea4bees/analysis/jcm_tools/metadata/test_jcm_config.yml").strip()
            ),
            tag = tag,
            output_dir = f"{JCM_OUTPUT_PATH}JCM_{tag}/",
            run_container_wrapper = config['analysis_container_wrapper'],
            python_bin = lambda wildcards: config.get("python_bin", "python")
        log: f"{JCM_OUTPUT_PATH}logs/make_JCM.log"

rule make_jcm_gallery:
    input: ALL_JCM_FILES
    output: f"{JCM_OUTPUT_PATH}JCM_{tag}/index.html"
    log: f"{JCM_OUTPUT_PATH}logs/make_jcm_gallery.log"
    params:
        jcm_dir = f"{JCM_OUTPUT_PATH}JCM_{tag}/",
        title = f"JCM_{tag}_fit_plots",
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        if [ -f src/plotting/make_gallery.py ]; then
            echo "Making JCM fit gallery" 2>&1 | tee {log}
            {params.run_container_wrapper} {params.python_bin} src/plotting/make_gallery.py {params.jcm_dir} --title {params.title} 2>&1 | tee -a {log}
        else
            echo "src/plotting/make_gallery.py not found in this barista checkout; skipping JCM gallery" 2>&1 | tee {log}
            echo "<p>JCM fit gallery not available</p>" > {output}
        fi
        """

# ---------------------------------------------------------------------------
# Second pass: same datasets, fitted JCM applied (apply_JCM: true, JCM_file -> fit above)
# ---------------------------------------------------------------------------
rule create_wJCM_config:
    input:
        jcm_file = ALL_JCM_FILES,
        configfiles = workflow.configfiles if workflow.configfiles else []
    output: wjcm_config_path
    run:
        import yaml, os
        cfg = get_raw_wjcm_config()
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

rule analysis_data_wJCM:
    input:
        runner_script = "runner.py",
        config_file = wjcm_config_path,
        jcm_file = (lambda wildcards: f"{JCM_OUTPUT_PATH}JCM_{tag}/jetCombinatoricModel_SB_{tag}_{wildcards.year}.yml" if per_year_jcm else jcm_file_path)
    output:
        coffea = f"{JCM_OUTPUT_PATH}singlefiles/hist_data__{{year}}_{{era}}_wJCM.coffea",
        json = f"{CI_OUTPUT_PATH}classifier_inputs_data__{{year}}_{{era}}.json"
    log: f"{JCM_OUTPUT_PATH}logs/analysis_data__{{year}}_{{era}}_wJCM.log"
    params:
        datasets = "data",
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        processor = lambda wildcards: get_raw_wjcm_config().get('processor', config.get('processor', 'coffea4bees/analysis/processors/processor_HH4b.py')),
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            f"--eras {wildcards.era}",
            "-t" if config.get("test", False) else "",
            config.get("additional_parameters", "")
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.coffea}) $(dirname {output.json}) $(dirname {log})

        {params.run_container_wrapper} {params.python_bin} runner.py {params.config} \
            --processor {params.processor} \
            --datasets {params.datasets} \
            --years {params.years} \
            --output-path $(dirname {output.coffea})/ \
            --output $(basename {output.coffea}) \
            {params.extra_arguments} 2>&1 | tee {log}

        generated_json="$(dirname {output.coffea})/$(basename {output.coffea} .coffea).json"
        if [ -f "$generated_json" ]; then
            mv -f "$generated_json" {output.json}
        else
            echo "ERROR: Expected friend tree json $generated_json not created by runner.py" 2>&1 | tee -a {log}
            exit 1
        fi
        """

if is_test:
    WJCM_MC_FILES = [f"{JCM_OUTPUT_PATH}singlefiles/hist__MC__{yr}_wJCM.coffea" for yr in DATA_YEARS] if PASS2_MC_DATASETS else []
    CI_MC_JSON_FILES = [f"{CI_OUTPUT_PATH}classifier_inputs_MC__{yr}.json" for yr in DATA_YEARS] if PASS2_MC_DATASETS else []
    if PASS2_MC_DATASETS:
        rule analysis_MC_wJCM:
            input:
                runner_script = "runner.py",
                config_file = wjcm_config_path,
                jcm_file = (lambda wildcards: f"{JCM_OUTPUT_PATH}JCM_{tag}/jetCombinatoricModel_SB_{tag}_{wildcards.year}.yml" if per_year_jcm else jcm_file_path)
            output:
                coffea = f"{JCM_OUTPUT_PATH}singlefiles/hist__MC__{{year}}_wJCM.coffea",
                json = f"{CI_OUTPUT_PATH}classifier_inputs_MC__{{year}}.json"
            log: f"{JCM_OUTPUT_PATH}logs/analysis__MC_{{year}}_wJCM.log"
            params:
                datasets = " ".join(PASS2_MC_DATASETS),
                years = lambda wildcards: wildcards.year,
                config = lambda wildcards, input: input.config_file,
                processor = lambda wildcards: get_raw_wjcm_config().get('processor', config.get('processor', 'coffea4bees/analysis/processors/processor_HH4b.py')),
                extra_arguments = lambda wildcards: " ".join(filter(None, [
                    "-t",
                    config.get("additional_parameters", "")
                ])),
                run_container_wrapper = config['analysis_container_wrapper'],
                python_bin = lambda wildcards: config.get("python_bin", "python")
            shell:
                """
                set -eo pipefail
                mkdir -p $(dirname {output.coffea}) $(dirname {output.json}) $(dirname {log})

                {params.run_container_wrapper} {params.python_bin} runner.py {params.config} \
                    --processor {params.processor} \
                    --datasets {params.datasets} \
                    --years {params.years} \
                    --output-path $(dirname {output.coffea})/ \
                    --output $(basename {output.coffea}) \
                    {params.extra_arguments} 2>&1 | tee {log}

                generated_json="$(dirname {output.coffea})/$(basename {output.coffea} .coffea).json"
                if [ -f "$generated_json" ]; then
                    mv -f "$generated_json" {output.json}
                else
                    echo "ERROR: Expected friend tree json $generated_json not created by runner.py" 2>&1 | tee -a {log}
                    exit 1
                fi
                """
else:
    WJCM_MC_FILES = [f"{JCM_OUTPUT_PATH}singlefiles/hist__{ds}__{yr}_wJCM.coffea" for ds in PASS2_MC_DATASETS for yr in DATA_YEARS]
    CI_MC_JSON_FILES = [f"{CI_OUTPUT_PATH}classifier_inputs_dataset_{ds}__{yr}.json" for ds in PASS2_MC_DATASETS for yr in DATA_YEARS]
    rule analysis_MC_wJCM:
        input:
            runner_script = "runner.py",
            config_file = wjcm_config_path,
            jcm_file = (lambda wildcards: f"{JCM_OUTPUT_PATH}JCM_{tag}/jetCombinatoricModel_SB_{tag}_{wildcards.year}.yml" if per_year_jcm else jcm_file_path)
        output:
            coffea = f"{JCM_OUTPUT_PATH}singlefiles/hist__{{dataset}}__{{year}}_wJCM.coffea",
            json = f"{CI_OUTPUT_PATH}classifier_inputs_dataset_{{dataset}}__{{year}}.json"
        log: f"{JCM_OUTPUT_PATH}logs/analysis__{{dataset}}_{{year}}_wJCM.log"
        params:
            datasets = lambda wildcards: wildcards.dataset,
            years = lambda wildcards: wildcards.year,
            config = lambda wildcards, input: input.config_file,
            processor = lambda wildcards: get_raw_wjcm_config().get('processor', config.get('processor', 'coffea4bees/analysis/processors/processor_HH4b.py')),
            extra_arguments = lambda wildcards: " ".join(filter(None, [
                config.get("additional_parameters", "")
            ])),
            run_container_wrapper = config['analysis_container_wrapper'],
            python_bin = lambda wildcards: config.get("python_bin", "python")
        shell:
            """
            set -eo pipefail
            mkdir -p $(dirname {output.coffea}) $(dirname {output.json}) $(dirname {log})

            {params.run_container_wrapper} {params.python_bin} runner.py {params.config} \
                --processor {params.processor} \
                --datasets {params.datasets} \
                --years {params.years} \
                --output-path $(dirname {output.coffea})/ \
                --output $(basename {output.coffea}) \
                {params.extra_arguments} 2>&1 | tee {log}

            generated_json="$(dirname {output.coffea})/$(basename {output.coffea} .coffea).json"
            if [ -f "$generated_json" ]; then
                mv -f "$generated_json" {output.json}
            else
                echo "ERROR: Expected friend tree json $generated_json not created by runner.py" 2>&1 | tee -a {log}
                exit 1
            fi
            """

use rule merging_coffea_files from analysis as merge_wJCM with:
    input:
        files = [f"{JCM_OUTPUT_PATH}singlefiles/hist_data__{yr}_{era}_wJCM.coffea" for yr, era in DATA_YEAR_ERA] + WJCM_MC_FILES,
        script = "src/tools/merge_coffea_files.py"
    output: f"{JCM_OUTPUT_PATH}histAll_wJCM.coffea"
    log: f"{JCM_OUTPUT_PATH}logs/merge_wJCM.log"
    params:
        run_performance = False,
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python"),
        input_files = lambda wildcards, input: " ".join([f for f in (input.files if hasattr(input, 'files') else input) if not f.endswith('.py')])

all_ci_json_files = (
    [f"{CI_OUTPUT_PATH}classifier_inputs_data__{y}_{era}.json" for y, era in DATA_YEAR_ERA] +
    CI_MC_JSON_FILES
)

rule merge_classifier_inputs_friends:
    input: all_ci_json_files
    output: f"{CI_OUTPUT_PATH}classifier_inputs_friends.json"
    log: f"{CI_OUTPUT_PATH}logs/merge_classifier_inputs_friends.log"
    params:
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output}) $(dirname {log})
        echo "Merging classifier inputs friend tree JSON files" 2>&1 | tee {log}
        {params.run_container_wrapper} {params.python_bin} -m src.friendtrees.merge_friend_meta \
            -i {input} \
            -o {output} 2>&1 | tee -a {log}
        """

rule all_classifier_inputs:
    input:
        f"{CI_OUTPUT_PATH}classifier_inputs_friends.json"

use rule make_plots from analysis as make_plots_wJCM with:
    input:
        coffea_file = f"{JCM_OUTPUT_PATH}histAll_wJCM.coffea",
        metadata_file = wjcm_plot_config,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{JCM_OUTPUT_PATH}plots_wJCM/plots_done.txt"
    params:
        output_dir = f"{JCM_OUTPUT_PATH}plots_wJCM/",
        metadata = wjcm_plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-f png",
            "--year " + (DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII")),
            ("--thresholds " + str(config.get("candidates_selection_cfg") or config.get("analysis_config", {}).get("config", {}).get("candidates_selection_cfg"))) if (config.get("candidates_selection_cfg") or config.get("analysis_config", {}).get("config", {}).get("candidates_selection_cfg")) else "",
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    log: f"{JCM_OUTPUT_PATH}logs/make_plots_wJCM.log"

rule make_pairing_plots_wJCM:
    input:
        coffea_file = f"{JCM_OUTPUT_PATH}histAll_wJCM.coffea",
        plot_script = "coffea4bees/plots/makePlots_ttHbb_2Dplots.py"
    output:
        done = f"{JCM_OUTPUT_PATH}plots_pairing_wJCM/plots_done.txt"
    params:
        output_dir = f"{JCM_OUTPUT_PATH}plots_pairing_wJCM/",
        year = lambda wildcards: DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII"),
        thresholds_flag = lambda wildcards: ("--thresholds " + str(config.get("candidates_selection_cfg") or config.get("analysis_config", {}).get("config", {}).get("candidates_selection_cfg"))) if (config.get("candidates_selection_cfg") or config.get("analysis_config", {}).get("config", {}).get("candidates_selection_cfg")) else "",
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    log: f"{JCM_OUTPUT_PATH}logs/make_pairing_plots_wJCM.log"
    shell:
        """
        set -eo pipefail
        mkdir -p {params.output_dir} $(dirname {log})
        echo "Making wJCM pairing study 2D plots" 2>&1 | tee {log}
        {params.run_container_wrapper} {params.python_bin} {input.plot_script} \
            {input.coffea_file} \
            -o {params.output_dir} \
            --year {params.year} \
            --pairing-study \
            -f png \
            {params.thresholds_flag} 2>&1 | tee -a {log}
        touch {output.done}
        """

rule make_pairing_gallery_wJCM:
    input:
        f"{JCM_OUTPUT_PATH}plots_pairing_wJCM/plots_done.txt"
    output:
        f"{JCM_OUTPUT_PATH}plots_pairing_wJCM/index.html"
    log: f"{JCM_OUTPUT_PATH}logs/make_pairing_gallery_wJCM.log"
    params:
        plots_dir = f"{JCM_OUTPUT_PATH}plots_pairing_wJCM/",
        title = f"{config.get('label', 'computeJCM')}_pairing_wJCM",
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        if [ -f src/plotting/make_gallery.py ]; then
            echo "Making wJCM pairing gallery" 2>&1 | tee {log}
            {params.run_container_wrapper} {params.python_bin} src/plotting/make_gallery.py {params.plots_dir} --title {params.title} 2>&1 | tee -a {log}
        else
            echo "src/plotting/make_gallery.py not found; skipping pairing gallery" 2>&1 | tee {log}
            echo "<p>Pairing gallery not available</p>" > {output}
        fi
        """

# ---------------------------------------------------------------------------
# Cutflow dumps + comparison against known counts, for both passes (see jcm_known_cutflow_flag)
# ---------------------------------------------------------------------------
use rule check_cutflow from analysis as check_cutflow_noJCM with:
    input:
        coffea_file = f"{JCM_OUTPUT_PATH}histAll_NoJCM.coffea"
    output:
        validation_txt = f"{JCM_OUTPUT_PATH}cutflow_validation_NoJCM.txt",
        cutflow_yml = f"{JCM_OUTPUT_PATH}cutflow_NoJCM.yml"
    log: f"{JCM_OUTPUT_PATH}logs/cutflow_validation_NoJCM.log"
    params:
        known_flag = lambda wildcards: jcm_known_cutflow_flag("NoJCM"),
        fatal = lambda wildcards: "true" if config.get("test", False) else str(config.get("jcm_known_counts_fatal", True)).lower(),
        error_threshold = lambda wildcards: config.get("error_threshold", "0.001"),
        cutflow_list = lambda wildcards: config.get("jcm_cutflow_list", JCM_CUTFLOW_LIST),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    container: None

use rule check_cutflow from analysis as check_cutflow_wJCM with:
    input:
        coffea_file = f"{JCM_OUTPUT_PATH}histAll_wJCM.coffea"
    output:
        validation_txt = f"{JCM_OUTPUT_PATH}cutflow_validation_wJCM.txt",
        cutflow_yml = f"{JCM_OUTPUT_PATH}cutflow_wJCM.yml"
    log: f"{JCM_OUTPUT_PATH}logs/cutflow_validation_wJCM.log"
    params:
        known_flag = lambda wildcards: jcm_known_cutflow_flag("wJCM"),
        fatal = lambda wildcards: "true" if config.get("test", False) else str(config.get("jcm_known_counts_fatal", True)).lower(),
        error_threshold = lambda wildcards: config.get("error_threshold", "0.001"),
        cutflow_list = lambda wildcards: config.get("jcm_cutflow_list", JCM_CUTFLOW_LIST),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    container: None

# Closure tables from the cutflow dumps (generic rule in rules/analysis.smk; wildcards match
# {JCM_OUTPUT_PATH}cutflow_{NoJCM,wJCM}.html). JCM-only model: Multijet = data 3b - tt 3b.
use rule cutflow_closure_table from analysis as jcm_cutflow_closure_table with:
    params:
        title = lambda wildcards: f"{config.get('label', 'computeJCM')}_cutflow_{wildcards.label}",
        multijet = "data3b-tt3b",
        # the ttbar samples of this JCM (e.g. the *_stitched ones), not the generic rule's default names
        ttbar = " ".join(d for d in datasets if not d.startswith("data")),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")

rule make_plots_dilepttbar_wJCM:
    input:
        coffea_file = f"{JCM_OUTPUT_PATH}histAll_wJCM.coffea",
        metadata_file = config.get('dilepttbar_plot_config', "coffea4bees/plots/metadata/plots_dilepttbar.yml"),
        plot_script = "coffea4bees/plots/makePlots_dilepttbar.py"
    output: f"{JCM_OUTPUT_PATH}plots_dilepttbar/plots_done.txt"
    log: f"{JCM_OUTPUT_PATH}logs/make_plots_dilepttbar.log"
    params:
        output_dir = f"{JCM_OUTPUT_PATH}plots_dilepttbar/",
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

if os.getenv("KUBERNETES_SERVICE_HOST"):
    localrules: create_noJCM_config, create_wJCM_config
elif per_year_jcm:
    localrules: create_noJCM_config, create_wJCM_config, merge_noJCM, merge_wJCM, make_new_JCM_per_year, make_jcm_gallery, make_plots_wJCM, make_pairing_plots_wJCM, make_pairing_gallery_wJCM, make_plots_dilepttbar_wJCM, check_cutflow_noJCM, check_cutflow_wJCM, jcm_cutflow_closure_table, merge_classifier_inputs_friends
else:
    localrules: create_noJCM_config, create_wJCM_config, merge_noJCM, merge_wJCM, make_new_JCM, make_jcm_gallery, make_plots_wJCM, make_pairing_plots_wJCM, make_pairing_gallery_wJCM, make_plots_dilepttbar_wJCM, check_cutflow_noJCM, check_cutflow_wJCM, jcm_cutflow_closure_table, merge_classifier_inputs_friends

