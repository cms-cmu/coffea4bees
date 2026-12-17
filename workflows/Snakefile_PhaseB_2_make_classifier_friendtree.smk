import os
import copy
import yaml

# Fallback defaults for backwards compatibility or running direct
config.setdefault('output_path', "output/PhaseB_2_classifier_inputs/")
base_output = config.get('output_path', 'output/PhaseB_2_classifier_inputs/')
if not base_output.endswith('/'):
    base_output += '/'
if base_output.rstrip('/').endswith('classifier_inputs') or base_output.rstrip('/').endswith('PhaseB_2_classifier_inputs'):
    CI_OUTPUT_PATH = base_output
else:
    CI_OUTPUT_PATH = os.path.join(base_output, 'PhaseB_2_classifier_inputs/')
if not CI_OUTPUT_PATH.endswith('/'):
    CI_OUTPUT_PATH += '/'
config.setdefault('dataset_location', "coffea4bees/metadata/datasets/")
config.setdefault('processor', "coffea4bees/analysis/processors/processor_HH4b.py")
config.setdefault('test', False)

# Parse boolean for test flag
is_test = config.get('test', False)
if isinstance(is_test, str):
    is_test = is_test.lower() in ("true", "1", "yes")
config['test'] = is_test

# Container and python bin
container_wrapper = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or not os.path.exists("./run_container")) else "./run_container"
config.setdefault('container_wrapper', container_wrapper)
config.setdefault('analysis_container_wrapper', config.get('container_wrapper', container_wrapper))
python_bin = os.getenv("CONTAINER_PYTHON", "python")
config.setdefault('python_bin', python_bin)

if config.get('additional_parameters') is not None:
    pass
elif config.get('test', False) or os.getenv("CI"):
    config.setdefault('additional_parameters', "")
elif "bridges2" in os.uname().nodename or "psc" in os.uname().nodename or "/ocean/" in os.getcwd():
    config.setdefault('additional_parameters', "")
else:
    import shutil as _shutil
    _default_condor = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or _shutil.which("condor_submit") is None) else "--shared-dask --condor "
    config.setdefault('additional_parameters', f"{_default_condor}--run-performance".strip())

# Parse datasets
raw_datasets = (
    config.get('classifier_inputs', {}).get('datasets')
    or config.get('classifier_inputs_datasets')
    or config.get('dataset')
    or config.get('datasets', ['ttHbb'])
)
if isinstance(raw_datasets, str):
    raw_datasets = [d.strip() for d in raw_datasets.split(",") if d.strip()]

include_data = "data" in raw_datasets
mc_datasets = [d for d in raw_datasets if d != "data"]
config['dataset'] = raw_datasets

# Parse years and year_eras
DEFAULT_ERAS = {
    'UL16_preVFP':  ['B', 'C', 'D', 'E', 'F'],
    'UL16_postVFP': ['F', 'G', 'H'],
    'UL17':         ['B', 'C', 'D', 'E', 'F'],
    'UL18':         ['A', 'B', 'C', 'D'],
    '2022_preEE':   ['B', 'C', 'D'],
    '2022_EE':      ['E', 'F', 'G'],
    '2023_preBPix': ['C01', 'C02', 'C11', 'C12'],
    '2023_BPix':    ['D1', 'D2'],
    '2024':         ['C', 'D', 'E', 'F', 'G', 'H', 'I2', 'I3'],
}

if config.get('test_year_eras') and isinstance(config['test_year_eras'], dict):
    config['year_eras'] = config['test_year_eras']

raw_years = config.get('years', config.get('year', None))
if raw_years is not None:
    if isinstance(raw_years, str):
        years = [y.strip() for y in raw_years.split(",") if y.strip()]
    else:
        years = list(raw_years)
elif 'year_eras' in config and isinstance(config['year_eras'], dict):
    years = list(config['year_eras'].keys())
else:
    years = ['UL18']
config['years'] = years
config['year'] = years

if 'year_eras' in config and isinstance(config['year_eras'], dict):
    year_eras = {
        y: config['year_eras'].get(y, DEFAULT_ERAS.get(y, ['A', 'B', 'C', 'D']))
        for y in years
    }
else:
    year_eras = {
        y: DEFAULT_ERAS.get(y, ['A', 'B', 'C', 'D'])
        for y in years
    }

data_year_era_pairs = [
    (str(y), str(era))
    for y, eras in year_eras.items()
    for era in eras
] if include_data else []

is_run2 = any(str(y).startswith("UL") for y in years)

include: "helpers/common.smk"

def get_raw_classifier_inputs_config():
    # Read from classifier_inputs block or analysis_config block if provided in YAML
    res = resolve_config_section(config, primary_key='classifier_inputs', fallback_keys=['analysis_config', 'analysis'])
    res.setdefault('processor', config.get('processor', "coffea4bees/analysis/processors/processor_HH4b.py"))
    
    # Dataset location
    if config.get('classifier_inputs_dataset_location'):
        res['dataset_location'] = config['classifier_inputs_dataset_location']
    elif config.get('dataset_location') and config['dataset_location'].endswith(('.yml', '.yaml')):
        res['dataset_location'] = config['dataset_location']
    elif 'dataset_location' not in res or not res['dataset_location']:
        default_ds_loc = "coffea4bees/metadata/datasets/"
        res['dataset_location'] = config.get('dataset_location', default_ds_loc)

    res.setdefault('friend_file', config.get('friend_file', "coffea4bees/metadata/friends/friends_ttHbb.yml" if is_run2 else "coffea4bees/metadata/friends/friends_HH4b.yml"))
    res.setdefault('weights_file', config.get('weights_file', "coffea4bees/metadata/weights/weights_HH4b_2024_v2.yml" if is_run2 else "coffea4bees/metadata/weights/weights_HH4b.yml"))

    # Runner settings
    if 'runner' not in res or not isinstance(res['runner'], dict):
        res['runner'] = copy.deepcopy(config.get('runner', {}))
    is_bridges = ("bridges2" in os.uname().nodename or "psc" in os.uname().nodename or "/ocean/" in os.getcwd())
    if is_bridges:
        res['runner']['condor'] = False
        res['runner']['shared_dask'] = False
        res['runner']['workers'] = 4

    # Config block for processor
    if 'config' not in res or not isinstance(res['config'], dict):
        res['config'] = {}
    res['config'].setdefault('make_classifier_input', CI_OUTPUT_PATH)
    res['config'].setdefault('fill_histograms', False)
    res['config']['apply_FvT'] = False
    res['config']['run_SvB'] = False
    for k in list(res['config'].keys()):
        if k.startswith('SvB') or k == 'FvT':
            res['config'][k] = None

    return res

ci_config_path = f"{CI_OUTPUT_PATH}classifier_inputs_config.yml"

mc_json_targets = expand(
    f"{CI_OUTPUT_PATH}classifier_inputs_dataset_{{dataset}}__{{year}}.json",
    dataset=mc_datasets,
    year=years
)

data_json_targets = [
    f"{CI_OUTPUT_PATH}classifier_inputs_data__{y}_{era}.json"
    for y, era in data_year_era_pairs
]

all_ci_json_files = mc_json_targets + data_json_targets

rule all_classifier_inputs:
    input:
        f"{CI_OUTPUT_PATH}classifier_inputs_friends.json"
    run:
        import os
        legacy_ci = os.path.join(base_output, 'classifier_inputs')
        if os.path.abspath(legacy_ci) != os.path.abspath(CI_OUTPUT_PATH.rstrip('/')):
            if not os.path.exists(legacy_ci) and not os.path.islink(legacy_ci):
                try:
                    os.symlink(os.path.basename(CI_OUTPUT_PATH.rstrip('/')), legacy_ci)
                except OSError:
                    pass

def _has_rule(name):
    # hasattr(rules, name) doesn't work here: when Phase B.2 is run standalone
    # (i.e. not chained after Phase B.1's computeJCM via Snakefile_PhaseB.smk),
    # Snakemake's `rules` proxy raises WorkflowError -- not AttributeError --
    # for an undefined rule name, so hasattr's except-AttributeError doesn't
    # suppress it and the whole DAG build crashes.
    try:
        getattr(rules, name)
        return True
    except Exception:
        return False

def get_classifier_inputs_config_inputs(wildcards):
    inputs = list(workflow.configfiles) if workflow.configfiles else []
    ds_loc = config.get('classifier_inputs_dataset_location', config.get('dataset_location', ''))
    if isinstance(ds_loc, str) and ds_loc.endswith(('.yml', '.yaml')):
        inputs.append(ds_loc)
    rule_names = {r.name for r in workflow.rules}
    if 'output_computeJCM' in rule_names:
        if bool(config.get('per_year_jcm', False)):
            jcm_out = globals().get('JCM_OUTPUT_PATH')
            if not jcm_out:
                cand = os.path.join(config.get('output_path', 'output/'), 'PhaseB_1_computeJCM/')
                jcm_out = cand if os.path.exists(cand) else os.path.join(config.get('output_path', 'output/'), 'computeJCM/')
            jcm_tag = config.get('tag', '2024_v2')
            inputs.extend([f"{jcm_out}JCM_{jcm_tag}/jetCombinatoricModel_SB_{jcm_tag}_{yr}.yml" for yr in years])
        else:
            inputs.append(rules.output_computeJCM.input[0])
    return inputs

rule create_classifier_inputs_config:
    input: get_classifier_inputs_config_inputs
    output: ci_config_path
    run:
        import yaml, os
        cfg = get_raw_classifier_inputs_config()
        rule_names = {r.name for r in workflow.rules}
        if 'output_computeJCM' in rule_names:
            if 'config' not in cfg or not isinstance(cfg['config'], dict):
                cfg['config'] = {}
            if bool(config.get('per_year_jcm', False)):
                jcm_out = globals().get('JCM_OUTPUT_PATH')
                if not jcm_out:
                    cand = os.path.join(config.get('output_path', 'output/'), 'PhaseB_1_computeJCM/')
                    jcm_out = cand if os.path.exists(cand) else os.path.join(config.get('output_path', 'output/'), 'computeJCM/')
                jcm_tag = config.get('tag', '2024_v2')
                cfg['config']['JCM_file'] = {
                    str(yr): f"{jcm_out}JCM_{jcm_tag}/jetCombinatoricModel_SB_{jcm_tag}_{yr}.yml"
                    for yr in years
                }
            else:
                new_jcm_file = str(rules.output_computeJCM.input[0])
                cfg['config']['JCM_file'] = new_jcm_file
        elif bool(config.get('per_year_jcm', False)):
            inputs_jcm = (config.get('inputs') or {}).get('JCM')
            if isinstance(inputs_jcm, dict):
                if 'config' not in cfg or not isinstance(cfg['config'], dict):
                    cfg['config'] = {}
                cfg['config']['JCM_file'] = dict(inputs_jcm)
        if config.get("test", False):
            if 'runner' not in cfg or not isinstance(cfg['runner'], dict):
                cfg['runner'] = {}
            cfg['runner']['condor'] = False
            cfg['runner']['shared_dask'] = False
            cfg['runner']['run_performance'] = False
            if cfg.get('config', {}).get('top_reconstruction') == 'slow':
                cfg['config']['top_reconstruction'] = 'fast'
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

rule classifier_inputs_mc:
    input:
        runner_script = "runner.py",
        config_file = ci_config_path
    output: f"{CI_OUTPUT_PATH}classifier_inputs_dataset_{{dataset}}__{{year}}.json"
    log: f"{CI_OUTPUT_PATH}logs/classifier_inputs_dataset_{{dataset}}__{{year}}.log"
    params:
        processor = lambda wildcards: get_raw_classifier_inputs_config().get('processor', 'coffea4bees/analysis/processors/processor_HH4b.py'),
        output_dir = CI_OUTPUT_PATH,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-t" if config.get("test", False) else "",
            config.get("additional_parameters", "")
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin']
    shell:
        """
        set -eo pipefail
        mkdir -p {params.output_dir} $(dirname {log})

        {params.run_container_wrapper} {params.python_bin} runner.py {input.config_file} \
            --processor {params.processor} \
            --datasets {wildcards.dataset} \
            --years {wildcards.year} \
            --output-path {params.output_dir} \
            --output $(basename {output} .json).coffea \
            {params.extra_arguments} 2>&1 | tee {log}
        """

rule classifier_inputs_data:
    input:
        runner_script = "runner.py",
        config_file = ci_config_path
    output: f"{CI_OUTPUT_PATH}classifier_inputs_data__{{year}}_{{era}}.json"
    log: f"{CI_OUTPUT_PATH}logs/classifier_inputs_data__{{year}}_{{era}}.log"
    params:
        processor = lambda wildcards: get_raw_classifier_inputs_config().get('processor', 'coffea4bees/analysis/processors/processor_HH4b.py'),
        output_dir = CI_OUTPUT_PATH,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-t" if config.get("test", False) else "",
            config.get("additional_parameters", "")
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin']
    shell:
        """
        set -eo pipefail
        mkdir -p {params.output_dir} $(dirname {log})

        {params.run_container_wrapper} {params.python_bin} runner.py {input.config_file} \
            --processor {params.processor} \
            --datasets data \
            --years {wildcards.year} \
            --eras {wildcards.era} \
            --output-path {params.output_dir} \
            --output $(basename {output} .json).coffea \
            {params.extra_arguments} 2>&1 | tee {log}
        """

rule merge_classifier_inputs_friends:
    input: all_ci_json_files
    output: f"{CI_OUTPUT_PATH}classifier_inputs_friends.json"
    log: f"{CI_OUTPUT_PATH}logs/merge_classifier_inputs_friends.log"
    params:
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin']
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output}) $(dirname {log})
        echo "Merging classifier inputs friend tree JSON files" 2>&1 | tee {log}
        {params.run_container_wrapper} {params.python_bin} -m src.friendtrees.merge_friend_meta \
            -i {input} \
            -o {output} 2>&1 | tee -a {log}
        """

localrules: create_classifier_inputs_config, merge_classifier_inputs_friends, all_classifier_inputs
