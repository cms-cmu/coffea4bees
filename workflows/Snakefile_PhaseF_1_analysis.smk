include: "helpers/resolve_base.smk"
import os
import shutil

# Fallback defaults for backwards compatibility or running direct
config.setdefault('label', "nominal_wNewSvB")
config.setdefault('output_path', "output/nominal_wNewSvB/")
base_output = config.get('output_path', "output/nominal_wNewSvB/")
if not base_output.endswith('/'):
    base_output += '/'
if base_output.rstrip('/').endswith('PhaseF_1_analysis'):
    F1_OUTPUT_PATH = base_output
else:
    F1_OUTPUT_PATH = os.path.join(base_output, 'PhaseF_1_analysis/')
if not F1_OUTPUT_PATH.endswith('/'):
    F1_OUTPUT_PATH += '/'
config.setdefault('analysis_config', "coffea4bees/analysis/metadata/HH4b_2024_v2.yml")
config.setdefault('processor', "coffea4bees/analysis/processors/processor_HH4b.py")
config.setdefault('friend_file', "coffea4bees/metadata/friends/friends_HH4b.yml")
config.setdefault('weights_file', "coffea4bees/metadata/weights/weights_HH4b.yml")
config.setdefault('plot_config', "coffea4bees/plots/metadata/plotsAll_ttbarWeights.yml")
config.setdefault('dataset_location', "coffea4bees/metadata/datasets/")
config.setdefault('test', False)
config.setdefault('known_counts', "")

# Parse boolean for test flag
is_test = config.get('test', False)
if isinstance(is_test, str):
    is_test = is_test.lower() in ("true", "1", "yes")
config['test'] = is_test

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

config.setdefault('dataset', ['GluGluToHHTo4B_cHHH1', 'GluGluToHHTo4B_cHHH0', 'GluGluToHHTo4B_cHHH2p45', 'GluGluToHHTo4B_cHHH5', 'ZH4b', 'ZZ4b', 'ggZH4b'])
config.setdefault('year_eras', {
    'UL16_preVFP':  ['C', 'D', 'E', 'F'],
    'UL16_postVFP': ['F', 'G', 'H'],
    'UL17':         ['C', 'D', 'E', 'F'],
    'UL18':         ['A', 'B', 'C', 'D'],
})

### Containers
config.setdefault('container', "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/barista:latest")
config.setdefault('analysis_container', "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/barista:latest")

SYNTHETIC_DATA_PREFIXES = ('mixeddata', 'synthetic_data', 'datamixed', 'data_3b_for_mixed')
DATA_DATASETS = [d for d in config['dataset'] if d == 'data' or any(d.startswith(p) for p in SYNTHETIC_DATA_PREFIXES)]
MC_DATASETS = [d for d in config['dataset'] if d not in DATA_DATASETS]

if is_test and isinstance(config.get('test_year_eras'), dict):
    config['year_eras'] = config['test_year_eras']
elif config.get('years') and isinstance(config.get('year_eras'), dict):
    _allowed_years = {str(y) for y in (config['years'] if isinstance(config['years'], (list, tuple)) else [config['years']])}
    config['year_eras'] = {y: eras for y, eras in config['year_eras'].items() if str(y) in _allowed_years}

DATA_YEARS = [str(y) for y in config['year_eras'].keys()]
DATA_YEAR_ERA = [(str(yr), era) for yr, eras in config['year_eras'].items() for era in eras] if 'data' in DATA_DATASETS else []
DATA_ERA_FILES = [f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}_data__{yr}_{era}.coffea" for yr, era in DATA_YEAR_ERA]

DATA_NOERA_DATASETS = [d for d in DATA_DATASETS if d != 'data']
DATA_NOERA_FILES = expand(
    "{output_path}singlefiles/histAll_" + config['label'] + "__{dataset}__{year}.coffea",
    output_path=F1_OUTPUT_PATH,
    dataset=DATA_NOERA_DATASETS,
    year=DATA_YEARS
) if DATA_NOERA_DATASETS else []

ALL_DATA_FILES = DATA_ERA_FILES + DATA_NOERA_FILES
MC_FILES = expand(
    "{output_path}singlefiles/histAll_" + config['label'] + "__{dataset}__{year}.coffea",
    output_path=F1_OUTPUT_PATH,
    dataset=MC_DATASETS,
    year=DATA_YEARS
) if MC_DATASETS else []

include: "helpers/common.smk"

def get_raw_analysis_config():
    cfg = resolve_config_section(config, primary_key='analysis_config', fallback_keys=['analysis'])
    if config.get('per_year_jcm', False) and 'config' in cfg and cfg['config'].get('apply_JCM'):
        if 'JCM_file' not in cfg['config'] or not cfg['config']['JCM_file']:
            inputs_jcm = (config.get('inputs') or {}).get('JCM')
            if isinstance(inputs_jcm, dict):
                cfg['config']['JCM_file'] = dict(inputs_jcm)
            else:
                tag = config.get('tag', '2024_v2')
                roast_id = config.get('roast_id', config.get('label', 'nominal'))
                b1_jcm_dir = f"{base_output.rstrip('/')}/PhaseB_1_computeJCM/JCM_{tag}"
                handoff_jcm_dir = f"coffea4bees/metadata/weights/JCM/{roast_id}"
                jcm_candidate = {}
                for yr in config.get('year_eras', {}).keys():
                    cand1 = f"{b1_jcm_dir}/jetCombinatoricModel_SB_{tag}_{yr}.yml"
                    cand2 = f"{handoff_jcm_dir}/jetCombinatoricModel_SB_{tag}_{yr}.yml"
                    jcm_candidate[yr] = cand1 if os.path.exists(cand1) else cand2
                if jcm_candidate and all(os.path.exists(p) for p in jcm_candidate.values()):
                    cfg['config']['JCM_file'] = jcm_candidate
                else:
                    raise ValueError(
                        f"per_year_jcm is True for {config.get('roast_id', config.get('label'))}, "
                        f"but no per-year JCM files could be found under analysis_config.config.JCM_file, "
                        f"inputs.JCM, or coffea4bees/metadata/weights/JCM/{roast_id}/. "
                        f"Failing fast to prevent silent fallback to single Run2 JCM."
                    )
    return cfg

# 2024 / 2025 data is blinded (helpers/common.smk: BLIND_YEARS)
if not is_test:
    require_blind(DATA_YEARS if 'data' in DATA_DATASETS else [], (get_raw_analysis_config().get('config') or {}).get('blind'),
                  f"F.1 analysis_config.config ({config['label']})")

analysis_config_path = f"{F1_OUTPUT_PATH}analysis_config.yml"

def get_analysis_config_inputs(wildcards):
    inputs = list(workflow.configfiles) if workflow.configfiles else []
    ds_loc = config.get('analysis_dataset_location', config.get('dataset_location', ''))
    if isinstance(ds_loc, str) and ds_loc.endswith(('.yml', '.yaml')):
        inputs.append(ds_loc)
    return inputs

rule create_analysis_config:
    input: get_analysis_config_inputs
    output: analysis_config_path
    run:
        import yaml, os
        cfg = get_raw_analysis_config()
        if config.get("test", False):
            if 'runner' not in cfg or not isinstance(cfg['runner'], dict):
                cfg['runner'] = {}
            cfg['runner']['condor'] = False
            cfg['runner']['shared_dask'] = False
            cfg['runner']['run_performance'] = False
            # Test mode runs maxchunks=1, so chunksize fixes the event count the known counts were made with
            if config.get('test_chunksize'):
                cfg['runner']['chunksize'] = int(config['test_chunksize'])
            # When Phase B/C/D outputs exist locally in test mode (e.g. end-to-end CI), bind them dynamically
            _roast_id = config.get('roast_id') or config.get('label') or 'TEST'
            _tag = config.get('tag', '2024_v2')
            _b1_jcm_dir = f"{config.get('output_path', f'output/{_roast_id}/').rstrip('/')}/PhaseB_1_computeJCM/JCM_{_tag}"
            _handoff_jcm_dir = f"coffea4bees/metadata/weights/JCM/{_roast_id}"
            if config.get('per_year_jcm', False):
                _local_jcm = {}
                for _yr in DATA_YEARS:
                    _cand1 = f"{_b1_jcm_dir}/jetCombinatoricModel_SB_{_tag}_{_yr}.yml"
                    _cand2 = f"{_handoff_jcm_dir}/jetCombinatoricModel_SB_{_tag}_{_yr}.yml"
                    _local_jcm[_yr] = _cand1 if os.path.exists(_cand1) else _cand2
                _jcm_ok = bool(_local_jcm) and all(os.path.exists(p) for p in _local_jcm.values())
            else:
                _cand1 = f"{_b1_jcm_dir}/jetCombinatoricModel_SB_{_tag}.yml"
                _cand2 = f"{_handoff_jcm_dir}/jetCombinatoricModel_SB_{_tag}.yml"
                _local_jcm = _cand1 if os.path.exists(_cand1) else _cand2
                _jcm_ok = os.path.exists(_local_jcm)

            _fvt_label = (config.get('fvt') or {}).get('label', 'FvT_nominal')
            _svb_label = (config.get('svb') or {}).get('label', 'SvB_nominal')
            _svb_ma_label = (config.get('svb_ma') or {}).get('label')
            _local_fvt = f"output/{_roast_id}/friend/{_fvt_label}/result.json"
            _local_svb = f"output/{_roast_id}/friend/{_svb_label}/result.json"
            _local_svb_ma = f"output/{_roast_id}/friend/{_svb_ma_label}/result.json" if _svb_ma_label else ""

            if _jcm_ok and os.path.exists(_local_fvt) and (os.path.exists(_local_svb) or (_local_svb_ma and os.path.exists(_local_svb_ma))):
                cfg.setdefault('config', {})['JCM_file'] = _local_jcm
                _friends = {'FvT': f"{_local_fvt}@@analysis.0.merged"}
                _orig_friends = (cfg['config'].get('friends') or {})
                _orig_inc = (cfg['config'].get('friends_include') or [])
                if _local_svb_ma and os.path.exists(_local_svb_ma):
                    _friends['SvB_MA'] = f"{_local_svb_ma}@@analysis.0.merged"
                    if os.path.exists(_local_svb):
                        _friends['SvB'] = f"{_local_svb}@@analysis.0.merged"
                elif 'SvB_MA' in _orig_friends or 'SvB_MA' in _orig_inc or cfg['config'].get('SvB_MA'):
                    _friends['SvB_MA'] = f"{_local_svb}@@analysis.0.merged"
                else:
                    _friends['SvB'] = f"{_local_svb}@@analysis.0.merged"
                cfg['config']['friends'] = _friends
                cfg['config']['SvB_MA'] = False if 'SvB_MA' in _friends else None
                cfg['config']['SvB'] = None
                cfg['config']['blind'] = False
                cfg['config']['FvT_pd3_floor'] = cfg['config'].get('FvT_pd3_floor') or 0.01
                cfg['runner']['chunksize'] = int(config.get('test_chunksize', 30000))
            if "processor_HH4b.py" in str(cfg.get("processor", "")):
                cfg.setdefault("config", {})["run_dilep_ttbar_crosscheck"] = True
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

wildcard_constraints:
    year = "|".join([str(y) for y in config['year_eras'].keys()]),
    dataset = "|".join(DATA_NOERA_DATASETS + MC_DATASETS) if (DATA_NOERA_DATASETS + MC_DATASETS) else "none"

module analysis:
    snakefile: "rules/analysis.smk"
    config: config

SIGNAL_MC_DATASETS = [ds for ds in MC_DATASETS if not ds.startswith(('TT', 'data', 'mix', 'syn'))]
TTHBB_MC_DATASETS = [ds for ds in MC_DATASETS if ds.startswith('ttHbb')]
TTBAR_MC_DATASETS = [ds for ds in MC_DATASETS if ds.startswith('TT')]
ttbar_compare_plot_config = config.get('ttbar_compare_plot_config', "coffea4bees/plots/metadata/plotsTTbar_MCvsFromD3.yml")
ttbar3b_compare_plot_config = config.get('ttbar3b_compare_plot_config', "coffea4bees/plots/metadata/plotsTTbar3b_MCvsFromD3.yml")
TTBAR_F1_OUTPUTS = [
    f"{F1_OUTPUT_PATH}plots_ttbar_MC_vs_d3/plots_done.txt",
    f"{F1_OUTPUT_PATH}plots_ttbar3b_MC_vs_d3/plots_done.txt",
    f"{F1_OUTPUT_PATH}ttbar_MC_vs_d3_cutflow.html",
] if TTBAR_MC_DATASETS else []

def get_analysis_targets(wildcards):
    targets = [
        f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea",
        f"{F1_OUTPUT_PATH}plots_{config['label']}/plots_done.txt",
        f"{F1_OUTPUT_PATH}cutflow_validation_{config['label']}.txt",
        f"{F1_OUTPUT_PATH}cutflow_{config['label']}.yml",
        f"{F1_OUTPUT_PATH}cutflow_{config['label']}.html",             # closure table
        f"{F1_OUTPUT_PATH}cutflow_crosscheck_{config['label']}.html",  # vs Phase C.4
        f"{F1_OUTPUT_PATH}hist_crosscheck_{config['label']}.html",     # histogram check vs Phase C.4
    ]
    if SIGNAL_MC_DATASETS:
        targets.append(f"{F1_OUTPUT_PATH}plots_accxeff/index.html")
    if TTHBB_MC_DATASETS:
        targets.append(f"{F1_OUTPUT_PATH}plots_ttHbb_decay_pies/index.html")
    if (
        any(d.startswith("TTTo") for d in MC_DATASETS)
        and get_raw_analysis_config().get("config", {}).get("plot_ttbar_with_weights", False)
    ):
        targets.extend([
            f"{F1_OUTPUT_PATH}plots_ttbar_MC_vs_d3/plots_done.txt",
            f"{F1_OUTPUT_PATH}plots_ttbar3b_MC_vs_d3/plots_done.txt",
            f"{F1_OUTPUT_PATH}ttbar_MC_vs_d3_cutflow.html",
        ])
    return targets

rule all_analysis:
    input: get_analysis_targets
    run:
        import os
        if os.path.abspath(base_output) != os.path.abspath(F1_OUTPUT_PATH.rstrip('/')):
            os.makedirs(base_output, exist_ok=True)
            links = [
                (f"histAll_{config['label']}.coffea", f"PhaseF_1_analysis/histAll_{config['label']}.coffea"),
                (f"plots_{config['label']}", f"PhaseF_1_analysis/plots_{config['label']}"),
                (f"cutflow_{config['label']}.html", f"PhaseF_1_analysis/cutflow_{config['label']}.html"),
                (f"cutflow_{config['label']}.yml", f"PhaseF_1_analysis/cutflow_{config['label']}.yml"),
                (f"cutflow_validation_{config['label']}.txt", f"PhaseF_1_analysis/cutflow_validation_{config['label']}.txt"),
                (f"cutflow_crosscheck_{config['label']}.html", f"PhaseF_1_analysis/cutflow_crosscheck_{config['label']}.html"),
                (f"hist_crosscheck_{config['label']}.html", f"PhaseF_1_analysis/hist_crosscheck_{config['label']}.html"),
            ]
            if SIGNAL_MC_DATASETS:
                links.append((f"plots_accxeff", "PhaseF_1_analysis/plots_accxeff"))
            if TTHBB_MC_DATASETS:
                links.append((f"plots_ttHbb_decay_pies", "PhaseF_1_analysis/plots_ttHbb_decay_pies"))
            for link_name, target in links:
                dst = os.path.join(base_output, link_name)
                if not os.path.exists(dst) and not os.path.islink(dst):
                    try:
                        os.symlink(target, dst)
                    except OSError:
                        pass

if config.get("test", False):
    # Quick Test / CI Mode: single command for all data years/eras and single command for all signals
    DATA_TEST_TARGETS = []
    MC_TEST_TARGETS = []

    if DATA_DATASETS:
        if config.get("test_year_eras") and DATA_YEAR_ERA:
            DATA_TEST_TARGETS.extend(DATA_ERA_FILES)
            use rule analysis_processor from analysis as analysis_data with:
                input: 
                    runner_script = "runner.py",
                    config_file = analysis_config_path
                output: f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}_data__{{year}}_{{era}}.coffea"
                log: f"{F1_OUTPUT_PATH}logs/analysis_{config['label']}_data__{{year}}_{{era}}.log"
                params:
                    datasets = "data",
                    years = lambda wildcards: wildcards.year,
                    config = lambda wildcards, input: input.config_file,
                    extra_arguments = lambda wildcards: " ".join(filter(None, [
                        f"--era {wildcards.era}",
                        "-t",
                        config.get("additional_parameters", "")
                    ])),
                    run_container_wrapper = config['analysis_container_wrapper']
            if DATA_NOERA_DATASETS:
                DATA_TEST_TARGETS.extend(DATA_NOERA_FILES)
                use rule analysis_processor from analysis as analysis_data_noera with:
                    input: 
                        runner_script = "runner.py",
                        config_file = analysis_config_path
                    output: f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}__{{dataset}}__{{year}}.coffea"
                    log: f"{F1_OUTPUT_PATH}logs/analysis_{config['label']}_{{dataset}}_{{year}}.log"
                    params:
                        datasets = lambda wildcards: wildcards.dataset,
                        years = lambda wildcards: wildcards.year,
                        config = lambda wildcards, input: input.config_file,
                        extra_arguments = lambda wildcards: " ".join(filter(None, [
                            "-t",
                            config.get("additional_parameters", "")
                        ])),
                        run_container_wrapper = config['analysis_container_wrapper']
        else:
            DATA_TEST_TARGETS.append(f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}_data.coffea")
            use rule analysis_processor from analysis as analysis_data with:
                input: 
                    runner_script = "runner.py",
                    config_file = analysis_config_path
                output: f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}_data.coffea"
                log: f"{F1_OUTPUT_PATH}logs/analysis_{config['label']}_data.log"
                params:
                    datasets = " ".join(DATA_DATASETS),
                    years = " ".join(DATA_YEARS),
                    config = lambda wildcards, input: input.config_file,
                    extra_arguments = lambda wildcards: " ".join(filter(None, [
                        "-t",
                        config.get("additional_parameters", "")
                    ])),
                    run_container_wrapper = config['analysis_container_wrapper']

    if MC_DATASETS:
        MC_TEST_TARGETS.extend([f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}_signals__{yr}.coffea" for yr in DATA_YEARS])
        use rule analysis_processor from analysis as analysis_MC with:
            input:
                runner_script = "runner.py",
                config_file = analysis_config_path
            output: f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}_signals__{{year}}.coffea"
            log: f"{F1_OUTPUT_PATH}logs/analysis_{config['label']}_signals__{{year}}.log"
            params:
                datasets = " ".join(MC_DATASETS),
                years = lambda wildcards: wildcards.year,
                config = lambda wildcards, input: input.config_file,
                extra_arguments = lambda wildcards: " ".join(filter(None, [
                    "-t",
                    config.get("additional_parameters", "")
                ])),
                run_container_wrapper = config['analysis_container_wrapper']

    use rule merging_coffea_files from analysis as merging_files with:
        input:
            files = DATA_TEST_TARGETS + MC_TEST_TARGETS,
            script = "src/tools/merge_coffea_files.py"
        output: f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea"
        params:
            run_performance = False,
            run_container_wrapper = config['analysis_container_wrapper']
        container: None
        log: f"{F1_OUTPUT_PATH}logs/merging_files.log"

    rule all_data:
        input: DATA_TEST_TARGETS

    rule all_signals:
        input: MC_TEST_TARGETS

else:
    # Production Mode: granular split per year/era and dataset for distributed cluster batching
    if DATA_YEAR_ERA:
        use rule analysis_processor from analysis as analysis_data with:
            input: 
                runner_script = "runner.py",
                config_file = analysis_config_path
            output: f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}_data__{{year}}_{{era}}.coffea"
            log: f"{F1_OUTPUT_PATH}logs/analysis_{config['label']}_data__{{year}}_{{era}}.log"
            params:
                datasets = "data",
                years = lambda wildcards: wildcards.year,
                config = lambda wildcards, input: input.config_file,
                extra_arguments = lambda wildcards: " ".join(filter(None, [
                    f"--era {wildcards.era}",
                    config.get("additional_parameters", "")
                ])),
                run_container_wrapper = config['analysis_container_wrapper']

    if DATA_NOERA_DATASETS or MC_DATASETS:
        use rule analysis_processor from analysis as analysis_dataset with:
            input: 
                runner_script = "runner.py",
                config_file = analysis_config_path
            output: f"{F1_OUTPUT_PATH}singlefiles/histAll_{config['label']}__{{dataset}}__{{year}}.coffea"
            log: f"{F1_OUTPUT_PATH}logs/analysis_{config['label']}_{{dataset}}_{{year}}.log"
            params:
                datasets = lambda wildcards: wildcards.dataset,
                years = lambda wildcards: wildcards.year,
                config = lambda wildcards, input: input.config_file,
                extra_arguments = lambda wildcards: " ".join(filter(None, [
                    config.get("additional_parameters", "")
                ])),
                run_container_wrapper = config['analysis_container_wrapper']

    use rule merging_coffea_files from analysis as merging_files with:
        input:
            files = ALL_DATA_FILES + MC_FILES,
            script = "src/tools/merge_coffea_files.py"
        output: f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea"
        params:
            run_performance = False,
            run_container_wrapper = config['analysis_container_wrapper']
        container: None
        log: f"{F1_OUTPUT_PATH}logs/merging_files.log"

    rule all_data:
        input: ALL_DATA_FILES

    rule all_signals:
        input: MC_FILES

f1_nominal_coffea = f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea"
root_nominal_coffea = f"{base_output}histAll_{config['label']}.coffea"
if os.path.exists(root_nominal_coffea) and not os.path.exists(f1_nominal_coffea):
    os.makedirs(os.path.dirname(f1_nominal_coffea), exist_ok=True)
    try:
        os.link(root_nominal_coffea, f1_nominal_coffea)
    except OSError:
        try:
            os.symlink(os.path.relpath(root_nominal_coffea, os.path.dirname(f1_nominal_coffea)), f1_nominal_coffea)
        except OSError:
            pass

if os.path.abspath(base_output) != os.path.abspath(F1_OUTPUT_PATH.rstrip('/')):
    rule legacy_nominal_coffea:
        input: f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea"
        output: f"{base_output}histAll_{config['label']}.coffea"
        run:
            import os, shutil
            dst = output[0]
            src = input[0]
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst) and not os.path.islink(dst):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)

    rule legacy_nominal_plots:
        input: f"{F1_OUTPUT_PATH}plots_{config['label']}/plots_done.txt"
        output: f"{base_output}plots_{config['label']}/plots_done.txt"
        run:
            import os, shutil
            dst = output[0]
            src = input[0]
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst) and not os.path.islink(dst):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)

    rule legacy_nominal_cutflow:
        input: f"{F1_OUTPUT_PATH}cutflow_validation_{config['label']}.txt"
        output: f"{base_output}cutflow_validation_{config['label']}.txt"
        run:
            import os, shutil
            dst = output[0]
            src = input[0]
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst) and not os.path.islink(dst):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)

bkg4b_from_d3_plot_config = config.get('bkg4b_from_d3_plot_config', "coffea4bees/plots/metadata/plotsAll_Bkg4bFromD3_ttHbb.yml")
_include_bkg4b_from_d3 = bool(
    config.get("unify_background", False)
    and (config.get("bkg4b_from_d3_plot_config") or "ttHbb" in MC_DATASETS)
)

rule make_plots:
    input:
        coffea_file = f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea",
        metadata_file = config['plot_config'],
        bkg4b_metadata_file = bkg4b_from_d3_plot_config if _include_bkg4b_from_d3 else config['plot_config'],
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{F1_OUTPUT_PATH}plots_{config['label']}/plots_done.txt"
    log: f"{F1_OUTPUT_PATH}logs/make_plots.log"
    params:
        output_dir = f"{F1_OUTPUT_PATH}plots_{config['label']}/",
        metadata = config['plot_config'],
        include_bkg4b = "1" if _include_bkg4b_from_d3 else "0",
        bkg4b_metadata = bkg4b_from_d3_plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "",
            "-f png" if config.get("test", False) else "",
            "--year " + (DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII")),
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python"),
    container: None
    shell:
        """
        set -eo pipefail
        export MPLCONFIGDIR="/tmp/matplotlib"
        mkdir -p $MPLCONFIGDIR
        {params.run_container_wrapper} {params.python_bin} coffea4bees/plots/makePlots.py {input.coffea_file} -o {params.output_dir} -m {params.metadata} {params.extra_arguments} 2>&1 | tee -a {log}
        if [ "{params.include_bkg4b}" = "1" ]; then
            {params.run_container_wrapper} {params.python_bin} coffea4bees/plots/makePlots.py {input.coffea_file} -o {params.output_dir}/Bkg4b_from_d3/ -m {params.bkg4b_metadata} {params.extra_arguments} -s SvB_MA_noFvT 2>&1 | tee -a {log}
        fi
        if [ -f src/plotting/make_gallery.py ]; then
            {params.run_container_wrapper} {params.python_bin} src/plotting/make_gallery.py {params.output_dir} -m {params.metadata} --title "$(basename {params.output_dir})" 2>&1 | tee -a {log}
        fi
        touch {output}
        """

ttbar_compare_plot_config = config.get('ttbar_compare_plot_config', "coffea4bees/plots/metadata/plotsTTbar_MCvsFromD3.yml")
ttbar3b_compare_plot_config = config.get('ttbar3b_compare_plot_config', "coffea4bees/plots/metadata/plotsTTbar3b_MCvsFromD3.yml")

use rule make_plots from analysis as make_plots_ttbar_MC_vs_d3 with:
    input:
        coffea_file = f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea",
        metadata_file = ttbar_compare_plot_config,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{F1_OUTPUT_PATH}plots_ttbar_MC_vs_d3/plots_done.txt"
    log: f"{F1_OUTPUT_PATH}logs/make_plots_ttbar_MC_vs_d3.log"
    params:
        output_dir = f"{F1_OUTPUT_PATH}plots_ttbar_MC_vs_d3/",
        metadata = ttbar_compare_plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "",
            "-f png" if config.get("test", False) else "",
            "--year " + (DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII")),
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        png_cores = 4,
        run_container_wrapper = config['analysis_container_wrapper']
    container: None

use rule make_plots from analysis as make_plots_ttbar3b_MC_vs_d3 with:
    input:
        coffea_file = f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea",
        metadata_file = ttbar3b_compare_plot_config,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{F1_OUTPUT_PATH}plots_ttbar3b_MC_vs_d3/plots_done.txt"
    log: f"{F1_OUTPUT_PATH}logs/make_plots_ttbar3b_MC_vs_d3.log"
    params:
        output_dir = f"{F1_OUTPUT_PATH}plots_ttbar3b_MC_vs_d3/",
        metadata = ttbar3b_compare_plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "",
            "-f png" if config.get("test", False) else "",
            "--year " + (DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII")),
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        png_cores = 4,
        run_container_wrapper = config['analysis_container_wrapper']
    container: None

use rule check_cutflow from analysis with:
    input:
        coffea_file = f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea"
    output:
        validation_txt = f"{F1_OUTPUT_PATH}cutflow_validation_{config['label']}.txt",
        cutflow_yml = f"{F1_OUTPUT_PATH}cutflow_{config['label']}.yml"
    log: f"{F1_OUTPUT_PATH}logs/cutflow_validation_{config['label']}.log"
    params:
        known_counts = lambda wildcards: config.get("known_counts", ""),
        error_threshold = lambda wildcards: config.get("error_threshold", "0.10" if is_test else "0.001"),
        cutflow_list = lambda wildcards: config.get(
            "cutflow_list",
            "passJetMult,passPreSel,passDiJetMass,SR,SB,passMuMu,passElMu"
            if (is_test and "processor_HH4b.py" in str(get_raw_analysis_config().get("processor", "")))
            else "passJetMult,passPreSel,passDiJetMass,SR,SB",
        ),
        run_container_wrapper = config['analysis_container_wrapper']
    container: None

# Background-closure view of the F.1 cutflow. The 3b data carries JCM x FvT (= 4b multijet) and,
# with plot_ttbar_with_weights, the ttbar is the FvT-derived estimate from 3b data (cutflow entries
# TTbar_from_d3_<era>, weights d3_to_t4 / d3_to_t3) — Phase F does not run the ttbar MC.
# Override with `closure_ttbar` (e.g. "TTToHadronic TTToSemiLeptonic TTTo2L2Nu" when it does).
use rule cutflow_closure_table from analysis as analysis_cutflow_closure_table with:
    params:
        title = lambda wildcards: f"{config.get('label', 'analysis')}_cutflow_{wildcards.label}",
        multijet = "data3b",
        ttbar = lambda wildcards: config.get("closure_ttbar", "TTbar_from_d3"),
        # further cutflow_closure.py options, e.g. "--compare ttHbb" to add the signal as extra columns
        extra_arguments = lambda wildcards: config.get("closure_extra_arguments", ""),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")

def _get_crosscheck_ref():
    cand_c4 = f"{base_output}PhaseC_4_FvT_closure/cutflow_FvT_closure.yml"
    cand_old = f"{base_output}FvT_closure/cutflow_FvT_closure.yml"
    return cand_c4 if os.path.exists(cand_c4) else (cand_old if os.path.exists(cand_old) else cand_c4)

# Cross-check against Phase C.4 (FvT closure): same processor, same data, same JCM x FvT, so every
# shared dataset must give identical weighted and raw 3b/4b cutflows (SvB only adds histograms).
# A mismatch means the two passes did not use the same weights (e.g. a different JCM file) or
# selection (e.g. blinding). Reference path: `crosscheck_reference` (default: the C.4 dump).
use rule cutflow_crosscheck from analysis as analysis_cutflow_crosscheck with:
    params:
        reference = lambda wildcards: config.get("crosscheck_reference", _get_crosscheck_ref()),
        title = lambda wildcards: f"{config.get('label', 'analysis')}_cutflow_crosscheck_{wildcards.label}",
        label_a = lambda wildcards: f"F.1_{wildcards.label}",
        label_b = "C.4_FvT_closure",
        tolerance = lambda wildcards: config.get("crosscheck_tolerance", "0.001"),
        # blinding (SvB > 0.8 in the 4b SR) only acts in F.1 (C.4 has no SvB) -> accept the 4b data
        # differences while blind: true; override with `crosscheck_ignore`
        ignore = lambda wildcards: config.get("crosscheck_ignore",
                                              "data*:counts4*" if get_raw_analysis_config().get("config", {}).get("blind", False) else ""),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")

def _get_hist_crosscheck_ref():
    cand_c4 = f"{base_output}PhaseC_4_FvT_closure/histAll_FvT_closure.coffea"
    cand_old = f"{base_output}FvT_closure/histAll_FvT_closure.coffea"
    return cand_c4 if os.path.exists(cand_c4) else (cand_old if os.path.exists(cand_old) else cand_c4)

# Cross-check control kinematic histograms against Phase C.4 (FvT closure):
# validates that selJets.n and v4j.mass (m4j) in Phase F agree identically with Phase C.4
use rule hist_crosscheck from analysis as analysis_hist_crosscheck with:
    params:
        reference = lambda wildcards: config.get("hist_crosscheck_reference", _get_hist_crosscheck_ref()),
        title = lambda wildcards: f"{config.get('label', 'analysis')}_hist_crosscheck_{wildcards.label}",
        label_a = lambda wildcards: f"F.1_{wildcards.label}",
        label_b = "C.4_FvT_closure",
        tolerance = lambda wildcards: config.get("hist_crosscheck_tolerance", "0.0001"),
        variables = lambda wildcards: config.get("hist_crosscheck_variables", "selJets.n,v4j.mass"),
        regions = lambda wildcards: config.get("hist_crosscheck_regions", "SB"),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")

# Cut-by-cut ttbar 4b (and 3b) MC vs TTbar_from_d3 in Phase F.1
rule ttbar_MC_vs_d3_cutflow_F1:
    input:
        cutflow_yml = f"{F1_OUTPUT_PATH}cutflow_{config['label']}.yml"
    output:
        html = f"{F1_OUTPUT_PATH}ttbar_MC_vs_d3_cutflow.html",
        txt = f"{F1_OUTPUT_PATH}ttbar_MC_vs_d3_cutflow.txt"
    log: f"{F1_OUTPUT_PATH}logs/ttbar_MC_vs_d3_cutflow.log"
    params:
        title = lambda wildcards: f"{config.get('label', 'analysis')}_ttbar_MC_vs_d3",
        mc = " ".join(TTBAR_MC_DATASETS),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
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

rule make_accxeff_plots:
    input:
        coffea_file = f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea",
        plot_script = "coffea4bees/plots/makeAccxEff.py"
    output:
        done = f"{F1_OUTPUT_PATH}plots_accxeff/plots_done.txt"
    log: f"{F1_OUTPUT_PATH}logs/make_accxeff_plots.log"
    params:
        output_dir = f"{F1_OUTPUT_PATH}plots_accxeff/",
        extra_args = lambda wildcards: config.get("accxeff_extra_args", ""),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p {params.output_dir} $(dirname {log})
        echo "Making acceptance x efficiency plots" 2>&1 | tee {log}
        {params.run_container_wrapper} {params.python_bin} {input.plot_script} \
            {input.coffea_file} \
            -o {params.output_dir} \
            -f pdf,png \
            {params.extra_args} 2>&1 | tee -a {log}
        touch {output.done}
        """

rule make_accxeff_gallery:
    input:
        f"{F1_OUTPUT_PATH}plots_accxeff/plots_done.txt"
    output:
        f"{F1_OUTPUT_PATH}plots_accxeff/index.html"
    log: f"{F1_OUTPUT_PATH}logs/make_accxeff_gallery.log"
    params:
        plots_dir = f"{F1_OUTPUT_PATH}plots_accxeff/",
        title = f"{config.get('label', 'analysis')}_accXEff",
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        if [ -f src/plotting/make_gallery.py ]; then
            echo "Making accXEff gallery" 2>&1 | tee {log}
            {params.run_container_wrapper} {params.python_bin} src/plotting/make_gallery.py {params.plots_dir} --title {params.title} 2>&1 | tee -a {log}
        else
            echo "src/plotting/make_gallery.py not found; skipping accXEff gallery" 2>&1 | tee {log}
            echo "<p>accXEff gallery not available</p>" > {output}
        fi
        """

rule make_ttHbb_decay_pies:
    input:
        coffea_file = f"{F1_OUTPUT_PATH}histAll_{config['label']}.coffea",
        plot_script = "coffea4bees/plots/make_ttHbb_decay_pies.py"
    output:
        done = f"{F1_OUTPUT_PATH}plots_ttHbb_decay_pies/plots_done.txt"
    log: f"{F1_OUTPUT_PATH}logs/make_ttHbb_decay_pies.log"
    params:
        output_dir = f"{F1_OUTPUT_PATH}plots_ttHbb_decay_pies/",
        year = lambda wildcards: DATA_YEARS[0] if len(DATA_YEARS) == 1 else ("Run3" if any("202" in y for y in DATA_YEARS) else "RunII"),
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p {params.output_dir} $(dirname {log})
        echo "Making ttHbb decay-mode pie charts" 2>&1 | tee {log}
        {params.run_container_wrapper} {params.python_bin} {input.plot_script} \
            {input.coffea_file} \
            -o {params.output_dir} \
            --year {params.year} \
            -f pdf,png 2>&1 | tee -a {log}
        touch {output.done}
        """

rule make_ttHbb_decay_pies_gallery:
    input:
        f"{F1_OUTPUT_PATH}plots_ttHbb_decay_pies/plots_done.txt"
    output:
        f"{F1_OUTPUT_PATH}plots_ttHbb_decay_pies/index.html"
    log: f"{F1_OUTPUT_PATH}logs/make_ttHbb_decay_pies_gallery.log"
    params:
        plots_dir = f"{F1_OUTPUT_PATH}plots_ttHbb_decay_pies/",
        title = f"{config.get('label', 'analysis')}_ttHbb_decay_pies",
        run_container_wrapper = config['analysis_container_wrapper'],
        python_bin = lambda wildcards: config.get("python_bin", "python")
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        if [ -f src/plotting/make_gallery.py ]; then
            echo "Making ttHbb decay pie gallery" 2>&1 | tee {log}
            {params.run_container_wrapper} {params.python_bin} src/plotting/make_gallery.py {params.plots_dir} --title {params.title} 2>&1 | tee -a {log}
        else
            echo "src/plotting/make_gallery.py not found; skipping decay pie gallery" 2>&1 | tee {log}
            echo "<p>ttHbb decay pie gallery not available</p>" > {output}
        fi
        """

if os.getenv("KUBERNETES_SERVICE_HOST"):
    localrules: all_analysis
else:
    localrules: merging_files, make_plots, make_plots_ttbar_MC_vs_d3, make_plots_ttbar3b_MC_vs_d3, ttbar_MC_vs_d3_cutflow_F1, make_accxeff_plots, make_accxeff_gallery, make_ttHbb_decay_pies, make_ttHbb_decay_pies_gallery, check_cutflow, analysis_cutflow_closure_table, analysis_cutflow_crosscheck, analysis_hist_crosscheck, all_analysis, legacy_nominal_coffea, legacy_nominal_plots, legacy_nominal_cutflow
