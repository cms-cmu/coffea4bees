# coffea4bees/workflows/Snakefile_PhaseC.smk
# Phase C: Master Coordinator Workflow for FvT Classifier Pipeline

import copy
import os
import yaml

include: "helpers/common.smk"

is_test = config.get('test', False)
if isinstance(is_test, str):
    is_test = is_test.lower() in ("true", "1", "yes")
config['test'] = is_test
if is_test and isinstance(config.get('test_year_eras'), dict):
    config['year_eras'] = config['test_year_eras']
elif config.get('years') and isinstance(config.get('year_eras'), dict):
    _allowed_years = {str(y) for y in (config['years'] if isinstance(config['years'], (list, tuple)) else [config['years']])}
    config['year_eras'] = {y: eras for y, eras in config['year_eras'].items() if str(y) in _allowed_years}

base_output = config.get('output_path', 'output/')
if not base_output.endswith('/'):
    base_output += '/'

fvt_cfg = resolve_config_section(config, primary_key='fvt', fallback_keys=['fvt_classifier', 'classifier'])
for k, v in fvt_cfg.items():
    config[k] = v

config.setdefault('eos_base', "root://cmseos.fnal.gov//store/user/algomez/XX4b/2024_v2/nominal_sel")
config.setdefault('plot_base', "root://eosuser.cern.ch//eos/user/a/algomez/www/HH4b/Plots")
config.setdefault('classifier_config_paths', "coffea4bees")
config.setdefault('wfs_base', "coffea4bees/classifier/config/workflows/HH4b_2024_v2/FvT")
config.setdefault('label', "FvT_nominal")
config.setdefault('output_dir', f"{base_output}PhaseC_FvT/")
if isinstance(config.get('output_dir'), str) and '{output_path}' in config['output_dir']:
    config['output_dir'] = config['output_dir'].replace('{output_path}', base_output)
config.setdefault('plot_inputs', True)
config.setdefault('plot_weights', True)
config.setdefault('evaluate', True)
if is_test:
    config['plot_inputs'] = False
    config['plot_weights'] = False
    config.setdefault('fvt_max_chi2_ndf', 1000.0)

config.setdefault('model', f"{config['eos_base']}/classifier/{config['label']}")
config.setdefault('friend', f"{config['eos_base']}/friend/{config['label']}")
config.setdefault('train_template', f"model: {config['eos_base']}/classifier/{config['label']}")
config.setdefault('eval_template', f"model: {config['eos_base']}/classifier/{config['label']}, FvT: {config['eos_base']}/friend/{config['label']}")
config.setdefault('metadata', "coffea4bees/metadata/datasets/classifier_inputs_nominal.json@@HCR_input")

output_dir = config['output_dir'].rstrip('/')
os.makedirs(output_dir, exist_ok=True)

year_groups = config.get('year_groups') or {}

def _filter_classifier_setting_for_years(settings, grp_years_set):
    filtered = copy.deepcopy(settings)
    for mod in filtered:
        if mod.get('module') == 'cms.CollisionData':
            for opt in mod.get('option') or []:
                if isinstance(opt, dict):
                    if 'eras' in opt and isinstance(opt['eras'], dict):
                        opt['eras'] = {k: v for k, v in opt['eras'].items() if str(k) in grp_years_set}
                    if 'years' in opt and isinstance(opt['years'], list):
                        opt['years'] = [y for y in opt['years'] if str(y) in grp_years_set]
        elif mod.get('module') == 'HCR.InputBranch':
            for opt in mod.get('option') or []:
                if isinstance(opt, dict) and 'feature_ancillary' in opt and isinstance(opt['feature_ancillary'], list):
                    year_prefixes = {f"year_{y}" for y in grp_years_set} | {f"year_{str(y)[:4]}" for y in grp_years_set}
                    keep_years = len(grp_years_set) > 1
                    opt['feature_ancillary'] = [
                        f for f in opt['feature_ancillary']
                        if not str(f).startswith('year_') or (keep_years and str(f) in year_prefixes)
                    ]
    return filtered

def _filter_wf_for_years(wf, grp_years_set):
    wf = copy.deepcopy(wf)
    for mod in wf.get('dataset') or []:
        new_opts = []
        for opt in mod.get('option') or []:
            if isinstance(opt, str) and opt.startswith('--JCM-weight '):
                parts = opt.split()
                if len(parts) >= 2 and parts[1].startswith('year:'):
                    yr = parts[1].split(':', 1)[1]
                    if yr not in grp_years_set:
                        continue
            new_opts.append(opt)
        mod['option'] = new_opts
    return wf

if year_groups:
    train_templates = config.setdefault('train_templates', {})
    eval_templates = config.setdefault('eval_templates', {})
    models_dict = config.setdefault('models', {})
    friends_dict = config.setdefault('friends_dict', {})
    labels_dict = config.setdefault('labels_dict', {})
    output_dirs = []
    eos_base_c = config['eos_base']
    label_c = config['label']

    for grp, grp_years in year_groups.items():
        grp_dir = f"{output_dir}/{grp}"
        grp_years_set = {str(y) for y in grp_years}
        os.makedirs(f"{grp_dir}/wfs", exist_ok=True)
        if 'classifier_setting' in config:
            _atomic_write_yaml(
                f"{grp_dir}/common.yml",
                {'setting': _filter_classifier_setting_for_years(config['classifier_setting'], grp_years_set)},
            )
        for wf_key, fname in (('train_workflow', 'train.yml'), ('eval_workflow', 'evaluate.yml')):
            if wf_key in config:
                _atomic_write_yaml(
                    f"{grp_dir}/wfs/{fname}",
                    _filter_wf_for_years(config[wf_key], grp_years_set),
                )
            elif os.path.exists(os.path.join(config['wfs_base'], fname)):
                with open(os.path.join(config['wfs_base'], fname)) as f:
                    wf_data = yaml.safe_load(f) or {}
                _atomic_write_yaml(f"{grp_dir}/wfs/{fname}", _filter_wf_for_years(wf_data, grp_years_set))
        if is_test:
            grp_year_eras = {y: v for y, v in (config.get('year_eras') or {}).items() if str(y) in grp_years_set}
            apply_test_classifier_settings(f"{grp_dir}/wfs", f"{grp_dir}/common.yml", grp_year_eras)

        grp_label = f"{label_c}_{grp}"
        train_templates[grp_dir] = f"model: {eos_base_c}/classifier/{grp_label}"
        eval_templates[grp_dir] = f"model: {eos_base_c}/classifier/{grp_label}, FvT: {eos_base_c}/friend/{grp_label}"
        models_dict[grp_dir] = f"{eos_base_c}/classifier/{grp_label}"
        friends_dict[grp_dir] = f"{eos_base_c}/friend/{grp_label}"
        labels_dict[grp_dir] = grp_label
        output_dirs.append(grp_dir)

    config['output_dirs'] = output_dirs
    config['wfs_base'] = ""
    config.pop('common', None)
else:
    if 'classifier_setting' in config:
        common_path = f"{output_dir}/common.yml"
        _atomic_write_yaml(common_path, {'setting': config['classifier_setting']})
        config['common'] = common_path

    if 'train_workflow' in config or 'eval_workflow' in config:
        wfs_dir = f"{output_dir}/wfs"
        os.makedirs(wfs_dir, exist_ok=True)
        if 'train_workflow' in config:
            _atomic_write_yaml(f"{wfs_dir}/train.yml", config['train_workflow'])
        if 'eval_workflow' in config:
            _atomic_write_yaml(f"{wfs_dir}/evaluate.yml", config['eval_workflow'])
        config['wfs_base'] = wfs_dir
    elif config.get('workflow_overrides') or config.get('workflow_inserts'):
        # Keep the checked-in templates, override options by flag (e.g. the roast's JCM / manifest)
        # and insert ones they lack (e.g. a wider --architecture)
        config['wfs_base'] = write_workflow_overrides(config['wfs_base'], config.get('workflow_overrides'),
                                                      f"{output_dir}/wfs", log=print,
                                                      inserts=config.get('workflow_inserts'))
    elif is_test:
        import shutil
        wfs_dir = f"{output_dir}/wfs"
        os.makedirs(wfs_dir, exist_ok=True)
        for fname in ("train.yml", "evaluate.yml"):
            src = os.path.join(config['wfs_base'], fname)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(wfs_dir, fname))
        config['wfs_base'] = wfs_dir

    if is_test:
        apply_test_classifier_settings(config['wfs_base'], config.get('common'), config.get('year_eras'))

include: "../../src/classifier/workflow/Snakefile"

# ── Training Summary Dashboard & Quality Gate ─────────────────────────────────
localrules: phaseC_training_summary, phaseC_quality_gate

if year_groups:
    _phasec_model_targets = []
    for _d in config['output_dirs']:
        _phasec_model_targets += [
            f"{_d}/train.done",
            f"{_d}/yields.html",
            f"{_d}/analyze.done",
            f"{_d}/gallery.done",
        ]
        if config.get('evaluate', True):
            _phasec_model_targets.append(f"{_d}/evaluate.done")
        if config.get('plot_inputs', True):
            _phasec_model_targets += [f"{_d}/plot_inputs_raw.done", f"{_d}/plot_inputs_dataprep.done"]
        if config.get('plot_weights', True):
            _phasec_model_targets.append(f"{_d}/plot_weights.done")
else:
    _phasec_model_targets = list(rules.all.input)

rule phaseC_training_summary:
    input:
        _phasec_model_targets
    output:
        html = f"{output_dir}/training_summary.html"
    params:
        models_dir = output_dir,
        title = lambda wildcards: f"FvT Training Summary — {config.get('roast_id', config.get('label', 'FvT_nominal'))}"
    shell:
        """
        python3 src/classifier/training_summary.py \
            --models-dir {params.models_dir} \
            --output {output.html} \
            --title "{params.title}"
        """

rule phaseC_quality_gate:
    input:
        _phasec_model_targets,
        summary = f"{output_dir}/training_summary.html",
    output:
        token = f"{output_dir}/quality_gate.done"
    params:
        models_dir = output_dir,
        max_chi2 = config.get('fvt_max_chi2_ndf', config.get('max_chi2_ndf', 5.0)),
        metric = config.get('fvt_quality_metric', 'chi2_ndf_fvt'),
    shell:
        """
        python3 src/classifier/check_fvt_quality.py \
            --models-dir {params.models_dir} \
            --max-chi2 {params.max_chi2} \
            --metric {params.metric} \
            --output-token {output.token}
        """

_phasec_all_inputs = list(_phasec_model_targets)

if year_groups and config.get('evaluate', True):
    rule phaseC_merge_year_groups:
        input:
            evals = expand("{model_dir}/evaluate.done", model_dir=config['output_dirs']),
            yields = expand("{model_dir}/yields.json", model_dir=config['output_dirs']),
        output:
            flag = f"{output_dir}/merge_year_groups.done",
            yields_json = f"{output_dir}/yields.json",
        container: CLASSIFIER
        resources:
            runtime = 30,
            mem_mb  = 4000,
        params:
            init = INIT,
            friend_dirs = " ".join(config['friends_dict'][d] for d in config['output_dirs']),
            friend_out = config['friend'].format(eos_base=config['eos_base'], label=config['label']),
            yields_files = [f"{d}/yields.json" for d in config['output_dirs']],
        shell:
            """
            {params.init} && \
            PYTHONPATH=$PWD python3 -m src.classifier.workflow.eval_splits {params.friend_dirs} --output {params.friend_out} && \
            python3 -c '
import json, sys
merged = {{}}
for p in sys.argv[1:-1]:
    with open(p) as f:
        data = json.load(f)
    for reg, counts in data.items():
        if isinstance(counts, dict):
            dst = merged.setdefault(reg, {{}})
            for k, v in counts.items():
                if isinstance(v, (int, float)):
                    dst[k] = dst.get(k, 0) + v
with open(sys.argv[-1], "w") as f:
    json.dump(merged, f, indent=2)
' {params.yields_files} {output.yields_json} && \
            touch {output.flag}
            """
    _phasec_all_inputs.append(f"{output_dir}/merge_year_groups.done")

# default_target, not position: Snakemake takes the first rule of the top-level Snakefile
# as the default, so adding a rule above this one would silently shrink the DAG to that
# rule's own inputs.
rule all_PhaseC:
    default_target: True
    input:
        *_phasec_all_inputs,
        *([] if config.get('eval_only', False) else [
            f"{output_dir}/training_summary.html",
            f"{output_dir}/quality_gate.done",
        ])
