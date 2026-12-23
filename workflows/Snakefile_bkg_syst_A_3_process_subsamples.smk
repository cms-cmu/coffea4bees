# ==============================================================================
# coffea4bees/workflows/Snakefile_bkg_syst_A_3_process_subsamples.smk
#
# Stage A_3: Unified Subsample Processing (Single Pass per Subsample)
# ==============================================================================
#
# OVERVIEW & OBJECTIVE:
# Evaluates each mixed-data subsample (mixeddata_4b:v0 .. v15) in a unified single
# pass using processor_{channel}.py. Simultaneously produces:
#   1. Pre-JCM Histograms (histAll_{channel}_mixeddata_v{v}.coffea) containing
#      selJets_noJCM.n / tagJets_noJCM.n distributions required by Stage B_1 (computeJCM).
#   2. Classifier Input trees on EOS & per-subsample JSON manifests, merged into
#      classifier_inputs_mixeddata_{channel}.json required by Stage C_1 (FvT).
#   3. SvB Friend Trees on EOS & merged friend manifest (friends_{channel}_mixeddata_4b.json)
#      required by Stage F_1 (analysis).
#
# INPUTS:
#   - Multi-sample dataset: {out_a2}mixeddata_4b.yml (from Stage A_2)
#   - Staged runtime configs: {out_a3}configs/process_subsamples_mixeddata_{channel}_v{v}.yml
#
# OUTPUTS:
#   - Pre-JCM histograms: {out_a3}histAll_{channel}_mixeddata_v{v}.coffea
#   - Per-subsample friend JSONs: {out_a3}histAll_{channel}_mixeddata_v{v}.json
#   - Merged classifier inputs: {out_a3}classifier_inputs/classifier_inputs_mixeddata_{channel}.json
#   - Merged friend manifest: {mixeddata_friend_json}
#
# USAGE:
#   snakemake -s Snakefile_bkg_syst_A_3_process_subsamples.smk \
#             --configfile config/ttHbb_bkg_syst.yml -np all_bkg_syst_A_3
# ==============================================================================

import os

_SNAKEFILE_PROCESS_SUBSAMPLES_INCLUDED = True
_SNAKEFILE_BKG_SYST_A_3_INCLUDED = True

if not workflow.configfiles:
    configfile: "coffea4bees/workflows/config/ttHbb_bkg_syst_Run2.yml"

include: "helpers/bkg_syst_common.smk"
if "A2_STUDY" not in globals():            # standalone: A_2 provides the dataset
    include: "Snakefile_bkg_syst_A_2_make_subsamples.smk"

# ── Stage A_3 Base Config ─────────────────────────────────────────────────────
A3_CFG_TEMPLATE = config.get('subsample_processor_config', "coffea4bees/workflows/config/analysis_config_bkg_syst_subsamples.yml")
A3_CFG_STAGED = f"{out_a3}configs/analysis_config_bkg_syst_subsamples.yml"

rule stage_subsample_processor_config:
    input:
        template = A3_CFG_TEMPLATE,
    output:
        staged = A3_CFG_STAGED,
    run:
        with open(input.template) as f:
            cfg = yaml.safe_load(f)
        classifiers = config.get('classifiers', [config.get('classifier', 'SvB_MA')])
        if isinstance(classifiers, str):
            classifiers = [c.strip() for c in classifiers.split() if c.strip()]
        if 'SvB' in classifiers and 'mixed_svb_model' in config:
            cfg['config']['SvB'] = [{'path': config['mixed_svb_model'], 'name': 'Final'}]
        else:
            cfg['config']['SvB'] = None
        if 'SvB_MA' in classifiers:
            ma_model = config.get('mixed_svb_ma_model', config.get('mixed_svb_model'))
            if ma_model:
                cfg['config']['SvB_MA'] = [{'path': ma_model, 'name': 'Final'}]
        else:
            cfg['config']['SvB_MA'] = None
        pairing = ((config.get('analysis_config') or {}).get('config') or {}).get('pairing')
        if pairing:
            cfg['config']['pairing'] = pairing
        cand_sel_cfg = (
            ((config.get('phaseA_3') or {}).get('analysis') or {}).get('config', {}).get('candidates_selection_cfg')
            or ((config.get('analysis_config') or {}).get('config') or {}).get('candidates_selection_cfg')
            or config.get('candidates_selection_cfg')
        )
        if cand_sel_cfg:
            cfg['config']['candidates_selection_cfg'] = cand_sel_cfg
        svb_binning = (
            ((config.get('phaseA_3') or {}).get('analysis') or {}).get('config', {}).get('svb_binning_file')
            or ((config.get('analysis_config') or {}).get('config') or {}).get('svb_binning_file')
            or config.get('svb_binning_file')
        )
        if svb_binning:
            cfg['config']['svb_binning_file'] = svb_binning
        # subsample_hist_cuts: the mixed data's hist_cuts, e.g. the same jet-multiplicity slices as F_1
        if config.get('subsample_hist_cuts'):
            cfg['config']['hist_cuts'] = list(config['subsample_hist_cuts'])
        four_tag_tight = ((config.get('phaseA_3') or {}).get('analysis') or {}).get('config', {}).get('fourTag_use_tight')
        if four_tag_tight is None:
            four_tag_tight = ((config.get('analysis_config') or {}).get('config') or {}).get('fourTag_use_tight')
        if four_tag_tight is None and 'fourTag_use_tight' in config:
            four_tag_tight = config['fourTag_use_tight']
        if four_tag_tight is not None:
            cfg['config']['fourTag_use_tight'] = bool(four_tag_tight)
        lepton_veto = ((config.get('phaseA_3') or {}).get('analysis') or {}).get('config', {}).get('apply_lepton_veto')
        if lepton_veto is None:
            lepton_veto = ((config.get('analysis_config') or {}).get('config') or {}).get('apply_lepton_veto')
        if lepton_veto is None and 'apply_lepton_veto' in config:
            lepton_veto = config['apply_lepton_veto']
        if lepton_veto is not None:
            cfg['config']['apply_lepton_veto'] = bool(lepton_veto)
        if config.get('test', False):
            cfg.setdefault('runner', {}).update({
                'condor': False,
                'shared_dask': False,
                'run_performance': False,
                'workers': 4,
                'chunksize': int(config.get('test_chunksize', 30000)),
            })
        write_yaml(output.staged, cfg)

ci_json = config['classifier_inputs_json']
friend_json = config['mixeddata_friend_json']

localrules: all_bkg_syst_A_3, stage_subsample_processor_config, A3_merge_mixed, A3_plot_config, A3_validation, A3_plot_config_noFvT, A3_validation_noFvT, A3_svb_config, A3_svb_bootstrap, all_subsample_coffea, all_classifier_inputs_mixeddata, all_friends_mixeddata, merge_classifier_inputs_mixeddata_json, merge_mixeddata_friends_json

# The no-FvT validation (rule A3_validation_noFvT) needs the nominal FvT model's 3b x JCM: off for
# bkg_model: mvd (no 3b model) and with validation.noFvT: false.
A3_NOFVT_PLOTS = (str(config.get('bkg_model', 'fvt')).lower() != 'mvd'
                  and bool((config.get('validation') or {}).get('noFvT', True)))

# Combined (multijet + ttbar_PSData) SvB Poisson bootstrap using the A_3 SvB_MA / SvB friend trees.
_a3_clfs = config.get('classifiers', [config.get('classifier', 'SvB_MA')])
if isinstance(_a3_clfs, str):
    _a3_clfs = [c.strip() for c in _a3_clfs.split() if c.strip()]
_a3_has_svb_ma = 'SvB_MA' in _a3_clfs
_a3_has_svb = 'SvB' in _a3_clfs
A3_SVB_BOOT = (N_SUBSAMPLES >= 2 and (_a3_has_svb_ma or _a3_has_svb)
               and bool((config.get('validation') or {}).get('svb_bootstrap', True)))
_is_tthbb_boot = (channel == "ttHbb" or config.get('variable') in ("SvB_MA_ps_ttHbb", "SvB_ps_ttHbb"))
A3_SVB_VARS = []
if _a3_has_svb_ma:
    A3_SVB_VARS.extend(["SvB_MA_ps", "SvB_MA_ps_ttHbb"] if _is_tthbb_boot else ["SvB_MA_ps"])
if _a3_has_svb:
    A3_SVB_VARS.extend(["SvB_ps", "SvB_ps_ttHbb"] if _is_tthbb_boot else ["SvB_ps"])
A3_SVB_OUT = f"{out_a3}svb_bootstrap/"

# ── Master Target Rules ───────────────────────────────────────────────────────
rule all_bkg_syst_A_3:
    input:
        expand(f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.coffea", v=SUBSAMPLES),
        ci_json,
        friend_json,
        f"{out_a3}validation/plots/plots_done.txt",
        *([f"{out_a3}validation/plots_noFvT/plots_done.txt"] if A3_NOFVT_PLOTS else []),
        *(expand(f"{A3_SVB_OUT}{{var}}/index.html", var=A3_SVB_VARS) if A3_SVB_BOOT else []),
        *(expand(f"{A3_SVB_OUT}{{var}}/summary.yml", var=A3_SVB_VARS) if A3_SVB_BOOT else []),

rule all_subsample_coffea:
    input:
        expand(f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.coffea", v=SUBSAMPLES)

rule all_classifier_inputs_mixeddata:
    input:
        ci_json

rule all_friends_mixeddata:
    input:
        friend_json

# ── Unified Single-Pass Subsample Processing ───────────────────────────────────
rule process_subsample_single_pass:
    input:
        ds_file = MULTISAMPLE_DATASET,
        cfg = A3_CFG_STAGED,
    output:
        coffea = f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.coffea",
        json_meta = f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.json",
    log:
        f"{out_a3}logs/process_subsample_v{{v}}.log"
    params:
        processor = config.get('analysis_processor') or (config.get('analysis_config', {}) or {}).get('processor') or f"coffea4bees/analysis/processors/processor_{channel}.py",
        dataset = lambda wildcards: f"{config['multisample_dataset_name']}:{wildcards.v}",
        output_path = out_a3,
        years = " ".join(YEARS),
        container_wrapper = container_wrapper,
        condor_flags = condor_flags,
        python_bin = python_bin,
        weights_file = config.get('weights_file', f"coffea4bees/metadata/weights/weights_{channel}.yml"),
        friend_base = lambda wildcards: f"{config['mixeddata_friend_base'].rstrip('/')}/v{wildcards.v}/",
        classifier_input_base = lambda wildcards: f"{config['classifier_inputs_base'].rstrip('/')}/v{wildcards.v}/",
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.coffea}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} runner.py {input.cfg} \
            --processor {params.processor} \
            --metadata {input.ds_file} \
            --datasets {params.dataset} \
            --years {params.years} \
            --weights {params.weights_file} \
            --output-path {params.output_path} \
            --output $(basename {output.coffea}) \
            --friend-base {params.friend_base} \
            --config-overrides make_classifier_input={params.classifier_input_base} make_friend_SvB={params.friend_base} \
            {params.condor_flags} 2>&1 | tee {log}
        test -s {output.json_meta}      # runner's friend manifest (HCR_input + SvB_MA): C and F read it
        """

# ── Merge Classifier Inputs JSON Manifest ─────────────────────────────────────
rule merge_classifier_inputs_mixeddata_json:
    input:
        jsons = expand(f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.json", v=SUBSAMPLES),
    output:
        target_json = ci_json,
        done = f"{out_a3}classifier_inputs/merge_all_subsamples.done",
    params:
        nominal_ci = config.get(
            "nominal_classifier_inputs",
            "coffea4bees/metadata/datasets/classifier_inputs_ttHbb.json"
            if channel == "ttHbb" else
            "coffea4bees/metadata/datasets/classifier_inputs.json"
        ),
        python_bin = python_bin,
    log:
        f"{out_a3}logs/merge_classifier_inputs_mixeddata_json.log"
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.target_json}) $(dirname {output.done}) $(dirname {log})
        nom_arg=""
        if [ -n "{params.nominal_ci}" ] && [ -f "{params.nominal_ci}" ]; then
            nom_arg="--nominal-ci {params.nominal_ci}"
        fi
        {params.python_bin} coffea4bees/hemisphere_mixing/merge_classifier_inputs.py \
            --inputs {input.jsons} \
            --output-json {output.target_json} \
            --output-done {output.done} \
            $nom_arg 2>&1 | tee {log}
        """

# ── Merge Friend Trees Metadata JSON ──────────────────────────────────────────
rule merge_mixeddata_friends_json:
    input:
        jsons = expand(f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.json", v=SUBSAMPLES),
    output:
        target_json = friend_json,
        done = f"{out_a3}friends/merge_all_friends.done",
    params:
        container_wrapper = container_wrapper,
        python_bin = python_bin,
    log:
        f"{out_a3}logs/merge_mixeddata_friends_json.log"
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.target_json}) $(dirname {output.done}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} coffea4bees/hemisphere_mixing/merge_subsample_friends.py \
            --inputs {input.jsons} \
            --output-json {output.target_json} \
            --output-done {output.done} 2>&1 | tee {log}
        """

# ── Validation: do the closure samples look like the 4b data / the nominal model (SvB first)? ──
# The standard plotting (coffea4bees/plots/makePlots.py + make_gallery, via rules/analysis.smk
# make_plots) on [inputs.nominal_hists, the merged A_3 histograms] with --combine_input_files:
# points 4b data, stack nominal model (3b x JCM x FvT + its ttbar), lines the mean of the N mixed
# subsamples and one of them; plot config coffea4bees/plots/metadata/plots_bkg_syst_mixed_validation.yml
# (regions SR / SB, categories inclusive / pass_nSelJets_gt6).
VAL = config.get('validation') or {}
A3_VAL_DIR = f"{out_a3}validation/"
A3_MIXED_MERGED = f"{A3_VAL_DIR}histAll_{channel}_mixeddata_subsamples.coffea"
A3_VAL_PLOT_CONFIG = f"{A3_VAL_DIR}plots_bkg_syst_mixed_validation.yml"
PLOT_YEAR = YEARS[0] if len(YEARS) == 1 else ("Run3" if any("202" in y for y in YEARS) else "RunII")

use rule merging_coffea_files from analysis as A3_merge_mixed with:
    input:
        files = expand(f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.coffea", v=SUBSAMPLES),
        script = "src/tools/merge_coffea_files.py"
    output: A3_MIXED_MERGED
    log: f"{out_a3}logs/merge_mixed.log"
    params:
        run_performance = False,
        run_container_wrapper = container_wrapper,
        python_bin = python_bin,
        input_files = lambda wildcards, input: " ".join(input.files)

rule A3_plot_config:
    input: VAL.get('plot_template', "coffea4bees/plots/metadata/plots_bkg_syst_mixed_validation.yml")
    output: A3_VAL_PLOT_CONFIG
    run:
        with open(input[0]) as f:
            cfg = yaml.safe_load(f)
        k = int(VAL.get('subsample', 0))
        h = cfg['hists']
        h['mixed_mean']['process'] = [f"{SUB_PREFIX}_v{v}" for v in SUBSAMPLES]
        h['mixed_mean']['scalefactor'] = 1.0 / N_SUBSAMPLES
        h['mixed_mean']['label'] = h['mixed_mean']['label'].replace("MIXED_N", str(N_SUBSAMPLES))
        h['mixed_one']['process'] = f"{SUB_PREFIX}_v{k}"
        h['mixed_one']['label'] = h['mixed_one']['label'].replace("MIXED_ONE", f"{SUB_PREFIX}_v{k}")
        # the nominal model's ttbar: ttHbb's Phase F has TTbar4b_from_d3 (filled as threeTag), no MC
        cfg['stack']['TTbar']['process'] = VAL.get('model_ttbar', ["TTbar4b_from_d3"])
        cfg['stack']['TTbar']['tag'] = VAL.get('model_ttbar_tag', "threeTag")
        write_yaml(output[0], cfg)

use rule make_plots from analysis as A3_validation with:
    input:
        coffea_file = [config['nominal_coffea'], A3_MIXED_MERGED],
        metadata_file = A3_VAL_PLOT_CONFIG,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{A3_VAL_DIR}plots/plots_done.txt"
    params:
        output_dir = f"{A3_VAL_DIR}plots/",
        metadata = A3_VAL_PLOT_CONFIG,
        extra_arguments = " ".join(["--combine_input_files", "-f png", f"--year {PLOT_YEAR}", "--only",
                                    *VAL.get('hists', [f"SvB_MA.ps_{channel}", "SvB_MA.ps", "SvB_MA.tt_vs_mj"])]),
        gallery_title = "Stage_A_3_Subsample_Validation_Plots",
        run_container_wrapper = container_wrapper,
        python_bin = python_bin
    log: f"{out_a3}logs/validation_plots.log"

# ── No-FvT validation: the closure samples against the nominal model WITHOUT FvT ─────────────────
# Before any FvT is trained: does the mean of the N subsamples (four-tag, unit weight) look like the
# four-tag data, against the nominal 3b x JCM model with no FvT? SvB_MA_noFvT: the nominal histAll has
# it (3b x JCM), and the A_3 pass fills it too (no JCM there, so weight_noFvT is the event weight and
# SvB_MA_noFvT equals SvB_MA for the four-tag subsamples). Mixed and declustered subsamples alike;
# off for bkg_model: mvd (no 3b model; A3_NOFVT_PLOTS).
A3_VAL_PLOT_CONFIG_NOFVT = f"{A3_VAL_DIR}plots_bkg_syst_nofvt_validation.yml"

rule A3_plot_config_noFvT:
    input: VAL.get('plot_template_noFvT', "coffea4bees/plots/metadata/plots_bkg_syst_nofvt_validation_HH4b.yml")
    output: A3_VAL_PLOT_CONFIG_NOFVT
    run:
        with open(input[0]) as f:
            cfg = yaml.safe_load(f)
        h = cfg['hists']
        h['mixed_mean']['process'] = [f"{SUB_PREFIX}_v{v}" for v in SUBSAMPLES]
        h['mixed_mean']['scalefactor'] = 1.0 / N_SUBSAMPLES
        h['mixed_mean']['label'] = h['mixed_mean']['label'].replace("MIXED_N", f"{N_SUBSAMPLES} subsamples")
        cfg['stack']['TTbar']['process'] = VAL.get('model_ttbar', ["TTbar4b_from_d3"])
        cfg['stack']['TTbar']['tag'] = VAL.get('model_ttbar_tag', "threeTag")
        write_yaml(output[0], cfg)

use rule make_plots from analysis as A3_validation_noFvT with:
    input:
        coffea_file = [config['nominal_coffea'], A3_MIXED_MERGED],
        metadata_file = A3_VAL_PLOT_CONFIG_NOFVT,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{A3_VAL_DIR}plots_noFvT/plots_done.txt"
    params:
        output_dir = f"{A3_VAL_DIR}plots_noFvT/",
        metadata = A3_VAL_PLOT_CONFIG_NOFVT,
        extra_arguments = " ".join(["--combine_input_files", "-f png", f"--year {PLOT_YEAR}", "--only",
                                    *VAL.get('hists_noFvT', ["SvB_MA_noFvT.ps", f"SvB_MA_noFvT.ps_{channel}"])]),
        run_container_wrapper = container_wrapper,
        python_bin = python_bin
    log: f"{out_a3}logs/validation_plots_noFvT.log"

if A3_SVB_BOOT:
    rule A3_svb_config:
        input: A3_CFG_STAGED
        output: f"{A3_SVB_OUT}analysis_config_svb_dump.yml"
        run:
            with open(input[0]) as f:
                cfg = yaml.safe_load(f)
            _boot_inc = [c for c in ('SvB_MA', 'SvB') if c in _a3_clfs]
            _boot_friends = {c: f"{friend_json}@@{c}" for c in _boot_inc}
            cfg['config'].update({
                'blind': False,
                'apply_FvT': False,
                'apply_JCM': False,
                'apply_trigWeight': False,
                'run_SvB': True,
                'SvB_MA': True if _a3_has_svb_ma else None,
                'SvB': True if _a3_has_svb else None,
                'fill_histograms': False,
                'dump_SvB_in_SR': True,
                'friends_include': _boot_inc,
                'friends': _boot_friends,
            })
            if not config.get('test', False):
                cfg.setdefault('runner', {}).update({
                    'chunksize': int(VAL.get('svb_bootstrap_chunksize', 500000)),
                    'worker_memory': str(VAL.get('svb_bootstrap_worker_memory', '4GB')),
                })
            write_yaml(output[0], cfg)

    rule A3_svb_dump:
        input:
            ds_file = MULTISAMPLE_DATASET,
            cfg = f"{A3_SVB_OUT}analysis_config_svb_dump.yml",
            friends_done = f"{out_a3}friends/merge_all_friends.done",
        output: f"{A3_SVB_OUT}dumps/svb_dump__{{year}}.coffea"
        log: f"{A3_SVB_OUT}logs/dump__{{year}}.log"
        wildcard_constraints:
            year = "|".join(YEARS)
        params:
            processor = config.get('analysis_processor') or (config.get('analysis_config', {}) or {}).get('processor') or f"coffea4bees/analysis/processors/processor_{channel}.py",
            dataset = config['multisample_dataset_name'],
            weights_file = config.get('weights_file', f"coffea4bees/metadata/weights/weights_{channel}.yml"),
            container_wrapper = container_wrapper,
            condor_flags = condor_flags,
            test_flag = "-t" if config.get("test", False) else "",
            python_bin = python_bin,
        shell:
            """
            set -eo pipefail
            mkdir -p $(dirname {output}) $(dirname {log})
            {params.container_wrapper} {params.python_bin} runner.py {input.cfg} \
                --processor {params.processor} \
                --metadata {input.ds_file} \
                --datasets {params.dataset} \
                --years {wildcards.year} \
                --weights {params.weights_file} \
                --output-path $(dirname {output})/ \
                --output $(basename {output}) \
                {params.condor_flags} {params.test_flag} 2>&1 | tee {log}
            """

    rule A3_svb_bootstrap:
        input: expand(f"{A3_SVB_OUT}dumps/svb_dump__{{year}}.coffea", year=YEARS)
        output:
            index = f"{A3_SVB_OUT}{{var}}/index.html",
            summary = f"{A3_SVB_OUT}{{var}}/summary.yml",
        log: f"{A3_SVB_OUT}logs/bootstrap_{{var}}.log"
        wildcard_constraints:
            var = "|".join(A3_SVB_VARS)
        params:
            prefix = SUB_PREFIX,
            toys = int(VAL.get('svb_bootstrap_toys', 30)),
            title = lambda wildcards: f"{config.get('label', channel)}_{wildcards.var}_SR_fourTag_{N_SUBSAMPLES}samples",
            container_wrapper = container_wrapper,
            python_bin = python_bin,
        shell:
            """
            set -eo pipefail
            mkdir -p $(dirname {output.index}) $(dirname {log})
            {params.container_wrapper} {params.python_bin} coffea4bees/workflows/scripts/svb_bootstrap.py {input} \
                --outdir $(dirname {output.index}) --prefix {params.prefix} \
                --var {wildcards.var} --include-ttbar --toys {params.toys} \
                --title {params.title} 2>&1 | tee {log}
            """
