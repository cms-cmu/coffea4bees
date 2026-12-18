# ==============================================================================
# coffea4bees/workflows/Snakefile_bkg_syst_F_2_run_two_stage_closure.smk
#
# Stage F_2: Two-Stage Closure Fit & Background Systematic Covariance Extraction
# ==============================================================================
#
# OVERVIEW & OBJECTIVE:
# Performs the two-stage closure test and extracts the multijet background
# systematic covariance matrix and shape nuisance vectors across the 16
# independent mixed-data pseudo-experiments (mix_0..mix_15).
#
# MATHEMATICAL FORMULATION:
# The two-stage closure methodology rigorously decouples statistical fluctuations
# from genuine systematic non-closure modeling biases:
#
#   1. Stage 0 (Statistical Variance Quantification):
#      Measures the covariance across the ensemble of N=16 pseudo-experiments:
#        V_{ij}^{(0)} = \frac{1}{N-1} \sum_{k=1}^N (y_i^{(k)} - \bar{y}_i)(y_j^{(k)} - \bar{y}_j)
#      where y_i^{(k)} is the bin yield in bin i for pseudo-experiment k.
#
#   2. Stage 1 (Systematic Bias & Orthogonal Basis Decomposition):
#      Evaluates the ensemble-average non-closure discrepancy between the background
#      model and the target 4-tag mixed data:
#        \Delta y_i = \bar{y}_i^{model} - \bar{y}_i^{target}
#      An SVD / PCA decomposition of the discrepancy covariance identifies the
#      dominant orthogonal shape eigenvectors (basis vectors b_1, b_2, ...).
#      These eigenvectors form the systematic shape nuisance parameters used in Combine.
#
#   3. Stage 2 (Spurious Signal Verification):
#      Fits a signal-plus-background model to each pseudo-experiment with the
#      extracted systematic shape variations enabled, verifying that the signal
#      strength modifier r is consistent with zero (|r| < delta_r) and no spurious
#      signal is induced by background modeling imperfections.
#
# WORKFLOW EXECUTION PIPELINE / RULES BREAKDOWN:
#   1. Coffea to ROOT Conversion (`coffea_to_root_closure`):
#      - Reads the 16 Stage F_1 data and mixed-data coffea files.
#      - Converts histogram objects into ROOT TH1D format via
#        `coffea4bees/stats_analysis/convert_closure_coffea_to_root.py`.
#      - Writes: `root_inputs/histAll_{label}.root`
#   2. Signal ROOT Preparation (`make_signal_root_closure`):
#      - Extracts signal shape histograms from nominal stitched MC via
#        `coffea4bees/stats_analysis/make_signal_root.py`.
#      - Writes: `root_inputs/hist_signal_{channel}.root` (processes: `signal_processes`)
#   3. Two-Stage Closure Fit (`run_two_stage_closure`):
#      - Runs `coffea4bees/stats_analysis/runTwoStageClosure.py` inside Combine container.
#      - Computes Stage 0 variance, Stage 1 bias decomposition, and Stage 2 spurious signal.
#      - Outputs: `closure_fits/{channel}/{var}/hists_closure_{mix_name}_{var}_rebin{r}.pkl`
#        and corresponding ROOT file containing covariance matrices and eigenvector templates.
#   4. Validation & Count Diagnostics (`check_closure_validation`):
#      - Runs `dumpTwoStageInputs.py` to verify bin count integrity and checks
#        consistency against reference validation thresholds.
#   5. (Optional) TTbar Comparison (`all_ttbar_MC_vs_d3`):
#      - Generates data-driven 3-tag vs MC comparisons for ttbar background.
#
# INPUTS:
#   - Stage F_1 Coffea outputs: output/.../bkg_syst_F_1_analysis/closure_v{m}/histAll_{data,mixeddata}_v{m}.coffea
#   - Nominal Stitched MC: inputs/histAll_ttHbb_stitched.coffea (or nominal coffea)
#
# OUTPUTS:
#   - Merged Closure ROOT: output/.../bkg_syst_F_2_run_two_stage_closure/root_inputs/histAll_{label}.root
#   - Signal ROOT: output/.../bkg_syst_F_2_run_two_stage_closure/root_inputs/hist_signal_{channel}.root
#   - Systematic Covariance Pickle: output/.../bkg_syst_F_2_run_two_stage_closure/closure_fits/.../hists_closure_*.pkl
#   - Systematic Templates ROOT: output/.../bkg_syst_F_2_run_two_stage_closure/closure_fits/.../hists_closure_*.root
#   - Validation Count Reports: output/.../bkg_syst_F_2_run_two_stage_closure/closure_counts_{label}.yml
#
# EXECUTION ENVIRONMENT:
#   - Cluster: cmslpc (using `./run_container combine` / Combine CMSSW container)
# ==============================================================================

import os

if not workflow.configfiles:
    configfile: "coffea4bees/workflows/config/ttHbb_bkg_syst_Run2.yml"

include: "helpers/common.smk"

phase_e_cfg = resolve_config_section(config, primary_key='phase_e', fallback_keys=['phaseE', 'closure'])
for k, v in phase_e_cfg.items():
    config.setdefault(k, v)

config.setdefault('label', "ttHbb_mixeddata")
config.setdefault('output_path', "output/ttHbb_mixeddata_closure/")
config.setdefault('mix_name', "3bDvTMix4bDvT")
config.setdefault('classifier', "SvB_MA")
config.setdefault('variable', "SvB_MA_ps_ttHbb")
config.setdefault('channel', "ttHbb")
config.setdefault('rebin', "1")
config.setdefault('closure_extra_args', "")
config.setdefault('scale_mixed', 1.0)
default_combine_wrapper = "" if (os.getenv("CI") or not os.path.exists("./run_container")) else "./run_container combine"
config.setdefault('combine_container_wrapper', config.get('container_wrapper', default_combine_wrapper))
default_analysis_wrapper = "" if (os.getenv("CI") or not os.path.exists("./run_container")) else "./run_container"
config.setdefault('analysis_container_wrapper', config.get('analysis_wrapper', default_analysis_wrapper))
python_bin = config.get('python_bin', os.getenv("CONTAINER_PYTHON", "python"))
config.setdefault('python_bin', python_bin)
combine_cmd = f"{config['combine_container_wrapper']} python3" if config.get('combine_container_wrapper') else config['python_bin']

raw_years = config.get('years', ['UL16_preVFP', 'UL16_postVFP', 'UL17', 'UL18'])
if isinstance(raw_years, str):
    YEARS = [str(y).strip() for y in raw_years.split() if str(y).strip()]
else:
    YEARS = [str(y) for y in raw_years]
config['years'] = YEARS
# closure years: the workflow's years unless set (was a hardcoded Run 2 list, which broke Run 3)
config.setdefault('years_closure', ' '.join(YEARS))

out = config['output_path']
if not out.endswith("/"):
    out += "/"
out_f2 = config.get('out_f2', f"{out}bkg_syst_F_2_run_two_stage_closure/")
if not out_f2.endswith("/"):
    out_f2 += "/"
if 'out_a3' not in globals():     # standalone: no bkg_syst_common
    out_a3 = f"{out}bkg_syst_A_3_process_subsamples/"
mix_name = config['mix_name']
channel = config['channel']

raw_classifiers = config.get('classifiers', [config.get('classifier', "SvB_MA")])
if isinstance(raw_classifiers, str):
    raw_classifiers = [c.strip() for c in raw_classifiers.split() if c.strip()]
else:
    raw_classifiers = list(raw_classifiers)

# Determine available classifiers:
# If SvB is requested, verify that SvB alone actually exists in inputs/bkg; if not, drop it gracefully
CLASSIFIERS = []
for c in raw_classifiers:
    if c == "SvB":
        # Check if SvB is explicitly disabled or missing from inputs
        inputs_cfg = config.get('inputs', {})
        if isinstance(inputs_cfg, dict) and inputs_cfg.get('SvB') in (None, '', 'none', 'null') and 'SvB' in inputs_cfg:
            continue
        if config.get('SvB') in (None, '', 'none', 'null') and 'SvB' in config:
            continue
        # Check bkg coffea file if already present
        bkg_cand = f"{out}bkg_syst_F_1_analysis/histAll_mixeddata_bkgs.coffea"
        if os.path.exists(bkg_cand):
            try:
                from coffea.util import load
                bkg_data = load(bkg_cand)
                hists = bkg_data.get("hists", {})
                has_svb = any(
                    (k.startswith("SvB_v") or k.startswith("SvB.") or ".SvB_" in k)
                    and not (k.startswith("SvB_MA") or ".SvB_MA" in k)
                    for k in hists.keys()
                )
                if not has_svb:
                    continue
            except Exception:
                pass
        # Check root inputs if already present
        root_cand = f"{out_f2}root_inputs/histAll_{config.get('label', 'ttHbb_mixeddata')}.root"
        if os.path.exists(root_cand):
            try:
                import uproot
                with uproot.open(root_cand) as rf:
                    has_svb = any("SvB_" in k and "SvB_MA_" not in k for k in rf.keys())
                    if not has_svb:
                        continue
            except Exception:
                pass
    CLASSIFIERS.append(c)

if not CLASSIFIERS:
    CLASSIFIERS = [config.get('classifier', "SvB_MA")]

primary_classifier = CLASSIFIERS[0]
classifier = primary_classifier

default_subvar = config.get('variable_substem', 'ps_ttHbb')
cfg_var_map = config.get('classifier_variables', {})
var_map = {}
for c in CLASSIFIERS:
    if c in cfg_var_map:
        var_map[c] = cfg_var_map[c]
    elif c == config.get('classifier'):
        var_map[c] = config.get('variable', f"{c}_{default_subvar}")
    else:
        var_map[c] = f"{c}_{default_subvar}"

def get_var_for_classifier(clf):
    return var_map.get(clf, f"{clf}_{default_subvar}")

var = get_var_for_classifier(primary_classifier)

raw_rebins = config.get('closure_rebin_candidates', [config.get('rebin', 12)])
if isinstance(raw_rebins, (int, str)):
    if isinstance(raw_rebins, str):
        REBIN_CANDIDATES = [int(r) for r in raw_rebins.split()]
    else:
        REBIN_CANDIDATES = [int(raw_rebins)]
else:
    REBIN_CANDIDATES = [int(r) for r in raw_rebins]

closure_region = config.get('closure_region', config.get('region', 'SR'))
raw_closure_regions = config.get('closure_regions', [closure_region, 'SB'] if closure_region != 'SB' else ['SR', 'SB'])
if isinstance(raw_closure_regions, str):
    CLOSURE_REGIONS = [r.strip() for r in raw_closure_regions.split()]
else:
    CLOSURE_REGIONS = list(raw_closure_regions)
if closure_region not in CLOSURE_REGIONS:
    CLOSURE_REGIONS.insert(0, closure_region)

rebin_str = f"rebin{config.get('rebin', REBIN_CANDIDATES[0])}"
closure_output_dir = f"{out_f2}closure_fits/{mix_name}/{classifier}/{rebin_str}/{closure_region}/{channel}/"
closure_pkl = f"{closure_output_dir}hists_closure_{mix_name}_{var}_{rebin_str}.pkl"


# TTbar comparison outputs
ttbar_compare_plot_config = config.get('ttbar_compare_plot_config', "coffea4bees/plots/metadata/plotsTTbar_MCvsFromD3.yml")
ttbar_mc_datasets = config.get('ttbar_processes', ['TTTo2L2Nu_stitched', 'TTToSemiLeptonic_stitched', 'TTToHadronic_stitched'])
TTBAR_COMPARISON_OUTPUTS = [
    f"{out_f2}plots_ttbar_MC_vs_d3/plots_done.txt",
    f"{out_f2}ttbar_MC_vs_d3_cutflow.html",
    f"{out_f2}ttbar_MC_vs_d3_cutflow.txt",
]

wildcard_constraints:
    classifier = "|".join(CLASSIFIERS),
    var = "|".join(dict.fromkeys(var_map.values())),
    region = "|".join(CLOSURE_REGIONS),
    rebin = r"\d+",

localrules: all_bkg_syst_F_2, copy_official_closure_summary, coffea_to_root_closure, make_signal_root_closure, run_two_stage_closure, evaluate_closure_candidates, select_closure_rebin, make_closure_summary_html, check_closure_validation, make_plots_ttbar_MC_vs_d3, ttbar_MC_vs_d3_cutflow, all_ttbar_MC_vs_d3

rule all_bkg_syst_F_2:
    input:
        f"{out_f2}closure_summary.json",
        f"{out_f2}closure_summary.html",
        expand(f"{out_f2}summary_{{classifier}}.html", classifier=CLASSIFIERS),
        expand(f"{out_f2}summary_{{classifier}}_{{region}}.json", classifier=CLASSIFIERS, region=CLOSURE_REGIONS),

n_models_closure = int(config.get('n_subsamples', config.get('n_models', config.get('n_samples', 16))))

subsample_indices_closure = config.get('subsample_indices', list(range(n_models_closure)))
if isinstance(subsample_indices_closure, str):
    subsample_indices_closure = [int(x) for x in subsample_indices_closure.split()]


def get_closure_coffea_inputs(wildcards):
    inputs = {
        'bkg': f"{out}bkg_syst_F_1_analysis/histAll_mixeddata_bkgs.coffea",
        'mix': [f"{out_a3}histAll_{channel}_mixeddata_v{v}.coffea" for v in subsample_indices_closure],
        'nominal': config['nominal_coffea'],
    }
    return inputs

# closure_hist_cut: one or more boolean hist-cut axes (processor hist_cuts, e.g. pass_nSelJets_eq4) that
# the closure keeps at True -- in the background model, the mixed data and the nominal signal alike.
# Every input histogram must have been filled with that cut (the converters fail on a missing axis).
_closure_hist_cut = config.get('closure_hist_cut') or []
if isinstance(_closure_hist_cut, str):
    _closure_hist_cut = _closure_hist_cut.split()
CLOSURE_HIST_CUT_ARGS = " ".join(f"--hist_cut {c}" for c in _closure_hist_cut)

rule coffea_to_root_closure:
    input:
        unpack(get_closure_coffea_inputs),
        script = "coffea4bees/stats_analysis/convert_closure_coffea_to_root.py"
    output:
        f"{out_f2}root_inputs/histAll_{config['label']}.root"
    params:
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin'],
        closure_dir = f"{out}bkg_syst_F_1_analysis/",
        bkg_coffea = f"{out}bkg_syst_F_1_analysis/histAll_mixeddata_bkgs.coffea",
        mixed_dir = out_a3,
        channel = channel,
        mix_name = mix_name,
        subsample_indices = " ".join(str(v) for v in subsample_indices_closure),
        scale_mixed = config.get('scale_mixed', 1.0),
        # closure_convert_args: options of convert_closure_coffea_to_root.py only (e.g. the MvD method's
        # --bkg_process/--tt_process); closure_extra_args also goes to runTwoStageClosure.py
        extra_args = " ".join(filter(None, [config.get('closure_extra_args', ''), config.get('closure_convert_args', ''),
                                            CLOSURE_HIST_CUT_ARGS]))
    log:
        f"{out_f2}logs/coffea_to_root_closure.log"
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} {input.script} \
            --closure_dir {params.closure_dir} \
            --bkg_coffea {params.bkg_coffea} \
            --nominal_coffea {input.nominal} \
            --mixed_dir {params.mixed_dir} \
            --channel {params.channel} \
            --mix_name {params.mix_name} \
            --subsample_indices {params.subsample_indices} \
            --scale_mixed {params.scale_mixed} \
            {params.extra_args} \
            -o {output} 2>&1 | tee {log}
        """

# Signal processes in inputs.nominal_hists that the closure reads as the signal shape (runTwoStageClosure
# sums ttHbb for ttHbb, GluGluToHHTo4B_cHHH1 + ZZ4b + ZH4b for any other channel)
SIGNAL_PROCESSES = list(config.get('signal_processes') or
                        (["ttHbb"] if channel == "ttHbb" else ["GluGluToHHTo4B_cHHH1", "ZZ4b", "ZH4b"]))
SIGNAL_ROOT = f"{out_f2}root_inputs/hist_signal_{channel}.root"

rule make_signal_root_closure:
    input:
        script = "coffea4bees/stats_analysis/make_signal_root.py",
        signal_file = config.get('signal_coffea') or config['nominal_coffea'],        # inputs.nominal_hists, fetched (bkg_syst_common)
    output:
        SIGNAL_ROOT
    params:
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin'],
        in_file = lambda wildcards, input: input.signal_file,
        vars = " ".join(dict.fromkeys(var_map.values())),
        processes = " ".join(SIGNAL_PROCESSES),
        years = " ".join(YEARS),
        extra_args = " ".join(filter(None, ["--dummy" if config.get('test', False) else "", CLOSURE_HIST_CUT_ARGS])),
    log:
        f"{out_f2}logs/make_signal_root_closure.log"
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} {input.script} \
            -i {params.in_file} \
            --vars {params.vars} \
            --processes {params.processes} \
            --years {params.years} \
            {params.extra_args} \
            -o {output} 2>&1 | tee {log}
        """

def _bootstrap_summary_for(clf):
    bs = config.get('bootstrap_summaries')
    if isinstance(bs, dict) and bs.get(clf):
        p = str(bs[clf])
    elif config.get('bootstrap_summary'):
        p = str(config['bootstrap_summary'])
    else:
        return ""
    return p.format(out=out, out_a3=out_a3, roast_id=config.get('roast_id', ''))


rule run_two_stage_closure:
    input:
        inroot = config.get('input_file_mix', f"{out_f2}root_inputs/histAll_{config['label']}.root"),
        sigroot = config.get('input_file_sig', SIGNAL_ROOT),
        script = "coffea4bees/stats_analysis/runTwoStageClosure.py"
    output:
        pkl = f"{out_f2}closure_fits/{mix_name}/{{classifier}}/rebin{{rebin}}/{{region}}/{channel}/hists_closure_{mix_name}_{{var}}_rebin{{rebin}}.pkl",
        status = f"{out_f2}closure_fits/{mix_name}/{{classifier}}/rebin{{rebin}}/{{region}}/{channel}/closure_status_{{var}}.json"
    params:
        combine_cmd = combine_cmd,
        mix_name = mix_name,
        classifier = "{classifier}",
        var = "{var}",
        channel = channel,
        region = "{region}",
        rebin = "{rebin}",
        output_dir = f"{out_f2}closure_fits/",
        maxBasis = config.get('max_basis', 5),
        years = config.get('years_closure', ' '.join(YEARS)),
        nMixes = len(subsample_indices_closure),
        subsample_indices = " ".join(str(v) for v in subsample_indices_closure),
        extra_args = lambda wildcards: (
            config.get('closure_extra_args', '').strip() +
            (" --match_normalization" if config.get('match_closure_normalization', False) else "") +
            (" --include_ensemble_variance" if config.get('include_ensemble_variance', False) else "") +
            (" --unify_background" if config.get('unify_background', False) else "") +
            (" --no_direct_bkg" if not config.get('use_direct_bkg', True) else "") +
            (" --no_sqrt_n_priors" if config.get('no_sqrt_n_priors', False) else "") +
            (" --independent_ttbar_psdata" if config.get('independent_ttbar_psdata', False) else "") +
            (f" --bootstrap_summary {_bootstrap_summary_for(wildcards.classifier)}" if _bootstrap_summary_for(wildcards.classifier) else "") +
            (" --skip_first_bin" if config.get('skip_first_bin', False) else "") +
            (f" --min_svb {config['min_svb']}" if config.get('min_svb') is not None and float(config.get('min_svb', 0.0)) > 0 else "") +
            (f" --basis_type {config.get('basis_type', 'fourier')}" if config.get('basis_type') else "") +
            f" --subsample_indices {' '.join(str(v) for v in subsample_indices_closure)}"
        ).strip(),
        input_file_mix = lambda wildcards, input: config.get('input_file_mix', input.inroot),
        input_file_data3b = lambda wildcards, input: config.get('input_file_data3b', input.inroot),
        input_file_sig = lambda wildcards, input: config.get('input_file_sig', input.sigroot),
        input_file_TT = lambda wildcards, input: config.get('input_file_TT', input.inroot),
    log:
        f"{out_f2}logs/run_two_stage_closure_{{classifier}}_{{var}}_rebin{{rebin}}_{{region}}.log"
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.pkl}) $(dirname {log})
        rm -f {params.output_dir}/{params.mix_name}/{wildcards.classifier}/rebin{wildcards.rebin}/{wildcards.region}/{params.channel}/hists_closure_*.root
        {params.combine_cmd} {input.script} \
            --mix_name {params.mix_name} \
            --classifier {params.classifier} \
            --var {params.var} \
            --channel {params.channel} \
            --region {wildcards.region} \
            --rebin {params.rebin} \
            --maxBasis {params.maxBasis} \
            --outputPath {params.output_dir} \
            --input_file_mix {params.input_file_mix} \
            --input_file_data3b {params.input_file_data3b} \
            --input_file_sig {params.input_file_sig} \
            --input_file_TT {params.input_file_TT} \
            --years {params.years} \
            --nMixes {params.nMixes} \
            {params.extra_args} 2>&1 | tee {log} || true
        if [ ! -f {output.pkl} ]; then
            touch {output.pkl}
        fi
        status_src="{params.output_dir}/{params.mix_name}/{wildcards.classifier}/rebin{wildcards.rebin}/{wildcards.region}/{params.channel}/closure_status.json"
        if [ ! -f "$status_src" ]; then
            echo '{{"passed": false, "rebin": {wildcards.rebin}, "error": "Missing status file"}}' > "$status_src"
        fi
        cp -f "$status_src" {output.status}
        """

checkpoint evaluate_closure_candidates:
    input:
        status_files = lambda wildcards: expand(
            f"{out_f2}closure_fits/{mix_name}/{wildcards.classifier}/rebin{{rebin}}/{wildcards.region}/{channel}/closure_status_{get_var_for_classifier(wildcards.classifier)}.json",
            rebin=REBIN_CANDIDATES
        ),
        script = "coffea4bees/stats_analysis/evaluate_closure_candidates.py",
    output:
        summary = f"{out_f2}summary_{{classifier}}_{{region}}.json"
    log:
        f"{out_f2}logs/evaluate_closure_candidates_{{classifier}}_{{region}}.log"
    params:
        channel = channel,
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin']
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.summary}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} {input.script} \
            --status-files {input.status_files} \
            --channel {params.channel} \
            --output {output.summary} 2>&1 | tee {log}
        """

def get_closure_summary_inputs(wildcards):
    clf = wildcards.classifier
    inputs = {
        'script': "coffea4bees/stats_analysis/make_closure_summary_html.py",
        'summary_sr': f"{out_f2}summary_{clf}_SR.json",
    }
    if 'SB' in CLOSURE_REGIONS:
        inputs['summary_sb'] = f"{out_f2}summary_{clf}_SB.json"
    return inputs

rule make_closure_summary_html:
    input:
        unpack(get_closure_summary_inputs)
    output:
        html = f"{out_f2}summary_{{classifier}}.html"
    log:
        f"{out_f2}logs/make_closure_summary_html_{{classifier}}.log"
    params:
        output_dir = out_f2,
        channel = channel,
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin'],
        sb_arg = lambda wildcards, input: f"--summary-sb {input.summary_sb}" if hasattr(input, "summary_sb") else "",
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.html}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} {input.script} \
            --classifier {wildcards.classifier} \
            --channel {params.channel} \
            --summary-sr {input.summary_sr} \
            {params.sb_arg} \
            --output_dir {params.output_dir} \
            --output {output.html} 2>&1 | tee {log}
        """

rule copy_official_closure_summary:
    input:
        json = f"{out_f2}summary_{primary_classifier}_SR.json",
        html = f"{out_f2}summary_{primary_classifier}.html",
    output:
        json = f"{out_f2}closure_summary.json",
        html = f"{out_f2}closure_summary.html",
    shell:
        """
        cp -f {input.json} {output.json}
        cp -f {input.html} {output.html}
        """

checkpoint select_closure_rebin:
    input:
        status_files = expand(
            f"{out_f2}closure_fits/{mix_name}/{classifier}/rebin{{rebin}}/SR/{channel}/closure_status.json",
            rebin=REBIN_CANDIDATES
        )
    output:
        summary = f"{out_f2}closure_rebin_summary.json"
    log:
        f"{out_f2}logs/select_closure_rebin.log"
    run:
        import json
        passing_rebins = []
        summary_records = []
        log_lines = []
        log_lines.append("=" * 70)
        log_lines.append(f"TWO-STAGE CLOSURE EVALUATION SUMMARY ({channel}):")
        log_lines.append(f"{'Rebin':<8} {'Bins':<8} {'Variance':<12} {'Bias':<12} {'Overall':<10} {'Selected Basis'}")
        log_lines.append("-" * 70)
        for sf in input.status_files:
            try:
                with open(sf, "r") as jf:
                    data = json.load(jf)
            except Exception as e:
                data = {"passed": False, "rebin": None, "error": str(e)}
            
            rebin_val = data.get("rebin")
            n_bins = data.get("n_bins")
            if n_bins is None and rebin_val:
                try:
                    n_bins = 240 // int(rebin_val)
                except Exception:
                    n_bins = "?"
            var_p = "PASS" if data.get("variance_passed") else "FAIL"
            bias_p = "PASS" if data.get("bias_passed") else "FAIL"
            overall = "PASS" if data.get("passed") else "FAIL"
            basis = data.get("selected_basis", "-")
            log_lines.append(f"{str(rebin_val):<8} {str(n_bins):<8} {var_p:<12} {bias_p:<12} {overall:<10} {str(basis)}")
            summary_records.append(data)
            if data.get("passed"):
                passing_rebins.append(int(rebin_val))
        log_lines.append("=" * 70)
        log_lines.append(f"Passing rebins eligible for Combine: {passing_rebins}")
        summary_text = "\n".join(log_lines)
        print("\n" + summary_text + "\n")
        
        with open(log[0], "w") as lf:
            lf.write(summary_text + "\n")

        with open(output.summary, "w") as out_f:
            json.dump({
                "passing_rebins": passing_rebins,
                "all_evaluations": summary_records
            }, out_f, indent=2)

rule check_closure_validation:
    input:
        closure_status = f"{out_f2}closure_fits/{mix_name}/{primary_classifier}/rebin{{rebin}}/{closure_region}/{channel}/closure_status_{get_var_for_classifier(primary_classifier)}.json",
        script = "coffea4bees/stats_analysis/tests/dumpTwoStageInputs.py"
    output:
        validation_txt = f"{out_f2}closure_validation_{config['label']}_rebin{{rebin}}.txt",
        counts_yml = f"{out_f2}closure_counts_{config['label']}_rebin{{rebin}}.yml"
    log:
        f"{out_f2}logs/closure_validation_{config['label']}_rebin{{rebin}}_{closure_region}.log"
    params:
        combine_cmd = combine_cmd,
        root_file = lambda wildcards: f"{out_f2}closure_fits/{mix_name}/{primary_classifier}/rebin{wildcards.rebin}/{closure_region}/{channel}/hists_closure_{mix_name}_{get_var_for_classifier(primary_classifier)}_rebin{wildcards.rebin}.root",
        known_counts = lambda wildcards: config.get("known_counts_closure", ""),
        test_script = "coffea4bees/stats_analysis/tests/test_runTwoStageClosure.py",
        output_dir = lambda wildcards: f"{out_f2}closure_fits/{mix_name}/{primary_classifier}/rebin{wildcards.rebin}/{closure_region}/{channel}/",
        channel = channel

    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.validation_txt}) $(dirname {log})
        echo "Dumping closure counts from {params.root_file}" > {log}
        {params.combine_cmd} {input.script} \
            --inputFile {params.root_file} \
            --outputFile {output.counts_yml} \
            --channels {params.channel} 2>&1 | tee -a {log}
        if [ -n "{params.known_counts}" ] && [ "{params.known_counts}" != "none" ] && [ -f "{params.known_counts}" ]; then
            echo "Running closure comparison against {params.known_counts}" >> {log}
            {params.combine_cmd} {params.test_script} \
                --output_path {params.output_dir} \
                --inputFile {params.root_file} \
                --knownCounts {params.known_counts} 2>&1 | tee -a {log}
        fi
        touch {output.validation_txt}
        """

# ── TTbar MC vs Data-Driven Estimate Comparison ──────────────────────────────
rule make_plots_ttbar_MC_vs_d3:
    input:
        coffea_file = f"{out}bkg_syst_F_1_analysis/histAll_{config['label']}.coffea",
        metadata_file = ttbar_compare_plot_config,
        plot_script = "coffea4bees/plots/makePlots.py"
    output:
        f"{out_f2}plots_ttbar_MC_vs_d3/plots_done.txt"
    log:
        f"{out_f2}logs/make_plots_ttbar_MC_vs_d3.log"
    params:
        output_dir = f"{out_f2}plots_ttbar_MC_vs_d3/",
        metadata = ttbar_compare_plot_config,
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-s xW -f png",
            "--year " + (YEARS[0] if len(YEARS) == 1 else ("Run3" if any("202" in y for y in YEARS) else "RunII")),
            config.get("plot_extra_arguments", ""),
        ])),
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin']
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} {input.plot_script} \
            -i {input.coffea_file} \
            -o {params.output_dir} \
            -m {params.metadata} \
            {params.extra_arguments} 2>&1 | tee {log}
        touch {output}
        """

rule ttbar_MC_vs_d3_cutflow:
    input:
        cutflow_yml = f"{out}bkg_syst_F_1_analysis/cutflow_{config['label']}.yml"
    output:
        html = f"{out_f2}ttbar_MC_vs_d3_cutflow.html",
        txt = f"{out_f2}ttbar_MC_vs_d3_cutflow.txt"
    log:
        f"{out_f2}logs/ttbar_MC_vs_d3_cutflow.log"
    params:
        title = f"{config.get('label', 'ttHbb_bkg_syst')}_ttbar_MC_vs_d3",
        mc = " ".join(ttbar_mc_datasets),
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = config['python_bin']
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        if [ -f src/tools/cutflow_ttbar_compare.py ]; then
            {params.container_wrapper} {params.python_bin} src/tools/cutflow_ttbar_compare.py {input.cutflow_yml} \
                -o {output.html} --txt {output.txt} --title {params.title} --mc {params.mc} \
                --estimate TTbar_from_d3 2>&1 | tee {log}
        else
            echo "src/tools/cutflow_ttbar_compare.py not found; skipping" 2>&1 | tee {log}
            echo "<p>ttbar MC vs TTbar_from_d3 table not available</p>" > {output.html}
            cp {log} {output.txt}
        fi
        """

rule all_ttbar_MC_vs_d3:
    input:
        f"{out_f2}plots_ttbar_MC_vs_d3/plots_done.txt",
        f"{out_f2}ttbar_MC_vs_d3_cutflow.html",
        f"{out_f2}ttbar_MC_vs_d3_cutflow.txt"

