# coffea4bees/workflows/Snakefile_MakeMixedData_6_validation.smk
# M.6: validation plots of what M.1-M.5 produced. Adds outputs only; nothing downstream reads them.
#
# One plot set, three comparisons (coffea4bees/plots/metadata/plotsMixedData_validation.yml):
#   stack  = multijet (mixeddata_all x mixed-data JCM from M.3) + ttbar MC
#   points = 4b data                                  -> vs the stack
#   line   = ttbar pseudodata (M.5)                   -> vs the stack's ttbar MC part
#
#   M6_config_mixed / M6_hists_mixed (per year)   processor_HH4b over mixeddata_all, mixed JCM applied
#   M6_config_psdata / M6_hists_psdata (per yr)   ttbar_PSData, no JCM (unit weight); read from the
#                                                 EOS handoff
#   M6_merge                                      + the upstream data / ttbar MC histograms (fetched)
#   M6_cutflow + M6_cutflow_page                  four-tag cutflow dump + closure table (the shared
#                                                 cutflow_closure_table rule)
#   M6_plot_config + M6_plots                     makePlots gallery (SR / SB, ratios)
#   M6_study (4b mixing)                          per-seed picoAODs: seed-overlap matrix (same
#                                                 replacement hemispheres), rank / distance
#                                                 distributions, and the self-match check (a mixed
#                                                 hemisphere from its own event must never occur)
#
#   M6_config_data / M6_hists_data (per year)     optional (validation.data_pass, implied by
#                                                 validation.svb): data + ttbar MC reprocessed with
#                                                 the upstream JCM, so the plots also show the
#                                                 three-tag data x JCM (no FvT), the start of the
#                                                 nominal model; replaces the upstream histograms in
#                                                 the merge (since 8ebbf698 B.1's noJCM pass fills
#                                                 only the jet multiplicities)
#   validation.isr_fsr_jets                       additional jets split into ISR-like / FSR-like
#                                                 (othJets_ISR / othJets_FSR), in every pass
#   validation.svb                                SvB on the fly (inputs.SvB_model) in every pass, so
#                                                 SvB_MA.ps is plotted for data vs synthetic, SB and SR;
#                                                 four-tag data blinded in the SR (SvB > 0.8) unless
#                                                 validation.blind: false (require_blind: 2024/2025)
#
# No closure samples here (the analysis builds them, Snakefile_bkg_syst_A_*), so no subsample line.
# 4b mixing: multijet = mixeddata_all_4bmix (all N seeds, unit weight) scaled by 1/N in the plots and
# the cutflow table.

M6_OUT = f"{out}M6/"
VAL = config.get('validation') or {}
PS_URL = f"{HANDOFF}/{PS_NAME}.yml"
M6_HISTALL = f"{M6_OUT}histAll_validation.coffea"
M6_PLOT_CONFIG = f"{M6_OUT}plotsMixedData_validation.yml"
PLOT_YEAR = "Run3" if any("202" in y for y in YEARS) else "RunII"
# Histogram categories: set explicitly, since the upstream noJCM config now carries
# fill_histograms: 'jcm' (jet multiplicities only)
M6_SVB = bool(VAL.get('svb', False))
M6_DATA_PASS = bool(VAL.get('data_pass', M6_SVB))
M6_FILL = VAL.get('fill_histograms', 'kinematics' + ('+SvB' if M6_SVB else ''))
M6_BLIND = VAL.get('blind', True)
M6_ISR_FSR = bool(VAL.get('isr_fsr_jets', False))   # othJets_ISR / othJets_FSR plots (helpers/isr_fsr_jets.py)
M6_SVB_MODEL = INPUTS.get('SvB_model')
# validation.runner: runner overrides for the synthetic and data passes. With svb on, the default is
# 20k-event chunks: the SvB evaluated on the fly ran 8 GB workers out of memory at 100k (as M.7)
M6_RUNNER = dict(VAL.get('runner') or ({'chunksize': 20000} if M6_SVB else {}))
if M6_SVB and not M6_SVB_MODEL:
    raise ValueError("validation.svb: true needs inputs.SvB_model")
if M6_DATA_PASS and M6_SVB:
    require_blind(YEARS, M6_BLIND, "M.6 data pass (validation.blind)")

def _m6_hist_config(src, dst, datasets_urls, jcm_file):
    with open(src) as f:
        cfg = yaml.safe_load(f) or {}
    tight = (cfg.get('config') or {}).get('fourTag_use_tight', False)
    if tight is not False:
        raise ValueError(f"upstream histogram config has fourTag_use_tight={tight!r}; need the non-tight selection")
    cfg['dataset_location'] = list(datasets_urls)
    cfg.get('runner', {}).pop('dataset_location', None)
    cfg.setdefault('config', {})
    cfg['config']['fill_histograms'] = M6_FILL
    cfg['config']['isr_fsr_jets'] = M6_ISR_FSR
    if M6_SVB:
        enable_svb_on_the_fly(cfg['config'], M6_SVB_MODEL, blind=False)   # synthetic samples
    if jcm_file:
        cfg['config']['apply_JCM'] = True
        cfg['config']['JCM_file'] = jcm_file
        # The JCM-on-4b-mixed-events weight lives only in add_pseudotagweights' apply_MvD branch
        # (event_weights.py); with apply_MvD_weight false no MvD friend is loaded
        # (processor_HH4b load_MvD). Without it the mixed events keep unit weight (~10x data).
        cfg['config']['apply_MvD'] = True
        cfg['config']['apply_MvD_weight'] = False
    else:
        cfg['config']['apply_JCM'] = False      # subsamples + pseudodata are already unit-weight
        cfg['config'].pop('JCM_file', None)
    if M6_RUNNER:
        cfg.setdefault('runner', {}).update(M6_RUNNER)
    if config['test']:
        cfg.setdefault('runner', {}).update({'condor': False, 'shared_dask': False})
    write_yaml(dst, cfg)

rule M6_config_mixed:
    input:
        hist_config = UPSTREAM_HIST_CONFIG,
        jcm = [] if MIX4B else MIXED_JCM
    output: f"{M6_OUT}analysis_config_mixedJCM.yml"
    run:
        # 4b mixing: unit-weight four-tag events, no JCM
        _m6_hist_config(input.hist_config, output[0], [MIXED_URL], None if MIX4B else input.jcm)

rule M6_config_psdata:
    input: UPSTREAM_HIST_CONFIG
    output: f"{M6_OUT}analysis_config_psdata.yml"
    run:
        _m6_hist_config(input[0], output[0], [PS_URL], None)

use rule analysis_processor from analysis as M6_hists_mixed with:
    input:
        runner_script = "runner.py",
        config_file = f"{M6_OUT}analysis_config_mixedJCM.yml",
        published = M2_DONE
    output: f"{M6_OUT}singlefiles/hist__{MIX_NAME}__{{year}}.coffea"
    log: f"{M6_OUT}logs/hists_mixed__{{year}}.log"
    wildcard_constraints:
        year = "|".join(YEARS)
    params:
        datasets = MIX_NAME,
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        extra_arguments = " ".join(filter(None, [TEST_FLAG, CONDOR, ERAS_ARG])),
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON

use rule analysis_processor from analysis as M6_hists_psdata with:
    input:
        runner_script = "runner.py",
        config_file = f"{M6_OUT}analysis_config_psdata.yml",
        psdata = M5_PUBLISHED
    output: f"{M6_OUT}singlefiles/hist__psdata__{{year}}.coffea"
    log: f"{M6_OUT}logs/hists_psdata__{{year}}.log"
    wildcard_constraints:
        year = "|".join(YEARS)
    params:
        datasets = PS_NAME,
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        extra_arguments = " ".join(filter(None, [TEST_FLAG, CONDOR, ERAS_ARG])),
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON

if M6_DATA_PASS:
    rule M6_config_data:
        input:
            hist_config = UPSTREAM_HIST_CONFIG,
            jcm = UPSTREAM_JCM
        output: f"{M6_OUT}analysis_config_data.yml"
        run:
            # the upstream data / ttbar MC (its own dataset_location), with the upstream JCM on the
            # three-tag data (no FvT): four-tag data, three-tag data x JCM and ttbar MC in one pass
            with open(input.hist_config) as f:
                cfg = yaml.safe_load(f) or {}
            tight = (cfg.get('config') or {}).get('fourTag_use_tight', False)
            if tight is not False:
                raise ValueError(f"upstream histogram config has fourTag_use_tight={tight!r}; need the non-tight selection")
            c = cfg.setdefault('config', {})
            c.update({'apply_JCM': True, 'JCM_file': input.jcm, 'apply_FvT': False,
                      'fill_histograms': M6_FILL, 'isr_fsr_jets': M6_ISR_FSR})
            if M6_SVB:
                enable_svb_on_the_fly(c, M6_SVB_MODEL, blind=M6_BLIND)
            if M6_RUNNER:
                cfg.setdefault('runner', {}).update(M6_RUNNER)
            if config['test']:
                cfg.setdefault('runner', {}).update({'condor': False, 'shared_dask': False})
            write_yaml(output[0], cfg)

    use rule analysis_processor from analysis as M6_hists_data with:
        input:
            runner_script = "runner.py",
            config_file = f"{M6_OUT}analysis_config_data.yml"
        output: f"{M6_OUT}singlefiles/hist__data__{{year}}.coffea"
        log: f"{M6_OUT}logs/hists_data__{{year}}.log"
        wildcard_constraints:
            year = "|".join(YEARS)
        params:
            datasets = " ".join(["data"] + TTBAR),
            years = lambda wildcards: wildcards.year,
            config = lambda wildcards, input: input.config_file,
            extra_arguments = " ".join(filter(None, [TEST_FLAG, CONDOR, ERAS_ARG])),
            run_container_wrapper = WRAPPER,
            python_bin = PYTHON

M6_DATA_HISTS = (expand(f"{M6_OUT}singlefiles/hist__data__{{year}}.coffea", year=YEARS)
                 if M6_DATA_PASS else [UPSTREAM_HISTS])

use rule merging_coffea_files from analysis as M6_merge with:
    input:
        files = M6_DATA_HISTS
                + expand(f"{M6_OUT}singlefiles/hist__{MIX_NAME}__{{year}}.coffea", year=YEARS)
                + expand(f"{M6_OUT}singlefiles/hist__psdata__{{year}}.coffea", year=YEARS),
        script = "src/tools/merge_coffea_files.py"
    output: M6_HISTALL
    log: f"{M6_OUT}logs/merge.log"
    params:
        run_performance = False,
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON,
        input_files = lambda wildcards, input: " ".join(input.files)

use rule check_cutflow from analysis as M6_cutflow with:
    input:
        coffea_file = M6_HISTALL
    output:
        validation_txt = f"{M6_OUT}cutflow_validation_dump.txt",
        cutflow_yml = f"{M6_OUT}cutflow_validation.yml"
    log: f"{M6_OUT}logs/cutflow.log"
    params:
        known_flag = '--known-cutflow "none"',
        error_threshold = lambda wildcards: config.get("error_threshold", "0.001"),
        cutflow_list = lambda wildcards: config.get("cutflow_list", "passJetMult,passPreSel,passDiJetMass,SR,SB"),
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON
    container: None

use rule cutflow_closure_table from analysis as M6_cutflow_page with:
    # the shared closure table (src/tools/cutflow_closure.py, as Phases B / C.4 / F and DeClustered
    # D.5): Multijet = mixeddata_all x mixed JCM as is (4b mixing: all seeds x 1/N), ttbar
    # pseudodata vs tt 4b MC
    input:
        cutflow_yml = f"{M6_OUT}cutflow_validation.yml",
        validation_txt = f"{M6_OUT}cutflow_validation_dump.txt"
    output:
        html = f"{M6_OUT}cutflow_validation.html",
        txt = f"{M6_OUT}cutflow_validation.txt"
    log: f"{M6_OUT}logs/cutflow_page.log"
    params:
        title = f"{config.get('label', 'mixeddata')}_validation",
        multijet = "sample4b",            # Multijet column = the four-tag sample --multijet-process
        ttbar = " ".join(TTBAR),
        extra_arguments = (f"--multijet-process {MIX_NAME} --pseudodata {PS_NAME}"
                           + (f" --multijet-scale {1.0 / N_SUB!r}" if MIX4B else "")),
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON

rule M6_plot_config:
    input: VAL.get('plot_template', "coffea4bees/plots/metadata/plotsMixedData_validation.yml")
    output: M6_PLOT_CONFIG
    run:
        with open(input[0]) as f:
            text = f.read()
        if MIX4B:
            # the multijet is the union of the N seeds: 1/N of it is one sample's worth
            plot_cfg = yaml.safe_load(text)
            mj = plot_cfg['stack']['MultiJet']
            mj.update({'process': MIX_NAME, 'scalefactor': 1.0 / N_SUB,
                       'label': f"Mixed 4b data (mean of {N_SUB} seeds)"})
            text = yaml.dump(plot_cfg, default_flow_style=False, sort_keys=False)
        if not VAL.get('plot_psdata', True):
            # validation.plot_psdata: false -- four-tag data vs the synthetic model only (the ttbar
            # pseudodata check stays in the cutflow page)
            plot_cfg = yaml.safe_load(text)
            plot_cfg.get('hists', {}).pop('psdata', None)
            (plot_cfg.get('ratios') or {}).pop('psdataToTTbar', None)
            text = yaml.dump(plot_cfg, default_flow_style=False, sort_keys=False)
        if M6_DATA_PASS or M6_SVB:
            plot_cfg = yaml.safe_load(text)
            if M6_DATA_PASS:
                # the start of the nominal model, to show how much closer the synthetic data are
                plot_cfg['hists']['data3bJCM'] = {'process': 'data', 'tag': 'threeTag',
                                                  'label': 'Three-tag data $\\times$ JCM',
                                                  'edgecolor': '#7f7f7f', 'fillcolor': '#7f7f7f',
                                                  'histtype': 'step'}
                plot_cfg['ratios']['data3bJCMToBkg'] = {'numerator': {'type': 'hists', 'key': 'data3bJCM'},
                                                        'denominator': {'type': 'stack'},
                                                        'color': '#7f7f7f', 'marker': 's'}
            if M6_SVB:
                plot_cfg.setdefault('summary', []).append('SvB_MA.ps')
            text = yaml.dump(plot_cfg, default_flow_style=False, sort_keys=False)
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        with open(output[0], "w") as f:
            f.write(text)

use rule make_plots from analysis as M6_plots with:
    input:
        coffea_file = M6_HISTALL,
        metadata_file = M6_PLOT_CONFIG,
        plot_script = "coffea4bees/plots/makePlots.py"
    output: f"{M6_OUT}plots/plots_done.txt"
    params:
        output_dir = f"{M6_OUT}plots/",
        metadata = M6_PLOT_CONFIG,
        extra_arguments = " ".join(filter(None, [
            f"-s xW -f png --year {PLOT_YEAR}",
            default_test_plot_flags(config.get("test", False)),
        ])),
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON
    log: f"{M6_OUT}logs/plots.log"

if MIX4B:
    rule M6_study:
        input:
            registries = M2_SEED_REGISTRIES,
            published = M2_PUBLISHED
        output:
            matrix = f"{M6_OUT}study/seed_overlap_matrix.png",
            summary = f"{M6_OUT}study/summary.yml",
            index = f"{M6_OUT}study/index.html"
        log: f"{M6_OUT}logs/study.log"
        params:
            years = " ".join(VAL.get('seed_study_years') or YEARS)
        shell:
            """
            set -eo pipefail
            {EOS_PROXY}
            {WRAPPER} {PYTHON} coffea4bees/workflows/scripts/mixeddata_validation_report.py seeds \
                {input.registries} --outdir {M6_OUT}study --years {params.years} 2>&1 | tee {log}
            """

# SvB Poisson bootstrap of the N closure samples' average (as DeClustered D5_svb_*), on an external
# multi-sample dataset (inputs.subsamples: this roast makes no subsamples; e.g. an older mixeddata
# roast's M.4 mixeddata_4b), target all_M6_svb only: the analysis SvB on the fly on every sample
# (<SUB_PREFIX>_v<k>, unit weight), the four-tag SR events' (run, lumi, event, SvB_MA.ps) + the two
# library hemispheres each was mixed from dumped; then one Poisson(1) weight per source hemisphere,
# (w1-1)(w2-1)+1 per mixed event (John's 2025 recipe), and the toy-to-toy variance of the N-sample
# mean SvB histogram -> N_eff (workflows/scripts/svb_bootstrap.py --weights hemi). The ttbar
# pseudodata in each sample (run == 1) is left out.
MIX_SVB_BOOT = bool(SUB_EXTERNAL) and str(INPUTS.get('SvB_model') or "").startswith("root://")
M6_SVB_OUT = f"{M6_OUT}svb_bootstrap/"
if MIX_SVB_BOOT:
    rule M6_svb_config:
        input: UPSTREAM_HIST_CONFIG
        output: f"{M6_SVB_OUT}analysis_config_svb_dump.yml"
        run:
            _m7_hist_config(input[0], output[0], [str(SUB_EXTERNAL)], None)   # SvB on the fly, unblinded, unit weight
            with open(output[0]) as f:
                cfg = yaml.safe_load(f)
            cfg['config'].update({'dump_SvB_in_SR': True, 'dump_hemi_sources': True, 'fill_histograms': False})
            write_yaml(output[0], cfg)

    use rule analysis_processor from analysis as M6_svb_dump with:
        input:
            runner_script = "runner.py",
            config_file = f"{M6_SVB_OUT}analysis_config_svb_dump.yml"
        output: f"{M6_SVB_OUT}dumps/svb_dump__{{year}}.coffea"
        log: f"{M6_SVB_OUT}logs/dump__{{year}}.log"
        wildcard_constraints:
            year = "|".join(YEARS)
        params:
            datasets = SUB_NAME,
            years = lambda wildcards: wildcards.year,
            config = lambda wildcards, input: input.config_file,
            extra_arguments = " ".join(filter(None, [TEST_FLAG, CONDOR, ERAS_ARG])),
            run_container_wrapper = WRAPPER,
            python_bin = PYTHON

    rule M6_svb_bootstrap:
        input: expand(f"{M6_SVB_OUT}dumps/svb_dump__{{year}}.coffea", year=YEARS)
        output:
            index = f"{M6_SVB_OUT}index.html",
            summary = f"{M6_SVB_OUT}summary.yml"
        log: f"{M6_SVB_OUT}logs/bootstrap.log"
        params:
            toys = int(VAL.get('svb_bootstrap_toys', 30)),
            # one token: run_container re-quotes the arguments
            title = f"{config.get('label', 'mixeddata')}_SvB_MA_ps_SR_fourTag_{N_SUB}samples"
        shell:
            """
            set -o pipefail
            {WRAPPER} {PYTHON} coffea4bees/workflows/scripts/svb_bootstrap.py {input} \\
                --outdir {M6_SVB_OUT} --prefix {SUB_PREFIX} --weights hemi --toys {params.toys} \\
                --title {params.title} 2>&1 | tee {log}
            """

    rule all_M6_svb:
        input: f"{M6_SVB_OUT}index.html"

    localrules: M6_svb_config, M6_svb_bootstrap, all_M6_svb

# validation.hemi_study: reuse of library hemispheres and hemisphere pairs in the mixed picoAODs
# (mixeddata_validation_report.py hemis): the full mixed sample, or each 4b-mixing seed and across
# seeds. Within / across the closure subsamples: bkg_syst A_2 (subsamples.hemi_study).
M6_HEMI_STUDY = bool(VAL.get('hemi_study', False))
if MIX_EXTERNAL and (M6_HEMI_STUDY or VAL.get('matching_study') or MIX4B):
    raise ValueError("inputs.mixeddata (validation-only): the seed / hemisphere / matching studies need this roast's own M.2")
if M6_HEMI_STUDY:
    rule M6_hemi_study:
        input:
            registries = M2_SEED_REGISTRIES if MIX4B else [M2_REGISTRY],
            published = M2_PUBLISHED
        output:
            summary = f"{M6_OUT}hemis/hemi_summary.yml",
            index = f"{M6_OUT}hemis/hemi_index.html"
        log: f"{M6_OUT}logs/hemi_study.log"
        params:
            labels = " ".join([f"seed_v{s}" for s in SUBSAMPLES] if MIX4B else [MIX_NAME]),
            years = " ".join(VAL.get('seed_study_years') or YEARS)
        shell:
            """
            set -eo pipefail
            {EOS_PROXY}
            {WRAPPER} {PYTHON} coffea4bees/workflows/scripts/mixeddata_validation_report.py hemis \
                {input.registries} --outdir $(dirname {output.summary}) --labels {params.labels} \
                --years {params.years} 2>&1 | tee {log}
            """
    localrules: M6_hemi_study

# validation.matching_study: match distance and the p_z boost (delta_rapidity) of this roast's
# hemispheres, overlaid with validation.matching_reference ({label: registry path or root:// URL},
# e.g. a roast without the boost). 4b mixing: seed v0.
M6_MATCHING = bool(VAL.get('matching_study', False))
M6_MATCH_REFS = dict(VAL.get('matching_reference') or {})
if M6_MATCHING:
    rule M6_matching_study:
        input:
            registry = M2_SEED_REGISTRIES[0] if MIX4B else M2_REGISTRY,
            published = M2_PUBLISHED
        output:
            summary = f"{M6_OUT}matching/matching_summary.yml",
            index = f"{M6_OUT}matching/matching_index.html"
        log: f"{M6_OUT}logs/matching_study.log"
        params:
            this = config.get('label', MIX_NAME),
            refs = " ".join(f"{k}={v}" for k, v in M6_MATCH_REFS.items()),
            years = " ".join(VAL.get('seed_study_years') or YEARS)
        shell:
            """
            set -eo pipefail
            {EOS_PROXY}
            outdir=$(dirname {output.summary}); mkdir -p $outdir/refs
            regs="{input.registry}"; labels="{params.this}"
            for kv in {params.refs}; do
                lab="${{kv%%=*}}"; src="${{kv#*=}}"; dst="$outdir/refs/$lab.yml"
                if [[ "$src" == root://* ]]; then xrdcp -f "$src" "$dst"; else cp -f "$src" "$dst"; fi
                regs="$regs $dst"; labels="$labels $lab"
            done
            {WRAPPER} {PYTHON} coffea4bees/workflows/scripts/mixeddata_validation_report.py matching \
                $regs --outdir $outdir --labels $labels --years {params.years} 2>&1 | tee {log}
            """
    localrules: M6_matching_study

rule all_M6:
    input:
        f"{M6_OUT}plots/plots_done.txt",
        f"{M6_OUT}cutflow_validation.html",
        [f"{M6_OUT}study/index.html"] if MIX4B else [],
        [f"{M6_OUT}hemis/hemi_index.html"] if M6_HEMI_STUDY else [],
        [f"{M6_OUT}matching/matching_index.html"] if M6_MATCHING else []

localrules: M6_config_mixed, M6_config_psdata, M6_merge, M6_cutflow, M6_cutflow_page,
            M6_plot_config, M6_plots, all_M6
if M6_DATA_PASS:
    localrules: M6_config_data
if MIX4B:
    localrules: M6_study
