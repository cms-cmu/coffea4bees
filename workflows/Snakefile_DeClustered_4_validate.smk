# coffea4bees/workflows/Snakefile_DeClustered_4_validate.smk
# D.4: validate the synthetic data against the real 4b data it was made from.
# (formerly scripts/synthetic-dataset-analyze-Run3-all.sh + the analyze-cutflow check)
#
#   D4_hist_config                    the upstream B.1 noJCM runner config, pointed at the multijet
#                                     dataset (this roast's EOS handoff, as a consumer would read it)
#                                     and the ttbar pseudodata (inputs.ttbar_psdata, or made here)
#   D4_hists (per year, condor)       processor_HH4b over every seed of the multijet dataset + the
#                                     pseudodata (kept apart: runner names every synthetic_data*
#                                     sample syn_v<seed>, so the combined dataset would hide which
#                                     events are which)
#   D4_merge_hists                    + the upstream data / ttbar histAll_NoJCM
#                                     -> histAll_declustered.coffea: data 4b (data), syn(_noTT)_v<s>
#                                        (declustered), ttbar_PSData, ttbar MC; one selection/binning
#   D4_cutflow                        cutflow dump (first roast: the reference to bless as
#                                     validation.known_counts)

#   validation.data_pass (implied by validation.svb)
#                                     data + ttbar MC reprocessed here instead of the upstream
#                                     histAll_NoJCM (whose noJCM pass fills only the jet
#                                     multiplicities since 8ebbf698); with inputs.JCM the three-tag
#                                     data get the upstream JCM, for a three-tag x JCM overlay (D.5)
#   validation.isr_fsr_jets           additional jets split into ISR-like / FSR-like (all passes)
#   validation.svb                    SvB on the fly (inputs.SvB_model) in every pass; four-tag data
#                                     blinded in the SR (SvB > 0.8) unless validation.blind: false

D4_OUT = f"{out}D4/"
D4_HIST_CONFIG = f"{D4_OUT}analysis_config_declustered.yml"
D4_UPSTREAM_HISTS = f"{D4_OUT}upstream_hists_filtered.coffea"
D4_HISTALL = f"{D4_OUT}histAll_declustered.coffea"
# Histogram categories: set explicitly (the upstream noJCM config carries fill_histograms: 'jcm')
D4_SVB = bool(VAL.get('svb', False))
D4_DATA_PASS = bool(VAL.get('data_pass', D4_SVB))
D4_FILL = VAL.get('fill_histograms', 'kinematics' + ('+SvB' if D4_SVB else ''))
D4_BLIND = VAL.get('blind', True)
D4_ISR_FSR = bool(VAL.get('isr_fsr_jets', False))   # othJets_ISR / othJets_FSR plots (helpers/isr_fsr_jets.py)
D4_SVB_MODEL = INPUTS.get('SvB_model')
# validation.runner: runner overrides for the synthetic and data passes; with svb on, 20k-event chunks by
# default (the SvB evaluated on the fly ran 8 GB workers out of memory at the default chunk size)
D4_RUNNER = dict(VAL.get('runner') or ({'chunksize': 20000} if D4_SVB else {}))
D4_JCM_URL = INPUTS.get('JCM')                 # optional: three-tag data x JCM in the data pass
D4_JCM = f"{INPUT_DIR}{os.path.basename(str(D4_JCM_URL))}" if D4_JCM_URL else None
if D4_SVB and not D4_SVB_MODEL:
    raise ValueError("validation.svb: true needs inputs.SvB_model")
if D4_DATA_PASS and D4_SVB:
    require_blind(YEARS, D4_BLIND, "D.4 data pass (validation.blind)")

rule D4_hist_config:
    input: UPSTREAM_HIST_CONFIG
    output: D4_HIST_CONFIG
    run:
        with open(input[0]) as f:
            cfg = yaml.safe_load(f) or {}
        tight = (cfg.get('config') or {}).get('fourTag_use_tight', False)
        if tight is not FOURTAG_USE_TIGHT:
            raise ValueError(f"upstream roast histogrammed with fourTag_use_tight={tight!r} "
                             f"({INPUTS['jcm_hists']}); this roast has fourTag_use_tight={FOURTAG_USE_TIGHT!r}")
        cfg['dataset_location'] = [MJ_VALID_URL] + ([PS_URL] if SUBTRACT_TT else [])
        cfg.get('runner', {}).pop('dataset_location', None)
        cfg.setdefault('config', {})['fill_histograms'] = D4_FILL
        cfg['config']['isr_fsr_jets'] = D4_ISR_FSR
        if D4_SVB:
            enable_svb_on_the_fly(cfg['config'], D4_SVB_MODEL, blind=False)   # synthetic samples
        if D4_RUNNER:
            cfg.setdefault('runner', {}).update(D4_RUNNER)
        if config['test']:
            cfg.setdefault('runner', {}).update({'condor': False, 'shared_dask': False})
        write_yaml(output[0], cap_workers(cfg))

rule D4_filter_upstream_hists:
    """Restrict upstream histAll_NoJCM.coffea to YEARS (e.g. 22+23 or 2024 from a full-Run3 roast)."""
    input: UPSTREAM_HISTS
    output: D4_UPSTREAM_HISTS
    log: f"{D4_OUT}logs/filter_upstream_hists.log"
    params:
        years = ",".join(YEARS)
    shell:
        """
        set -eo pipefail
        {WRAPPER} {PYTHON} coffea4bees/workflows/scripts/filter_coffea_years.py \
            {input} {output} --years {params.years} 2>&1 | tee {log}
        """

if D4_DATA_PASS:
    if D4_JCM:
        rule D4_fetch_jcm:
            output: D4_JCM
            log: f"{INPUT_DIR}fetch_jcm.log"
            params:
                url = D4_JCM_URL
            shell:
                """
                set -eo pipefail
                {EOS_PROXY}
                xrdcp -f "{params.url}" {output} 2>&1 | tee {log}
                """

    rule D4_data_config:
        input:
            hist_config = UPSTREAM_HIST_CONFIG,
            jcm = [D4_JCM] if D4_JCM else []
        output: f"{D4_OUT}analysis_config_data.yml"
        run:
            # the upstream data / ttbar MC (its own dataset_location), JCM on the three-tag data if
            # inputs.JCM is given (no FvT)
            with open(input.hist_config) as f:
                cfg = yaml.safe_load(f) or {}
            tight = (cfg.get('config') or {}).get('fourTag_use_tight', False)
            if tight is not FOURTAG_USE_TIGHT:
                raise ValueError(f"upstream roast histogrammed with fourTag_use_tight={tight!r}; "
                                 f"this roast has fourTag_use_tight={FOURTAG_USE_TIGHT!r}")
            c = cfg.setdefault('config', {})
            c.update({'apply_FvT': False, 'fill_histograms': D4_FILL, 'isr_fsr_jets': D4_ISR_FSR})
            if D4_JCM:
                c.update({'apply_JCM': True, 'JCM_file': input.jcm[0]})
            if D4_SVB:
                enable_svb_on_the_fly(c, D4_SVB_MODEL, blind=D4_BLIND)
            if D4_RUNNER:
                cfg.setdefault('runner', {}).update(D4_RUNNER)
            if config['test']:
                cfg.setdefault('runner', {}).update({'condor': False, 'shared_dask': False})
            write_yaml(output[0], cap_workers(cfg))

    use rule analysis_processor from analysis as D4_hists_data with:
        input:
            runner_script = "runner.py",
            config_file = f"{D4_OUT}analysis_config_data.yml"
        output: f"{D4_OUT}singlefiles/hist__data__{{year}}.coffea"
        log: f"{D4_OUT}logs/hists_data__{{year}}.log"
        wildcard_constraints:
            year = "|".join(YEARS)
        params:
            datasets = " ".join(["data"] + TTBAR),
            years = lambda wildcards: wildcards.year,
            config = lambda wildcards, input: input.config_file,
            extra_arguments = " ".join(filter(None, [TEST_FLAG, CONDOR, ERAS_ARG])),
            run_container_wrapper = WRAPPER,
            python_bin = PYTHON

D4_DATA_HISTS = (expand(f"{D4_OUT}singlefiles/hist__data__{{year}}.coffea", year=YEARS)
                 if D4_DATA_PASS else [D4_UPSTREAM_HISTS])

use rule analysis_processor from analysis as D4_hists with:
    input:
        runner_script = "runner.py",
        config_file = D4_HIST_CONFIG,
        published = D3_DONE,
        psdata_published = PS_PUBLISHED     # ttbar pseudodata made in this roast (read from EOS)
    output: f"{D4_OUT}singlefiles/hist__{MJ_NAME}__{{year}}.coffea"
    log: f"{D4_OUT}logs/hists__{{year}}.log"
    wildcard_constraints:
        year = "|".join(YEARS)
    params:
        datasets = " ".join([MJ_NAME] + ([PS_NAME] if SUBTRACT_TT else [])),
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        extra_arguments = " ".join(filter(None, [TEST_FLAG, CONDOR, ERAS_ARG])),
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON

use rule merging_coffea_files from analysis as D4_merge_hists with:
    input:
        files = D4_DATA_HISTS + expand(f"{D4_OUT}singlefiles/hist__{MJ_NAME}__{{year}}.coffea", year=YEARS),
        script = "src/tools/merge_coffea_files.py"
    output: D4_HISTALL
    log: f"{D4_OUT}logs/merge_hists.log"
    params:
        run_performance = False,
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON,
        input_files = lambda wildcards, input: " ".join(input.files)

use rule check_cutflow from analysis as D4_cutflow with:
    input:
        coffea_file = D4_HISTALL
    output:
        validation_txt = f"{D4_OUT}cutflow_validation_declustered.txt",
        cutflow_yml = f"{D4_OUT}cutflow_declustered.yml"
    log: f"{D4_OUT}logs/cutflow_declustered.log"
    params:
        known_flag = lambda wildcards: (f'--known-cutflow "{VAL["known_counts"]}"'
                                        if VAL.get('known_counts') and os.path.exists(VAL['known_counts'])
                                        else '--known-cutflow "none"'),
        error_threshold = lambda wildcards: VAL.get("error_threshold", config.get("error_threshold", "0.001")),
        cutflow_list = lambda wildcards: config.get("cutflow_list", "passJetMult,passPreSel,passDiJetMass,SR,SB"),
        run_container_wrapper = WRAPPER,
        python_bin = PYTHON
    container: None

rule all_D4:
    input:
        D4_HISTALL,
        f"{D4_OUT}cutflow_validation_declustered.txt"

localrules: D4_hist_config, D4_merge_hists, D4_cutflow, all_D4
if D4_DATA_PASS:
    localrules: D4_data_config
