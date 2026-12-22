# ==============================================================================
# coffea4bees/workflows/Snakefile_bkg_syst_B_1_computeJCM.smk
#
# Stage B_1: Dedicated Jet Combinatoric Model (JCM) Calibration per Subsample
# ==============================================================================
#
# OVERVIEW & OBJECTIVE:
# Derives 16 dedicated Jet Combinatoric Model (JCM) transfer functions (v0..v15)
# for the ttH(bb) background systematics evaluation.
#
# In the multijet background estimation framework, 3-tag events are reweighted
# into the 4-tag signal region using combinatoric pseudo-tagging probabilities.
# Because each of the 16 pseudo-experiments (mixed data subsamples v0..v14 and
# the nominal dataset) represents an independent statistical realization, a
# dedicated JCM must be fitted for each individual subsample to avoid cross-sample
# leakage and preserve true statistical independence during FvT training.
#
# MATHEMATICAL FORMULATION:
# The JCM parameterizes the probability of promoting untagged jets to b-tags:
#   P(pseudo-tag | n_untagged) = pseudoTagProb * [1 + pairEnhancement * (decay_factor)]
# The transfer function is fitted in the Sideband (SB) region to match:
#   Target: [Data (4b) - ttbar MC (4b)]
#   Model:  Mixed Data (3b / unweighted 4b) * JCM(n_untagged, event_number)
#
# WORKFLOW EXECUTION PIPELINE:
#   1. Input Preparation:
#      - Reads baseline data & stitched ttbar MC histograms: inputs.jcm_hists (as A_1)
#      - Reads unweighted mixed data histograms for subsample v{m}:
#        output/ttHbb_bkg_syst/bkg_syst_A_3_process_subsamples/histAll_ttHbb_mixeddata_v{m}.coffea
#   2. JCM Parameter Fit (`make_jcm_weights.py`):
#      - Executes `make_jcm_weights.py` per subsample with `--data4bName mix_v{m}`
#        in the Sideband (SB) region, floating the background scale.
#      - Derives:
#        * pseudoTagProb (baseline pseudo-tag probability)
#        * pairEnhancement & pairEnhancementDecay (correlation parameters)
#        * tt4bSF (scale factor for ttbar 4b contribution)
#   3. Model Export:
#      - Writes YAML and TXT parameter tables:
#        `jetCombinatoricModel_SB_mix_v{m}.yml`
#      - Generates validation tables (`JCM_validation_SB_mix_v{m}.txt`) and
#        yield projection reports (`JCM_expected_yields_SB_mix_v{m}.txt`).
#   4. Single-Subsample Verification & Closure:
#      - Runs `processor_ttHbb.py` on subsample v0 using its dedicated JCM.
#      - Executes `makePlots.py` to produce data-vs-model closure distributions
#        in the SR and SB regions (`plots_subsample_v0_closure/`).
#
# INPUTS:
#   - Baseline Data/MC Coffea: inputs.jcm_hists, fetched to output/ttHbb_bkg_syst/inputs/
#   - Subsample Coffea: output/ttHbb_bkg_syst/bkg_syst_A_3_process_subsamples/histAll_ttHbb_mixeddata_v{m}.coffea
#   - Fit Configuration: coffea4bees/analysis/jcm_tools/metadata/ttHbb_subsample_jcm_config.yml
#   - Plotting Metadata: coffea4bees/plots/metadata/plots_JCM_ttHbb.yml
#
# OUTPUTS:
#   - Dedicated JCM YAMLs: output/ttHbb_bkg_syst/bkg_syst_B_1_computeJCM/jetCombinatoricModel_SB_mix_v{m}.yml
#   - Diagnostic Plots: output/ttHbb_bkg_syst/bkg_syst_B_1_computeJCM/plots_v{m}/selJets_noJCM_n.png
#   - Validation Closure: output/ttHbb_bkg_syst/bkg_syst_B_1_computeJCM/test_v0_closure/plots_subsample_v0_closure/
#
# EXECUTION ENVIRONMENT:
#   - Cluster: cmslpc (CPU only, using `./run_container`)
#   - Batch Scheduler: HTCondor / Dask (--cores 4)
# ==============================================================================

import os
import yaml

if not workflow.configfiles:
    configfile: "coffea4bees/workflows/config/ttHbb_bkg_syst_Run2.yml"

include: "helpers/bkg_syst_common.smk"
if "_SNAKEFILE_BKG_SYST_A_3_INCLUDED" not in globals():   # standalone: A_3 provides the histograms
    include: "Snakefile_bkg_syst_A_3_process_subsamples.smk"

# ── Stage B_1 Static Configs & Resolution ─────────────────────────────────────
phaseB_1 = config.get('phaseB_1', {})
jcm_section = phaseB_1.get('jcm', {})
val_section = phaseB_1.get('validation', {})

fit_cfg_path = jcm_section.get('config', "coffea4bees/analysis/jcm_tools/metadata/ttHbb_subsample_jcm_config.yml")
jcm_plot_cfg_path = jcm_section.get('plot_config', "coffea4bees/plots/metadata/plots_JCM_ttHbb.yml")
jcm_region = jcm_section.get('region', "SB")
jcm_year = jcm_section.get('year', "RunII")

val_subsample = val_section.get('subsample', 0)
val_proc_cfg = val_section.get('processor_config', "coffea4bees/workflows/config/analysis_config_bkg_syst_test_subsample.yml")
val_plot_cfg = val_section.get('plot_config', "coffea4bees/plots/metadata/plots_subsample_v0_closure_ttHbb.yml")

# The analysis data + ttbar noJCM histograms: by default the same inputs.jcm_hists A_1 fits the
# mixed-data JCM against (fetched by A1_fetch)
jcm_input_coffea = jcm_section.get('data_coffea') or JCM_HISTS
# ... or other histograms, e.g. when A_1's mixed-data JCM needs the non-tight selection (the mixed data
# is built non-tight) while the per-subsample JCMs follow the analysis' tight four-tag definition: a
# remote `phaseB_1.jcm.data_coffea` is fetched next to the other inputs.
_b1_data_url = str(jcm_input_coffea) if "://" in str(jcm_input_coffea) else ""
if _b1_data_url:
    jcm_input_coffea = f"{OWN_INPUT_DIR}b1_{os.path.basename(_b1_data_url)}"

    rule B1_fetch_data_coffea:
        output: jcm_input_coffea
        params: src = _b1_data_url
        shell:
            """
            set -eo pipefail
            {EOS_PROXY}
            mkdir -p $(dirname {output})
            xrdcp -f '{params.src}' '{output}'
            """

per_year_jcm = bool(config.get('per_year_jcm', phaseB_1.get('per_year_jcm', False)))

wildcard_constraints:
    m = r"\d+",
    year = r"[A-Za-z0-9_]+",

localrules: all_bkg_syst_B_1, prepare_data_noJCM_b1, make_subsample_jcm_b1, make_subsample_jcm_b1_per_year, make_subsample_jcm_gallery_b1, stage_test_subsample_config, test_plots_subsample_closure, test_v0_jcm_closure, all_test_subsample_closure, bkg_syst_AB_handoff

if per_year_jcm:
    B1_JCM_PLOTS = (
        expand(f"{out_b1}plots_v{{m}}_{{year}}/selJets_noJCM_n.png", m=range(N_SUBSAMPLES), year=YEARS)
        + expand(f"{out_b1}plots_v{{m}}_{{year}}/tagJets_noJCM_n.png", m=range(N_SUBSAMPLES), year=YEARS)
    )
    rule all_bkg_syst_B_1:
        input:
            expand(f"{out_b1}jetCombinatoricModel_SB_mix_v{{m}}_{{year}}.yml", m=range(N_SUBSAMPLES), year=YEARS),
            B1_JCM_PLOTS,
            f"{out_b1}index.html",
            f"{out_b1}test_v{val_subsample}_closure/plots/plots_done.txt"
else:
    B1_JCM_PLOTS = (
        expand(f"{out_b1}plots_v{{m}}/selJets_noJCM_n.png", m=range(N_SUBSAMPLES))
        + expand(f"{out_b1}plots_v{{m}}/tagJets_noJCM_n.png", m=range(N_SUBSAMPLES))
    )
    rule all_bkg_syst_B_1:
        input:
            expand(f"{out_b1}jetCombinatoricModel_SB_mix_v{{m}}.yml", m=range(N_SUBSAMPLES)),
            B1_JCM_PLOTS,
            f"{out_b1}index.html",
            f"{out_b1}test_v{val_subsample}_closure/plots/plots_done.txt"

rule make_subsample_jcm_gallery_b1:
    input:
        B1_JCM_PLOTS
    output:
        f"{out_b1}index.html"
    log:
        f"{out_b1}logs/make_jcm_gallery.log"
    params:
        jcm_dir = out_b1,
        title = "Stage_B_1_Subsample_JCM_Fit_Plots",
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = python_bin,
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {log})
        if [ -f src/plotting/make_gallery.py ] && grep -q "include-prefix" src/plotting/make_gallery.py; then
            echo "Making subsample JCM fit gallery" 2>&1 | tee {log}
            {params.container_wrapper} {params.python_bin} src/plotting/make_gallery.py \
                {params.jcm_dir} --include-prefix plots_v --title {params.title} 2>&1 | tee -a {log}
        else
            echo "src/plotting/make_gallery.py (--include-prefix) not found in this barista checkout; skipping subsample JCM gallery" 2>&1 | tee {log}
            echo "<p>Subsample JCM fit gallery not available</p>" > {output}
        fi
        """

rule prepare_data_noJCM_b1:
    input:
        jcm_input_coffea
    output:
        f"{out_b1}histAll_NoJCM_data.coffea"
    shell:
        """
        mkdir -p $(dirname {output})
        if [ "{input}" != "{output}" ]; then
            ln -sf $(realpath --relative-to=$(dirname {output}) {input}) {output}
        fi
        """

def get_subsample_jcm_inputs_b1(wildcards):
    subsample_coffea = f"{out_a3}histAll_{channel}_mixeddata_v{wildcards.m}.coffea"
    data_coffea = (
        config.get('dummy_jcm_file', "coffea4bees/metadata/weights/JCM/jetCombinatoricModel_SB_dummy.yml")
        if config.get('test', False)
        else f"{out_b1}histAll_NoJCM_data.coffea"
    )
    return {
        "data_coffea": data_coffea,
        "subsample_coffea": subsample_coffea,
        "fit_cfg": fit_cfg_path,
        "plot_cfg": jcm_plot_cfg_path,
    }

rule make_subsample_jcm_b1:
    input:
        unpack(get_subsample_jcm_inputs_b1)
    output:
        jcm_yaml = f"{out_b1}jetCombinatoricModel_SB_mix_v{{m}}.yml",
        seljets_plot = f"{out_b1}plots_v{{m}}/selJets_noJCM_n.png",
        tagjets_plot = f"{out_b1}plots_v{{m}}/tagJets_noJCM_n.png",
    log:
        f"{out_b1}logs/make_jcm_v{{m}}.log"
    params:
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = python_bin,
        test_mode = config.get('test', False),
        dummy_jcm = config.get('dummy_jcm_file', "coffea4bees/metadata/weights/JCM/jetCombinatoricModel_SB_dummy.yml"),
        region = jcm_region,
        year = jcm_year,
        sample_prefix = SUB_PREFIX,        # process name of subsample m: mix_v<m> / mix_<tag>_v<m>
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.jcm_yaml})/plots_v{wildcards.m} $(dirname {log})
        if [ "{params.test_mode}" = "True" ] || [ "{params.test_mode}" = "true" ]; then
            echo "Test mode: deploying dummy JCM {params.dummy_jcm} -> {output.jcm_yaml}" > {log}
            cp {params.dummy_jcm} {output.jcm_yaml}
            touch {output.seljets_plot} {output.tagjets_plot}
        else
            {params.container_wrapper} {params.python_bin} coffea4bees/analysis/jcm_tools/make_jcm_weights.py \
                -i {input.data_coffea} {input.subsample_coffea} \
                --jcm_config {input.fit_cfg} \
                -m {input.plot_cfg} \
                --combine_input_files \
                -w mix_v{wildcards.m} \
                --data4bName {params.sample_prefix}_v{wildcards.m} \
                -r {params.region} \
                -o $(dirname {output.jcm_yaml})/plots_v{wildcards.m}/ \
                --year {params.year} 2>&1 | tee {log}
            cp $(dirname {output.jcm_yaml})/plots_v{wildcards.m}/jetCombinatoricModel_{params.region}_mix_v{wildcards.m}.yml {output.jcm_yaml}
        fi
        """

rule make_subsample_jcm_b1_per_year:
    input:
        unpack(get_subsample_jcm_inputs_b1)
    output:
        jcm_yaml = f"{out_b1}jetCombinatoricModel_SB_mix_v{{m}}_{{year}}.yml",
        seljets_plot = f"{out_b1}plots_v{{m}}_{{year}}/selJets_noJCM_n.png",
        tagjets_plot = f"{out_b1}plots_v{{m}}_{{year}}/tagJets_noJCM_n.png",
    log:
        f"{out_b1}logs/make_jcm_v{{m}}_{{year}}.log"
    params:
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = python_bin,
        test_mode = config.get('test', False),
        dummy_jcm = config.get('dummy_jcm_file', "coffea4bees/metadata/weights/JCM/jetCombinatoricModel_SB_dummy.yml"),
        region = jcm_region,
        sample_prefix = SUB_PREFIX,
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.jcm_yaml})/plots_v{wildcards.m}_{wildcards.year} $(dirname {log})
        if [ "{params.test_mode}" = "True" ] || [ "{params.test_mode}" = "true" ]; then
            echo "Test mode: deploying dummy JCM {params.dummy_jcm} -> {output.jcm_yaml}" > {log}
            cp {params.dummy_jcm} {output.jcm_yaml}
            touch {output.seljets_plot} {output.tagjets_plot}
        else
            {params.container_wrapper} {params.python_bin} coffea4bees/analysis/jcm_tools/make_jcm_weights.py \
                -i {input.data_coffea} {input.subsample_coffea} \
                --jcm_config {input.fit_cfg} \
                -m {input.plot_cfg} \
                --combine_input_files \
                -w mix_v{wildcards.m}_{wildcards.year} \
                --data4bName {params.sample_prefix}_v{wildcards.m} \
                -r {params.region} \
                -o $(dirname {output.jcm_yaml})/plots_v{wildcards.m}_{wildcards.year}/ \
                --year {wildcards.year} 2>&1 | tee {log}
            cp $(dirname {output.jcm_yaml})/plots_v{wildcards.m}_{wildcards.year}/jetCombinatoricModel_{params.region}_mix_v{wildcards.m}_{wildcards.year}.yml {output.jcm_yaml}
        fi
        """

# ── Verification: Processor Test on a Single Subsample with Calibrated JCM ────
def get_val_jcm_inputs(wildcards):
    if per_year_jcm:
        return [f"{out_b1}jetCombinatoricModel_SB_mix_v{wildcards.m}_{y}.yml" for y in YEARS]
    return f"{out_b1}jetCombinatoricModel_SB_mix_v{wildcards.m}.yml"

rule stage_test_subsample_config:
    input:
        jcm = get_val_jcm_inputs,
        proc_cfg = val_proc_cfg,
        script = "coffea4bees/analysis/jcm_tools/stage_subsample_jcm_config.py",
    output:
        cfg = f"{out_b1}test_v{{m}}_closure/analysis_config_test.yml",
    log:
        f"{out_b1}test_v{{m}}_closure/logs/stage_test_subsample_config.log"
    params:
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = python_bin,
        years_opt = f"--years {' '.join(YEARS)}" if per_year_jcm else "",
        pairing_opt = (f"--pairing {config['analysis_config']['config']['pairing']}"
                       if ((config.get('analysis_config') or {}).get('config') or {}).get('pairing') else ""),
        four_tag_tight_opt = (
            lambda wildcards: (
                f"--fourTag-use-tight {'true' if _ft else 'false'}"
                if (_ft := (
                    (val_section.get('config') or {}).get('fourTag_use_tight')
                    if (val_section.get('config') or {}).get('fourTag_use_tight') is not None
                    else (
                        ((config.get('analysis_config') or {}).get('config') or {}).get('fourTag_use_tight')
                        if ((config.get('analysis_config') or {}).get('config') or {}).get('fourTag_use_tight') is not None
                        else config.get('fourTag_use_tight')
                    )
                )) is not None else ""
            )
        ),
        lepton_veto_opt = (
            lambda wildcards: (
                f"--apply-lepton-veto {'true' if _lv else 'false'}"
                if (_lv := (
                    (val_section.get('config') or {}).get('apply_lepton_veto')
                    if (val_section.get('config') or {}).get('apply_lepton_veto') is not None
                    else (
                        ((config.get('analysis_config') or {}).get('config') or {}).get('apply_lepton_veto')
                        if ((config.get('analysis_config') or {}).get('config') or {}).get('apply_lepton_veto') is not None
                        else config.get('apply_lepton_veto')
                    )
                )) is not None else ""
            )
        ),
        local_opt = "--local" if config.get("test", False) else "",
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.cfg}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} {input.script} \
            --base-config {input.proc_cfg} \
            --jcm-files {input.jcm} \
            --output {output.cfg} \
            {params.years_opt} {params.pairing_opt} {params.four_tag_tight_opt} {params.lepton_veto_opt} {params.local_opt} 2>&1 | tee {log}
        """

rule test_processor_subsample_with_jcm:
    input:
        cfg = f"{out_b1}test_v{{m}}_closure/analysis_config_test.yml",
        ds_file = MULTISAMPLE_DATASET,
    output:
        coffea = f"{out_b1}test_v{{m}}_closure/histAll_{channel}_mixeddata_v{{m}}_with_JCM.coffea",
    log:
        f"{out_b1}test_v{{m}}_closure/logs/test_processor_v{{m}}.log"
    params:
        processor = config.get('analysis_processor') or (config.get('analysis_config', {}) or {}).get('processor') or f"coffea4bees/analysis/processors/processor_{channel}.py",
        dataset = f"{config['multisample_dataset_name']}:{{m}}",
        output_path = f"{out_b1}test_v{{m}}_closure/",
        years = " ".join(YEARS),
        container_wrapper = config['analysis_container_wrapper'],
        condor_flags = condor_flags,
        python_bin = python_bin,
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output.coffea}) $(dirname {log})
        {params.container_wrapper} {params.python_bin} runner.py {input.cfg} \
            --processor {params.processor} \
            --metadata {input.ds_file} \
            --datasets {params.dataset} \
            --years {params.years} \
            --output-path {params.output_path} \
            --output $(basename {output.coffea}) \
            {params.condor_flags} 2>&1 | tee {log}
        """

rule test_plots_subsample_closure:
    input:
        data_coffea = f"{out_b1}histAll_NoJCM_data.coffea",
        subsample_coffea = f"{out_b1}test_v{{m}}_closure/histAll_{channel}_mixeddata_v{{m}}_with_JCM.coffea",
        plot_cfg = val_plot_cfg,
    output:
        done = f"{out_b1}test_v{{m}}_closure/plots/plots_done.txt",
    log:
        f"{out_b1}test_v{{m}}_closure/logs/make_plots_closure.log"
    params:
        output_dir = f"{out_b1}test_v{{m}}_closure/plots/",
        extra_arguments = lambda wildcards: " ".join(filter(None, [
            "-s xW",
            "-f png" if config.get("test", False) else "",
            "--year " + (YEARS[0] if len(YEARS) == 1 else ("Run3" if any("202" in y for y in YEARS) else "RunII")),
            default_test_plot_flags(config.get("test", False)),
            config.get("plot_extra_arguments", ""),
        ])),
        container_wrapper = config['analysis_container_wrapper'],
        python_bin = python_bin,
    shell:
        """
        set -eo pipefail
        mkdir -p {params.output_dir} $(dirname {log})
        echo "Making closure plots" 2>&1 | tee {log}
        {params.container_wrapper} {params.python_bin} coffea4bees/plots/makePlots.py \
            {input.data_coffea} {input.subsample_coffea} \
            -o {params.output_dir} \
            -m {input.plot_cfg} \
            --combine_input_files \
            {params.extra_arguments} 2>&1 | tee -a {log}
        if [ -f src/plotting/make_gallery.py ]; then
            echo "Making gallery" 2>&1 | tee -a {log}
            {params.container_wrapper} {params.python_bin} src/plotting/make_gallery.py \
                {params.output_dir} -m {input.plot_cfg} --title Stage_B_1_Subsample_JCM_Closure_Plots_v0 2>&1 | tee -a {log}
        fi
        touch {output.done}
        """

rule test_v0_jcm_closure:
    input:
        f"{out_b1}test_v0_closure/plots/plots_done.txt"

rule all_test_subsample_closure:
    input:
        expand(f"{out_b1}test_v{{m}}_closure/plots/plots_done.txt", m=range(N_SUBSAMPLES))

# ── Stage A & B Handoff ───────────────────────────────────────────────────────
def get_bkg_syst_AB_handoff_inputs(wildcards):
    res = {
        "classifier_inputs": expand(f"{out_a3}histAll_{channel}_mixeddata_v{{v}}.json", v=SUBSAMPLES),
        "datasets": [MULTISAMPLE_DATASET],
        "classifier_metadata": CLASSIFIER_METADATA,
    }
    if per_year_jcm:
        res["jcms"] = expand(f"{out_b1}jetCombinatoricModel_SB_mix_v{{m}}_{{year}}.yml", m=range(N_SUBSAMPLES), year=YEARS)
    else:
        res["jcms"] = expand(f"{out_b1}jetCombinatoricModel_SB_mix_v{{m}}.yml", m=range(N_SUBSAMPLES))
    return res

rule bkg_syst_AB_handoff:
    input:
        unpack(get_bkg_syst_AB_handoff_inputs)
    output:
        done = f"{out}handoff/bkg_syst_AB_handoff.done"
    log:
        f"{out}logs/bkg_syst_AB_handoff.log"
    params:
        eos = HANDOFF_EOS,
        roast_id = config.get('roast_id', ''),
        label = config.get('label', f"{channel}_bkg_syst")
    shell:
        """
        set -eo pipefail
        {EOS_PROXY}
        mkdir -p $(dirname {output.done}) $(dirname {log})
        echo "=== Background Systematics Stage A/B Handoff $(date) ===" > {log}

        TAG="{params.roast_id}"
        if [ -z "$TAG" ]; then
            TAG="{params.label}"
        fi

        # 1. Local disk copies (similar to nominal roast under coffea4bees/metadata/)
        LOCAL_JCM="coffea4bees/metadata/weights/JCM/$TAG"
        LOCAL_CI="coffea4bees/metadata/datasets/$TAG"
        LOCAL_META="coffea4bees/metadata/classifier_metadata/$TAG"
        mkdir -p "$LOCAL_JCM" "$LOCAL_CI" "$LOCAL_META"

        for f in {input.jcms}; do
            cp -f "$f" "$LOCAL_JCM/"
            echo "Copied JCM -> $LOCAL_JCM/$(basename $f)" >> {log}
        done
        for f in {input.classifier_inputs}; do
            cp -f "$f" "$LOCAL_CI/"
            echo "Copied classifier input -> $LOCAL_CI/$(basename $f)" >> {log}
        done
        if [ -d "{input.classifier_metadata}" ]; then
            cp -rf "{input.classifier_metadata}/"* "$LOCAL_META/"
            echo "Copied classifier_metadata -> $LOCAL_META/" >> {log}
        fi

        # 2. Remote copies to EOS if handoff.eos_base is configured
        if [ -n "{params.eos}" ]; then
            echo "Publishing to EOS handoff: {params.eos}" >> {log}
            if command -v eos &>/dev/null; then
                eos mkdir -p $(echo "{params.eos}/JCM" | sed 's|^root://[^/]*//|/|') 2>/dev/null || true
                eos mkdir -p $(echo "{params.eos}/classifier_inputs" | sed 's|^root://[^/]*//|/|') 2>/dev/null || true
                eos mkdir -p $(echo "{params.eos}/classifier_metadata" | sed 's|^root://[^/]*//|/|') 2>/dev/null || true
                eos mkdir -p $(echo "{params.eos}/datasets" | sed 's|^root://[^/]*//|/|') 2>/dev/null || true
            fi
            for f in {input.jcms}; do
                dst="{params.eos}/JCM/$(basename $f)"
                xrdcp -f -p "$f" "$dst" 2>&1 | tee -a {log}
            done
            for f in {input.classifier_inputs}; do
                dst="{params.eos}/classifier_inputs/$(basename $f)"
                xrdcp -f -p "$f" "$dst" 2>&1 | tee -a {log}
            done
            for f in {input.datasets}; do
                xrdcp -f -p "$f" "{params.eos}/datasets/$(basename $f)" 2>&1 | tee -a {log}
            done
            if [ -d "{input.classifier_metadata}" ]; then
                for f in "{input.classifier_metadata}"/*; do
                    if [ -f "$f" ]; then
                        xrdcp -f -p "$f" "{params.eos}/classifier_metadata/$(basename $f)" 2>&1 | tee -a {log}
                    fi
                done
            fi
        else
            echo "No handoff.eos_base configured; local outputs only" >> {log}
        fi
        touch {output.done}
        """
