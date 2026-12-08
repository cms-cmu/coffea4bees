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

D4_OUT = f"{out}D4/"
D4_HIST_CONFIG = f"{D4_OUT}analysis_config_declustered.yml"
D4_UPSTREAM_HISTS = f"{D4_OUT}upstream_hists_filtered.coffea"
D4_HISTALL = f"{D4_OUT}histAll_declustered.coffea"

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
        cfg['dataset_location'] = [MJ_URL] + ([PS_URL] if SUBTRACT_TT else [])
        cfg.get('runner', {}).pop('dataset_location', None)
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
        {WRAPPER} {PYTHON} -c '
import sys
from coffea.util import load, save
inp, outp, years_str = sys.argv[1], sys.argv[2], sys.argv[3]
years = years_str.split(",")
data = load(inp)
for k, v in list(data.items()):
    if "hists" in k and isinstance(v, dict):
        for hname, h in list(v.items()):
            if hasattr(h, "axes") and "year" in [ax.name for ax in h.axes]:
                keep = [y for y in years if y in h.axes["year"]]
                if keep and len(keep) < len(h.axes["year"]):
                    v[hname] = h[{{"year": keep}}]
    elif k.startswith("cutFlow") and isinstance(v, dict):
        data[k] = {{ds: val for ds, val in v.items() if any(y in ds for y in years)}}
save(data, outp)
' {input} {output} {params.years} 2>&1 | tee {log}
        """

use rule analysis_processor from analysis as D4_hists with:
    input:
        runner_script = "runner.py",
        config_file = D4_HIST_CONFIG,
        published = D3_PUBLISHED,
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
        files = [D4_UPSTREAM_HISTS] + expand(f"{D4_OUT}singlefiles/hist__{MJ_NAME}__{{year}}.coffea", year=YEARS),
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
