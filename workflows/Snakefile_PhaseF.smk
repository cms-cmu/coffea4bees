include: "helpers/resolve_base.smk"
from datetime import datetime
import os
import shutil

# ==============================================================================
# Global Configuration Options & Defaults Reference
# ==============================================================================
# General Options
config.setdefault('label', "nominal_wNewSvB")
config.setdefault('output_path', "output/nominal_wNewSvB/")
config.setdefault('email', "")

# Analysis Sub-workflow Options
config.setdefault('analysis_config', "coffea4bees/analysis/metadata/HH4b_2024_v2.yml")
config.setdefault('processor', "coffea4bees/analysis/processors/processor_HH4b.py")
config.setdefault('friend_file', "coffea4bees/metadata/friends/friends_HH4b.yml")
config.setdefault('weights_file', "coffea4bees/metadata/weights/weights_HH4b.yml")
_default_condor = "" if (os.getenv("CI") or os.getenv("KUBERNETES_SERVICE_HOST") or shutil.which("condor_submit") is None) else "--shared-dask --condor "
config.setdefault('additional_parameters', f"{_default_condor}--run-performance".strip())
config.setdefault('plot_config', "coffea4bees/plots/metadata/plotsAll_ttbarWeights.yml")
config.setdefault('dataset_location', "coffea4bees/metadata/datasets/")
config.setdefault('dataset', ['GluGluToHHTo4B_cHHH1', 'GluGluToHHTo4B_cHHH0', 'GluGluToHHTo4B_cHHH2p45', 'GluGluToHHTo4B_cHHH5', 'ZH4b', 'ZZ4b', 'ggZH4b'])

# Stats Sub-workflow Options
config.setdefault('combine_flags', "--blind")
config.setdefault('closure_base', "coffea4bees/stats_analysis/files/HIG-24-010")
config.setdefault('channels', {})
# Drop channels nulled out by child configs (e.g. when preselection replaces a hist_cut)
config['channels'] = {k: v for k, v in config.get('channels', {}).items() if v and isinstance(v, dict)}
config.setdefault('combine_outdir', "datacards/HH4b_fine")

config.setdefault('convert_hist_to_json', {})
config['convert_hist_to_json'].setdefault('syst_flag', "")
config['convert_hist_to_json'].setdefault(
    'histos',
    [ch_config['variable'] for ch_config in config.get('channels', {}).values()]
)

config.setdefault('make_combine_inputs', {})
config['make_combine_inputs'].setdefault('rebin', 1)
config['make_combine_inputs'].setdefault('variable_binning', "")
config['make_combine_inputs'].setdefault('stat_only', "--stat_only")
config['make_combine_inputs'].setdefault('bkgsyst', "")
config['make_combine_inputs'].setdefault('syst_file', "")
config['make_combine_inputs'].setdefault('metadata_template', config.get('metadata_template', "coffea4bees/stats_analysis/metadata/{channel}.yml"))
config['make_combine_inputs'].setdefault('multijet_process', "data")
config['make_combine_inputs'].setdefault('tt_processes', ["TTTo", "TTbar4b_from_d3"])

# Likelihood scan defaults
config.setdefault('likelihood_scan_points', 20)
config.setdefault('likelihood_scan_split_size', 10)
config.setdefault('likelihood_scan_r_min', -10)
config.setdefault('likelihood_scan_r_max', 10)

# Shared/Common Options
config.setdefault('year_eras', {
    'UL16_preVFP':  ['C', 'D', 'E', 'F'],
    'UL16_postVFP': ['F', 'G', 'H'],
    'UL17':         ['C', 'D', 'E', 'F'],
    'UL18':         ['A', 'B', 'C', 'D'],
})

# Container Options (DO NOT CHANGE unless you know what you are doing)
config.setdefault('container', "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/barista:latest")
config.setdefault('analysis_container', "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/barista:latest")
config.setdefault('combine_container', "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/combine-container:CMSSW_14_1_0_pre4-combine_v10.6.0-harvester_v3.1.0")
config.setdefault('container_wrapper', "./run_container combine")
config.setdefault('analysis_container_wrapper', "./run_container")
config.setdefault('stats_container_wrapper', "./run_container combine")


# Resolve absolute CERNBox destination path
cern_user = config.get("cern_user", os.environ.get("USER", "algomez"))
cern_path = config.get("cern_path", "www/HH4b/Plots/")
if not cern_path.startswith("/"):
    first_letter = cern_user[0]
    cern_path = f"/eos/user/{first_letter}/{cern_user}/{cern_path}"

# Define master target endpoints dynamically using an input function
def get_master_targets(wildcards):
    # Phase F.1 outputs (keep in sync with get_analysis_targets in Snakefile_PhaseF_1_analysis.smk)
    f1_out = os.path.join(config['output_path'], 'PhaseF_1_analysis/')
    f2_out = os.path.join(config['output_path'], 'PhaseF_2_stats/')
    master_targets = [
        f"{f1_out}histAll_{config['label']}.coffea",
        f"{f1_out}plots_{config['label']}/plots_done.txt",
        f"{f1_out}cutflow_validation_{config['label']}.txt",
        f"{f1_out}cutflow_{config['label']}.yml",
        f"{f1_out}cutflow_{config['label']}.html",             # closure table
        f"{f1_out}cutflow_crosscheck_{config['label']}.html",  # vs Phase C.4 FvT closure
    ]
    if (
        any(d.startswith("TTTo") for d in MC_DATASETS)
        and get_raw_analysis_config().get("config", {}).get("plot_ttbar_with_weights", False)
    ):
        master_targets.extend([
            f"{f1_out}plots_ttbar_MC_vs_d3/plots_done.txt",
            f"{f1_out}plots_ttbar3b_MC_vs_d3/plots_done.txt",
        ])
    for channel, ch_config in config.get('channels', {}).items():
        signallabel = ch_config.get('signallabel')
        if signallabel:
            master_targets.extend([
                f"{f2_out}{channel}/limits/datacard_limits__{signallabel}.json",
                f"{f2_out}{channel}/postfit/datacard_postfit__{signallabel}.pdf",
                f"{f2_out}{channel}/significance/datacard_significance__{signallabel}.log",
                f"{f2_out}{channel}/likelihood_scan/datacard_likelihood_scan__{signallabel}.pdf",
            ])
    if any(ch.get('signallabel') for ch in config.get('channels', {}).values()):
        master_targets.append(f"{f2_out}summary.html")  # Phase F.2 overview page
    if any(str(d).startswith('TT') for d in config.get('dataset', [])):
        master_targets.extend([
            f"{f1_out}plots_ttbar_MC_vs_d3/plots_done.txt",
            f"{f1_out}plots_ttbar3b_MC_vs_d3/plots_done.txt",
            f"{f1_out}ttbar_MC_vs_d3_cutflow.html",
        ])
    return master_targets

# default_target, not position: Snakemake takes the first rule of the top-level Snakefile
# as the default, so adding a rule above this one would silently shrink the DAG to that
# rule's own inputs.
rule final_output:
    default_target: True
    input: get_master_targets
    params:
        output_dir = f"{datetime.now().strftime('%Y%m%d')}_{config['label']}/",
        cern_path = cern_path,
        email = lambda wildcards: config.get('email', "")
    shell:
        """
        echo "Copying results to eos"
        if [ -f "proxy/x509_proxy" ]; then
            export X509_USER_PROXY="$(pwd)/proxy/x509_proxy"
        fi
        bash src/tools/copy_files_to_cernbox.sh -s {config[output_path]} -d {params.cern_path}{params.output_dir} -t || echo "Warning: copy to EOS failed. Skipping remote upload."
        if [ -n "{params.email}" ]; then
            echo "Workflow for {config[label]} completed successfully on $(date)." | mail -s "Snakemake Success: {config[label]}" "{params.email}" || echo "Warning: failed to send success notification email."
        fi
        """

# Load both sub-workflows
include: "Snakefile_PhaseF_1_analysis.smk"
include: "Snakefile_PhaseF_2_stats.smk"
