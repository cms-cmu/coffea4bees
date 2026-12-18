analysis_container = "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/barista:latest"
combine_container = "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/combine-container:CMSSW_11_3_4-combine_v9.1.0-harvester_v2.1.0"

output_dir = "CI_output"

## since we are not going to run the entire workflow, we only need some outputs
outputs = [ 
    f"{output_dir}/code_analysis_helpers.log",
    f"{output_dir}/jet_clustering.log",
    f"{output_dir}/trig_emulator.log",
    f"{output_dir}/memory_test.log"
]

rule all:
    input: outputs


###### THIS IS WHERE THE RULES START ######

rule code_analysis_helpers:
    container: analysis_container
    log: f"{output_dir}/code_analysis_helpers.log"
    shell: "source coffea4bees/scripts/code-analysis-helpers.sh 2>&1 | tee -a {log}"

rule code_jet_clustering:
    container: analysis_container
    log: f"{output_dir}/code_jet_clustering.log"
    shell: "source coffea4bees/scripts/code-jet-clustering.sh 2>&1 | tee -a {log}"

rule code_trig_emulator:
    container: analysis_container
    log: f"{output_dir}/code_trig_emulator.log"
    shell: "source coffea4bees/scripts/code-trig-emulator.sh 2>&1 | tee -a {log}"

rule code_hemisphere_mixing:
    container: analysis_container
    log: f"{output_dir}/code_hemisphere_mixing.log"
    shell: "source coffea4bees/scripts/code-hemisphere-mixing.sh 2>&1 | tee -a {log}"

rule tools_memory_test:
    container: analysis_container
    log: f"{output_dir}/tools_memory_test.log"
    shell: "source coffea4bees/scripts/tools-memory-test.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule skimmer_test:
    container: analysis_container
    log: f"{output_dir}/skimmer_test.log"
    output: f"{output_dir}/skimmer_test/picoaod_datasets_GluGluToHHTo4B_cHHH0_UL18.yml"
    shell: "source coffea4bees/scripts/skimmer-test.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule skimmer_boosted:
    container: analysis_container
    log: f"{output_dir}/skimmer_boosted.log"
    shell: "source coffea4bees/scripts/skimmer-boosted.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_make_dataset:
    container: analysis_container
    log: f"{output_dir}/synthetic_dataset_make_dataset.log"
    output: f"{output_dir}/synthetic_dataset_make_dataset/picoaod_datasets_declustered_test_UL18.yml"
    shell: "source coffea4bees/scripts/synthetic-dataset-make-dataset.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule weights_trigger_friendtree:
    container: analysis_container
    log: f"{output_dir}/weights_trigger_friendtree.log"
    output: [f"{output_dir}/weights_trigger_friendtree/trigger_weights_friends.json", f"{output_dir}/weights_trigger_friendtree/GluGluToHHTo4B_cHHH1_UL18/trigWeight.chunk1.root"]
    shell: "source coffea4bees/scripts/weights-trigger-friendtree.sh --output-base {output_dir} 2>&1 | tee -a {log}"


rule topreco_friendtree:
    container: analysis_container
    log: f"{output_dir}/topreco_friendtree.log"
    output: f"{output_dir}/topreco_friendtree/top_reconstruction_friendtree.json"
    shell: "source coffea4bees/scripts/topreco-friendtree.sh --output-base {output_dir} 2>&1 | tee -a {log}"


rule analysis_test:
    output: f"{output_dir}/analysis_test/test_databkgs.coffea" 
    log: f"{output_dir}/analysis_test.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-test.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule analysis_signals_test:
    output: f"{output_dir}/analysis_signals_test/test_signal.coffea" 
    log: f"{output_dir}/analysis_signals_test.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-signals-test.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule tools_merge_test:
    input: [f"{output_dir}/analysis_test/test_databkgs.coffea", f"{output_dir}/analysis_signals_test/test_signal.coffea"]
    output: f"{output_dir}/tools_merge_test/test.coffea" 
    log: f"{output_dir}/tools_merge_test.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/tools-merge-test.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule analysis_truthStudy_test:
    output: f"{output_dir}/analysis_truthStudy_test/testTruth.coffea" 
    log: f"{output_dir}/analysis_truthStudy_test.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-truthStudy-test.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_truthStudy_plot:
    input: f"{output_dir}/analysis_truthStudy_test/testTruth.coffea"
    output: f"{output_dir}/analysis_truthStudy_plot/RunII/pass4GenBJets00/fourTag/SR/otherGenJet00_pt.pdf"
    log: f"{output_dir}/analysis_truthStudy_plot.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-truthStudy-plot.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_cluster:
    output: f"{output_dir}/synthetic_dataset_cluster/test_synthetic_datasets.coffea" 
    log: f"{output_dir}/synthetic_dataset_cluster.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/synthetic-dataset-cluster.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule analysis_unsup_test:
    output: f"{output_dir}/analysis_unsup_test/test_unsup.coffea" 
    log: f"{output_dir}/analysis_unsup_test.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-unsup-test.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_test_mixed:
    output: [f"{output_dir}/analysis_test_mixed/testMixedData.json", f"{output_dir}/analysis_test_mixed/testMixedData.coffea"]
    log: f"{output_dir}/analysis_test_mixed.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-test-mixed.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_full_syst_test:
    output:
        expand(f"{output_dir}/ttHbb_full_syst/PhaseF_1_analysis/singlefiles/histAll_ttHbb_full_syst__ttHbb__{{year}}__{{syst_group}}.coffea",
               year=['UL16_preVFP', 'UL16_postVFP', 'UL17', 'UL18'],
               syst_group=['others', 'jes'])
    log: f"{output_dir}/analysis_full_syst_test.log"
    container: analysis_container
    shell: "pixi run snakemake all_full_syst_singlefiles -s coffea4bees/workflows/Snakefile_full_syst_1_analysis.smk --configfile coffea4bees/workflows/config/ttHbb_full_syst.yml --config test=true output_path={output_dir}/ttHbb_full_syst/ --jobs 4 2>&1 | tee -a {log}"

rule skimmer_analysis_test:
    input: f"{output_dir}/skimmer_test/picoaod_datasets_GluGluToHHTo4B_cHHH0_UL18.yml"
    output: f"{output_dir}/skimmer_analysis_test/test_skimmer.coffea"
    log: f"{output_dir}/skimmer_analysis_test.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/skimmer-analysis-test.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_analyze:
    input: f"{output_dir}/synthetic_dataset_make_dataset/picoaod_datasets_declustered_test_UL18.yml"
    output: f"{output_dir}/synthetic_dataset_analyze/test_synthetic_datasets.coffea" 
    log: f"{output_dir}/synthetic_dataset_analyze.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/synthetic-dataset-analyze.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_analyze_Run3:
    input: f"{output_dir}/synthetic_dataset_make_dataset_Run3/picoaod_datasets_declustered_test_2023_BPix.yml"
    output: f"{output_dir}/synthetic_dataset_analyze_Run3/test_synthetic_datasets.coffea" 
    log: f"{output_dir}/synthetic_dataset_analyze_Run3.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/synthetic-dataset-analyze-Run3.sh --output-base {output_dir} 2>&1 | tee -a {log}"


rule weights_trigger_analysis:
    input: f"{output_dir}/weights_trigger_friendtree/trigger_weights_friends.json"
    output: f"{output_dir}/weights_trigger_analysis/test_trigWeight.coffea"
    log: f"{output_dir}/weights_trigger_analysis.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/weights-trigger-analysis.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule tools_make_jcm_weights:
    input: f"{output_dir}/tools_merge_test/test.coffea"
    output: f"{output_dir}/tools_make_jcm_weights/testJCM_ROOT/jetCombinatoricModel_SB_.yml"
    log: f"{output_dir}/tools_make_jcm_weights.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/tools-make-jcm-weights.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule tools_perf_profile:
    output: f"{output_dir}/perf_profile/perf_profile.txt"
    log: f"{output_dir}/tools_perf_profile.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/tools-perf-profile.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule analysis_plot:
    input: f"{output_dir}/tools_merge_test/test.coffea"
    output: f"{output_dir}/analysis_plot/RunII/region_SR/SvB_MA_ps_zz.pdf"
    log: f"{output_dir}/analysis_plot.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-plot.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_unsup_plot:
    input: f"{output_dir}/analysis_unsup_test/test_unsup.coffea"
    output: f"{output_dir}/analysis_plot_unsup/RunII/failSvB_vs_passSvB/region_SR/mix_v0/v4j_mass.pdf"
    log: f"{output_dir}/analysis_unsup_plot.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-unsup-plot.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_iplot:
    input: f"{output_dir}/tools_merge_test/test.coffea"
    log: f"{output_dir}/analysis_iplot.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-iplot.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule code_plot_test:
    input: f"{output_dir}/tools_merge_test/test.coffea"
    output: f"{output_dir}/code_plot_test/test_dumpPlotCounts.yml"
    log: f"{output_dir}/code_plot_test.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/code-plot-test.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_plot:
    input: f"{output_dir}/synthetic_dataset_cluster/test_synthetic_datasets.coffea"
    output: f"{output_dir}/synthetic_dataset_plot/jet-splitting-PDFs-test/clustering_pdfs_vs_pT_RunII.yml"
    log: f"{output_dir}/synthetic_dataset_plot.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/synthetic-dataset-plot.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule analysis_cutflow:    
    input: f"{output_dir}/tools_merge_test/test.coffea"
    output: f"{output_dir}/analysis_cutflow/test_dump_cutflow.yml"
    log: f"{output_dir}/analysis_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_dilepttbar_cutflow:    
    input: f"{output_dir}/analysis_test/test_databkgs.coffea"
    output: f"{output_dir}/analysis_dilepttbar_cutflow/test_dump_cutflow.yml"
    log: f"{output_dir}/analysis_dilepttbar_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-dilepttbar-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_mixed_cutflow:    
    input: f"{output_dir}/analysis_test_mixed/testMixedData.coffea"
    output: f"{output_dir}/analysis_mixed_cutflow/test_dump_MixedData.yml"
    log: f"{output_dir}/analysis_mixed_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-mixed-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule skimmer_analysis_cutflow:    
    input: f"{output_dir}/skimmer_analysis_test/test_skimmer.coffea"
    output: f"{output_dir}/skimmer_analysis_cutflow/test_dump_skimmer_cutflow.yml"
    log: f"{output_dir}/skimmer_analysis_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/skimmer-analysis-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_full_syst_cutflow:    
    input:
        expand(f"{output_dir}/ttHbb_full_syst/PhaseF_1_analysis/singlefiles/histAll_ttHbb_full_syst__ttHbb__{{year}}__{{syst_group}}.coffea",
               year=['UL16_preVFP', 'UL16_postVFP', 'UL17', 'UL18'],
               syst_group=['others', 'jes'])
    output: f"{output_dir}/ttHbb_full_syst/PhaseF_1_analysis/cutflow_validation_systematics.txt"
    log: f"{output_dir}/analysis_full_syst_cutflow.log"
    container: analysis_container
    shell: "pixi run snakemake {output} -s coffea4bees/workflows/Snakefile_full_syst_1_analysis.smk --configfile coffea4bees/workflows/config/ttHbb_full_syst.yml --config test=true output_path={output_dir}/ttHbb_full_syst/ --jobs 1 2>&1 | tee -a {log}"

rule analysis_unsup_cutflow:    
    input: f"{output_dir}/analysis_unsup_test/test_unsup.coffea"
    output: f"{output_dir}/analysis_unsup_cutflow/test_dump_cutflow_unsup.yml"
    log: f"{output_dir}/analysis_unsup_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-unsup-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_analyze_cutflow:
    input: f"{output_dir}/synthetic_dataset_analyze/test_synthetic_datasets.coffea"
    output: f"{output_dir}/synthetic_dataset_analyze_cutflow/test_dump_cutflow_synthetic_datasets.yml"
    log: f"{output_dir}/synthetic_dataset_analyze_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/synthetic-dataset-analyze-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_analyze_cutflow_Run3:
    input: f"{output_dir}/synthetic_dataset_analyze_Run3/test_synthetic_datasets.coffea"
    output: f"{output_dir}/synthetic_dataset_analyze_cutflow_Run3/test_dump_cutflow_synthetic_datasets.yml"
    log: f"{output_dir}/synthetic_dataset_analyze_cutflow_Run3.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/synthetic-dataset-analyze-cutflow-Run3.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule weights_trigger_cutflow:
    input: f"{output_dir}/weights_trigger_analysis/test_trigWeight.coffea"
    output: f"{output_dir}/weights_trigger_cutflow/test_dump_cutflow_trigWeight.yml"
    log: f"{output_dir}/weights_trigger_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/weights-trigger-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_test_Run3:
    output: f"{output_dir}/analysis_test_Run3/test.coffea"
    log: f"{output_dir}/analysis_test_Run3.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-test-Run3.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_test_Run3_2024:
    output: f"{output_dir}/analysis_test_Run3_2024/test.coffea"
    log: f"{output_dir}/analysis_test_Run3_2024.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-test-Run3-2024.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule analysis_test_Run3_2025:
    output: f"{output_dir}/analysis_test_Run3_2025/test.coffea"
    log: f"{output_dir}/analysis_test_Run3_2025.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-test-Run3-2025.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_cutflow_Run3:
    input: f"{output_dir}/analysis_test_Run3/test.coffea"
    output: f"{output_dir}/analysis_cutflow_Run3/test_dump_cutflow.yml"
    log: f"{output_dir}/analysis_cutflow_Run3.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-cutflow-Run3.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_cutflow_Run3_2024:
    input: f"{output_dir}/analysis_test_Run3_2024/test.coffea"
    output: f"{output_dir}/analysis_cutflow_Run3_2024/test_dump_cutflow.yml"
    log: f"{output_dir}/analysis_cutflow_Run3_2024.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-cutflow-Run3-2024.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule analysis_cutflow_Run3_2025:
    input: f"{output_dir}/analysis_test_Run3_2025/test.coffea"
    output: f"{output_dir}/analysis_cutflow_Run3_2025/test_dump_cutflow.yml"
    log: f"{output_dir}/analysis_cutflow_Run3_2025.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-cutflow-Run3-2025.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule synthetic_dataset_make_dataset_Run3:
    output: f"{output_dir}/synthetic_dataset_make_dataset_Run3/picoaod_datasets_declustered_test_2023_BPix.yml"
    log: f"{output_dir}/synthetic_dataset_make_dataset_Run3.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/synthetic-dataset-make-dataset-Run3.sh --output-base {output_dir} 2>&1 | tee -a {log}"


rule SvB_friendtree:
    container: analysis_container
    log: f"{output_dir}/SvB_friendtree.log"
    output: f"{output_dir}/SvB_friendtree/make_friend_SvB.json"
    shell: "source coffea4bees/scripts/SvB-friendtree.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule SvB_friendtree_analysis:
    input: f"{output_dir}/SvB_friendtree/make_friend_SvB.json"
    output: f"{output_dir}/SvB_friendtree_analysis/test_SvB_friend.coffea"
    log: f"{output_dir}/SvB_friendtree_analysis.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/SvB-friendtree-analysis.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule SvB_friendtree_cutflow:
    input: f"{output_dir}/SvB_friendtree_analysis/test_SvB_friend.coffea"
    output: f"{output_dir}/SvB_friendtree_cutflow/test_dump_cutflow_SvB_friend.yml"
    log: f"{output_dir}/SvB_friendtree_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/SvB-friendtree-cutflow.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule check_configs:
    log: f"{output_dir}/check_configs.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/check-configs.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule mixeddata_make_dataset:
    output: f"{output_dir}/test_mixeddata_make_dataset/picoaod_datasets_mixeddata_test_UL18.yml"
    container: analysis_container
    log: f"{output_dir}/mixeddata_make_dataset.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/mixeddata-make-dataset.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule mixeddata_split_dataset:
    output: f"{output_dir}/test_mixeddata_split_dataset/picoaod_datasets_split_mixeddata_UL18_v0.yml"
    input: f"{output_dir}/test_mixeddata_make_dataset/picoaod_datasets_mixeddata_test_UL18.yml"
    log: f"{output_dir}/mixeddata_split_dataset.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/mixeddata-split-dataset.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule mixeddata_cluster:
    output: f"{output_dir}/mixeddata_cluster/test_mixed_datasets.coffea"
    log: f"{output_dir}/mixeddata_cluster.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/mixeddata-cluster.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule mixeddata_analyze:
    output: f"{output_dir}/mixeddata_analyze/test_mixeddata.coffea"
    input: f"{output_dir}/test_mixeddata_split_dataset/picoaod_datasets_split_mixeddata_UL18_v0.yml"
    log: f"{output_dir}/mixeddata_analyze.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/mixeddata-analyze.sh --output-base  {output_dir} 2>&1 | tee -a {log}"


rule mixeddata_analyze_cutflow:
    input: f"{output_dir}/mixeddata_analyze/test_mixeddata.coffea"
    output: f"{output_dir}/mixeddata_analyze_cutflow/test_dump_cutflow_mixeddata.yml"
    log: f"{output_dir}/mixeddata_analyze_cutflow.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/mixeddata-analyze-cutflow.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule mixeddata_study_hemispheres:
    input: f"{output_dir}/mixeddata_cluster/test_mixed_datasets.coffea"
    output: f"{output_dir}/test_study_hemispheres/hemi_statistics_UL18.yml"
    log: f"{output_dir}/mixeddata_study_hemispheres.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/mixeddata-study-hemispheres.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule mixeddata_test_Run3:
    output: f"{output_dir}/test_mixeddata_Run3/test_dump_MixedData_Run3.yml"
    container: analysis_container
    log: f"{output_dir}/mixeddata_test_Run3.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/mixeddata-test-Run3.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule analysis_test_lowpt_data_Run2:
    output: f"{output_dir}/analysis_test_lowpt_data_Run2/test_data_lowpt.coffea" 
    log: f"{output_dir}/analysis_test_lowpt_data_Run2.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-test-lowpt-data-Run2.sh --output-base {output_dir} 2>&1 | tee -a {log}"

rule analysis_test_lowpt_signal_Run2:
    output: f"{output_dir}/analysis_test_lowpt_signal_Run2/test_signal_lowpt.coffea" 
    log: f"{output_dir}/analysis_test_lowpt_signal_Run2.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-test-lowpt-signal-Run2.sh --output-base {output_dir} 2>&1 | tee -a {log}"


rule analysis_cutflow_lowpt_Run2:    
    input: 
        f"{output_dir}/analysis_test_lowpt_data_Run2/test_data_lowpt.coffea",
        f"{output_dir}/analysis_test_lowpt_signal_Run2/test_signal_lowpt.coffea"
    output: f"{output_dir}/analysis_cutflow_lowpt_Run2/test_dump_cutflow.yml"
    log: f"{output_dir}/analysis_cutflow_lowpt_Run2.log"
    container: analysis_container
    shell: "source coffea4bees/scripts/analysis-cutflow-lowpt-Run2.sh --output-base  {output_dir} 2>&1 | tee -a {log}"

rule btagSF_calibration_unit:
    log: f"{output_dir}/btagSF_calibration_unit.log"
    container: analysis_container
    shell: "python -m src.tests.btag_calibration 2>&1 | tee -a {log}"

rule btagSF_calibration_workflow:
    output:
        hists = f"{output_dir}/btagSF_calibration_ci/histAll_btagSF_calibration.coffea",
        yields = f"{output_dir}/btagSF_calibration_ci/calibration_run2_v1/btagSF_calibration_yields.yml"
    log: f"{output_dir}/btagSF_calibration_workflow.log"
    container: analysis_container
    shell: "pixi run snakemake -s coffea4bees/workflows/Snakefile_btagSF_calibration.smk --configfile coffea4bees/workflows/config/btagSF_calibration_run2.yml --config test=true output_path={output_dir}/btagSF_calibration_ci/ --jobs 4 2>&1 | tee -a {log}"

rule btagSF_calibration_closure:
    input:
        hists = f"{output_dir}/btagSF_calibration_ci/histAll_btagSF_calibration.coffea",
        yields = f"{output_dir}/btagSF_calibration_ci/calibration_run2_v1/btagSF_calibration_yields.yml"
    log: f"{output_dir}/btagSF_calibration_closure.log"
    container: analysis_container
    shell: "python coffea4bees/workflows/scripts/check_btagSF_calibration.py -c coffea4bees/workflows/config/btagSF_calibration_run2.yml --test -i {input.hists} -m {output_dir}/btagSF_calibration_ci/calibration_run2_v1/ 2>&1 | tee -a {log}"

rule btag_fixedwp_unit:
    log: f"{output_dir}/btag_fixedwp_unit.log"
    container: analysis_container
    shell: "python -m src.tests.btag_fixedwp 2>&1 | tee -a {log}"

rule btag_efficiency_workflow:
    output:
        summary = f"{output_dir}/btag_efficiency_ci/efficiency_run3_v1/btag_efficiency_summary.yml"
    log: f"{output_dir}/btag_efficiency_workflow.log"
    container: analysis_container
    shell: "pixi run snakemake -s coffea4bees/workflows/Snakefile_btag_efficiency.smk --configfile coffea4bees/workflows/config/btag_efficiency_run3.yml --config test=true output_path={output_dir}/btag_efficiency_ci/ --jobs 4 2>&1 | tee -a {log}"

rule workflow_validation:
    log: f"{output_dir}/workflow_validation.log"
    shell: "python coffea4bees/workflows/scripts/ci_workflow_dryrun.py --snakemake 'pixi run snakemake' --output-dir {output_dir} 2>&1 | tee -a {log}"
