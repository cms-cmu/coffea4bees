# Coffea4bees Analysis Workflows

Snakemake and `bin/roast` workflows for the **HH → 4b** and **ttH(bb)** analyses in `coffea4bees`, organized into three main pipelines:

1. **[Stat-Only (Nominal) Pipeline](#1-stat-only-nominal-pipeline)** — end-to-end baseline from picoAOD skimming to stat-only Combine limits.
2. **[Background Systematics Pipeline (`bkg_syst`)](#2-background-systematics-pipeline-bkg_syst)** — 16 mixed-data subsamples, 16 JCM calibrations, 16 FvT models, two-stage closure, and Combine datacards.
3. **[Full Systematics Pipeline (`full_syst`)](#3-full-systematics-pipeline-full_syst)** — integrates signal systematic variations (`others` friend weights, `jes` kinematic shifts) with `bkg_syst` closure models, quality gates, shape plots, and full Combine inference.

> **Agents:** Run CPU workflows on `cmslpc` (use `--cores 4` with Condor/Dask) and GPU classifier phases (`C`, `D`, `BKG_C`) on `falcon` or `bridges2`. Phase `C` requires running both `C` (GPU) and `C4` (CPU closure on `cmslpc`). Prefer `bin/roast` for production runs.

---

## Target Environments

| Workflow | Stage | Target Host | Compute | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Stat-Only** | **Phase A** | `cmslpc` | CPU (Condor / Dask) | NanoAOD → PicoAOD skimmer & trigger weights |
| | **Phase B** | `cmslpc` | CPU (Condor / Dask) | JCM calibration (B.1) & classifier friend trees (B.2) |
| | **Phase C** | `falcon` / `bridges2` | GPU (PyTorch) | FvT classifier training & EOS friend tree evaluation |
| | **Phase C.4** | `cmslpc` | CPU (Condor / Dask) | FvT data closure & validation plots |
| | **Phase D** | `falcon` / `bridges2` | GPU (PyTorch) | SvB classifier training & EOS friend tree evaluation |
| | **Phase F** | `cmslpc` | CPU + Combine | Analysis processor (F.1) & Combine statistical fits (F.2) |
| **Bkg Syst** | **Stage A / B** | `cmslpc` | CPU (Condor / Dask) | Mixed-data subsamples ($v_0 \dots v_{15}$) & subsample JCM fits |
| | **Stage C** | `falcon` / `bridges2` | GPU (PyTorch) | Train 16 FvT models & evaluate friend trees |
| | **Stage C.4** | `cmslpc` | CPU (Condor / Dask) | Subsample FvT closure verification |
| | **Stage F** | `cmslpc` | CPU + Combine | Two-stage closure fit (F.2) & Combine datacards (F.3 / F.4) |
| **Full Syst** | **Stage F.1** | `cmslpc` | CPU (Condor / Dask) | Signal systematics (`others` + `jes`), merging, integrity gates |
| | **Stage F.2** | `cmslpc` | CPU + Combine | Datacards, shape variation plots, gallery & impacts |

Phase definitions and host mappings are configured in [workflows.yml](workflows.yml).

---

## Workflow Configuration Layout (`config/`)

Workflow configs under [config/](config/) use a two-level `base:` layering hierarchy resolved by `src/tools/config_layering.py` (and enforced by `src/tools/validate_config.py`):

- **`config/base/` (era & infrastructure fragments):**
  - `common.yml`: Shared statistical interpretation / Combine flags and likelihood-scan defaults.
  - `condor_runner.yml`: Shared HTCondor/Dask worker defaults (`condor_cores`, `worker_memory`, `chunksize`, `min_workers`, `max_workers`, `condor`, `shared_dask`, `run_performance`). Referenced via nested `runner.base: coffea4bees/workflows/config/base/condor_runner.yml`.
  - `run2.yml`: Run 2 `years` (`UL16_preVFP`–`UL18`), `year_eras`, and unsplit GPU evaluation defaults.
  - `run3_22_23.yml`: **Run3_22_23** `years` (`2022_preEE`, `2022_EE`, `2023_preBPix`, `2023_BPix`) and `year_eras`.
  - `run3_24.yml`: **Run3_24** `years` (`"2024"`) and `year_eras`.
  - `run3_25_26.yml`: **Run3_25_26** `years` (`"2025"`, `"2026"`) and `year_eras` (treating 2026 as additional data eras of 2025; 2025-only configs inheriting `base/run3_25_26.yml` explicitly set `years: ["2025"]`, and 2026-only skims set `years: ["2026"]`).
  - `btag_fixedwp_run3.yml`: Fragment enabling fixed-WP b-tagging SFs and efficiency maps for Run 3.
- **Master `*_base.yml` family bases:**
  - Nominal: `HH4b_base.yml`, `ttHbb_stat_only_base.yml`, `lowpt_base.yml`
  - Systematics: `HH4b_bkg_syst_base.yml`, `ttHbb_bkg_syst_base.yml`, `ttHbb_full_syst_base.yml`
  - Dataset prep & Phase A / utility: `declustered_base.yml`, `mixeddata_base.yml`, `mvd_base.yml`, `skim_base.yml`, `trigweights_base.yml` (deliberately runner-free so local `trig_weights_ZX4b_*` configs remain isolated), `btagSF_calibration_base.yml`, `btag_efficiency_base.yml`
- **Single-master-base rule:** Concrete and variant configs list `[coffea4bees/workflows/config/<family>_base.yml, coffea4bees/workflows/config/base/<era>.yml]` directly in `base:` (no stacking onto another non-`*_base.yml` concrete config).

---

## 1. Stat-Only (Nominal) Pipeline

Establishes baseline event selection, data-driven background estimation (nominal FvT), signal-vs-background discrimination (nominal SvB), and stat-only asymptotic limits.

```mermaid
flowchart TD
    subgraph PhaseA["Phase A: Skimming & Trigger Weights (cmslpc)"]
        A1["Snakefile_PhaseA_1_skimmer.smk\n(NanoAOD -> PicoAOD)"] --> A2["Snakefile_PhaseA_2_trigWeights.smk\n(Trigger Scale Factors)"]
    end

    subgraph PhaseB["Phase B: Calibration & Classifier Inputs (cmslpc)"]
        B1["Snakefile_PhaseB_1_computeJCM.smk\n(JCM Weights)"]
        B2["Snakefile_PhaseB_2_make_classifier_friendtree.smk\n(Classifier Feature Extraction)"]
    end

    subgraph PhaseC["Phase C: FvT Classifier & Data Closure"]
        C_GPU["Snakefile_PhaseC.smk (Falcon / Bridges-2)\n(Train & Evaluate FvT on GPU)"]
        C4_CPU["Snakefile_PhaseC_4_FvT_closure.smk (cmslpc)\n(Data Closure & Cutflow Verification)"]
        C_GPU --> C4_CPU
    end

    subgraph PhaseD["Phase D: SvB Classifier (Falcon / Bridges-2)"]
        D1["Snakefile_PhaseD.smk\n(Train & Evaluate SvB on GPU)"]
    end

    subgraph PhaseF["Phase F: Analysis & Combine Stats (cmslpc)"]
        F1["Snakefile_PhaseF_1_analysis.smk\n(Main Processor, Cutflow, Data/MC Plots)"]
        F2["Snakefile_PhaseF_2_stats.smk\n(Datacards, Limits, Scans, Postfit)"]
        F1 --> F2
    end

    PhaseA --> PhaseB
    PhaseB --> PhaseC
    PhaseC --> PhaseD
    PhaseD --> PhaseF
```

### Key Phases
- **Phase A** ([Snakefile_PhaseA.smk](Snakefile_PhaseA.smk)): Skims NanoAOD to PicoAOD ([Snakefile_PhaseA_1_skimmer.smk](Snakefile_PhaseA_1_skimmer.smk)) and computes trigger efficiency scale factors ([Snakefile_PhaseA_2_trigWeights.smk](Snakefile_PhaseA_2_trigWeights.smk)).
- **Phase B** ([Snakefile_PhaseB.smk](Snakefile_PhaseB.smk)): Calibrates JCM in the Sideband ([Snakefile_PhaseB_1_computeJCM.smk](Snakefile_PhaseB_1_computeJCM.smk)) and extracts classifier input friend trees ([Snakefile_PhaseB_2_make_classifier_friendtree.smk](Snakefile_PhaseB_2_make_classifier_friendtree.smk)).
- **Phase C** ([Snakefile_PhaseC.smk](Snakefile_PhaseC.smk), [Snakefile_PhaseC_4_FvT_closure.smk](Snakefile_PhaseC_4_FvT_closure.smk)):
  - `C`: Trains and evaluates FvT on GPUs.
  - `C4`: Runs Coffea over collision data and $t\bar{t}$ MC on `cmslpc` to verify Sideband closure before touching the Signal Region.
- **Phase D** ([Snakefile_PhaseD.smk](Snakefile_PhaseD.smk)): Trains and evaluates the SvB classifier across all datasets.
- **Phase F** ([Snakefile_PhaseF.smk](Snakefile_PhaseF.smk)):
  - `F.1` ([Snakefile_PhaseF_1_analysis.smk](Snakefile_PhaseF_1_analysis.smk)): Runs [processor_HH4b.py](../analysis/processors/processor_HH4b.py) or [processor_ttHbb.py](../analysis/processors/processor_ttHbb.py), checks cutflows, and generates data/MC plots.
  - `F.2` ([Snakefile_PhaseF_2_stats.smk](Snakefile_PhaseF_2_stats.smk)): Converts histograms to JSON, builds stat-only Combine datacards/workspaces, and computes expected limits, significance, and likelihood scans.

### Execution
```bash
# Production execution via roast (recommended):
bin/roast new --config coffea4bees/workflows/config/HH4b_Run2.yml --phases B,C,C4,D,F --label nominal_run2
bin/roast checkout <id> --host cmslpc
bin/roast checkout <id> --host falcon
bin/roast submit <id> --step B
bin/roast submit <id> --step C     # on falcon GPU
bin/roast submit <id> --step C4    # on cmslpc CPU
bin/roast submit <id> --step D     # on falcon GPU
bin/roast submit <id> --step F     # on cmslpc CPU

# Direct dry-run via Snakemake on cmslpc:
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseF.smk \
    --configfile coffea4bees/workflows/config/HH4b_Run2.yml -n
```

---

## 2. Background Systematics Pipeline (`bkg_syst`)

Derives data-driven multijet background shape and normalization uncertainties by splitting mixed collision data into 16 independent subsamples, training 16 FvT models, and running a Two-Stage Closure fit for non-closure variance, transfer bias, and spurious signal systematics.

```mermaid
flowchart TD
    subgraph StageA["Stage A: Mixed Data Subsamples (cmslpc)"]
        A1["Snakefile_bkg_syst_A_1_make_mixeddata.smk\n(Hemisphere Mixing PicoAODs)"]
        A2["Snakefile_bkg_syst_A_2_make_subsamples.smk\n(Slice into 16 Subsamples v0..v15)"]
        A1 --> A2
    end

    subgraph StageB["Stage B: Subsample JCM Fits (cmslpc)"]
        B1["Snakefile_bkg_syst_B_1_computeJCM.smk\n(Fit 16 Subsample JCMs in SB)"]
    end

    subgraph StageC["Stage C: 16 FvT Models (Falcon / Bridges-2 GPU)"]
        C1["Snakefile_bkg_syst_C_2_train.smk\n(Train 16 FvT Models on GPU)"]
        C2["Snakefile_bkg_syst_C_3_evaluate.smk\n(Evaluate FvT Friends for 3b Data)"]
        C1 --> C2
    end

    subgraph StageF["Stage F: Two-Stage Closure & Combine Stats (cmslpc)"]
        F1["Snakefile_bkg_syst_F_1_analysis.smk\n(Process 3b Data with 16 FvT Weights)"]
        F2["Snakefile_bkg_syst_F_2_run_two_stage_closure.smk\n(Variance, Bias, Spurious Signal Fit)"]
        F3["Snakefile_bkg_syst_F_3_stats.smk\n(Blinded Combine Stats with Closure Syst)"]
        F4["Snakefile_bkg_syst_F_4_stats_mixeddata.smk\n(Unblinded Pseudo-Data Interpretation)"]
        F1 --> F2 --> F3
        F2 --> F4
    end

    StageA --> StageB --> StageC --> StageF
```

### Key Stages
- **Stage A & B** ([Snakefile_bkg_syst_AB.smk](Snakefile_bkg_syst_AB.smk), [Snakefile_bkg_syst_B_1_computeJCM.smk](Snakefile_bkg_syst_B_1_computeJCM.smk)): Slices mixed data into 16 subsamples ($v_0 \dots v_{15}$), generates $t\bar{t}$ MC pseudo-data, and fits 16 Sideband JCMs.
- **Stage C** ([Snakefile_bkg_syst_C.smk](Snakefile_bkg_syst_C.smk)):
  - `BKG_C`: Trains 16 FvT models on GPUs ([Snakefile_bkg_syst_C_2_train.smk](Snakefile_bkg_syst_C_2_train.smk)) and evaluates them on 3-tag collision data ([Snakefile_bkg_syst_C_3_evaluate.smk](Snakefile_bkg_syst_C_3_evaluate.smk)).
  - `BKG_C4`: Multi-subsample closure validation on `cmslpc` ([Snakefile_bkg_syst_C_4_closure.smk](Snakefile_bkg_syst_C_4_closure.smk)).
- **Stage F** ([Snakefile_bkg_syst_F.smk](Snakefile_bkg_syst_F.smk)):
  - `F.1`: Processes 3-tag data with 16 FvT variations ([Snakefile_bkg_syst_F_1_analysis.smk](Snakefile_bkg_syst_F_1_analysis.smk)).
  - `F.2`: Runs [runTwoStageClosure.py](../stats_analysis/runTwoStageClosure.py) across configured rebinnings, producing `hists_closure_*.pkl` ([Snakefile_bkg_syst_F_2_run_two_stage_closure.smk](Snakefile_bkg_syst_F_2_run_two_stage_closure.smk)).
  - `F.3`: Builds Combine datacards with background closure systematics and computes blinded expected limits, significance, and likelihood scans ([Snakefile_bkg_syst_F_3_stats.smk](Snakefile_bkg_syst_F_3_stats.smk)).
  - `F.4`: Runs unblinded pseudo-data interpretation using the 16-subsample average mixed data ([Snakefile_bkg_syst_F_4_stats_mixeddata.smk](Snakefile_bkg_syst_F_4_stats_mixeddata.smk)).

### Execution
```bash
# Production execution via roast:
bin/roast new --config coffea4bees/workflows/config/ttHbb_bkg_syst_Run2.yml --phases BKG_C,BKG_F --label ttHbb_bkg_syst
bin/roast checkout <id> --host cmslpc
bin/roast checkout <id> --host falcon
bin/roast submit <id> --step BKG_C     # GPU training & evaluation
bin/roast submit <id> --step BKG_C4    # CPU closure
bin/roast submit <id> --step BKG_F     # CPU two-stage closure & Combine stats
```

---

## 3. Full Systematics Pipeline (`full_syst`)

Integrates signal systematic variations with the `bkg_syst` closure models, validates nominal integrity and systematic cutflows, plots all shape variations, builds an HTML gallery, and runs the full Combine inference suite.

```mermaid
flowchart TD
    subgraph Inputs["Upstream Roast Dependencies"]
        StatOnly["Upstream Stat-Only Roast\n(histAll_nominal.coffea)"]
        BkgSyst["Upstream Bkg-Syst Roast\n(hists_closure_*.pkl)"]
    end

    subgraph StageF1["Stage F.1: Signal Systematics & Validation (cmslpc)"]
        Singlefiles["analysis_signal_systematics\n(Parallel Condor Jobs per Dataset/Era/Group)\n- others: Friend Weight Variations\n- jes: PyTorch Kinematic Shifts on 4b SR"]
        Merge["merge_signal_systematics\n(histAll_signals_syst.coffea)"]
        GateNom["check_nominal_signal_match\n(Strict Match Gate vs Stat-Only)"]
        Cutflow["cutflow_systematics_table\n(Yields vs known_Counts_systematics)"]

        Singlefiles --> Merge
        Merge --> GateNom
        Merge --> Cutflow
    end

    subgraph StageF2["Stage F.2: Datacards, Plots & Statistical Inference (cmslpc)"]
        Convert["convert_nominal_to_json_full_syst\nconvert_signal_syst_to_json_full_syst"]
        Datacard["make_combine_inputs_full_syst\n(Combine Signals + Bkg Closure + Nominal Shapes)"]
        Plots["plot_systematics_full_syst\n(Overlay Nominal vs Up/Down Shapes)"]
        Gallery["gallery_systematics_full_syst\n(Interactive index.html Gallery)"]

        CombineFit["CMS Combine Suite:\n- workspace\n- limits\n- significance\n- likelihood_scan\n- postfit\n- impacts\n- split_impacts"]

        Summary["stat_summary_full_syst\n(Master summary.html & summary.md)"]

        Convert --> Datacard
        Datacard --> Plots --> Gallery
        Datacard --> CombineFit --> Summary
    end

    subgraph Final["Remote Synchronization"]
        EOS["final_output\n(Deploy Results & Dashboards to CERNBox / EOS)"]
    end

    StatOnly --> StageF1
    StatOnly --> StageF2
    BkgSyst --> StageF2
    StageF1 --> StageF2
    StageF2 --> Final
```

### Key Stages & Quality Gates
- **Stage F.1** ([Snakefile_full_syst_1_analysis.smk](Snakefile_full_syst_1_analysis.smk)):
  1. `analysis_signal_systematics`: Runs Coffea processors by `(dataset, year, syst_group)` for `others` (weight variations) and `jes` (kinematic shifts evaluated with PyTorch models on 4b SR events). Production runs set the runner chunk size to `signal_syst_chunksize` (default `20000`, smaller than the analysis default) so every year is split into enough chunks to parallelize the `jes` variations; test runs keep `test_chunksize`.
  2. `merge_signal_systematics`: Combines outputs into `histAll_<label>_signals_syst.coffea`.
  3. `check_nominal_signal_match`: Verifies nominal signal distributions against the upstream stat-only baseline across variables, regions, and 4-tag selections (halts if discrepancy exceeds $10^{-4}$).
  4. `cutflow_systematics_table`: Compares SR yields for every nominal/up/down variation against canonical counts and writes HTML/YAML/TXT reports.
- **Stage F.2** ([Snakefile_full_syst_2_stats.smk](Snakefile_full_syst_2_stats.smk)):
  1. `make_combine_inputs_full_syst`: Combines nominal shapes, signal systematic variations, and `bkg_syst_file` with synchronized rebinning.
  2. `plot_systematics_full_syst` & `gallery_systematics_full_syst`: Runs [make_syst_plots.py](../plots/make_syst_plots.py) and [make_gallery.py](../../src/plotting/make_gallery.py) to produce shape comparison plots and an interactive `index.html`.
  3. Combine suite: `workspace`, `limits`, `significance`, `likelihood_scan`, `postfit`, `impacts`, and `split_impacts`.
  4. `stat_summary_full_syst` & `final_output`: Compiles `summary.html` / `summary.md` and deploys to CERNBox/EOS.

### Configuration Example (`config/ttHbb_full_syst_Run2.yml`)
```yaml
base:
  - coffea4bees/workflows/config/ttHbb_full_syst_base.yml
  - coffea4bees/workflows/config/base/run2.yml

label: "ttHbb_full_syst"
output_path: "output/ttHbb_full_syst/"
processor: "coffea4bees/analysis/processors/processor_ttHbb.py"

inputs:
  nominal_hists: "output/ttHbb_stat_only/PhaseF_1_analysis/histAll_ttHbb_stat_only.coffea"
  bkg_syst_file: "coffea4bees/stats_analysis/files/HIG-24-010/zz/hists_closure_3bDvTMix4bDvT_SvB_MA_ps_zz_rebin1.pkl"

signal_datasets:
  - "ttHbb"

syst_groups:
  - "others"
  - "jes"

rebin: 24
```

### Execution
```bash
# Production execution via roast (recommended):
bin/roast new --config coffea4bees/workflows/config/ttHbb_full_syst_Run2.yml --phases FULL_SYST --label ttHbb_full_syst
bin/roast checkout <id> --host cmslpc
bin/roast submit <id> --step FULL_SYST -n    # dry-run DAG
bin/roast submit <id> --step FULL_SYST       # execute detached in tmux

# Standalone Snakemake execution on cmslpc:
./run_container snakemake -s coffea4bees/workflows/Snakefile_full_syst_1_analysis.smk \
    --configfile coffea4bees/workflows/config/ttHbb_full_syst_Run2.yml --cores 4

./run_container snakemake -s coffea4bees/workflows/Snakefile_full_syst_2_stats.smk \
    --configfile coffea4bees/workflows/config/ttHbb_full_syst_Run2.yml --cores 4

./run_container snakemake -s coffea4bees/workflows/Snakefile_full_syst.smk \
    --configfile coffea4bees/workflows/config/ttHbb_full_syst_Run2.yml --cores 4
```

---

## 4. Summary Matrix

| Feature | Stat-Only (Nominal) | Background Systematics (`bkg_syst`) | Full Systematics (`full_syst`) |
| :--- | :--- | :--- | :--- |
| **Primary Goal** | Baseline selection & initial limit | Multijet background closure & transfer systematic | Final measurement with full systematics |
| **Master Snakefile** | [Snakefile_PhaseF.smk](Snakefile_PhaseF.smk) | [Snakefile_bkg_syst.smk](Snakefile_bkg_syst.smk) | [Snakefile_full_syst.smk](Snakefile_full_syst.smk) |
| **Roast Phases** | `B, C, C4, D, F` | `BKG_C, BKG_F` (or `BKG_AB, BKG_C, BKG_F`) | `FULL_SYST` |
| **Input Signals** | Nominal signal MC | N/A (background & MC pseudo-data) | Signal MC (`others` weights + `jes` shifts) |
| **Background Estimation** | Inclusive nominal FvT | 16 FvT models on 16 mixed-data subsamples | Upstream `hists_closure_*.pkl` from `bkg_syst` |
| **Quality Gates** | Cutflow agreement (`known_Counts`) | Closure $\chi^2$, bias, spurious signal tests | Nominal match gate ($10^{-4}$) & systematic cutflow |
| **Combine Datacard** | Nominal shapes only (`stat_only: true`) | Closure systematic shapes (`bkgsyst`) | Signal variations + closure systematics + nominal shapes |
| **Impacts & Nuisances** | None | Impacts on closure model | Full nuisance impacts & grouped split impacts |
