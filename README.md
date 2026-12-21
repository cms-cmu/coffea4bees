# Coffea4bees

[![pipeline status](https://gitlab.cern.ch/cms-cmu/coffea4bees/badges/master/pipeline.svg)](https://gitlab.cern.ch/cms-cmu/coffea4bees/-/commits/master)

Analysis, skimming, machine learning, plotting, and Snakemake workflow automation for the CMS $HH \to 4b$ and $t\bar{t}H \to b\bar{b}$ analyses, built on top of the [barista](https://gitlab.cern.ch/cms-cmu/barista) framework (`src/`).

> **Agents:** `coffea4bees/` is a separate git repository cloned inside `barista/coffea4bees/`. Run all commands and `./run_container` invocations from the parent `barista/` root directory. Never inspect collision data or `mixeddata` 4b in the Signal Region (SR).

## Quickstart

1. Clone `barista` and `coffea4bees`:

```bash
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/barista.git
cd barista
git clone ssh://git@gitlab.cern.ch:7999/cms-cmu/coffea4bees.git
```

2. Inspect `runner.py` options from the `barista/` root inside the analysis container:

```bash
./run_container python runner.py --help
```

3. Run a local CI or test script (from `barista/`):

```bash
./run_container bash coffea4bees/scripts/analysis-test.sh
```

## Directory Overview

- [analysis/](analysis/README.md): Coffea processors, selection/weight helpers, JCM tools, trigger emulator, and cutflow/unit tests.
- [archive/](archive/): Archived datasets, plots, and skims from previous runs.
- [classifier/](classifier/): Machine learning models (CoReNet, FvT, SvB, MvD), training configs, and evaluation scripts.
- [examples/](examples/): Example scripts for analysis and metadata rescue.
- [hemisphere_mixing/](hemisphere_mixing/): Synthetic dataset generation via hemisphere mixing.
- [jet_clustering/](jet_clustering/): Jet clustering algorithms, studies, and synthetic data generation.
- [metadata/](metadata/README.md): Central metadata configurations for datasets, cross-sections, triggers, luminosities, friend trees, and ML weights.
- [plots/](plots/): Plotting scripts, styles, and metadata for visualizations.
- [scripts/](scripts/): Shell scripts for running, testing, and automating analysis jobs.
- [skimmer/](skimmer/README.md): Processors and tools for filtering NanoAOD files and saving skimmed picoAOD files.
- [stats_analysis/](stats_analysis/): Statistical analysis scripts and Combine framework integration.
- [tests/](tests/): Unified unit test runner (`run_unit_tests.py`) and plotting tests.
- [trigger_studies/](trigger_studies/): Trigger efficiency and scale-factor studies.
- [workflows/](workflows/): Snakemake workflows (`Snakefile_*.smk`) and production configs (`workflows.yml`).

## Metadata & Dataset Structure

The `metadata/` directory centralizes definitions to support unified execution across Run 2 and Run 3:

- **Unified Datasets (`metadata/datasets/`):** Contains data and MC dataset YAML files (e.g. `TT.yml`, `GluGluToHHTo4B.yml`, `data.yml`). Cross-sections (`xs`) are defined as run-dependent dictionaries (`Run2` and `Run3`, with placeholder `1` if a dataset only applies to one Run). Older definitions live in `metadata/datasets/archive/`.
- **Friend Trees & Trigger Weights (`metadata/friends/`):** Contains friend tree configurations (`friends_HH4b.yml`, `friends_empty.yml`) and active JSON lookups. Legacy friend trees live in `metadata/friends/archive/`.

See [metadata/README.md](metadata/README.md) for details.
