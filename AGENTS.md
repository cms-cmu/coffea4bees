# coffea4bees AGENTS.md

Maintained by the analysis team. Agents: follow this, and do not edit it unless a user explicitly asks you to.

Analysis-specific instructions for all AI agents working in `coffea4bees/` (CMS HH->4b and ttH->bb analyses).
The full `coffea4bees` map is in `../docs/agents/coffea4bees-map.md` (barista repo) and the tools catalogue is in `../docs/agents/tools.md`; read them first. Framework rules (including the no-new-plotting-code rule): `../AGENTS.md`.

## Repository Scope

`coffea4bees` (`gitlab.cern.ch/cms-cmu/coffea4bees`) is a **separate git repository** cloned inside `barista/coffea4bees/`. Commit and push changes from inside `coffea4bees/` independently of `barista`.

- Fix analysis logic in `coffea4bees/analysis/`, `coffea4bees/workflows/`, `coffea4bees/classifier/`, etc.
- If a root cause lies in the `barista` base library (`../src/`), fix it in `barista` without adding analysis-specific logic to `../src/`.

## Critical Physics Invariants

1. **Blinding & FvT Training Region:**
   Never inspect collision data or `mixeddata` 4b in the Signal Region (SR). Both nominal and `bkg_syst` FvT classifiers are trained **strictly in the Sideband (SB)**, never in the SR. Never claim a model is flawed because it was not trained in the SR.
2. **Phase C / Step C Complete Lifecycle:**
   Step `C` is two mandatory parts: (1) `C` (GPU NN training, friend-tree evaluation, ROC/loss summary) and (2) `C4` (CPU FvT data closure on `cmslpc` via `workflows/Snakefile_PhaseC_4_FvT_closure.smk`, producing closure plots and cutflow tables). Always run both; `C` without `C4` is incomplete.
3. **Jet Multiplicity Preselection:**
   Both HH4b and ttHbb require **>= 4 selected jets** (`nJet_selected >= 4`, `passJetMult`). **ttHbb does NOT require > 6 jets** — the `> 6` jets cut (`pass_nSelJets_gt6` / `fail_nSelJets_le6`) is only an optional sub-categorization, not the event preselection.

## Production Workflow Families (`workflows/workflows.yml`)

1. **Stat-Only (Nominal):** baseline selection, FvT background estimation, SvB evaluation, data/MC plots, stat-only Combine datacards (`--phases B,C,C4,D,F`, or from NanoAOD with `A`).
2. **Background Systematics (`bkg_syst`):** mixed-data subsamples, JCM calibration, 16 FvT GPU trainings, two-stage background closure (variance, bias, spurious signal), Combine inference (`--phases BKG_C,BKG_F` or `BKG_AB,BKG_C,BKG_F`).
3. **Full Systematics (`full_syst`):** combines signal systematic variations (`others` friend weights, `jes` kinematic shifts) with `bkg_syst` closure models (`--phases FULL_SYST`).

## Running Tests & Local CI

Run all test scripts inside the analysis container from the `barista` root directory:

```bash
./run_container bash coffea4bees/scripts/<script>.sh
```

Most scripts accept `--output-base DIR` (default: `output/`). Key scripts:
- `coffea4bees/scripts/analysis-test.sh` — Run 2 analysis processor test (data + TT backgrounds)
- `coffea4bees/scripts/analysis-test-Run3-2024.sh` — Run 3 2024 analysis processor test
- `coffea4bees/scripts/analysis-test-Run3-2025.sh` — Run 3 2025 analysis processor test
- `coffea4bees/scripts/analysis-signals-test.sh` — Signal samples test
- `coffea4bees/scripts/skimmer-test.sh` — Skimmer test (NanoAOD->PicoAOD)
- `coffea4bees/scripts/analysis-test-mixed.sh` — Mixed data analysis test
- `coffea4bees/scripts/code-plot-test.sh`, `coffea4bees/scripts/code-pourover-test.sh` — Plotting tests

Local CI emulation (from `coffea4bees/`):

```bash
source scripts/run-local-ci.sh NAME_OF_CI_JOB
```

## Topic Notes: Read Before Touching These Areas

- **TTbar estimation and cutflow:** `analysis/processors/ttbar-estimation.md`
- **MvD application to `mixeddata_all`:** `analysis/processors/apply_MvD.md`
- **Hemisphere mixing / synthetic datasets:** `hemisphere_mixing/README.md`
- **`tt+bb` sample stitching:** `skimmer/ttbb_stitching.md`
- **Phase E Run 2 mixed-data closure:** `workflows/docs/PhaseE_MixedData_Closure.md`
- **PourOver interactive plot viewer:** `plots/pourOver.md`
