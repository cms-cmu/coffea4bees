# MvD Classifier — Training & Evaluation Workflow

MvD (Mixed vs Detector) is the classifier used to reweight hemisphere-mixed `mixeddata_all` events to look like real detector 4b data, as an alternative to FvT.

For details on how MvD is applied in the analysis processor, see [apply_MvD.md](../../../../../analysis/processors/apply_MvD.md).

## Classification Task

The classifier distinguishes three classes of **fourTag** events (defined in [MvD.py](../../../dataset/HCR/MvD.py)):

| Label | Source | Selection |
| :--- | :--- | :--- |
| `mix4` | `mixeddata_all` | `(SB \| SR) & fourTag` |
| `d4` | detector data | `(SB \| SR) & fourTag & ~(SR & fourTag) & passHLT` (SR 4b blinded) |
| `t4` | ttbar MC | `(SB \| SR) & fourTag & passHLT` |

**Weight formula** (applied at analysis time to `mixeddata_all` `fourTag` events):
```text
MvD = (p_d4 - p_t4) / p_mix4
```

## Model Architecture

Uses **[CoReNet](https://github.com/cms-cmu/CoReNet)** (Combinatorial Residual Network), configured via `coffea4bees/classifier/config/corenet/HH4b.yml` (passed with `--network`) with input branch settings in [HCR.py](../../../../../../src/classifier/config/setting/HCR.py):
- **CanJet** (4 jets, role `b`): `pt, eta, phi, mass` (plus any extra per-jet features configured via `InputBranch.feature_CanJet`, synced automatically by `resolve_corenet_spec()`)
- **NotCanJet** (up to 8 jets, role `other`): `pt, eta, phi, mass, isSelJet`
- **Ancillary (`event`)**: `year` (or one-hot `year_*`), `nSelJets`, `xW`, `xbW`

## Training (`train.yml`)

Configured in [train.yml](train.yml):
- **Dataset module:** `HCR.MvD.TrainBaseline`
  - Metadata: `coffea4bees/metadata/datasets_HH4b_Run3/archive/datasets_HH4b_Run3_2025_Run3_skims`
  - Data sources: `mixed_all` (`mix4`), `detector` (`d4`), plus ttbar-labeled files (`t4`)
  - Classifier inputs: `coffea4bees/metadata/datasets_HH4b_Run3/classifier_inputs_MvD_Run3.json@@HCR_input`
- **JCM weight** (applied to `mixed_all` only; 12 entries indexed by `nSelJets` starting at 4, applied to `fourTag` events unlike FvT which applies JCM to `threeTag`):
  - `train.yml` references `coffea4bees/analysis/weights/JCM/Run3_MvD/jetCombinatoricModel_SB_.yml@@JCM_weights` (`TODO(verify)`: the file in this repo is at [jetCombinatoricModel_SB_.yml](../../../../../metadata/weights/JCM/Run3_MvD/jetCombinatoricModel_SB_.yml); production roasts override this via handoff)
- **Model module:** `HCR.MvD.baseline.Train`
  - 3 kfolds, seed `MvD random`, offset `0`
  - Training: `FixedStep`, 20 epochs, `bs_init: 1024`
  - Fine-tuning: `FinetuneStep`, 1 epoch, `bs_init: 16384`
- **Output:** `{model}` (path provided via template parameter)

## Evaluation (`evaluate.yml`)

Configured in [evaluate.yml](evaluate.yml):
- **Dataset module:** `HCR.MvD.Eval` (same metadata/inputs as training; sources `detector`, `mixed_all`; no JCM weight at eval time)
- **Model module:** `HCR.MvD.baseline.Eval` (evaluates `Final` checkpoint from `{model}/result.json`)
- **Post-processing:** `kfold.Merge` (`--name MvD`, `--step 100000`, `--workers 5`, `--clean`)
- **Output:** `{MvD}` — registered in [friends_HH4b.yml](../../../../../metadata/friends/friends_HH4b.yml) as:
  ```yaml
  MvD: root://cmseos.fnal.gov//store/user/<user>/HH4b_Run3_MvDladder_c6norawF_30x/friend/MvD/result.json@@analysis.0.merged
  ```

## Running the Workflow

### Production (Recommended): `bin/roast` + `Snakefile_MvD.smk`
The full MvD pipeline (inputs, training, closure, SvB, analysis) is orchestrated by [Snakefile_MvD.smk](../../../../../workflows/Snakefile_MvD.smk) and [mvd_run3.yml](../../../../../workflows/config/mvd_run3.yml):
```bash
bin/roast new --config coffea4bees/workflows/config/mvd_run3.yml --step cmslpc:coffea4bees/workflows/Snakefile_MvD.smk --label mvd_run3
```

### Standalone Snakemake Classifier Pipeline
Using [src/classifier/workflow/Snakefile](../../../../../../src/classifier/workflow/Snakefile) with [workflow_config.yml](workflow_config.yml) on a GPU node (`falcon` or `bridges2`):
```bash
./run_container snakemake -s src/classifier/workflow/Snakefile \
    --configfile coffea4bees/classifier/config/workflows/HH4b_Run3/MvD/workflow_config.yml \
    --cores 4
```

### Direct Classifier CLI (`src.classifier.task.main`)
Inside the classifier container on a GPU node:
```bash
# Training
./run_container classifier python -m src.classifier.task.main \
    template "model: <output_model_path>" coffea4bees/classifier/config/workflows/HH4b_Run3/MvD/train.yml \
    -from coffea4bees/classifier/config/workflows/HH4b_Run3/common.yml

# Evaluation
./run_container classifier python -m src.classifier.task.main \
    template "{model: <output_model_path>, MvD: <output_friend_path>}" coffea4bees/classifier/config/workflows/HH4b_Run3/MvD/evaluate.yml \
    -from coffea4bees/classifier/config/workflows/HH4b_Run3/common.yml
```

## Key Code Locations

| Component | File |
| :--- | :--- |
| Dataset config (MvD) | [MvD.py](../../../dataset/HCR/MvD.py) |
| JCM weight application | [fit.py](../../../../../classifier/compatibility/JCM/fit.py) |
| JCM weight table | [jetCombinatoricModel_SB_.yml](../../../../../metadata/weights/JCM/Run3_MvD/jetCombinatoricModel_SB_.yml) |
| Classifier input settings | [HCR.py](../../../../../../src/classifier/config/setting/HCR.py) |
| Analysis application | [event_weights.py](../../../../../analysis/helpers/event_weights.py) |
| Analysis config example | [HH4b_MvD.yml](../../../../../analysis/metadata/HH4b_MvD.yml) |
