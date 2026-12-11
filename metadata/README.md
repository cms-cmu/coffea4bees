# Metadata

Centralized dataset definitions, trigger lists, luminosities, friend-tree mappings, and ML/calibration weights for `coffea4bees`.

## Directory Structure

- **`datasets/`**: Active dataset definition YAML files (e.g. `TT.yml`, `data.yml`, `GluGluToHHTo4B.yml`, `VBFHHTo4B.yml`, `ttHbb.yml`, `ZH4b.yml`, `ZZ4b.yml`, `mixeddata_4b.yml`) and classifier input JSON manifests.
  - **Cross-Section Format (`xs`)**: To support multi-run execution without key collisions, datasets define cross-sections as a run-dependent mapping:
    ```yaml
    xs:
      Run2: <run2_cross_section>
      Run3: <run3_cross_section>
    ```
    If a dataset only exists in one Run, the other Run defaults to placeholder `1`.
  - **`datasets/archive/`**: Archived dataset definitions (`HIG-24-010/`, `Run2_2024_v1/`, `Run2_2024_v2/`, `Run3_archive/`, `datasets_eval_run3_fullcov/`).
- **`datasets_ci/`**: Lightweight dataset configs used in CI jobs.
- **`friends/`**: Friend-tree configs (`friends_HH4b.yml`, `friends_ttHbb.yml`, `friends_ttHbb_Run3.yml`, `friends_ZX4b.yml`, `friends_empty.yml`, `friends_HH4b_none.yml`) and active trigger-weight / classifier friend JSON lookups (`trigweights_Run2_v2.json`, `trigweights_Run3_v7.json`, `data_SvBfriend.json`, etc.). Legacy friend-tree JSONs live in `friends/archive/`.
- **`weights/`**: Scale-factor and model weight configs (`weights_HH4b.yml`, `weights_ttHbb.yml`, etc.), `JCM/` weight tables, `btagSF_calibration/`, and [`pytorch_models/`](weights/pytorch_models/README.md).
- **`triggers_HH4b.yml`** & **`boosted_triggers_HH4b.yml`**: Trigger path definitions per year/era.
- **`luminosities_HH4b.yml`**: Integrated luminosity values per year/era.
- **`storage_remaps_cmu_run2.yml`** & **`storage_remaps_cmu_run3.yml`**: Storage prefix remappings for CMU EOS.

## Dataset Versions & Canonical Metadata

- **Run 2 (Canonical):** `2024_v2` picoAODs with unified schema, updated trigger weights, and JCM configurations.
- **Run 3 (Canonical):** Consolidated into 500k-event chunks under `/store/user/<user>/XX4b/Run3_nanov12/`.
- **Legacy pre-Nov 2023 files:** Older productions (e.g. `20231115/` and `ULTrig/` on EOS) were produced with the legacy framework and are archived.
