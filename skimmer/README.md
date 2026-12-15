# Coffea4bees Skimmer

Processors, configs, and utilities to skim NanoAOD files into `picoAOD` files, stitch $t\bar{t}b\bar{b}$ samples, and verify skim completeness.

> **Agents:** Run all commands from the `barista/` root inside `./run_container`. `runner.py` lives in `barista/`.

## Prerequisites

Initialize a valid CMS grid proxy inside the container from `barista/`:

```bash
./run_container voms-proxy-init -voms cms -valid 192:00
```

## Directory Structure

- [processor/](processor/): Skimmer processors (e.g. `skimmer_4b.py`, `skimmer_4b_boosted.py`, `skimmer_truth.py`, `make_mixed_data.py`, `make_declustered_data_4b.py`, `stitch_ttbb.py`, `sub_sample_MC.py`).
- [metadata/](metadata/): Skimmer YAML configs (e.g. `HH4b.yml`, `HH4b_boosted.yml`, `mixeddata.yml`, `stitch_ttbb.yml`).
- [tools/](tools/): Post-skim and $t\bar{t}b\bar{b}$ stitching utilities (`make_stitched_dataset.py`, `ttbb_stitch_factors.py`, `ttbb_stitch_verify.py`, `trim_friend_branches.py`).
- [tests/](tests/): Skimmer tests (`ttbb_stitch_test.py`).
- [`ttbb_stitching.md`](ttbb_stitching.md): Notes on $t\bar{t}b\bar{b}$ sample stitching.

## Running the Skimmer

Inspect all `runner.py` options:

```bash
./run_container python runner.py --help
```

Example test run with `skimmer_4b.py`:

```bash
./run_container python runner.py -s \
  -p coffea4bees/skimmer/processor/skimmer_4b.py \
  -c coffea4bees/skimmer/metadata/HH4b.yml \
  -y UL18 -d TTTo2L2Nu -t
```

Or run the skimmer CI test script:

```bash
./run_container bash coffea4bees/scripts/skimmer-test.sh
```

By default, test outputs are written under `output/skimmer_test/` (or the `base_path` configured in the skimmer YAML).

## Post-Skim Verification & Dataset Merging

All verification and merging tools live in `src/tools/` (run from `barista/` root):

### Query DAS Info

```bash
./run_container python src/tools/get_das_info.py \
  -d coffea4bees/metadata/datasets/data.yml \
  -o coffea4bees/skimmer/metadata/
```

### Check Event Counts

Compare skimmed event counts against dataset metadata:

```bash
./run_container python src/tools/check_event_counts.py \
  -f coffea4bees/skimmer/metadata/picoaod_datasets_data_2023_BPix.yml \
  -m coffea4bees/metadata/datasets/
```

### Check Lumi Sections

Compare processed lumi sections against a golden JSON in `src/data/goldenJSON/`:

```bash
./run_container python src/tools/check_lumi_sections.py \
  -j src/data/goldenJSON/Cert_Collisions2023_366442_370790_Golden.json \
  -y coffea4bees/skimmer/metadata/picoaod_datasets_data_2023_BPix.yml
```

### Merge Skim Outputs into Dataset Metadata

```bash
./run_container python src/tools/merge_yaml_datasets.py \
  -m coffea4bees/metadata/datasets/data.yml \
  -o datasets_merged.yml \
  -f coffea4bees/skimmer/metadata/picoaod_datasets_*.yml
```
