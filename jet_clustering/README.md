# Jet Declustering (Synthetic Datasets)

## Physics Motivation

Jet declustering is a data-driven technique to create synthetic background samples for the HH → 4b analysis. It is complementary to [hemisphere mixing](../hemisphere_mixing/README.md): hemisphere mixing swaps whole hemispheres, while declustering re-generates the *internal splitting kinematics* of the jets.

QCD multi-jet final-state jets are built from approximately independent $1 \to 2$ parton splittings whose opening angle, momentum sharing, and sub-jet masses depend on the splitting's own scale ($p_T$, flavor) rather than the rest of the event. Re-sampling each splitting in a 4b event's clustering tree from an inclusive splitting library preserves per-splitting QCD behavior while washing out the inter-jet di-Higgs mass correlations.

### Procedure

1. **Cluster**: Run exclusive $k_T$-like clustering (`clustering.py`, `get_min_indicies_numba_core`) on candidate jets to reconstruct the binary splitting tree and compute splitting variables (`declustering.py`, `compute_decluster_variables`).
2. **Build PDFs**: Histogram splitting variables binned in combined jet $p_T$ and grouped by splitting type (`get_splitting_name()`), then distill into `clustering_pdfs_vs_pT_{era}.yml`.
3. **Decluster**: Walk each event's splitting tree top-down, sample fresh splitting kinematics from the PDFs (`decluster_combined_jets`, `make_synthetic_event` seeded by `declustering_rand_seed`), and boost/rotate back to the lab frame.

### Splitting Variables & Types

Defined in the frame where the combined jet is boosted to $p_z = 0$:

| Variable | Description |
| :--- | :--- |
| `zA` | Longitudinal momentum fraction carried by `part_A` |
| `thetaA` | Opening angle of `part_A` relative to the combined jet |
| `mA`, `mB` | Invariant masses of the children (`rhoA = mA/ptA`, `rhoB = mB/ptB`) |
| `decay_phi` | Azimuthal orientation of the decay plane |
| `abs_eta` | $|\eta|$ of the combined jet |

Splittings are grouped by flavor/multiplicity (`b` = b-tagged, `j` = light): low-multiplicity nodes keep explicit flavor counts (e.g. `1b0j/1b0j`), while higher-multiplicity nodes collapse to `nA/nB` (e.g. `3/2`, `X/X` for $\ge 5$). Output jets require $\Delta R > \text{dr\_threshold}$ (default `0.4`, resampled on failure) and special handling for b-jets below `b_pt_threshold` (default `40` GeV).

---

## Implementation

### Step 1: Cluster (Learn Splittings)

- **Processor**: [processor_cluster_4b.py](../analysis/processors/processor_cluster_4b.py)
- **Workflow**: Stage D.1, [Snakefile_DeClustered_1_cluster.smk](../workflows/Snakefile_DeClustered_1_cluster.smk) (CI slice: [synthetic-dataset-cluster.sh](../scripts/synthetic-dataset-cluster.sh))
- **Config**: [cluster_4b_Run3.yml](../analysis/metadata/cluster_4b_Run3.yml)

```bash
bin/roast submit <id> --step DeClustered --targets all_D1
```

### Step 1b: Make Clustering PDFs

- **Tool**: [make_jet_splitting_PDFs.py](make_jet_splitting_PDFs.py)

```bash
python jet_clustering/make_jet_splitting_PDFs.py \
    output/.../synthetic_datasets_Run3_nott.coffea \
    -o jet_clustering/jet-splitting-PDFs-00-11-01/ \
    --years Run3
```

### Step 2: Decluster (Create Synthetic Dataset)

- **Processor**: [make_declustered_data_4b.py](../skimmer/processor/make_declustered_data_4b.py) (`DeClusterer`)
- **Workflow**: Stage D.3, [Snakefile_DeClustered_3_decluster.smk](../workflows/Snakefile_DeClustered_3_decluster.smk) (CI slices: [synthetic-dataset-make-dataset.sh](../scripts/synthetic-dataset-make-dataset.sh), [synthetic-dataset-make-dataset-Run3.sh](../scripts/synthetic-dataset-make-dataset-Run3.sh))
- **Config**: [declustering_Run3.yml](../skimmer/metadata/declustering_Run3.yml)

```bash
bin/roast submit <id> --step DeClustered --targets all_D3
```

### Step 3: Analyze

- **Processor**: [processor_HH4b.py](../analysis/processors/processor_HH4b.py)
- **Workflow**: Stage D.4, [Snakefile_DeClustered_4_validate.smk](../workflows/Snakefile_DeClustered_4_validate.smk) (CI slices: [synthetic-dataset-analyze.sh](../scripts/synthetic-dataset-analyze.sh), [synthetic-dataset-analyze-Run3.sh](../scripts/synthetic-dataset-analyze-Run3.sh))
- **Config**: [HH4b_mixed_data_new.yml](../analysis/metadata/HH4b_mixed_data_new.yml)

```bash
bin/roast submit <id> --step DeClustered --targets all_D4
```

---

## End-to-End Snakemake Workflow (`roast`)

[Snakefile_DeClustered.smk](../workflows/Snakefile_DeClustered.smk) (config [declustered_run3.yml](../workflows/config/declustered_run3.yml)) orchestrates D.1–D.5:

```text
fetch upstream hists
D.1 cluster (x year, condor) -> merge
D.2 make PDFs -> publish to <publish_base>/pdfs/
D.3 decluster (x seed x year, condor) -> registry per seed -> dataset YAML -> <publish_base>/handoff/
D.4 synthetic hists (x year, upstream non-tight B.1 config) + upstream data/ttbar -> cutflow
D.5 monitoring: synthetic vs 4b-data plots, cutflow page, PDF sampling-test gallery
```

```bash
bin/roast new --config coffea4bees/workflows/config/declustered_run3.yml --label declustered_run3 \
    --step cmslpc:coffea4bees/workflows/Snakefile_DeClustered.smk
bin/roast submit <id> --step DeClustered --targets all_D1     # or all_D2 ... all_D5
```

> **Agents:** Keep `declustering.n_seeds: N` contiguous from `0` (`0..N-1`); `runner.py` expands `seedXXX` over `range(nSamples)`. D.2 publishes PDFs to EOS so D.3 Condor workers read them via `fsspec` (writing into the checkout fails because the Dask worker tarball is taken during D.1).

---

## Reference: Unit Tests & Debugging

### Unit Tests
Run from `coffea4bees/`:
```bash
python -m unittest jet_clustering.tests.test_clustering.clusteringTestCase
python -m unittest jet_clustering.tests.test_clustering.clusteringTestCase.test_synthetic_datasets_bbjjets
```

### Compare Synthetic and Nominal Datasets
```bash
python jet_clustering/compare_datasets.py \
    --combine_input_files output/histData.coffea output/test_synthetic_data_seedXXX.coffea \
    -o analysis/plots_synthetic_datasets_all_00-07-02-wPSData \
    -m analysis/metadata/plotsSyntheticVsData2.yml
```

### Debug Splittings
```bash
python jet_clustering/splitting_comparison_plots.py \
    output/test_synthetic_datasets_4j_and_5j.coffea \
    -o jet_clustering/jet-splitting-PDFs-00-02-00/comparison

# Requires processor_cluster_4b.py run with cluster_and_decluster.yml
python jet_clustering/check_reclusted_splittings.py \
    output/test_synthetic_datasets_4j_and_5j.coffea \
    -o jet_clustering/jet-splitting-PDFs-00-02-00/reclustering
```
