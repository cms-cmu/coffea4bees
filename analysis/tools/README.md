# Analysis Tools

Standalone utilities for friend-tree metadata management, cutflow formatting, SvB rebinning, overlap studies, and histogram inspection.

> **Agents:** Run all commands from the `barista/` root inside `./run_container` so `src/` and `coffea4bees/` are on `PYTHONPATH`.

## Friend Tree Utilities

### Collect Friend Tree Metadata

Merge multiple friend-tree JSON index files into a single metafile ([`collect_friend_meta.py`](collect_friend_meta.py)):

```bash
./run_container python -m coffea4bees.analysis.tools.collect_friend_meta \
  -i friend_part1.json friend_part2.json \
  -o friend_merged.json
```

Options:
- `-i`, `--input`: One or more input friend-tree JSON metafiles (required).
- `-o`, `--output`: Output merged metafile path (required).

### Verify Friend Tree Coverage

Check that a friend-tree index JSON covers all files and events in the target datasets ([`verify_friend_coverage.py`](verify_friend_coverage.py)):

```bash
./run_container python -m coffea4bees.analysis.tools.verify_friend_coverage \
  -f <friend_index.json> -m coffea4bees/metadata/datasets/ \
  -d data TTToHadronic -y UL18
```

### Recreate Friend Tree JSON

Rebuild a friend-tree JSON index from EOS files for a given dataset metadata file ([`recreate_friendtree_json.py`](recreate_friendtree_json.py); edit configuration variables inside the script before running).

## Cutflow & Normalization Utilities

### Make Cutflow Tables

Format cutflow counts from a `.coffea` output file into a summary table ([`make_cutflow_tables.py`](make_cutflow_tables.py)):

```bash
./run_container python coffea4bees/analysis/tools/make_cutflow_tables.py \
  -i output/hists.coffea -o cutflow.txt -e markdown
```

### Validate F1 Normalization

Verify `F1` normalization across datasets ([`validate_f1_normalization.py`](validate_f1_normalization.py)):

```bash
./run_container python coffea4bees/analysis/tools/validate_f1_normalization.py --help
```

## SvB Rebinning & Signal Extraction

- [`extract_unbinned_SR.py`](extract_unbinned_SR.py): Extract unbinned SR `(ps, weight, nSelJets)` arrays into an `.npz` file for SvB rebinning (`--friends`, `--year`, `--svb-key`, `--classifier-inputs`, `-o`, `-j`, `--sample-pattern`).
- [`rebin_SvB.py`](rebin_SvB.py): Derive flat variable binning from unbinned SR events (`-s`/`--sig-input`, `--friends`, `--classifier-inputs`, `--sample-pattern`, `--min-ps`, `--selection {inclusive,gt6}`, `-o`/`--output-plot`, `-j`/`--output-json`).

## Overlap Studies

Analyze output from `processor_overlap_study.py` and generate overlap plots ([`overlap_studies.py`](overlap_studies.py)):

```bash
./run_container python coffea4bees/analysis/tools/overlap_studies.py \
  output/overlap.coffea -o output/overlap_plots/
```

## Subpackages

- [hists/](hists/README.md): Histogram manipulation utilities (`group_hists_by_category.py`, `data_to_multijet.py`, `empty_clone.py`).
- [ikappa/](ikappa/README.md): Interactive Bokeh plotting server for kappa-framework coupling scans and histogram exploration.
