# Histogram Tools

Utilities for manipulating `.coffea` / `hist.Hist` collections.

> **Agents:** Run all commands from the `barista/` root inside `./run_container`.

## Group Hists by Category

Group histograms based on their category axes and save into separate files ([`group_hists_by_category.py`](group_hists_by_category.py)):

```bash
./run_container python -m coffea4bees.analysis.tools.hists.group_hists_by_category -f INPUT OUTPUT
```

Options:
- `-f INPUT OUTPUT`, `--hist-files INPUT OUTPUT`: Path to input and output hist files.

## Copy Data to Multijet

Reweighted 3b data are used as the 4b multijet background model. To make them compatible with the plotting tools, copy histograms under `{process: data, tag: 3}` to `{process: QCD Multijet, tag: 4}` ([`data_to_multijet.py`](data_to_multijet.py)):

```bash
./run_container python -m coffea4bees.analysis.tools.hists.data_to_multijet \
  -f INPUT OUTPUT -p DATA MULTIJET
```

Options:
- `-f INPUT OUTPUT`, `--hist-files INPUT OUTPUT`: Path to input and output hist files.
- `-p DATA MULTIJET`, `--processes DATA MULTIJET`: Name of data and multijet processes.
- `--process-axis PROCESS_AXIS`: Name of process axis (default: `process`).
- `--tag-axis TAG_AXIS`: Name of tag axis (default: `tag`).

## Clone Empty Hists

Create an empty histogram file preserving the exact axes and storage types of an input hist file ([`empty_clone.py`](empty_clone.py)):

```bash
./run_container python -m coffea4bees.analysis.tools.hists.empty_clone -f INPUT OUTPUT
```

Options:
- `-f INPUT OUTPUT`, `--hist-files INPUT OUTPUT`: Path to input and output hist files.
