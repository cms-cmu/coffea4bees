# Coffea4bees Analysis Tests

Cutflow regression tests, reference count files (`known_Counts*.yml`), and unit tests for analysis helpers.

> **Agents:** Run all test commands from the `barista/` root inside `./run_container`. `cutflow_test.py` and `dumpCutFlow.py` add the `barista/` root to `sys.path` automatically so `src/` modules deserialize cleanly.

## Cutflow Regression Tests

Run [`cutflow_test.py`](cutflow_test.py) against a `.coffea` output file and a reference YAML:

```bash
./run_container python coffea4bees/analysis/tests/cutflow_test.py \
  --inputFile output/test.coffea \
  --knownCounts coffea4bees/analysis/tests/known_Counts.yml
```

For full Run 2 (`histAll.coffea`):

```bash
./run_container python coffea4bees/analysis/tests/cutflow_test.py \
  --inputFile output/histAll.coffea \
  --knownCounts coffea4bees/analysis/tests/histAllCounts.yml
```

CLI options (defined in [`parser.py`](parser.py)):
- `-i`, `--inputFile`: Input `.coffea` file to test.
- `-c`, `--knownCounts`: Reference YAML file with expected cutflow counts.
- `-e`, `--error_threshold`: Allowed relative difference (default: `0.001`).

You can also run cutflow checks via the wrapper script `coffea4bees/scripts/run-cutflow.sh` (e.g. `coffea4bees/scripts/analysis-cutflow.sh`).

## Updating Reference Cutflow Counts

Use [`dumpCutFlow.py`](dumpCutFlow.py) to export cutflow counts from a `.coffea` file to YAML:

```bash
./run_container python coffea4bees/analysis/tests/dumpCutFlow.py \
  --inputFile output/histAll.coffea \
  --outputFile coffea4bees/analysis/tests/histAllCounts.yml
```

CLI options:
- `-i`, `--inputFile`: Input `.coffea` file (default: `hists.pkl`).
- `-o`, `--outputFile`: Output YAML file (default: `knownCounts.yml`).
- `-c`, `--cut_list`: Space-separated cut names to dump (default: `passJetMult passPreSel passDiJetMass SR SB`).

## Unit Tests

Run all unit test suites across `coffea4bees` (including `analysis/tests/` modules such as `topCand_test.py`, `quadjet_test.py`, `quadjet_ttHbb_test.py`, `test_trigger_emulator.py`, `test_vectorized_trigger_sf.py`, `test_blinding_mask.py`, `test_jcm_fnjetr_loader.py`, `test_jcm_root_regression.py`, and `test_pseudotagweights_fvt_mc.py`):

```bash
./run_container python coffea4bees/tests/run_unit_tests.py
```
