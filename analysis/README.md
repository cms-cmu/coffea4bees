# Coffea4bees Analysis

Code to run Coffea analysis processors on skimmed `picoAOD` files, compute Jet Combinatoric Model (JCM) weights, emulate triggers, and validate cutflows.

> **Agents:** Run all commands from the parent `barista/` root inside `./run_container`. Both `HH4b` and `ttHbb` event preselections require `nJet_selected >= 4` (`passJetMult`).

## Prerequisites

Initialize a valid CMS grid proxy inside the container from the `barista/` root:

```bash
./run_container voms-proxy-init -voms cms -valid 192:00
```

## Directory Structure

- [helpers/](helpers/): Analysis-specific Python modules (event/object/candidate selection, event weights, histogram filling, JCM, FvT/SvB helpers, synthetic movement, top reconstruction).
- [jcm_tools/](jcm_tools/): Scripts and configs to compute and apply Jet Combinatoric Model (JCM) weights (`make_jcm_weights.py`, `jcm_model.py`).
- [metadata/](metadata/): Analysis YAML configs (e.g. `HH4b.yml`, `ttHbb_analysis_base.yml`, `object_selection_thresholds.yml`).
- [processors/](processors/): Coffea processors (e.g. `processor_HH4b.py`, `processor_ttHbb.py`, `processor_HH4b_resonant.py`).
- [scripts/](scripts/): Analysis-specific helper scripts (e.g. `analyze_hlt.py`).
- [tests/](tests/README.md): Cutflow regression tests, unit tests, and reference `known_Counts*.yml` files.
- [tools/](tools/README.md): Histogram and analysis utilities (`hists/`, `ikappa/`).
- [trigger_emulator/](trigger_emulator/): HLT trigger emulator and vectorized trigger scale-factor tools.

## Running an Analysis

`runner.py` lives in the `barista/` root directory. Run `--help` to see all CLI options:

```bash
./run_container python runner.py --help
```

Example test run with `processor_HH4b.py`:

```bash
./run_container python runner.py -t -o test.coffea \
  -d data TTToHadronic TTToSemiLeptonic TTTo2L2Nu \
  -p coffea4bees/analysis/processors/processor_HH4b.py \
  -y UL18 -op output/ -c coffea4bees/analysis/metadata/HH4b.yml
```

Or use the wrapper script:

```bash
./run_container bash coffea4bees/scripts/analysis-test.sh
```

The output file (e.g. `output/test.coffea`) stores histograms and cutflow dictionaries.

## Interactive Debugging

To inspect a NanoAOD or picoAOD file interactively in Python inside the container:

```python
from coffea.nanoevents import NanoEventsFactory, NanoAODSchema

fname = "root://xrootd-cms.infn.it//store/mc/RunIISummer20UL18NanoAODv9/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/NANOAODSIM/20UL18JMENano_106X_upgrade2018_realistic_v16_L1v1-v1/230000/9EEE27FD-7337-424F-9D7C-A5427A991D07.root"
events = NanoEventsFactory.from_root(fname, schemaclass=NanoAODSchema).events()
```
