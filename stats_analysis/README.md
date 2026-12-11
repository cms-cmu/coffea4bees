# Coffea4bees Statistical Analysis

The statistical analysis uses [coffea](https://coffeateam.github.io/coffea/) to convert analysis histograms into JSON, and [ROOT](https://root.cern/) + [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/latest/) (via `./run_container combine` from the `barista` root) for ROOT conversion, rebinning, closure fits, and datacard limits.

## Combine Container

Run Combine or ROOT scripts from the `barista` root via:
```bash
./run_container combine combine --help
```

## Convert Histograms to JSON

From `coffea4bees/stats_analysis/` inside the coffea environment, run [convert_hist_to_json.py](convert_hist_to_json.py):
```bash
python convert_hist_to_json.py -o histos/histAll.json -i ../output/histAll.coffea
```

## Convert JSON to ROOT (for Combine)

From `coffea4bees/` (adjusting `./run_container` path to `../run_container`), run [convert_json_to_root.py](convert_json_to_root.py):
```bash
../run_container combine python3 stats_analysis/convert_json_to_root.py \
    --histos SvB_MA.ps_hh SvB.ps_hh \
    -f histos/histAll.json \
    -o stats_analysis/datacards/
```

## Variable Binning

Run [make_variable_binning.py](make_variable_binning.py) (`-i` accepts JSON or ROOT; output is a ROOT file):
```bash
../run_container combine python3 stats_analysis/make_variable_binning.py \
    -i output/test_coffea4bees/histAll.json \
    -t 10 \
    -o stats_analysis/tmp/histAll_rebinned.root
```

## Two-Stage Closure (`m4j`)

Run [runTwoStageClosure.py](runTwoStageClosure.py) from the `barista` root (or adjust `./run_container` path):
```bash
for var_type in m4j_zz m4j_zh m4j_hh; do
    ./run_container combine python3 coffea4bees/stats_analysis/runTwoStageClosure.py \
        --var "$var_type" \
        --classifier SvB \
        --m4j_xmin 230 --m4j_xmax 1200 \
        --rebin 16 \
        --outputPath coffea4bees/stats_analysis/sysana/histsLocalResonance \
        --input_file_data3b output/sysana/histMixedBkg_data_3b_for_mixed_kfold.root \
        --input_file_TT     output/sysana/histMixedBkg_TT.root \
        --input_file_mix    output/sysana/histMixedData.root \
        --input_file_sig    output/sysana/histSignal_UL.root \
        --use_kfold
done
```
