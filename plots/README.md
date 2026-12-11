# Coffea4bees Plots

## Batch Plotting

Given a histogram file `output/hists.coffea`, run [makePlots.py](makePlots.py) from `coffea4bees/`:

```bash
python plots/makePlots.py output/hists.coffea -o testPlotsNew
```

## Interactive Plotting

Launch [iPlot.py](iPlot.py) in interactive mode:

```bash
python -i plots/iPlot.py output/hists.coffea -o testPlotsNew
```

List built-in examples or available variables:
```python
>>> examples()
>>> ls()
```

### 1D Examples
```python
>>> plot("SvB_MA.ps_hh", doRatio=1, debug=True, region="SR", cut="passPreSel", rebin=1, rlim=[0, 2], norm=1)
>>> plot("SvB_MA_ps_zh", cut="passPreSel", region="SB", doRatio=True, debug=True, ylabel="Entries", norm=False, legend=True, rebin=5, yscale="log")
```

### 2D Examples
```python
>>> plot2d("quadJet_min_dr.lead_vs_subl_m", process="TTToHadronic", region=sum, cut="passPreSel")
>>> plot2d("quadJet_min_dr.lead_vs_subl_m", process="TTToHadronic", region=sum, cut="passPreSel", full=3)
```

### Same Process Across Cuts or Regions
```python
>>> plot("canJet0.pt", region="SR", cut=["passSvB", "failSvB"], process="data")
>>> plot("canJet0.pt", region=["SB", "SR"], cut="passSvB", process="data")
```

### Different Processes
```python
>>> plot("v4j.mass", region="SR", cut="passPreSel", process="data", norm=1)
>>> plot("v4j.mass", region="SR", cut="passPreSel", process=["TTTo2L2Nu", "data"], norm=1)
```

### Same Process Across Two Input Files
```bash
python -i plots/iPlot.py output/histAll_file1.coffea output/histAll_file2.coffea -l file1 file2
```
```python
>>> plot("canJet0.pt", region="SR", cut="passPreSel", process="data")
```

### Different Processes Across Input Files

When comparing two input files whose histograms have different axes (e.g. different tags), define each process in a metadata YAML (for example `-m plots/metadata/plotsAll_lowpt.yml`; `TODO(verify)`: `plotsAll_lowpt_TMP.yml` from older docs is not present in `plots/metadata/`) and match processes to input files by order:

```bash
python -i plots/iPlot.py output/histNominal.coffea output/histLowpt.coffea -l Nominal Lowpt -m plots/metadata/plotsAll_lowpt.yml
```

```yaml
hists:
  data_nominal:
    process: data
    tag: fourTag
    label: Four-tag data
    edgecolor: k
    fillcolor: k

  data_lowpt:
    process: data
    tag: lowpt_fourTag
    label: Low-pt four-tag data
    edgecolor: r
    fillcolor: r
```

```python
>>> plot("v4j.mass", process=["data_nominal", "data_lowpt"], region="SB", doRatio=True)
```
