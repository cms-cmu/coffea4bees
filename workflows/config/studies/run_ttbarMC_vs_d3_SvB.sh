#!/bin/bash
# SvB (and FvT) version of the "ttbar MC vs ttbar prediction from 3b data" plots for a stat-only roast.
# Phase C4 makes plots_ttbar_MC_vs_d3 / plots_ttbar3b_MC_vs_d3 before SvB exists, so this reruns the ttbar MC
# with the nominal FvT model evaluated on the fly and the SvB_MA friend, merges it with Phase F's
# TTbar{3,4}b_from_d3 histograms and replots. Run on cmslpc, from the roast checkout (<...>/<roast_id>/barista),
# after Phases C, D and F are done, with the files below overlaid into the checkout (they are not in its pinned SHA):
#   coffea4bees/analysis/processors/processor_ttHbb_ttbarMC_FvT.py
#   coffea4bees/analysis/helpers/classifier/HCR.py                 (passLeptonVeto ancillary feature)
#   coffea4bees/plots/metadata/plotsTTbar_MCvsFromD3_withFvT.yml, plotsTTbar3b_MCvsFromD3_withFvT.yml
#   coffea4bees/workflows/config/studies/ttHbb_20261209_leptonFvT_ttbarMC_FvT_SvB.yml
# Usage: run_ttbarMC_vs_d3_SvB.sh [study_yml]
set -eu
STUDY=${1:-coffea4bees/workflows/config/studies/ttHbb_20261209_leptonFvT_ttbarMC_FvT_SvB.yml}
ROAST_OUT=output/ttHbb            # Phase outputs of this checkout
OUT=output/ttbarMC_FvT_SvB
mkdir -p $OUT/singlefiles $OUT/logs
for ds in TTToHadronic_stitched TTToSemiLeptonic_stitched TTTo2L2Nu_stitched; do
  for yr in UL16_preVFP UL16_postVFP UL17 UL18; do
    f=$OUT/singlefiles/hist__${ds}__${yr}.coffea
    [ -s $f ] && continue
    ./run_container python runner.py $STUDY --datasets $ds --years $yr --condor \
        --output-path $OUT/singlefiles/ --output hist__${ds}__${yr}.coffea > $OUT/logs/${ds}_${yr}.log 2>&1
  done
done
./run_container python src/tools/merge_coffea_files.py -f $OUT/singlefiles/hist__*.coffea -o $OUT/hist_ttbarMC.coffea
./run_container python src/tools/merge_coffea_files.py -f $OUT/hist_ttbarMC.coffea $ROAST_OUT/PhaseF_1_analysis/histAll_ttHbb.coffea \
    -o $OUT/histAll_ttbarMC_vs_d3.coffea
ONLY="FvT.FvT FvT.FvT_l FvT.pt FvT.pd4 FvT.pd3 FvT.pt4 FvT.pt3 FvT.pm4 FvT.pm3 FvT.d3_to_t4 FvT.d3_to_t3 SvB_MA.ps SvB_MA.ps_ttHbb SvB_MA.ps_ttHbb_gt6 SvB_MA.ptt SvB_MA.tt_vs_mj selJets.n hT"
D=$ROAST_OUT/PhaseC_4_FvT_closure
for v in ttbar:plotsTTbar_MCvsFromD3_withFvT ttbar3b:plotsTTbar3b_MCvsFromD3_withFvT; do
  n=${v%%:*}; m=${v##*:}
  out=$D/plots_${n}_MC_vs_d3_withFvT_SvB
  ./run_container python coffea4bees/plots/makePlots.py $OUT/histAll_ttbarMC_vs_d3.coffea -o $out/ \
      -m coffea4bees/plots/metadata/$m.yml -s xW -f png --year RunII --only $ONLY > $OUT/logs/plots_${n}.log 2>&1
  cp coffea4bees/plots/metadata/$m.yml $out/
  ./run_container python src/plotting/make_gallery.py $out/ -m $out/$m.yml \
      --title "Stage_C4_${n}_MC_vs_prediction_from_3b_data_with_FvT_and_SvB_MA" -o gallery.html 2>&1 | tail -2
done
cp $OUT/histAll_ttbarMC_vs_d3.coffea $D/
echo done
