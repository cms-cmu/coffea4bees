import os, sys
sys.path.insert(0, os.getcwd())
import ROOT
import src.stat_analysis.plots.cmsstyle as CMS
import argparse
import logging
import yaml
import json

ROOT.gROOT.SetBatch(True)


def variable_to_regular_binning( hist ):
    nbins = hist.GetNbinsX()
    xbins = hist.GetXaxis().GetXbins()
    if xbins.GetSize() == 0:
        return hist.Clone()
    
    new_hist = ROOT.TH1F(hist.GetName() + "_regular", hist.GetTitle(), nbins, 0., 1.)
    for i in range(1, nbins + 1):
        new_hist.SetBinContent(i, hist.GetBinContent(i))
        new_hist.SetBinError(i, hist.GetBinError(i))
    
    return new_hist


if __name__ == '__main__':

    #
    # input parameters
    #
    parser = argparse.ArgumentParser(
        description='Takes root hists from combine inputs and make variations', 
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-o', '--output_dir', dest="output_dir",
                        default="./plots/", help='Output directory.')
    parser.add_argument('-i', '--inputfile', dest='inputfile', type=str,
                        default="shapes.root", help="File with root hists")
    parser.add_argument('-d', '--datacard', dest='datacard', type=str,
                        default="", help="Datacard created with input file")
    parser.add_argument('-v', '--var', '--variable', dest='variable', type=str,
                        default="SvB_MA_ps_hh_fine", help="Variable to plot")
    parser.add_argument('-s', '--signal', dest='signal',
                        default='GluGluToHHTo4B_cHHH1', help="Signal to plot")
    parser.add_argument('-m', '--metadata', dest='metadata',
                        default='coffea4bees/stats_analysis/metadata/HH4b.yml', help="Metadata file")
    parser.add_argument('--xlabel', dest='xlabel', default=None, help="X-axis label for plots")
    # parser.add_argument('-r', '--rebin', dest='rebin', type=int,
    #                     default=15, help="Rebin")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logging.info("\nRunning with these parameters: ")
    logging.info(args)
    
    xlabel = args.xlabel
    if not xlabel:
        if "ttHbb" in args.variable:
            xlabel = "SvB MA Classifier Regressed P(Signal) | P(ttHbb) is largest"
        else:
            xlabel = "SvB MA Classifier Regressed P(Signal) | P(HH) is largest"
    
    logging.info(f"Reading {args.metadata}")
    metadata = yaml.safe_load(open(args.metadata, 'r'))
    label_mj = metadata['processes']['background'].get('multijet', {}).get('label', 'multijet')
    label_tt = metadata['processes']['background'].get('tt', {}).get('label', 'tt')
    label_signal = metadata['processes']['signal'][args.signal]['label']

    with open('coffea4bees/stats_analysis/nuisance_names.json', 'r') as f:
        nuisance_names = json.load(f)

    root_hists = ROOT.TFile.Open(args.inputfile)

    first_bin = metadata["bin"][0]
    is_unified = (root_hists.Get(f"{first_bin}/background") is not None)

    nom_data = root_hists.Get(f'{first_bin}/data_obs').Clone()
    nom_data.Reset()
    nom_signal = nom_data.Clone(label_signal)

    if is_unified:
        label_mj = "background"
        label_tt = "background"
        nom_bkg = nom_data.Clone("background")
        for ichannel in metadata['bin']:
            h_data = root_hists.Get(f"{ichannel}/data_obs")
            if h_data: nom_data.Add(h_data)
            h_b = root_hists.Get(f"{ichannel}/background")
            if h_b: nom_bkg.Add(h_b)
            h_s = root_hists.Get(f"{ichannel}/{label_signal}")
            if h_s: nom_signal.Add(h_s)
        nom_mj = nom_bkg
        nom_tt = nom_data.Clone("tt_empty")
        nom_tt.Reset()
    else:
        nom_tt = nom_data.Clone(label_tt)
        nom_mj = nom_data.Clone(label_mj)
        for ichannel in metadata['bin']:
            h_data = root_hists.Get(f"{ichannel}/data_obs")
            if h_data: nom_data.Add(h_data)
            h_tt = root_hists.Get(f"{ichannel}/{label_tt}")
            if h_tt: nom_tt.Add(h_tt)
            h_mj = root_hists.Get(f"{ichannel}/{label_mj}")
            if h_mj: nom_mj.Add(h_mj)
            h_s = root_hists.Get(f"{ichannel}/{label_signal}")
            if h_s: nom_signal.Add(h_s)

    nom_data = variable_to_regular_binning(nom_data)
    nom_tt = variable_to_regular_binning(nom_tt)
    nom_mj = variable_to_regular_binning(nom_mj)
    nom_signal = variable_to_regular_binning(nom_signal)

    if not os.path.exists(f"{args.output_dir}"):
        os.makedirs(f"{args.output_dir}")

    xmax = nom_mj.GetXaxis().GetXmax()
    ymax = nom_mj.GetMaximum()*1.2

    # Create a new TH1 histogram with the nominal + high error bar of the nom_mj
    nom_mj_high_error = nom_mj.Clone("nom_mj_high_error")
    nom_mj_high_error.Reset()
    nom_mj_low_error = nom_mj.Clone("nom_mj_low_error")
    nom_mj_low_error.Reset()
    for i in range(1, nom_mj.GetNbinsX() + 1):
        bc = nom_mj.GetBinContent(i)
        if bc == 0:
            nom_mj_high_error.SetBinContent(i, 1.0)
            nom_mj_low_error.SetBinContent(i, 1.0)
        else:
            nom_mj_high_error.SetBinContent(i, (nom_mj.GetBinErrorUp(i)+bc)/bc)
            nom_mj_low_error.SetBinContent(i, (bc-nom_mj.GetBinErrorUp(i))/bc)

    # Styling
    CMS.SetExtraText("Preliminary")
    iPos = 0
    CMS.SetLumi("")
    CMS.SetEnergy("13")
    CMS.ResetAdditionalInfo()
    bkg_can = CMS.cmsDiCanvas('bkg_can',0,xmax,0,ymax,0.8,1.2,
                                xlabel,
                                "Events", "Var/Nom",
                                    square=CMS.kSquare, extraSpace=0.05, iPos=iPos)
    bkg_can.cd(1)
    leg = CMS.cmsLeg(0.70, 0.89 - 0.05 * 4, 0.99, 0.89, textSize=0.04)
    tmp_bkg = nom_mj.Clone("tmp_bkg")
    leg.AddEntry( tmp_bkg, 'Background' if is_unified else 'Multijet', 'l' )
    CMS.cmsDraw( tmp_bkg, 'histe', fstyle=0,  marker=1, alpha=1, lcolor=ROOT.kBlack, fcolor=ROOT.kBlack )
    CMS.GetcmsCanvasHist(bkg_can.cd(1)).GetXaxis().SetTitleSize(0.05)
    CMS.GetcmsCanvasHist(bkg_can.cd(1)).GetYaxis().SetTitleOffset(1.5)
    CMS.GetcmsCanvasHist(bkg_can.cd(1)).GetYaxis().SetTitleSize(0.05)
    
    bkg_can.cd(2)
    CMS.cmsDraw( nom_mj_high_error, 'p', fstyle=0, marker=22, alpha=1, mcolor=ROOT.kRed )
    CMS.cmsDraw( nom_mj_low_error, 'psame', fstyle=0, marker=23, alpha=1, mcolor=ROOT.kBlue )
    ref_line = ROOT.TLine(0, 1, 1, 1)
    CMS.cmsDrawLine(ref_line, lcolor=ROOT.kBlack, lstyle=ROOT.kDotted)
    CMS.GetcmsCanvasHist(bkg_can.cd(2)).GetXaxis().SetTitleOffset(1.5)
    CMS.GetcmsCanvasHist(bkg_can.cd(2)).GetYaxis().SetTitleOffset(0.8)
    CMS.GetcmsCanvasHist(bkg_can.cd(2)).GetYaxis().SetTitleSize(0.09)
    CMS.GetcmsCanvasHist(bkg_can.cd(2)).GetXaxis().SetTitleSize(0.095)

    CMS.SaveCanvas( bkg_can, f"{args.output_dir}/{args.variable}_multijet_only.pdf" )

    # Styling
    CMS.SetExtraText("Preliminary")
    iPos = 0
    CMS.SetLumi("")
    CMS.SetEnergy("13")
    CMS.ResetAdditionalInfo()
    nominal_can = CMS.cmsDiCanvas('nominal_can',0,xmax,0,ymax,0.8,1.2,
                                xlabel,
                                "Events", 'Data/Pred.',
                                    square=CMS.kSquare, extraSpace=0.05, iPos=iPos)
    nominal_can.cd(1)
    # leg = CMS.cmsLeg(0.81, 0.89 - 0.05 * 7, 0.99, 0.89, textSize=0.04)
    leg = CMS.cmsLeg(0.70, 0.89 - 0.05 * 4, 0.99, 0.89, textSize=0.04)

    stack = ROOT.THStack()
    if is_unified:
        CMS.cmsDrawStack(stack, leg, {'Background': nom_mj }, data= nom_data, palette=['#FFDF7Fff'] )
    else:
        CMS.cmsDrawStack(stack, leg, {'ttbar': nom_tt, 'Multijet': nom_mj }, data= nom_data, palette=['#85D1FBff', '#FFDF7Fff'] )
    tmp_signal = nom_signal.Clone("tmp_signal")
    tmp_signal.Scale( 100 )
    leg.AddEntry( tmp_signal, f'{label_signal} (x100)', 'l' )
    CMS.cmsDraw( tmp_signal, 'hist', fstyle=0,  marker=1, alpha=1, lcolor=ROOT.kRed, fcolor=ROOT.kRed )
    CMS.GetcmsCanvasHist(nominal_can.cd(1)).GetYaxis().SetTitleOffset(1.5)
    CMS.GetcmsCanvasHist(nominal_can.cd(1)).GetYaxis().SetTitleSize(0.05)

    nominal_can.cd(2)

    bkg = nom_mj.Clone()
    if not is_unified:
        bkg.Add( nom_tt )
    print(nom_data.GetNbinsX())
    print(bkg.GetNbinsX())
    ratio = ROOT.TGraphAsymmErrors()
    ratio.Divide( nom_data, bkg, 'pois' )
    CMS.cmsDraw( ratio, 'P', mcolor=ROOT.kBlack )

    ref_line = ROOT.TLine(0, 1, 1, 1)
    CMS.cmsDrawLine(ref_line, lcolor=ROOT.kBlack, lstyle=ROOT.kDotted)
    CMS.GetcmsCanvasHist(nominal_can.cd(2)).GetXaxis().SetTitleSize(0.095)
    CMS.GetcmsCanvasHist(nominal_can.cd(2)).GetYaxis().SetTitleSize(0.09)
    CMS.GetcmsCanvasHist(nominal_can.cd(2)).GetXaxis().SetTitleOffset(1.5)
    CMS.GetcmsCanvasHist(nominal_can.cd(2)).GetYaxis().SetTitleOffset(0.8)

    CMS.SaveCanvas( nominal_can, f"{args.output_dir}/{args.variable}_nominal.pdf", close=False )
    CMS.SaveCanvas( nominal_can, f"{args.output_dir}/{args.variable}_nominal.png" )
    
    if args.datacard:
        ## extract systematics from datacard
        list_systs = []
        with open(args.datacard, 'r') as infile:
            for line in infile:
                if ' shape ' in line:
                    list_systs.append(line.split()[0])

        for syst in list_systs:
            print(f"Processing {syst}")
            if 'bkg' in syst: 
                label = 'background' if is_unified else label_mj
                plot_label = 'Nominal Background' if is_unified else 'Nominal Multijet'
            else: 
                label = label_signal
                plot_label = f'Nominal {label_signal}'

            # Find channels containing this systematic
            found_bins = []
            for ichannel in metadata['bin']:
                h_up = root_hists.Get(f"{ichannel}/{label}_{syst}Up")
                if h_up:
                    found_bins.append(ichannel)

            if not found_bins:
                logging.warning(f"Could not find shapes for {label}_{syst}Up in any channel, skipping.")
                continue

            nominal_hist = root_hists.Get(f"{found_bins[0]}/{label}").Clone(f"{syst}_nom")
            nominal_hist.Reset()
            up_hist = nominal_hist.Clone(f"{syst}_up")
            down_hist = nominal_hist.Clone(f"{syst}_down")

            for ichannel in found_bins:
                h_nom = root_hists.Get(f"{ichannel}/{label}")
                if h_nom:
                    nominal_hist.Add(h_nom)
                h_up = root_hists.Get(f"{ichannel}/{label}_{syst}Up")
                if h_up:
                    up_hist.Add(h_up)
                h_dn = root_hists.Get(f"{ichannel}/{label}_{syst}Down")
                if h_dn:
                    down_hist.Add(h_dn)

            nominal_hist = variable_to_regular_binning(nominal_hist)
            up_hist = variable_to_regular_binning(up_hist)
            down_hist = variable_to_regular_binning(down_hist)

            nbins = nominal_hist.GetNbinsX()
            xmax = nominal_hist.GetXaxis().GetXmax()

            rel_up = nominal_hist.Clone(f"{syst}_rel_up")
            rel_up.Reset()
            rel_dn = nominal_hist.Clone(f"{syst}_rel_dn")
            rel_dn.Reset()
            stat_band = nominal_hist.Clone(f"{syst}_stat_band")
            stat_band.Reset()

            max_abs = 0.0
            for ibin in range(1, nbins + 1):
                nom_val = nominal_hist.GetBinContent(ibin)
                if nom_val != 0:
                    u_pct = (up_hist.GetBinContent(ibin) - nom_val) / nom_val * 100.0
                    d_pct = (down_hist.GetBinContent(ibin) - nom_val) / nom_val * 100.0
                    s_pct = nominal_hist.GetBinError(ibin) / nom_val * 100.0
                else:
                    u_pct = d_pct = s_pct = 0.0
                rel_up.SetBinContent(ibin, u_pct)
                rel_up.SetBinError(ibin, 0.0)
                rel_dn.SetBinContent(ibin, d_pct)
                rel_dn.SetBinError(ibin, 0.0)
                stat_band.SetBinContent(ibin, 0.0)
                stat_band.SetBinError(ibin, s_pct)
                max_abs = max(max_abs, abs(u_pct), abs(d_pct), s_pct)

            int_nom = nominal_hist.Integral()
            if int_nom != 0:
                rate_up = (up_hist.Integral() - int_nom) / int_nom * 100.0
                rate_dn = (down_hist.Integral() - int_nom) / int_nom * 100.0
            else:
                rate_up = rate_dn = 0.0

            ylim = max(5.0, max_abs * 1.65)

            CMS.SetExtraText("Simulation Preliminary")
            iPos = 0
            CMS.SetLumi("")
            CMS.SetEnergy("13")
            CMS.ResetAdditionalInfo()
            syst_can = CMS.cmsCanvas(
                f'{syst}_can', 0, xmax, -ylim, ylim,
                xlabel, "(Var - Nom) / Nom [%]",
                square=CMS.kSquare, extraSpace=0.05, iPos=iPos, yTitOffset=1.45
            )
            syst_can.cd()
            frame_hist = CMS.GetcmsCanvasHist(syst_can)
            frame_hist.GetXaxis().SetTitleSize(0.04)
            frame_hist.GetXaxis().SetTitleOffset(1.25)

            CMS.cmsDraw(
                stat_band, 'E2',
                fstyle=1001, fcolor=ROOT.kGray, alpha=0.45, lcolor=ROOT.kGray, marker=0
            )
            ref_line = ROOT.TLine(0, 0, xmax, 0)
            CMS.cmsDrawLine(ref_line, lcolor=ROOT.kBlack, lstyle=ROOT.kDotted, lwidth=2)
            CMS.cmsDraw(
                rel_up, 'hist',
                fstyle=0, marker=0, alpha=1, lcolor=ROOT.kBlue, lwidth=2
            )
            CMS.cmsDraw(
                rel_dn, 'hist',
                fstyle=0, marker=0, alpha=1, lcolor=ROOT.kRed, lwidth=2
            )

            leg = CMS.cmsLeg(0.20, 0.72, 0.92, 0.90, textSize=0.035)
            header_name = nuisance_names.get(syst, syst)
            leg.SetHeader(f"{header_name}  ({plot_label})", 'L')
            leg.AddEntry(rel_up, f"Up  (rate: {rate_up:+.2f}%)", 'l')
            leg.AddEntry(rel_dn, f"Down  (rate: {rate_dn:+.2f}%)", 'l')
            leg.AddEntry(stat_band, "Nominal stat. unc.", 'f')

            CMS.SaveCanvas(syst_can, f"{args.output_dir}/{label}_{args.variable}_{syst}.pdf", close=False)
            CMS.SaveCanvas(syst_can, f"{args.output_dir}/{label}_{args.variable}_{syst}.png")

            del syst_can, rel_up, rel_dn, stat_band, ref_line, nominal_hist, up_hist, down_hist
