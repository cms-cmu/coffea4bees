import os, sys
sys.path.insert(0, os.getcwd())
import argparse
import logging
import yaml
import json


def plot_compare_closure(metrics_json: str, output_dir: str, cms_label: str = "Work in Progress",
                         rlabel: str = r"138 fb$^{-1}$ (13 TeV)"):
    """Generate multi-roast bkg_syst uncertainty comparison plots from a closure metrics JSON.

    Produces four uncertainty-focused figures:
      1. uncertainty_envelope_rebin16.png  -- bin-by-bin dB/B (tot, bias, var) + Perturbed/BASE ratio
      2. closure_residual_rebin16.png      -- mean F_2 closure residual vs fitted bias envelope
      3. sigma_r_impact_vs_rebin.png       -- MultiDimFit sigma_tot/syst/var/bias/stat & Delta-sigma vs BASE
      4. cross_coverage_pull_rms.png       -- 16-mix empirical Pull RMS & mean sigma_r / 68% coverage
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    import numpy as np

    plt.style.use(hep.style.CMS)
    os.makedirs(output_dir, exist_ok=True)

    with open(metrics_json, "r") as f:
        m = json.load(f)

    labels = m.get("labels", {"DOWN": "DOWN (0.5x)", "BASE": "BASE (1.0x)", "UP": "UP (1.5x)"})
    colors = {"DOWN": "#1f77b4", "BASE": "#111111", "UP": "#d62728"}
    markers = {"DOWN": "v", "BASE": "o", "UP": "^"}
    order = ["DOWN", "BASE", "UP"]
    rebins = [int(r) for r in m["rebins"]]
    nbins_map = {2: 120, 12: 20, 15: 16, 16: 15, 20: 12, 24: 10}

    # ── 1. Uncertainty Envelope dB/B (Rebin 16) + Ratio to BASE ───────────────
    r16 = m["rebin16"]
    nb = len(r16["BASE"]["tot_pct"])
    edges = np.linspace(0.0, 1.0, nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, (ax, rax) = plt.subplots(
        2, 1, figsize=(10.5, 8.2), sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.25], "hspace": 0.06},
    )
    hep.cms.label(cms_label, data=False, rlabel=rlabel, ax=ax, fontsize=18)

    for tag in order:
        c = colors[tag]
        lw = 2.6 if tag == "BASE" else 2.2
        ax.step(edges, np.r_[r16[tag]["tot_pct"], r16[tag]["tot_pct"][-1]], where="post",
                color=c, lw=lw, ls="-", label=f"{labels[tag]}  Total")
        ax.step(edges, np.r_[r16[tag]["bias_pct"], r16[tag]["bias_pct"][-1]], where="post",
                color=c, lw=1.7, ls="--", alpha=0.85, label=f"{labels[tag]}  Bias")
        ax.step(edges, np.r_[r16[tag]["var_pct"], r16[tag]["var_pct"][-1]], where="post",
                color=c, lw=1.5, ls=":", alpha=0.85, label=f"{labels[tag]}  Variance")

    ax.axvspan(10.0 / nb, 1.0, color="#fff3cd", alpha=0.35, zorder=0)
    ax.text(0.835, 0.72, "Signal-enriched tail\n(bins 10-14)", transform=ax.transAxes,
            ha="center", va="top", fontsize=11, color="#7a5b00")
    ax.set_ylabel("Relative Bkg. Uncertainty  dB / B [%]", fontsize=15)
    ax.set_ylim(0.0, max(max(r16[t]["tot_pct"]) for t in order) * 1.38)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", ncol=3, fontsize=9.2, frameon=True, framealpha=0.92)

    base_tot = np.array(r16["BASE"]["tot_pct"])
    base_bias = np.array(r16["BASE"]["bias_pct"])
    rax.axhspan(0.90, 1.10, color="#e9ecef", alpha=0.8, zorder=0)
    rax.axhline(1.0, color="k", lw=1.2, ls="--")
    for tag in ("DOWN", "UP"):
        rtot = np.array(r16[tag]["tot_pct"]) / base_tot
        rbias = np.array(r16[tag]["bias_pct"]) / base_bias
        rax.step(edges, np.r_[rtot, rtot[-1]], where="post", color=colors[tag], lw=2.2, ls="-",
                 label=f"{tag}/BASE Total")
        rax.step(edges, np.r_[rbias, rbias[-1]], where="post", color=colors[tag], lw=1.5, ls="--",
                 alpha=0.8, label=f"{tag}/BASE Bias")
    rax.set_ylabel("Ratio to BASE", fontsize=13)
    rax.set_xlabel(r"SvB_MA $P(\mathrm{ttHbb})$ quantile bin  (Rebin 16, 15 bins, SR)", fontsize=15)
    rax.set_xlim(0.0, 1.0)
    rax.set_ylim(0.65, 2.05)
    rax.grid(True, alpha=0.25)
    rax.legend(loc="upper right", ncol=2, fontsize=9.5, frameon=True, framealpha=0.9)
    fig.savefig(os.path.join(output_dir, "uncertainty_envelope_rebin16.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── 2. Closure Residual vs Fitted Bias Envelope (Rebin 16) ──────────────
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    hep.cms.label(cms_label, data=False, rlabel=rlabel, ax=ax, fontsize=18)
    ax.axhline(0.0, color="k", lw=1.0, ls=":")
    ax.axvspan(10.0 / nb, 1.0, color="#fff3cd", alpha=0.30, zorder=0)

    offsets = {"DOWN": -0.008, "BASE": 0.0, "UP": +0.008}
    for tag in order:
        c = colors[tag]
        res_m = np.array(r16[tag]["res_mean_pct"])
        res_e = np.array(r16[tag]["res_sem_pct"])
        bias_p = np.array(r16[tag]["bias_pct"])
        ax.errorbar(centers + offsets[tag], res_m, yerr=res_e, fmt=markers[tag], color=c,
                    ms=6.5, lw=1.5, capsize=2.5, label=f"{labels[tag]}  Mean residual (16 mixes)")
        ax.step(edges, np.r_[bias_p, bias_p[-1]], where="post", color=c, lw=2.0, ls="--",
                label=f"{labels[tag]}  Fitted +bias envelope")
        ax.step(edges, np.r_[-bias_p, -bias_p[-1]], where="post", color=c, lw=1.2, ls="--", alpha=0.45)

    ax.set_xlabel(r"SvB_MA $P(\mathrm{ttHbb})$ quantile bin  (Rebin 16, 15 bins, SR)", fontsize=15)
    ax.set_ylabel(r"$(4\mathrm{b}_{\mathrm{truth}} - 3\mathrm{b}_{\mathrm{FvT}}) / 3\mathrm{b}_{\mathrm{FvT}}$  and  $\pm\mathrm{bias}$ [%]", fontsize=14)
    ax.set_xlim(0.0, 1.0)
    ymax = max(max(r16[t]["res_mean_pct"]) + max(r16[t]["res_sem_pct"]) for t in order)
    ax.set_ylim(-max(14.0, ymax * 0.65), max(24.0, ymax * 1.30))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=10, frameon=True, framealpha=0.92)
    fig.savefig(os.path.join(output_dir, "closure_residual_rebin16.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── 3. MultiDimFit Uncertainty Breakdown & Delta-sigma vs Rebin ─────────
    mdf = m["multidimfit"]
    x = np.arange(len(rebins))
    w = 0.25

    fig, (ax, dax) = plt.subplots(
        2, 1, figsize=(11.5, 8.6), sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.5], "hspace": 0.08},
    )
    hep.cms.label(cms_label, data=False, rlabel=rlabel, ax=ax, fontsize=18)

    # Top: stacked/grouped sigma_tot, sigma_syst, sigma_bias, sigma_var, sigma_stat
    for idx, tag in enumerate(order):
        pos = x + (idx - 1) * w
        s_tot = [mdf[tag][str(r)]["sigma_tot"] for r in rebins]
        s_syst = [mdf[tag][str(r)]["sigma_syst"] for r in rebins]
        s_bias = [mdf[tag][str(r)]["sigma_bias"] for r in rebins]
        s_var = [mdf[tag][str(r)]["sigma_var"] for r in rebins]
        ax.bar(pos, s_tot, width=w * 0.90, color=colors[tag], alpha=0.28, edgecolor=colors[tag],
               lw=1.6, label=f"{labels[tag]}  " + r"$\sigma_{\mathrm{tot}}$")
        ax.plot(pos, s_syst, markers[tag], color=colors[tag], ms=7, lw=0,
                label=f"{labels[tag]}  " + r"$\sigma_{\mathrm{syst}}$")
        ax.plot(pos, s_bias, "_", color=colors[tag], ms=11, mew=2.4)
        ax.plot(pos, s_var, "x", color=colors[tag], ms=5.5, mew=1.5, alpha=0.8)

    s_stat = [mdf["BASE"][str(r)]["sigma_stat"] for r in rebins]
    ax.plot(x, s_stat, "s--", color="#4c72b0", ms=5.5, lw=1.6, label=r"$\sigma_{\mathrm{stat}}$ (fixed)")
    ax.plot([], [], "_", color="0.3", ms=11, mew=2.4, label=r"Horizontal tick = $\sigma_{\mathrm{bias}}$")
    ax.plot([], [], "x", color="0.3", ms=6, mew=1.5, label=r"Cross = $\sigma_{\mathrm{var}}$")

    ax.set_ylabel(r"Expected $\sigma_r$  (Asimov $r=1$)", fontsize=15)
    ymax_s = max(mdf[t][str(r)]["sigma_tot"] for t in order for r in rebins)
    ax.set_ylim(0.0, ymax_s * 1.38)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncol=3, fontsize=9.5, frameon=True, framealpha=0.92)

    # Bottom: Relative change in sigma_tot and sigma_syst vs BASE (%)
    dax.axhspan(-10, 10, color="#e9ecef", alpha=0.8, zorder=0)
    dax.axhline(0.0, color="k", lw=1.2, ls="--")
    for tag, off in [("DOWN", -0.15), ("UP", +0.15)]:
        dtot = [100.0 * (mdf[tag][str(r)]["sigma_tot"] - mdf["BASE"][str(r)]["sigma_tot"]) / mdf["BASE"][str(r)]["sigma_tot"] for r in rebins]
        dsys = [100.0 * (mdf[tag][str(r)]["sigma_syst"] - mdf["BASE"][str(r)]["sigma_syst"]) / mdf["BASE"][str(r)]["sigma_syst"] for r in rebins]
        dax.bar(x + off, dtot, width=0.26, color=colors[tag], alpha=0.75,
                label=f"{labels[tag]}  " + r"$\Delta\sigma_{\mathrm{tot}}$ [%]")
        dax.plot(x + off, dsys, markers[tag], color=colors[tag], ms=7, mfc="white", mew=1.8,
                 label=f"{labels[tag]}  " + r"$\Delta\sigma_{\mathrm{syst}}$ [%]")
        for xi, vtot, vsys in zip(x + off, dtot, dsys):
            if vtot >= 0:
                y_txt = max(vtot, vsys) + 1.8
                va = "bottom"
            else:
                y_txt = min(vtot, vsys) - 1.8
                va = "top"
            dax.text(xi, y_txt, f"{vtot:+.1f}%", ha="center", va=va, fontsize=8.8, color=colors[tag], fontweight="bold")

    dax.set_ylabel(r"$\Delta\sigma_r$ vs BASE [%]", fontsize=14)
    dax.set_xticks(x)
    dax.set_xticklabels([f"Rebin {r}\n({nbins_map.get(r, '?')} bins)" for r in rebins], fontsize=12)
    max_d = max(abs(100.0 * (mdf[t][str(r)]["sigma_syst"] - mdf["BASE"][str(r)]["sigma_syst"]) / mdf["BASE"][str(r)]["sigma_syst"])
                for t in ("DOWN", "UP") for r in rebins)
    lim_d = max(30.0, max_d * 1.42)
    dax.set_ylim(-lim_d, lim_d)
    dax.grid(True, axis="y", alpha=0.25)
    dax.legend(loc="lower right", ncol=2, fontsize=9.5, frameon=True, framealpha=0.92)
    fig.savefig(os.path.join(output_dir, "sigma_r_impact_vs_rebin.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── 4. Cross-Coverage Pull RMS & Mean sigma_r (16 BASE Mixes, r_true=1) ─
    xcov = m["cross_coverage"]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.0, 8.2), sharex=True,
        gridspec_kw={"height_ratios": [1.6, 1.3], "hspace": 0.08},
    )
    hep.cms.label(cms_label, data=False, rlabel=rlabel, ax=ax1, fontsize=18)
    ax1.axhline(1.0, color="0.35", lw=1.4, ls="--", label="Ideal Pull RMS = 1.0")
    for idx, tag in enumerate(order):
        pos = x + (idx - 1) * 0.24
        prms = [xcov[tag][str(r)]["pull_rms"] for r in rebins]
        msig = [xcov[tag][str(r)]["mean_sigma_r"] for r in rebins]
        cov68 = [xcov[tag][str(r)]["cov_68"] for r in rebins]
        ax1.bar(pos, prms, width=0.22, color=colors[tag], alpha=0.78, label=labels[tag])
        for xi, v in zip(pos, prms):
            ax1.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=9.0, color=colors[tag], fontweight="bold")
        ax2.bar(pos, msig, width=0.22, color=colors[tag], alpha=0.78, label=labels[tag])
        for xi, v, c68 in zip(pos, msig, cov68):
            ax2.text(xi, v + 0.012, f"{v:.3f}\n({c68:.0f}%)", ha="center", va="bottom", fontsize=7.8, color=colors[tag])

    ax1.set_ylabel("Empirical Pull RMS\n(16 BASE mixes, $r_{\\mathrm{true}}=1$)", fontsize=13)
    ax1.set_ylim(0.0, max(xcov[t][str(r)]["pull_rms"] for t in order for r in rebins) * 1.25)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", ncol=2, fontsize=10.5, frameon=True, framealpha=0.92)

    ax2.set_ylabel(r"Mean $\sigma_r$  (and 68% cov.)", fontsize=13)
    ax2.set_ylim(0.0, max(xcov[t][str(r)]["mean_sigma_r"] for t in order for r in rebins) * 1.32)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Rebin {r}\n({nbins_map.get(r, '?')} bins)" for r in rebins], fontsize=12)
    ax2.grid(True, axis="y", alpha=0.25)
    fig.savefig(os.path.join(output_dir, "cross_coverage_pull_rms.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    logging.info(f"Saved 4 closure uncertainty comparison plots to {output_dir}")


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
    parser.add_argument('--compare-closure', dest='compare_closure', type=str, default=None,
                        help="Path to multi-roast bkg_syst uncertainty metrics JSON; generates uncertainty_envelope, closure_residual, sigma_r_impact_vs_rebin, and cross_coverage_pull_rms plots.")
    parser.add_argument('--cms-label', dest='cms_label', default="Work in Progress",
                        help="CMS label for --compare-closure plots.")
    parser.add_argument('--rlabel', dest='rlabel', default=r"138 fb$^{-1}$ (13 TeV)",
                        help="Top-right lumi/energy label for --compare-closure plots.")
    # parser.add_argument('-r', '--rebin', dest='rebin', type=int,
    #                     default=15, help="Rebin")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logging.info("\nRunning with these parameters: ")
    logging.info(args)

    if args.compare_closure:
        plot_compare_closure(
            metrics_json=args.compare_closure,
            output_dir=args.output_dir,
            cms_label=args.cms_label,
            rlabel=args.rlabel,
        )
        sys.exit(0)

    import ROOT
    import src.stat_analysis.plots.cmsstyle as CMS
    ROOT.gROOT.SetBatch(True)
    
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
