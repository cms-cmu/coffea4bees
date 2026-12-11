"""Diagnostic uncertainty breakdown and F3-systematic summary plots for Stage F2."""
from __future__ import print_function
import numpy as np
from . import config


def _bin_centers(h_root, n_bins):
    return np.array([h_root.GetBinCenter(b) for b in range(1, n_bins + 1)], dtype=float)


def _save_fig(fig, stem):
    plt = config.plt
    args = config.args
    fig.tight_layout()
    fig.savefig(f"{config.output_dir}/{stem}.png", dpi=140)
    if getattr(args, "save_all_formats", False):
        fig.savefig(f"{config.output_dir}/{stem}.pdf")
    plt.close(fig)


def plot_stage0_uncertainty(ensemble_obj):
    """Plot Stage 0 bin-error vs empirical ensemble spread and selected variance envelope."""
    if not config.HAS_MPL or ensemble_obj.basis is None:
        return
    plt = config.plt
    n_bins = ensemble_obj.nBins_rebin
    n_mixes = config.nMixes
    h = np.asarray(ensemble_obj.h, dtype=float)
    x = _bin_centers(ensemble_obj.average_rebin, n_bins)

    err_3b = np.mean(
        [[ensemble_obj.models_rebin[m].GetBinError(b) for b in range(1, n_bins + 1)] for m in range(n_mixes)],
        axis=0,
    )
    m_vals = np.array(
        [[ensemble_obj.models_rebin[m].GetBinContent(b) for b in range(1, n_bins + 1)] for m in range(n_mixes)],
        dtype=float,
    )
    emp_std = np.std(m_vals, axis=0, ddof=1) if n_mixes > 1 else np.zeros(n_bins)

    b_var = ensemble_obj.basis
    c_vari = ensemble_obj.cUp[b_var]
    vari_env = np.sqrt(
        np.sum([(c_vari[k] * ensemble_obj.basis_element[k]) ** 2 for k in range(b_var + 1)], axis=0)
    )

    rel_3b = np.where(h > 0, err_3b / h * 100.0, 0.0)
    rel_emp = np.where(h > 0, emp_std / h * 100.0, 0.0)
    rel_vari = vari_env * 100.0

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.plot(x, rel_3b, "o-", lw=1.6, ms=4, color="#1f77b4", label=r"3b stat error $\langle\sigma_{3b}\rangle / \bar{M}$ (fit weight)")
    ax.plot(x, rel_emp, "s--", lw=1.6, ms=4, color="#ff7f0e", label=rf"Empirical ensemble std across {n_mixes} models")
    ax.plot(x, rel_vari, "^-", lw=2.0, ms=4, color="#2ca02c", label=rf"Selected Stage 0 variance envelope (basis {b_var})")
    ax.set_title(f"Stage 0 Variance Uncertainty Breakdown ({ensemble_obj.channel.upper()})", fontweight="bold")
    ax.set_xlabel(f"{config.classifier} P(Signal)")
    ax.set_ylabel("Relative Uncertainty (%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(rel_emp.max(), rel_vari.max(), rel_3b.max(), 1.0) * 1.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    _save_fig(fig, "0_variance_uncertainty_breakdown")


def plot_stage1_uncertainty(closure_obj, comp):
    """Plot Stage 1 closure bin-error components (data_obs, Option 1/bootstrap, bkg, total)."""
    if not config.HAS_MPL:
        return
    plt = config.plt
    n_bins = closure_obj.nBins_rebin
    h = np.asarray(closure_obj.multijet.h, dtype=float)
    x = _bin_centers(closure_obj.multijet.average_rebin, n_bins)

    def rel(arr):
        return np.where(h > 0, np.asarray(arr, dtype=float) / h * 100.0, 0.0)

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.plot(x, rel(comp["data_naive"]), "o--", lw=1.4, ms=3.5, color="#1f77b4", label=r"$\sigma(\bar{D}_{\mathrm{naive}})$ (4b mixed data)")
    if np.any(comp["opt1_tt"] > 0):
        ax.plot(x, rel(comp["opt1_tt"]), "d--", lw=1.4, ms=3.5, color="#9467bd", label=r"Option 1 static $t\bar{t}$ $\sqrt{(1-1/N)\,T_b}$")
    if np.any(comp["data_after_boot"] != comp["data_after_opt1"]):
        ax.plot(x, rel(comp["data_after_boot"]), "v-", lw=1.5, ms=3.5, color="#8c564b", label=r"$\sigma(\bar{D})$ after bootstrap scaling")
    ax.plot(x, rel(comp["bkg_3b"]), "s--", lw=1.4, ms=3.5, color="#ff7f0e", label=r"$\sigma(\bar{B}_{3b})$ (background model)")
    if np.any(comp["tt_3b"] > 0):
        ax.plot(x, rel(comp["tt_3b"]), "^:", lw=1.3, ms=3.5, color="#17becf", label=r"$\sigma(t\bar{t}_{3b})$")
    ax.plot(x, rel(comp["total"]), "k-", lw=2.2, label=r"Total $\sigma_{\mathrm{closure}}$ used in Stage 1 $\chi^2$")

    ax.set_title(f"Stage 1 Bias Fit Uncertainty Breakdown ({closure_obj.channel.upper()})", fontweight="bold")
    ax.set_xlabel(f"{config.classifier} P(Signal)")
    ax.set_ylabel("Relative Uncertainty (%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(rel(comp["total"]).max(), 1.0) * 1.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    _save_fig(fig, "1_bias_uncertainty_breakdown")


def plot_stage2_spurious_signal_uncertainty(closure_obj, basis):
    """Plot raw signal shape vs fitted spurious-signal shift and F3 systematic envelope."""
    if not config.HAS_MPL or basis is None or basis not in closure_obj.spuriousSignal:
        return
    plt = config.plt
    n_bins = closure_obj.nBins_rebin
    h = np.asarray(closure_obj.multijet.h, dtype=float)
    x = _bin_centers(closure_obj.multijet.average_rebin, n_bins)
    sig_vals = np.array([closure_obj.multijet.signal.GetBinContent(b) for b in range(1, n_bins + 1)], dtype=float)
    sig_rel = np.where(h > 0, sig_vals / h * 100.0, 0.0)

    ss = float(closure_obj.spuriousSignal[basis])
    ss_err = float(closure_obj.spuriousSignalError[basis])
    fprob = float(closure_obj.fProb_ss.get(basis, 0.0))
    ss_tot = (ss ** 2 + ss_err ** 2) ** 0.5
    triggered = fprob >= 0.95

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.axhline(0.0, color="k", ls=":", lw=0.8)
    ax.plot(x, sig_rel, "--", lw=1.4, color="gray", label=r"Raw signal $S/\bar{B}$ ($\zeta=1$)")
    fit_shift = ss * sig_rel
    fit_err = ss_err * sig_rel
    ax.plot(x, fit_shift, "o-", lw=1.8, ms=4, color="#9467bd", label=rf"Fitted SS shift ($\zeta = {ss:+.2f} \pm {ss_err:.2f}$)")
    ax.fill_between(x, fit_shift - fit_err, fit_shift + fit_err, color="#9467bd", alpha=0.22, label=r"Fit $\pm\sigma_\zeta$ band")
    ax.plot(x, ss_tot * sig_rel, "r-", lw=1.8, label=rf"Symmetric F3 envelope $\pm\sqrt{{\zeta^2+\sigma_\zeta^2}}$ ({'ACTIVE' if triggered else 'inactive'}, $F={fprob*100:.1f}\%$)")
    ax.plot(x, -ss_tot * sig_rel, "r-", lw=1.8)

    ax.set_title(f"Stage 2 Spurious Signal Uncertainty ({closure_obj.channel.upper()}, basis {basis})", fontweight="bold")
    ax.set_xlabel(f"{config.classifier} P(Signal)")
    ax.set_ylabel("Relative Shift on Background (%)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")
    _save_fig(fig, "2_spurious_signal_uncertainty")


def plot_f3_uncertainty_summary(closure_obj, basis, systematics):
    """Plot the final F3 background systematic envelopes exported to .pkl and per-nuisance amplitudes."""
    if not config.HAS_MPL or not systematics:
        return
    plt = config.plt
    n_bins = closure_obj.nBins_rebin
    h = np.asarray(closure_obj.multijet.h, dtype=float)
    x = _bin_centers(closure_obj.multijet.average_rebin, n_bins)

    vari_sq = np.zeros(n_bins)
    bias_sq = np.zeros(n_bins)
    ss_sq = np.zeros(n_bins)
    nuis_peaks = []

    for key, arr in systematics.items():
        if not key.endswith("Up"):
            continue
        shift = (np.asarray(arr, dtype=float) - 1.0) * 100.0
        base_name = key[:-2].replace(f"_{closure_obj.channel}", "")
        nuis_peaks.append((base_name, float(np.max(np.abs(shift)))))
        if "_vari_" in key:
            vari_sq += shift ** 2
        elif "_bias_" in key:
            bias_sq += shift ** 2
        elif "spurious_signal" in key:
            ss_sq += shift ** 2

    vari_env = np.sqrt(vari_sq)
    bias_env = np.sqrt(bias_sq)
    ss_env = np.sqrt(ss_sq)
    tot_env = np.sqrt(vari_sq + bias_sq + ss_sq)

    b_err = np.array([closure_obj.multijet.average_rebin.GetBinError(b) for b in range(1, n_bins + 1)], dtype=float)
    rel_stat = np.where(h > 0, b_err / h * 100.0, 0.0)
    sig_vals = np.array([closure_obj.multijet.signal.GetBinContent(b) for b in range(1, n_bins + 1)], dtype=float)
    rel_sig = np.where(h > 0, sig_vals / h * 100.0, 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax1.axhline(0.0, color="k", ls=":", lw=0.8)
    ax1.plot(x, vari_env, "--", lw=1.7, color="#1f77b4", label="Variance (sum in quad)")
    ax1.plot(x, -vari_env, "--", lw=1.7, color="#1f77b4")
    ax1.plot(x, bias_env, "-.", lw=1.7, color="#d34031", label="Bias (sum in quad)")
    ax1.plot(x, -bias_env, "-.", lw=1.7, color="#d34031")
    if np.any(ss_env > 0):
        ax1.plot(x, ss_env, ":", lw=1.9, color="#9467bd", label="Spurious signal (active)")
        ax1.plot(x, -ss_env, ":", lw=1.9, color="#9467bd")
    ax1.plot(x, tot_env, "k-", lw=2.3, label="Total F3 bkg syst")
    ax1.plot(x, -tot_env, "k-", lw=2.3)
    ax1.fill_between(x, -tot_env, tot_env, color="k", alpha=0.07)
    ax1.plot(x, rel_stat, color="#2ca02c", lw=1.3, alpha=0.85, label=r"3b stat $\sigma(\bar{B})/\bar{B}$")
    ax1.plot(x, rel_sig, color="gray", ls="--", lw=1.2, alpha=0.8, label=r"Signal $S/\bar{B}$ ($\mu=1$)")

    ax1.set_title(f"F3 Background Systematic Envelope ({closure_obj.channel.upper()}, basis {basis})", fontweight="bold")
    ax1.set_xlabel(f"{config.classifier} P(Signal)")
    ax1.set_ylabel("Relative Uncertainty (%)")
    ax1.set_xlim(0, 1)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, loc="upper left", ncol=2)

    names = [p[0] for p in nuis_peaks][::-1]
    peaks = [p[1] for p in nuis_peaks][::-1]
    colors = [
        "#9467bd" if "spurious" in nm else ("#d34031" if "bias" in nm else "#1f77b4")
        for nm in names
    ]
    y_pos = np.arange(len(names))
    ax2.barh(y_pos, peaks, color=colors, alpha=0.85, edgecolor="k", lw=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.set_xlabel("Max |Shift| Across Bins (%)")
    ax2.set_title("Exported F3 Nuisances (.pkl)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    for yp, pk in zip(y_pos, peaks):
        ax2.text(pk + 0.3, yp, f"{pk:.1f}%", va="center", fontsize=8)
    ax2.set_xlim(0, max(peaks, default=1.0) * 1.22)

    _save_fig(fig, "3_f3_uncertainty_summary")
