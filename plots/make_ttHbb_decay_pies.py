#!/usr/bin/env python
"""Generate ttH(bb) ttbar decay-mode branching-ratio donut/pie charts from histAll_*.coffea.

Reads:
  - hists['ttHbb_decay_mode_inclusive']: (process, year, decay_mode) — all processed ttHbb events
  - hists['ttHbb_decay_mode']:           (process, year, tag, region, [hist_cuts...], decay_mode)

Outputs (PDF + PNG):
  - ttHbb_decay_pie_inclusive.{pdf,png}
  - ttHbb_decay_pie_njets_gt6.{pdf,png}   (if pass_nSelJets_gt6 axis is present)
  - ttHbb_decay_pie_lepton_veto.{pdf,png} (if passLeptonVeto axis is present)
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.getcwd())
from coffea.util import load
from coffea4bees.analysis.helpers.ttbar_decay import GROUPED_CATEGORIES

COLORS = ["#3B82F6", "#10B981", "#EF4444", "#8B5CF6", "#F59E0B"]


def _sum_axes_except(h, keep=("decay_mode",)):
    for ax_name in [a.name for a in h.axes if a.name not in keep]:
        h = h[{ax_name: sum}]
    return np.asarray(h.values(), dtype=np.float64)


def _select_ttHbb_year(h, process, year):
    ax_names = [a.name for a in h.axes]
    sel = {}
    if "process" in ax_names:
        procs = [p for p in h.axes["process"] if p == process or p.startswith(process)]
        if not procs:
            return None
        sel["process"] = procs
    if "year" in ax_names:
        avail_years = list(h.axes["year"])
        if year and year in avail_years:
            sel["year"] = year
        elif year in ("Run2", "RunII", "Run3", None, "all"):
            sel["year"] = sum
        else:
            sel["year"] = sum
    return h[sel]


def _draw_donut(ax, vals, title, eff_ref=None):
    total = float(np.sum(vals))
    if total <= 0:
        ax.text(0.5, 0.5, "No events", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return

    # Hide zero slices from wedges while keeping legend colors consistent
    wedges, texts, autotexts = ax.pie(
        np.maximum(vals, 0.0),
        colors=COLORS[: len(vals)],
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 2.0 else "",
        startangle=140,
        pctdistance=0.74,
        wedgeprops=dict(width=0.80, edgecolor="white", linewidth=1.8),
        textprops=dict(color="white", fontweight="bold", fontsize=11),
    )
    subtitle = f"Total: {total:,.1f}"
    if eff_ref and eff_ref > 0:
        subtitle += f" (Eff: {100.0 * total / eff_ref:.2f}%)"
    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=8)


def _make_row_figure(panels, suptitle, out_stem, fmts):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 5.8))
    if n == 1:
        axes = [axes]

    inc_total = float(np.sum(panels[0][1])) if panels else 0.0
    for idx, (title, vals) in enumerate(panels):
        eff_ref = inc_total if idx > 0 else None
        _draw_donut(axes[idx], vals, title, eff_ref=eff_ref)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[i], edgecolor="none")
        for i in range(len(GROUPED_CATEGORIES))
    ]
    fig.legend(
        handles,
        GROUPED_CATEGORIES,
        loc="lower center",
        ncol=len(GROUPED_CATEGORIES),
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle(f"CMS Simulation Preliminary\n{suptitle}", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.90])

    for ext in fmts:
        out_path = f"{out_stem}.{ext.strip()}"
        fig.savefig(out_path, dpi=150)
        print(f"Saved {out_path}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_file", help="Path to merged histAll_*.coffea file.")
    p.add_argument("-o", "--output-dir", default=".", help="Output directory.")
    p.add_argument("--process", default="ttHbb", help="Signal process prefix (default: ttHbb).")
    p.add_argument("--year", default="RunII", help="Year label or RunII/Run3 (default: RunII).")
    p.add_argument("-f", "--format", dest="fmt", default="pdf,png", help="Output format(s), comma-separated.")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    fmts = [e.strip() for e in args.fmt.split(",") if e.strip()]

    data = load(args.input_file)
    hists = data.get("hists", {})
    if "ttHbb_decay_mode" not in hists:
        print("Warning: 'ttHbb_decay_mode' histogram not found in input file; skipping pie charts.")
        return

    h_sel = _select_ttHbb_year(hists["ttHbb_decay_mode"], args.process, args.year)
    if h_sel is None:
        print(f"Warning: process '{args.process}' not found in 'ttHbb_decay_mode'; skipping pie charts.")
        return

    ax_names = [a.name for a in h_sel.axes]
    if "ttHbb_decay_mode_inclusive" in hists:
        h_inc = _select_ttHbb_year(hists["ttHbb_decay_mode_inclusive"], args.process, args.year)
        vals_inc = _sum_axes_except(h_inc) if h_inc is not None else _sum_axes_except(h_sel)
    else:
        vals_inc = _sum_axes_except(h_sel)

    tag_sel = {"tag": "fourTag"} if "tag" in ax_names and "fourTag" in list(h_sel.axes["tag"]) else {}
    h_4b = h_sel[tag_sel]
    avail_regs = list(h_4b.axes["region"]) if "region" in ax_names else []
    reg_sbsr = [r for r in ("SR", "SB") if r in avail_regs]

    def _vals(h_in, region=None, extra_sel=None):
        sel = dict(extra_sel or {})
        if region is not None and "region" in [a.name for a in h_in.axes]:
            sel["region"] = region
        return _sum_axes_except(h_in[sel])

    year_tag = f" — {args.year}" if args.year else ""

    # 1. Baseline inclusive (n_jets >= 4)
    _make_row_figure(
        [
            ("1. Inclusive (All Processed)", vals_inc),
            ("2. Selected (SR or SB, Baseline)", _vals(h_4b, reg_sbsr)),
            ("3. Selected (SR Only, Baseline)", _vals(h_4b, "SR")),
        ],
        rf"$t\bar{{t}}H(b\bar{{b}})$ $t\bar{{t}}$ Decay Mode Fractions{year_tag} (Weighted)",
        os.path.join(args.output_dir, "ttHbb_decay_pie_inclusive"),
        fmts,
    )

    # 2. n_selJets > 6 sub-category
    if "pass_nSelJets_gt6" in ax_names:
        gt6 = {"pass_nSelJets_gt6": True}
        _make_row_figure(
            [
                ("1. Inclusive (All Processed)", vals_inc),
                ("2. Selected (SR or SB, $n_{jets} > 6$)", _vals(h_4b, reg_sbsr, gt6)),
                ("3. Selected (SR Only, $n_{jets} > 6$)", _vals(h_4b, "SR", gt6)),
            ],
            rf"$t\bar{{t}}H(b\bar{{b}})$ $t\bar{{t}}$ Decay Mode Fractions ($n_{{jets}} > 6$){year_tag} (Weighted)",
            os.path.join(args.output_dir, "ttHbb_decay_pie_njets_gt6"),
            fmts,
        )

    # 3. Lepton-vetoed selection
    if "passLeptonVeto" in ax_names:
        lv = {"passLeptonVeto": True}
        panels = [
            ("Inclusive\n(All Processed)", vals_inc),
            ("Selected (SR or SB)\n(Lepton Veto)", _vals(h_4b, reg_sbsr, lv)),
            ("SR ($n_{jets} \\geq 4$)\n(Lepton Veto)", _vals(h_4b, "SR", lv)),
        ]
        if "pass_nSelJets_gt6" in ax_names:
            panels.append(("SR ($n_{jets} > 6$)\n(Lepton Veto)", _vals(h_4b, "SR", {**lv, "pass_nSelJets_gt6": True})))
        _make_row_figure(
            panels,
            rf"$t\bar{{t}}H(b\bar{{b}})$ $t\bar{{t}}$ Decay Mode Fractions (Lepton Veto){year_tag} (Weighted)",
            os.path.join(args.output_dir, "ttHbb_decay_pie_lepton_veto"),
            fmts,
        )


if __name__ == "__main__":
    main()
