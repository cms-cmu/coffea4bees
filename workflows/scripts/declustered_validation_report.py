"""DeClustered-data validation pages (Snakefile_DeClustered_5_monitoring.smk, step D.5).

    declustered_validation_report.py pdfs      OUTDIR ERA_DIR [ERA_DIR ...]
    declustered_validation_report.py topology  OUTDIR D1_COFFEA [D1_COFFEA ...]

(The D.5 cutflow page is the shared src/tools/cutflow_closure.py, --multijet-process.)

pdfs:      index page of D.2's sampling tests (make_jet_splitting_PDFs.py test_sampling_* plots,
           splitting multiplicities), one section per era.
topology:  fractions of four-tag events in each clustering topology after dressing and clustering
           (processor_cluster_4b.py histograms nBBClusters: 2 = two g->bb-like clusters, 1 = one
           cluster and two dressed b jets; nISRLikeJets: jets left unclustered), per year and summed,
           as topology.yml and a table page.
"""
import argparse
import glob
import html
import os
import sys

sys.path.insert(0, os.getcwd())   # unpickling the D.1 histograms needs barista's src (hist_tools)

STYLE = ("<style>body{font-family:sans-serif} table{border-collapse:collapse;margin-bottom:1.5em}"
         "td,th{border:1px solid #ccc;padding:2px 8px;text-align:right} th{background:#eee}"
         "td:first-child{text-align:left} li{margin:2px 0}</style>")


def pdfs(outdir, era_dirs):
    os.makedirs(outdir, exist_ok=True)
    sections = []
    for d in era_dirs:
        era = os.path.basename(os.path.normpath(d))
        files = sorted(glob.glob(os.path.join(d, "*")))
        items = "".join(f"<li><a href='{html.escape(os.path.relpath(p, outdir))}'>{html.escape(os.path.basename(p))}</a></li>"
                        for p in files)
        sections.append(f"<h2>{html.escape(era)}</h2><ul>{items}</ul>")
    with open(os.path.join(outdir, "index.html"), "w") as f:
        f.write(f"<html><head><meta charset='utf-8'><title>declustering PDFs</title>{STYLE}</head><body>"
                f"<h1>Declustering PDFs and sampling tests (D.2)</h1>"
                f"<p>Per era: the PDF YAML the DeClusterer samples from, the sampling test plots "
                f"(test_sampling_pt_*: sampled vs input splitting variables) and the splitting "
                f"multiplicities.</p>{''.join(sections)}</body></html>")
    print(f"wrote {os.path.join(outdir, 'index.html')} ({len(era_dirs)} eras)")


def _topology_counts(path, var):
    from coffea.util import load
    hists = load(path)["hists"]
    if var not in hists:
        return None
    h = hists[var]
    sel = {ax.name: sum for ax in h.axes[:-1] if ax.name != "tag"}
    if "tag" in [ax.name for ax in h.axes[:-1]]:
        sel["tag"] = "fourTag"
    hv = h[sel]
    centers = [int(round(c)) for c in hv.axes[0].centers]
    return dict(zip(centers, [float(v) for v in hv.values()]))


def topology(outdir, coffea_files):
    import yaml
    os.makedirs(outdir, exist_ok=True)
    summary, rows = {}, []
    total = {}
    for var in ("nBBClusters", "nISRLikeJets"):
        total[var] = {}
        for path in coffea_files:
            counts = _topology_counts(path, var)
            if counts is None:
                print(f"topology: {var} not in {path} (processor_cluster_4b.py predates it), skipped")
                continue
            label = os.path.basename(path).replace(".coffea", "")
            summary.setdefault(label, {})[var] = counts
            for k, v in counts.items():
                total[var][k] = total[var].get(k, 0.0) + v
    summary["all"] = total
    fractions = {}
    for label, per_var in summary.items():
        fractions[label] = {}
        for var, counts in per_var.items():
            n = sum(counts.values())
            fractions[label][var] = {k: (round(v / n, 4) if n else None) for k, v in counts.items()}
    with open(os.path.join(outdir, "topology.yml"), "w") as f:
        yaml.safe_dump({"counts": summary, "fractions": fractions}, f, sort_keys=False)
    for label, per_var in fractions.items():
        bb = per_var.get("nBBClusters", {})
        isr = per_var.get("nISRLikeJets", {})
        rows.append(f"<tr><td>{html.escape(label)}</td>"
                    + "".join(f"<td>{bb.get(k, 0) if bb.get(k) is not None else '-'}</td>" for k in (2, 1, 0))
                    + f"<td>{round(1 - isr.get(0, 1), 4) if isr else '-'}</td></tr>")
    with open(os.path.join(outdir, "index.html"), "w") as f:
        f.write(f"<html><head><meta charset='utf-8'><title>clustering topologies</title>{STYLE}</head><body>"
                f"<h1>Clustering topologies of the four-tag data (D.1)</h1>"
                f"<p>Fraction of four-tag events by the number of clusters holding two b jets, after "
                f"dressing the b jets and clustering them (unweighted, all regions), and the fraction with "
                f"at least one unclustered (ISR-like) jet.</p>"
                f"<table><tr><th>sample</th><th>2 clusters (2 g&rarr;bb)</th><th>1 cluster + 2 dressed b</th>"
                f"<th>0 clusters</th><th>&ge;1 ISR-like jet</th></tr>{''.join(rows)}</table></body></html>")
    print(f"wrote {os.path.join(outdir, 'topology.yml')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pdfs")
    p.add_argument("outdir"); p.add_argument("era_dirs", nargs="+")
    t = sub.add_parser("topology")
    t.add_argument("outdir"); t.add_argument("coffea_files", nargs="+")
    a = ap.parse_args()
    if a.mode == "pdfs":
        pdfs(a.outdir, a.era_dirs)
    else:
        topology(a.outdir, a.coffea_files)


if __name__ == "__main__":
    main()
