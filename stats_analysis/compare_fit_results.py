"""Compare the Combine results of two analyses (e.g. nominal vs b-tag SF calibration).

Reads, for each analysis, the outputs of src/stat_analysis/combine.smk in a channel directory:
    <dir>/significance/datacard_significance__<signal>.json
    <dir>/limits/datacard_limits__<signal>.json
    <dir>/impacts/impacts_combine_*_exp.json        (combineTool.py -M Impacts output)
and writes to the output directory:
    comparison.md / comparison.json   significance, limits, impact of every nuisance on r
    impacts_comparison_<group>.png    paired horizontal bars of the symmetrised impact on r

    python coffea4bees/stats_analysis/compare_fit_results.py \
        -a nominal=<dirA> -a btagSFcalib=<dirB> -s ttHbb -o <outdir> --highlight btag
"""
import argparse
import glob
import json
import os

# Two categorical slots (blue, orange) of a colorblind-validated palette; ink colours for text.
COLORS = ["#2a78d6", "#eb6834"]
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#dddcd5"


def _first(pattern):
    files = sorted(glob.glob(pattern))
    return files[0] if files else None


def _load(path):
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _numbers(obj, prefix=""):
    """Flatten a nested JSON into {dotted key: number}."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_numbers(v, f"{prefix}{k}."))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix.rstrip(".")] = float(obj)
    return out


def read_analysis(directory, signal):
    res = {"dir": directory}
    res["significance"] = _numbers(_load(_first(f"{directory}/significance/datacard_significance__{signal}.json")) or {})
    res["limits"] = _numbers(_load(_first(f"{directory}/limits/datacard_limits__{signal}.json")) or {})
    impacts = _load(_first(f"{directory}/impacts/impacts_combine_*_exp.json")) or _load(_first(f"{directory}/impacts/*impacts*.json"))
    res["poi"], res["impacts"] = {}, {}
    if impacts:
        for poi in impacts.get("POIs", []):
            lo, nom, hi = poi["fit"]
            res["poi"][poi["name"]] = {"down": nom - lo, "central": nom, "up": hi - nom}
        poi_name = impacts["POIs"][0]["name"] if impacts.get("POIs") else "r"
        for p in impacts.get("params", []):
            lo, nom, hi = p[poi_name]
            res["impacts"][p["name"]] = {
                "impact": float(p.get(f"impact_{poi_name}", max(abs(hi - nom), abs(nom - lo)))),
                "up": hi - nom, "down": lo - nom,
                "pull": p["fit"][1], "constraint": 0.5 * (p["fit"][2] - p["fit"][0]),
                "type": p.get("type", ""), "groups": p.get("groups", []),
            }
    return res


def quad_sum(impacts, names):
    return sum(impacts[n]["impact"] ** 2 for n in names if n in impacts) ** 0.5


def plot_impacts(names, results, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(names)
    fig, ax = plt.subplots(figsize=(8.5, max(2.5, 0.42 * n + 1.4)))
    h = 0.36
    for i, (label, color) in enumerate(zip(labels, COLORS)):
        vals = [results[label]["impacts"].get(name, {}).get("impact", 0.0) for name in names]
        ys = [j + (0.5 - i) * (h + 0.04) for j in range(n)]
        ax.barh(ys, vals, height=h, color=color, label=label, linewidth=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(r"Impact on signal strength, $\Delta\hat{r}$ (symmetrised)", color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=MUTED)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    fig.savefig(os.path.splitext(path)[0] + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-a", "--analysis", action="append", required=True, metavar="LABEL=DIR",
                    help="channel directory of one analysis (give twice)")
    ap.add_argument("-s", "--signal", default="ttHbb")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--highlight", default="btag", help="substring selecting the nuisances of interest")
    ap.add_argument("--top", type=int, default=30, help="number of leading nuisances in the overall plot")
    args = ap.parse_args()

    labels, results = [], {}
    for item in args.analysis:
        label, directory = item.split("=", 1)
        labels.append(label)
        results[label] = read_analysis(directory.rstrip("/"), args.signal)
    if len(labels) != 2:
        ap.error("exactly two analyses are compared")
    a, b = labels
    os.makedirs(args.output, exist_ok=True)

    lines = [f"# Fit comparison: {a} vs {b} (signal {args.signal})", ""]
    for block in ("significance", "limits"):
        keys = sorted(set(results[a][block]) | set(results[b][block]))
        if not keys:
            lines += [f"## {block}", "", "not available", ""]
            continue
        lines += [f"## {block}", "", f"| quantity | {a} | {b} | {b}/{a} |", "|---|---|---|---|"]
        for k in keys:
            va, vb = results[a][block].get(k), results[b][block].get(k)
            ratio = f"{vb / va:.4f}" if va and vb is not None else ""
            lines.append(f"| {k} | {'' if va is None else f'{va:.4f}'} | {'' if vb is None else f'{vb:.4f}'} | {ratio} |")
        lines.append("")

    if results[a]["poi"] or results[b]["poi"]:
        lines += ["## Signal strength (expected, Asimov)", "", "| analysis | POI | central | +unc | -unc |", "|---|---|---|---|---|"]
        for label in labels:
            for name, v in results[label]["poi"].items():
                lines.append(f"| {label} | {name} | {v['central']:.3f} | +{v['up']:.3f} | -{v['down']:.3f} |")
        lines.append("")

    names = sorted(set(results[a]["impacts"]) | set(results[b]["impacts"]),
                   key=lambda n: -max(results[x]["impacts"].get(n, {}).get("impact", 0.0) for x in labels))
    summary = {"analyses": {l: results[l] for l in labels}}
    if names:
        hl = [n for n in names if args.highlight.lower() in n.lower()]
        mcstat = [n for n in names if n.startswith("prop_bin")]
        syst = [n for n in names if n not in mcstat]
        lines += [f"## Impacts on r, summed in quadrature", "", f"| group | {a} | {b} | {b}/{a} |", "|---|---|---|---|"]
        groups = {f"'{args.highlight}' nuisances ({len(hl)})": hl, f"all systematic nuisances ({len(syst)})": syst,
                  f"bin-by-bin statistical ({len(mcstat)})": mcstat}
        summary["quadrature"] = {}
        for gname, gnames in groups.items():
            qa, qb = quad_sum(results[a]["impacts"], gnames), quad_sum(results[b]["impacts"], gnames)
            summary["quadrature"][gname] = {a: qa, b: qb}
            lines.append(f"| {gname} | {qa:.4f} | {qb:.4f} | {qb / qa:.3f} |" if qa else f"| {gname} | {qa:.4f} | {qb:.4f} | |")
        lines += ["", "## Impact of each nuisance on r", "",
                  f"| nuisance | {a} | {b} | {b}/{a} | constraint {a} | constraint {b} |", "|---|---|---|---|---|---|"]
        for n in syst + mcstat[:10]:
            ia, ib = results[a]["impacts"].get(n), results[b]["impacts"].get(n)
            fa = f"{ia['impact']:.4f}" if ia else ""
            fb = f"{ib['impact']:.4f}" if ib else ""
            ratio = f"{ib['impact'] / ia['impact']:.3f}" if ia and ib and ia["impact"] else ""
            ca = f"{ia['constraint']:.2f}" if ia else ""
            cb = f"{ib['constraint']:.2f}" if ib else ""
            lines.append(f"| {n} | {fa} | {fb} | {ratio} | {ca} | {cb} |")
        lines.append("")
        if hl:
            plot_impacts(hl, results, labels, f"Impact of the '{args.highlight}' nuisances on r ({args.signal}, expected)",
                         os.path.join(args.output, f"impacts_comparison_{args.highlight}.png"))
        plot_impacts(syst[:args.top], results, labels, f"Leading {min(args.top, len(syst))} systematic nuisances ({args.signal}, expected)",
                     os.path.join(args.output, "impacts_comparison_leading.png"))
    else:
        lines += ["## Impacts", "", "no impacts JSON found", ""]

    with open(os.path.join(args.output, "comparison.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.output, "comparison.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
