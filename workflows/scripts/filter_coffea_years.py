#!/usr/bin/env python3
"""Filter a merged coffea output file to a subset of years."""
import argparse
from coffea.util import load, save


def main():
    parser = argparse.ArgumentParser(description="Filter coffea histograms and cutflows by year.")
    parser.add_argument("input", help="Input .coffea file")
    parser.add_argument("output", help="Output .coffea file")
    parser.add_argument("--years", required=True, help="Comma-separated list of years to keep")
    args = parser.parse_args()

    years = [y.strip() for y in args.years.split(",") if y.strip()]
    data = load(args.input)
    for k, v in list(data.items()):
        if "hists" in k and isinstance(v, dict):
            for hname, h in list(v.items()):
                if hasattr(h, "axes") and "year" in [ax.name for ax in h.axes]:
                    keep = [y for y in years if y in h.axes["year"]]
                    if keep and len(keep) < len(h.axes["year"]):
                        v[hname] = h[{"year": keep}]
        elif k.startswith("cutFlow") and isinstance(v, dict):
            data[k] = {ds: val for ds, val in v.items() if any(y in ds for y in years)}
    save(data, args.output)


if __name__ == "__main__":
    main()
