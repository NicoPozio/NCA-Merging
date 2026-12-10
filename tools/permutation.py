"""Are the hidden neurons of the specialists still in the order of the base? (Git Re-Basin check)

    python -m tools.permutation --base runs/base/base_s0.pt --specialists runs2/specialists

For every specialist against the base, and for every pair of specialists, it prints how many of
the hidden neurons the best alignment moves. Zero everywhere means that permuting the neurons
cannot improve any merge: the aligned models are the models we already merge. As a control, every
specialist is also shuffled at random and aligned again: the order found must undo the shuffle.

Writes <out>/permutation.csv.
"""

import argparse
import csv
import itertools
from pathlib import Path

import torch

from nca_models.merging import load_specialists, state
from nca_models.model import load_nca
from nca_models.permutation import match_neurons, moved, permute

RULES = tuple(f"T{i}" for i in range(1, 9))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Permutation check of the specialists.")
    ap.add_argument("--base", required=True)
    ap.add_argument("--specialists", required=True, help="folder with <rule>_s<seed>[_best].pt")
    ap.add_argument("--rules", nargs="+", default=list(RULES))
    ap.add_argument("--which", default="best", choices=("last", "best"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/permutation")
    args = ap.parse_args(argv)

    base = state(load_nca(args.base)[0])
    specs = {r: state(m) for r, (m, _) in
             load_specialists(Path(args.specialists), args.rules, args.seed, args.which).items()}
    n = len(base["b1"])
    gen = torch.Generator().manual_seed(0)
    rows = []
    for r, sd in specs.items():
        shuffle = torch.randperm(n, generator=gen)
        found = match_neurons(sd, permute(sd, shuffle))
        rows.append({"a": "base", "b": r, "moved": moved(match_neurons(base, sd)), "neurons": n,
                     "control_recovered": n - moved(shuffle[found])})
    for a, b in itertools.combinations(specs, 2):
        rows.append({"a": a, "b": b, "moved": moved(match_neurons(specs[a], specs[b])), "neurons": n,
                     "control_recovered": ""})

    print(f"neurons moved by the best alignment, out of {n}")
    for row in rows:
        extra = f"   control: {row['control_recovered']}/{n} recovered" if row["a"] == "base" else ""
        print(f"  {row['a']:>4s} - {row['b']:4s} {row['moved']:4d}{extra}")
    if any(row["moved"] for row in rows if row["a"] == "base"):
        print("some neurons moved: compare ta and rebasin with tools.merge")
    else:
        print("every specialist is aligned with the base: rebasin is the same merge as ta")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "permutation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out / 'permutation.csv'}")
    return rows


if __name__ == "__main__":
    main()