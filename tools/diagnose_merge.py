"""Diagnosis M - G = (M - O) + (O - G) of the best merges, rule by rule.

    python -m tools.diagnose_merge --base runs/base/base_s0.pt --specialists runs2/specialists \
        --summary runs_merges/merge_summary.csv --sets pairs all --methods ta tsv

For every set of rules and every method in --methods, the merge M is rebuilt with the best
setting found by tools.merge (highest mean log retention in --summary, on the split, ticks and
scenes of the selection; lowest error when no setting has one) and compared, on the scenes where
exactly those rules are active, with:
- G, the simulator;
- O, the ideal merge: the updates of base and specialists summed, every rule with weight 1;
- O_<method>, the same with the weight the merge uses (alpha, or lam for ties), so that
  M - O_<method> is only what the nonlinearity of the network costs, and O - O_<method> what the
  smaller scale costs;
- the base and every specialist alone, the two ends of the scale;
- with --masked, also Om, the masked oracle: every specialist acts only where its rule acts in the
  simulator. Not a method, the ceiling of perfectly local specialists.

The cells are split as in nca_models.diagnosis (only_Ti, overlap, none). On the cells of rule i
alone the error of each model is turned into a log retention, as in tools.merge:
log(base / model) / log(base / specialist), 1 = as the specialist, 0 = as the base. Then, in the
one-step mode:
- works:   the merge keeps at least half (log retention of M >= 0.5);
- method:  the merge does not, but the ideal merge does (M - O is the problem);
- leak:    neither does, and O - G is larger than M - O: even summing the outputs fails on cells
           where only rule i acts, so the other specialist changes the update outside its rule;
- both:    neither does and M - O is the larger part.
On the overlap cells there is no single specialist to compare with, so only the errors are given.

Writes <out>/diagnosis_errors.csv (every error: set, mode, pair, mask), <out>/diagnosis_rules.csv
(one row per set, rule and method with the log retentions and the verdict) and, for every method,
<out>/diagnosis_matrix_<method>.png: the 8 x 8 matrices of one-step log retention of O, O_<method>
and M on the pairs, cell (i, j) = rule i (row) merged with rule j (column).
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nca_models.calibration import collect_cells
from nca_models.diagnosis import diagnose_split, window_mse
from nca_models.evaluate import ensure_split, open_split
from nca_models.model import load_nca
from nca_models.oracle import MaskedOracle, Oracle
from tools.figures import INK, INK_2
from tools.merge import parse_sets
from tools.merge_report import DIVERGING, keeps_map, load_summary
from nca_models.merging import NEEDS_CELLS, dataset_for, load_specialists, merge, merge_target, task_vectors

RULES = tuple(f"T{i}" for i in range(1, 9))
MODES = ("one_step", "rollout")


def pick_best(rows, guard=True):
    """Best setting per (set, method): highest mean log retention, or lowest error on the set's
    rules when the log retention is undefined for every setting (no specialist beats the base).
    With the guard the settings that do not make the whole map worse than the base come first, as in
    tools.merge_report; when a set has none, its best setting is taken anyway, so that its oracles
    are still diagnosed (main says so)."""
    out = {}
    for r in rows:
        k = (r["set"], r["method"])
        lr = r.get("lret_mean", float("nan"))
        score = (keeps_map(r) or not guard,) + ((1, lr) if math.isfinite(lr) else (0, -r.get("comb_rule", float("inf"))))
        if k not in out or score > out[k][0]:
            out[k] = (score, r)
    return {k: r for k, (_, r) in out.items()}

def log_position(base_err, err, spec_err):
    """log(base / err) / log(base / spec): 1 = as the specialist, 0 = as the base."""
    if not all(map(math.isfinite, (base_err, err, spec_err))) or min(base_err, err, spec_err) <= 0:
        return float("nan")
    gap = math.log(base_err / spec_err)
    return math.log(base_err / err) / gap if gap > 0 else float("nan")


def verdict(lret_m, lret_o, m_minus_o, o_minus_g):
    if not (math.isfinite(lret_m) and math.isfinite(lret_o)):
        return "n/a"
    if lret_m >= 0.5:
        return "works"
    if lret_o >= 0.5:
        return "method"
    return "leak" if o_minus_g > m_minus_o else "both"


def scale_for(row, n_rules):
    hp = row["hp"]
    if "alpha" in hp:
        return hp["alpha"]
    if "lam" in hp:
        return hp["lam"]
    return 1 / n_rules if row["method"] == "average" else None


def plot_matrices(panels, path, title):
    """panels: {title: 8 x 8 array}, rows = rule whose retention, columns = partner."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.8), squeeze=False)
    im = None
    for ax, (name, m) in zip(axes[0], panels.items()):
        im = ax.imshow(np.clip(m, -1, 1), cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(8):
            for j in range(8):
                if i == j:
                    continue
                v = m[i, j]
                ax.text(j, i, "n/a" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if np.isfinite(v) and abs(v) > 0.6 else INK)
        ax.set_xticks(range(8), RULES, fontsize=7, color=INK_2)
        ax.set_yticks(range(8), RULES, fontsize=7, color=INK_2)
        ax.set_xticks(np.arange(-0.5, 8), minor=True)
        ax.set_yticks(np.arange(-0.5, 8), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("merged with", fontsize=7, color=INK_2)
    axes[0, 0].set_ylabel("log retention of", fontsize=7, color=INK_2)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    cb.set_label("1 = as the specialist, 0 = as the base (cut at +-1)", fontsize=7, color=INK_2)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Diagnosis M - G = (M - O) + (O - G) of the best merges.")
    ap.add_argument("--base", required=True)
    ap.add_argument("--specialists", required=True)
    ap.add_argument("--which", default="best", choices=("last", "best"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary", required=True, help="merge_summary.csv written by tools.merge")
    ap.add_argument("--select-split", default="val")
    ap.add_argument("--select-steps", type=int, default=64)
    ap.add_argument("--select-n", type=int, default=64)
    ap.add_argument("--sets", nargs="+", default=["pairs", "all"])
    ap.add_argument("--methods", nargs="+", default=["ta", "tsv"])
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--out", default="results/diagnosis")
    ap.add_argument("--masked", action="store_true", help="add the masked oracle Om")
    ap.add_argument("--allow-worse-map", action="store_true",
                    help="pick the best setting even if it makes the whole map worse than the base")
    ap.add_argument("--network", action="store_true",
                    help="linearized specialists: read the merged weights with the ordinary NCA")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    sets = parse_sets(args.sets)
    needed = sorted({r for s in sets for r in s}, key=lambda r: int(r[1:]))
    base, base_meta = load_nca(args.base, args.device)
    specs = {r: m for r, (m, _) in load_specialists(Path(args.specialists), needed, args.seed, args.which,
                                                     args.device).items()}
    taus = task_vectors(base, specs)
    target = merge_target(base, specs, args.network)
    size = base_meta["train_cfg"]["size"]
    cells = collect_cells(base, needed, size=size, device=args.device) if set(args.methods) & set(NEEDS_CELLS) else None
    best = pick_best(load_summary(args.summary, args.select_split, args.select_steps, args.select_n),
                     guard=not args.allow_worse_map)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    err_rows, rule_rows = [], []
    for rules in sets:
        ds = dataset_for(rules)
        chosen = {k: best[(ds, k)] for k in args.methods if (ds, k) in best}
        worse = [k for k, r in chosen.items() if not keeps_map(r)]
        if worse and not args.allow_worse_map:
            print(f"{ds}: no setting of {worse} keeps the whole map at the base level, the best one is used anyway")
        if not chosen:
            print(f"{ds}: no merge of {args.methods} in the summary, skipped")
            continue
        models = {"base": base, **{f"spec_{r}": specs[r] for r in rules},
                  "O": Oracle(base, {r: specs[r] for r in rules}, 1.0)}
        pairs = [("base", "G"), ("O", "G")] + [(f"spec_{r}", "G") for r in rules]
        if args.masked:
            models["Om"] = MaskedOracle(base, {r: specs[r] for r in rules}, 1.0)
            pairs.append(("Om", "G"))
        for k, row in chosen.items():
            models[f"M_{k}"] = merge(target, {r: taus[r] for r in rules}, row["method"], cells=cells,
                                      **row["hp"])
            pairs += [(f"M_{k}", "G"), (f"M_{k}", "O")]
            scale = scale_for(row, len(rules))
            if scale is not None and abs(scale - 1.0) > 1e-9:
                models[f"O_{k}"] = Oracle(base, {r: specs[r] for r in rules}, scale)
                pairs += [(f"O_{k}", "G"), (f"M_{k}", f"O_{k}")]
        sp = open_split(ensure_split(args.splits_dir, ds, args.split, size, device=args.device), args.device)
        acc = diagnose_split(models, sp, rules, pairs, args.steps, args.n, modes=MODES)
        mse = {(mode, a, b, mask): window_mse(cell) for mode in MODES for (a, b), masks in acc[mode].items()
               for mask, cell in masks.items()}
        for (mode, a, b, mask), v in mse.items():
            err_rows.append({"set": ds, "mode": mode, "a": a, "b": b, "mask": mask, "mse": v,
                             "cells": float(acc[mode][(a, b)][mask]["cnt"].sum())})

        print(f"\n{ds}  (one tick from the true state; rollout in diagnosis_errors.csv)")
        if args.masked:
            line = []
            for r in rules:
                mask = f"only_{r}"
                lp = lambda a, mode: log_position(mse[(mode, "base", "G", mask)], mse[(mode, a, "G", mask)],
                                                  mse[(mode, f"spec_{r}", "G", mask)])
                line.append(f"{r} O {lp('O', 'one_step'):.2f} Om {lp('Om', 'one_step'):.2f} "
                            f"(rollout {lp('O', 'rollout'):.2f} / {lp('Om', 'rollout'):.2f})")
            print("  log retention of the ideal merge O and of the masked one Om:\n    " + "\n    ".join(line))
        for k, row in chosen.items():
            ok = f"O_{k}" if f"O_{k}" in models else "O"
            print(f"  {k} {row['setting']}")
            print(f"    {'cells':10s} {'base-G':>9s} {'spec-G':>9s} {'O-G':>9s} {'Ok-G':>9s} {'M-G':>9s} "
                  f"{'M-O':>9s} {'M-Ok':>9s}  {'lret O':>6s} {'O_k':>6s} {'M':>6s}  verdict")
            for mask in [f"only_{r}" for r in rules] + ["overlap", "none"]:
                g = lambda a, b="G", mode="one_step": mse[(mode, a, b, mask)]
                rule = mask[5:] if mask.startswith("only_") else None
                b_, s_ = g("base"), g(f"spec_{rule}") if rule else float("nan")
                o, ok_, m = g("O"), g(ok), g(f"M_{k}")
                mo, mok = g(f"M_{k}", "O"), g(f"M_{k}", ok)
                lo, lok, lm = (log_position(b_, x, s_) for x in (o, ok_, m))
                v = verdict(lm, lo, mo, o) if rule else ""
                fmt = lambda x: f"{x:9.2e}" if math.isfinite(x) else f"{'':>9s}"
                f2 = lambda x: f"{x:6.2f}" if math.isfinite(x) else f"{'':>6s}"
                print(f"    {mask:10s} {fmt(b_)} {fmt(s_)} {fmt(o)} {fmt(ok_)} {fmt(m)} {fmt(mo)} {fmt(mok)}  "
                      f"{f2(lo)} {f2(lok)} {f2(lm)}  {v}")
                if rule:
                    rb, rs = g("base", mode="rollout"), g(f"spec_{rule}", mode="rollout")
                    rule_rows.append({
                        "set": ds, "rule": rule, "partner": "+".join(r for r in rules if r != rule),
                        "method": k, "setting": row["setting"], "lret_O": lo, "lret_Ok": lok, "lret_M": lm,
                        "M_minus_O": mo, "M_minus_Ok": mok, "O_minus_G": o, "verdict": v,
                        "rollout_lret_O": log_position(rb, g("O", mode="rollout"), rs),
                        "rollout_lret_M": log_position(rb, g(f"M_{k}", mode="rollout"), rs)})
                    if args.masked:
                        rule_rows[-1].update({
                            "Om_minus_G": g("Om"), "lret_Om": log_position(b_, g("Om"), s_),
                            "rollout_lret_Om": log_position(rb, g("Om", mode="rollout"), rs)})

    for name, rows in (("diagnosis_errors.csv", err_rows), ("diagnosis_rules.csv", rule_rows)):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    if rule_rows:
        print("\nverdicts over the pairs (one tick): how many (rule, partner) cases fall in each")
        for k in args.methods:
            sel = [r for r in rule_rows if r["method"] == k and r["set"].count("+") == 1]
            counts = {v: sum(r["verdict"] == v for r in sel) for v in ("works", "method", "leak", "both", "n/a")}
            print(f"  {k:6s} " + "  ".join(f"{v} {c}" for v, c in counts.items()))
        for k in args.methods:
            sel = [r for r in rule_rows if r["method"] == k and r["set"] == "joint_full"]
            if sel:
                print(f"  {k:6s} all 8 rules: " + "  ".join(f"{r['rule']} {r['verdict']}" for r in sel))

    for k in args.methods:
        panels = {}
        for key, label in (("lret_O", "O, ideal merge (weight 1)"), ("lret_Ok", f"O_{k}, same weight as the merge"),
                           ("lret_M", f"M, merge ({k})")):
            m = np.full((8, 8), np.nan)
            for r in rule_rows:
                if r["method"] == k and r["set"].count("+") == 1:
                    m[RULES.index(r["rule"]), RULES.index(r["partner"])] = r[key]
            panels[label] = m
        if any(np.isfinite(m).any() for m in panels.values()):
            path = out / f"diagnosis_matrix_{k}.png"
            plot_matrices(panels, path, f"pairs, one tick from the true state: ideal merge, scaled ideal merge, "
                                        f"real merge ({k})")
            print(f"saved {path}")
    print(f"saved {out / 'diagnosis_errors.csv'} and {out / 'diagnosis_rules.csv'}")
    return rule_rows


if __name__ == "__main__":
    main()