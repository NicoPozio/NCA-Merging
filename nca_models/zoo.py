"""The models of the thesis, one command each.

    python -m nca_models.zoo base                          base NCA from random weights
    python -m nca_models.zoo specialists                   T1..T8 fine-tuned from the base
    python -m nca_models.zoo scratch                       T1..T8 from random weights
    python -m nca_models.zoo joint_single                  one NCA, every rule but always one at a time
    python -m nca_models.zoo joint_full                    one NCA, every rule always together
    python -m nca_models.zoo all                           the five groups in order

Checkpoints go to <out>/<group>/<name>.pt (last) and <name>_best.pt (best validation).
With --time-limit the run stops cleanly before the limit; launching the same command again skips
the finished models and resumes the interrupted one from <name>_resume.pt.
Budgets: a specialist gets --iters steps; the joint models get one specialist budget per rule,
so they see as many updates as all the specialists together.
Every model trained on the rules (specialists, scratch, joint) uses the same two-phase recipe:
phase 1 (--phase1-iters of the budget) learns the single tick (windows of 1 tick, loss weighted
towards the cells where the rule acts), phase 2 (the rest) trains on rollouts at the low --phase2-lr.
Rare rules (T4, T5) are not learned by rollout training alone. --phase1-iters 0 = rollout only.
With --p1-from DIR phase 1 is not trained again but taken from DIR (same names), after checking that
it was trained with the same settings: this is how a sweep on phase 2 reuses the earlier phase 1.
With --locality L the specialists also pay L times the penalty on what they change where their
rule does not act (nca_models.locality), in both phases. Give every value of L its own --out:
the checkpoint names do not change, and an --out trained with another value is refused.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from nca_sandbox.config import N_RULES

from .model import NCAConfig
from .train import TrainConfig, _comparable, resume_path, train

DEFAULTS = _comparable(TrainConfig())

RULE_NAMES = tuple(f"T{i + 1}" for i in range(N_RULES))
GROUPS = ("base", "specialists", "scratch", "joint_single", "joint_full")


class OutOfTime(Exception):
    pass


DEADLINE = None


def _run(name, out_dir, cfg, init, model_cfg, trainable="all"):
    out = Path(out_dir) / name
    final = Path(f"{out}.pt")
    if final.exists() and not resume_path(out).exists():
        done = torch.load(final, map_location="cpu", weights_only=False).get("train_cfg", {})
        for key in ("locality", "linearized"):
            if done.get(key, DEFAULTS[key]) != getattr(cfg, key):
                raise ValueError(f"{final} was trained with {key} {done.get(key, DEFAULTS[key])}, "
                                 f"not {getattr(cfg, key)}: use another --out")
        print(f"== {name}: already trained, skipped")
        return final
    print(f"\n== {name}: rules={cfg.rules} init={init} iters={cfg.iters} trainable={trainable}")
    res = train(cfg, init=init, model_cfg=model_cfg, trainable=trainable, out=out, deadline=DEADLINE)
    (out.parent / f"{out.name}_history.json").write_text(json.dumps(res.history, indent=1))
    if not res.finished:
        raise OutOfTime(name)
    return final


def _run_rules(name, out_dir, cfg, init, model_cfg, args, trainable="all", n_rules=1):
    """Two-phase recipe: one tick first, then rollouts. Phase 1 ends in <name>_p1.pt."""
    p1 = args.phase1_iters * n_rules
    if p1 == 0:
        return _run(name, out_dir, cfg, init, model_cfg, trainable)
    if p1 >= cfg.iters:
        raise ValueError(f"--phase1-iters x rules = {p1} must be below the budget {cfg.iters}")
    one_tick = replace(cfg, iters=p1, k_min=1, k_max=1, self_start_prob=0.0, support_share=0.5)
    if args.p1_from:
        init = str(_reuse_p1(Path(args.p1_from) / f"{name}_p1.pt", one_tick, init, model_cfg, trainable))
    else:
        init = str(_run(f"{name}_p1", out_dir, one_tick, init, model_cfg, trainable))
    rollout = replace(cfg, iters=cfg.iters - p1, lr=args.phase2_lr, lr_min=args.phase2_lr / 10)
    return _run(name, out_dir, rollout, init, model_cfg, trainable)


def _reuse_p1(path, one_tick, init, model_cfg, trainable):
    """Phase 1 does not depend on the phase 2 settings, so a sweep on phase 2 can start from the
    phase 1 checkpoints of an earlier run. We only accept them if they were trained exactly as this
    run would train them (the device may differ)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: --p1-from must point to the --out of an earlier run")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    expected = _comparable(one_tick)
    # settings added after a checkpoint was written count with their default value
    found = {**DEFAULTS, **{k: v for k, v in ck["train_cfg"].items() if k != "device"}}
    found["locality_base"] = Path(found["locality_base"]).name
    diff = {k: (found.get(k), v) for k, v in expected.items() if found.get(k) != v}
    if Path(ck["init"]).name != Path(init).name:
        diff["init"] = (ck["init"], init)
    if ck["trainable"] != trainable:
        diff["trainable"] = (ck["trainable"], trainable)
    if ck["model_cfg"] != model_cfg.to_dict():
        diff["model_cfg"] = (ck["model_cfg"], model_cfg.to_dict())
    if diff:
        lines = "\n".join(f"  {k}: found {a}, expected {b}" for k, (a, b) in diff.items())
        raise ValueError(f"{path} was trained with different phase 1 settings:\n{lines}")
    print(f"== phase 1 reused from {path}")
    return path


def _arch(args):
    """Name tag for a non-default network, so the width and activation variants never skip or
    overwrite each other's checkpoints."""
    return "" if (args.hidden, args.act) == (128, "relu") else f"_h{args.hidden}_{args.act}"


def base_path(args):
    return Path(args.base) if args.base else Path(args.out) / "base" / f"base{_arch(args)}_s{args.seed}.pt"


def run_group(group, args):
    model_cfg = NCAConfig(hidden=args.hidden, act=args.act)
    common = TrainConfig(batch=args.batch, seed=args.seed, size=args.size,
                         **({"device": args.device} if args.device else {}))
    suffix = f"{_arch(args)}_s{args.seed}"
    # one recipe for every model trained on the rules (specialists, scratch, joint): only the base keeps its own
    tuned = {"lr": args.lr, "lr_min": args.lr / 10, "k_max": args.k_max}

    if group == "base":
        cfg = replace(common, rules="base", iters=args.base_iters)
        return [_run(f"base/base{suffix}", args.out, cfg, "random", model_cfg)]

    if group in ("specialists", "scratch"):
        paths = []
        for rule in args.rules:
            cfg = replace(common, rules=rule, iters=args.iters, **tuned)
            if group == "specialists":
                init = base_path(args)
                if not init.exists():
                    raise FileNotFoundError(f"{init} not found: train the base first or pass --base")
                tag = "_last" if args.trainable == "last" else ""
                if args.locality > 0:
                    cfg = replace(cfg, locality=args.locality, locality_base=str(init))
                if args.linearized:
                    cfg = replace(cfg, linearized=True)
                paths.append(_run_rules(f"specialists/{rule}{tag}{suffix}", args.out, cfg, str(init), model_cfg,
                                        args, args.trainable))
            else:
                paths.append(_run_rules(f"scratch/{rule}{suffix}", args.out, cfg, "random", model_cfg, args))
        return paths

    if group in ("joint_single", "joint_full"):
        iters = args.joint_iters or args.iters * len(args.rules)
        cfg = replace(common, rules=group, iters=iters, ambiguity_mask=not args.no_ambiguity_mask, **tuned)
        init = "random" if args.joint_init == "random" else str(base_path(args))
        tag = "_nomask" if group == "joint_single" and args.no_ambiguity_mask else ""
        tag += "_rand" if args.joint_init == "random" else ""
        return [_run_rules(f"{group}/{group}{tag}{suffix}", args.out, cfg, init, model_cfg, args,
                           n_rules=len(args.rules))]

    raise ValueError(group)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the NCAs of the merging thesis.")
    ap.add_argument("group", choices=GROUPS + ("all",))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=128, help="0 = no hidden layer (linear NCA)")
    ap.add_argument("--act", default="relu", choices=("relu", "abs", "none"))
    ap.add_argument("--base-iters", type=int, default=20000)
    ap.add_argument("--iters", type=int, default=5000, help="steps per specialist")
    ap.add_argument("--lr", type=float, default=1e-3, help="peak lr of specialists, scratch and joint models")
    ap.add_argument("--k-max", type=int, default=64, help="longest training window of the same models")
    ap.add_argument("--phase1-iters", type=int, default=2000,
                    help="one-tick steps per rule at the start of the budget (0 = rollout only)")
    ap.add_argument("--phase2-lr", type=float, default=1e-4, help="peak lr of the rollout phase")
    ap.add_argument("--p1-from", default=None,
                    help="--out of an earlier run: take the phase 1 checkpoints from there instead of training them")
    ap.add_argument("--joint-iters", type=int, default=None, help="default: --iters x number of rules")
    ap.add_argument("--rules", nargs="+", default=list(RULE_NAMES), choices=RULE_NAMES)
    ap.add_argument("--base", default=None, help="base checkpoint (default: <out>/base/base_s<seed>.pt)")
    ap.add_argument("--trainable", default="all", choices=("all", "last"),
                    help="specialists only: 'last' trains W2, b2 (experiment E1)")
    ap.add_argument("--locality", type=float, default=0.0,
                    help="specialists only: weight of the penalty outside the support (0 = off)")
    ap.add_argument("--linearized", action="store_true",
                    help="specialists only: train the first-order expansion of the base in its weights")
    ap.add_argument("--joint-init", default="base", choices=("base", "random"))

    ap.add_argument("--no-ambiguity-mask", action="store_true",
                    help="joint_single: keep the loss on cells where an inactive rule would act")
    ap.add_argument("--time-limit", type=float, default=None,
                    help="hours after which the current model is saved and the run stops")
    args = ap.parse_args(argv)

    global DEADLINE
    DEADLINE = None if args.time_limit is None else time.time() + args.time_limit * 3600
    try:
        for group in (GROUPS if args.group == "all" else (args.group,)):
            run_group(group, args)
    except OutOfTime as stop:
        print(f"\nTime limit reached during {stop}: launch the same command again to resume.")
        return False
    return True


if __name__ == "__main__":
    main()