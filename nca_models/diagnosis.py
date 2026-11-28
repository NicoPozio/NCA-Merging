"""Diagnosis of a merge: M - G = (M - O) + (O - G).

G is the simulator, M the merged NCA, O the ideal merge (nca_models.oracle). "A - B" is the squared
error between the states the two produce, measured on the channels W .. S. Two modes:

- one_step: every model takes one tick from the true state of the simulator, so errors do not
  pile up and each tick tells what the model gets wrong locally;
- rollout: every model runs on its own from the same initial state, as in the real use.

The error is split by cells, with the support mask of the simulator at that tick:

- only_Ti: cells where rule i acts and no other active rule does. The truth there is a single rule,
  so O - G on these cells is not a failure of "sum the parts" but leakage: the other specialist
  changing the update where its rule does not act;
- overlap: cells where two or more active rules act in the same tick, the only place where the
  truth can stop being a sum (priorities, clipping);
- none: cells where no rule acts, the base dynamics.

Models with needs_support = True (the masked oracle) get the support of the tick before each step:
in one_step the support of the simulator from the true state, in rollout the support the simulator
would have from the model's own state.
"""

import torch

from nca_sandbox.config import RULE_IDS, WX
from nca_sandbox.events import batch_event_masks


def masks_for(support, active, rules):
    """{name: (b, H, W) bool} from the support of the simulator (b, 8, H, W) and the active rules."""
    sup = support & active[:, :, None, None]
    count = sup.sum(1)
    out = {}
    for r in rules:
        k = RULE_IDS[r]
        out[f"only_{r}"] = sup[:, k] & (count == 1)
    out["overlap"] = count >= 2
    out["none"] = count == 0
    return out


@torch.no_grad()
def diagnose_split(models, split, rules, pairs, steps=64, n=64, chunk=32, modes=("one_step", "rollout")):
    """Squared errors between pairs of models, per mode, mask and tick.

    models: {name: model}; "G" is the simulator and must not be in it.
    pairs: list of (a, b) names, each a model name or "G".
    Returns {mode: {(a, b): {mask: {"sum": (steps,), "cnt": (steps,)}}}}; the mse of a window is
    sum / (cnt * channels)."""
    n = min(n, len(split.data["initial"]))
    device = split.device
    sim = split.sim
    for m in models.values():
        m.to(device).eval()
    mask_names = [f"only_{r}" for r in rules] + ["overlap", "none"]
    acc = {mode: {p: {k: {"sum": torch.zeros(steps, dtype=torch.float64),
                          "cnt": torch.zeros(steps, dtype=torch.float64)} for k in mask_names}
                  for p in pairs} for mode in modes}

    def add(mode, t, states, masks):
        for a, b in pairs:
            sq = ((states[a][:, :WX] - states[b][:, :WX]) ** 2).sum(1)            # (b, H, W)
            for k, m in masks.items():
                acc[mode][(a, b)][k]["sum"][t] += float((sq * m).sum())
                acc[mode][(a, b)][k]["cnt"][t] += float(m.sum())

    for start in range(0, n, chunk):
        idx = list(range(start, min(n, start + chunk)))
        x0 = split.data["initial"][idx].to(device)
        active = split.data["active"][idx].to(device)
        ev = batch_event_masks([split.data["events"][i] for i in idx], steps, *x0.shape[-2:], device)
        g = x0
        own = {name: x0.clone() for name in models}
        for t in range(steps):
            m_t = ev[:, t]
            g_next, info = sim.step(g, active, m_t, diagnostics=True)
            masks = masks_for(info.support, active, rules)
            if "one_step" in modes:
                for mdl in models.values():
                    if getattr(mdl, "needs_support", False):
                        mdl.support = info.support & active[:, :, None, None]
                states = {name: mdl(g, m_t) for name, mdl in models.items()}
                states["G"] = g_next
                add("one_step", t, states, masks)
            if "rollout" in modes:
                for name, mdl in models.items():
                    if getattr(mdl, "needs_support", False):
                        own_info = sim.step(own[name], active, m_t, diagnostics=True)[1]
                        mdl.support = own_info.support & active[:, :, None, None]
                own = {name: models[name](own[name], m_t) for name in models}
                add("rollout", t, {**own, "G": g_next}, masks)
            g = g_next
    return acc


def window_mse(cell, lo=1, hi=None):
    """mse of one (pair, mask) entry over ticks lo..hi, 1-based; nan if the mask is empty."""
    hi = hi or len(cell["sum"])
    s, c = float(cell["sum"][lo - 1:hi].sum()), float(cell["cnt"][lo - 1:hi].sum())
    return s / (c * WX) if c > 0 else float("nan")