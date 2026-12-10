"""Cells used by the merge methods that need data (RegMean).

For every rule we simulate scenes where only that rule is active, never a combination, and keep
two random samples of cells, described by what the MLP of the NCA reads (the 80 perception
inputs, after the events of the tick):

- all: any cell of those scenes;
- on:  only the cells where the rule acts (its support in the simulator).

Next to the inputs we keep which of the 8 rules would act on the cell, so the cells where none of
the merged rules acts can be picked out. The scenes come from their own seed, so they are neither
the validation nor the test ones.
"""

from dataclasses import dataclass

import torch

from nca_sandbox.config import N_RULES, RULE_IDS
from nca_sandbox.dataset import GeneratorConfig, SandboxGenerator
from nca_sandbox.simulator import border_mask

from .model import NCA, inject_events

CALIBRATION_SEED = 3000       # val uses 1000, test 2000


@dataclass
class RuleCells:
    x_all: torch.Tensor       # (n, 80) inputs of random cells
    sup_all: torch.Tensor     # (n, 8) bool, rules that act on them
    x_on: torch.Tensor        # (m, 80) inputs of cells where the rule acts


def _pick(mask, n, gen):
    """At most n random positions (tick, scene, row, column) among the True cells of the mask."""
    pos = torch.nonzero(mask)
    if len(pos) > n:
        pos = pos[torch.randperm(len(pos), generator=gen)[:n].to(pos.device)]
    return pos


def _inputs(nca, states, pos):
    """Perception inputs of the chosen cells; states is (ticks, B, 20, H, W)."""
    out = torch.empty(len(pos), nca.kernels.shape[0], device=states.device)
    for t in range(states.shape[0]):
        sel = torch.nonzero(pos[:, 0] == t).flatten()
        if len(sel):
            _, b, i, j = pos[sel].T
            out[sel] = nca.perceive(states[t])[b, :, i, j]
    return out


@torch.no_grad()
def collect_cells(base_model, rules, scenes=64, ticks=64, cells=20000, size=32, seed=CALIBRATION_SEED, device="cpu"):
    """{rule: RuleCells} for the given rules, on the simulator the models were trained with."""
    p = base_model.p
    nca = NCA(base_model.cfg, p).to(device)
    out = {}
    for rule in rules:
        k = RULE_IDS[rule]
        gen = SandboxGenerator(GeneratorConfig(size=size, sim=p), device=device, seed=seed + k)
        cpu_gen = torch.Generator().manual_seed(seed + k)
        b = gen.sample(scenes, rule, ticks, keep_info=False)
        # supports of the 8 rules on the states of the single-rule scenes; the next state is thrown away
        every = torch.ones(scenes, N_RULES, dtype=torch.bool, device=device)
        states, sup = [], []
        for t in range(ticks):
            x, m = b.trajectory[:, t], b.event_masks[:, t]
            states.append(inject_events(x, m, p))
            sup.append(gen.sim.step(x, every, m, diagnostics=True)[1].support)
        states, sup = torch.stack(states), torch.stack(sup)                    # (ticks, B, 20 | 8, H, W)
        inner = ~border_mask(size, size, device)
        pos_all = _pick(inner.expand(ticks, scenes, size, size), cells, cpu_gen)
        pos_on = _pick(sup[:, :, k] & inner, cells, cpu_gen)
        if len(pos_on) == 0:
            raise ValueError(f"{rule} never acts in the calibration scenes: use more scenes or ticks")
        t, s, i, j = pos_all.T
        out[rule] = RuleCells(_inputs(nca, states, pos_all).cpu(), sup[t, s, :, i, j].cpu(),
                              _inputs(nca, states, pos_on).cpu())
    return out