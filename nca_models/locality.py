"""Penalty on what a specialist changes where its rule does not act.

The diagnosis showed that with 8 rules even the ideal merge O fails: every specialist moves the
update a little on cells where its rule does not act, above all in states it never saw (those
made by the other rules), and with 8 specialists the small changes add up. The masked oracle Om,
where every specialist acts only on its own support, works. This penalty teaches that locality.

The states come from scenes where one other rule is active at a time, never two together, so no
data with combined rules is used, and only the states are taken, not their targets. On the cells
where the specialist's rule does not act the target is the update of the frozen base:

    leak = mean over those cells of || delta_spec(s) - delta_base(s) ||^2

which is exactly the term that specialist adds to O outside its support.
"""

import torch

from nca_sandbox.config import N_RULES, RULE_IDS, WX
from nca_sandbox.dataset import GeneratorConfig, SandboxGenerator
from nca_sandbox.simulator import border_mask

from .model import inject_events

RULE_NAMES = tuple(f"T{i + 1}" for i in range(N_RULES))


class LocalityPool:
    def __init__(self, rule, base, gen_cfg: GeneratorConfig, device, seed, n_scenes=28, ticks=48, every=4,
                 size=None, storage_dtype=torch.float16):
        """n_scenes scenes split among the other rules; one state every `every` ticks of each."""
        if rule not in RULE_IDS:
            raise ValueError(f"the locality penalty is for the specialists, not for {rule}")
        self.k = RULE_IDS[rule]
        self.others = [r for r in RULE_NAMES if r != rule]
        self.base, self.p = base, gen_cfg.sim
        self.size = size or gen_cfg.size
        self.gen = SandboxGenerator(gen_cfg, device=device, seed=seed)
        self.n, self.ticks, self.every, self.dtype = n_scenes, ticks, every, storage_dtype
        self.per_scene = len(range(0, ticks, every))
        self.states = self.targets = self.free = None
        self._fill(torch.arange(n_scenes))

    @torch.no_grad()
    def _fill(self, scenes):
        """(Re)generate the given scenes; scene i always belongs to rule others[i % 7]."""
        inner = ~border_mask(self.size, self.size, self.gen.device)
        for j, rule in enumerate(self.others):
            idx = scenes[scenes % len(self.others) == j]
            if len(idx) == 0:
                continue
            b = self.gen.sample(len(idx), rule, steps=self.ticks, keep_info=False, size=self.size)
            every = torch.ones(len(idx), N_RULES, dtype=torch.bool, device=self.gen.device)
            states, targets, free = [], [], []
            for t in range(0, self.ticks, self.every):
                x, m = b.trajectory[:, t], b.event_masks[:, t]
                s = inject_events(x, m, self.p)
                support = self.gen.sim.step(x, every, m, diagnostics=True)[1].support[:, self.k]
                states.append(s)
                targets.append(self.base.delta(s)[:, :WX])
                free.append(~support & inner)
            # rows of scene i are i * per_scene .. (i + 1) * per_scene - 1
            states, targets, free = (torch.stack(v, 1).flatten(0, 1) for v in (states, targets, free))
            rows = (idx[:, None] * self.per_scene + torch.arange(self.per_scene, device=idx.device)).flatten()
            if self.states is None:
                total = self.n * self.per_scene
                self.states = torch.empty((total, *s.shape[1:]), dtype=self.dtype, device=s.device)
                self.targets = torch.empty((total, WX, *s.shape[2:]), dtype=self.dtype, device=s.device)
                self.free = torch.empty((total, *s.shape[2:]), dtype=torch.bool, device=s.device)
            rows = rows.to(self.states.device)
            self.states[rows], self.targets[rows], self.free[rows] = states.to(self.dtype), targets.to(self.dtype), free

    def refresh(self, k):
        self._fill(torch.randperm(self.n, generator=self.gen.cpu_gen)[:k])

    def sample(self, batch):
        idx = torch.randint(len(self.states), (batch,), generator=self.gen.gen, device=self.states.device)
        return self.states[idx].float(), self.targets[idx].float(), self.free[idx]

    def all(self):
        return self.states.float(), self.targets.float(), self.free


def leak(model, states, targets, free):
    """Mean squared change of the update with respect to the base, on the free cells."""
    d = model.delta(states)[:, :WX] - targets
    w = free.unsqueeze(1)
    return ((d ** 2) * w).sum() / (w.sum() * WX).clamp(min=1)