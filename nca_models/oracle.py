"""The ideal merge O: base and specialists run on the same state and their updates are summed,
counting the base once:

    delta_O(s) = delta_base(s) + sum_i c_i * (delta_i(s) - delta_base(s))

with c_i = 1 for the ideal merge. It is what merging the weights would give if the network were
linear in its weights; the merge M differs from it because of the ReLU and of the interference in
the weights. With c_i = alpha it is the output-space twin of task arithmetic with that alpha, so
M - O_alpha isolates what the nonlinearity costs at the scale the merge actually uses.

O steps exactly like an NCA (events injected, additive update, clipping, wind and border), so it
can be rolled out and evaluated with the same code.
"""

import torch.nn as nn

from nca_sandbox.config import RULE_IDS

from .model import NCA


class Oracle(nn.Module):
    def __init__(self, base, specialists, coef=1.0):
        super().__init__()
        self.base = base
        self.specs = nn.ModuleDict(specialists)
        self.coef = ({r: float(coef[r]) for r in specialists} if isinstance(coef, dict)
                     else {r: float(coef) for r in specialists})
        self.p = base.p
        self.cfg = base.cfg

    def delta(self, s):
        d0 = self.base.delta(s)
        out = d0
        for rule, spec in self.specs.items():
            out = out + self.coef[rule] * (spec.delta(s) - d0)
        return out

    # the same tick as an NCA: only delta changes
    forward = NCA.forward
    rollout = NCA.rollout


class MaskedOracle(Oracle):
    """O where every specialist acts only on the cells where its rule acts in the simulator, and
    the base everywhere else:

        delta(s) = delta_base(s) + sum_i c_i * support_i * (delta_i(s) - delta_base(s))

    It is not a method, since it reads the true support, but the ceiling of a merge of perfectly
    local specialists: if it works where O fails, what O lacks is only locality. The support of the
    tick, (B, 8, H, W) bool, is set in self.support before every call (needs_support tells the
    diagnosis to do it)."""

    needs_support = True

    def __init__(self, base, specialists, coef=1.0):
        super().__init__(base, specialists, coef)
        self.support = None

    def delta(self, s):
        if self.support is None:
            raise RuntimeError("set MaskedOracle.support before calling it")
        d0 = self.base.delta(s)
        out = d0
        for rule, spec in self.specs.items():
            m = self.support[:, RULE_IDS[rule]].unsqueeze(1).to(d0.dtype)
            out = out + self.coef[rule] * m * (spec.delta(s) - d0)
        return out