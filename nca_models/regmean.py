"""RegMean: merge in closed form from the inputs of every layer (Jin et al., ICLR 2023).

For every linear layer, on its own, it looks for the weights W that give on the inputs X_i of
every specialist the same output as that specialist:

    min_W  sum_i c_i / n_i * || X_i (W - W_i) ||^2  +  ridge * || W - W_base ||^2

It is a least squares problem, solved exactly in terms of the Gram matrices X_i^T X_i. The inputs
carry a constant 1, so the bias is part of W. X_i is what specialist i itself reads: the
perception for the first layer, its own hidden activations for the second one. Once the layers
are put together the hidden activations are those of the merged network, so with a ReLU the
result is an approximation, as in the paper.

Two choices of cells:
- regmean:      random cells of the scenes of every rule, as in the paper;
- regmean_sup:  only the cells where the rule acts, plus the cells where no merged rule acts, on
                which the target is the base. Every specialist then counts only where it has
                something to say.

Every term is divided by its number of cells, so a rare rule weighs as much as a frequent one. The
ridge (relative to the mean diagonal of the Gram matrix) pulls towards the base the directions the
cells say nothing about.
"""

import torch

from nca_sandbox.config import RULE_IDS

ACTS = {"relu": torch.relu, "abs": torch.abs, "none": lambda z: z}


def _affine(sd, w, b):
    return torch.cat([sd[w], sd[b][:, None]], 1).double()


def _with_one(x):
    return torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], 1)


def _fit_layer(base_w, terms, ridge):
    """terms: list of (inputs with the constant, target weights, coefficient)."""
    d = base_w.shape[1]
    gram = torch.zeros(d, d, dtype=torch.float64)
    rhs = torch.zeros(d, base_w.shape[0], dtype=torch.float64)
    for x, w, c in terms:
        g = c * (x.T @ x) / len(x)
        gram += g
        rhs += g @ (w - base_w).T
    gram += ridge * gram.trace() / d * torch.eye(d, dtype=torch.float64)
    return base_w + torch.linalg.solve(gram, rhs).T


def _regmean(base_sd, terms, ridge, act):
    """terms: list of (perception inputs of some cells, weights to imitate there, coefficient)."""
    out = {k: v.clone() for k, v in base_sd.items()}
    terms = [(_with_one(x.double()), sd, c) for x, sd, c in terms if len(x)]
    if "W1" in base_sd:
        w = _fit_layer(_affine(base_sd, "W1", "b1"), [(x, _affine(sd, "W1", "b1"), c) for x, sd, c in terms], ridge)
        out["W1"], out["b1"] = w[:, :-1].float(), w[:, -1].float()
        terms = [(_with_one(ACTS[act](x @ _affine(sd, "W1", "b1").T)), sd, c) for x, sd, c in terms]
    w = _fit_layer(_affine(base_sd, "W2", "b2"), [(x, _affine(sd, "W2", "b2"), c) for x, sd, c in terms], ridge)
    out["W2"], out["b2"] = w[:, :-1].float(), w[:, -1].float()
    return out


def _specialist(base_sd, tau):
    return {k: base_sd[k] + tau[k] for k in base_sd}


def merge_regmean(base_sd, taus, cells, act="relu", ridge=1e-3):
    return _regmean(base_sd, [(cells[r].x_all, _specialist(base_sd, t), 1.0) for r, t in taus.items()], ridge, act)


def merge_regmean_sup(base_sd, taus, cells, act="relu", ridge=1e-3, base_weight=1.0):
    ids = [RULE_IDS[r] for r in taus]
    terms = [(cells[r].x_on, _specialist(base_sd, t), 1.0) for r, t in taus.items()]
    free = torch.cat([cells[r].x_all[~cells[r].sup_all[:, ids].any(1)] for r in taus])
    terms.append((free, base_sd, base_weight))
    return _regmean(base_sd, terms, ridge, act)