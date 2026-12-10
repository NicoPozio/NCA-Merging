"""Alignment of the hidden neurons of two NCAs (Git Re-Basin, paper 22).

Swapping two hidden neurons, together with the weights that enter and leave them, does not change
what the network computes, so two networks can do the same thing with their neurons in a different
order and average badly. With a single hidden layer the best order is an assignment problem,
solved exactly by the Hungarian algorithm: we match every neuron of `ref` with the neuron of `sd`
whose weights (row of W1, bias, column of W2) are the most similar.

Our specialists start from the same base, so we expect the identity: this is a check.
"""

import torch
from scipy.optimize import linear_sum_assignment


def _neurons(sd):
    """(hidden, 80 + 1 + 20): everything that enters and leaves each hidden neuron."""
    return torch.cat([sd["W1"], sd["b1"][:, None], sd["W2"].T], 1).double().cpu()


def match_neurons(ref, sd):
    """perm such that neuron perm[i] of `sd` is the one that matches neuron i of `ref`."""
    if "W1" not in ref:
        raise ValueError("a network without hidden layer has no neurons to match")
    similarity = _neurons(ref) @ _neurons(sd).T
    _, cols = linear_sum_assignment(similarity.numpy(), maximize=True)
    return torch.as_tensor(cols)


def permute(sd, perm):
    """The same network with its hidden neurons in the order given by perm."""
    out = {k: v.clone() for k, v in sd.items()}
    out["W1"], out["b1"], out["W2"] = sd["W1"][perm], sd["b1"][perm], sd["W2"][:, perm]
    return out


def moved(perm):
    """How many neurons are not matched with themselves."""
    return int((perm != torch.arange(len(perm))).sum())