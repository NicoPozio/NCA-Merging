import copy
import tempfile
from pathlib import Path

import pytest
import torch
from torch.func import functional_call, jvp

from nca_models.merging import merge, merge_target, task_vectors
from nca_models.model import NCA, LinearizedNCA, NCAConfig, load_nca, save_nca
from nca_models.oracle import Oracle
from nca_models.train import TrainConfig, train
from nca_models.zoo import main as zoo_main
from tools.merge import same_weights

SIZE = 12


def _base(tmp=None, act="relu"):
    torch.manual_seed(0)
    m = NCA(NCAConfig(act=act))
    with torch.no_grad():
        m.W2.normal_(0, 0.05)
        m.b1.normal_(0, 0.1)
    path = None
    if tmp is not None:
        path = Path(tmp) / "base.pt"
        save_nca(path, m, rules="base")
    return m, path


def _moved(model, seed, scale=0.02):
    """A copy of model with every weight moved at random, like a short fine-tuning."""
    g = torch.Generator().manual_seed(seed)
    out = copy.deepcopy(model)
    with torch.no_grad():
        for p in out.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return out


def _state(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(2, 20, SIZE, SIZE, generator=g)


def test_starts_as_base():
    base, _ = _base()
    lin = LinearizedNCA.around(base)
    x = _state()
    assert torch.allclose(lin.delta(x), base.delta(x), atol=1e-6)
    assert lin.state_dict().keys() == base.state_dict().keys()


@pytest.mark.parametrize("act", ["relu", "abs", "none"])
def test_matches_jacobian(act):
    base, _ = _base(act=act)
    lin = _moved(LinearizedNCA.around(base), seed=2)
    x = _state()
    theta0 = {k: v.detach() for k, v in base.named_parameters()}
    tau = {k: (v - theta0[k]).detach() for k, v in lin.named_parameters()}
    # the update of the ordinary network and its derivative along tau, from autograd
    d0, jt = jvp(lambda p: functional_call(_Delta(base), {f"m.{k}": v for k, v in p.items()}, (x,)),
                 (theta0,), (tau,))
    assert torch.allclose(lin.delta(x), d0 + jt, atol=1e-5)


class _Delta(torch.nn.Module):
    """forward is the update of the wrapped NCA, so functional_call can differentiate it."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        return self.m.delta(x)


def test_ta_merge_is_oracle():
    base, _ = _base()
    specs = {r: _moved(LinearizedNCA.around(base), seed=i) for i, r in enumerate(("T1", "T6", "T7"), 3)}
    target = merge_target(base, specs)
    assert isinstance(target, LinearizedNCA) and merge_target(base, specs, network=True) is base
    taus = task_vectors(base, specs)
    x = _state()
    for alpha in (1.0, 0.3):
        m = merge(target, taus, "ta", alpha=alpha)
        o = Oracle(base, specs, alpha)
        assert torch.allclose(m.delta(x), o.delta(x), atol=1e-5)
        assert torch.allclose(m(x), o(x), atol=1e-5)
    # the ordinary network reads the same weights, and there it is not O
    m = merge(base, taus, "ta", alpha=1.0)
    assert not isinstance(m, LinearizedNCA) and not torch.allclose(m.delta(x), Oracle(base, specs).delta(x), atol=1e-5)


def test_target_needs_same_center():
    base, _ = _base()
    other = LinearizedNCA.around(_moved(base, seed=9))
    with pytest.raises(ValueError):
        merge_target(base, {"T1": LinearizedNCA.around(base), "T2": other})
    with pytest.raises(ValueError):
        merge_target(base, {"T1": LinearizedNCA.around(base), "T2": _moved(base, seed=1)})


def test_save_load_keeps_center():
    with tempfile.TemporaryDirectory() as tmp:
        base, _ = _base()
        lin = _moved(LinearizedNCA.around(base), seed=4)
        path = Path(tmp) / "lin.pt"
        save_nca(path, lin, rules="T1")
        back, ck = load_nca(path)
        assert isinstance(back, LinearizedNCA) and set(ck["state_dict"]) == {"W1", "b1", "W2", "b2"}
        x = _state()
        assert torch.allclose(back.delta(x), lin.delta(x), atol=1e-6)
        assert all(torch.equal(back.center()[k], base.state_dict()[k]) for k in ck["linearize_at"])
        # the same weights in an ordinary NCA are a different model, so the merge is saved again
        plain = copy.deepcopy(base)
        plain.load_state_dict(lin.state_dict())
        assert same_weights(path, lin) and not same_weights(path, plain)


def test_train_keeps_center():
    with tempfile.TemporaryDirectory() as tmp:
        base, bp = _base(tmp)
        cfg = TrainConfig(rules="T1", iters=6, batch=2, k_min=1, k_max=1, self_start_prob=0.0, pool_scenes=4,
                          pool_ticks=4, val_scenes=2, val_ticks=4, eval_every=3, size=SIZE, device="cpu",
                          lr=3e-3, linearized=True)
        res = train(cfg, init=str(bp), out=Path(tmp) / "T1", log=lambda *_: None)
        assert isinstance(res.model, LinearizedNCA)
        assert all(torch.equal(res.model.center()[k], base.state_dict()[k]) for k in base.state_dict())
        assert any(not torch.equal(res.model.state_dict()[k], base.state_dict()[k]) for k in base.state_dict())
        # continued from its own checkpoint it keeps the same center
        res2 = train(cfg, init=str(Path(tmp) / "T1.pt"), log=lambda *_: None)
        assert all(torch.equal(res2.model.center()[k], base.state_dict()[k]) for k in base.state_dict())
        with pytest.raises(ValueError):
            train(TrainConfig(rules="T1", iters=1, size=SIZE, device="cpu"), init=str(Path(tmp) / "T1.pt"),
                  log=lambda *_: None)
        with pytest.raises(ValueError):
            train(TrainConfig(rules="T1", iters=1, size=SIZE, device="cpu", linearized=True), log=lambda *_: None)


def test_zoo_linearized_needs_own_out():
    with tempfile.TemporaryDirectory() as tmp:
        args = ["--out", tmp, "--size", str(SIZE), "--batch", "2", "--base-iters", "2", "--iters", "3",
                "--phase1-iters", "1", "--rules", "T1", "--device", "cpu"]
        zoo_main(["base"] + args)
        zoo_main(["specialists", "--linearized", "--locality", "2"] + args)
        base, _ = load_nca(Path(tmp) / "base" / "base_s0.pt")
        for name in ("T1_s0_p1.pt", "T1_s0.pt"):
            model, ck = load_nca(Path(tmp) / "specialists" / name)
            assert isinstance(model, LinearizedNCA) and ck["train_cfg"]["linearized"]
            assert all(torch.equal(model.center()[k], base.state_dict()[k]) for k in base.state_dict())
        with pytest.raises(ValueError):
            zoo_main(["specialists", "--locality", "2"] + args)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for fn in tests:
        if fn is test_matches_jacobian:
            for act in ("relu", "abs", "none"):
                fn(act)
        else:
            fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} tests passed")