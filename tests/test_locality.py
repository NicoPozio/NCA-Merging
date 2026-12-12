import copy
import tempfile
from pathlib import Path

import pytest
import torch

from nca_models.locality import LocalityPool, leak
from nca_models.model import NCA, load_nca, save_nca
from nca_models.train import TrainConfig, train
from nca_models.zoo import main as zoo_main
from nca_sandbox.config import RULE_IDS, WX
from nca_sandbox.dataset import GeneratorConfig
from tools.diagnose_merge import pick_best
from tools.merge_report import best_per, keeps_map

SIZE = 12


def _base(tmp):
    torch.manual_seed(0)
    m = NCA()
    with torch.no_grad():
        m.W2.normal_(0, 0.01)
    path = Path(tmp) / "base.pt"
    save_nca(path, m, rules="base")
    return m, str(path)


def _pool(base, rule="T1", seed=0):
    return LocalityPool(rule, base, GeneratorConfig(size=SIZE), "cpu", seed, n_scenes=7, ticks=8, every=4, size=SIZE)


def test_pool_targets_are_base_updates():
    with tempfile.TemporaryDirectory() as tmp:
        base, _ = _base(tmp)
        pool = _pool(base)
        states, targets, free = pool.all()
        assert states.shape == (14, 20, SIZE, SIZE) and targets.shape == (14, WX, SIZE, SIZE)
        assert torch.allclose(targets, base.delta(states)[:, :WX], atol=1e-2)
        # the border never counts, and the base has no leak by definition
        assert not free[:, 0].any() and not free[:, :, -1].any()
        assert float(leak(base, states, targets, free)) < 1e-5


def test_pool_free_cells_exclude_own_rule():
    with tempfile.TemporaryDirectory() as tmp:
        base, _ = _base(tmp)
        pool = _pool(base, "T3")
        assert pool.others == ["T1", "T2", "T4", "T5", "T6", "T7", "T8"]
        sim = pool.gen.sim
        s = pool.states[:4].float()
        # states are already after the events, so stepping them again with no events gives the same support
        sup = sim.step(s, torch.ones(4, 8, dtype=torch.bool), None, diagnostics=True)[1].support[:, RULE_IDS["T3"]]
        assert not (pool.free[:4] & sup).any()
        with pytest.raises(ValueError):
            _pool(base, "joint_full")


def test_leak_measures_changes_outside_support():
    with tempfile.TemporaryDirectory() as tmp:
        base, _ = _base(tmp)
        states, targets, free = _pool(base).all()
        spec = copy.deepcopy(base)
        with torch.no_grad():
            spec.b2.add_(0.1)
        # a constant shift of 0.1 on the 18 written channels of every free cell
        assert abs(float(leak(spec, states, targets, free)) - 0.01) < 1e-3


def test_train_lowers_leak():
    with tempfile.TemporaryDirectory() as tmp:
        base, bp = _base(tmp)
        spec = copy.deepcopy(base)
        with torch.no_grad():
            spec.b2.add_(0.05)
        sp = Path(tmp) / "spec.pt"
        save_nca(sp, spec, rules="T1")
        cfg = TrainConfig(rules="T1", iters=30, batch=2, k_min=1, k_max=1, self_start_prob=0.0, pool_scenes=4,
                          pool_ticks=4, val_scenes=2, val_ticks=4, eval_every=10, size=SIZE, device="cpu",
                          lr=3e-3, locality=100.0, locality_base=bp)
        res = train(cfg, init=str(sp), log=lambda *_: None)
        assert res.history[-1]["val_leak"] < 0.5 * res.history[0]["val_leak"]
        with pytest.raises(ValueError):
            train(TrainConfig(rules="T1", iters=1, size=SIZE, device="cpu", locality=1.0), log=lambda *_: None)


def test_zoo_locality_needs_own_out():
    with tempfile.TemporaryDirectory() as tmp:
        args = ["--out", tmp, "--size", str(SIZE), "--batch", "2", "--base-iters", "2", "--iters", "3",
                "--phase1-iters", "1", "--rules", "T1", "--device", "cpu"]
        zoo_main(["base"] + args)
        zoo_main(["specialists", "--locality", "2"] + args)
        for name in ("T1_s0_p1.pt", "T1_s0.pt"):
            _, ck = load_nca(Path(tmp) / "specialists" / name)
            assert ck["train_cfg"]["locality"] == 2.0 and ck["train_cfg"]["locality_base"].endswith("base_s0.pt")
        with pytest.raises(ValueError):
            zoo_main(["specialists"] + args)


def test_selection_keeps_map():
    rows = [{"set": "T1+T2", "method": "ta", "lret_mean": 0.5, "comb_all": 2.0, "base_all": 1.0},
            {"set": "T1+T2", "method": "ta", "lret_mean": 0.1, "comb_all": 0.9, "base_all": 1.0},
            {"set": "T1+T3", "method": "ta", "lret_mean": 0.3, "comb_all": 1.5, "base_all": 1.0}]
    assert not keeps_map(rows[0]) and keeps_map(rows[1])
    best = best_per(rows, lambda r: (r["set"], r["method"]), guard=True)
    assert best[("T1+T2", "ta")]["lret_mean"] == 0.1 and ("T1+T3", "ta") not in best
    assert best_per(rows, lambda r: (r["set"], r["method"]), guard=False)[("T1+T2", "ta")]["lret_mean"] == 0.5
    assert pick_best(rows)[("T1+T2", "ta")]["lret_mean"] == 0.1
    # the diagnosis falls back to the best setting when none keeps the map, to still diagnose the oracles
    assert pick_best(rows)[("T1+T3", "ta")]["lret_mean"] == 0.3
    assert pick_best(rows, guard=False)[("T1+T2", "ta")]["lret_mean"] == 0.5


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} tests passed")