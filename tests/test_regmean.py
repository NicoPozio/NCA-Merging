import copy
import tempfile
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from nca_models.calibration import RuleCells, collect_cells
from nca_models.merging import merge, merge_average, merge_rebasin, merge_ta, state, task_vectors
from nca_models.model import NCA, NCAConfig, save_nca
from nca_models.permutation import match_neurons, moved, permute
from nca_models.train import TrainConfig
from nca_sandbox.config import RULE_IDS
from nca_sandbox.dataset import save_split
from tools.diagnose_merge import main as diagnose_main
from tools.merge import main as merge_main
from tools.merge_report import main as report_main
from tools.permutation import main as permutation_main

SIZE = 12
STEPS = 8


def _noisy(model, seed, scale=0.01):
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * scale)
    return m


def _setup(cfg=None):
    torch.manual_seed(0)
    base = _noisy(NCA(cfg), 9, 0.1)
    specs = {"T1": _noisy(base, 1), "T2": _noisy(base, 2)}
    return base, specs, task_vectors(base, specs)


def _random_cells(n=2000, same=False):
    x = {r: torch.rand(n, 80, generator=torch.Generator().manual_seed(0 if same else i))
         for i, r in enumerate(("T1", "T2"))}
    return {r: RuleCells(v, torch.zeros(n, 8, dtype=torch.bool), v) for r, v in x.items()}


def _close(a, b, atol=1e-4):
    return all(torch.allclose(a[k], b[k], atol=atol) for k in a)


def test_permute_keeps_function():
    base, _, _ = _setup()
    perm = torch.randperm(128)
    other = copy.deepcopy(base)
    other.load_state_dict(permute(state(base), perm))
    x = torch.rand(2, 20, SIZE, SIZE)
    assert torch.allclose(base.delta(x), other.delta(x), atol=1e-5)


def test_match_undoes_shuffle():
    base, specs, taus = _setup()
    b, s = state(base), state(specs["T1"])
    assert moved(match_neurons(b, s)) == 0
    shuffled = permute(s, torch.randperm(128))
    assert _close(permute(shuffled, match_neurons(b, shuffled)), s)
    # rebasin does not care about the order of the neurons, ta does
    taus_sh = task_vectors(b, {"T1": shuffled, "T2": state(specs["T2"])})
    assert _close(merge_rebasin(b, taus_sh, 0.5), merge_ta(b, taus, 0.5))
    assert not _close(merge_ta(b, taus_sh, 0.5), merge_ta(b, taus, 0.5))


def test_regmean_one_specialist():
    base, specs, taus = _setup()
    cells = _random_cells()
    one = merge(base, {"T1": taus["T1"]}, "regmean", cells=cells, ridge=1e-10)
    # a neuron that is never on in those cells keeps the weights of the base, so we compare outputs
    out = lambda sd, x: torch.relu(x @ sd["W1"].T + sd["b1"]) @ sd["W2"].T + sd["b2"]
    x = cells["T1"].x_all
    assert torch.allclose(out(state(one), x), out(state(specs["T1"]), x), atol=1e-4)


def test_regmean_first_layer_is_average_on_same_cells():
    base, _, taus = _setup()
    out = state(merge(base, taus, "regmean", cells=_random_cells(same=True), ridge=1e-10))
    avg = merge_average(state(base), taus)
    assert torch.allclose(out["W1"], avg["W1"], atol=1e-4) and torch.allclose(out["b1"], avg["b1"], atol=1e-4)


def test_regmean_separate_directions():
    # the two rules read different inputs: every specialist is kept whole on its own cells
    base, specs, taus = _setup(NCAConfig(hidden=0, act="none"))
    cells = _random_cells()
    cells["T1"].x_on[:, 40:] = 0
    cells["T2"].x_on[:, :40] = 0
    for tv in taus.values():
        tv["b2"].zero_()
    m = state(merge(base, taus, "regmean_sup", cells=cells, ridge=1e-12, base_weight=1e-9))
    b = state(base)
    assert torch.allclose(m["W2"][:, :40], (b["W2"] + taus["T1"]["W2"])[:, :40], atol=1e-3)
    assert torch.allclose(m["W2"][:, 40:], (b["W2"] + taus["T2"]["W2"])[:, 40:], atol=1e-3)


def test_regmean_limits_to_base():
    base, _, taus = _setup()
    cells = _random_cells()
    assert _close(state(merge(base, taus, "regmean", cells=cells, ridge=1e9)), state(base))
    assert _close(state(merge(base, taus, "regmean_sup", cells=cells, base_weight=1e9, ridge=1e-9)), state(base))
    with pytest.raises(ValueError):
        merge(base, taus, "regmean")


def test_collect_cells():
    base = NCA()
    cells = collect_cells(base, ["T1", "T3"], scenes=8, ticks=12, cells=300, size=16)
    again = collect_cells(base, ["T3"], scenes=8, ticks=12, cells=300, size=16)
    assert set(cells) == {"T1", "T3"}
    for c in cells.values():
        assert c.x_all.shape == (300, 80) and c.sup_all.shape == (300, 8) and 0 < len(c.x_on) <= 300
    # each rule has its own seed, so its cells do not depend on the other rules asked for
    assert torch.equal(cells["T3"].x_on, again["T3"].x_on)


def test_free_cells_exclude_merged_rules():
    base, _, taus = _setup()
    cells = _random_cells()
    cells["T1"].sup_all[:, RULE_IDS["T1"]] = True
    cells["T2"].sup_all[:, RULE_IDS["T2"]] = True
    # no free cell left: the base term disappears, whatever its weight
    a = state(merge(base, taus, "regmean_sup", cells=cells, base_weight=1.0))
    b = state(merge(base, taus, "regmean_sup", cells=cells, base_weight=100.0))
    assert _close(a, b, atol=0)


def test_cli():
    with tempfile.TemporaryDirectory() as tmp:
        def save(path, model, rules, init):
            path = Path(tmp, path)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_nca(path, model, rules=rules, init=init, trainable="all",
                     train_cfg=asdict(TrainConfig(rules=rules, size=SIZE)))
            return str(path)

        for d in ("T1", "T2", "T1+T2"):
            save_split(Path(tmp, f"splits/{d}_val_{SIZE}.pt"), d, n=4, steps=STEPS, seed=1000, size=SIZE)
        base = NCA()
        bp = save("runs/base/base_s0.pt", base, "base", "random")
        for i, r in enumerate(("T1", "T2")):
            save(f"runs2/specialists/{r}_s0_best.pt", _noisy(base, i), r, bp)
        common = ["--base", bp, "--specialists", f"{tmp}/runs2/specialists"]

        rows = permutation_main(common + ["--rules", "T1", "T2", "--out", f"{tmp}/perm"])
        assert [r["moved"] for r in rows] == [0, 0, 0] and rows[0]["control_recovered"] == 128

        run = ["--steps", str(STEPS), "--n", "4", "--splits-dir", f"{tmp}/splits", "--device", "cpu"]
        rows = merge_main(common + run + [
            "--sets", "T1+T2", "--methods", "ta", "rebasin", "regmean", "regmean_sup", "--alphas", "0.5",
            "--ridges", "0.01", "--base-weights", "1", "10", "--out", f"{tmp}/m", "--records-dir", f"{tmp}/rec"])
        assert [r["setting"] for r in rows] == ["ta_a0.5", "rebasin_a0.5", "regmean_r0.01", "regmean_sup_b1_r0.01",
                                                "regmean_sup_b10_r0.01"]
        report_main(["--summary", f"{tmp}/m/merge_summary.csv", "--steps", str(STEPS), "--n", "4",
                     "--out", f"{tmp}/report"])
        assert Path(tmp, "report/scale_pairs.png").exists()
        diagnose_main(common + run + [
            "--summary", f"{tmp}/m/merge_summary.csv", "--select-steps", str(STEPS), "--select-n", "4",
            "--sets", "T1+T2", "--methods", "regmean_sup", "--out", f"{tmp}/diag"])
        assert Path(tmp, "diag/diagnosis_errors.csv").exists()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} tests passed")