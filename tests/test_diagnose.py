import copy
import csv
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from nca_models.diagnosis import diagnose_split, masks_for, window_mse
from nca_models.evaluate import open_split
from nca_models.merging import merge, task_vectors
from nca_models.model import NCA, save_nca
from nca_models.oracle import MaskedOracle, Oracle
from nca_models.train import TrainConfig
from nca_sandbox.config import RULE_IDS
from nca_sandbox.dataset import save_split
from tools.diagnose_merge import log_position, main as diagnose_main, verdict
from tools.merge import main as merge_main

SIZE = 12
STEPS = 8


def _noisy(model, seed, scale=0.01, only_last=False):
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if not only_last or name in ("W2", "b2"):
                p.add_(torch.randn_like(p) * scale)
    return m


def _save(path, model, rules, init="random"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_nca(path, model, rules=rules, init=init, trainable="all",
             train_cfg=asdict(TrainConfig(rules=rules, size=SIZE)))
    return path


def _state(seed=0):
    torch.manual_seed(seed)
    return torch.rand(2, 20, SIZE, SIZE)


def test_oracle_limits():
    torch.manual_seed(0)
    base = _noisy(NCA(), 9)
    spec = _noisy(base, 1)
    x = _state()
    with torch.no_grad():
        assert torch.allclose(Oracle(base, {"T1": spec}, 1.0)(x), spec(x), atol=1e-6)
        assert torch.allclose(Oracle(base, {"T1": spec}, 0.0)(x), base(x), atol=1e-6)


def test_masked_oracle_limits():
    # support everywhere = the plain oracle, support nowhere = the base
    base = _noisy(NCA(), 9)
    specs = {"T1": _noisy(base, 1), "T3": _noisy(base, 3)}
    x = _state()
    om = MaskedOracle(base, specs, 1.0)
    with torch.no_grad():
        om.support = torch.ones(2, 8, SIZE, SIZE, dtype=torch.bool)
        assert torch.allclose(om(x), Oracle(base, specs, 1.0)(x), atol=1e-6)
        om.support = torch.zeros(2, 8, SIZE, SIZE, dtype=torch.bool)
        assert torch.allclose(om(x), base(x), atol=1e-6)
        # only T1 on the left half: there O with T1 alone, on the right the base
        om.support[:, RULE_IDS["T1"], :, : SIZE // 2] = True
        out, only_t1 = om(x), Oracle(base, {"T1": specs["T1"]}, 1.0)(x)
        assert torch.allclose(out[..., : SIZE // 2], only_t1[..., : SIZE // 2], atol=1e-6)
        assert torch.allclose(out[..., SIZE // 2:], base(x)[..., SIZE // 2:], atol=1e-6)


def test_oracle_equals_merge_when_only_last_layer_changes():
    # the output is linear in W2 and b2: merging the weights is exactly summing the updates
    torch.manual_seed(0)
    base = _noisy(NCA(), 9)
    specs = {"T1": _noisy(base, 1, 0.05, only_last=True), "T2": _noisy(base, 2, 0.05, only_last=True)}
    x = _state()
    for alpha in (0.3, 1.0):
        merged = merge(base, task_vectors(base, specs), "ta", alpha=alpha)
        with torch.no_grad():
            assert torch.allclose(merged.delta(x), Oracle(base, specs, alpha).delta(x), atol=1e-5)
    # with the first layer changed too the ReLU breaks the equality
    full = {"T1": _noisy(base, 1, 0.5), "T2": _noisy(base, 2, 0.5)}
    merged = merge(base, task_vectors(base, full), "ta", alpha=1.0)
    with torch.no_grad():
        assert not torch.allclose(merged.delta(x), Oracle(base, full, 1.0).delta(x), atol=1e-4)


def test_masks_partition_the_cells():
    support = torch.rand(2, 8, SIZE, SIZE) > 0.6
    active = torch.zeros(2, 8, dtype=torch.bool)
    active[:, RULE_IDS["T1"]] = True
    active[:, RULE_IDS["T3"]] = True
    m = masks_for(support, active, ["T1", "T3"])
    total = sum(v.int() for v in m.values())
    assert torch.equal(total, torch.ones_like(total))


def test_diagnose_split_zero_between_equal_models():
    with tempfile.TemporaryDirectory() as tmp:
        save_split(Path(tmp) / "s.pt", "T1+T2", n=4, steps=STEPS, seed=1000, size=SIZE)
        sp = open_split(Path(tmp) / "s.pt")
        base = _noisy(NCA(), 9)
        models = {"base": base, "same": copy.deepcopy(base), "O0": Oracle(base, {"T1": _noisy(base, 1)}, 0.0)}
        pairs = [("base", "same"), ("base", "O0"), ("base", "G")]
        acc = diagnose_split(models, sp, ["T1", "T2"], pairs, steps=STEPS, n=4)
        for mode in ("one_step", "rollout"):
            for mask in ("only_T1", "only_T2", "overlap", "none"):
                for p in pairs[:2]:
                    v = window_mse(acc[mode][p][mask])
                    assert v != v or v < 1e-10
            assert window_mse(acc[mode][("base", "G")]["none"]) > 0


def test_log_position_and_verdict():
    assert abs(log_position(1.0, 0.1, 0.01) - 0.5) < 1e-9
    assert verdict(0.6, 0.9, 0.1, 0.1) == "works"
    assert verdict(0.1, 0.8, 0.5, 0.01) == "method"
    assert verdict(0.1, 0.2, 0.01, 0.5) == "leak"
    assert verdict(0.1, 0.2, 0.5, 0.01) == "both"
    assert verdict(float("nan"), 0.2, 0.5, 0.01) == "n/a"


def test_cli_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        splits = Path(tmp) / "splits"
        for d in ("T1", "T2", "T1+T2"):
            save_split(splits / f"{d}_val_{SIZE}.pt", d, n=4, steps=STEPS, seed=1000, size=SIZE)
        base = NCA()
        bp = _save(Path(tmp) / "runs/base/base_s0.pt", base, "base")
        for i, r in enumerate(("T1", "T2")):
            _save(Path(tmp) / f"runs2/specialists/{r}_s0_best.pt", _noisy(base, i), r, init=str(bp))
        common = ["--base", str(bp), "--specialists", f"{tmp}/runs2/specialists"]
        merge_main(common + ["--sets", "T1+T2", "--methods", "ta", "tsv", "--alphas", "0.3", "--out",
                             f"{tmp}/runs_merges", "--steps", str(STEPS), "--n", "4", "--splits-dir", str(splits),
                             "--records-dir", f"{tmp}/rec", "--device", "cpu"])
        rows = diagnose_main(common + ["--summary", f"{tmp}/runs_merges/merge_summary.csv", "--select-steps",
                                       str(STEPS), "--select-n", "4", "--sets", "T1+T2", "--steps", str(STEPS),
                                       "--n", "4", "--splits-dir", str(splits), "--out", f"{tmp}/diag",
                                       "--masked", "--device", "cpu"])
        assert {(r["rule"], r["method"]) for r in rows} == {("T1", "ta"), ("T2", "ta"), ("T1", "tsv"), ("T2", "tsv")}
        assert all(r["verdict"] in ("works", "method", "leak", "both", "n/a") for r in rows)
        assert all("lret_Om" in r and "rollout_lret_Om" in r for r in rows)
        with open(Path(tmp, "diag/diagnosis_errors.csv")) as f:
            errs = list(csv.DictReader(f))
        assert {e["mode"] for e in errs} == {"one_step", "rollout"}
        assert {"M_ta", "O_ta", "O", "Om"} <= {e["a"] for e in errs} | {e["b"] for e in errs}


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} tests passed")