# ruff: noqa: I002
# Retain the exact test module AST executed alongside the experiment snapshot.
import numpy as np
import torch

from .engine import _make_model
from .run import initial_plan, schedule_plan
from .search import CachedTrial


def params():
    return dict(
        optimizer="sgd",
        learning_rate=0.03,
        activation="leaky_relu",
        normalization="zscore",
        batch_size=16,
        gate_lr=0.03,
        hidden_dims=[256] * 3,
        target=2,
        profile=3,
        **{"lambda": 1.8},
    )


def test_default_initialization_preserves_existing_model():
    torch.manual_seed(12)
    a = _make_model(7, 2, [8, 8, 8], 0.5, "tanh")
    torch.manual_seed(12)
    b = _make_model(7, 2, [8, 8, 8], 0.5, "tanh", initialization="current")
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


def test_public_initialization_matches_sampler_distribution_and_zero_bias():
    torch.manual_seed(12)
    model = _make_model(512, 2, [256, 256, 256], 0.5, "tanh", initialization="stg_public")
    for layer in model.network.modules():
        if isinstance(layer, torch.nn.Linear):
            assert layer.weight.abs().max() <= 0.2
            assert torch.count_nonzero(layer.bias) == 0
    weights = model.network[0].weight.detach().numpy()
    # Public helper samples N(0,1) truncated at +/- .2, not N(0,.1).
    assert abs(weights.mean()) < 0.002 and 0.11 < weights.std() < 0.12


def test_factorial_holds_activation_normalization_and_lambda_fixed():
    p = params()
    plan = initial_plan(p, "score_fix")
    assert plan[0] == ("score_fix", p, "frozen_baseline")
    rows = [q for _, q, kind in plan if kind == "sgd_factorial"]
    assert len(rows) == 12
    for lr in [0.01, 0.03, 0.1]:
        group = [q for q in rows if q["learning_rate"] == lr]
        assert {(q["momentum"], q["initialization"]) for q in group} == {
            (m, i) for m in [0.0, 0.9] for i in ["current", "stg_public"]
        }
    assert all(
        q["activation"] == "tanh"
        and q["lambda"] == p["lambda"]
        and q["normalization"] == p["normalization"]
        and q["hidden_dims"] == [256] * 3
        for q in rows
    )


def test_schedule_ablation_is_separate_from_optimizer_and_initialization():
    row = dict(
        params=params(),
        arm="score_fix",
        valid=True,
        below_folds=0,
        near_folds=0,
        masked_loss=0.5,
        fold_losses=[0.4, 0.5, 0.6],
        mean_excess=4,
        correction_kind="sgd_factorial",
    )
    plans = schedule_plan([row])
    assert len(plans) == 3
    for _, p, kind in plans:
        assert all(p[k] == row["params"][k] for k in row["params"])
        assert (p.get("lambda_warmup_epochs") == 0) == ("no_warmup" in kind)
        assert (p.get("max_epochs") == 2600) == ("longer" in kind)


def test_actual_trial_uses_momentum_and_schedule_overrides(monkeypatch):
    import pandas as pd

    observed = []
    original = torch.optim.SGD

    def factory(*args, **kwargs):
        observed.append(kwargs["momentum"])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "SGD", factory)
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(20, 4)))
    y = pd.Series(rng.normal(size=20))
    runner = CachedTrial(X, y, "regression", 2, {0: (np.arange(15), np.arange(15, 20))}, device="cpu")
    import time

    for momentum in [0.0, 0.9]:
        p = dict(
            params(),
            hidden_dims=[8, 8, 8],
            momentum=momentum,
            max_epochs=2,
            min_epochs=1,
            min_optimizer_steps=0,
            lambda_warmup_epochs=0,
        )
        result = runner.run("score_fix", p, 0, 10, time.monotonic() + 60)
        assert result["history"][-1]["epoch"] == 2
        assert result["history"][-1]["regularization_coefficient"] == p["lambda"]
    assert observed == [0.0, 0.9]
