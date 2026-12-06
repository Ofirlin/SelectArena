"""Frozen candidate profiles and validation guard from V40."""

from __future__ import annotations

import math

import numpy as np

from .engine import STGTrialEngine as STGFeatureSelector

ARMS = ["control", "score_fix", "gate_fix"]


def chosen_record(r):
    return r.get("selected_checkpoint") or r.get("ranking_checkpoint")


def summary(params, folds):
    records = [chosen_record(r) for r in folds]
    if any(
        r is None or r.get("masked_validation_loss") is None or not math.isfinite(r["masked_validation_loss"])
        for r in records
    ):
        return dict(params=params, valid=False)
    counts = [r["native_count"] for r in records]
    return dict(
        params=params,
        valid=True,
        near_folds=sum(bool(r.get("budget_matched")) for r in records),
        below_folds=sum(c < params["target"] for c in counts),
        counts=counts,
        masked_loss=float(np.mean([r["masked_validation_loss"] for r in records])),
        native_loss=float(np.mean([r["native_validation_loss"] for r in records])),
        mean_excess=float(np.mean([abs(c - params["target"]) for c in counts])),
        epochs=[r["epoch"] for r in records],
    )


def proposals(k):
    profiles = [
        dict(
            optimizer="adam",
            learning_rate=0.003,
            activation="tanh",
            normalization="zscore",
            batch_size=128,
            gate_lr=0.01,
        ),
        dict(
            optimizer="adam",
            learning_rate=0.01,
            activation="leaky_relu",
            normalization="realmlp_numeric",
            batch_size=128,
            gate_lr=0.03,
        ),
        dict(
            optimizer="sgd", learning_rate=0.1, activation="tanh", normalization="zscore", batch_size=128, gate_lr=0.1
        ),
        dict(
            optimizer="sgd",
            learning_rate=0.03,
            activation="leaky_relu",
            normalization="realmlp_numeric",
            batch_size=128,
            gate_lr=0.03,
        ),
    ]
    return [
        dict(p, hidden_dims=[256] * 3, target=k, **{"lambda": lam}, profile=i)
        for i, p in enumerate(profiles)
        for lam in [0.1, 10.0, 100.0]
    ]


def make_selector(k, arm, problem):
    obj = STGFeatureSelector.wide_three_layer(
        k,
        verbosity=0,
        skip_random_fallback=True,
        device="cuda",
        random_state=0,
        max_epochs=650,
        record_learning_curves=True,
    )
    obj.problem_type = problem
    obj.audit_arm = arm
    obj.max_features = k
    return obj


def guarded_choice(rows):
    rows = [r for r in rows if r["below_folds"] == 0]
    if not rows:
        raise RuntimeError(
            "No candidate preserves at least k active gates in all CV folds; selection failure, no padding"
        )
    best = min(rows, key=lambda r: r["masked_loss"])
    se = float(np.std(best["fold_losses"], ddof=1) / math.sqrt(len(best["fold_losses"])))
    limit = best["masked_loss"] + se
    acceptable = [r for r in rows if r["masked_loss"] <= limit + 1e-12]
    chosen = min(
        acceptable, key=lambda r: (r["near_folds"] < 2, r["below_folds"] > 0, r["masked_loss"], r["mean_excess"])
    )
    return chosen, dict(
        best_masked_loss=best["masked_loss"],
        best_standard_error=se,
        acceptable_limit=limit,
        acceptable_candidates=len(acceptable),
    )
