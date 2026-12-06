"""Portable V40 search. No server paths, test data or predictor-specific inputs."""

# ruff: noqa: F401
# Retain the evaluated import block so the published module remains AST-identical.

from __future__ import annotations

import copy
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from .policy import (
    ARMS,
    chosen_record,
    guarded_choice,
    make_selector,
    proposals,
    summary,
)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def bracket(rows, k):
    rows = [r for r in rows if r["valid"]]
    dense = [r["params"]["lambda"] for r in rows if min(r["counts"]) >= k]
    sparse = [r["params"]["lambda"] for r in rows if min(r["counts"]) < k]
    pairs = [(a, b) for a in dense for b in sparse if a < b]
    if pairs:
        return min(pairs, key=lambda p: math.log(p[1] / p[0]))
    if dense:
        return max(dense), max(dense) * 10
    if sparse:
        return min(sparse) / 10, min(sparse)
    return None


def coarse_lambda(rows, profile):
    previous = [r for r in rows if r["valid"] and r["params"]["profile"] == profile]
    k = rows[0]["params"]["target"]
    dense = [r for r in previous if np.median(r["counts"]) > k]
    sparse = [r for r in previous if np.median(r["counts"]) <= k]
    pairs = [
        (a["params"]["lambda"], b["params"]["lambda"])
        for a in dense
        for b in sparse
        if a["params"]["lambda"] < b["params"]["lambda"]
    ]
    if pairs:
        lo, hi = min(pairs, key=lambda p: math.log(p[1] / p[0]))
        return math.sqrt(lo * hi)
    if dense and not sparse:
        return 1000.0
    if sparse and not dense:
        return 0.01
    return 1.0


class CachedTrial:
    def __init__(self, X, y, problem, k, splits, device="cuda"):
        self.X, self.y, self.problem, self.k, self.splits, self.device = X, y, problem, k, splits, device
        self.arrays = {}
        self.preparation_seconds = 0.0
        self.encoding_permutation_seed = None
        self.seed_offset = 0

    def run(self, arm, params, fold, seed, deadline):
        obj = make_selector(self.k, arm, self.problem)
        obj.device = self.device
        for name in ["max_epochs", "min_epochs", "min_optimizer_steps", "patience", "lambda_warmup_epochs"]:
            if name in params:
                setattr(obj, name, params[name])
        obj.encoding_permutation_seed = self.encoding_permutation_seed
        key = (str(fold), params["normalization"])
        a, b = self.splits[fold]
        if key not in self.arrays:
            started = time.monotonic()
            self.arrays[key] = obj._prepare_data(
                self.X.iloc[a], self.X.iloc[b], self.y.iloc[a], self.y.iloc[b], params["normalization"]
            )
            self.preparation_seconds += time.monotonic() - started
        if time.monotonic() >= deadline:
            raise TimeoutError("Selection budget exhausted during preprocessing")
        p = dict(params)
        p.pop("target")
        p.pop("profile")
        if arm != "gate_fix":
            p.pop("gate_lr", None)
        # The existing adaptive batch policy changes nothing on the six pilot datasets.
        p["batch_size"] = min(len(a), obj._batch_size(len(a), p["batch_size"]))
        obj.effective_batch_size_ = p["batch_size"]
        tensors = tuple(torch.from_numpy(x).to(self.device) for x in self.arrays[key])
        dim = 1 if self.problem == "regression" else int(self.y.max()) + 1
        end = min(deadline, time.monotonic() + 120)
        _, result = obj._fit_trial(tensors, p, dim, seed + self.seed_offset, end, hard_deadline=end)
        return result


def candidate(runner, arm, params, index, folder, deadline):
    folds = []
    for fold in range(3):
        if time.monotonic() >= deadline:
            return None
        dest = folder / f"trial_{arm}_{index}_fold_{fold}.json"
        if dest.exists():
            r = read(dest)
        else:
            try:
                r = runner.run(arm, params, fold, 100 + fold, deadline)
            except TimeoutError:
                return None
            save(dest, r)
        folds.append(r)
        save(folder / "progress.json", dict(arm=arm, candidate=index, fold=fold + 1, updated=time.time()))
    result = summary(params, folds)
    result.update(
        arm=arm,
        candidate=f"{arm}_{index}",
        fold_losses=[chosen_record(r)["masked_validation_loss"] for r in folds] if result["valid"] else [],
    )
    return result
