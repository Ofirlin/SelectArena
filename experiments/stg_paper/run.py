"""Controlled CV corrections; no outer-test access or benchmark replacement."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from .policy import chosen_record, guarded_choice
from .search import CachedTrial, candidate, read, save

OLD = Path(os.environ.get("STG_BASELINE_DIR", "."))
HERE = Path(os.environ.get("STG_OUTPUT_DIR", "."))
CASES = [
    "qsar_oral_toxicity__k32",
    "clock_protein_period__k33",
    "clock_protein_toxicity__k34",
    "credit_approval__k7",
    "drug_induced_autoimmunity_prediction__k14",
]
SEEDS = [2026, 2027, 2028]


def identity(arm, params):
    return json.dumps([arm, params], sort_keys=True)


def initial_plan(params, arm, tiny=False, numeric_missing=False):
    plan = [(arm, dict(params), "frozen_baseline")]
    seen = {identity(arm, params)}

    def add(p, kind):
        key = identity(arm, p)
        if key not in seen:
            seen.add(key)
            plan.append((arm, p, kind))

    add(dict(params, preserve_support=True), "support_anchor")
    add(dict(params, activation="tanh", preserve_support=True), "tanh_anchor")
    for lr, momentum, initialization in itertools.product([0.01, 0.03, 0.1], [0.0, 0.9], ["current", "stg_public"]):
        add(
            dict(
                params,
                optimizer="sgd",
                activation="tanh",
                learning_rate=lr,
                momentum=momentum,
                initialization=initialization,
                preserve_support=True,
            ),
            "sgd_factorial",
        )
    return plan


def schedule_plan(rows):
    rows = [r for r in rows if r.get("valid") and r["below_folds"] == 0 and r["correction_kind"] == "sgd_factorial"]
    if not rows:
        return []
    anchor, _ = guarded_choice(rows)
    p = dict(anchor["params"])
    extended = dict(max_epochs=2600, epoch_limit=2600, min_epochs=500, min_optimizer_steps=2000, patience=120)
    return [
        (anchor["arm"], dict(p, **changes), name)
        for changes, name in [
            (dict(lambda_warmup_epochs=0), "no_warmup"),
            (extended, "longer_training"),
            (dict(extended, lambda_warmup_epochs=0), "longer_no_warmup"),
        ]
    ]


def refinement_plan(rows):
    valid = [r for r in rows if r.get("valid") and r["below_folds"] == 0]
    if not valid:
        return []
    anchor, _ = guarded_choice(valid)
    p = dict(anchor["params"], preserve_support=True)
    return [
        (anchor["arm"], dict(p, **{"lambda": p["lambda"] * factor}), "lambda_refinement")
        for factor in [0.5, 0.8, 1.25, 2.0]
    ]


def seed_summary(trials, columns, k):
    counts = []
    losses = []
    supports = []
    converged = 0
    eligible = 0
    for trial in trials:
        record = chosen_record(trial)
        if record is None:
            counts.append(None)
            losses.append(None)
            continue
        counts.append(record["native_count"])
        losses.append(record["masked_validation_loss"])
        mu = np.asarray(record["mu"])
        valid = np.isfinite(mu).all() and record["native_count"] >= k and np.count_nonzero(mu > -0.5) >= k
        eligible += int(valid)
        converged += int(valid and record["budget_matched"])
        if valid:
            supports.append(set(np.argsort(-mu, kind="stable")[:k].tolist()))
    jaccards = [len(a & b) / len(a | b) for a, b in itertools.combinations(supports, 2)]
    return dict(
        seeds=len(trials),
        eligible_seeds=eligible,
        native_counts=counts,
        masked_losses=losses,
        strictly_converged_seeds=converged,
        count_near_seeds=sum(c is not None and k <= c <= k + math.ceil(0.1 * k) for c in counts),
        mean_topk_jaccard=float(np.mean(jaccards)) if jaccards else None,
        gate_counts_not_equivalent_to_convergence=True,
    )


def run(uid):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.3, 0)
    item = next(r for r in read(OLD / "selection_manifest.json") if r["id"] == uid)
    original = read(OLD / "selections" / (uid + ".json"))
    params = original["diagnostics"]["best_params"]
    arm = original["diagnostics"]["arm"]
    data_path = OLD / "data" / (item["dataset"] + ".pkl")
    assert hashlib.sha256(data_path.read_bytes()).hexdigest() == item["data_sha256"]
    data = pd.read_pickle(data_path)
    X, y = data["X"], data["y"]
    if item["problem_type"] != "regression":
        y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
    old_splits = read(OLD / "results" / uid / "splits.json")
    splits = {
        (int(f) if f != "final" else f): (np.array(s["train"]), np.array(s["validation"]))
        for f, s in old_splits.items()
    }
    runner = CachedTrial(X, y, item["problem_type"], item["target"], splits, device="cuda")
    folder = HERE / "results" / uid
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        raise RuntimeError("Completed case exists; refusing overwrite")
    budget = min(1800.0, 3600.0 - original["source_fit_seconds"] - 120.0)
    if budget <= 0:
        raise RuntimeError("No remaining benchmark selection allowance")
    numeric_missing = bool(X.select_dtypes(include=[np.number]).isna().any().any())
    plan = initial_plan(params, arm, tiny=item["rows"] < 150, numeric_missing=numeric_missing)
    save(
        folder / "plan.json",
        dict(
            candidates=plan,
            extra_search_cap=budget,
            per_fit_cap=120,
            original_selection_seconds=original["source_fit_seconds"],
            seeds=SEEDS,
            protocol="v49-paper-alignment",
            outer_test_used_for_fitting=False,
            dataset_choice_uses_prior_outer_losses=True,
            architecture=[256] * 3,
        ),
    )
    started = time.monotonic()
    rows = []
    # A fixed partition avoids consuming the whole cap before lambda refinement.
    for index, (a, p, kind) in enumerate(plan):
        row = candidate(runner, a, p, index, folder, started + 0.6 * budget)
        if row is None:
            break
        row["correction_kind"] = kind
        rows.append(row)
        save(folder / "candidates.json", rows)
    schedules = schedule_plan(rows)
    save(folder / "schedule_plan.json", schedules)
    for index, (a, p, kind) in enumerate(schedules):
        row = candidate(runner, a, p, "schedule_" + str(index), folder, started + 0.85 * budget)
        if row is None:
            break
        row["correction_kind"] = kind
        rows.append(row)
        save(folder / "candidates.json", rows)
    refine = refinement_plan(rows)
    save(folder / "refinement_plan.json", refine)
    for index, (a, p, kind) in enumerate(refine):
        row = candidate(runner, a, p, "refine_" + str(index), folder, started + budget)
        if row is None:
            break
        row["correction_kind"] = kind
        rows.append(row)
        save(folder / "candidates.json", rows)
    search_seconds = time.monotonic() - started
    valid = [r for r in rows if r.get("valid") and r["below_folds"] == 0]
    if not valid:
        save(folder / "summary.json", dict(id=uid, status="no_eligible_cv_candidate", candidates=len(rows)))
        return
    choice, guard = guarded_choice(valid)
    baseline = next((r for r in rows if r["correction_kind"] == "frozen_baseline"), None)
    # Freeze CV choice BEFORE running final-fit seed diagnostics. No seed cherry-picking.
    save(folder / "frozen_choice.json", dict(choice=choice, guard=guard, baseline=baseline, seeds=SEEDS))
    final_cache = {}
    diagnostics = {}
    actual = {}
    diagnostics_started = time.monotonic()
    for label, a, p in [("baseline", arm, params), ("chosen", choice["arm"], choice["params"])]:
        trials = []
        for seed in SEEDS:
            key = identity(a, p) + str(seed)
            if key not in final_cache:
                trial = runner.run(a, p, "final", seed, time.monotonic() + 120)
                save(folder / f"{label}_final_{seed}.json", trial)
                final_cache[key] = trial
            trials.append(final_cache[key])
        actual[label] = trials
        diagnostics[label] = seed_summary(trials, X.columns, item["target"])
    primary = chosen_record(actual["chosen"][0])
    selection_ready = False
    if primary is not None and primary["native_count"] >= item["target"]:
        mu = np.asarray(primary["mu"])
        order = np.argsort(-mu, kind="stable")
        k = item["target"]
        selection_ready = bool(np.isfinite(mu).all() and np.all(mu[order[:k]] > -0.5))
        if selection_ready:
            save(
                folder / "diagnostic_selection.json",
                dict(
                    item,
                    selected_features=list(X.columns[order[:k]]),
                    feature_scores=dict(zip(X.columns, mu.tolist())),
                    source_fit_seconds=original["source_fit_seconds"]
                    + search_seconds
                    + actual["chosen"][0]["elapsed_seconds"],
                    diagnostics=dict(
                        best_params=choice["params"],
                        arm=choice["arm"],
                        cv=choice,
                        performance_guard=guard,
                        native_count=primary["native_count"],
                        budget_converged=primary["budget_matched"],
                        count_within_band=k <= primary["native_count"] <= k + math.ceil(0.1 * k),
                        no_random_padding=True,
                        selection_mode="native" if primary["budget_matched"] else "flagged_ranking_recovery",
                        diagnostic_only=True,
                        version="v49-paper-alignment",
                    ),
                ),
            )
    baseline_loss = baseline.get("masked_loss") if baseline and baseline.get("valid") else None
    result = dict(
        id=uid,
        dataset=item["dataset"],
        target=item["target"],
        features=item["features"],
        rows=item["rows"],
        status="complete",
        cv_candidates=len(rows),
        planned_initial=len(plan),
        completed_initial=sum(
            r["correction_kind"] in ["frozen_baseline", "support_anchor", "tanh_anchor", "sgd_factorial"] for r in rows
        ),
        planned_schedule=len(schedules),
        completed_schedule=sum(
            r["correction_kind"] in ["no_warmup", "longer_training", "longer_no_warmup"] for r in rows
        ),
        planned_refinement=len(refine),
        completed_refinement=sum(r["correction_kind"] == "lambda_refinement" for r in rows),
        search_seconds=search_seconds,
        search_cap=budget,
        baseline_cv=baseline,
        chosen_cv=choice,
        guard=guard,
        cv_loss_change=choice["masked_loss"] - baseline_loss if baseline_loss is not None else None,
        final_seed_diagnostics=diagnostics,
        primary_selection_ready=selection_ready,
        additional_diagnostic_seconds=time.monotonic() - diagnostics_started,
        total_seconds=time.monotonic() - started,
        outer_test_used_for_fitting=False,
        initializations_tested_not_additional_splits=True,
        benchmark_unchanged=True,
    )
    save(folder / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("id", choices=CASES)
    if not all(os.environ.get(k) for k in ["STG_BASELINE_DIR", "STG_OUTPUT_DIR"]):
        parser.error("Set STG_BASELINE_DIR and STG_OUTPUT_DIR to separate experiment directories")
    if OLD.resolve() == HERE.resolve():
        parser.error("Output directory must differ from baseline directory")
    run(parser.parse_args().id)
