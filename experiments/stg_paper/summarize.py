"""Recompute the diagnostic comparison from published paired errors."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from selectarena.evaluation.elo import compute_elo
from selectarena.methods.registry import PAPER_NAMES

KEYS = [
    "tid",
    "repeat",
    "fold",
    "sample",
    "split_idx",
    "model",
    "metric",
    "feature_selection_budget_index",
    "max_features",
]


def wlt(frame):
    a = frame.new_error.round(12)
    b = frame.current_error.round(12)
    return dict(wins=int((a < b).sum()), ties=int((a == b).sum()), losses=int((a > b).sum()))


def summarize(path):
    pairs = pd.read_csv(path, float_precision="round_trip")
    for col in ["new_error", "current_error", "metric_error_baseline"]:
        pairs[col] = pairs[col].round(12)
    if pairs.duplicated([*KEYS, "feature_selection_method_baseline"]).any():
        raise ValueError("Duplicate reference rows")
    unique = pairs[[*KEYS, "dataset", "new_error", "current_error"]].drop_duplicates()
    if unique.duplicated(KEYS).any():
        raise ValueError("Inconsistent candidate scores")
    counts = pairs.groupby(KEYS).feature_selection_method_baseline.nunique()
    complete = pairs.merge(counts[counts == 15].reset_index()[KEYS], on=KEYS, validate="many_to_one")
    ratings = {}
    if len(complete):
        baseline = complete[
            [
                "dataset",
                "model",
                "feature_selection_budget_index",
                "feature_selection_method_baseline",
                "metric_error_baseline",
            ]
        ].rename(
            columns={
                "feature_selection_budget_index": "budget_index",
                "feature_selection_method_baseline": "method",
                "metric_error_baseline": "metric_error",
            }
        )
        baseline["method"] = baseline.method.map(PAPER_NAMES)
        if baseline.method.isna().any():
            raise ValueError("Unknown reference method")
        baseline["config"] = "c1"
        cells = complete.drop_duplicates(KEYS)
        for tag, col, name in [
            ("corrections", "new_error", "STG paper pilot"),
            ("current", "current_error", "STG current"),
        ]:
            candidate = cells[["dataset", "model", "feature_selection_budget_index", col]].rename(
                columns={"feature_selection_budget_index": "budget_index", col: "metric_error"}
            )
            candidate["method"] = name
            candidate["config"] = "c1"
            table = compute_elo(pd.concat([baseline, candidate], ignore_index=True), n_bootstrap=1000)
            ratings[tag] = table[table.method == name].iloc[0].to_dict()
    return dict(
        prediction_cells=len(unique),
        versus_current=wlt(unique),
        by_dataset={name: wlt(g) for name, g in unique.groupby("dataset")},
        diagnostic_subset_ratings=ratings,
        overall_elo_not_recomputed=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paired_scores")
    print(json.dumps(summarize(parser.parse_args().paired_scores), indent=2))
