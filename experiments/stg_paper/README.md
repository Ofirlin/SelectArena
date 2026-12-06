# STG paper-alignment diagnostic

This experiment tests missing optimizer, initialization and schedule choices
around the current STG incumbent. It is **not a replacement selector or an
official full-benchmark submission**. See `report.md` for the measured outcome.

The MLP with three hidden layers of 256 units and the incumbent's preprocessing stay fixed. We replay
the incumbent, include a support-preserving checkpoint control and a tanh
control, then cross SGD LR `.01/.03/.1`, momentum `0/.9` and initialization
`current/stg_public`. Each matched pair holds activation, normalization, lambda
and the gate-LR policy fixed. SGD is an additional candidate for Adam incumbents.
The independent gate LR stays at the incumbent value in the `gate_fix` arm;
other arms use the network LR for gates. Gate weight decay is zero only in
`gate_fix`, as in the frozen incumbent policy.

The best eligible SGD family receives three schedule alternatives: no lambda
warmup, longer training, and both. Longer training allows 2600 epochs, requires
at least 500 epochs / 2000 updates, and uses patience 120; other fits retain 650
epochs, 100 epochs / 500 updates, patience 30 and 50-epoch warmup. Fit time is capped
at 120 seconds regardless of schedule. Finally we test lambda multipliers
`.5/.8/1.25/2` around the CV choice. A time cap can truncate the plan; completion
counts are reported, never inferred from planned counts.

Three inner folds select parameters using the original trained STG head with
top-k masked inputs, without refitting that head. The incumbent choice rule is
unchanged: within one SE of the best loss, prefer at least two strictly converged
folds, then loss. Its weak preference for count proximity when strict convergence
fails is deliberately not changed in the same experiment.

Each case freezes its choice before final seeds 2026–2028 on the same final
split. The primary downstream selection is seed 2026, not the best seed. All
seed outcomes are retained. Final features are sorted by raw mu, with explicit
ranking-recovery flags and no random padding. Target-count proximity, native
gate convergence, feature stability and downstream performance are separate
outcomes. The dataset cases were chosen using earlier outer-test losses; this
is disclosed diagnostic development, not an untouched confirmation set.

## Reproducing the selection experiment

From the repository root, install SelectArena with its model/dev extras and
`pytabkit==1.8.0`. `environment.json` records the evaluated package versions.
The training runner uses CUDA; the behavioral tests run on CPU:

```bash
python -m pytest experiments/stg_paper/test_paper.py -q
export STG_BASELINE_DIR=/path/to/frozen-baseline-bundle
export STG_OUTPUT_DIR=/path/to/new-empty-output
CUDA_VISIBLE_DEVICES=1 python -m experiments.stg_paper.run clock_protein_period__k33
```

The baseline bundle is an explicit input, not an implicit server path. It contains:

- `selection_manifest.json`: case IDs, dataset/task identifiers, targets, data
  SHA256, training fingerprints, row/feature counts and budget indices;
- `data/<dataset>.pkl`: trusted frozen outer-training `X` and `y`;
- `selections/<case>.json`: incumbent parameters, arm and measured fit time;
- `results/<case>/splits.json`: exact inner train/validation and final split indices.

Data hashes are checked before fitting. Never load an untrusted pickle. Raw
datasets and trained model files are not part of this publication. Running from
a fresh clone still requires reconstructing/providing the stated baseline
bundle; the package is not a standalone data downloader or leaderboard updater.

Run the five case IDs listed in `run.py` into one output directory, with one
case per admitted GPU. Additional CV time is at most 1800 seconds and reserves
the original 3600-second selection allowance including the incumbent search and
primary final fit. Repeated final-seed diagnostics are separately reported work.
The run used GPUs1–3 with two CPU threads per process and 30% GPU allocator limits.

## Recomputing the published comparison

`paired_scores.csv` contains the frozen primary selections' downstream errors,
the current incumbent errors and the 15 reference-method errors on identical
dataset/model/budget cells. Errors are rounded to 12 decimal places for Elo.
The five downstream predictors and their settings/splits are unchanged. They
are trained after feature selection, independently of the STG search. This
publication includes their score comparison, not all trained predictor artifacts.

The last RealMLP job exposed an AutoGluon worker device-mask bug: logical GPU 0
was treated as physical GPU 0 despite the parent allocation. That job was stopped.
All five RealMLP cells were then rerun with a private dependency overlay that
pins workers to their allocated physical GPU UUID. Every rerun replaces its
first attempt, irrespective of score. The other 20 predictor cells are unchanged.
See `gpu_routing_audit.json` and `gpu_routing.patch`; this changes resource routing,
not model hyperparameters. The shared AutoGluon installation was not modified.

```bash
python -m experiments.stg_paper.summarize experiments/stg_paper/paired_scores.csv
```

This recomputes paired wins/losses and diagnostic-subset Elo using SelectArena's
own Elo implementation and 1000 dataset-cluster bootstrap samples. These ratings
cannot replace the full-suite rating. The incumbent previously produced
1766/1775 prediction cells; its measured rating is 1291.5 on 1736 matched cells
across 70 datasets. That evaluation uses outer split r0f0 only, not all three
official outer folds. Nine downstream prediction failures remain in that older
run. This pilot does not recompute or overwrite those results.

## Provenance

`engine.py`, `policy.py` and `search.py` derive from the frozen V40 training
kernel and V44 support-preserving repair. The public-initialization option
matches the distribution of runopti/stg's standard-normal sampler truncated
to[-.2,.2], with zero biases, not its exact random draw sequence. The default
model preserves the previous initialization. Gate parameterization, sigma .5,
mean sparsity penalty and CE/MSE objectives remain unchanged.

- [STG paper](https://proceedings.mlr.press/v119/yamada20a.html)
- [Public STG initializer](https://github.com/runopti/stg/blob/master/python/stg/stg.py)
- [Public optimizer helper](https://github.com/runopti/stg/blob/master/python/stg/utils.py)

No production registry or existing benchmark artifact is overwritten by this
experiment. Test scores must not be used to choose per-dataset replacements.
