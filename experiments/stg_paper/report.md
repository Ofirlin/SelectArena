# STG paper-alignment evaluation — 6 December 2026

This is a five-dataset diagnostic at the middle feature budget and outer split r0f0.
It does not replace the current production selector or establish an official full-benchmark result.

Completed 5/5 selection cases and 25/25 downstream prediction cells.
Versus the unchanged incumbent: **13 wins, 0 ties, 12 losses**.
Diagnostic subset Elo: **1061.8** (95% interval 894.3–1243.2) versus
**1064.7** (901.1–1216.6) on the same cells.
The incumbent broad-suite rating remains **1291.5** on 1736 matched cells across 70 datasets.
That older run completed 1766/1775 prediction cells at r0f0; it is not the official three-outer-fold suite.
Its results were not recomputed or replaced.

## Selection and gate diagnostics

CV loss is binary cross-entropy of the STG head with top-k masked inputs, without a head refit.
Final diagnostics use three initializations of the same final training/validation split.
Only the predeclared primary seed2026 supplies downstream features.

| Dataset | k / features | CV loss, baseline → chosen | Chosen open gates, three seeds | Downstream W/T/L |
| --- | ---: | ---: | --- | --- |
| qsar_oral_toxicity | 32 / 1024 | 0.26359 → 0.23755 | [312, 336, 201] | 0/0/5 |
| clock_protein_period | 33 / 1077 | 0.72122 → 0.65287 | [1077, 1077, 1077] | 1/0/4 |
| clock_protein_toxicity | 34 / 1091 | 1.11504 → 0.66139 | [1091, 1091, 1091] | 5/0/0 |
| credit_approval | 7 / 14 | 0.34353 → 0.33988 | [14, 14, 14] | 4/0/1 |
| drug_induced_autoimmunity_prediction | 14 / 172 | 0.57532 → 0.54315 | [172, 172, 172] | 3/0/2 |

Across 15 chosen final fits: 15 retain at least k open gates,
0 are inside the count band, and 0 pass strict convergence.
Open gates have clip(mu + 0.5, 0, 1) > 0. The count band is k through k + ceil(0.1k); strict convergence also requires gate stability.
Dense ranked subsets are explicitly flagged as ranking recovery, never counted as native convergence.

## CV-chosen settings

| Dataset | Optimizer / LR | Momentum | Initialization | Activation / normalization | Lambda | Schedule |
| --- | --- | ---: | --- | --- | ---: | --- |
| qsar_oral_toxicity | sgd / 0.1 | 0.9 | stg_public | tanh / realmlp_numeric | 1.8 | warmup=50, max_epochs=650 |
| clock_protein_period | sgd / 0.01 | 0.0 | current | tanh / realmlp_numeric | 11.2 | warmup=0, max_epochs=650 |
| clock_protein_toxicity | sgd / 0.01 | 0.0 | current | tanh / realmlp_numeric | 11.2 | warmup=0, max_epochs=650 |
| credit_approval | sgd / 0.01 | 0.9 | current | tanh / zscore | 0.05 | warmup=50, max_epochs=650 |
| drug_induced_autoimmunity_prediction | sgd / 0.01 | 0.0 | current | tanh / zscore | 1.8 | warmup=0, max_epochs=650 |

The independent gate-LR policy remains attached to the incumbent arm; see `candidate_summary.json` for complete parameters.
A field named gate_lr is not an independent rate in control/score_fix arms.

## Search coverage and checks

| Case | Initial completed/planned | Schedule completed/planned | Lambda completed/planned | Extra CV seconds |
| --- | ---: | ---: | ---: | ---: |
| qsar_oral_toxicity__k32 | 15/15 | 3/3 | 4/4 | 1337.2 |
| clock_protein_period__k33 | 15/15 | 3/3 | 4/4 | 106.7 |
| clock_protein_toxicity__k34 | 15/15 | 3/3 | 4/4 | 108.6 |
| credit_approval__k7 | 14/14 | 3/3 | 4/4 | 145.8 |
| drug_induced_autoimmunity_prediction__k14 | 14/14 | 3/3 | 4/4 | 146.3 |

- Five behavioral tests pass against clean upstream source, including actual momentum and schedule overrides.
- Published training modules are AST-identical to the measured snapshot; differences are formatting/comments only.
- The independent score summarizer reproduces the paired wins/losses and Elo.
- Feature order, absence of random padding, original prediction settings and source-fit accounting are checked.
- Additional seed-diagnostic work is reported separately from the proposed selector runtime.

Fits ending at a time limit: 1 (see the CV/final fit audit).
An attempted candidate is not evidence that its requested long training schedule fully ran. `fit_audit.json` records capped fits and achieved epochs.

## GPU routing correction

The final QSAR RealMLP job was stopped after its fold workers were observed on excluded GPU 0.
AutoGluon was overwriting the inherited device mask with logical GPU 0. A private dependency overlay
now pins each worker to its allocated physical GPU UUID. All five RealMLP cells were rerun and replaced
regardless of score; the original completed attempts are preserved. Predictor settings, splits, seeds and features are unchanged.
A direct worker probe passed, and 53 five-second monitoring samples observed 45 retry GPU processes with no allocation violations.
This is sampled verification, not proof of every instant. See `gpu_routing_audit.json` for original/retried errors and the dependency patch hashes.

## Interpretation and limits

Plain SGD, public initialization and longer training are candidate choices, not universal corrections.
The clock cases favor plain SGD with current initialization; their tested longer schedules and public initializer worsen CV loss.
Their final fits remain dense. Removing warmup also produces ineligible QSAR CV fits in the isolated schedule test.
These observations do not support forcing those settings globally.

Both clock choices reach the upper local lambda endpoint (11.2) while remaining dense. This pilot does not establish that
the plain-SGD sparsity range has been exhausted. A future gate-rate/lambda expansion should use CV gate counts to bracket
the transition, rather than transplanting the momentum-SGD lambda unchanged. That extension was not silently added to this frozen run.

The count-aware fallback identified in the earlier audit was deliberately not changed here; optimizer/schedule effects are isolated.
CV chooses by masked cross-entropy, while downstream scores on these binary tasks use AUC. Better CV loss need not improve AUC;
this metric difference is a remaining hypothesis to test, not a proven explanation or a criterion changed after viewing results.
Cases were chosen using previous outer-test losses. Candidate choices use inner CV only, but this remains diagnostic development.
There are only five dataset clusters, and subset Elo uncertainty must be reported. No per-dataset test-score cherry-picking is promoted.
Preserve the current benchmark method while reviewing the evidence.

See [README](README.md) for the exact protocol and reproduction limits, `paired_scores.csv` for predictor/reference errors,
`selection_summary.json` for seed consistency, and `selections.json` for the exact ordered feature subsets.
