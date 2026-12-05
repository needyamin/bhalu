# `tests/` — 23 suites, one per module

Each `test_*.mt` is a standalone Spid3r program with a `fn main()`. A non-zero
exit code means failure; there is no test framework, no fixtures and no mocking.
Run them all from the package root:

```bash
python tools/run_tests.py            # all 23, about 105 s
python tools/run_tests.py -v         # also echo each program's output
python tools/run_tests.py reg pipe   # only suites whose name contains a filter
```

`test_pers.mt` writes scratch `*.model` files into the working directory. The
runner snapshots that directory first and deletes exactly the files it created
afterwards, so a test run leaves the package root clean. Running a suite directly
with `spid3r run tests/test_pers.mt` skips that cleanup — the leftovers match
`*.model` in `.gitignore`.

## What "test" means here

These are **smoke tests first**. A suite constructs every estimator in its module
with non-degenerate parameters, fits it on deterministic synthetic data, calls
`predict`/`transform`/`score`, and lets any runtime error fail the run. That is a
deliberately broad net: it catches missing methods, shape mistakes, uninitialised
fitted attributes and crashes across all 178 classes on every run.

On top of that, a few suites assert the invariants that would otherwise regress
silently — the ones where "it ran" is not evidence of correctness:

| suite | asserts | what is actually pinned |
|---|---|---|
| `test_plot.mt` | 255 | every figure is a closed `<svg>` with one root, no `NaN`/`inf`/`null`, and no coordinate outside its own canvas; the report inlines exactly as many figures as it holds |
| `test_neural.mt` | 36 | every one of the 960 gradients of a tiny `GPT` matches a central finite difference to `1e-6`; the vocabulary round-trips; `clone` is unfitted; loss falls by more than half over 80 steps; `generate` reproduces a periodic corpus |
| `test_ms.mt` | 12 | default scoring is R² for regressors and accuracy for classifiers; a fitted search reports `is_fitted()`, `family()` and predicts |
| `test_pers.mt` | 4 | save/load round-trip preserves predictions; a corrupt checksum is rejected; a non-persistable class is refused *before* a file is written |
| `test_expl.mt` | 4 | SHAP additivity holds to `1e-9` on both the sampling and the tree path |
| `test_phase4.mt` | ~30 | z-score flags exactly the planted outliers; SMOTE balances, synthesises, reproduces; stepwise recovers the true subset and slopes; MLP separates blobs / fits the plane with identical persistence round-trips; ARIMA recovers φ and select_order picks (1,0,0); Holt-Winters beats naive and lands grid params in (0,1) |
| `test_phase3.mt` | ~20 | feature-name resolution and selector validation; ColumnTransformer string selectors, widths, names-out and identical persistence round-trip; multi-metric cross_validate fields and the single-metric refusal; monotone constraints hold on both directions, cost fit quality, and reject malformed `monotonic_cst` |
| `test_phase2.mt` | ~55 | CV-tuned linear models recover the sparse truth; isotonic monotonicity/clipping/interpolation; Poisson/Gamma/Tweedie slope recovery and convergence; k-NN neighbour membership and graph row sums; radius vote/proba/outlier policy; halving-random best_index_; callable scoring equals the named scorer; TargetEncoder OOF values differ; OHE infrequent grouping; LabelBinarizer shapes and inverse; LabelEncoder unseen-label throw; isotonic calibration proba normalisation |
| `test_phase1.mt` | ~30 | the Phase-1 parity additions: calibration curve bins and ranges, exact loss values (hamming, jaccard, hinge, gamma deviance), pairwise distances, no-leakage time-series folds, group-safe splits, OOF probability rows summing to 1, permutation p-value bounds, `best_index_`/`best_params_` agreement, RidgeCV plane recovery, `MultiOutputRegressor` score and shape, bit-identical persistence of both new estimators, streamed mini-batch k-means recovering the three blobs |

`test_plot.mt` and `test_neural.mt` are the two suites closer to real unit tests
than smoke tests: hand-derived backpropagation is exactly the kind of code that runs happily
while being wrong, so the numbers are checked, not printed.

Everything else prints. Read a suite's output when you change an algorithm: the
printed numbers are the record of what the estimator did, and a wrong value will
not fail the build. `documentation/limitations.md` says this plainly rather than
pretending the suite is stronger than it is.

## The suites

| file | module under test | coverage |
|---|---|---|
| `test_utils.mt` | `utils.mt` | seeded `RandomState` reproducibility, array helpers, formatting |
| `test_core.mt` | `core.mt` | a hand-written `Dummy` estimator exercises the whole protocol: `describe`, `is_fitted`, `clone`, `set_params` rejection, `check_Xy` shape errors |
| `test_prep.mt` | `preprocessing.mt` | every scaler, encoder, imputer and discretiser, including `inverse_transform` where defined |
| `test_reg.mt` | `regression.mt` | all 20 regressors on an exact linear target; prints R² and a prediction per model |
| `test_clf.mt` | `classification.mt` | all 26 classifiers, accuracy and a decision on a separable problem |
| `test_clu.mt` | `cluster.mt` | all 15 clusterers, labels, inertia/score and `predict` where supported |
| `test_ens.mt` | `ensemble.mt` | the 10 combiners, including `VotingClassifier` and `StackingRegressor` |
| `test_decomp.mt` | `decomposition.mt` | PCA family, ICA, NMF, factor analysis, LDA — shapes and explained variance |
| `test_feat.mt` | `feature.mt` | scorers, `SelectKBest`, `RFE`, `permutation_importance` |
| `test_ms.mt` | `model_selection.mt` | splitters, `cross_val_score`, `cross_validate`, `learning_curve`, all four search classes |
| `test_metrics.mt` | `metrics.mt` | 40+ scores against hand-computed values on a tiny labelled set |
| `test_frame.mt` | `core.mt`, `pipeline.mt` | a landlord `DataFrame` end to end: estimators, name selectors, `feature_names_in_`, importance fallbacks, and a `Pipeline` that derives its output names from the frame |
| `test_anom.mt` | `anomaly.mt` | 9 detectors: fit, `decision_function`, `predict` (−1/1) |
| `test_pipe.mt` | `pipeline.mt` | `Pipeline`, `FeatureUnion`, `ColumnTransformer`, nested parameter names, NaN imputation through a pipeline |
| `test_expl.mt` | `explain.mt` | tree importance, `shap_values`, `lime_explain`, partial dependence |
| `test_pers.mt` | `persistence.mt` | round-trip of every registered class, checksum rejection, refusal path |
| `test_neural.mt` | `neural.mt` | tokeniser, gradient check of every parameter, training loss curve, `score`/perplexity, `generate` |
| `test_plot.mt` | `plot.mt` | scales, ticks, colour ramps, every figure's structure, coordinate bounds, file writers and the report |
| `test_lib.mt` | `lib.mt` | the generated facade exports what the modules define |

## Adding a suite

1. Create `tests/test_<module>.mt` with `fn main()`.
2. Import modules package-relatively (`import "src/regression" as R;`).
3. Seed every random draw — `RandomState(42)` — so failures are reproducible.
4. If you are pinning a number, add a `check` helper (copy it from `test_ms.mt`)
   and assert; do not rely on a printed line a human has to read.
5. `python tools/run_tests.py <name>` to confirm it is picked up.
