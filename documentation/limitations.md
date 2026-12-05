# Limitations

Everything in this document is a real constraint of the current implementation.
None of it is a to-do list disguised as a caveat; each item describes behaviour
you can observe today.

- [Runtime and performance](#runtime-and-performance)
- [The transformer is toy scale](#the-transformer-is-toy-scale)
- [Plotting](#plotting)
- [Approximations](#approximations)
- [Statistical caveats](#statistical-caveats)
- [Persistence](#persistence)
- [Defects found by the example catalogue](#defects-found-by-the-example-catalogue)
- [What is not implemented](#what-is-not-implemented)
- [Maintenance hazards](#maintenance-hazards)
- [Determinism and safety](#determinism-and-safety)
- [How far the tests go](#how-far-the-tests-go)

## Runtime and performance

`ml` runs on the Spid3r VM. There is no BLAS, no vectorised NumPy-style
dispatch, and no parallelism — every inner loop is a `while` over a flat float
list. Spid3r 1.5.5 added two things that move the ceiling:

- the interpreter loop itself is unchanged, but **microsecond timing**
  (`now_us`) arrived, so sub-millisecond steps are measurable;
- the **native (AOT) backend now resolves imports**, and on a plain
  elementwise loop it runs ~40× faster than the VM (a 200k-element sum: 466 µs
  native vs 18.4 ms VM). The backend is still young — it currently panics
  compiling parts of this package — so `ml` remains VM-targeted until it is
  stable.

| Operation | Cost | Measured |
|---|---|---|
| `Ridge` fit, 2000×8 | `O(n·d²)` | 81 ms |
| `PCA(3)` fit, 2000×8 | `O(n·d²)` | 363 ms |
| `DecisionTreeRegressor` fit, 2000×8 | `O(n·d·log n)` | 973 ms |
| `KNeighborsRegressor` predict, 2000×8 | `O(n_train · n_test · d)` | 87 000 ms |
| `RandomForestRegressor(25)`, 800×6 | 25 trees | 8 700 ms |
| `AgglomerativeClustering(k=5)`, 600×2 | `O(n³)` naive | 7 500 ms |

The full table is in [`benchmarks/results.md`](../benchmarks/results.md).

Practical reading: **anything above a few thousand rows with an `O(n²)` or
`O(n³)` step is slow.** k-NN, DBSCAN, OPTICS, mean shift, spectral clustering,
agglomerative clustering, MMD-based kernels, `silhouette_score` and
`permutation_importance` all fall into that class. They are correct; they are not
fast. For larger data, use a model whose cost is linear in `n` — ridge, logistic
regression, SGD, a single tree, or histogram boosting.

There is no `n_jobs`. Nothing runs concurrently. Nothing is cached between calls
except where a `Pipeline` is given a `memory` map.

## The transformer is toy scale

`neural.mt` implements a decoder-only transformer properly — multi-head causal
attention, pre-norm blocks, weight-tied output, Adam — but the interpreter caps
what is usable. Measured throughput is roughly **1.1 million multiply-adds per
second**, and a forward *and* backward pass costs a multiple of that per token.

| what | consequence |
|---|---|
| `d_model=16`, 1 block, `max_len=24` | about 0.25 s per optimisation step |
| `d_model=32`, 2 blocks, `max_len=32` (the defaults) | minutes per hundred steps |
| attention memory | `O(T² · heads)` per layer — doubling `max_len` quadruples it |
| `generate` | no KV cache: each new token re-runs a full `max_len`-position forward pass, so sampling is `O(n_tokens · max_len²)` |

The shipped example is a 12-dimensional, 160-step model that learns the shape of
a 200-character corpus in about a minute. It reproduces that corpus's phrasing.
**It does not write English, and no configuration of this module will.**

Also absent, deliberately or for lack of an autograd:

- no dropout, weight decay, learning-rate schedule or gradient accumulation;
- no byte-pair tokenisation — `CharTokenizer` is character level, so the
  vocabulary is the corpus alphabet;
- no checkpointing, mixed precision, batching across sequences, or beam search;
- no persistence: `GPT` is **not** in `default_registry()`, so `save_model`
  refuses it. There is no serialised form of the weights or the vocabulary yet.

The gradient check in `tests/test_neural.mt` verifies all 960 parameters of a
tiny model to `1e-6`. That check is not free — it costs two forward passes per
parameter — so it is a test-scale guarantee, not something you can run on a model
large enough to be interesting.

## Plotting

`plot.mt` emits SVG text. That choice buys portability and costs three things:

**Text is not measured.** Spid3r has no font metrics, so the renderer assumes
`0.55 × font-size` per character. Consequences you can see:

- tick labels longer than ~8 characters on a narrow axis can still collide; the
  renderer rotates them past 6 categories or 5 characters, and that heuristic is
  the whole defence;
- ticks are clipped to the panel. `nice_ticks` rounds outward, so a tick that
  lands past the padded domain is dropped rather than drawn outside the axes,
  and a label that would spill past the left or right edge is re-anchored
  inward. The visible consequence is that the first or last tick of an axis is
  sometimes absent — the axis still ends where the data does;
- the legend box is sized from an estimate, so a label of unusual width can
  overflow it;
- `Report`'s print stylesheet scales figures, so on paper a wide figure is
  shrunk rather than re-laid-out.

**There is no interactivity and no raster export.** No tooltips, no zoom, no PNG.
The output is deliberately script-free so a report can be emailed or opened
offline; convert with any browser or `rsvg-convert` if you need a bitmap.

**Cost is string concatenation.** Each element is appended to a growing string:

| figure | elements | SVG size | time |
|---|---|---|---|
| 300-point scatter | ~300 circles | ~12 KB | instant |
| 2 000-point scatter | ~2 000 circles | ~80 KB | noticeable |
| 5 000-point scatter | ~5 000 circles | ~200 KB | a second or more |

Subsample or aggregate before plotting a large sample; the figure does not get
more readable at 5 000 points anyway.

Also absent, deliberately:

- **log scales** — every axis is linear, so a heavily skewed variable is better
  shown with `plot_ecdf` or a log-transformed column;
- **date/time axes** — pass numeric positions and label them with `xticks`;
- **facets / small multiples** — `plot_pairplot` is the only grid layout; anything
  else means composing figures yourself or placing several SVGs in a `Report`;
- **a colour-blind-safe guarantee** — the palette is Tableau 10; it is not
  perceptually uniform and the sequential ramp is not viridis;
- **accessibility metadata** — figures carry `role="img"` but no `<title>`/`<desc>`
  or alt text, so a screen reader gets nothing. Put the caption in the report.

## Approximations

These are deliberate, documented trade-offs rather than bugs:

| Component | Approximation | What you lose |
|---|---|---|
| `HistGradientBoosting*` | splits only on histogram bin boundaries (`max_bins`) | exact optimal cut points; accuracy difference is usually small |
| `MiniBatchKMeans` | small-batch streaming centre update | slightly worse inertia than full Lloyd; run-to-run variation if the seed is `null` |
| `SparsePCA` | elastic-net formulation | the true sparse-PCA optimum; components are not orthogonal |
| `HDBSCAN` | tree built from a core-distance-pruned minimum spanning tree | exact hierarchy in pathological geometries |
| `BIRCH` | flat clustering-feature tree (no branching factor) | exact only when all CFs fit in one leaf |
| `RANSACRegressor` | random subsets, best-of-`max_trials` | any guarantee of the global optimum |
| `TheilSenRegressor` | subsampled point pairs when `n` is large | the exact repeated median |
| `IterativeImputer` | round-robin ridge to a fixed point | a joint maximum-likelihood imputation |
| `RandomProjection` | Johnson–Lindenstrauss embedding | distances are preserved only in expectation |
| `CalibratedClassifierCV` | Platt scaling on `cv` out-of-fold predictions | calibration quality on very small data |
| `shap_values` (sampled regime) | `n_samples · d` permutation samples | the exact Shapley value; the estimate is unbiased, not exact |
| `lime_explain` | local weighted ridge on perturbed samples | stability — rerun with a different seed and the weights move |

`shap_values` switches to **exact** enumeration whenever `d ≤ max_features`
(default 10), so the sampled regime only applies to genuinely wide inputs.

## Statistical caveats

These are properties of the methods themselves. They are not fixable in code,
only in how you use it.

**`TargetEncoder` leaks by construction.** It replaces a category with the mean
target of that category in the training data. Fitted on the full dataset and then
evaluated on a hold-out split, it will report a score that is too high. Fit it
inside a cross-validation fold — which is exactly what happens when it is a
`Pipeline` step and the pipeline is passed to `cross_val_score` or
`GridSearchCV`. The test suite checks the pipeline path, not the leaky one.

**Impurity importance is biased toward high-cardinality features.** A feature
with many distinct values offers more split points and therefore more chances to
reduce impurity by luck. `permutation_importance` is the safer default for
deciding what matters.

**Permutation importance splits credit between correlated features.** If two
columns carry the same signal, permuting either one alone leaves the other
available, so both can look unimportant. Dropping them together is the honest
test.

**Partial dependence assumes feature independence.** Sweeping `x0` over its
marginal range and averaging predictions evaluates combinations of `x0` and the
other features that may never occur in the data. When features are strongly
correlated, the PDP is extrapolating.

**LIME is not stable.** The explanation depends on the perturbation distribution,
the kernel width, and the random seed. Two runs on the same row with different
seeds can disagree in sign for a weak feature. `compare_local_methods` exists
precisely so you can see SHAP, LIME and the linear contribution disagree before
you trust any one of them.

**`silhouette_score` is `O(n²)` in both time and memory.** It is fine on a few
thousand rows and unusable beyond that. `davies_bouldin_score` and
`calinski_harabasz_score` are `O(n·k)` and are the practical choice on larger
data.

**Density-based detectors are fixture-sensitive.** On the radial-ring fixture in
`tests/test_anom.mt`, `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`,
`EllipticEnvelope`, `MahalanobisDetector` and `KNNOutlierDetector` recover all
10 planted outliers; `HBOS` recovers 8, and `COPOD` / `ECOD` recover 7. That is
expected behaviour for methods that assume feature independence (`HBOS`) or
estimate marginals from a small sample (`COPOD`, `ECOD`), and the test asserts
the achieved rate rather than pretending it is 10.

**`class_weight` is not universal.** In the classification module it is honoured
by `LogisticRegression`, `RidgeClassifier`, `Perceptron`, `SGDClassifier`,
`DecisionTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`,
`SVC`, `LinearSVC` and `KernelSVM`. Every other estimator has no such parameter,
so passing one throws rather than being silently ignored. No regressor accepts
`class_weight`; use `sample_weight` there.

## Persistence

**The checksum is not a signature.** It is a rolling 31-bit hash over the payload
lines. It detects truncation and accidental corruption. It does **not** defend
against a deliberately crafted file — anyone can recompute the hash.

**What actually prevents code execution is the format.** The payload is a
code-free tag stream: an `O` record is a class name plus a parameter map plus a
state map. Loading looks the name up in a fixed registry of 125 zero-argument
factories. An unknown class name is a hard error that says nothing from the file
is executed. There is no `eval`, no import, no callable in the payload.

**Closures cannot be serialised.** `FunctionTransformer` and
`LambdaTransformer` hold a function value. `get_state` on them throws explicitly
rather than writing a file that cannot be loaded. A pipeline containing one
cannot be saved.

**The format is versioned but not forward-compatible.** `format_version` is
checked; a file written by a newer format is rejected rather than guessed at.
Within version 1, a file is portable across machines, because the payload is
plain ASCII with `\n` line endings and no endianness-dependent fields.

**Restoring relies on the class name existing in the registry.** Adding a new
estimator means adding a factory to `default_registry()`, otherwise its saved
files cannot be loaded.

## Phase-2 approximations and policies

- **`LassoCV` / `ElasticNetCV`** re-solve each alpha from scratch (no warm
  starts) and, for ElasticNet, cross-validate a single `l1_ratio`; sklearn
  searches the ratio grid too. Selection is k-fold, not the efficient LOO.
- **GLM scoring.** `PoissonRegressor.score`, `GammaRegressor.score` and
  `TweedieRegressor.score` return **D²** (deviance-explained), matching
  sklearn — every other regressor in this package scores by R². Named scorers
  (`"r2"`, …) still work through `cross_val_score`.
- **Radius estimators throw on empty neighbourhoods** unless
  `outlier_label` is set — sklearn's rule. With a radius that is too small for
  sparse data, expect throws rather than silent zeros.
- **`IsotonicRegression` extrapolates flat.** Outside the fitted X range the
  prediction clips to the end block values (`out_of_bounds="clip"`), or is NaN
  with `"nan"`; there is no linear extrapolation.
- **Scoring callables cannot be persisted.** A search object is not persistable
  anyway; a pipeline whose step holds a closure is refused by `save_model`
  before a file is written.
- **`TargetEncoder(cv=0)` leaks** on `fit_transform` — it encodes with the full
  data, including the row's own target. Use `cv > 1` for internal out-of-fold
  encoding, or keep the encoder inside a `Pipeline` so cross-validation
  re-fits it per fold.

## Phase-4 approximations and policies

- **`ARIMA` is Hannan-Rissanen conditional least squares**, not exact MLE —
  with `q > 0` the MA terms are approximations. Smoothing parameters in
  `ExponentialSmoothing` come from a coordinate grid search, so they sit on a
  0.05 lattice. Seasonality is additive only. Both classes expose `forecast(h)`
  instead of `predict(X)` and are scored by forecast error, not R².
- **`SMOTE` is a resampler, not a transformer**: `fit_resample(X, y)` is called
  once before `fit`; there is no `transform`, no Pipeline support, no
  persistence. Single-sample classes are skipped (nothing to interpolate).
- **MLP wrappers train with plain Adam** — no learning-rate schedules, no
  validation-split early stopping (`tol`/`patience` act on the training loss),
  and `sample_weight` is ignored. Deep architectures beyond MLP are
  deliberately out of scope: the VM has no autograd and ~1M ops/sec.
- **`StepwiseRegressor` is greedy** on training-sample criteria — no guarantee
  of the globally best subset, and AIC/BIC can keep a noise column.

## Structural limits after Phase 3

- **Feature names are metadata, not a column type.** `ColumnTransformer` accepts
  an optional `feature_names` argument and resolves string selectors by exact
  match; a landlord `DataFrame` supplies those names itself, so no estimator
  needs to be told them. Every estimator fitted from a frame records
  `feature_names_in_`, and the names travel down the pipeline:
  `Pipeline.get_feature_names_out()` derives them from the fitted steps rather
  than synthesising `x0 …`, and a sub-transformer of unchanged width names its
  columns after the ones it received. The model itself still trains on
  positional columns (names never become a distinct type), and there are no
  slice/glob/callable selectors and no `verbose_feature_names_out` switch.
- **Monotone constraints are tree-regressor only.** `DecisionTreeRegressor`
  enforces them exactly (split filter + bounds clipping). Ensembles and
  boosting build on residuals where per-tree constraints do not compose into a
  monotone ensemble, so `monotonic_cst` is rejected there rather than
  half-honoured. The constraint costs fit quality by construction.
- **Multi-metric scoring is report-only.** `cross_validate` scores a list of
  metrics per fold; the search classes still optimise a single number, and
  `cross_val_score` refuses a list instead of silently picking one.

## Streaming and partial fit

`MiniBatchKMeans.partial_fit` runs one mini-batch step per call. The **first**
call initialises every centre from that chunk alone, so a stream whose first
chunk carries only one cluster cannot discover the others — exactly the
caveat sklearn documents. Interleave the stream, or buffer a representative
first batch. `labels_` stays unset after `partial_fit` (use `predict`);
`inertia_` refers to the most recent chunk against the updated centres.

## Defects found by the example catalogue

Writing `examples/07`–`18` — one section per class and then one per function, all
of them executed — turned up ten defects that the test suite did not catch. Four
are fixed, six are open or by-design. They are recorded here because the examples
reproduce them, and because a caveat that says "this function exists" without
saying "and here is where it breaks" is worse than no caveat.

### Fixed

| Class | Defect | Fix |
|---|---|---|
| `IterativeImputer` | `fit` started from the raw matrix, so the first `ridge_fit` call regressed a column containing `NaN` and the linear solve failed. Any input with a missing value raised instead of imputing. | the working matrix is seeded with the column means before the first sweep, as sklearn does |
| `ComplementNB` | `joint_log_likelihood` *added* the complement log probability instead of subtracting it, which ranks every class backwards. On a perfectly separable three-class problem it scored 0.00 accuracy — it predicted the single worst label for every row. | the term is negated |
| `StratifiedGroupKFold` | the assignment objective weighted class balance 100× against bucket size, so class balance (worth 11–67 rows) always beat the 10-row size difference. Every group landed in bucket 0: fold 0 tested the whole dataset and the other folds had empty training sets. | the class term is weighted 3, so it only breaks near-ties, as its comment always claimed |
| `linear_predict` (`has_intercept_col=true`) | the `true` branch looped over all `d` columns of a `(d+1)`-column design matrix, so it multiplied `coef[1]` by the intercept column (always 1.0) instead of by `x0`, and ran one index past the end of `coef`. Every internal caller passes `false`, so the branch had never been executed and was simply wrong — it raised out of bounds on any input. | the loop bound is `d - 1` and it indexes `base + c + 1`; both branches now produce identical predictions (`examples/17_numerics_layer.mt` checks them against each other) |

### Open

| Class | Symptom | Workaround |
|---|---|---|
| `HDBSCAN` | returns a single cluster regardless of `min_cluster_size`. Four well-separated blobs (60 points each, sigma 0.7) come back as one cluster with ARI 0.01; `min_cluster_size` of 3, 5, 8, 15 and 25 all behave the same, so the fault is in cluster extraction from the hierarchy, not in the density estimate. | use `DBSCAN` or `OPTICS`, which find the same blobs correctly (`examples/10_clustering_zoo.mt`) |
| `SVC`, `KernelSVM` | the SMO working-set loop stops early and the result is very sensitive to `gamma`: on one fixed three-class split, `gamma="scale"` scores 0.68, `gamma=0.2` scores 0.90, and sweeping `C` over 0.1/1/10/100 gives 0.83/0.68/0.70/0.85 — non-monotone, which convergence failures produce and well-posed fits do not. `n_iter_` is also never assigned, so it reads 0 however long the fit took. | tune `gamma` explicitly with a cross-validated search; prefer `LogisticRegression` or a tree ensemble when you need a reliable answer rather than a kernel method |
| `CalibratedClassifierCV` | calls `predict_proba` on the base estimator, so it raises for the margin classifiers it is most useful for (`LinearSVC`, `Perceptron`, `PassiveAggressiveClassifier`) — `LinearSVC.predict_proba: not implemented`. sklearn falls back to `decision_function`. | calibrate a model that already has probabilities (a tree is the textbook case, since it emits 0 and 1) |

Two smaller reporting bugs, recorded for completeness: `MultiOutputClassifier`
never sets `n_outputs_` (it is `null` after `fit`, while `estimators_` is
correct), and `IncrementalPCA`'s `explained_variance_ratio_` sums to 1.0000 on
rank-2 data where `PCA` reports 0.9982 — the incremental variant drops the
residual variance from the denominator.

### Open, or worth knowing before you call them

These came out of `examples/17` and `examples/18`, which call the module-level
functions directly instead of through a class. None of them is a crash — the
function returns *something* — but each one returns something other than what
its name suggests.

| Function | What actually happens | What to do |
|---|---|---|
| `cut_linkage(merges, n, keep)` | `keep` is the number of **merges applied**, not the number of clusters kept. Passing `3` on 90 rows gives 87 clusters, not 3. | to stop at `k` clusters, pass `n - k` (`examples/18_engine_internals.mt` states this inline) |
| `gp_predict`, `gp_sigma` | despite the names these are Nadaraya-Watson kernel smoothers, not Gaussian-process posteriors. `gp_sigma` is a kernel-weighted RMS *distance to the observed points*, so it does **not** collapse to 0 at an observed `x` — at `x=2.0` with data at 0/1/2/3 it returns 0.86, not 0. | treat `gp_predict` as a smooth interpolator and `gp_sigma` as a roughness measure used for expected-improvement ranking, not as an uncertainty |
| `check_weights(who, null, n)` | returns `null`, not a ones vector. Every other weight helper substitutes a default. | if a weight is mandatory, call `weights_or_ones`, which does substitute ones |
| `apply_nested_params(entries, params, who)` | **mutates the step list in place** and returns only the keys that had no `__` in them. Reading its return value as the new steps loses the update. | read the mutation back through `entries[i]["est"].get_params()`; the return value is the leftover plain keys |
| `model_to_text` | embeds a `created_ms` wall-clock timestamp in the header, so the full text differs on every call. This is by design — the checksum covers the payload only — but it means the *text* is not a content hash. | compare payloads, not full text, if you need to test that two saves are the same model (`examples/18_engine_internals.mt` does this) |
| `u.fmt_float(v, nd)` | its integer scaling overflows above roughly `1e15`, raising instead of printing — the same class of failure as its `NaN` case, but for large numbers rather than missing ones. | guard on magnitude as well as `v != v` before calling it; see `f()` in `examples/17_numerics_layer.mt` |

## What is not implemented

| Missing | Consequence |
|---|---|
| Sparse matrices | dense only; a one-hot encoding of a high-cardinality column becomes a very large dense matrix |
| Named columns beyond exact matching | a landlord `DataFrame` is accepted by every estimator and pipeline (`core.to_2d` builds the matrix from it, in `col_names` order, rejecting non-numeric columns by name). Every fitted model stores `feature_names_in_`, `feature_importance` / `permutation_importance` fall back to it when `feature_names=` is omitted (an explicit argument still wins), and `Pipeline.get_feature_names_out()` derives output names from the fitted steps. Names remain positional metadata: selectors are exact string matches only — no slice/glob/callable selectors |
| `warm_start` | supported on `RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, `Bagging*` — a refit keeps the fitted estimators and adds/removes stages to reach `n_estimators`; `warm_start=false` rebuilds. `AdaBoost*` and `HistGradientBoosting*` still reset: their evolving sample-weight vector / bin-mapper state is not stored on the fitted model, so a continuation cannot be exact. `IncrementalPCA` and the SGD family are incremental by design |
| Parallelism / `n_jobs` | single-threaded throughout |
| GPU | none |
| Online learning beyond SGD / `MiniBatchKMeans` / `IncrementalPCA` | batch fits only |
| Multi-label metrics | `hamming_loss` and `precision_score` / `recall_score` / `f1_score` / `fbeta_score` with `average="micro"|"macro"|"weighted"|"samples"` accept 2-D indicator matrices. `MultiOutputClassifier` still predicts each label independently, so a label-correlation-aware model (classifier chains) does not exist, and label-ranking losses (`coverage_error`, `label_ranking_loss`) are absent |
| ONNX / PMML export | only the native text format |
| `sample_weight` on every estimator | supported where it is statistically meaningful; check `get_params()` |
| Automatic hyper-parameter defaults tuned for real data | defaults are reasonable starting points, not tuned values |

## Maintenance hazards

**Construct with `ClassName(args)` — both construction forms now work.**
Spid3r 1.5.5 fixed the two `new` defects this package was written around: `new
ClassName(args)` now calls the constructor with its arguments, and inherited
members resolve through the checker even across module boundaries. The bare
form `ClassName(args)` remains the convention here (every example, test and doc
snippet uses it, and it was the only safe spelling on 1.5.4), but `new
Ridge(1.0)` is now equally correct.

**The 153-field block on `BaseEstimator` is generated, not derived.** Spid3r has
no reflection, so `get_state` / `set_state` can only reach attributes that are
declared. Adding an estimator with a new fitted attribute (say `loadings_`) means:

1. declaring `public let loadings_: any;` on `BaseEstimator`, and
2. adding the guarded read to `get_state` and the guarded write to `set_state`.

Skip either step and the attribute silently disappears on save/reload — the
model reloads, predicts, and gives a *different* answer. `tests/test_pers.mt`
catches this for the models it covers; it cannot catch a model nobody tested.

**Duplicate field declarations are a hard error.** A field may be declared only
once per class, which is why the generated block excludes `n_features_in_`,
`n_iter_` and `converged_` — those are declared directly.

**`src/lib.mt` and `documentation/api.md` are generated.** Editing them by hand
is wasted work: the next `python tools/gen_facade.py` or
`python tools/gen_docs.py` overwrites them. Edit the modules and regenerate.

## Determinism and safety

- `random_state=null` seeds from the clock. Two runs of the same script differ.
  Pass an integer for reproducible results; every example in `examples/` does.
- Estimators are **mutable** and not thread-safe. Two threads calling `fit` on
  the same instance will corrupt each other's state. Clone per thread.
- `fit` mutates in place and returns `self`, so `model.fit(X, y).predict(X)`
  works — but a failed `fit` may leave partial state behind. It does not reset
  `_fitted` to `false` on failure, so an estimator that was fitted once and then
  re-fitted with bad input keeps its *previous* fitted attributes.
- `Pipeline` with `memory=null` (the default) does not cache anything. Passing a
  shared `map()` enables caching; the cache key includes the block's content
  hash, so mutating the data between fits invalidates it.

## How far the tests go

`tests/` contains 18 suites and ~2 700 lines. They are a hybrid:

**Smoke coverage.** Each suite drives every public entry point of its module with
real data and prints the result. A pass means nothing threw and the printed
values are plausible — not that each number was checked against a reference. This
is the bulk of the suite, and it is the reason a broken estimator is caught
immediately: an exception fails the run.

**Asserted invariants.** Where a property is load-bearing, the suite asserts it
with `check` / `check_near` and a `throw` on failure:

- the estimator protocol (`n_features_in_` set, `predict` returns `(n,)`,
  `predict_proba` rows sum to 1, `clone` is unfitted and independent)
- validation error paths (unfitted estimator, feature mismatch, unknown
  parameter, ragged input, NaN where it is not allowed)
- SHAP additivity, in the exact and the tree regimes: `base + Σφ == prediction`
  to `1e-9`
- PCA inverse-transform round-trips
- persistence round-trips are bit-identical for nine model families
- `save_model` refuses a class the registry cannot rebuild
- `scoring=null` dispatches on the estimator family (a regression model must be
  scored with R², not accuracy)
- a fitted search object reports `is_fitted() == true` and inherits the family of
  the estimator it wraps
- every gradient of a tiny transformer matches a central finite difference to
  `1e-6` (960 parameters checked, `tests/test_neural.mt`)
- every figure is a well-formed SVG with a single root, no `NaN`/`inf`/`null`,
  and no coordinate outside its own canvas (255 checks, `tests/test_plot.mt`)
- reproducible seeds give identical results

They do **not** verify parity with scikit-learn. A few algorithms will produce
different numbers than scikit-learn on the same data — different SMO ordering,
different k-means++ seeding, different tie-breaking — and the tests assert the
behaviour `ml` guarantees, not the behaviour another library happens to produce.
