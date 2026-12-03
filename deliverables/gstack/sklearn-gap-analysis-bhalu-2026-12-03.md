# bhalu vs scikit-learn — Gap Analysis & Implementation Plan

**Date:** 2026-12-03 · **Reviewer:** gstack-product-reviewer · **Package:** `bhalu` (Spid3r ML)

Every claim below was verified against the actual sources in `src/` (grep + read), not assumed.
Several items the brief suspected missing **do exist**; they are marked ✅ so nobody re-implements them.

---

## Implementation status (updated 2026-12-03, later)

**Phase 1 — shipped** (commit `93360eb`): `RidgeCV`, `MultiOutputRegressor`,
`calibration_curve`, `cross_val_predict(method=, groups=)`,
`permutation_test_score`, `TimeSeriesSplit` / `GroupShuffleSplit` /
`StratifiedGroupKFold` splitter classes, `refit_time_` + `best_index_` on all
four searchers, `hamming_loss` / `jaccard_score` / `hinge_loss` /
`mean_gamma_deviance`, `cosine_similarity` / `paired_distances`,
`MiniBatchKMeans.partial_fit`. Verified by `tests/test_phase1.mt`; 19/19
suites green at that commit.

**Phase 2 — shipped** (this commit): `LassoCV`, `ElasticNetCV`,
`IsotonicRegression` (PAVA), `PoissonRegressor` / `GammaRegressor` /
`TweedieRegressor` (IRLS + deviance line search), the new `src/neighbors.mt`
module (`NearestNeighbors`, `RadiusNeighborsClassifier`,
`RadiusNeighborsRegressor`), `HalvingRandomSearchCV`, scoring callables
(`scoring=fn`), `TargetEncoder` internal CV, `OneHotEncoder`
`min_frequency` / `max_categories` (infrequent grouping), `LabelBinarizer`,
`LabelEncoder` unseen-label policy, and `CalibratedClassifierCV(method="isotonic")`
— which was previously accepted and silently ignored. Verified by
`tests/test_phase2.mt`; 20/20 suites green, selftest 33/0, installable.

**Phase 3 — shipped (the parts that live in this package).** `feature_names_in_`
on `ColumnTransformer` plus string selectors (exact names, mixed int/name
lists); multi-metric `cross_validate` (`per_metric`); `monotonic_cst` on
`DecisionTreeRegressor` (split filter + bounds clipping, verified 0 violations
on both directions). Verified by `tests/test_phase3.mt`; 21/21 suites green.
**Still out of scope:** global name tracking on every estimator (names stay a
`ColumnTransformer` feature), monotone constraints on ensembles (per-tree
constraints do not compose), AOT vector kernels (toolchain work — the native
backend still panics on this package), `n_jobs` (no concurrency in the VM), and
`LatentDirichletAllocation` (optional).

---

## Part 1 — Gap Analysis by sklearn area

### 1.1 `model_selection` (`src/model_selection.mt`, 1,642 lines)

**Exists (verified):** `KFold`, `StratifiedKFold`, `RepeatedKFold`, `LeaveOneOut`, `LeavePOut`, `GroupKFold` (classes), `train_test_split`, `stratified_split`, `group_split`, `time_series_split`, `train_validation_test_split` (functions); `GridSearchCV` (with `cv_results_`, `best_estimator_`, `refit`), `RandomizedSearchCV`, `HalvingGridSearchCV` (= successive halving), `BayesianSearchCV` (GP-surrogate); `cross_val_score`, `cross_validate` (returns `fit_times`/`score_times`), `cross_val_predict`, `learning_curve`, `validation_curve` (both return **data maps**, not just plots), `compare_models`, `nested_cross_validate`. `resolve_folds` duck-types any splitter object with `.split(...)` — so new splitter classes integrate for free.

| Gap | Rating | Notes |
|---|---|---|
| `TimeSeriesSplit` as a splitter **class** (fn exists but isn't protocol-compatible with `resolve_folds`) | 🔴 | Trivial wrapper; temporal data is core science workflow |
| `GroupShuffleSplit` / `StratifiedGroupKFold` | 🟠 | `group_split` fn exists; class + grouped-stratification missing |
| `cross_val_predict` `method=` (proba) and `groups=` param | 🔴 | Currently predict-only; blocks OOF-proba workflows (calibration, stacking by hand) |
| `permutation_test_score` | 🔴 | Significance testing; reuses `cross_val_score` + existing permutation machinery |
| `HalvingRandomSearchCV` | 🟡 | Cheap once `HalvingGridSearchCV` exists |
| Scoring **callables** (`scoring=fn`) | 🟠 | Spid3r has function values (`FunctionTransformer` proves it); persistence must refuse them like it refuses `FunctionTransformer` |
| Multi-metric scoring (`scoring=list of strings`) | 🟡 | `cross_validate` could accept a list and return a map of metric→scores |
| `refit_time_`, `best_index_` on the four search classes | 🟠 | Trivial; `cross_validate` already times, searches don't |
| Successive halving / Bayesian search | ✅ | Both exist (halving + GP-EI surrogate) |
| `GroupKFold` | ✅ | Exists (round-robin assignment; sklearn ≥1.6 also changed its strategy — parity is acceptable) |

### 1.2 `metrics` (`src/metrics.mt`, 1,717 lines)

**Exists (verified — the brief suspected all of these missing):** `brier_score_loss`, `top_k_accuracy_score`, `balanced_accuracy_score`, `mean_absolute_percentage_error`, `median_absolute_error`, `explained_variance_score`, `max_error`, `adjusted_r2_score`, `mean_squared_log_error`, `mean_poisson_deviance`, `roc_auc_score` (binary + macro OVR), `average_precision_score`, `log_loss`, `cohen_kappa_score` (weighted), `matthews_corrcoef`, `classification_metrics` (= one-call `precision_recall_fscore_support` equivalent, returns a map), `classification_report`, `silhouette_samples`, `davies_bouldin_score`, `calinski_harabasz_score`, ARI/NMI/homogeneity/completeness/v-measure/Fowlkes-Mallows, `multioutput_accuracy_score`.

| Gap | Rating | Notes |
|---|---|---|
| `hamming_loss`, `jaccard_score`, `hinge_loss` | 🟠 | Cheap; `hamming`/`jaccard` distance fns already exist in `utils.mt` |
| `mean_gamma_deviance`, `d2_tweedie_score`, `d2_pinball_score` | 🟡 | Deviance family completions; `mean_poisson_deviance` is the template |
| `multilabel_confusion_matrix` + multilabel metrics | 🟡 | `MultiOutputClassifier` exists but metrics are single-label (documented limitation) |
| Pairwise metric surface in `metrics` (`cosine_similarity`, `paired_distances`, `paired_cosine_distances`) | 🟠 | `pairwise_distances` exists in `utils.mt` but is not surfaced as the sklearn-style metric API |
| `label_ranking_average_precision_score` | ⚪ | Niche; skip until multilabel is a goal |

### 1.3 `preprocessing` (`src/preprocessing.mt`, 2,657 lines)

**Exists (verified — brief suspected all missing):** `RobustScaler`, `MaxAbsScaler`, `Normalizer`, `QuantileTransformer`, `PowerTransformer` (**both** `yeo-johnson` and `standardize`, `lambdas_` fitted attr), `KBinsDiscretizer` (`uniform`/`quantile` strategies via `strategy` param), `OneHotEncoder` (`drop_first`, `handle_unknown`), `OrdinalEncoder`, `LabelEncoder`, `TargetEncoder` (with `smoothing`; leak documented honestly), `BinaryEncoder`, `FrequencyEncoder`, `SimpleImputer`, `KNNImputer`, `IterativeImputer`, `MissingIndicator`, `PolynomialFeatures`, `Binarizer`, `FunctionTransformer`, `OutlierClipper`.

| Gap | Rating | Notes |
|---|---|---|
| `TargetEncoder` with internal CV (sklearn 1.3+ fits categories out-of-fold internally) | 🟠 | Current one leaks unless used in a Pipeline — documented, but internal-CV would make the standalone use safe. Reuse `stratified_kfold_indices` |
| `OneHotEncoder` `min_frequency` / `max_categories` | 🟡 | Cardinality guard for the dense-only reality — actually *more* valuable here than in sklearn |
| `LabelBinarizer` | 🟡 | Small; `one_hot_matrix` already exists in `core.mt` |
| `KBinsDiscretizer` `kmeans` strategy | 🟡 | `KMeans` machinery already in `cluster.mt` |
| `SplineTransformer` | ⚪ | B-spline basis is doable in while-loops but niche for tabular science; polynomial features cover most cases. Skip unless requested |

### 1.4 Linear models (`src/regression.mt`, `src/classification.mt`)

**Exists:** `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` (shared `coord_descent_fit`), `BayesianRidge`, `SGDRegressor`, `HuberRegressor`, `RANSACRegressor`, `TheilSenRegressor`, `QuantileRegressor`, `LogisticRegression`, `RidgeClassifier`, `Perceptron`, `SGDClassifier`, `PassiveAggressiveClassifier`, `Lasso`/`ElasticNet` all with `sample_weight` where meaningful.

| Gap | Rating | Notes |
|---|---|---|
| `RidgeCV` | 🔴 | The single most-used sklearn convenience; ~80 lines reusing `lstsq_coef`. Efficient LOO (dual ridge) or k-fold path — document which |
| `LassoCV` / `ElasticNetCV` | 🔴 | Path-then-CV over `coord_descent_fit`; reuses everything. ~150 lines |
| `MultiOutputRegressor` | 🔴 | `MultiOutputClassifier` exists — this asymmetry is the most conspicuous parity hole. ~120 lines, mirrors the classifier |
| `IsotonicRegression` (PAVA) | 🟠 | Pool-adjacent-violators is a pure while-loop algorithm; also the monotone calibration primitive. ~180 lines |
| `PoissonRegressor` / `TweedieRegressor` / `GammaRegressor` | 🟠 | IRLS with log link reuses the ridge normal-equation machinery per iteration; count/exposure data is common in science. Document: IRLS = full MLE for Poisson/Gamma, approximation for 1<p<2 Tweedie |
| `OrthogonalMatchingPursuit` | 🟡 | Greedy QR/Cholesky updates are doable; niche |
| `ARDRegression` | ⚪ | Needs evidence maximisation loops with heavy linear algebra; `BayesianRidge` covers 90% of use. Skip |
| `MultiTaskLasso/ElasticNet` | ⚪ | Requires `Y` matrix response everywhere; dense n×p×k loops get slow on the VM. Skip |
| `Lars`/`LassoLars` | ⚪ | Cholesky-heavy, fragile, niche. Skip |
| `PassiveAggressiveRegressor` | 🟡 | One more streaming update rule in the SGD family; trivial if someone wants it |

### 1.5 `ensemble` (`src/ensemble.mt`, 1,539 lines)

**Exists:** `BaggingClassifier/Regressor`, `VotingClassifier` (soft voting via `aligned_proba`)/`VotingRegressor`, **`StackingClassifier`/`StackingRegressor` with genuine out-of-fold training** (verified: stratified k-fold, base learners re-fit per fold, OOF probabilities feed the meta-learner), `BlendingClassifier/Regressor`, `RandomSubspaceClassifier/Regressor`, plus tree/boosting families in regression/classification modules.

| Gap | Rating | Notes |
|---|---|---|
| Stacking OOF | ✅ | Exists — do NOT re-implement |
| `StackingClassifier` `stack_method=` (features, not just proba) | 🟡 | Minor option |
| HistGB `interactions`/`monotonic_cst` | ⚪ | Monotone constraints need `tree.mt` arena surgery; perf-bounded; skip (see Phase 3 note) |
| IsolationForest tuning | ✅ | In `anomaly.mt`, complete |

### 1.6 `neighbors` — **no module exists**

**Exists:** `KNeighborsClassifier`, `KNeighborsRegressor`, `pairwise_distances`, `kneighbors_rows` (in `utils.mt`).

| Gap | Rating | Notes |
|---|---|---|
| `NearestNeighbors` (general `kneighbors` → distances+indices, unsupervised) | 🟠 | Foundation primitive for graph building, outlier tooling, manifold-ish work; ~150 lines wrapping existing utils |
| `RadiusNeighborsClassifier/Regressor` | 🟡 | Same O(n²) cost class as k-NN; fine at documented scale |
| `KNN` graph / `kneighbors_graph` | 🟡 | Comes almost free once `NearestNeighbors` exists |
| KD-tree / ball-tree | ⚪ | On the VM the constant factors drown asymptotic gains; document O(n²) honestly instead (already done in limitations.md) |

### 1.7 `decomposition` (`src/decomposition.mt`, 2,000 lines)

**Exists:** `PCA`, `IncrementalPCA`, `KernelPCA`, `SparsePCA`, `TruncatedSVD`, `FastICA`, `FactorAnalysis`, `NMF`, `RandomProjection` (JL, documented), `FeatureAgglomeration`.

| Gap | Rating | Notes |
|---|---|---|
| `LatentDirichletAllocation` | 🟡 | Only if text topic-modelling is a target audience need. Mean-field variational or collapsed Gibbs, both documentable approximations. ~300 lines |
| `DictionaryLearning` / `MiniBatchDictionaryLearning` | ⚪ | SparsePCA already offers the sparse-coding view. Skip |
| `MiniBatchSparsePCA` | ⚪ | Skip |
| ICA convergence diagnostics (`converged_`, per-iteration delta) | 🟡 | Trivial field + honest reporting |

### 1.8 `cluster` (`src/cluster.mt`, 3,622 lines) — near-complete

**Exists (15):** KMeans, MiniBatchKMeans, KMedoids, DBSCAN, HDBSCAN, OPTICS, Agglomerative, Hierarchical, Spectral, MeanShift, AffinityPropagation, BIRCH, GaussianMixture, FuzzyCMeans, BisectingKMeans; `silhouette_samples` in metrics; `k_sweep`.

| Gap | Rating | Notes |
|---|---|---|
| `MiniBatchKMeans.partial_fit` | 🟠 | The streaming centre update already exists inside `fit`; exposing `partial_fit` is a re-plumbing, and it's the only online clusterer |
| `SpectralClustering` eigen options (arpack-ish alternatives, `n_init` on discretisation) | ⚪ | Power iteration is the right choice on the VM; skip |
| `silhouette_samples` | ✅ | Exists in metrics.mt |
| HDBSCAN `predict` on new points | 🟡 | Documented approximation territory; only if users ask |

### 1.9 Inspection / calibration (`src/explain.mt`, `src/classification.mt`)

**Exists:** `partial_dependence` (1d + 2d), `ice_curves`, `decision_boundary_2d`, exact-or-sampled SHAP (additivity tested to 1e-9), LIME, `permutation_importance`, `feature_contribution`, `compare_local_methods`; `CalibratedClassifierCV` (Platt on OOF predictions).

| Gap | Rating | Notes |
|---|---|---|
| `calibration_curve` (reliability data: bins → mean proba / frac pos) | 🔴 | `CalibratedClassifierCV` exists but you can't *diagnose* calibration without the curve. ~80 lines |
| `CalibratedClassifierCV` isotonic method | 🟠 | Falls out of Phase 2 `IsotonicRegression` — turn the Platt-only class into `method="sigmoid"|"isotonic"` |
| Monotonicity constraints | ⚪ | Needs `tree.mt` arena changes + heavy testing; documented PDP independence caveat is the honest alternative. Phase 3 |
| Partial dependence `kind="average"|"individual"|"both"` as one API | ✅ | `partial_dependence` + `ice_curves` cover it |

### 1.10 `pipeline` (`src/pipeline.mt`, 1,424 lines)

**Exists:** `Pipeline` (leak-safe refit, `memory` caching with content-hash keys, `step__param` nesting), `FeatureUnion` (+`make_union` with `weights`), `ColumnTransformer` (`remainder="drop"|"passthrough"`, `named_transformers_`, bounds-checked integer columns), `make_pipeline`, `make_transformer_pipeline`, `make_column_transformer`, `LambdaTransformer`, `CachedTransformer`, `fit_and_evaluate`, `pipeline_summary`.

| Gap | Rating | Notes |
|---|---|---|
| String selectors in `ColumnTransformer` | 🟠 | Blocked on feature-name tracking (1.12). With `feature_names_in_` plumbed through `check_X`, selectors become honest; without it, they'd be dishonest sugar |
| `verbose_feature_names_out`, `get_feature_names_out` on ColumnTransformer | 🟡 | `get_feature_names_out` exists on encoders per limitations.md; ColumnTransformer-level composition missing |
| `Pipeline` slicing (`pipe[1:]`) | ⚪ | Language lacks rich indexing; skip |

### 1.11 Validation / conventions (`src/core.mt`)

**Exists:** `check_X`, `check_Xy`, `check_finite`, `check_n_features` (rejects feature-count mismatch on refit-predict), `to_2d/to_1d/to_proba`, weight validation; `n_features_in_` on all estimators; `NotFittedError`.

| Gap | Rating | Notes |
|---|---|---|
| `feature_names_in_` tracking | 🟠 | The biggest *structural* gap. Everything is positional NDArray; names exist only as `get_feature_names_out()` output. Needed before string selectors, better reports, and honest persistence |
| Public `validate_*` facade for user code | 🟡 | `check_X`/`check_Xy` are already exported via OWNERS; naming parity (`check_array`) is cosmetic |

### 1.12 Misc

| Gap | Rating | Notes |
|---|---|---|
| `MultiOutputRegressor` | 🔴 | See 1.4 — the headline misc gap |
| `ClassifierChain` | ⚪ | Requires multilabel metrics first; skip |
| `TransformerChain` | ✅ | `make_transformer_pipeline` is this |
| `LabelEncoder`/`OrdinalEncoder` unseen-label handling on transform | 🟡 | Verify + document; sklearn raises; decide and match |
| `cross_val_predict` method/groups | 🔴 | See 1.1 |
| `TimeSeriesSplit` class | 🔴 | See 1.1 |
| `NearestNeighbors` | 🟠 | See 1.6 |
| `calibration_curve` | 🔴 | See 1.9 |

### Ratings summary

- 🔴 (8): `RidgeCV`, `LassoCV`/`ElasticNetCV`, `MultiOutputRegressor`, `cross_val_predict(method=, groups=)`, `permutation_test_score`, `TimeSeriesSplit` class, `calibration_curve`, `refit_time_`/`best_index_` hygiene
- 🟠 (8): `IsotonicRegression`, `Poisson/TweedieRegressor`, `NearestNeighbors`, scoring callables, `TargetEncoder` internal CV, `MiniBatchKMeans.partial_fit`, isotonic calibration method, pairwise metric surface
- 🟡 (13): `GroupShuffleSplit`/`StratifiedGroupKFold`, `HalvingRandomSearchCV`, multi-metric scoring, Hamming/hinge/Jaccard + deviance completions, LabelBinarizer, OHE `min_frequency`, KBins kmeans, RadiusNeighbors, LDA, ICA diagnostics, HDBSCAN predict, CT feature-name composition, unseen-label policy
- ⚪ (12, deliberate): SplineTransformer, ARD, MultiTask*, Lars, KD-trees, HistGB constraints, DictionaryLearning, SpectralClustering eigen options, ClassifierChain, label-ranking metrics, Pipeline slicing, sklearn-exact GroupKFold strategy

---

## Part 2 — Implementation Plan

**Universal checklist for every item** (the package's own culture, from `src/README.md` + limitations.md):

1. Write the code in its module with `///` doc comments.
2. If it introduces a new **fitted attribute**, declare it on `BaseEstimator`'s field block (`core.mt`) AND add guarded read/write to `get_state`/`set_state` — the 153-field hazard. Forgetting step 2 = silent persistence corruption.
3. Register in `persistence.mt` `default_registry()` (zero-arg factory) or the class cannot be saved.
4. Add to `OWNERS` in `tools/gen_facade.py` if public; regenerate `lib.mt` → `documentation/api.md` → `html/doc.html` (`gen_facade.py`, `gen_docs.py`, `gen_doc_html.py`).
5. Add tests: r²≈1.0 on an exact plane, 3-blob separability for classifiers, silhouette on separable blobs for clusterers, **bit-identical persistence round-trip**, plus one asserted mathematical invariant per estimator. Wire into `tools/run_tests.py`.
6. Update `documentation/algorithms.md` (every approximation) and `documentation/limitations.md` honestly.

### Phase 1 — Quick wins (each < ~200 lines, pure reuse)

| # | Item | Files | New fitted attrs / field-block? | Effort |
|---|---|---|---|---|
| 1.1 | `MultiOutputRegressor` (mirror `MultiOutputClassifier`) | `regression.mt`, `persistence.mt`, field block | `estimators_`, `n_outputs_` → field-block edits | ~120 lines |
| 1.2 | `RidgeCV` | `regression.mt` | `alpha_`, `cv_scores_` → field block | ~80 lines |
| 1.3 | `calibration_curve(y_true, y_prob, n_bins, strategy)` | `metrics.mt` | none (pure fn) | ~80 lines |
| 1.4 | `cross_val_predict(method=, groups=)` — `method="predict_proba"` returns (n,k) with class alignment via existing `proba_column`/`aligned_proba` | `model_selection.mt` | none | ~60 lines |
| 1.5 | `permutation_test_score(est, X, y, cv, n_permutations, scoring)` — H0 scores + p-value + effect size; reuses `cross_val_score` + `RandomState.shuffle` | `model_selection.mt` | none | ~90 lines |
| 1.6 | `TimeSeriesSplit`, `GroupShuffleSplit`, `StratifiedGroupKFold` classes with `.split(...)` compatible with `resolve_folds` duck-typing (verified protocol: `split(n)` / `split(y_list)` / `split(groups)`) | `model_selection.mt`, `utils.mt` | none | ~150 lines total |
| 1.7 | `refit_time_` + `best_index_` on all four search classes | `model_selection.mt` | `refit_time_`, `best_index_` → field block | ~60 lines |
| 1.8 | `hamming_loss`, `hinge_loss`, `jaccard_score`, `mean_gamma_deviance` | `metrics.mt` | none | ~120 lines |
| 1.9 | Surface `cosine_similarity`, `paired_distances` from `utils.pairwise_distances` | `metrics.mt` or new `neighbors.mt` | none | ~50 lines |
| 1.10 | `MiniBatchKMeans.partial_fit` | `cluster.mt` | none (uses existing centres) | ~60 lines |

Phase 1 total ≈ 870 lines + ~500 lines of tests. All are Phase-1 because they add **no new numerical algorithms** — they compose existing machinery (`lstsq_coef`, `stratified_kfold_indices`, `proba_column`, `contamination_threshold`-style percentile logic).

### Phase 2 — Modules worth adding (new numerics, honest approximations)

| # | Item | Algorithm & acceptable approximation | Files | Effort |
|---|---|---|---|---|
| 2.1 | `LassoCV` + `ElasticNetCV` | Fit the coordinate-descent path over a log-spaced alpha grid (warm-started via existing `coord_descent_fit`), k-fold CV per alpha — this is exactly sklearn's `path` + `greedy` strategy, exact, not approximate | `regression.mt` | ~180 lines |
| 2.2 | `IsotonicRegression` | PAVA with linear interpolation between block means — exact. Powers 2.3. Weighted variant via `sample_weight` | `regression.mt` | ~180 lines |
| 2.3 | `CalibratedClassifierCV(method="isotonic")` + cross-validated calibration curve helper | OOF predictions + PAVA per class (binary; OVR for multiclass, document as approximation) | `classification.mt`, `metrics.mt` | ~100 lines |
| 2.4 | `PoissonRegressor`, `GammaRegressor` (and shared `TweedieRegressor` with power p) | IRLS on log link: per iteration solve a weighted ridge normal equation (existing `lstsq_coef`), line-search on deviance. Exact MLE for Poisson/Gamma; for 1<p<2 Tweedie document that the deviance is computed but the unit-deviance weights are an approximation | `regression.mt` | ~260 lines |
| 2.5 | `NearestNeighbors` (new tiny module or `neighbors.mt`) | Brute force `pairwise_distances` + `kneighbors_rows`; `kneighbors_graph` comes free. Document O(n²) plainly (limitations.md already does) | new `src/neighbors.mt`, layer-3 | ~160 lines |
| 2.6 | `RadiusNeighborsClassifier/Regressor` | Same brute-force core with radius threshold; empty-neighbour fallback documented | `neighbors.mt` | ~140 lines |
| 2.7 | `HalvingRandomSearchCV` | Subset `RandomizedSearchCV` sampling into the halving loop of `HalvingGridSearchCV` | `model_selection.mt` | ~80 lines |
| 2.8 | `TargetEncoder` internal CV (`cv` param, default off for backwards compat) | Fit categories on `stratified_kfold_indices` folds when `cv>1`; smooth each fold's means against the global mean. Keep `cv=0` = current behaviour, documented leak | `preprocessing.mt` | ~100 lines |
| 2.9 | Scoring callables (`scoring=` accepts a function value) | `score_estimator` gains a callable branch; **must** be excluded from persistence and from `get_params` round-trip like `FunctionTransformer` (closures can't serialise — documented) | `model_selection.mt`, `persistence.mt` (refusal path) | ~60 lines |
| 2.10 | `OneHotEncoder min_frequency` + `LabelBinarizer` + unseen-label policy on `LabelEncoder.transform` (raise, matching sklearn) | `preprocessing.mt` | ~180 lines |
| 2.11 | `LatentDirichletAllocation` (optional — only if topic modelling is in scope) | Collapsed Gibbs with fixed sweeps; document: sampling-based posterior approximation, convergence checked on held-out perplexity plateau | `decomposition.mt` | ~300 lines |

Phase 2 total ≈ 1,400–1,700 lines + ~800 lines of tests. Every estimator gets the standard validation gauntlet (plane r²≈1.0, 3-blob, persistence round-trip, one exact invariant — e.g. isotonic: fitted values are monotone non-decreasing; Poisson: deviance decreases every IRLS iteration).

### Phase 3 — Structural / risky (needs toolchain or big plumbing)

| # | Item | What it needs | Interim mitigation |
|---|---|---|---|
| 3.1 | `feature_names_in_` tracking end-to-end | Names must flow through `check_X` → every estimator's fit → `get_state`/`set_state` (field block) → persistence format v2. Cross-cutting; touches all 128 estimators' validation paths. Do it as: names optional on `check_X`, stored only on transformers that consume them (ColumnTransformer, encoders, feature selectors) first | Until then: ColumnTransformer stays integer-indexed (honest); examples pass name lists explicitly |
| 3.2 | String selectors in `ColumnTransformer` (`"cat:*"`, slices, `make_column_selector`) | Depends on 3.1 | Phase 1 documentation: indices + `get_feature_names_out()` |
| 3.3 | Monotone constraints in tree arena (`monotonic_cst` on DecisionTree/GBM/HistGB) | `tree.mt` split search must clamp candidate thresholds per feature constraint; touches the shared CART arena used by ~15 estimators — highest regression risk in the codebase | `IsotonicRegression` post-hoc calibration gives monotone *predictions* without touching the arena |
| 3.4 | Multi-metric `cross_validate` + `GridSearchCV(scoring=list)` | Language has maps, so it's feasible — but search classes' `best_score_` semantics need re-design (sklearn warns here too). Medium risk, pure Spid3r | `compare_models` covers the common case |
| 3.5 | Native AOT vector kernels | The AOT backend panics compiling this package (limitations.md). Toolchain work outside bhalu: get the backend to compile `utils.mt`'s inner loops first (they're the hottest flat-list loops), then layer by layer | Keep benchmarks/results.md honest; guide users to linear-cost models; once one kernel (e.g. `matmul_ab`) lands natively, PCA/ridge fits drop ~40× |
| 3.6 | `n_jobs` | Spid3r VM has no concurrency | Documented exclusion; reconsider only after AOT |

**Rule applied throughout (Bias toward action / Pragmatic):** every Phase-1 and Phase-2 item ships with tests and regenerated docs in the same change; nothing lands behind a flag.

---

## TL;DR

**Parity verdict:** bhalu covers roughly **~90% of the daily scikit-learn tabular workflow** end to end — split, preprocess (scalers/encoders/imputers/power/quantile all present), CV, four searchers incl. halving and Bayesian, 100+ estimators, 40+ metrics, exact-or-sampled SHAP, SVG plots, safe persistence. The remaining 10% concentrates in three pockets: (1) **CV-tuned / specialised linear models** (RidgeCV/LassoCV/ElasticNetCV, Poisson/Tweedie, Isotonic), (2) **workflow plumbing** (MultiOutputRegressor, cross_val_predict method=, permutation_test_score, TimeSeriesSplit class, calibration_curve, scoring callables), (3) **identity/naming plumbing** (feature_names_in_, string selectors) which is gated on persistence-format work.

**Top 10 gaps, ranked:**
1. `RidgeCV` (🔴, 80 lines, highest user value per line)
2. `MultiOutputRegressor` (🔴, conspicuous asymmetry with the classifier)
3. `LassoCV`/`ElasticNetCV` (🔴)
4. `cross_val_predict(method=, groups=)` (🔴)
5. `calibration_curve` (🔴 — you can calibrate but not diagnose)
6. `TimeSeriesSplit`/`GroupShuffleSplit` splitter classes (🔴)
7. `permutation_test_score` (🔴)
8. `IsotonicRegression` (🟠 — unlocks isotonic calibration too)
9. `PoissonRegressor`/`TweedieRegressor` (🟠 — count data is core science)
10. `NearestNeighbors` general API (🟠 — foundation primitive)

**Phase plan:** Phase 1 ≈ 870 lines, 10 items, zero new numerics (all pure composition) — ~1 week. Phase 2 ≈ 1,500 lines, 10–11 items with honest, validated approximations (IRLS GLMs, PAVA, brute-force neighbors, Gibbs LDA optional). Phase 3 = structural: feature-name tracking first (everything else gated on it), tree monotone constraints last (highest risk), AOT kernels are toolchain work outside the package. Deliberate skips (sparse, n_jobs, ARD, Lars, DictionaryLearning, SplineTransformer, HistGB constraints) stay skipped and stay documented.
