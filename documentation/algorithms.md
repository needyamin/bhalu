# Algorithm notes

What each estimator actually does, which formulation it solves, and where it
deviates from the textbook version. Anything marked **approximation** is a
deliberate trade-off; anything marked **exact** is solved to convergence.

- [Preprocessing](#preprocessing)
- [Regression](#regression)
- [Classification](#classification)
- [Clustering](#clustering)
- [Ensembles](#ensembles)
- [Decomposition](#decomposition)
- [Feature engineering](#feature-engineering)
- [Model selection](#model-selection)
- [Metrics](#metrics)
- [Anomaly detection](#anomaly-detection)
- [Explainability](#explainability)
- [Neural](#neural)

## Preprocessing

| Estimator | Method | Notes |
|---|---|---|
| `StandardScaler` | `(x − mean) / std` | `with_mean` / `with_std` toggle either half; `std = 0` becomes `1` |
| `MinMaxScaler` | affine map onto `[min, max]` | a constant column maps to the low end, not to `0/0` |
| `RobustScaler` | `(x − median) / IQR` | quantiles at 25 / 75, interpolated |
| `MaxAbsScaler` | `x / max(|x|)` | never shifts the origin, so it is safe for sparse-style data |
| `Normalizer` | per-**row** `l1` / `l2` / `max` | rows, not columns — the usual mix-up |
| `QuantileTransformer` | empirical CDF, then uniform or normal | rank-based, so it is monotone and outlier-proof; ties get the average rank |
| `PowerTransformer` | Yeo-Johnson (Box-Cox when all values are positive) | λ per feature by maximum likelihood, grid search over λ refined by golden section |
| `LabelEncoder` | sorted unique values → `0..k−1` | the mapping is stored in `classes_` |
| `OneHotEncoder` | one column per category | `handle_unknown="ignore"` produces an all-zero row |
| `OrdinalEncoder` | one column, category codes | respects an explicit `categories` order when given |
| `TargetEncoder` | category mean of the target, shrunk toward the global mean | **leakage-prone by construction**: fit it inside a CV fold, never on the test set |
| `BinaryEncoder` | base-2 digits of the category code | `ceil(log2(k))` columns |
| `FrequencyEncoder` | relative frequency in the training data | unseen categories map to 0 |
| `SimpleImputer` | mean / median / most frequent / constant | per column; `add_indicator` appends the missing mask |
| `MissingIndicator` | 0/1 mask of the missing cells | |
| `KNNImputer` | mean of the `k` nearest **complete** neighbours | neighbours are found on the columns that are present for both rows |
| `IterativeImputer` | round-robin ridge regression over the incomplete columns | stops on max change < `tol`, or `max_iter`; **approximation** — it converges to a local fixed point, not a joint MLE |
| `PolynomialFeatures` | all monomials up to `degree` | `interaction_only` drops pure powers; `include_bias` adds the constant |
| `Binarizer` | `x > threshold` | |
| `KBinsDiscretizer` | quantile or uniform bin edges, ordinal or one-hot output | |
| `FunctionTransformer` | wraps any `fn(X) -> X` | not serialisable (see [limitations](limitations.md)) |
| `OutlierClipper` | per-column winsorisation at `[lower, 1−upper]` quantiles | |

## Regression

| Estimator | Method | Notes |
|---|---|---|
| `LinearRegression` | normal equations + `ll.solve` | falls back to `ll.lstsq` when the Gram matrix is numerically singular; **exact** |
| `PolynomialRegression` | expand to `degree`, then OLS | a thin wrapper, not a separate solver |
| `Ridge` | `(XᵀX + αI)⁻¹Xᵀy` | **exact**; `alpha` can be 0, which degenerates to OLS |
| `RidgeCV` | k-fold CV over the `alphas` grid (default 10 log-spaced values, 1e-3 … 1e3), then one exact ridge refit at the winner | the chosen alpha is in `alpha_`, per-alpha mean negated MSE in `cv_scores_`. Difference from sklearn, which defaults to the efficient leave-one-out route: same fitted coefficients for the chosen alpha, but selection is k-fold (`cv` parameter, fixed seed) |
| `MultiOutputRegressor` | one independent clone of the base regressor per target column | `score` averages per-column R²; bit-identical persistence (the clones ride inside `estimators_`) |
| `LassoCV` | coordinate-descent path over 10 log-spaced alphas (`alpha_max·1e-3 … alpha_max`), k-fold CV per alpha, refit at the winner | no warm starts (each alpha re-solved); `alpha_` + `cv_scores_` fitted |
| `ElasticNetCV` | the same CV path at a fixed `l1_ratio` | sklearn also searches ratios — this class does not (documented) |
| `IsotonicRegression` | PAVA (pool adjacent violators), weighted, then linear interpolation between block means | **exact** L2 isotonic solution; `increasing` / `out_of_bounds="clip"\|"nan"` / `y_min` / `y_max` |
| `PoissonRegressor` | IRLS on the log link, L2 on slopes, deviance line search | full MLE for this family; `score` is **D²**, matching sklearn (other regressors score R²) |
| `GammaRegressor` | IRLS on the log link, Gamma deviance | full MLE; responses must be strictly positive |
| `TweedieRegressor` | IRLS with variance power `p ∈ (0, 2)`; 1<p<2 = compound Poisson-Gamma | exact for the Tweedie deviance; `power=1`/`2` coincide with Poisson/Gamma |
| `Lasso` | coordinate descent, soft-threshold | `n_iter_` reports the passes taken |
| `ElasticNet` | coordinate descent with the `l1_ratio` mix | |
| `BayesianRidge` | MacKay evidence approximation, α and λ re-estimated each pass | returns `alpha_` / `lambda_` |
| `SGDRegressor` | stochastic gradient descent, optional momentum and averaging | `learning_rate` schedule is constant / optimal / invscaling |
| `HuberRegressor` | IRLS on the Huber loss | `epsilon` sets the linear/quadratic elbow |
| `RANSACRegressor` | random minimal subsets, keep the model with most inliers | `inlier_threshold` in target units; **approximation** — no guarantee of the global optimum |
| `TheilSenRegressor` | repeated-median slope per feature | tolerates up to ~29 % gross outliers; **approximation** when subsampled |
| `QuantileRegressor` | IRLS on the pinball loss | `quantile` in (0, 1) |
| `DecisionTreeRegressor` | CART, squared error | `criterion` also accepts `absolute_error` and `friedman_mse`; `monotonic_cst` (list of -1/0/+1 per feature) enforces monotone predictions — see the note below |
| `StepwiseRegressor` | forward selection (optional backward elimination) by AIC `n·ln(SSE/n)+2(k+1)` or BIC `+ln(n)·(k+1)` | greedy — not the globally best subset; `selected_features_` holds the chosen columns, `coef_` is aligned to them |
| `RandomForestRegressor` | bagged CART with per-node feature subsampling | |
| `ExtraTreesRegressor` | random feature **and** random threshold per node | lower variance, slightly higher bias |
| `GradientBoostingRegressor` | Friedman GBM, squared-error gradients | `learning_rate`, `subsample`, `max_depth` |
| `AdaBoostRegressor` | AdaBoost.R2, sample weights from relative error | |
| `HistGradientBoostingRegressor` | the same GBM with binned candidate splits (`max_bins`) | **approximation** — splits only on bin boundaries, which is what makes it fast |
| `KNeighborsRegressor` | mean of the `k` nearest targets | `weights="distance"` uses `1/d`; the `predict` cost is `O(n_train · n_test · d)` |
| `SVR` | ε-insensitive dual, solved by SMO | kernel: linear / poly / rbf / sigmoid |
| `GaussianProcessRegressor` | exact posterior mean via Cholesky, RBF kernel | `predict_std` gives the posterior standard deviation; cost is `O(n³)` in training rows |

## Classification

| Estimator | Method | Notes |
|---|---|---|
| `LogisticRegression` | binary: L2-regularised log loss by gradient descent with Armijo backtracking; multiclass: multinomial softmax | convex, so the result is the global optimum up to tolerance; `C` is the inverse penalty |
| `RidgeClassifier` | least squares on the one-hot target | very fast, no probabilities |
| `Perceptron` | Rosenblatt updates | no margin, no probabilities |
| `SGDClassifier` | SGD on hinge / log / modified-huber loss, one-vs-rest for multiclass | |
| `PassiveAggressiveClassifier` | PA-II update | online, aggressive on mistakes |
| `DecisionTreeClassifier` | CART with `gini` or `entropy` | |
| `RandomForestClassifier` | bagged CART, `class_weight` supported | |
| `ExtraTreesClassifier` | random feature and threshold per node | |
| `GradientBoostingClassifier` | multinomial deviance | |
| `AdaBoostClassifier` | SAMME with depth-1 stumps | |
| `HistGradientBoostingClassifier` | binned GBM | **approximation**, as above |
| `KNeighborsClassifier` | majority (or distance-weighted) vote | `metric` euclidean / manhattan / chebyshev |
| `SVC` | C-SVC dual, SMO, one-vs-rest for multiclass | `probability=true` runs Platt scaling on the decision values |
| `LinearSVC` | hinge + L2, Pegasos | |
| `KernelSVM` | same solver as `SVC`, RBF default, explicit name | |
| `GaussianNB` | Gaussian class conditionals, shared nothing | |
| `MultinomialNB` | count features, Laplace smoothing | |
| `BernoulliNB` | binary features, presence/absence | |
| `ComplementNB` | complement counts, good on imbalanced text | |
| `CategoricalNB` | integer-coded categorical features | |
| `LinearDiscriminantAnalysis` | shared covariance → linear boundary | |
| `QuadraticDiscriminantAnalysis` | per-class covariance → quadratic boundary | covariance is regularised so a single-sample class does not blow up |
| `GaussianProcessClassifier` | Laplace approximation of the logistic likelihood | one-vs-rest for multiclass |
| `MultiOutputClassifier` | one independent model per output column | |
| `OneVsRestClassifier` | one binary model per class | |
| `CalibratedClassifierCV` | Platt scaling on out-of-fold predictions | **approximation** — calibration quality depends on the number of folds |

## Clustering

| Estimator | Method | Notes |
|---|---|---|
| `KMeans` | Lloyd's algorithm, k-means++ seeding, `n_init` restarts | keeps the lowest-inertia run; `n_iter_` and `converged_` reported |
| `MiniBatchKMeans` | small batches with a streaming centre update | **approximation** — slightly worse inertia than full Lloyd |
| `KMedoids` | PAM: medoids are real samples | robust to outliers, works with any distance |
| `DBSCAN` | fixed radius `eps`, `min_samples` | noise is label `-1` |
| `HDBSCAN` | mutual-reachability single linkage + minimum-cluster-size cut | noise is label `-1`; **approximation** — the tree is built from a core-distance-pruned MST |
| `OPTICS` | reachability ordering, then an ε cut | exposes `reachability_` and `ordering_` |
| `AgglomerativeClustering` | bottom-up merge, cut at `n_clusters` | `linkage` ward / average / complete / single |
| `HierarchicalClustering` | full dendrogram | exposes the linkage matrix; can be cut at a height or a count |
| `SpectralClustering` | Ng-Jordan-Weiss: RBF affinity → normalised Laplacian → leading eigenvectors → k-means | |
| `MeanShift` | flat-kernel mode seeking, merges modes closer than `bandwidth / 2` | bandwidth can be estimated from the data |
| `AffinityPropagation` | message passing between samples | exemplars chosen automatically, so `n_clusters` is not an input |
| `BIRCH` | clustering-feature tree, then weighted k-means on the CF centroids | flat tree (no branching factor) — exact for data that fits in one leaf, **approximation** otherwise |
| `GaussianMixture` | full-covariance EM | `bic()` / `aic()` for model choice; `predict_proba` gives responsibilities |
| `FuzzyCMeans` | fuzzy c-means with fuzzifier `m` | `membership_` is the final partition matrix |
| `BisectingKMeans` | divisive: repeatedly two-means the cluster with the largest squared error | |

## Ensembles

| Estimator | Method |
|---|---|
| `BaggingClassifier` / `BaggingRegressor` | bootstrap resampling, optional feature subsampling |
| `VotingClassifier` | hard or soft vote over a fixed list of models; soft voting requires `predict_proba` |
| `VotingRegressor` | weighted mean of the members' predictions |
| `StackingClassifier` / `StackingRegressor` | K-fold out-of-fold predictions become the meta features; the base learners are then refitted on all data for prediction |
| `BlendingClassifier` / `BlendingRegressor` | hold-out variant of stacking: base learners see `1 − holdout`, the meta learner sees only the held-out predictions |
| `RandomSubspaceClassifier` / `RandomSubspaceRegressor` | every learner sees a random subset of features and all samples |

The stacking split is the important detail: the meta learner must never see a
prediction the base learner made on its own training row. `StackingClassifier`
enforces that with out-of-fold predictions; `BlendingClassifier` enforces it with
a hard hold-out.

## Decomposition

| Estimator | Method | Notes |
|---|---|---|
| `PCA` | SVD of the centred matrix | `whiten` divides by the component standard deviation |
| `IncrementalPCA` | running state `(n_seen, mean, diag(s)·Vᵀ)`, batch updates | memory is `O(k·d)` plus one batch — the full matrix is never held |
| `KernelPCA` | eigen-decomposition of the centred kernel Gram matrix | kernels: rbf / poly / linear / sigmoid |
| `SparsePCA` | elastic-net (Zou–Hastie–Tibshirani) formulation | **approximation** — not the semi-definite programme, and documented as such |
| `TruncatedSVD` | SVD without centring | for LSA / sparse-style non-centred data |
| `FastICA` | symmetric fixed point with a `tanh` contrast | |
| `FactorAnalysis` | EM for `x = Wz + μ + ε`, diagonal noise | |
| `NMF` | multiplicative updates on the Frobenius loss | `components_` is the `(k, d)` factor `H` |
| `RandomProjection` | Johnson–Lindenstrauss, Gaussian or sparse | **approximation** — distances are preserved only in expectation |
| `FeatureAgglomeration` | merge similar features and pool them | keeps interpretable groups while shrinking the space |

## Preprocessing notes

`TargetEncoder(smoothing, cv)` — with `cv > 1`, `fit_transform` encodes every
row from the categories seen OUTSIDE its k-fold, so training features carry no
information about the row's own target; `transform` on new data always uses the
full-data encodings from `fit`. With `cv = 0` (the default) `fit_transform` is
the plain full-data encoding, which **leaks** unless the encoder sits inside a
Pipeline — that leak is documented, not hidden.

`OneHotEncoder(min_frequency, max_categories)` groups rare categories into ONE
appended "infrequent" column per feature (`infrequent_categories_` lists the
grouped values; feature names end in `_infrequent`). `min_frequency` below 1 is
a fraction of the sample count; `max_categories` keeps the most frequent
`max_categories - 1` values plus the infrequent column. `drop_first` drops the
first kept category.

`LabelBinarizer` emits a SINGLE column for exactly two classes (sklearn's
convention) and one-hot columns otherwise; `inverse_transform` maps back.
`LabelEncoder.transform` now **throws** on unseen labels instead of silently
emitting -1.

## Feature engineering

**Scorers** (`f_regression`, `f_classif`, `chi2`, `mutual_info_regression`,
`mutual_info_classif`) produce one score and one p-value per feature.
`SelectKBest`, `SelectPercentile`, `VarianceThreshold` and `SelectFromModel`
consume them; `RFE` and `RFECV` eliminate recursively; `SequentialFeatureSelector`
does greedy forward or backward search with a cross-validated score.

`FeatureCrosses` combines categorical columns into a single code.
`InteractionFeatures` produces all pairwise products.
`FeatureExtractor` selects columns by index.
`CategoricalTransformer` passes numeric columns through and encodes the listed
categorical ones, which makes it safe as a pipeline step.

## Pipelines

**Feature names.** Arrays stay positional; names are metadata. `ColumnTransformer.fit(X, y, feature_names)` records `feature_names_in_` and resolves selectors that are **strings** (exact name matches) as well as integers, including mixed lists like `list("age", 3)`. A landlord `DataFrame` supplies the names itself — pass one and `feature_names` may be omitted. Without either, the columns are `f0 … f(d-1)` and selectors must be integers. `get_feature_names_out()` prefixes each output with its step name; a sub-transformer that keeps its width names its columns after the ones it was given, so a `StandardScaler` on `list("age", "income")` yields `scale__age`, `scale__income`, and a `OneHotEncoder` on `list("city")` yields `enc__city_<value>`. The passthrough remainder uses the original names. `Pipeline.get_feature_names_out()` delegates to its last transformer step, and reports the frame's own names when it has no transformer step at all. Names and resolved indices ride in `get_state`, so a saved router reloads identical. Slices, globs and callable selectors are **not** supported — exact names only, which is the honest subset of sklearn's selector language.

**Monotone constraints** (regressor trees). `monotonic_cst = list(+1, -1, 0, …)`
per feature. Two mechanisms, both in the CART arena: (1) a split on a
constrained feature is rejected when the child means are ordered the wrong way;
(2) each node clips its value into bounds inherited from constrained ancestors,
and constrained children tighten those bounds (`left.hi = v`, `right.lo = v` for
+1, mirrored for −1). Leaves are clipped the same way, so every low-side leaf is
≤ every high-side leaf. The cost is fit quality — monotone predictions cannot
chase noise that bends the wrong way. Only `DecisionTreeRegressor` implements
it; the ensembles build their own arenas on residuals and are not constrained
(see limitations).

## Model selection

**Splitters** — `KFold`, `StratifiedKFold`, `RepeatedKFold`, `LeaveOneOut`,
`LeavePOut`, `GroupKFold`, `TimeSeriesSplit`, `GroupShuffleSplit`,
`StratifiedGroupKFold`. Each returns a list of
`map("train_index", …, "test_index", …)` index pairs. `LeavePOut` is
combinatorial and will refuse an implausible combination rather than exhaust
memory. `TimeSeriesSplit` builds expanding windows that train strictly on the
past. `StratifiedGroupKFold` is a **greedy** assignment — largest group first,
to the bucket whose size and class mix it balances best — not sklearn's exact
solver; fold sizes can differ by a group or two, and every fold is guaranteed
non-empty. It consumes `stratified_group_rows(y, groups)` rows.

**Cross-validation** — `cross_val_score` returns the list of fold scores;
`cross_validate` returns a map with `test_score`, `mean`, `std`, `fit_time`,
`score_time`. Pass `scoring` as a **list** and one fit per fold scores every
metric: the top-level fields describe the first metric and `per_metric` carries
`<name>_scores` / `<name>_mean` / `<name>_std` for each (callables are named
`callable_1`, …). Search classes stay single-metric — they maximise one number
by definition; `cross_val_score` refuses a list with a pointer to
`cross_validate`; `cross_val_predict` returns the stacked out-of-fold predictions;
`method = "predict_proba"` additionally aligns every fold's probability
columns to the sorted unique labels of `y` (folds that never saw a class emit
0.0 in that column — the same convention as sklearn).
`permutation_test_score` refits `n_permutations` times on label-shuffled
copies and reports `score`, `pvalue = (1 + hits) / (1 + n_permutations)`, and
the null distribution.
`learning_curve` sweeps the training-set size and reports mean and standard
deviation of the train and test score. All four search objects expose
`best_index_` (position of the winner in their result table) and
`refit_time_` (final-refit milliseconds).

**Search** — `GridSearchCV` is exhaustive; `RandomizedSearchCV` samples from
distributions; `HalvingGridSearchCV` runs successive halving (many candidates on
a small budget, then a growing budget for the survivors);
`BayesianSearchCV` runs a small random design followed by
expected-improvement proposals scored by a Gaussian-process surrogate.
`nested_cross_validate` wraps a search object in an outer loop so the reported
score is not contaminated by the inner model selection.
`HalvingRandomSearchCV` samples `n_candidates` combinations up front, then runs
the same successive-halving loop as `HalvingGridSearchCV`.

`scoring` accepts a metric name (`"r2"`, `"accuracy"`, `"f1"`, `"roc_auc"`,
`"neg_mean_squared_error"`, …) or a callable `fn(y_true, y_pred)` — a function
value is called with the fold's true and predicted values and its return is
used as the score (negate errors yourself to keep "higher is better"). A
callable cannot be persisted; `save_model` refuses it, exactly as it refuses a
`FunctionTransformer` closure.

## Metrics

**Phase-1 additions.** `calibration_curve` bins predicted probabilities
(`strategy` = `"uniform"` or `"quantile"`) and reports the observed positive
rate per bin — the reliability data behind a calibration plot. `hinge_loss`
is **binary only** (labels map to −1/+1; multiclass hinge is not provided).
`jaccard_score` supports binary / micro / macro / weighted averaging.
`mean_gamma_deviance` requires strictly positive values on both sides.
`cosine_similarity` returns the full cross matrix; `paired_distances` compares
corresponding rows (euclidean / manhattan / cosine / chebyshev).

**Classification** — `accuracy_score`, `balanced_accuracy_score`,
`precision_score`, `recall_score`, `f1_score`, `fbeta_score`,
`sensitivity_score`, `specificity_score`, `matthews_corrcoef`,
`cohen_kappa_score`, `confusion_matrix`, `classification_report`,
`log_loss`, `brier_score_loss`, `roc_auc_score`, `roc_curve`,
`precision_recall_curve`, `average_precision_score`, `top_k_accuracy_score`,
`hinge_loss`, `jaccard_score`.

All of the per-class scores take `average` ∈ `{binary, micro, macro, weighted,
None}`. `matthews_corrcoef` uses Gorodkin's R_k generalisation for more than two
classes, so it agrees with Cohen's kappa on the same predictions.

**Regression** — `mean_squared_error`, `root_mean_squared_error`,
`mean_absolute_error`, `median_absolute_error`, `mean_absolute_percentage_error`,
`r2_score`, `explained_variance_score`, `max_error`, `mean_squared_log_error`,
`d2_absolute_error_score`, `tweedie_deviance`.

**Clustering** — `silhouette_score`, `silhouette_samples`,
`davies_bouldin_score`, `calinski_harabasz_score`, `adjusted_rand_score`,
`rand_score`, `normalized_mutual_info_score`, `adjusted_mutual_info_score`,
`homogeneity_score`, `completeness_score`, `v_measure_score`,
`fowlkes_mallows_score`, `contingency_matrix`.

## Forecasting

`ExponentialSmoothing(trend, seasonal, seasonal_periods)` — additive simple /
Holt / Holt-Winters smoothing. `alpha`/`beta`/`gamma` are fitted by
**coordinate grid search** (each 0.05…0.95 step 0.05, others held, two sweeps)
— not continuous optimisation. Unused components stay 0.0. Fitted state:
`level_`, `trend_`, `seasonal_` (factors rotated so index j belongs to forecast
step j), `fitted_`, `resid_`. `forecast(h)` continues the recursion.

`ARIMA(p, d, q)` — **Hannan-Rissanen** two-stage conditional least squares: a
long AR bootstraps residuals, then the differenced series is regressed on its
first `p` lags and `q` lagged residuals plus a constant. With `q = 0` this is
exact conditional LS for the AR part; with `q > 0` it approximates the exact
MLE statsmodels uses. `forecast(h)` recurses on the differenced scale with
zero future residuals and integrates back level by level. `select_order(y,
max_p, max_d, max_q)` grid-searches (p, d, q) by AIC. Residual diagnostics:
`ll.ljung_box(model.resid_)` from landlord.

**MLPClassifier / MLPRegressor** — sklearn-style wrappers over landlord's `nn`
layer stack (the training loop lives in bhalu): hidden `Dense` layers with
ReLU/Tanh/Sigmoid, raw-logit output heads, mini-batch Adam with early stopping
on loss stagnation (`tol`, `patience`), binary = sigmoid + BCE-logits,
multiclass = fused softmax cross-entropy, regressor = MSE. `sample_weight` is
accepted and ignored.

## Neighbors

`NearestNeighbors` is brute force over the training matrix through
`utils.pairwise_distances` — the same O(n_query·n_train·d) cost class as the
k-NN estimators, and the same documented envelope. `kneighbors()` returns
`distances` and `indices` (both `(n_query, k)`, sorted); querying with no `X`
searches the training set and skips self-matches. `kneighbors_graph(mode)` is a
dense (n_query, n_train) adjacency — connectivity ones or raw distances.

`RadiusNeighborsClassifier` votes among the training rows within `radius`
(`weights="uniform"` or `"distance"`); a row with no neighbour gets
`outlier_label` or throws when that is null (sklearn's rule).
`RadiusNeighborsRegressor` predicts the local (weighted) mean and throws on an
empty neighbourhood.

## Anomaly detection

Every detector follows the same convention: `decision_function` returns a score
where **larger means more normal**, and `predict` maps the sign to `+1` / `−1`.
The threshold is the `1 − contamination` quantile of the training scores, so the
flag rate on the training set matches `contamination` by construction.

| Detector | Method | Notes |
|---|---|---|
| `IsolationForest` | random split trees; anomalies are isolated by fewer splits | score from the average path length |
| `LocalOutlierFactor` | ratio of a point's local density to its neighbours' | `novelty=false` scores the training set itself; `novelty=true` scores new data |
| `OneClassSVM` | RBF one-class dual, solved by SMO | the dual is `min ½αᵀKα` s.t. `0 ≤ α ≤ 1/(νn)`, `Σα = 1`; the gradient `G = Kα` is maintained incrementally so each SMO step is `O(n)` |
| `EllipticEnvelope` | FAST-MCD concentration step → robust mean and covariance | falls back to the classical estimate when the robust one is singular |
| `HBOS` | sum of per-feature negative log-densities from histograms | assumes feature independence — that is the model, not a bug |
| `COPOD` | empirical copula tail probabilities, aggregated over the left tail, the right tail and their average | |
| `ECOD` | empirical CDF, skewness-aware tail choice, `max(left, right)` | |
| `MahalanobisDetector` | Mahalanobis distance from the (robust or classical) mean | `robust=true` uses the MCD estimate |
| `KNNOutlierDetector` | distance to the `k`-th nearest neighbour | the simplest inductive density score |

## Explainability

| Function | Method | Cost | Caveat |
|---|---|---|---|
| `feature_importance` | tree impurity decrease, or `|coef|` | free | impurity importance is biased toward high-cardinality features |
| `permutation_importance` | shuffle one column, measure the score drop, repeat `n_repeats` | `n_repeats · d` full predictions | correlated features share credit and can both look unimportant |
| `shap_values` | exact `2^d` coalition enumeration when `d ≤ max_features`, otherwise permutation sampling | exact: `2^d`; sampled: `n_samples · d` | the sampled regime is an unbiased estimate, not the exact value |
| `lime_explain` | local weighted ridge on perturbed samples | `n_samples` predictions | the result depends on the perturbation distribution and `kernel_width` |
| `partial_dependence` | average prediction while sweeping one feature (optionally with ICE curves) | `grid_size · n` predictions | assumes the swept feature is not strongly correlated with the others |
| `partial_dependence_2d` | the same over a 2-D grid | `grid² · n` | |
| `decision_boundary_2d` | label a grid with the fitted classifier | `grid²` | |
| `feature_contribution` | `coef · (x − mean)` for linear models | free | returns `null` when the model has no usable `coef_` (trees store a placeholder) |
| `explain_prediction` | combines the above into one report | | |
| `compare_local_methods` | SHAP, LIME and contribution side by side | | |

For SHAP the additive property is enforced and tested:
`base_value + Σ φ = prediction`, exactly, in both regimes.

## Neural

`neural.mt` is a character-level, decoder-only transformer — a "GPT" — written
without autograd. Everything that is a primitive (`Dense`, `LayerNorm`, `ReLU`,
`Adam`, gradient clipping, cross-entropy-with-gradient) comes from `landlord.nn`;
everything that is attention is derived here, forward and backward.

**Architecture** (pre-norm, GPT-2 style, weights tied):

```
ids → token_emb + pos_emb
    → [ x = x + Attn(LN1(x));  x = x + MLP(LN2(x)) ] × n_layers
    → LN_f → logits = x · token_embᵀ
```

| Piece | Formulation |
|---|---|
| attention | per head `Q, K, V = x W`, `S = QKᵀ/√d_head + mask`, `P = softmax(S)`, head out `= P V`, heads concatenated and mixed by `W_o` |
| mask | **additive**: a large negative constant above the diagonal, so `softmax` gives masked positions exactly `0` weight — and `P = 0` makes their gradient zero without a second mask in the backward pass |
| MLP | `ReLU(h W₁) W₂` |
| output | `logits = x W_embᵀ` — the embedding matrix is reused as the unembedding (weight tying), so there is no separate output matrix |
| initialisation | Gaussian, `σ = 0.02`, per-parameter seed |
| loss | mean cross-entropy over positions; `landlord` returns the loss and its gradient together |

**Backward pass of attention**, per head (the part that has to be right):

```
dP = dA Vᵀ
dV = Pᵀ dA
dS = P ⊙ (dP − rowsum(dP ⊙ P))      softmax Jacobian, row-wise
dQ = dS K / √d_head
dK = dSᵀ Q / √d_head
```

`tests/test_neural.mt` checks all 960 gradients of a `d_model=8, heads=2,
layers=1, max_len=6` model against central finite differences (`max err < 1e-6`).
That is the only honest way to trust hand-written backprop: the loss falls either
way, but only a gradient check proves the direction is right.

**Training** is plain minibatch-of-one: `fit(text)` samples a random window of
`max_len + 1` characters, computes the loss and its gradient, clips the global
gradient norm (`clip`, 0 disables), and applies one Adam step
(`β₁ = 0.9, β₂ = 0.999, ε = 1e-8`). `loss_history` records every step.

**Inference**: `score(text)` returns the mean per-character log-likelihood over
non-overlapping windows, `perplexity = exp(−score)`, and `generate` samples with
temperature scaling and optional top-k renormalisation. Context is truncated to
the last `max_len` characters, and there is no KV cache — see
[limitations](limitations.md#the-transformer-is-toy-scale) for what that costs.
