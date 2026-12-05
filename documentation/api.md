# SPID3R ML — API reference

Generated from the sources by `tools/gen_docs.py`. Do not edit by hand.

- `ml` version 0.3.1
- 178 classes (estimators, transformers, splitters, search objects, bases)
- 400 module-level functions, 346 of them re-exported by `ml/lib`

Every class and function lives in one of the modules below. Import the
module to reach the functions, and import the class by name to construct
it:

```spid3r
import "bhalu/lib" as ml;
import { Ridge, RandomForestRegressor } from "bhalu/regression";
import { StandardScaler } from "bhalu/preprocessing";

let sc = StandardScaler();
let model = Ridge(0.5);
```

`ml/lib` re-exports every public function in the table of contents below.
Classes are not re-exported; take them from their own module so the type
checker can resolve the name in return annotations.

## Contents

- [Utilities](#utilities) — random state, array helpers, distances, kernels, sampling, CV indices (2 classes, 73 functions)
- [Core](#core) — validation and the estimator hierarchy (6 classes, 32 functions)
- [Preprocessing](#preprocessing) — scalers, encoders, imputers, feature construction (24 classes, 4 functions)
- [Regression](#regression) — continuous-target estimators (30 classes, 6 functions)
- [Classification](#classification) — discrete-target estimators (27 classes, 4 functions)
- [Clustering](#clustering) — unsupervised partitioning (15 classes, 24 functions)
- [Neighbors](#neighbors) — nearest-neighbour queries and radius estimators (3 classes, 0 functions)
- [Forecasting](#forecasting) — exponential smoothing and ARIMA time-series models (2 classes, 1 functions)
- [Ensemble](#ensemble) — voting, bagging, stacking, boosting (10 classes, 11 functions)
- [Decomposition](#decomposition) — linear and manifold dimensionality reduction (10 classes, 9 functions)
- [Feature engineering](#feature-engineering) — scoring, selection, importance (11 classes, 15 functions)
- [Model selection](#model-selection) — splitters, cross-validation, search (14 classes, 33 functions)
- [Metrics](#metrics) — classification, regression and clustering scores (0 classes, 78 functions)
- [Anomaly detection](#anomaly-detection) — outlier and novelty detectors (10 classes, 15 functions)
- [Pipelines](#pipelines) — composition, caching, column routing (5 classes, 15 functions)
- [Explainability](#explainability) — importance, SHAP, LIME, partial dependence (0 classes, 15 functions)
- [Persistence](#persistence) — versioned text model format (0 classes, 15 functions)
- [Neural](#neural) — a character-level transformer trained from scratch (4 classes, 0 functions)
- [Plotting](#plotting) — SVG figures, a layer grammar and an HTML report (5 classes, 50 functions)

## Utilities

`ml/utils` — random state, array helpers, distances, kernels, sampling, CV indices.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `RandomState` | — | `seed` |
| `Progress` | — | `label, total, verbose=0` |

#### `RandomState`

```spid3r
RandomState(seed)
```

Methods beyond the estimator protocol:

- `next_int31()`
- `next_float()`
- `uniform(lo, hi)`
- `randint(n)`
- `normal()`
- `normal_dist(mu, sigma)`
- `permutation(n)`
- `shuffle(xs)`
- `sample_indices(n, k)`
- `choice_indices(n, k, replace=true)`
- `binomial(n, p)`

#### `Progress`

Progress reporter. `verbose > 0` prints one line per completed stage.

```spid3r
Progress(label: string, total: int, verbose: int = 0)
```

Methods beyond the estimator protocol:

- `tick(msg)`
- `done()`

### Functions

```spid3r
ml.copy_map(m: map) -> map
```

Copy a map one entry at a time (maps are reference types).

```spid3r
ml.join_keys(m: map) -> string
```

Sorted, comma separated key list — used in error messages.

```spid3r
ml.fmt_float(v: float, nd: int) -> string
```

Fixed-decimal rendering of a float: `fmt_float(0.5, 3)` -> `"0.500"`. Built with integer arithmetic on purpose — `string(x)` prints the full binary expansion (`0.9888999999999991`), which destroys column alignment in tables and reports.

```spid3r
ml.pad_left(s: string, w: int) -> string
```

Right-align `s` in a field of `w` characters (numbers in a table column).

```spid3r
ml.pad_right(s: string, w: int) -> string
```

Left-align `s` in a field of `w` characters (labels in a table column).

```spid3r
ml.sort_strings(xs: list) -> list
```

Insertion sort on a list of strings (stable, tiny inputs only).

```spid3r
ml.sort_floats(xs: list) -> list
```

Merge sort for a list of floats (ascending). Stable, O(n log n).

```spid3r
ml.argsort_floats(xs: list, descending: bool = false) -> list
```

Stable merge sort of an index list ordered by a parallel key list.

```spid3r
ml.copy_list_plain(xs: list) -> list
```

Copy a plain list of scalars.

```spid3r
ml.is_finite(v) -> bool
```

True when `v` is a finite float (not NaN, not +-inf).

```spid3r
ml.safe_div(a: float, b: float, fallback: float = 0.0) -> float
```

Guarded division: returns `fallback` instead of raising on /0.

```spid3r
ml.pow_scalar(base: float, e: float) -> float
```

Scalar exponentiation. landlord's `power` is a ufunc and always returns a 0-d NDArray, so scalar code needs its own implementation.

```spid3r
ml.tanh_scalar(x: float) -> float
```

Hyperbolic tangent without a native builtin.

```spid3r
ml.log1p_stable(x: float) -> float
```

log(1 + x) accurate for small x.

```spid3r
ml.exp_clip(x: float) -> float
```

exp(x) clipped so it cannot overflow to +inf.

```spid3r
ml.random_state(seed) -> RandomState
```

Convenience constructor.

```spid3r
ml.is_matrix(x) -> bool
```

True when `x` is a 2-D NDArray.

```spid3r
ml.is_vector(x) -> bool
```

True when `x` is a 1-D NDArray.

```spid3r
ml.clone_array(a)
```

Deep copy of an NDArray.

```spid3r
ml.row_list(a, i: int, d: int) -> list
```

Row `i` of a 2-D array as a plain float list.

*Module helper — call it through the module alias (`ml.utils`), it is not re-exported by `ml/lib`.*

```spid3r
ml.row_array(a, i: int)
```

Row `i` of a 2-D array as a fresh 1-D NDArray.

```spid3r
ml.col_array(a, j: int)
```

Column `j` of a 2-D array as a fresh 1-D NDArray.

```spid3r
ml.take_rows(a, idx: list)
```

Gather the given rows of a 2-D array (or elements of a 1-D array).

```spid3r
ml.take_cols(a, cols: list)
```

Gather the given columns of a 2-D array.

```spid3r
ml.from_rows(rows: list, d: int)
```

Build a 2-D array from a list of equal-length row lists.

```spid3r
ml.from_list(xs: list)
```

Build a 1-D float array from a list.

```spid3r
ml.col_means(a) -> list
```

Column-wise mean of a 2-D array, as a plain list.

```spid3r
ml.col_vars(a, ddof: int = 0) -> list
```

Column-wise variance (population, ddof = 0) of a 2-D array.

```spid3r
ml.as_float(a)
```

Convert any numeric 2-D NDArray to float dtype (no copy when already float).

```spid3r
ml.euclidean(a: list, b: list) -> float
```

```spid3r
ml.squared_euclidean(a: list, b: list) -> float
```

```spid3r
ml.manhattan(a: list, b: list) -> float
```

```spid3r
ml.chebyshev(a: list, b: list) -> float
```

```spid3r
ml.minkowski(a: list, b: list, p: float = 2.0) -> float
```

```spid3r
ml.cosine_distance(a: list, b: list) -> float
```

```spid3r
ml.canberra(a: list, b: list) -> float
```

```spid3r
ml.bray_curtis(a: list, b: list) -> float
```

```spid3r
ml.hamming(a: list, b: list) -> float
```

```spid3r
ml.jaccard(a: list, b: list) -> float
```

```spid3r
ml.mahalanobis(a: list, b: list, inv_cov) -> float
```

Squared Mahalanobis distance using a pre-computed inverse covariance.

```spid3r
ml.distance(a: list, b: list, metric: string = "euclidean") -> float
```

Dispatch a named metric to its implementation.

```spid3r
ml.pairwise_distances(X, Y = null, metric: string = "euclidean")
```

n x m matrix of pairwise distances between the rows of X and Y. When `Y` is null, the distances are computed from X to itself.

```spid3r
ml.kneighbors_rows(D, i: int, k: int, skip_self: bool = false) -> list
```

Indices of the k nearest neighbours of row `i` (ascending distance).

```spid3r
ml.kernel_linear(a: list, b: list, gamma: float = 0.0, coef0: float = 0.0, degree: int = 1) -> float
```

```spid3r
ml.kernel_poly(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float
```

```spid3r
ml.kernel_rbf(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float
```

```spid3r
ml.kernel_laplacian(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float
```

```spid3r
ml.kernel_sigmoid(a: list, b: list, gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float
```

```spid3r
ml.kernel(a: list, b: list, kind: string = "rbf", gamma: float = 1.0, coef0: float = 0.0, degree: int = 3) -> float
```

Dispatch a named kernel.

```spid3r
ml.kernel_matrix(X, Y = null, kind: string = "rbf", gamma: float = 1.0, coef0: float = 0.0, degree: int = 3)
```

Gram matrix K(X, Y) with K[i][j] = kernel(X_i, Y_j).

```spid3r
ml.compute_gamma_scale(X) -> float
```

`gamma = 1 / (n_features * X.var())`, the libsvm default ("scale").

```spid3r
ml.sigmoid_scalar(z: float) -> float
```

```spid3r
ml.log_sigmoid(z: float) -> float
```

```spid3r
ml.log_sum_exp(xs: list) -> float
```

Numerically stable log(sum(exp(xs))).

```spid3r
ml.softmax_list(xs: list) -> list
```

Softmax of a list (returns a new list summing to 1).

```spid3r
ml.logit(p: float) -> float
```

logit(p) = log(p / (1 - p)), clipped away from 0 and 1.

```spid3r
ml.clip_prob(p: float, eps: float = 1.0e-15) -> float
```

Clip a probability into [eps, 1-eps].

```spid3r
ml.bootstrap_indices(n: int, rng) -> list
```

Indices of a bootstrap resample of size n drawn from [0, n).

```spid3r
ml.stratified_indices(y: list, test_size: float, rng) -> map
```

Stratified index split preserving class proportions.

```spid3r
ml.unique_floats(xs: list) -> list
```

Sorted unique float values.

```spid3r
ml.kfold_indices(n: int, k: int, shuffle: bool = true, rng = null) -> list
```

Contiguous or shuffled index blocks, one list per fold.

```spid3r
ml.stratified_kfold_indices(y: list, k: int, shuffle: bool = true, rng = null) -> list
```

Stratified fold assignment: every class is spread evenly over the folds.

```spid3r
ml.split_indices(n: int, test_size: float = 0.25, shuffle: bool = true, rng = null) -> map
```

Train/test index split (shuffled or not).

```spid3r
ml.stratified_split_indices(y: list, test_size: float = 0.25, rng = null) -> map
```

Stratified train/test index split.

```spid3r
ml.build_class_index(classes: list) -> map
```

Map from a class value to its integer index (insertion order preserved).

```spid3r
ml.class_index_of(m: map, v: float) -> int
```

Integer label index for a value using a class->index map.

```spid3r
ml.balanced_class_weight(y: list, classes: list) -> list
```

Balanced class weights: n_samples / (n_classes * count_c).

```spid3r
ml.sample_weights_from_class_weight(y: list, classes: list, cw: list) -> list
```

Per-sample weights for a classification target.

```spid3r
ml.resolve_class_weight(spec, y: list, classes: list) -> list
```

Resolve a `class_weight` hyper-parameter into a per-class weight list. Accepts null (all ones) or the string "balanced".

```spid3r
ml.has_converged(a: list, b: list, tol: float = 1.0e-6) -> bool
```

True when the max absolute difference between two equal-length lists is below `tol`.

```spid3r
ml.delta_norm(a: list, b: list) -> float
```

L2 norm of the difference between two lists.

```spid3r
ml.chunks(n: int, size: int) -> list
```

Split [0, n) into consecutive chunks of at most `size`.

```spid3r
ml.cpu_count() -> int
```

Number of logical CPUs (best effort; used only for documentation of the parallel helpers, Spid3r itself is single threaded).

## Core

`ml/core` — validation and the estimator hierarchy.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `BaseEstimator` | — | `—` |
| `BaseRegressor` | `BaseEstimator` | `—` |
| `BaseClassifier` | `BaseEstimator` | `—` |
| `BaseClusterer` | `BaseEstimator` | `—` |
| `BaseTransformer` | `BaseEstimator` | `—` |
| `BaseOutlierDetector` | `BaseEstimator` | `—` |

#### `BaseEstimator`

Methods beyond the estimator protocol:

- `_init(kind)`
- `family()`
- `param(name)`
- `set_param(name, value)`
- `_inherit_params(fresh)`
- `describe()`

#### `BaseRegressor`

Extends `BaseEstimator`.

Methods beyond the estimator protocol:

- `_init_reg(kind)`

#### `BaseClassifier`

Extends `BaseEstimator`.

Methods beyond the estimator protocol:

- `_init_clf(kind)`
- `_set_classes(y)`
- `predict_log_proba(X)`
- `is_multiclass()`

#### `BaseClusterer`

Extends `BaseEstimator`.

Methods beyond the estimator protocol:

- `_init_clu(kind)`
- `fit_predict(X, y=null)`
- `labels_array()`

#### `BaseTransformer`

Extends `BaseEstimator`.

Methods beyond the estimator protocol:

- `_init_tr(kind)`
- `inverse_transform(X)`
- `get_feature_names_out(input_features=null)`

#### `BaseOutlierDetector`

Extends `BaseEstimator`.

Methods beyond the estimator protocol:

- `_init_od(kind)`
- `contamination_rate()`

### Functions

```spid3r
ml.frame_to_2d(df, who: string)
```

Numeric feature matrix out of a landlord `DataFrame`, columns in `col_names` order. Non-numeric columns are rejected with a message naming the column, because silently coercing strings to numbers is exactly the kind of bug the caller must not be able to miss. Encode categoricals first.

```spid3r
ml.feature_names_from(X)
```

The column names `X` carries, or null when it carries none. A landlord `DataFrame` names its columns; every other accepted input is anonymous, so callers use this to decide whether selectors may be strings.

```spid3r
ml.note_feature_names(est, X)
```

Record the column names a fit saw on the estimator itself. Called at the top of every `fit`, so any estimator fitted from a landlord `DataFrame` carries its `col_names` into `feature_names_in_` (and estimators fitted from an anonymous array keep `null`). Keeping the write in one place means the importance helpers can recover names without being told them.

```spid3r
ml.warm_seed(seed, offset: int)
```

Seed for a warm_start continuation. Offsetting the seed keeps fresh estimators from duplicating the ones already kept from an earlier fit.

```spid3r
ml.should_warm_start(est, d: int) -> bool
```

True when `fit` should extend a previous fit instead of rebuilding it.

```spid3r
ml.to_2d(X, who: string)
```

Convert anything array-like into a 2-D float NDArray. Accepts an NDArray (1-D is promoted to a single column), a nested list, or a landlord `DataFrame` (columns become features in `col_names` order).

```spid3r
ml.to_1d(y, who: string)
```

Convert anything array-like into a 1-D float NDArray.

```spid3r
ml.is_row_list(x) -> bool
```

True when `x` is a plain list whose first element is itself a list.

```spid3r
ml.to_proba(x, who: string)
```

Convert a probability input into an NDArray while preserving whether it is 1-D (binary scores) or 2-D (per-class scores).

```spid3r
ml.check_X(who: string, X)
```

Validate X for a transformer / predictor: 2-D, non-empty, finite.

```spid3r
ml.resolve_feature_names(who: string, feature_names, d: int) -> list
```

Feature names for a matrix: the given list (validated) or the default `f0 … f(d-1)`. Names are positional metadata — arrays stay numeric — so only transformers that route or label columns consume them.

```spid3r
ml.column_index_of(who: string, names: list, name: string) -> int
```

Column index of `name` inside `names`; throws with the known names listed.

```spid3r
ml.resolve_selector(who: string, sel, names: list, d: int) -> list
```

Resolve one selector (int, name, or a list mixing both) to column indices.

```spid3r
ml.check_Xy(who: string, X, y)
```

Validate an (X, y) pair: matching lengths, finite values.

```spid3r
ml.check_finite(who: string, a, label: string)
```

Throw when an array contains NaN or +-inf, naming how many were found.

```spid3r
ml.count_nan(a) -> int
```

Count NaN entries (used by the imputers, which *must* accept them).

```spid3r
ml.check_weights(who: string, w, n: int) -> list
```

Validate sample weights: 1-D, positive, matching n_samples.

```spid3r
ml.unit_weights(n: int) -> list
```

Default per-sample weights (all ones).

```spid3r
ml.weights_or_ones(who: string, w, n: int) -> list
```

Resolve `sample_weight` into a plain list of length n.

```spid3r
ml.check_n_features(who: string, est, X)
```

Check that a fitted estimator saw the same number of features.

```spid3r
ml.wmean(xs: list, w: list) -> float
```

Weighted mean of a list of floats.

```spid3r
ml.wvar(xs: list, w: list, mu: float) -> float
```

Weighted variance (population).

```spid3r
ml.gini(counts: list) -> float
```

Gini impurity of weighted class counts.

```spid3r
ml.entropy2(counts: list) -> float
```

Shannon entropy of weighted class counts (base 2).

```spid3r
ml.squared_error(counts_sum: float, counts_sq_sum: float, weight: float) -> float
```

Squared error of weighted targets around their mean (variance * weight).

```spid3r
ml.cumsum_list(xs: list) -> list
```

Cumulative sum of a list of floats.

```spid3r
ml.rank_desc(values: list) -> list
```

Column indices sorted by descending importance.

```spid3r
ml.argmax_list(xs: list) -> int
```

Argmax over a list (first maximum wins); -1 for an empty list.

```spid3r
ml.argmin_list(xs: list) -> int
```

Argmin over a list (first minimum wins); -1 for an empty list.

```spid3r
ml.one_hot_matrix(idx: list, k: int)
```

One-hot encoding of integer class indices into an (n, k) float array.

```spid3r
ml.dot_list(a: list, b: list) -> float
```

Dot product of two plain float lists.

```spid3r
ml.axpy(a: list, b: list, scale: float) -> list
```

Add `b` (times `scale`) into `a` in place; returns a.

## Preprocessing

`ml/preprocessing` — scalers, encoders, imputers, feature construction.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `StandardScaler` | `BaseTransformer` | `with_mean=true, with_std=true` |
| `MinMaxScaler` | `BaseTransformer` | `feature_min=0.0, feature_max=1.0` |
| `RobustScaler` | `BaseTransformer` | `with_centering=true, with_scaling=true, quantile_min=25.0, quantile_max=75.0` |
| `MaxAbsScaler` | `BaseTransformer` | `—` |
| `Normalizer` | `BaseTransformer` | `norm="l2"` |
| `QuantileTransformer` | `BaseTransformer` | `n_quantiles=1000, output_distribution="uniform", subsample=100000, random_state=null` |
| `PowerTransformer` | `BaseTransformer` | `method="yeo-johnson", standardize=true` |
| `LabelEncoder` | `BaseTransformer` | `—` |
| `OneHotEncoder` | `BaseTransformer` | `drop_first=false, handle_unknown="error", min_frequency=null, max_categories=null` |
| `OrdinalEncoder` | `BaseTransformer` | `handle_unknown="error", unknown_value=-1.0` |
| `TargetEncoder` | `BaseTransformer` | `smoothing=1.0, cv=0, random_state=null` |
| `BinaryEncoder` | `BaseTransformer` | `—` |
| `FrequencyEncoder` | `BaseTransformer` | `—` |
| `SimpleImputer` | `BaseTransformer` | `strategy="mean", fill_value=null, add_indicator=false` |
| `MissingIndicator` | `BaseTransformer` | `features="missing-only"` |
| `KNNImputer` | `BaseTransformer` | `n_neighbors=5, weights="uniform"` |
| `IterativeImputer` | `BaseTransformer` | `max_iter=10, tol=1.0e-3, ridge_alpha=1.0` |
| `PolynomialFeatures` | `BaseTransformer` | `degree=2, interaction_only=false, include_bias=true` |
| `Binarizer` | `BaseTransformer` | `threshold=0.0` |
| `KBinsDiscretizer` | `BaseTransformer` | `n_bins=5, encode="ordinal", strategy="uniform"` |
| `FunctionTransformer` | `BaseTransformer` | `func=null, inverse_func=null, validate=true` |
| `OutlierClipper` | `BaseTransformer` | `lower=0.05, upper=0.05` |
| `LabelBinarizer` | `BaseTransformer` | `pos_label=null` |
| `SMOTE` | — | `k_neighbors=5, random_state=null` |

#### `StandardScaler`

Extends `BaseTransformer`.

Standardise features to zero mean and unit variance.

```spid3r
StandardScaler(with_mean: bool = true, with_std: bool = true)
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`

#### `MinMaxScaler`

Extends `BaseTransformer`.

Scale features into a fixed range (default [0, 1]).

```spid3r
MinMaxScaler(feature_min: float = 0.0, feature_max: float = 1.0)
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`

#### `RobustScaler`

Extends `BaseTransformer`.

Scale using the inter-quartile range: robust to outliers.

```spid3r
RobustScaler(with_centering: bool = true, with_scaling: bool = true, quantile_min: float = 25.0, quantile_max: float = 75.0)
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`

#### `MaxAbsScaler`

Extends `BaseTransformer`.

Scale each feature by its maximum absolute value.

Methods beyond the estimator protocol:

- `inverse_transform(X)`

#### `Normalizer`

Extends `BaseTransformer`.

Scale each *sample* to unit norm (l1, l2 or max).

```spid3r
Normalizer(norm: string = "l2")
```

#### `QuantileTransformer`

Extends `BaseTransformer`.

Map each feature onto a uniform or normal distribution using its empirical quantiles. Handles outliers far better than StandardScaler.

```spid3r
QuantileTransformer(n_quantiles: int = 1000, output_distribution: string = "uniform", subsample: int = 100000, random_state = null)
```

#### `PowerTransformer`

Extends `BaseTransformer`.

Yeo-Johnson / Box-Cox power transform fitted by maximum likelihood.

```spid3r
PowerTransformer(method: string = "yeo-johnson", standardize: bool = true)
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`

#### `LabelEncoder`

Extends `BaseTransformer`.

Encode a 1-D label vector into integer codes 0..k-1.

Methods beyond the estimator protocol:

- `inverse_transform(codes)`

#### `OneHotEncoder`

Extends `BaseTransformer`.

One-hot encode integer-valued columns.

```spid3r
OneHotEncoder(drop_first: bool = false, handle_unknown: string = "error",
           min_frequency = null, max_categories = null)
```

Methods beyond the estimator protocol:

- `get_feature_names_out(input_features=null)`

#### `OrdinalEncoder`

Extends `BaseTransformer`.

Encode integer-valued columns as a single ordinal column each.

```spid3r
OrdinalEncoder(handle_unknown: string = "error", unknown_value: float = -1.0)
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`

#### `TargetEncoder`

Extends `BaseTransformer`.

```spid3r
TargetEncoder(smoothing: float = 1.0, cv: int = 0, random_state = null)
```

#### `BinaryEncoder`

Extends `BaseTransformer`.

Binary (base-2 digit) encoding of integer categories — log2(k) columns instead of k.

#### `FrequencyEncoder`

Extends `BaseTransformer`.

Replace each category with its relative frequency in the training data.

#### `SimpleImputer`

Extends `BaseTransformer`.

Replace missing values (NaN) with a column statistic.

```spid3r
SimpleImputer(strategy: string = "mean", fill_value = null, add_indicator: bool = false)
```

#### `MissingIndicator`

Extends `BaseTransformer`.

Boolean mask of the missing cells, as an (n, d) 0/1 array.

```spid3r
MissingIndicator(features: string = "missing-only")
```

#### `KNNImputer`

Extends `BaseTransformer`.

Impute with the average of the k nearest complete neighbours.

```spid3r
KNNImputer(n_neighbors: int = 5, weights: string = "uniform")
```

#### `IterativeImputer`

Extends `BaseTransformer`.

Round-robin ("chained equation") imputation: each incomplete column is regressed on the others with ridge regression until the imputed values stabilise.

```spid3r
IterativeImputer(max_iter: int = 10, tol: float = 1.0e-3, ridge_alpha: float = 1.0)
```

#### `PolynomialFeatures`

Extends `BaseTransformer`.

Generate polynomial and interaction features up to `degree`.

```spid3r
PolynomialFeatures(degree: int = 2, interaction_only: bool = false, include_bias: bool = true)
```

Methods beyond the estimator protocol:

- `get_feature_names_out(input_features=null)`

#### `Binarizer`

Extends `BaseTransformer`.

Threshold features into 0/1.

```spid3r
Binarizer(threshold: float = 0.0)
```

#### `KBinsDiscretizer`

Extends `BaseTransformer`.

Discretise features into `n_bins` ordered bins.

```spid3r
KBinsDiscretizer(n_bins: int = 5, encode: string = "ordinal", strategy: string = "uniform")
```

#### `FunctionTransformer`

Extends `BaseTransformer`.

Wrap an arbitrary function as a transformer. let log1p = FunctionTransformer(fn(X) { return ll.log1p(X); });

```spid3r
FunctionTransformer(func = null, inverse_func = null, validate: bool = true)
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`

#### `OutlierClipper`

Extends `BaseTransformer`.

Winsorise features: clip each column to its `[lower, 1-upper]` quantiles.

```spid3r
OutlierClipper(lower: float = 0.05, upper: float = 0.05)
```

#### `LabelBinarizer`

Extends `BaseTransformer`.

Binarise labels: binary problems get one column (1 for the positive class), multiclass gets one-hot columns. `inverse_transform` maps columns back to labels; `classes_` holds the label order. Difference from `OneHotEncoder`: it takes a label vector (not a feature matrix), and for exactly two classes emits a SINGLE column — sklearn's convention, which keeps binary targets shaped like binary classifiers expect.

```spid3r
LabelBinarizer(pos_label = null)
```

Methods beyond the estimator protocol:

- `inverse_transform(Y)`

#### `SMOTE`

Synthetic Minority Oversampling Technique (Chawla et al., 2002). `fit_resample(X, y)` returns a rebalanced `(X, y)`: every minority class is grown up to the majority count by synthesising points on the segments between a minority row and one of its `k_neighbors` nearest minority neighbours — `x_new = x + u * (nbr - x)`, `u ~ Uniform(0, 1)`. Multiclass: every class below the majority count is oversampled. Deliberately NOT a transformer: it has no `transform` (new rows cannot be "oversampled"), so it does not fit the estimator protocol, is not Pipeline-compatible, and is not persistable — call it once before `fit`, e.g. `let r = smt.fit_resample(X, y); model.fit(r["X"], r["y"])`. Classes with a single sample are skipped (no neighbour to interpolate with); `k_neighbors` is clamped to the class size at runtime.

```spid3r
SMOTE(k_neighbors: int = 5, random_state = null)
```

Methods beyond the estimator protocol:

- `fit_resample(X, y)`

### Functions

```spid3r
ml.percentile_sorted(sorted: list, q: float) -> float
```

Linear percentile of an already-sorted list (q in 0..100).

```spid3r
ml.index_of_string(xs: list, key: string) -> int
```

Index of a string in a list, or -1.

```spid3r
ml.concat_arrays(a, b)
```

Horizontal concatenation of two 2-D arrays.

```spid3r
ml.ridge_fit(X, y: list, alpha: float)
```

Ridge regression with an unpenalised intercept, solved on the normal equations with a small diagonal jitter for stability.

## Regression

`ml/regression` — continuous-target estimators.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `LinearRegression` | `BaseRegressor` | `fit_intercept=true` |
| `PolynomialRegression` | `BaseRegressor` | `degree=2, fit_intercept=true, interaction_only=false` |
| `Ridge` | `BaseRegressor` | `alpha=1.0, fit_intercept=true` |
| `Lasso` | `BaseRegressor` | `alpha=1.0, fit_intercept=true, max_iter=1000, tol=1.0e-4` |
| `ElasticNet` | `BaseRegressor` | `alpha=1.0, l1_ratio=0.5, fit_intercept=true, max_iter=1000, tol=1.0e-4` |
| `BayesianRidge` | `BaseRegressor` | `alpha_1=1.0e-6, alpha_2=1.0e-6, lambda_1=1.0e-6, lambda_2=1.0e-6, max_iter=300, tol=1.0e-3, fit_intercept=true` |
| `SGDRegressor` | `BaseRegressor` | `loss="squared_error", penalty="l2", alpha=1.0e-4, learning_rate="invscaling", eta0=0.01, power_t=0.25, max_iter=1000, tol=1.0e-3, shuffle=true, random_state=null, fit_intercept=true` |
| `HuberRegressor` | `BaseRegressor` | `epsilon=1.35, alpha=1.0e-4, max_iter=100, tol=1.0e-5, fit_intercept=true` |
| `RANSACRegressor` | `BaseRegressor` | `residual_threshold=null, max_trials=100, min_samples=null, random_state=null, fit_intercept=true` |
| `TheilSenRegressor` | `BaseRegressor` | `max_subpopulation=2000, random_state=null, fit_intercept=true` |
| `QuantileRegressor` | `BaseRegressor` | `quantile=0.5, alpha=0.0, max_iter=200, tol=1.0e-6, fit_intercept=true` |
| `DecisionTreeRegressor` | `BaseRegressor` | `max_depth=null, min_samples_split=2, min_samples_leaf=1, max_features=null, criterion="squared_error", splitter="best", random_state=null, monotonic_cst=null` |
| `RandomForestRegressor` | `BaseRegressor` | `n_estimators=100, max_depth=null, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", bootstrap=true, criterion="squared_error", oob_score=false, random_state=null, warm_start=false` |
| `ExtraTreesRegressor` | `BaseRegressor` | `n_estimators=100, max_depth=null, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", bootstrap=false, random_state=null, warm_start=false` |
| `GradientBoostingRegressor` | `BaseRegressor` | `n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_split=2, min_samples_leaf=1, subsample=1.0, max_features=null, loss="squared_error", random_state=null, warm_start=false` |
| `AdaBoostRegressor` | `BaseRegressor` | `n_estimators=50, learning_rate=1.0, max_depth=3, loss="linear", random_state=null` |
| `HistGradientBoostingRegressor` | `BaseRegressor` | `max_iter=100, learning_rate=0.1, max_depth=null, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=false, validation_fraction=0.1, n_iter_no_change=10, random_state=null` |
| `KNeighborsRegressor` | `BaseRegressor` | `n_neighbors=5, weights="uniform", metric="euclidean", p=2.0` |
| `SVR` | `BaseRegressor` | `kernel="rbf", C=1.0, epsilon=0.1, gamma="scale", degree=3, coef0=0.0, tol=1.0e-3, max_iter=-1` |
| `GaussianProcessRegressor` | `BaseRegressor` | `kernel="rbf", length_scale=1.0, alpha=1.0e-10, normalize_y=false, optimizer=true` |
| `RidgeCV` | `BaseRegressor` | `alphas=null, fit_intercept=true, cv=5, random_state=null` |
| `MultiOutputRegressor` | `BaseRegressor` | `estimator=null` |
| `LassoCV` | `BaseRegressor` | `alphas=null, fit_intercept=true, max_iter=1000, tol=1.0e-4, cv=5, random_state=null` |
| `ElasticNetCV` | `BaseRegressor` | `alphas=null, l1_ratio=0.5, fit_intercept=true, max_iter=1000, tol=1.0e-4, cv=5, random_state=null` |
| `IsotonicRegression` | `BaseRegressor` | `increasing=true, out_of_bounds="clip", y_min=null, y_max=null` |
| `PoissonRegressor` | `BaseRegressor` | `alpha=1.0, max_iter=100, tol=1.0e-4, fit_intercept=true` |
| `GammaRegressor` | `BaseRegressor` | `alpha=1.0, max_iter=100, tol=1.0e-4, fit_intercept=true` |
| `TweedieRegressor` | `BaseRegressor` | `power=1.5, alpha=1.0, max_iter=100, tol=1.0e-4, fit_intercept=true` |
| `StepwiseRegressor` | `BaseRegressor` | `forward=true, backward=false, criterion="aic", max_features=null` |
| `MLPRegressor` | `BaseRegressor` | `hidden_layer_sizes=list(64), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=200, batch_size=32, tol=1.0e-4, patience=10, random_state=null` |

#### `LinearRegression`

Extends `BaseRegressor`.

Ordinary least squares (simple and multiple linear regression).

```spid3r
LinearRegression(fit_intercept: bool = true)
```

Methods beyond the estimator protocol:

- `_set_coef(coefs, has_intercept)`

#### `PolynomialRegression`

Extends `BaseRegressor`.

Polynomial regression: expands features to `degree` then fits OLS.

```spid3r
PolynomialRegression(degree: int = 2, fit_intercept: bool = true, interaction_only: bool = false)
```

Methods beyond the estimator protocol:

- `_expand(Xa)`

#### `Ridge`

Extends `BaseRegressor`.

Ridge regression (L2 penalty), solved in closed form.

```spid3r
Ridge(alpha: float = 1.0, fit_intercept: bool = true)
```

#### `Lasso`

Extends `BaseRegressor`.

L1-penalised regression fitted by coordinate descent.

```spid3r
Lasso(alpha: float = 1.0, fit_intercept: bool = true, max_iter: int = 1000, tol: float = 1.0e-4)
```

#### `ElasticNet`

Extends `BaseRegressor`.

Combined L1/L2 penalty.

```spid3r
ElasticNet(alpha: float = 1.0, l1_ratio: float = 0.5, fit_intercept: bool = true, max_iter: int = 1000, tol: float = 1.0e-4)
```

#### `BayesianRidge`

Extends `BaseRegressor`.

Bayesian ridge regression with MacKay's evidence approximation.

```spid3r
BayesianRidge(alpha_1: float = 1.0e-6, alpha_2: float = 1.0e-6, lambda_1: float = 1.0e-6, lambda_2: float = 1.0e-6, max_iter: int = 300, tol: float = 1.0e-3, fit_intercept: bool = true)
```

Methods beyond the estimator protocol:

- `predict_std(X)`

#### `SGDRegressor`

Extends `BaseRegressor`.

Linear regression trained by stochastic gradient descent.

```spid3r
SGDRegressor(loss: string = "squared_error", penalty: string = "l2", alpha: float = 1.0e-4, learning_rate: string = "invscaling", eta0: float = 0.01, power_t: float = 0.25, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true)
```

#### `HuberRegressor`

Extends `BaseRegressor`.

Huber loss regression fitted by iteratively reweighted least squares.

```spid3r
HuberRegressor(epsilon: float = 1.35, alpha: float = 1.0e-4, max_iter: int = 100, tol: float = 1.0e-5, fit_intercept: bool = true)
```

#### `RANSACRegressor`

Extends `BaseRegressor`.

RANSAC: repeatedly fit on a random minimal subset and keep the model with the most inliers.

```spid3r
RANSACRegressor(residual_threshold = null, max_trials: int = 100, min_samples = null, random_state = null, fit_intercept: bool = true)
```

#### `TheilSenRegressor`

Extends `BaseRegressor`.

Theil-Sen estimator: the repeated-median slope per feature, which tolerates up to ~29% gross outliers.

```spid3r
TheilSenRegressor(max_subpopulation: int = 2000, random_state = null, fit_intercept: bool = true)
```

#### `QuantileRegressor`

Extends `BaseRegressor`.

Quantile regression fitted by iteratively reweighted least squares on the pinball loss.

```spid3r
QuantileRegressor(quantile: float = 0.5, alpha: float = 0.0, max_iter: int = 200, tol: float = 1.0e-6, fit_intercept: bool = true)
```

#### `DecisionTreeRegressor`

Extends `BaseRegressor`.

CART regression tree.

```spid3r
DecisionTreeRegressor(max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = null, criterion: string = "squared_error", splitter: string = "best", random_state = null, monotonic_cst = null)
```

Methods beyond the estimator protocol:

- `apply(X)`
- `get_depth()`

#### `RandomForestRegressor`

Extends `BaseRegressor`.

Random forest for regression: bagged CART trees with per-node feature subsampling.

```spid3r
RandomForestRegressor(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = true, criterion: string = "squared_error", oob_score: bool = false, random_state = null, warm_start: bool = false)
```

Methods beyond the estimator protocol:

- `predict_all_trees(X)`

#### `ExtraTreesRegressor`

Extends `BaseRegressor`.

Extremely randomised trees: random feature *and* random threshold at every node.

```spid3r
ExtraTreesRegressor(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = false, random_state = null, warm_start: bool = false)
```

#### `GradientBoostingRegressor`

Extends `BaseRegressor`.

Gradient boosting for regression (Friedman's gradient boosting machine).

```spid3r
GradientBoostingRegressor(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3, min_samples_split: int = 2, min_samples_leaf: int = 1, subsample: float = 1.0, max_features = null, loss: string = "squared_error", random_state = null, warm_start: bool = false)
```

#### `AdaBoostRegressor`

Extends `BaseRegressor`.

AdaBoost.R2: re-weight samples by their relative error each round.

```spid3r
AdaBoostRegressor(n_estimators: int = 50, learning_rate: float = 1.0, max_depth: int = 3, loss: string = "linear", random_state = null)
```

#### `HistGradientBoostingRegressor`

Extends `BaseRegressor`.

Histogram gradient boosting: features are quantile-binned before fitting so that splits only ever fall on bin boundaries. This is the same algorithm as `GradientBoostingRegressor` with `max_bins` candidate cut points, which is what makes the histogram variant fast in practice.

```spid3r
HistGradientBoostingRegressor(max_iter: int = 100, learning_rate: float = 0.1, max_depth = null, max_leaf_nodes: int = 31, min_samples_leaf: int = 20, l2_regularization: float = 0.0, max_bins: int = 255, early_stopping: bool = false, validation_fraction: float = 0.1, n_iter_no_change: int = 10, random_state = null)
```

#### `KNeighborsRegressor`

Extends `BaseRegressor`.

k-nearest-neighbour regression.

```spid3r
KNeighborsRegressor(n_neighbors: int = 5, weights: string = "uniform", metric: string = "euclidean", p: float = 2.0)
```

Methods beyond the estimator protocol:

- `kneighbors(X, n_neighbors=null)`

#### `SVR`

Extends `BaseRegressor`.

epsilon-insensitive support vector regression, solved with SMO.

```spid3r
SVR(kernel: string = "rbf", C: float = 1.0, epsilon: float = 0.1, gamma = "scale", degree: int = 3, coef0: float = 0.0, tol: float = 1.0e-3, max_iter: int = -1)
```

#### `GaussianProcessRegressor`

Extends `BaseRegressor`.

Gaussian process regression with an RBF / Matern-free stationary kernel. The posterior mean is exact (Cholesky solve); `predict_std` returns the posterior standard deviation.

```spid3r
GaussianProcessRegressor(kernel: string = "rbf", length_scale: float = 1.0, alpha: float = 1.0e-10, normalize_y: bool = false, optimizer: bool = true)
```

Methods beyond the estimator protocol:

- `predict_std(X)`

#### `RidgeCV`

Extends `BaseRegressor`.

Ridge with built-in alpha selection by k-fold cross-validation. `alphas` (default: 10 log-spaced values from 1e-3 to 1e3) are each scored by `cv`-fold cross-validated mean squared error; the alpha with the best mean refits the full sample. The chosen alpha lands in `alpha_`, the per-alpha mean NEGATIVE MSE in `cv_scores_` (higher is better, matching this package's scorer convention). Difference from sklearn, documented in algorithms.md: sklearn's default is the efficient leave-one-out route; this class uses plain k-fold CV, which costs `cv` ridge fits per candidate but shares the exact same machinery as `Ridge`, so the fitted coefficients are identical for the chosen alpha.

```spid3r
RidgeCV(alphas = null, fit_intercept: bool = true, cv: int = 5,
           random_state = null)
```

#### `MultiOutputRegressor`

Extends `BaseRegressor`.

Runs one regressor per target column of a (n, k) response matrix. The mirror of `MultiOutputClassifier`: `y` may be a 2-D NDArray (rows are samples, columns are outputs) or a 1-D NDArray / list (treated as a single output). Fitted clones land in `estimators_`; the output count in `n_outputs_`.

```spid3r
MultiOutputRegressor(estimator = null)
```

#### `LassoCV`

Extends `BaseRegressor`.

Lasso with alpha selected by k-fold cross-validation. Each candidate alpha runs `cv` coordinate-descent fits (one per fold); the winner refits the full sample. `alpha_` holds the choice, `cv_scores_` the per-alpha mean NEGATIVE MSE (higher is better). Default path: ten values log-spaced from `alpha_max * 1e-3` to `alpha_max`. Difference from sklearn, documented in algorithms.md: the path is re-solved from scratch at each alpha (no warm starts), and there is a single penalty family — sklearn additionally cross-validates `l1_ratio` in `ElasticNetCV`.

```spid3r
LassoCV(alphas = null, fit_intercept: bool = true, max_iter: int = 1000,
           tol: float = 1.0e-4, cv: int = 5, random_state = null)
```

#### `ElasticNetCV`

Extends `BaseRegressor`.

Elastic net with alpha selected by k-fold cross-validation at a fixed `l1_ratio` (sklearn's `ElasticNetCV` searches ratios too — the difference is documented in algorithms.md).

```spid3r
ElasticNetCV(alphas = null, l1_ratio: float = 0.5, fit_intercept: bool = true,
           max_iter: int = 1000, tol: float = 1.0e-4, cv: int = 5,
           random_state = null)
```

#### `IsotonicRegression`

Extends `BaseRegressor`.

Isotonic (monotone) regression by pool-adjacent-violators. Fits a non-decreasing (or non-increasing) step function to `(X, y)` by merging adjacent blocks whose means violate the constraint, then interpolating linearly between block means at predict time. **Exact** for the L2 isotonic problem — PAVA computes the unique minimiser, no approximation. Weights are supported (`sample_weight`). `out_of_bounds` controls behaviour outside the fitted X range: `"clip"` (default, sklearn's default) repeats the end values; `"nan"` returns NaN. `y_min` / `y_max` clamp the fitted values, which is what calibration wants (probabilities in [0, 1]).

```spid3r
IsotonicRegression(increasing: bool = true, out_of_bounds: string = "clip",
           y_min = null, y_max = null)
```

#### `PoissonRegressor`

Extends `BaseRegressor`.

Poisson regression on the log link, fitted by IRLS (full MLE for this family — the deviance is the Poisson deviance, no approximation). `score` returns **D²** (1 − deviance(model)/deviance(null)), matching sklearn's `PoissonRegressor.score`; other regressors in this package score by R². Responses must be non-negative.

```spid3r
PoissonRegressor(alpha: float = 1.0, max_iter: int = 100, tol: float = 1.0e-4,
           fit_intercept: bool = true)
```

#### `GammaRegressor`

Extends `BaseRegressor`.

Gamma regression on the log link (IRLS, full MLE). Responses strictly positive. `score` returns D².

```spid3r
GammaRegressor(alpha: float = 1.0, max_iter: int = 100, tol: float = 1.0e-4,
           fit_intercept: bool = true)
```

#### `TweedieRegressor`

Extends `BaseRegressor`.

Tweedie regression for 1 < power < 2 (compound Poisson-Gamma): a point mass at zero plus a positive continuous part — the honest model for insurance-style totals. IRLS with the Tweedie deviance; the unit-deviance weights are exact for this variance function, so this is full MLE too.

```spid3r
TweedieRegressor(power: float = 1.5, alpha: float = 1.0, max_iter: int = 100,
           tol: float = 1.0e-4, fit_intercept: bool = true)
```

#### `StepwiseRegressor`

Extends `BaseRegressor`.

Forward-selection (with optional backward elimination) linear regression. Candidate model = OLS on the currently selected columns; the criterion is AIC `n·ln(SSE/n) + 2(k+1)` or BIC `n·ln(SSE/n) + ln(n)·(k+1)` (k = number of selected features, +1 for the intercept). Forward adds the column with the lowest criterion while it improves; backward then drops any selected column whose removal lowers the criterion, repeated until stable. Honest note, documented in algorithms.md: the criterion is computed on the training sample (no held-out split), and greedy search is not guaranteed to find the globally best subset.

```spid3r
StepwiseRegressor(forward: bool = true, backward: bool = false, criterion: string = "aic",
           max_features = null)
```

#### `MLPRegressor`

Extends `BaseRegressor`.

Multilayer perceptron regressor trained with mini-batch Adam on the MSE loss (linear output head). Mirrors `MLPClassifier` — the training loop lives here because landlord's `nn` provides only forward/backward. `sample_weight` is accepted and ignored (documented).

```spid3r
MLPRegressor(hidden_layer_sizes = list(64), activation: string = "relu",
           solver: string = "adam", learning_rate_init: float = 0.001,
           max_iter: int = 200, batch_size: int = 32, tol: float = 1.0e-4,
           patience: int = 10, random_state = null)
```

### Functions

```spid3r
ml.lstsq_coef(A, y: list, w: list) -> list
```

Solve the (possibly weighted) least-squares problem  min ||A b - y||_w. Returns the coefficient list for the columns of A (intercept included when the caller put a column of ones in A).

```spid3r
ml.design_matrix(X, add_intercept: bool)
```

Build a design matrix, optionally prepending a column of ones.

```spid3r
ml.linear_predict(X, coef: list, intercept: float, has_intercept_col: bool)
```

Predict with a coefficient list and an optional intercept column.

```spid3r
ml.list_of(a) -> list
```

A 1-D NDArray as a plain float list.

*Module helper — call it through the module alias (`ml.regression`), it is not re-exported by `ml/lib`.*

```spid3r
ml.coord_descent_fit(X, y: list, w: list, alpha: float, l1_ratio: float, max_iter: int, tol: float, fit_intercept: bool) -> map
```

Coordinate-descent fit shared by Lasso and ElasticNet. Solves  min 1/(2n) ||y - Xb||^2 + alpha*(l1_ratio*|b|_1 + (1-l1_ratio)/2*||b||^2) on centred data, then restores the intercept.

```spid3r
ml.glm_irls_fit(X, y: list, w: list, alpha: float, power: float,
                       max_iter: int, tol: float, fit_intercept: bool) -> map
```

IRLS for a GLM with log link and Tweedie variance power `p`: Poisson = 1, Gamma = 2, 1 < p < 2 = compound Poisson-Gamma. Each iteration solves a weighted ridge normal equation on the working response `z = η + (y − μ)/μ^(p−1)` with weights `w·μ^(2−p)`; the L2 penalty `alpha` applies to the slopes only, never the intercept. Convergence is measured on the deviance (relative change <= tol). Returns map("coef", "intercept", "n_iter", "converged", "deviance").

## Classification

`ml/classification` — discrete-target estimators.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `LogisticRegression` | `BaseClassifier` | `C=1.0, penalty="l2", fit_intercept=true, max_iter=200, tol=1.0e-6, class_weight=null, multi_class="auto"` |
| `RidgeClassifier` | `BaseClassifier` | `alpha=1.0, fit_intercept=true, class_weight=null` |
| `Perceptron` | `BaseClassifier` | `alpha=0.0001, max_iter=1000, tol=1.0e-3, shuffle=true, random_state=null, fit_intercept=true, class_weight=null` |
| `SGDClassifier` | `BaseClassifier` | `loss="log_loss", penalty="l2", alpha=1.0e-4, eta0=0.01, learning_rate="invscaling", power_t=0.25, max_iter=1000, tol=1.0e-3, shuffle=true, random_state=null, fit_intercept=true, class_weight=null` |
| `PassiveAggressiveClassifier` | `BaseClassifier` | `C=1.0, max_iter=1000, tol=1.0e-3, shuffle=true, random_state=null, fit_intercept=true, loss="hinge", average=false` |
| `DecisionTreeClassifier` | `BaseClassifier` | `max_depth=null, min_samples_split=2, min_samples_leaf=1, max_features=null, criterion="gini", splitter="best", class_weight=null, random_state=null` |
| `RandomForestClassifier` | `BaseClassifier` | `n_estimators=100, max_depth=null, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", bootstrap=true, criterion="gini", class_weight=null, random_state=null, warm_start=false` |
| `ExtraTreesClassifier` | `BaseClassifier` | `n_estimators=100, max_depth=null, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", bootstrap=false, class_weight=null, random_state=null, warm_start=false` |
| `GradientBoostingClassifier` | `BaseClassifier` | `n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_split=2, min_samples_leaf=1, subsample=1.0, max_features=null, random_state=null, warm_start=false` |
| `AdaBoostClassifier` | `BaseClassifier` | `n_estimators=50, learning_rate=1.0, max_depth=1, algorithm="SAMME", random_state=null` |
| `HistGradientBoostingClassifier` | `BaseClassifier` | `max_iter=100, learning_rate=0.1, max_depth=null, min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=false, validation_fraction=0.1, n_iter_no_change=10, random_state=null` |
| `KNeighborsClassifier` | `BaseClassifier` | `n_neighbors=5, weights="uniform", metric="euclidean", p=2.0` |
| `SVC` | `BaseClassifier` | `C=1.0, kernel="rbf", degree=3, gamma="scale", coef0=0.0, tol=1.0e-3, max_iter=-1, probability=true, class_weight=null, random_state=null` |
| `LinearSVC` | `BaseClassifier` | `C=1.0, loss="hinge", penalty="l2", max_iter=1000, tol=1.0e-4, fit_intercept=true, class_weight=null, random_state=null` |
| `KernelSVM` | `BaseClassifier` | `C=1.0, kernel="rbf", degree=3, gamma="scale", coef0=0.0, tol=1.0e-3, max_iter=-1, class_weight=null, random_state=null` |
| `GaussianNB` | `BaseClassifier` | `var_smoothing=1.0e-9, priors=null` |
| `MultinomialNB` | `BaseClassifier` | `alpha=1.0, fit_prior=true, class_prior=null` |
| `BernoulliNB` | `BaseClassifier` | `alpha=1.0, binarize=0.0, fit_prior=true` |
| `ComplementNB` | `BaseClassifier` | `alpha=1.0, norm=false, fit_prior=true` |
| `CategoricalNB` | `BaseClassifier` | `alpha=1.0, fit_prior=true, min_categories=null` |
| `LinearDiscriminantAnalysis` | `BaseClassifier` | `n_components=null, priors=null` |
| `QuadraticDiscriminantAnalysis` | `BaseClassifier` | `reg_param=0.0, priors=null` |
| `GaussianProcessClassifier` | `BaseClassifier` | `kernel="rbf", length_scale=1.0, alpha=1.0e-6, optimizer=true, max_iter=50, random_state=null` |
| `MultiOutputClassifier` | `BaseClassifier` | `estimator=null` |
| `OneVsRestClassifier` | `BaseClassifier` | `estimator=null` |
| `CalibratedClassifierCV` | `BaseClassifier` | `estimator=null, method="sigmoid", cv=3, random_state=null` |
| `MLPClassifier` | `BaseClassifier` | `hidden_layer_sizes=list(64), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=200, batch_size=32, tol=1.0e-4, patience=10, random_state=null` |

#### `LogisticRegression`

Extends `BaseClassifier`.

L2/L1-regularised logistic regression. Binary problems use Newton-Raphson (IRLS) on the penalised log-likelihood; multiclass problems use the multinomial softmax loss minimised by gradient descent with an Armijo backtracking line search. Both are convex, so the result is the global optimum.

```spid3r
LogisticRegression(C: float = 1.0, penalty: string = "l2", fit_intercept: bool = true, max_iter: int = 200, tol: float = 1.0e-6, class_weight = null, multi_class: string = "auto")
```

#### `RidgeClassifier`

Extends `BaseClassifier`.

Ridge classifier: least squares on the one-hot target matrix.

```spid3r
RidgeClassifier(alpha: float = 1.0, fit_intercept: bool = true, class_weight = null)
```

#### `Perceptron`

Extends `BaseClassifier`.

Classical perceptron (Rosenblatt).

```spid3r
Perceptron(alpha: float = 0.0001, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true, class_weight = null)
```

#### `SGDClassifier`

Extends `BaseClassifier`.

Linear classifier trained by stochastic gradient descent on a chosen loss, one-vs-rest for multiclass problems.

```spid3r
SGDClassifier(loss: string = "log_loss", penalty: string = "l2", alpha: float = 1.0e-4, eta0: float = 0.01, learning_rate: string = "invscaling", power_t: float = 0.25, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true, class_weight = null)
```

#### `PassiveAggressiveClassifier`

Extends `BaseClassifier`.

Passive-aggressive online learner (PA-II update rule).

```spid3r
PassiveAggressiveClassifier(C: float = 1.0, max_iter: int = 1000, tol: float = 1.0e-3, shuffle: bool = true, random_state = null, fit_intercept: bool = true, loss: string = "hinge", average: bool = false)
```

#### `DecisionTreeClassifier`

Extends `BaseClassifier`.

CART classification tree.

```spid3r
DecisionTreeClassifier(max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = null, criterion: string = "gini", splitter: string = "best", class_weight = null, random_state = null)
```

Methods beyond the estimator protocol:

- `apply(X)`
- `get_depth()`

#### `RandomForestClassifier`

Extends `BaseClassifier`.

Random forest for classification.

```spid3r
RandomForestClassifier(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = true, criterion: string = "gini", class_weight = null, random_state = null, warm_start: bool = false)
```

#### `ExtraTreesClassifier`

Extends `BaseClassifier`.

Extremely randomised tree ensemble for classification.

```spid3r
ExtraTreesClassifier(n_estimators: int = 100, max_depth = null, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features = "sqrt", bootstrap: bool = false, class_weight = null, random_state = null, warm_start: bool = false)
```

#### `GradientBoostingClassifier`

Extends `BaseClassifier`.

Gradient boosting for classification with multinomial deviance.

```spid3r
GradientBoostingClassifier(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3, min_samples_split: int = 2, min_samples_leaf: int = 1, subsample: float = 1.0, max_features = null, random_state = null, warm_start: bool = false)
```

#### `AdaBoostClassifier`

Extends `BaseClassifier`.

AdaBoost with the SAMME multi-class rule and decision stumps.

```spid3r
AdaBoostClassifier(n_estimators: int = 50, learning_rate: float = 1.0, max_depth: int = 1, algorithm: string = "SAMME", random_state = null)
```

#### `HistGradientBoostingClassifier`

Extends `BaseClassifier`.

Histogram gradient boosting for classification.

```spid3r
HistGradientBoostingClassifier(max_iter: int = 100, learning_rate: float = 0.1, max_depth = null, min_samples_leaf: int = 20, l2_regularization: float = 0.0, max_bins: int = 255, early_stopping: bool = false, validation_fraction: float = 0.1, n_iter_no_change: int = 10, random_state = null)
```

#### `KNeighborsClassifier`

Extends `BaseClassifier`.

k-nearest-neighbour classifier.

```spid3r
KNeighborsClassifier(n_neighbors: int = 5, weights: string = "uniform", metric: string = "euclidean", p: float = 2.0)
```

#### `SVC`

Extends `BaseClassifier`.

C-support vector classifier with a kernel, solved by SMO (one-vs-rest for more than two classes).

```spid3r
SVC(C: float = 1.0, kernel: string = "rbf", degree: int = 3, gamma = "scale", coef0: float = 0.0, tol: float = 1.0e-3, max_iter: int = -1, probability: bool = true, class_weight = null, random_state = null)
```

#### `LinearSVC`

Extends `BaseClassifier`.

Linear support vector machine (hinge loss + L2, trained with Pegasos).

```spid3r
LinearSVC(C: float = 1.0, loss: string = "hinge", penalty: string = "l2", max_iter: int = 1000, tol: float = 1.0e-4, fit_intercept: bool = true, class_weight = null, random_state = null)
```

#### `KernelSVM`

Extends `BaseClassifier`.

Kernel SVM with a configurable kernel — the same solver as SVC, exposed under the explicit "kernel SVM" name with an RBF default.

```spid3r
KernelSVM(C: float = 1.0, kernel: string = "rbf", degree: int = 3, gamma = "scale", coef0: float = 0.0, tol: float = 1.0e-3, max_iter: int = -1, class_weight = null, random_state = null)
```

#### `GaussianNB`

Extends `BaseClassifier`.

Gaussian naive Bayes.

```spid3r
GaussianNB(var_smoothing: float = 1.0e-9, priors = null)
```

Methods beyond the estimator protocol:

- `joint_log_likelihood(X)`

#### `MultinomialNB`

Extends `BaseClassifier`.

Multinomial naive Bayes for non-negative (count-like) features.

```spid3r
MultinomialNB(alpha: float = 1.0, fit_prior: bool = true, class_prior = null)
```

Methods beyond the estimator protocol:

- `joint_log_likelihood(X)`

#### `BernoulliNB`

Extends `BaseClassifier`.

Bernoulli naive Bayes for binary features.

```spid3r
BernoulliNB(alpha: float = 1.0, binarize: float = 0.0, fit_prior: bool = true)
```

Methods beyond the estimator protocol:

- `joint_log_likelihood(X)`

#### `ComplementNB`

Extends `BaseClassifier`.

Complement naive Bayes — well suited to imbalanced text data.

```spid3r
ComplementNB(alpha: float = 1.0, norm: bool = false, fit_prior: bool = true)
```

Methods beyond the estimator protocol:

- `joint_log_likelihood(X)`

#### `CategoricalNB`

Extends `BaseClassifier`.

Categorical naive Bayes for integer-coded categorical features.

```spid3r
CategoricalNB(alpha: float = 1.0, fit_prior: bool = true, min_categories = null)
```

Methods beyond the estimator protocol:

- `joint_log_likelihood(X)`

#### `LinearDiscriminantAnalysis`

Extends `BaseClassifier`.

Linear discriminant analysis (Fisher): a shared covariance Gaussian classifier, equivalent to a linear decision boundary.

```spid3r
LinearDiscriminantAnalysis(n_components = null, priors = null)
```

#### `QuadraticDiscriminantAnalysis`

Extends `BaseClassifier`.

Quadratic discriminant analysis: one covariance matrix per class.

```spid3r
QuadraticDiscriminantAnalysis(reg_param: float = 0.0, priors = null)
```

#### `GaussianProcessClassifier`

Extends `BaseClassifier`.

Gaussian process classifier with a Laplace approximation of the logistic likelihood (one-vs-rest for multiclass problems).

```spid3r
GaussianProcessClassifier(kernel: string = "rbf", length_scale: float = 1.0, alpha: float = 1.0e-6, optimizer: bool = true, max_iter: int = 50, random_state = null)
```

#### `MultiOutputClassifier`

Extends `BaseClassifier`.

Train one independent classifier per output column.

```spid3r
MultiOutputClassifier(estimator = null)
```

#### `OneVsRestClassifier`

Extends `BaseClassifier`.

One-vs-rest wrapper: trains a binary model per class.

```spid3r
OneVsRestClassifier(estimator = null)
```

#### `CalibratedClassifierCV`

Extends `BaseClassifier`.

```spid3r
CalibratedClassifierCV(estimator = null, method: string = "sigmoid", cv: int = 3, random_state = null)
```

#### `MLPClassifier`

Extends `BaseClassifier`.

Multilayer perceptron classifier trained with mini-batch Adam. Wraps landlord's `nn` layer stack (the training loop lives HERE — landlord only provides forward/backward). Binary problems use a single logit with binary cross-entropy; multiclass uses raw logits with fused softmax cross-entropy. `sample_weight` is accepted and ignored (documented). Honest limits, in limitations.md: plain Adam (no schedules), no early stopping on a validation split, full-batch gradients per mini-batch step.

```spid3r
MLPClassifier(hidden_layer_sizes = list(64), activation: string = "relu",
           solver: string = "adam", learning_rate_init: float = 0.001,
           max_iter: int = 200, batch_size: int = 32, tol: float = 1.0e-4,
           patience: int = 10, random_state = null)
```

### Functions

```spid3r
ml.class_indices(y: list, idx: map) -> list
```

Integer class index per sample, using a class->index map.

```spid3r
ml.argmax_rows(S, classes: list)
```

Argmax per row of an (n, k) score matrix, mapped back to class labels.

```spid3r
ml.softmax_matrix(S)
```

Row-wise softmax of a score matrix.

```spid3r
ml.classes_of(y) -> list
```

Class list from a target vector.

## Clustering

`ml/cluster` — unsupervised partitioning.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `KMeans` | `BaseClusterer` | `n_clusters=8, max_iter=300, tol=1.0e-4, n_init=10, init="k-means++", random_state=null` |
| `MiniBatchKMeans` | `BaseClusterer` | `n_clusters=8, max_iter=100, batch_size=1024, tol=1.0e-4, n_init=3, init="k-means++", random_state=null` |
| `KMedoids` | `BaseClusterer` | `n_clusters=8, max_iter=300, metric="euclidean", random_state=null` |
| `DBSCAN` | `BaseClusterer` | `eps=0.5, min_samples=5, metric="euclidean"` |
| `HDBSCAN` | `BaseClusterer` | `min_cluster_size=5, min_samples=null, metric="euclidean"` |
| `OPTICS` | `BaseClusterer` | `min_samples=5, max_eps=1.0e18, eps=0.5, metric="euclidean"` |
| `AgglomerativeClustering` | `BaseClusterer` | `n_clusters=2, linkage="ward", metric="euclidean"` |
| `HierarchicalClustering` | `BaseClusterer` | `n_clusters=2, linkage="average", metric="euclidean"` |
| `SpectralClustering` | `BaseClusterer` | `n_clusters=2, gamma=null, n_neighbors=10, random_state=null` |
| `MeanShift` | `BaseClusterer` | `bandwidth=null, max_iter=300, tol=1.0e-3, bin_seeding=true` |
| `AffinityPropagation` | `BaseClusterer` | `damping=0.5, max_iter=200, preference=null, convergence_iter=15, metric="euclidean"` |
| `BIRCH` | `BaseClusterer` | `n_clusters=3, threshold=0.5, branching_factor=50, random_state=null` |
| `GaussianMixture` | `BaseClusterer` | `n_components=1, max_iter=200, tol=1.0e-3, reg_covar=1.0e-6, random_state=null` |
| `FuzzyCMeans` | `BaseClusterer` | `n_clusters=3, m=2.0, max_iter=150, tol=1.0e-5, random_state=null` |
| `BisectingKMeans` | `BaseClusterer` | `n_clusters=8, max_iter=100, tol=1.0e-4, n_init=3, random_state=null` |

#### `KMeans`

Extends `BaseClusterer`.

Lloyd's algorithm with k-means++ seeding and multiple restarts.

```spid3r
KMeans(n_clusters: int = 8, max_iter: int = 300, tol: float = 1.0e-4,
           n_init: int = 10, init: string = "k-means++", random_state = null)
```

#### `MiniBatchKMeans`

Extends `BaseClusterer`.

Stochastic k-means using small batches and a streaming centre update.

```spid3r
MiniBatchKMeans(n_clusters: int = 8, max_iter: int = 100, batch_size: int = 1024,
           tol: float = 1.0e-4, n_init: int = 3, init: string = "k-means++",
           random_state = null)
```

Methods beyond the estimator protocol:

- `partial_fit(X, y=null)`

#### `KMedoids`

Extends `BaseClusterer`.

Partitioning Around Medoids — centroids are always actual samples, so the result is robust to outliers and works with any precomputed distance.

```spid3r
KMedoids(n_clusters: int = 8, max_iter: int = 300, metric: string = "euclidean",
           random_state = null)
```

#### `DBSCAN`

Extends `BaseClusterer`.

Density-based clustering with a fixed radius. Noise points get label -1.

```spid3r
DBSCAN(eps: float = 0.5, min_samples: int = 5, metric: string = "euclidean")
```

Methods beyond the estimator protocol:

- `compute_centers(X)`

#### `HDBSCAN`

Extends `BaseClusterer`.

Hierarchical density clustering: mutual-reachability single linkage plus a minimum-cluster-size cut. Noise points get label -1.

```spid3r
HDBSCAN(min_cluster_size: int = 5, min_samples = null, metric: string = "euclidean")
```

Methods beyond the estimator protocol:

- `compute_centers(X)`

#### `OPTICS`

Extends `BaseClusterer`.

Ordering points to identify the clustering structure. Exposes the reachability plot (`reachability_`, `ordering_`) and an epsilon cut.

```spid3r
OPTICS(min_samples: int = 5, max_eps: float = 1.0e18, eps: float = 0.5,
           metric: string = "euclidean")
```

#### `AgglomerativeClustering`

Extends `BaseClusterer`.

Bottom-up hierarchical clustering cut at a fixed number of clusters.

```spid3r
AgglomerativeClustering(n_clusters: int = 2, linkage: string = "ward",
           metric: string = "euclidean")
```

#### `HierarchicalClustering`

Extends `BaseClusterer`.

Full hierarchical clustering that exposes the linkage matrix and supports cutting the dendrogram at an arbitrary height or cluster count.

```spid3r
HierarchicalClustering(n_clusters: int = 2, linkage: string = "average",
           metric: string = "euclidean")
```

Methods beyond the estimator protocol:

- `fcluster(t)`
- `cophenet(X)`

#### `SpectralClustering`

Extends `BaseClusterer`.

Ng-Jordan-Weiss spectral clustering: build an RBF affinity, embed with the leading eigenvectors of the normalised affinity, then run k-means.

```spid3r
SpectralClustering(n_clusters: int = 2, gamma = null, n_neighbors: int = 10,
           random_state = null)
```

#### `MeanShift`

Extends `BaseClusterer`.

Mode seeking with a flat kernel; modes closer than `bandwidth / 2` merge.

```spid3r
MeanShift(bandwidth = null, max_iter: int = 300, tol: float = 1.0e-3,
           bin_seeding: bool = true)
```

#### `AffinityPropagation`

Extends `BaseClusterer`.

Message passing between samples; exemplars are selected automatically.

```spid3r
AffinityPropagation(damping: float = 0.5, max_iter: int = 200, preference = null,
           convergence_iter: int = 15, metric: string = "euclidean")
```

#### `BIRCH`

Extends `BaseClusterer`.

Balanced iterative reducing and clustering: a single-node CF summary is built in one pass, then the CF centroids are clustered with weighted k-means. This is the BIRCH summary + clustering pipeline with a flat tree (no branching factor), which is exact for data that fits in one leaf.

```spid3r
BIRCH(n_clusters: int = 3, threshold: float = 0.5,
           branching_factor: int = 50, random_state = null)
```

#### `GaussianMixture`

Extends `BaseClusterer`.

Full-covariance Gaussian mixture fitted with EM.

```spid3r
GaussianMixture(n_components: int = 1, max_iter: int = 200, tol: float = 1.0e-3,
           reg_covar: float = 1.0e-6, random_state = null)
```

Methods beyond the estimator protocol:

- `score_samples(X)`
- `bic(X)`
- `aic(X)`

#### `FuzzyCMeans`

Extends `BaseClusterer`.

Fuzzy c-means with a configurable fuzzifier. `membership_` holds the final (n_samples, n_clusters) partition matrix.

```spid3r
FuzzyCMeans(n_clusters: int = 3, m: float = 2.0, max_iter: int = 150,
           tol: float = 1.0e-5, random_state = null)
```

#### `BisectingKMeans`

Extends `BaseClusterer`.

Divisive clustering: repeatedly split the cluster with the largest squared error using two-means, until the requested number of clusters is reached.

```spid3r
BisectingKMeans(n_clusters: int = 8, max_iter: int = 100, tol: float = 1.0e-4,
           n_init: int = 3, random_state = null)
```

### Functions

```spid3r
ml.bincount(labels: list, k: int) -> list
```

Count occurrences of each label in `0..k-1`; unknown labels are ignored.

```spid3r
ml.centroid_of(X, idx: list, d: int) -> list
```

Mean of the rows of `X` listed in `idx`; falls back to zeros when empty.

```spid3r
ml.centroids_from_labels(X, labels: list, k: int)
```

Recompute centroids from a label assignment.

```spid3r
ml.nearest_center(row: list, C, k: int, d: int) -> list
```

Index of the nearest centre and its squared distance.

```spid3r
ml.assign_to_centers(X, C) -> list
```

Hard assignment of every row to its nearest centre.

*Module helper — call it through the module alias (`ml.cluster`), it is not re-exported by `ml/lib`.*

```spid3r
ml.inertia_of(X, labels: list, C) -> float
```

Sum of squared distances to the assigned centre (k-means objective).

*Module helper — call it through the module alias (`ml.cluster`), it is not re-exported by `ml/lib`.*

```spid3r
ml.kmeans_plusplus(X, k: int, rng)
```

k-means++ seeding (Arthur & Vassilvitskii, 2007).

```spid3r
ml.random_centers(X, k: int, rng)
```

`k` distinct rows chosen uniformly at random.

```spid3r
ml.kmeans_run(X, C, max_iter: int, tol: float) -> map
```

Lloyd iterations from a starting centre set. Returns `map("labels","centers","inertia","n_iter","converged")`. Empty clusters are re-seeded with the currently worst-represented point, which is the standard fix for the degenerate case.

*Module helper — call it through the module alias (`ml.cluster`), it is not re-exported by `ml/lib`.*

```spid3r
ml.kmeans_fit(X, k: int, max_iter: int, tol: float, rng, n_init: int, init: string) -> map
```

Full k-means with `n_init` restarts.

*Module helper — call it through the module alias (`ml.cluster`), it is not re-exported by `ml/lib`.*

```spid3r
ml.count_labels(labels: list) -> int
```

Number of distinct labels actually present (noise label -1 excluded).

```spid3r
ml.relabel(labels: list) -> list
```

Compact arbitrary labels into `0..k-1`, preserving first-appearance order.

```spid3r
ml.lw_distance(method: string, dik: float, djk: float, dij: float,
                      ni: int, nj: int, nk: int) -> float
```

Lance-Williams distance update for a merge of `i` and `j` into `new`.

```spid3r
ml.linkage_from_distances(D, method: string, target_k: int) -> map
```

Full agglomeration over a distance matrix. Returns `map("merges", Z, "labels", labels, "n_clusters", k)` where `Z` is the classic `(n-1) x 4` linkage matrix (a, b, distance, cluster size).

```spid3r
ml.cut_linkage(merges: list, n: int, keep: int) -> list
```

Cut a linkage matrix after `keep` merges and return compact labels. Each merge creates a new tree node `n + m`; the two children point at it, so walking parent pointers from a leaf yields the component it belongs to.

```spid3r
ml.corr_of(xs: list, ys: list) -> float
```

Pearson correlation of two equal-length lists.

```spid3r
ml.orthonormalise(Y: list, n: int, k: int) -> list
```

Modified Gram-Schmidt orthonormalisation of an `n x k` column block.

```spid3r
ml.top_eigenvectors(S, n: int, k: int, iters: int) -> list
```

The `k` leading eigenvectors of a symmetric matrix, as an `n x k` block. Uses orthogonal (subspace) iteration, which converges linearly with a rate set by the eigenvalue gap and is exact enough for spectral clustering.

```spid3r
ml.median_of(xs: list) -> float
```

Median of a list of floats (does not mutate the input).

```spid3r
ml.gauss_logpdf(row: list, mu: list, prec, logdet: float, d: int) -> float
```

Multivariate normal log density, given the precision matrix and its log determinant.

```spid3r
ml.logdet_of(prec, cov) -> float
```

log|Σ| recovered from the precision matrix and Σ (avoids a separate LU).

```spid3r
ml.group_sse(X, idx: list, d: int) -> float
```

Total squared distance of a group of rows to its own centroid.

```spid3r
ml.cluster_validation(X, labels: list) -> map
```

Internal validation of a fitted partition: silhouette, Davies-Bouldin and Calinski-Harabasz. Returns an empty map when fewer than two clusters exist.

```spid3r
ml.k_sweep(X, k_min: int, k_max: int, random_state = null) -> list
```

Elbow / silhouette sweep over a range of cluster counts for KMeans.

## Neighbors

`ml/neighbors` — nearest-neighbour queries and radius estimators.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `NearestNeighbors` | `BaseEstimator` | `n_neighbors=5, metric="euclidean"` |
| `RadiusNeighborsClassifier` | `BaseClassifier` | `radius=1.0, weights="uniform", metric="euclidean", outlier_label=null` |
| `RadiusNeighborsRegressor` | `BaseRegressor` | `radius=1.0, weights="uniform", metric="euclidean"` |

#### `NearestNeighbors`

Extends `BaseEstimator`.

Unsupervised nearest-neighbour queries. `fit(X)` stores the training matrix; `kneighbors(X = null, k = null)` returns a map with `distances` and `indices`, both `(n_query, k)` NDArrays sorted by distance. Querying without `X` searches the training set and skips each row's self-match, like sklearn.

```spid3r
NearestNeighbors(n_neighbors: int = 5, metric: string = "euclidean")
```

Methods beyond the estimator protocol:

- `kneighbors(X=null, n_neighbors=null)`
- `kneighbors_graph(X=null, n_neighbors=null, mode="connectivity")`

#### `RadiusNeighborsClassifier`

Extends `BaseClassifier`.

Majority vote among the training rows within `radius`. `weights="distance"` weights each vote by 1/d (a zero distance dominates); with no neighbour inside the radius the row gets `outlier_label`, or throws when that is null — sklearn's behaviour. `predict_proba` returns class proportions, one row per query.

```spid3r
RadiusNeighborsClassifier(radius: float = 1.0, weights: string = "uniform",
           metric: string = "euclidean", outlier_label = null)
```

#### `RadiusNeighborsRegressor`

Extends `BaseRegressor`.

Mean target of the training rows within `radius` (`weights="distance"` uses 1/d). Rows with no neighbour throw, as in sklearn.

```spid3r
RadiusNeighborsRegressor(radius: float = 1.0, weights: string = "uniform",
           metric: string = "euclidean")
```

## Forecasting

`ml/forecast` — exponential smoothing and ARIMA time-series models.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `ExponentialSmoothing` | `BaseEstimator` | `trend="none", seasonal="none", seasonal_periods=null` |
| `ARIMA` | `BaseEstimator` | `p=1, d=1, q=0` |

#### `ExponentialSmoothing`

Extends `BaseEstimator`.

Additive exponential smoothing: `trend = "none"` gives simple smoothing, `trend = "add"` gives Holt, and `seasonal = "add"` with `seasonal_periods` gives Holt-Winters. `alpha` / `beta` / `gamma` are fitted by coordinate grid search (each on 0.05..0.95, step 0.05, others held; two sweeps) — a documented approximation to continuous optimisation. Fitted state: `alpha_` / `beta_` / `gamma_` (0.0 when unused), `level_` (final level), `trend_` (final slope), `seasonal_` (seasonal factors rotated so index j belongs to forecast step j), `fitted_` (in-sample one-step-ahead values) and `resid_`. `forecast(h)` continues the recursion from the terminal state.

```spid3r
ExponentialSmoothing(trend: string = "none", seasonal: string = "none",
           seasonal_periods = null)
```

Methods beyond the estimator protocol:

- `forecast(h)`

#### `ARIMA`

Extends `BaseEstimator`.

ARIMA(p, d, q) estimated in two stages (Hannan-Rissanen): 1. difference the series `d` times, fit a long AR as a residual generator; 2. regress the differenced series on its first `p` lags AND the first `q` lagged bootstrapped residuals plus a constant. Conditional least squares — a documented approximation to the exact (nonlinear, likelihood-based) MLE. With `q = 0` it is exact conditional least squares for the AR part. `forecast(h)` recurses on the differenced scale with zero future residuals and integrates back level by level.

```spid3r
ARIMA(p: int = 1, d: int = 1, q: int = 0)
```

Methods beyond the estimator protocol:

- `forecast(h)`

### Functions

```spid3r
ml.select_order(y, max_p: int = 3, max_d: int = 1, max_q: int = 3) -> map
```

Small grid search over (p, d, q) by AIC. Returns `map("p", .., "d", .., "q", .., "aic", ..)`. Combinations that fail to fit (singular designs on degenerate series) are skipped.

## Ensemble

`ml/ensemble` — voting, bagging, stacking, boosting.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `BaggingClassifier` | `BaseClassifier` | `base=null, n_estimators=10, max_samples=1.0, max_features=1.0, bootstrap=true, bootstrap_features=false, random_state=null, warm_start=false` |
| `BaggingRegressor` | `BaseRegressor` | `base=null, n_estimators=10, max_samples=1.0, max_features=1.0, bootstrap=true, bootstrap_features=false, random_state=null, warm_start=false` |
| `VotingClassifier` | `BaseClassifier` | `estimators=list(), voting="hard", weights=null` |
| `VotingRegressor` | `BaseRegressor` | `estimators=list(), weights=null` |
| `StackingClassifier` | `BaseClassifier` | `estimators=list(), final_estimator=null, cv=3, passthrough=false, random_state=null` |
| `StackingRegressor` | `BaseRegressor` | `estimators=list(), final_estimator=null, cv=3, passthrough=false, random_state=null` |
| `BlendingClassifier` | `BaseClassifier` | `estimators=list(), final_estimator=null, holdout=0.3, random_state=null` |
| `BlendingRegressor` | `BaseRegressor` | `estimators=list(), final_estimator=null, holdout=0.3, random_state=null` |
| `RandomSubspaceClassifier` | `BaseClassifier` | `base=null, n_estimators=10, max_features=0.5, random_state=null` |
| `RandomSubspaceRegressor` | `BaseRegressor` | `base=null, n_estimators=10, max_features=0.5, random_state=null` |

#### `BaggingClassifier`

Extends `BaseClassifier`.

Bootstrap aggregation over arbitrary classifiers.

```spid3r
BaggingClassifier(base = null, n_estimators: int = 10, max_samples = 1.0,
           max_features = 1.0, bootstrap: bool = true,
           bootstrap_features: bool = false, random_state = null, warm_start: bool = false)
```

#### `BaggingRegressor`

Extends `BaseRegressor`.

Bootstrap aggregation over arbitrary regressors.

```spid3r
BaggingRegressor(base = null, n_estimators: int = 10, max_samples = 1.0,
           max_features = 1.0, bootstrap: bool = true,
           bootstrap_features: bool = false, random_state = null, warm_start: bool = false)
```

#### `VotingClassifier`

Extends `BaseClassifier`.

Hard or soft voting over a fixed set of classifiers.

```spid3r
VotingClassifier(estimators: list = list(), voting: string = "hard", weights = null)
```

Methods beyond the estimator protocol:

- `normalized_weights()`

#### `VotingRegressor`

Extends `BaseRegressor`.

Weighted average of several regressors.

```spid3r
VotingRegressor(estimators: list = list(), weights = null)
```

Methods beyond the estimator protocol:

- `normalized_weights()`

#### `StackingClassifier`

Extends `BaseClassifier`.

Out-of-fold stacking with an arbitrary meta learner. The base learners are trained on K folds; their out-of-fold probabilities become the meta features, and a fresh copy of every base learner is then refitted on the full training set for prediction time.

```spid3r
StackingClassifier(estimators: list = list(), final_estimator = null, cv: int = 3,
           passthrough: bool = false, random_state = null)
```

#### `StackingRegressor`

Extends `BaseRegressor`.

Out-of-fold stacking for regression.

```spid3r
StackingRegressor(estimators: list = list(), final_estimator = null, cv: int = 3,
           passthrough: bool = false, random_state = null)
```

#### `BlendingClassifier`

Extends `BaseClassifier`.

Hold-out blending: base learners see only `1 - holdout` of the data, and the meta learner is trained on the held-out predictions.

```spid3r
BlendingClassifier(estimators: list = list(), final_estimator = null,
           holdout: float = 0.3, random_state = null)
```

#### `BlendingRegressor`

Extends `BaseRegressor`.

Hold-out blending for regression.

```spid3r
BlendingRegressor(estimators: list = list(), final_estimator = null,
           holdout: float = 0.3, random_state = null)
```

#### `RandomSubspaceClassifier`

Extends `BaseClassifier`.

Random subspace method: every learner sees a random subset of the features but all of the samples.

```spid3r
RandomSubspaceClassifier(base = null, n_estimators: int = 10, max_features = 0.5,
           random_state = null)
```

#### `RandomSubspaceRegressor`

Extends `BaseRegressor`.

Random subspace method for regression.

```spid3r
RandomSubspaceRegressor(base = null, n_estimators: int = 10, max_features = 0.5,
           random_state = null)
```

### Functions

```spid3r
ml.default_classifier()
```

Default base learner for classification ensembles (a shallow-ish tree).

```spid3r
ml.default_regressor()
```

Default base learner for regression ensembles.

```spid3r
ml.fresh(est)
```

Fresh, unfitted copy of an estimator prototype.

```spid3r
ml.feature_subset(d: int, k: int, rng) -> list
```

Column indices for a feature subset of size `k` drawn from `d`.

```spid3r
ml.resolve_count(spec, d: int) -> int
```

Resolve `max_features` (float fraction, int count, or null) to a count.

```spid3r
ml.resolve_samples(spec, n: int) -> int
```

Resolve `max_samples` to a count for `n` rows.

```spid3r
ml.aligned_proba(est, X, classes: list)
```

Probability matrix of `est` re-indexed onto the global class list. Estimators fitted on bootstrap samples may have seen only a subset of the classes, so their `predict_proba` columns must be scattered into the global column order before they can be averaged.

```spid3r
ml.proba_labels(P, classes: list)
```

Argmax of a probability matrix, expressed as a class label.

```spid3r
ml.check_estimator_list(estimators: list)
```

Validate an estimator list of `[name, prototype]` pairs.

```spid3r
ml.labels_at(y, idx: list) -> list
```

The labels of `y` at the given row indices.

```spid3r
ml.list_of_labels(y) -> list
```

`y` as a plain list of values.

## Decomposition

`ml/decomposition` — linear and manifold dimensionality reduction.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `PCA` | `BaseTransformer` | `n_components=null, whiten=false` |
| `IncrementalPCA` | `BaseTransformer` | `n_components=null, batch_size=null, whiten=false` |
| `KernelPCA` | `BaseTransformer` | `n_components=2, kernel="rbf", gamma=null, degree=3, coef0=1.0, random_state=null` |
| `SparsePCA` | `BaseTransformer` | `n_components=2, alpha=1.0, ridge=0.1, max_iter=100, tol=1.0e-5, random_state=null` |
| `TruncatedSVD` | `BaseTransformer` | `n_components=2, random_state=null` |
| `FastICA` | `BaseTransformer` | `n_components=null, max_iter=200, tol=1.0e-4, random_state=null` |
| `FactorAnalysis` | `BaseTransformer` | `n_components=2, max_iter=300, tol=1.0e-5, random_state=null` |
| `NMF` | `BaseTransformer` | `n_components=2, max_iter=200, tol=1.0e-4, alpha=0.0, random_state=null` |
| `RandomProjection` | `BaseTransformer` | `n_components=2, density=1.0, random_state=null` |
| `FeatureAgglomeration` | `BaseTransformer` | `n_clusters=2, linkage="ward", pooling="mean", metric="euclidean"` |

#### `PCA`

Extends `BaseTransformer`.

Principal component analysis via SVD of the centred data matrix.

```spid3r
PCA(n_components = null, whiten: bool = false)
```

Methods beyond the estimator protocol:

- `inverse_transform(Z)`
- `cumulative_variance_ratio()`

#### `IncrementalPCA`

Extends `BaseTransformer`.

PCA fitted over batches with a mean-corrected incremental SVD. The running state is `(n_seen, mean, diag(s) Vt)`, so memory is O(n_components * n_features) plus the current batch — the full data matrix is never held at once.

```spid3r
IncrementalPCA(n_components = null, batch_size = null, whiten: bool = false)
```

Methods beyond the estimator protocol:

- `inverse_transform(Z)`

#### `KernelPCA`

Extends `BaseTransformer`.

Non-linear dimensionality reduction on the centred kernel Gram matrix.

```spid3r
KernelPCA(n_components: int = 2, kernel: string = "rbf", gamma = null,
           degree: int = 3, coef0: float = 1.0, random_state = null)
```

Methods beyond the estimator protocol:

- `gamma_value(X)`
- `reconstruction_error(X)`

#### `SparsePCA`

Extends `BaseTransformer`.

Sparse principal components via alternating regression with an L1 penalty. Given components `V`, the codes `A` solve a ridge problem; `V` is then soft-thresholded and renormalised. This is the elastic-net formulation of sparse PCA (Zou, Hastie & Tibshirani) rather than the semi-definite programme, and it is documented as such.

```spid3r
SparsePCA(n_components: int = 2, alpha: float = 1.0, ridge: float = 0.1,
           max_iter: int = 100, tol: float = 1.0e-5, random_state = null)
```

#### `TruncatedSVD`

Extends `BaseTransformer`.

Dimensionality reduction for sparse-style non-centred data (LSA).

```spid3r
TruncatedSVD(n_components: int = 2, random_state = null)
```

Methods beyond the estimator protocol:

- `inverse_transform(Z)`

#### `FastICA`

Extends `BaseTransformer`.

Independent component analysis with the symmetric FastICA fixed point and a tanh contrast function.

```spid3r
FastICA(n_components = null, max_iter: int = 200, tol: float = 1.0e-4,
           random_state = null)
```

Methods beyond the estimator protocol:

- `inverse_transform(S)`

#### `FactorAnalysis`

Extends `BaseTransformer`.

Factor analysis fitted with EM for the model `x = W z + mu + eps`, with diagonal noise covariance.

```spid3r
FactorAnalysis(n_components: int = 2, max_iter: int = 300, tol: float = 1.0e-5,
           random_state = null)
```

#### `NMF`

Extends `BaseTransformer`.

Non-negative matrix factorisation with multiplicative updates (Frobenius loss). `components_` is the `(n_components, n_features)` factor `H`.

```spid3r
NMF(n_components: int = 2, max_iter: int = 200, tol: float = 1.0e-4,
           alpha: float = 0.0, random_state = null)
```

Methods beyond the estimator protocol:

- `inverse_transform(W)`

#### `RandomProjection`

Extends `BaseTransformer`.

Johnson-Lindenstrauss random projection (Gaussian or sparse).

```spid3r
RandomProjection(n_components: int = 2, density: float = 1.0, random_state = null)
```

#### `FeatureAgglomeration`

Extends `BaseTransformer`.

Merge features that behave similarly and pool them, which shrinks the feature space while keeping interpretable groups.

```spid3r
FeatureAgglomeration(n_clusters: int = 2, linkage: string = "ward",
           pooling: string = "mean", metric: string = "euclidean")
```

Methods beyond the estimator protocol:

- `inverse_transform(Z)`

### Functions

```spid3r
ml.list_of(a)
```

A 1-D NDArray as a plain list.

*Module helper — call it through the module alias (`ml.decomposition`), it is not re-exported by `ml/lib`.*

```spid3r
ml.center_rows(X, mean: list)
```

Row-wise mean subtraction.

```spid3r
ml.matmul_ab(A, B)
```

`A @ B` for two dense float arrays.

```spid3r
ml.matmul_abt(A, B)
```

`A @ B^T` for two dense float arrays.

```spid3r
ml.first_rows(A, k: int)
```

The first `k` rows of a `(r, d)` array.

```spid3r
ml.resolve_components(spec, n: int, d: int) -> int
```

Resolve `n_components` against the data shape.

```spid3r
ml.soft(v: float, t: float) -> float
```

Elementwise soft-thresholding.

```spid3r
ml.variance_report(s: list, ddof: int) -> map
```

Variance / ratio bookkeeping shared by the PCA family.

```spid3r
ml.orthonormal_rows(W: list, k: int) -> list
```

Gram-Schmidt orthonormalisation of the rows of a `k x k` block.

## Feature engineering

`ml/feature` — scoring, selection, importance.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `InteractionFeatures` | `BaseTransformer` | `max_pairs=null` |
| `FeatureCrosses` | `BaseTransformer` | `columns=list()` |
| `FeatureExtractor` | `BaseTransformer` | `columns=list()` |
| `CategoricalTransformer` | `BaseTransformer` | `columns=list(), strategy="onehot"` |
| `VarianceThreshold` | `BaseTransformer` | `threshold=0.0` |
| `SelectKBest` | `BaseTransformer` | `score_func="f_classif", k=10` |
| `SelectPercentile` | `BaseTransformer` | `score_func="f_classif", percentile=50.0` |
| `SelectFromModel` | `BaseTransformer` | `estimator, threshold=null` |
| `RFE` | `BaseTransformer` | `estimator, n_features_to_select=null, step=1` |
| `RFECV` | `BaseTransformer` | `estimator, min_features=1, step=1, cv=5, scoring=null` |
| `SequentialFeatureSelector` | `BaseTransformer` | `estimator, n_features=3, direction="forward", cv=3, scoring=null` |

#### `InteractionFeatures`

Extends `BaseTransformer`.

All pairwise products of distinct features (degree-2 interactions).

```spid3r
InteractionFeatures(max_pairs = null)
```

Methods beyond the estimator protocol:

- `get_feature_names_out(input_features=null)`

#### `FeatureCrosses`

Extends `BaseTransformer`.

Cross two or more categorical columns into a single combined code.

```spid3r
FeatureCrosses(columns: list = list())
```

#### `FeatureExtractor`

Extends `BaseTransformer`.

Select a subset of existing columns by index.

```spid3r
FeatureExtractor(columns: list = list())
```

#### `CategoricalTransformer`

Extends `BaseTransformer`.

Encode the categorical columns of a mixed matrix. Numeric columns pass through untouched; the listed categorical columns are one-hot or ordinal encoded, which makes it safe to drop straight into a pipeline.

```spid3r
CategoricalTransformer(columns: list = list(), strategy: string = "onehot")
```

#### `VarianceThreshold`

Extends `BaseTransformer`.

Drop features whose variance is below a threshold.

```spid3r
VarianceThreshold(threshold: float = 0.0)
```

Methods beyond the estimator protocol:

- `get_support()`

#### `SelectKBest`

Extends `BaseTransformer`.

Keep the `k` features with the highest score.

```spid3r
SelectKBest(score_func: string = "f_classif", k: int = 10)
```

Methods beyond the estimator protocol:

- `get_support()`

#### `SelectPercentile`

Extends `BaseTransformer`.

Keep the top `percentile` percent of features by score.

```spid3r
SelectPercentile(score_func: string = "f_classif", percentile: float = 50.0)
```

#### `SelectFromModel`

Extends `BaseTransformer`.

Keep the features an estimator considers important.

```spid3r
SelectFromModel(estimator, threshold = null)
```

#### `RFE`

Extends `BaseTransformer`.

Recursive feature elimination.

```spid3r
RFE(estimator, n_features_to_select = null, step: int = 1)
```

#### `RFECV`

Extends `BaseTransformer`.

RFE with the number of features chosen by cross-validation.

```spid3r
RFECV(estimator, min_features: int = 1, step: int = 1, cv: int = 5,
           scoring = null)
```

#### `SequentialFeatureSelector`

Extends `BaseTransformer`.

Greedy forward or backward feature selection scored by cross-validation.

```spid3r
SequentialFeatureSelector(estimator, n_features: int = 3, direction: string = "forward",
           cv: int = 3, scoring = null)
```

Methods beyond the estimator protocol:

- `score_subset(Xa, y, cols)`

### Functions

```spid3r
ml.variance_scores(X) -> list
```

Variance of every column.

```spid3r
ml.f_classif(X, y) -> list
```

One-way ANOVA F statistic of every feature against the class labels.

```spid3r
ml.f_regression(X, y) -> list
```

F statistic of the linear correlation between every feature and `y`.

```spid3r
ml.chi2(X, y) -> list
```

Chi-square statistic of every non-negative feature against the labels.

```spid3r
ml.mutual_info_classif(X, y, n_bins: int = 10) -> list
```

Histogram estimator of the mutual information between features and classes. Each feature is discretised into `n_bins` quantile bins, which makes this a binned (rather than k-NN) MI estimate — fast and dependency-free, and monotone enough for feature ranking.

```spid3r
ml.mutual_info_regression(X, y, n_bins: int = 10) -> list
```

Histogram estimator of the mutual information between features and a continuous target (the target is binned too).

```spid3r
ml.quantile_bins(xs: list, n_bins: int) -> list
```

Assign every value to a quantile bin in `0..n_bins-1`.

```spid3r
ml.mutual_information(xb: list, yb: list, nx: int, ny: int, n: int) -> float
```

Empirical mutual information of two discrete label vectors.

```spid3r
ml.list_of(a)
```

A 1-D array as a plain list.

*Module helper — call it through the module alias (`ml.feature`), it is not re-exported by `ml/lib`.*

```spid3r
ml.apply_scorer(name: string, X, y) -> list
```

Resolve a scoring function name into a callable result list.

```spid3r
ml.select_columns(X, cols: list)
```

Column subset of `X` given a list of indices.

```spid3r
ml.estimator_importance(est, d: int) -> list
```

Feature importances of a fitted estimator, as a per-feature list. Trees and forests expose `feature_importances_`; linear models expose `coef_` (which is summed over classes for multiclass problems).

```spid3r
ml.ms_list_slice(xs: list, k: int) -> list
```

The first `k` entries of a list.

```spid3r
ml.permutation_importance(est, X, y, scoring = null, n_repeats: int = 5,
                                 random_state = null) -> map
```

Permutation importance: the drop in score when one feature is shuffled. Returns `map("importances", list, "mean", list, "std", list)` where the lists are per-feature statistics over `n_repeats` shuffles.

```spid3r
ml.FeatureImportance(est, d = null) -> list
```

Ranked feature importances of a fitted estimator. Returns a list of `map("feature", index, "importance", value)` sorted from most to least important.

## Model selection

`ml/model_selection` — splitters, cross-validation, search.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `KFold` | — | `n_splits=5, shuffle=true, random_state=null` |
| `StratifiedKFold` | — | `n_splits=5, shuffle=true, random_state=null` |
| `RepeatedKFold` | — | `n_splits=5, n_repeats=3, random_state=null` |
| `LeaveOneOut` | — | `—` |
| `LeavePOut` | — | `p=1` |
| `GroupKFold` | — | `n_splits=5` |
| `TimeSeriesSplit` | — | `n_splits=5, test_size=null` |
| `GroupShuffleSplit` | — | `n_splits=1, test_size=0.25, random_state=null` |
| `StratifiedGroupKFold` | — | `n_splits=5` |
| `GridSearchCV` | `BaseEstimator` | `estimator, param_grid, cv=5, scoring=null, refit=true` |
| `RandomizedSearchCV` | `BaseEstimator` | `estimator, param_distributions, n_iter=10, cv=5, scoring=null, refit=true, random_state=null` |
| `HalvingRandomSearchCV` | `BaseEstimator` | `estimator, param_distributions, n_candidates=30, cv=3, scoring=null, factor=3, min_resources=0.3, max_resources=1.0, refit=true, random_state=null` |
| `HalvingGridSearchCV` | `BaseEstimator` | `estimator, param_grid, cv=3, scoring=null, factor=3, min_resources=0.3, max_resources=1.0, refit=true, random_state=null` |
| `BayesianSearchCV` | `BaseEstimator` | `estimator, search_space, n_iter=20, cv=3, scoring=null, n_random=5, refit=true, random_state=null` |

#### `KFold`

Plain K-fold.

```spid3r
KFold(n_splits: int = 5, shuffle: bool = true, random_state = null)
```

Methods beyond the estimator protocol:

- `split(n)`
- `get_n_splits()`

#### `StratifiedKFold`

Class-stratified K-fold.

```spid3r
StratifiedKFold(n_splits: int = 5, shuffle: bool = true, random_state = null)
```

Methods beyond the estimator protocol:

- `split(y)`
- `get_n_splits()`

#### `RepeatedKFold`

K-fold repeated with different shuffles.

```spid3r
RepeatedKFold(n_splits: int = 5, n_repeats: int = 3, random_state = null)
```

Methods beyond the estimator protocol:

- `split(n)`
- `get_n_splits()`

#### `LeaveOneOut`

Leave-one-out: every sample is a test fold exactly once.

Methods beyond the estimator protocol:

- `split(n)`
- `get_n_splits()`

#### `LeavePOut`

Leave-p-out: every p-subset is a test fold. Can explode combinatorially.

```spid3r
LeavePOut(p: int = 1)
```

Methods beyond the estimator protocol:

- `split(n)`
- `get_n_splits()`

#### `GroupKFold`

K-fold that keeps every group inside a single fold.

```spid3r
GroupKFold(n_splits: int = 5)
```

Methods beyond the estimator protocol:

- `split(groups)`
- `get_n_splits()`

#### `TimeSeriesSplit`

Expanding-window splitter class: every fold trains on the past and tests on the immediately following block. Wraps the same logic as the `time_series_split` function, but as a `.split(...)` object so `cross_val_score` / `cross_validate` / the search classes accept it via `resolve_folds` (`cv = TimeSeriesSplit(5)`).

```spid3r
TimeSeriesSplit(n_splits: int = 5, test_size = null)
```

Methods beyond the estimator protocol:

- `split(n)`
- `get_n_splits()`

#### `GroupShuffleSplit`

Random group-wise split: whole groups land on the test side, everything else on the train side. Wraps the `group_split` index logic as a splitter class; pass it through `cv =` and set `groups =` on the call.

```spid3r
GroupShuffleSplit(n_splits: int = 1, test_size: float = 0.25, random_state = null)
```

Methods beyond the estimator protocol:

- `split(groups)`
- `get_n_splits()`

#### `StratifiedGroupKFold`

K-fold that keeps every group inside a single fold AND keeps the class ratio roughly constant per fold. Groups are assigned round-robin, largest group first, choosing the bucket whose class mix is furthest from the global mix — a greedy stratification, not sklearn's exact solver (the difference is documented in algorithms.md).

```spid3r
StratifiedGroupKFold(n_splits: int = 5)
```

Methods beyond the estimator protocol:

- `split(rows)`
- `get_n_splits()`

#### `GridSearchCV`

Extends `BaseEstimator`.

Exhaustive search over a parameter grid.

```spid3r
GridSearchCV(estimator, param_grid: map, cv: int = 5, scoring = null,
           refit: bool = true)
```

Methods beyond the estimator protocol:

- `family()`

#### `RandomizedSearchCV`

Extends `BaseEstimator`.

Random sampling from parameter distributions.

```spid3r
RandomizedSearchCV(estimator, param_distributions: map, n_iter: int = 10, cv: int = 5,
           scoring = null, refit: bool = true, random_state = null)
```

Methods beyond the estimator protocol:

- `family()`

#### `HalvingRandomSearchCV`

Extends `BaseEstimator`.

Successive halving over RANDOMLY SAMPLED candidates: draws `n_candidates` combinations from the parameter distributions, then runs the same halving loop as `HalvingGridSearchCV` (many candidates on a small budget, survivors get a growing budget).

```spid3r
HalvingRandomSearchCV(estimator, param_distributions: map, n_candidates: int = 30,
           cv: int = 3, scoring = null, factor: int = 3,
           min_resources: float = 0.3, max_resources: float = 1.0,
           refit: bool = true, random_state = null)
```

Methods beyond the estimator protocol:

- `family()`

#### `HalvingGridSearchCV`

Extends `BaseEstimator`.

Successive halving: evaluate many candidates on a small budget, keep the best fraction, and grow the budget for the survivors.

```spid3r
HalvingGridSearchCV(estimator, param_grid: map, cv: int = 3, scoring = null,
           factor: int = 3, min_resources: float = 0.3,
           max_resources: float = 1.0, refit: bool = true,
           random_state = null)
```

Methods beyond the estimator protocol:

- `family()`

#### `BayesianSearchCV`

Extends `BaseEstimator`.

Sequential model-based search over continuous ranges. A small random design is followed by expected-improvement-style proposals scored by a Gaussian-process surrogate. With a handful of parameters and a limited budget this is a genuine, if compact, Bayesian optimiser.

```spid3r
BayesianSearchCV(estimator, search_space: map, n_iter: int = 20, cv: int = 3,
           scoring = null, n_random: int = 5, refit: bool = true,
           random_state = null)
```

Methods beyond the estimator protocol:

- `family()`

### Functions

```spid3r
ml.train_test_split(X, y = null, test_size: float = 0.25,
                           shuffle: bool = true, random_state = null) -> map
```

Split `X` / `y` into train and test subsets. Returns `map("X_train","X_test","y_train","y_test","train_index","test_index")`.

```spid3r
ml.stratified_split(X, y, test_size: float = 0.25,
                           random_state = null) -> map
```

Class-balanced train/test split.

```spid3r
ml.group_split(X, y, groups: list, test_size: float = 0.25,
                      random_state = null) -> map
```

Split so that no group appears in both sides.

```spid3r
ml.time_series_split(X, y = null, n_splits: int = 5,
                            test_size = null) -> list
```

Expanding-window splits for ordered data: every fold trains on the past and tests on the immediately following block.

```spid3r
ml.train_validation_test_split(X, y = null, test_size: float = 0.2,
                                      val_size: float = 0.2,
                                      random_state = null) -> map
```

Three-way split with an explicit validation fraction.

```spid3r
ml.labels_at_list(a, idx: list) -> list
```

Values of a 1-D array at the given row indices.

```spid3r
ml.list_of_values(a) -> list
```

A 1-D array as a plain list.

```spid3r
ml.combinations(n: int, k: int) -> list
```

All `k`-subsets of `0..n-1`, in lexicographic order.

```spid3r
ml.stratified_group_rows(y, groups: list) -> list
```

Helper for `StratifiedGroupKFold.split`: zip row labels and groups into the row maps it expects.

```spid3r
ml.score_estimator(est, X, y, scoring) -> float
```

Apply a scorer: a metric name, or a function value `fn(y_true, y_pred)`. All named scorers are "higher is better"; a callable is taken at face value (return a negated error yourself if you want "higher is better"). A callable cannot be persisted — save_model refuses it, like any closure.

```spid3r
ml.proba_column(P, c: int)
```

One column of a probability matrix as a 1-D array.

```spid3r
ml.default_scoring(est, y) -> string
```

The scorer implied by an estimator kind when none is given.

```spid3r
ml.cross_val_score(est, X, y = null, cv = 5, scoring = null,
                          groups = null) -> list
```

Fit on each training fold, score on each test fold; returns the score list.

```spid3r
ml.cross_validate(est, X, y = null, cv = 5, scoring = null,
                         groups = null) -> map
```

Cross-validation returning both the scores and per-fold timings. Cross-validation returning both the scores and per-fold timings. `scoring` may be a single metric (name or callable) or a LIST of them. With a list, one fit per fold scores every metric; the top-level `test_score` / `mean` / `std` describe the FIRST metric (backward compatible), and `per_metric` carries `<name>_scores`, `<name>_mean`, `<name>_std` for all of them. Callables are named `callable_1`, `callable_2`, … in the report.

```spid3r
ml.cross_val_predict(est, X, y = null, cv = 5, method: string = "predict",
                            groups = null)
```

Out-of-fold predictions, useful for stacking and residual analysis. `method` selects what each fold's fitted clone produces: - `"predict"` (default): class labels or values, returned as a 1-D NDArray; - `"predict_proba"`: (n, k) matrix whose columns are aligned to the sorted unique labels of `y` — folds that never saw a class emit 0.0 in that column (this is what enables hand-rolled OOF stacking and calibration); - `"decision_function"`: 1-D margins.

```spid3r
ml.unique_labels_sorted(xs: list) -> list
```

Sorted unique labels of a plain list (`u.unique_floats` already sorts).

```spid3r
ml.permutation_test_score(est, X, y, cv = 5, scoring = null,
                                 groups = null, n_permutations: int = 100,
                                 random_state = null) -> map
```

Permutation significance test: compares the true cross-validated score against the score distribution under shuffled labels. Returns a map: - `score` — the real mean CV score; - `pvalue` — (1 + #{permuted mean >= score}) / (1 + n_permutations); - `permutation_scores` — the per-permutation means; - `null_mean`, `null_std` — their distribution. A small pvalue means the model genuinely uses the label structure.

```spid3r
ml.resolve_folds(cv, n: int, y = null, groups = null) -> list
```

Normalise a `cv` argument into a list of fold maps.

```spid3r
ml.mean_of(xs: list) -> float
```

Arithmetic mean of a list of floats.

```spid3r
ml.seed_for(i: int) -> int
```

Deterministic seed derived from an integer.

```spid3r
ml.std_of(xs: list) -> float
```

Population standard deviation of a list of floats.

```spid3r
ml.grid_combinations(grid: map) -> list
```

Cartesian product of a parameter grid.

```spid3r
ml.param_key(m: map) -> string
```

Stable identifier for a parameter combination (keys *and* values).

```spid3r
ml.sample_param(spec, rng)
```

Draw one value from a parameter distribution. A distribution may be a plain list (uniform choice), a `map("low", .., "high", ..)` for a continuous range, or a `map("low", .., "high", .., "int", true)` for an integer range.

```spid3r
ml.vectorise(combo: map, keys: list) -> list
```

Numeric encoding of a parameter combination (numeric ranges only).

```spid3r
ml.propose_bayes(space: map, keys: list, xs: list, ys: list, rng) -> map
```

Propose the next point by maximising an expected-improvement proxy over a random candidate pool scored by a squared-exponential kernel regressor.

```spid3r
ml.gp_predict(xs: list, ys: list, vec: list) -> float
```

Kernel-weighted mean prediction.

```spid3r
ml.gp_sigma(xs: list, vec: list) -> float
```

Kernel-weighted predictive standard deviation.

```spid3r
ml.dist2(a: list, b: list) -> float
```

Squared Euclidean distance between two vectors.

```spid3r
ml.learning_curve(est, X, y = null, cv: int = 5,
                         train_sizes = null, scoring = null) -> map
```

Training and validation scores as the training set grows.

```spid3r
ml.validation_curve(est, X, y, param_name: string, param_range: list,
                           cv: int = 5, scoring = null) -> map
```

Score as a function of one hyper-parameter.

```spid3r
ml.compare_models(estimators: list, X, y = null, cv: int = 5,
                         scoring = null) -> list
```

Cross-validated comparison of several estimators on the same folds.

```spid3r
ml.nested_cross_validate(search, X, y, outer_cv: int = 5,
                                inner_cv: int = 3, scoring = null) -> map
```

Nested cross-validation: the inner loop tunes, the outer loop estimates the generalisation error of the whole tuning procedure.

## Metrics

`ml/metrics` — classification, regression and clustering scores.

### Functions

```spid3r
ml.labels_of(y, who: string) -> list
```

Labels of an array-like as a plain float list.

```spid3r
ml.label_pair(who: string, y_true, y_pred) -> map
```

Pair of label lists with a length check.

```spid3r
ml.confusion_table(a: list, b: list, classes: list) -> list
```

Confusion matrix as a list-of-lists of counts, given an explicit label set.

```spid3r
ml.labels_union(a: list, b: list) -> list
```

Union of the labels present in both vectors, sorted ascending.

```spid3r
ml.confusion_matrix(y_true, y_pred, labels = null)
```

Confusion matrix. Rows are true labels, columns predicted labels. `labels` fixes the class order; when null it is inferred from the data.

```spid3r
ml.unique_labels(y) -> list
```

Sorted class labels present in y_true.

```spid3r
ml.per_class_counts(y_true, y_pred, labels = null) -> map
```

Per-class true positives, false positives, false negatives, support.

```spid3r
ml.accuracy_score(y_true, y_pred) -> float
```

Fraction of correct predictions.

```spid3r
ml.accuracy(y_true, y_pred) -> float
```

```spid3r
ml.zero_one_loss(y_true, y_pred) -> float
```

1 - accuracy.

```spid3r
ml.balanced_accuracy_score(y_true, y_pred) -> float
```

Accuracy re-weighted so that each class contributes equally.

```spid3r
ml.balanced_accuracy(y_true, y_pred) -> float
```

```spid3r
ml.sensitivity_score(y_true, y_pred, pos_label: float = 1.0) -> float
```

Sensitivity == recall of the positive class.

```spid3r
ml.specificity_score(y_true, y_pred, pos_label: float = 1.0) -> float
```

Specificity = TN / (TN + FP) for the given positive label.

```spid3r
ml.precision_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0) -> float
```

Precision with sklearn-compatible averaging. `average` is "binary", "micro", "macro", "weighted" or "samples"; the last one needs a 2-D binary indicator matrix (samples x labels).

```spid3r
ml.recall_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0) -> float
```

Recall with sklearn-compatible averaging.

```spid3r
ml.f1_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0) -> float
```

F1 = harmonic mean of precision and recall.

```spid3r
ml.fbeta_score(y_true, y_pred, beta: float = 1.0, average: string = "binary", pos_label: float = 1.0) -> float
```

F-beta: beta > 1 weights recall, beta < 1 weights precision.

```spid3r
ml.classification_metrics(y_true, y_pred, labels = null) -> map
```

Per-class precision / recall / f1 / support, plus the macro and weighted averages — the structured form of `classification_report`.

```spid3r
ml.classification_report(y_true, y_pred, labels = null) -> string
```

Human readable report string.

```spid3r
ml.matthews_corrcoef(y_true, y_pred) -> float
```

Matthews correlation coefficient, in [-1, 1].

```spid3r
ml.mcc(y_true, y_pred) -> float
```

```spid3r
ml.cohen_kappa_score(y_true, y_pred, weights: string = "none") -> float
```

Cohen's kappa: agreement corrected for chance.

```spid3r
ml.kappa(y_true, y_pred) -> float
```

```spid3r
ml.roc_auc_binary(y_true, y_score, pos_label: float = 1.0) -> float
```

ROC AUC via the rank (Mann-Whitney) formula. Binary only. `pos_label` selects which class counts as positive.

```spid3r
ml.roc_auc_score(y_true, y_score, average: string = "macro")
```

ROC AUC for binary (1-D scores) or multiclass (2-D scores) problems. Multiclass uses one-vs-rest; `average` is "macro" or "weighted".

```spid3r
ml.auc(y_true, y_score)
```

```spid3r
ml.roc_curve(y_true, y_score, pos_label: float = 1.0) -> map
```

ROC curve: false positive rate, true positive rate and thresholds.

```spid3r
ml.precision_recall_curve(y_true, y_score, pos_label: float = 1.0) -> map
```

Precision-recall curve.

```spid3r
ml.average_precision_score(y_true, y_score, pos_label: float = 1.0) -> float
```

Area under the precision-recall curve (step-wise, average precision).

```spid3r
ml.pr_auc(y_true, y_score) -> float
```

```spid3r
ml.log_loss(y_true, y_prob) -> float
```

Log loss (cross entropy). y_prob is 1-D for binary or 2-D for multiclass.

```spid3r
ml.cross_entropy(y_true, y_prob) -> float
```

```spid3r
ml.brier_score_loss(y_true, y_prob, pos_label: float = 1.0) -> float
```

Brier score (mean squared error of probabilities).

```spid3r
ml.top_k_accuracy_score(y_true, scores, k: int = 1, labels = null) -> float
```

Top-k accuracy: a prediction counts as correct when the true label is among the k highest-scoring classes.

```spid3r
ml.mean_absolute_error(y_true, y_pred) -> float
```

```spid3r
ml.mae(y_true, y_pred) -> float
```

```spid3r
ml.mean_squared_error(y_true, y_pred) -> float
```

```spid3r
ml.mse(y_true, y_pred) -> float
```

```spid3r
ml.root_mean_squared_error(y_true, y_pred) -> float
```

```spid3r
ml.rmse(y_true, y_pred) -> float
```

```spid3r
ml.r2_score(y_true, y_pred) -> float
```

R^2 (coefficient of determination).

```spid3r
ml.r2(y_true, y_pred) -> float
```

```spid3r
ml.adjusted_r2_score(y_true, y_pred, n_features: int) -> float
```

Adjusted R^2 penalising the number of predictors.

```spid3r
ml.mean_absolute_percentage_error(y_true, y_pred) -> float
```

Mean absolute percentage error, in percent.

```spid3r
ml.mape(y_true, y_pred) -> float
```

```spid3r
ml.mean_squared_log_error(y_true, y_pred) -> float
```

Mean squared logarithmic error.

```spid3r
ml.msle(y_true, y_pred) -> float
```

```spid3r
ml.median_absolute_error(y_true, y_pred) -> float
```

Median of the absolute errors.

```spid3r
ml.medae(y_true, y_pred) -> float
```

```spid3r
ml.median_of(xs: list) -> float
```

Median of a list of floats.

```spid3r
ml.max_error(y_true, y_pred) -> float
```

Largest absolute residual.

```spid3r
ml.explained_variance_score(y_true, y_pred) -> float
```

Fraction of variance explained: 1 - Var(residual)/Var(y_true).

```spid3r
ml.mean_poisson_deviance(y_true, y_pred) -> float
```

Mean Poisson deviance — useful for count regression.

```spid3r
ml.silhouette_score(X, labels, metric: string = "euclidean") -> float
```

Mean silhouette coefficient over all samples, using Euclidean distance.

```spid3r
ml.silhouette(X, labels) -> float
```

```spid3r
ml.silhouette_samples(X, labels) -> list
```

Silhouette coefficient for every sample.

```spid3r
ml.cluster_centroids(X, labels)
```

Cluster centroids (n_clusters x n_features) from labels.

```spid3r
ml.davies_bouldin_score(X, labels) -> float
```

Davies-Bouldin index (lower is better).

```spid3r
ml.calinski_harabasz_score(X, labels) -> float
```

Calinski-Harabasz index (higher is better).

```spid3r
ml.rand_score(labels_true, labels_pred) -> float
```

Rand index between two labellings.

```spid3r
ml.adjusted_rand_score(labels_true, labels_pred) -> float
```

Adjusted Rand index (chance corrected).

```spid3r
ml.adjusted_rand_index(labels_true, labels_pred) -> float
```

```spid3r
ml.mutual_info_score(labels_true, labels_pred) -> float
```

Mutual information between two labellings (nats).

```spid3r
ml.normalized_mutual_info_score(labels_true, labels_pred, average_method: string = "arithmetic") -> float
```

Normalised mutual information, in [0, 1].

```spid3r
ml.nmi(labels_true, labels_pred) -> float
```

```spid3r
ml.homogeneity_score(labels_true, labels_pred) -> float
```

Homogeneity: each cluster contains only members of a single class.

```spid3r
ml.completeness_score(labels_true, labels_pred) -> float
```

Completeness: all members of a class are in the same cluster.

```spid3r
ml.v_measure_score(labels_true, labels_pred, beta: float = 1.0) -> float
```

Harmonic mean of homogeneity and completeness.

```spid3r
ml.fowlkes_mallows_score(labels_true, labels_pred) -> float
```

Fowlkes-Mallows index.

```spid3r
ml.multioutput_accuracy_score(Y_true, Y_pred) -> float
```

Accuracy computed independently per output column and averaged.

```spid3r
ml.calibration_curve(y_true, y_prob, n_bins: int = 5, strategy: string = "uniform") -> map
```

Reliability data for a probability classifier: bin the predicted probabilities, then report the mean predicted probability and the observed positive fraction per bin. `strategy` is `"uniform"` (equal-width bins) or `"quantile"` (equal-count bins). Returns a map with keys `prob_true`, `prob_pred` (both float lists, one entry per non-empty bin) and `bin_edges` (float list of length n_bins + 1 — the bin boundaries actually used). Works with `plot_calibration`-style figures by plotting `prob_pred` against `prob_true`; the diagonal is perfect calibration.

```spid3r
ml.hamming_loss(y_true, y_pred) -> float
```

Fraction of labels that differ. For single-label classification this is `1 - accuracy_score`; for a 2-D indicator matrix it is the fraction of differing cells over all samples x labels (sklearn's multilabel form).

```spid3r
ml.jaccard_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0, labels = null) -> float
```

Jaccard similarity of the label sets. With the default `average = "binary"` and `pos_label`, a single TP/(TP+FP+FN) score. `"macro"` / `"weighted"` average the per-class Jaccard (zero-division classes contribute 0, matching sklearn); `"micro"` pools the counts.

```spid3r
ml.hinge_loss(y_true, pred_decision, labels = null) -> float
```

Binary hinge loss. `y_true` holds the two class labels; `pred_decision` holds margin-style scores (positive = second label). With `labels = null` the two labels are taken from the sorted unique values of `y_true` and mapped to {-1, +1}; pass `labels = list(lo, hi)` to control the mapping. Multiclass hinge is not provided — see limitations.md.

```spid3r
ml.mean_gamma_deviance(y_true, y_pred) -> float
```

Mean Gamma deviance: `2 * mean( ln(mu / y) + y / mu - 1 )` with `mu = y_pred`. Strictly positive on both sides — zeros throw, matching the honest positivity requirement of the Gamma family.

```spid3r
ml.cosine_similarity(X1, X2 = null)
```

Cosine similarity matrix. `X1` / `X2` are 1-D vectors or 2-D NDArrays (rows are samples); a 1-D input is treated as a single row. Returns an (n1, n2) NDArray; zero rows map to similarity 0 (sklearn's convention).

```spid3r
ml.paired_distances(X1, X2, metric: string = "euclidean") -> list
```

Element-wise distances between corresponding rows of `X1` and `X2` (paired, not the cross matrix). `metric` is `"euclidean"`, `"manhattan"`, `"cosine"` or `"chebyshev"`.

## Anomaly detection

`ml/anomaly` — outlier and novelty detectors.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `IsolationForest` | `BaseOutlierDetector` | `n_estimators=100, max_samples=null, contamination=0.1, random_state=null` |
| `LocalOutlierFactor` | `BaseOutlierDetector` | `n_neighbors=20, contamination=0.1, metric="euclidean"` |
| `OneClassSVM` | `BaseOutlierDetector` | `nu=0.5, kernel="rbf", gamma=null, degree=3, coef0=0.0, tol=1.0e-3, max_iter=200, contamination=0.1, random_state=null` |
| `EllipticEnvelope` | `BaseOutlierDetector` | `contamination=0.1, support_fraction=null, random_state=null` |
| `HBOS` | `BaseOutlierDetector` | `n_bins=10, alpha=0.1, contamination=0.1` |
| `COPOD` | `BaseOutlierDetector` | `contamination=0.1` |
| `ECOD` | `BaseOutlierDetector` | `contamination=0.1` |
| `MahalanobisDetector` | `BaseOutlierDetector` | `robust=true, contamination=0.1` |
| `KNNOutlierDetector` | `BaseOutlierDetector` | `n_neighbors=5, metric="euclidean", contamination=0.1` |
| `ZScoreDetector` | `BaseOutlierDetector` | `contamination=0.1` |

#### `IsolationForest`

Extends `BaseOutlierDetector`.

Isolation forest: anomalies are isolated by fewer random splits.

```spid3r
IsolationForest(n_estimators: int = 100, max_samples = null, contamination = 0.1,
           random_state = null)
```

Methods beyond the estimator protocol:

- `score_samples(X)`

#### `LocalOutlierFactor`

Extends `BaseOutlierDetector`.

Local outlier factor: the ratio of a point's local density to its neighbours' densities.

```spid3r
LocalOutlierFactor(n_neighbors: int = 20, contamination = 0.1, metric: string = "euclidean")
```

#### `OneClassSVM`

Extends `BaseOutlierDetector`.

One-class SVM with an RBF kernel, solved by SMO on the dual.

```spid3r
OneClassSVM(nu: float = 0.5, kernel: string = "rbf", gamma = null,
           degree: int = 3, coef0: float = 0.0, tol: float = 1.0e-3,
           max_iter: int = 200, contamination = 0.1, random_state = null)
```

#### `EllipticEnvelope`

Extends `BaseOutlierDetector`.

Robust Gaussian envelope estimated with a FAST-MCD style concentration step.

```spid3r
EllipticEnvelope(contamination = 0.1, support_fraction = null, random_state = null)
```

#### `HBOS`

Extends `BaseOutlierDetector`.

Histogram-based outlier score: the sum of negative log-densities per feature.

```spid3r
HBOS(n_bins: int = 10, alpha: float = 0.1, contamination = 0.1)
```

#### `COPOD`

Extends `BaseOutlierDetector`.

Copula-based outlier detection: tail probabilities of the empirical copula.

```spid3r
COPOD(contamination = 0.1)
```

#### `ECOD`

Extends `BaseOutlierDetector`.

Empirical-CDF outlier detection with a skewness-aware tail choice.

```spid3r
ECOD(contamination = 0.1)
```

#### `MahalanobisDetector`

Extends `BaseOutlierDetector`.

Mahalanobis distance from the (robust or classical) mean.

```spid3r
MahalanobisDetector(robust: bool = true, contamination = 0.1)
```

#### `KNNOutlierDetector`

Extends `BaseOutlierDetector`.

Distance to the k-th nearest neighbour (a simple, inductive density score).

```spid3r
KNNOutlierDetector(n_neighbors: int = 5, metric: string = "euclidean", contamination = 0.1)
```

#### `ZScoreDetector`

Extends `BaseOutlierDetector`.

Per-feature z-score outlier detector: a row's raw score is the LARGEST absolute z across its features, so a single extreme coordinate flags the row. `contamination` sets the fraction of training rows labeled -1 (the highest scores), matching the other detectors. Honest limitation, documented: per-feature z-scores assume roughly Gaussian marginals and miss outliers that are only visible in feature *combinations* — use IsolationForest or COPOD for that.

```spid3r
ZScoreDetector(contamination: float = 0.1)
```

Methods beyond the estimator protocol:

- `score_samples(X)`

### Functions

```spid3r
ml.quantile_sorted(sorted: list, q: float) -> float
```

Linear-interpolated quantile of an already sorted list.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.quantile(xs: list, q: float) -> float
```

Quantile of an unsorted list (copies before sorting).

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.contamination_threshold(scores: list, contamination: float) -> float
```

The `contamination` quantile of a score list.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.contamination_threshold_low(scores: list, contamination: float) -> float
```

Cut point for scores where **larger means more normal**. Returns the `contamination` quantile measured from the bottom, so that `contamination` of the training samples fall below it.  This is the mirror image of [`contamination_threshold`], which is for scores where larger means more anomalous.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.skewness(xs: list) -> float
```

Third standardised moment of a list.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.ecdf(sorted: list, v: float) -> float
```

Empirical CDF of a sorted column, evaluated at `v`.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.itree_build(X, limit: int, rng)
```

Build one isolation tree over `X`.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.itree_path(node: map, row: list, depth: int) -> float
```

Path length of one point in an isolation tree.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.average_path_length(n: int) -> float
```

`c(n)`: the average path length of an unsuccessful BST search.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.cov_of(X, mean: list)
```

Plain (non-robust) covariance of a centred matrix.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.list_of(a)
```

A 1-D array as a plain list.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.copod_tails(sorted_columns: list, n: int, vals: list) -> map
```

Per-dimension negative log tail probabilities of one sample. Returns `map("l", left, "r", right)` where `left[d] = -log(U_d(x_d))` and `right[d] = -log(1 - U_d(x_d) + 1/n)`; `U_d` is the empirical CDF of column `d`.  A sample far in the *upper* tail of a column therefore has a large `right` entry and a near-zero `left` entry, which is exactly why both tails must be considered.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.copod_score(sorted_columns: list, skews: list, n: int, vals: list) -> float
```

Skewness-corrected COPOD aggregate. For a column with positive skew the left tail is the heavy one, so `L` is attributed to the "left" aggregate and `R` to the "right" one; negative skew swaps them.  The three reported aggregates are the left sum, the right sum and their average, and COPOD takes the largest (an outlier only has to be extreme on one side).

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.ecod_score(sorted_columns: list, skews: list, n: int, vals: list) -> float
```

Skewness-corrected ECOD aggregate: the larger of the two tail sums.

*Module helper — call it through the module alias (`ml.anomaly`), it is not re-exported by `ml/lib`.*

```spid3r
ml.compare_detectors(detectors: list, X) -> list
```

Run several detectors on the same data and report agreement.

## Pipelines

`ml/pipeline` — composition, caching, column routing.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `Pipeline` | `BaseEstimator` | `steps, memory=null, verbose=false` |
| `FeatureUnion` | `BaseTransformer` | `transformers, transformer_weights=null` |
| `ColumnTransformer` | `BaseTransformer` | `transformers, remainder="drop"` |
| `LambdaTransformer` | `BaseTransformer` | `func, inverse=null, label="lambda"` |
| `CachedTransformer` | `BaseTransformer` | `transformer, store=null` |

#### `Pipeline`

Extends `BaseEstimator`.

Chain of transformers followed by an optional final estimator.

```spid3r
Pipeline(steps: list, memory = null, verbose: bool = false)
```

Methods beyond the estimator protocol:

- `named_steps()`
- `step(name)`
- `final_estimator()`
- `family()`
- `is_predictor()`
- `cache_info()`
- `clear_cache()`
- `transform_upto(X, upto)`
- `predict_log_proba(X)`
- `inverse_transform(X)`
- `get_feature_names_out(input_features=null)`
- `describe()`
- `validate(X=null)`
- `to_params()`

#### `FeatureUnion`

Extends `BaseTransformer`.

Apply several transformers to the same input and concatenate the results.

```spid3r
FeatureUnion(transformers: list, transformer_weights = null)
```

Methods beyond the estimator protocol:

- `named_transformers()`
- `get_feature_names_out(input_features=null)`
- `describe()`

#### `ColumnTransformer`

Extends `BaseTransformer`.

Apply different transformers to different column subsets. `transformers` is a list of `map("name", ..., "est", ..., "columns", <list>)` where `columns` holds integer column indices (or `null` for all columns). `remainder` is `"drop"` (default) or `"passthrough"`.

```spid3r
ColumnTransformer(transformers: list, remainder: string = "drop")
```

Methods beyond the estimator protocol:

- `named_transformers()`
- `get_feature_names_out(input_features=null)`
- `describe()`

#### `LambdaTransformer`

Extends `BaseTransformer`.

Wrap a plain function as a transformer. `func` receives an NDArray and must return something `check_X` accepts; `inverse` is optional and only needed for `inverse_transform`.

```spid3r
LambdaTransformer(func, inverse = null, label: string = "lambda")
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`
- `describe()`

#### `CachedTransformer`

Extends `BaseTransformer`.

Cache `transform` results keyed by a hash of the input. The cache is advisory: a hash collision would return a stale block, so it is meant for repeated transforms of the *same* array (e.g. during a search), not as a correctness mechanism.

```spid3r
CachedTransformer(transformer, store = null)
```

Methods beyond the estimator protocol:

- `inverse_transform(X)`
- `get_feature_names_out(input_features=null)`
- `cache_info()`
- `clear_cache()`
- `describe()`

### Functions

```spid3r
ml.value_str(v) -> string
```

Canonical one-line rendering of an arbitrary parameter value. Used to build cache keys and human readable descriptions, so it must be stable across runs (maps are emitted with sorted keys).

*Module helper — call it through the module alias (`ml.pipeline`), it is not re-exported by `ml/lib`.*

```spid3r
ml.param_signature(est) -> string
```

Deterministic signature of an estimator's hyper-parameters.

*Module helper — call it through the module alias (`ml.pipeline`), it is not re-exported by `ml/lib`.*

```spid3r
ml.array_hash(X) -> int
```

31-bit fingerprint of an array's contents (used for cache keys). This is a hash, not a checksum: a collision would silently reuse a cached transform, so the modulus is kept prime and the multiplier odd, and the cache is documented as advisory.

*Module helper — call it through the module alias (`ml.pipeline`), it is not re-exported by `ml/lib`.*

```spid3r
ml.step_index(entries: list, name: string) -> int
```

Index of a step by name, or -1.

*Module helper — call it through the module alias (`ml.pipeline`), it is not re-exported by `ml/lib`.*

```spid3r
ml.nested_get_params(entries: list) -> map
```

Flattened `name__param` view of a list of step entries.

*Module helper — call it through the module alias (`ml.pipeline`), it is not re-exported by `ml/lib`.*

```spid3r
ml.apply_nested_params(entries: list, params: map, who: string) -> list
```

Route `name__param` keys into the matching step; return the leftover keys. Throws when a step name is unknown, so a typo in a search grid cannot be silently ignored.

*Module helper — call it through the module alias (`ml.pipeline`), it is not re-exported by `ml/lib`.*

```spid3r
ml.check_steps(entries: list, who: string) -> bool
```

Reject malformed step lists early with an actionable message.

*Module helper — call it through the module alias (`ml.pipeline`), it is not re-exported by `ml/lib`.*

```spid3r
ml.pipe_check_X(who: string, X)
```

Dimensionality check that tolerates missing values. A pipeline deliberately does **not** reject NaNs up front: the first step is often an imputer, and rejecting early would make leakage-safe imputation impossible.  Every concrete step still validates its own input, so a pipeline without an imputer fails with the scaler's own message.

```spid3r
ml.pipeline_from_params(desc: map, registry: map) -> Pipeline
```

Rebuild a pipeline from `to_params()` output. `registry` maps a class name to a zero-argument factory.  Nothing in the description is executed; unknown classes raise instead of being guessed.

```spid3r
ml.make_pipeline(estimators: list, memory = null, verbose: bool = false) -> Pipeline
```

Build a pipeline from a bare list of estimators, naming them after their classes (and appending an index when a class repeats).

```spid3r
ml.make_transformer_pipeline(transformers: list, memory = null) -> Pipeline
```

Build a transformer-only pipeline (no final estimator).

```spid3r
ml.make_union(transformers: list, weights = null) -> FeatureUnion
```

Convenience constructor for a FeatureUnion.

```spid3r
ml.make_column_transformer(specs: list, remainder: string = "drop") -> ColumnTransformer
```

Convenience constructor taking `list(name, estimator, columns)` triples.

```spid3r
ml.fit_and_evaluate(pipeline, X_train, y_train, X_test, y_test, scoring = null) -> map
```

End-to-end helper: fit `pipeline` on a train split and report the held-out score in one call.  Keeps the leakage-safe ordering explicit.

```spid3r
ml.pipeline_summary(pipeline) -> string
```

Human readable one-line summary of a fitted pipeline.

## Explainability

`ml/explain` — importance, SHAP, LIME, partial dependence.

### Functions

```spid3r
ml.model_values(est, X, class_index: int = -1) -> list
```

Evaluate a model on `X` and return a plain list of floats. Classifiers contribute their probability for `class_index` (the last class by default, i.e. the positive class for a binary problem); regressors contribute their prediction.

*Module helper — call it through the module alias (`ml.explain`), it is not re-exported by `ml/lib`.*

```spid3r
ml.default_names(d: int) -> list
```

Default feature names: `f0 .. f(d-1)`.

```spid3r
ml.feature_importance(est, feature_names = null) -> list
```

Ranked feature importance of a fitted model. Tries `feature_importances_` first (tree ensembles), then `coef_` (linear models, summed over classes for multiclass).  Returns an empty list when the model exposes neither — use `permutation_importance` in that case.

```spid3r
ml.permutation_importance(est, X, y, scoring = null, n_repeats: int = 5,
                                random_state = null, feature_names = null) -> map
```

Permutation importance — model-agnostic, measured in score units. Thin wrapper over `feature.permutation_importance` that adds ranked output.

```spid3r
ml.shap_values(est, X, background = null, max_features: int = 10,
                      n_samples: int = 100, random_state = null) -> map
```

Shapley values for one instance or a whole matrix. Two regimes, both documented in the output as `exact`: * `d <= max_features` — every coalition is enumerated, so the result is the exact Shapley value under the interventional conditional expectation. Cost: `2**d` model evaluations per row. * `d > max_features` — permutation sampling: `n_samples` random orderings, each contributing `f(x_{S+f}) - f(x_S)`.  Cost: `n_samples * d` evaluations per row.  Unbiased but noisy. Returns `map("values", <list of list>, "base_value", <float>, "feature_names", <list>, "exact", <bool>)`.

```spid3r
ml.shap_explanation(est, x, background = null, max_features: int = 10,
                           random_state = null) -> map
```

Shapley values of a single instance, as a ranked list of contributions.

```spid3r
ml.lime_explain(est, x, background = null, n_samples: int = 500,
                       kernel_width: float = 0.75, ridge_alpha: float = 1.0,
                       random_state = null) -> map
```

Local surrogate explanation (LIME). Samples a binary neighbourhood around `x`, weights the samples by an exponential kernel on the Hamming distance, and fits a weighted ridge regression of the model output on the binary mask.  The ridge coefficients are the reported local importances.

```spid3r
ml.partial_dependence(est, X, feature: int, grid_size: int = 20,
                            ice: bool = true, max_ice_rows: int = 100) -> map
```

Partial dependence of the model output on one feature. `map("grid", <list>, "average", <list>, "ice", <NDArray n x grid>, "feature", <name>)`

```spid3r
ml.ice_curves(est, X, feature: int, grid_size: int = 20,
                     max_curves: int = 50) -> NDArray
```

Individual conditional expectation curves, one row per sample.

```spid3r
ml.partial_dependence_2d(est, X, f1: int, f2: int, grid_size: int = 15) -> map
```

Two-feature partial dependence surface.

```spid3r
ml.decision_boundary_2d(est, X, features = null, resolution: int = 40) -> map
```

Prediction labels on a 2-D grid — useful for plotting a decision boundary.

```spid3r
ml.feature_contribution(est, x, feature_names = null) -> any
```

Exact per-instance contribution for linear models: `coef * x` (centred). Returns `null` when the model has no `coef_`.

```spid3r
ml.explain_prediction(est, x, background = null, max_features: int = 10,
                            prefer_linear: bool = true, random_state = null) -> map
```

Explain one prediction, choosing the best method for the model. Exact Shapley values are used when the model has at most `max_features` inputs, otherwise LIME; linear models with a `coef_` use the exact contribution decomposition when `prefer_linear` is true.

```spid3r
ml.model_inspection(est) -> map
```

Structural report about a fitted model — no data needed.

```spid3r
ml.compare_local_methods(est, x, background = null, random_state = null) -> map
```

Compare the explanations produced by SHAP and LIME on the same instance. Divergence between the two rankings is the honest signal that the local explanation is not trustworthy.

## Persistence

`ml/persistence` — versioned text model format.

### Functions

```spid3r
ml.hash_lines(lines: list) -> int
```

Rolling 31-bit hash of a list of strings.

*Module helper — call it through the module alias (`ml.persistence`), it is not re-exported by `ml/lib`.*

```spid3r
ml.serialisable_params(est) -> map
```

Hyper-parameters worth writing to disk. Two groups are dropped because they are already represented elsewhere: nested `step__param` aliases (they duplicate the step's own parameters) and the structural lists (`steps`, `transformers`, `memory`), which live in the fitted state and would otherwise be decoded twice.

*Module helper — call it through the module alias (`ml.persistence`), it is not re-exported by `ml/lib`.*

```spid3r
ml.encode_value(v, out: list)
```

Append the encoding of `v` to `out` (one or more lines).

*Module helper — call it through the module alias (`ml.persistence`), it is not re-exported by `ml/lib`.*

```spid3r
ml.decode_value(st: map, registry: map)
```

Decode the value whose encoding starts at the cursor.

*Module helper — call it through the module alias (`ml.persistence`), it is not re-exported by `ml/lib`.*

```spid3r
ml.default_registry() -> map
```

Registry covering every concrete estimator in the package. Pass it to `load_model` (or extend a copy with your own classes).  Keeping the list explicit is what makes loading safe: a file can only ever name a class that appears here.

```spid3r
ml.model_to_text(est, meta = null) -> string
```

Serialise an estimator to the text format.

```spid3r
ml.model_from_text(text: string, registry = null) -> any
```

Rebuild an estimator from the text format.

```spid3r
ml.save_model(est, path: string, meta = null) -> map
```

Write an estimator to `path`. Returns `map("path", ..., "bytes", ..., "checksum", ..., "kind", ...)`.

```spid3r
ml.load_model(path: string, registry = null) -> any
```

Read an estimator back from `path`.

```spid3r
ml.export_model(est, path: string, meta = null) -> string
```

Alias of [`save_model`] that returns only the path.

```spid3r
ml.import_model(path: string, registry = null) -> any
```

Alias of [`load_model`].

```spid3r
ml.model_metadata(path: string) -> map
```

Header of a model file, without decoding the payload.

```spid3r
ml.check_compatibility(path: string) -> map
```

Verify that a file can be read by this build, without building the model. Returns `map("ok", <bool>, "reason", <string>, "format_version", ...)`.

```spid3r
ml.inspect_model_file(path: string) -> map
```

Inspect a saved model's class, parameters and metadata without rebuilding it.

```spid3r
ml.verify_roundtrip(est, X, path = "model_roundtrip.tmp") -> map
```

Round-trip an estimator through the serialiser and compare predictions. A convenient self-test: it proves the saved state is sufficient to reproduce the model's output.

## Neural

`ml/neural` — a character-level transformer trained from scratch.

### Classes

| Class | Base | Constructor |
|---|---|---|
| `CharTokenizer` | — | `unk="?"` |
| `CausalSelfAttention` | — | `d_model, n_heads, seed=0` |
| `GPTBlock` | — | `d_model, n_heads, seed=0` |
| `GPT` | `BaseEstimator` | `d_model=32, n_heads=4, n_layers=2, max_len=32, lr=0.01, steps=300, seed=0, clip=1.0` |

#### `CharTokenizer`

Character-level tokeniser. The vocabulary is exactly the set of characters that occur in the training corpus, in first-seen order, so ids are stable for a given corpus and the mapping is small enough to read. let tok = CharTokenizer(); tok.fit("hello world"); tok.encode("hello");     // -> [0, 1, 2, 2, 3] tok.decode([0, 1, 2]);   // -> "hel" Ids are positional, not semantic: `itos[0]` is the corpus's first character, so a character the corpus never contained encodes to id 0 (it aliases that first character). Feed the model text from the same alphabet as the corpus.

```spid3r
CharTokenizer(unk: string = "?")
```

Methods beyond the estimator protocol:

- `size()`
- `encode(text)`
- `decode(ids)`

#### `CausalSelfAttention`

Multi-head causal self-attention with an explicit backward pass. Each head has its own Q, K, V projections; head outputs are concatenated and mixed by `W_o`. Causal masking is additive: a large negative constant above the diagonal, so `softmax` gives it exactly zero weight and the gradient through masked positions is zero as well (`dS = P * (...)` and `P` is zero there), which is why no extra mask is needed in the backward pass.

```spid3r
CausalSelfAttention(d_model: int, n_heads: int, seed: int = 0)
```

Methods beyond the estimator protocol:

- `forward(x)`
- `backward(grad)`
- `params(prefix="")`
- `grads()`

#### `GPTBlock`

One pre-norm transformer block: attention and a two-layer MLP, each behind its own LayerNorm and wrapped in a residual connection. x = x + Attn(LN1(x)) x = x + MLP(LN2(x))

```spid3r
GPTBlock(d_model: int, n_heads: int, seed: int = 0)
```

Methods beyond the estimator protocol:

- `forward(x)`
- `backward(grad)`
- `params(prefix="")`
- `grads()`

#### `GPT`

Extends `BaseEstimator`.

A character-level decoder-only transformer. `fit(text)` learns the vocabulary from `text` and trains the model on sliding windows of it. `generate(prompt, n)` samples a continuation; `score(text)` returns the mean per-character log-likelihood (higher is better, `0.0` would be a model that assigns probability 1 to every character). The defaults are deliberately small — they are what the interpreter can train in about a minute. Raise `d_model`, `n_layers` and `max_len` and expect the cost to grow quadratically in `max_len` and linearly in `d_model` per layer. let gpt = GPT(16, 2, 1, 24, 0.02, 240); gpt.fit(corpus); println(gpt.generate("the ", 60));

```spid3r
GPT(d_model: int = 32, n_heads: int = 4, n_layers: int = 2, max_len: int = 32,
           lr: float = 0.01, steps: int = 300, seed: int = 0, clip: float = 1.0)
```

Methods beyond the estimator protocol:

- `params()`
- `grads()`
- `n_parameters()`
- `logits(ids)`
- `batch_loss(inputs, targets)`
- `compute_grads(inputs, targets)`
- `fit_step(inputs, targets, opt)`
- `init_weights(text)`
- `perplexity(text)`
- `generate(prompt, n_tokens=40, temperature=0.8, top_k=0, seed=0)`

## Plotting

`ml/plot` — SVG figures, a layer grammar and an HTML report.

**Constants**

- `PLOT_VERSION`
- `PLOT_FONT`

### Classes

| Class | Base | Constructor |
|---|---|---|
| `Canvas` | — | `w, h` |
| `LinearScale` | — | `d0, d1, r0, r1` |
| `Frame` | — | `w, h, xdom, ydom, o` |
| `GG` | — | `x=null, y=null` |
| `Report` | — | `title, subtitle=""` |

#### `Canvas`

An SVG element buffer. Every primitive appends one element and returns `self`, so calls can be chained.

```spid3r
Canvas(w: int, h: int)
```

Methods beyond the estimator protocol:

- `raw(s)`
- `rect(x, y, w, h, fill, stroke="none", sw=0.0, op=1.0)`
- `line(x1, y1, x2, y2, stroke, sw=1.0, dash="", op=1.0)`
- `circle(cx, cy, r, fill, stroke="none", sw=0.0, op=1.0)`
- `polyline(pts, stroke, sw=1.5, dash="", op=1.0)`
- `polygon(pts, fill, stroke="none", sw=0.0, op=1.0)`
- `text(x, y, s, size=11.0, anchor="start", fill="#1c2733", weight="normal", rotate=0.0)`
- `render()`

#### `LinearScale`

Linear mapping between a data range and a pixel range.

```spid3r
LinearScale(d0: float, d1: float, r0: float, r1: float)
```

Methods beyond the estimator protocol:

- `map(v)`
- `invert(p)`
- `ticks(n)`

#### `Frame`

The plot rectangle plus everything that is not data: background, grid, axes, tick labels, titles and legend. Layers draw between `new` and `finish`.

```spid3r
Frame(w: int, h: int, xdom: list, ydom: list, o: map)
```

Methods beyond the estimator protocol:

- `grid()`
- `axes()`
- `titles()`
- `legend(items)`
- `finish(legend_items)`

#### `GG`

A ggplot-shaped builder: layers accumulate, scales are computed once from all of them, and `svg()` renders. Methods return `self`, so calls chain.

```spid3r
GG(x = null, y = null)
```

Methods beyond the estimator protocol:

- `point(x=null, y=null, o=null)`
- `line(x=null, y=null, o=null)`
- `bar(x=null, y=null, o=null)`
- `hist(x=null, o=null)`
- `box(x=null, o=null)`
- `violin(x=null, o=null)`
- `ecdf(x=null, o=null)`
- `smooth(x=null, y=null, o=null)`
- `hline(y, o=null)`
- `vline(x, o=null)`
- `title(s)`
- `subtitle(s)`
- `xlab(s)`
- `ylab(s)`
- `size(w, h)`
- `xlim(lo, hi)`
- `ylim(lo, hi)`
- `xticks(labels)`
- `nogrid()`
- `domains()`
- `svg()`
- `save(path)`

#### `Report`

Collects figures into one printable HTML page. SVGs are inlined, so the file works offline, in an email, or in a git repository.

```spid3r
Report(title: string, subtitle: string = "")
```

Methods beyond the estimator protocol:

- `add(heading, svg, caption="")`
- `size()`
- `html()`
- `save(path)`

### Functions

```spid3r
ml.opt(o, k: string, d) -> any
```

Option lookup with a default: `opt(o, "grid", true)`.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.truthy(v) -> bool
```

Boolean coercion for options that may arrive as bool, int or float.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.f2(v: float) -> string
```

Two-decimal coordinate string (no binary-expansion noise).

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.fmt_axis(v: float, step: float) -> string
```

Axis tick label: integer when the step is integral, else as many decimals as the step needs (a step of 0.25 prints 0.25, never 0.2500000001).

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.esc(s: string) -> string
```

XML-escape text so labels cannot break the document.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.as_floats(v) -> list
```

Coerce an NDArray, a list or a scalar into a flat list of floats.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.as_items(v) -> list
```

Same, but labels may be strings: values are passed through untouched.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.min2(a: float, b: float) -> float
```

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.max2(a: float, b: float) -> float
```

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.lo_of(xs: list) -> float
```

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.hi_of(xs: list) -> float
```

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.palette() -> list
```

Category palette (Tableau 10). Cycles when there are more series than colours.

```spid3r
ml.palette_color(i: int) -> string
```

```spid3r
ml.hex_rgb(s: string) -> list
```

"#rrggbb" -> list(r, g, b) as ints.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.rgb_hex(r: int, g: int, b: int) -> string
```

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.mix_color(c1: string, c2: string, t: float) -> string
```

Linear RGB blend, `t` in [0, 1].

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.seq_color(t: float) -> string
```

Sequential ramp for heatmaps: light -> mid -> dark.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.div_color(t: float) -> string
```

Diverging ramp: negative -> neutral -> positive.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.ink_on(fill: string) -> string
```

Readable text colour for a filled cell.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.nice_ticks(lo: float, hi: float, n: int) -> list
```

Tick positions covering [lo, hi], roughly `n` of them, on 1/2/5 boundaries.

```spid3r
ml.kde_list(xs: list, grid: list, bandwidth: float) -> list
```

Gaussian kernel density on a grid; bandwidth 0 means Silverman's rule.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.box_stats(xs: list) -> map
```

Five-number summary plus the 1.5·IQR whisker rule.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.quantile_sorted_list(s: list, q: float) -> float
```

Quantile of an already-sorted list (linear interpolation).

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.ols_fit(xs: list, ys: list) -> any
```

Ordinary least squares: returns map("a" intercept, "b" slope, "r2").

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.save_svg(svg: string, path: string) -> string
```

Write an SVG string to disk; returns the path, or throws with the reason.

```spid3r
ml.plot_scatter(x, y, o = null) -> string
```

Scatter plot, optionally coloured by group labels and with an OLS line.

```spid3r
ml.plot_line(x, y, o = null) -> string
```

Line chart. `y` may be a list of series (each a list), with `series_names`.

```spid3r
ml.plot_hist(x, o = null) -> string
```

Histogram with optional kernel density overlay.

```spid3r
ml.plot_bar(labels, values, o = null) -> string
```

Bar chart from labels and values (vertical).

```spid3r
ml.plot_box(data, o = null) -> string
```

Box plots. `data` is a list of samples (one box per sample) or a flat list.

```spid3r
ml.plot_violin(data, o = null) -> string
```

Violin plots (kernel density) with an inner box summary.

```spid3r
ml.plot_ecdf(x, o = null) -> string
```

Empirical CDF.

```spid3r
ml.plot_qq(x, o = null) -> string
```

Normal Q-Q plot: sample quantiles against theoretical normal quantiles.

```spid3r
ml.plot_heatmap(m, o = null) -> string
```

Generic heatmap of a matrix (list of rows or NDArray).

```spid3r
ml.matrix_rows(m) -> list
```

Rows of a matrix as lists (accepts NDArray or list-of-lists).

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.plot_corr(X, names = null, o = null) -> string
```

Correlation matrix heatmap with coefficients printed in each cell.

```spid3r
ml.plot_confusion(y_true, y_pred, labels = null, o = null) -> string
```

Confusion matrix heatmap. Accepts (y_true, y_pred) or a matrix.

```spid3r
ml.plot_roc(y_true, scores, o = null) -> string
```

ROC curve with the AUC in the subtitle.

```spid3r
ml.plot_pr(y_true, scores, o = null) -> string
```

Precision-recall curve.

```spid3r
ml.plot_residuals(y_true, y_pred, o = null) -> string
```

Residuals against fitted values, with a zero line.

```spid3r
ml.plot_learning_curve(sizes, train_scores, test_scores, o = null) -> string
```

Learning curve: training and validation score against training-set size.

```spid3r
ml.plot_validation_curve(params, train_scores, test_scores, o = null) -> string
```

Validation curve: score against one hyper-parameter.

```spid3r
ml.plot_importance(names, values = null, o = null) -> string
```

Horizontal feature-importance bars, sorted by |value|. Accepts either `(names, values)` or the list of maps returned by `explain.feature_importance` (`map("feature", …, "importance", …)`).

```spid3r
ml.plot_waterfall(names, contributions, base: float, pred: float, o = null) -> string
```

SHAP-style waterfall: per-feature contributions from the base value to the model's prediction for one sample.

```spid3r
ml.plot_scree(explained_ratio, o = null) -> string
```

Scree plot: explained variance ratio per component, with a cumulative line.

```spid3r
ml.plot_silhouette(X, labels, o = null) -> string
```

Silhouette plot: one horizontal bar per sample, grouped and sorted by cluster.

```spid3r
ml.plot_pairplot(X, names = null, o = null) -> string
```

Pair plot: scatter panels off the diagonal, histograms on it.

```spid3r
ml.strip_svg(s: string) -> string
```

Drop the outer `<svg …>` / `</svg>` wrapper so a rendered panel can be translated into a larger canvas.

*Module helper — call it through the module alias (`ml.plot`), it is not re-exported by `ml/lib`.*

```spid3r
ml.sparkline(values) -> string
```

Unicode sparkline of a numeric series (8 levels).

```spid3r
ml.ascii_hist(values, bins: int = 12, width: int = 40) -> string
```

ASCII histogram, 40 columns wide by default.

## Estimator protocol

Every fitted object derives from `BaseEstimator` in `ml/core` and answers
the same calls:

| Call | Meaning |
|---|---|
| `fit(X, y, sample_weight)` | train; `y` is ignored by transformers and clusterers |
| `predict(X)` | regressors, classifiers, clusterers, detectors |
| `predict_proba(X)` | classifiers |
| `transform(X)` | transformers |
| `fit_transform(X, y)` | fit then transform |
| `score(X, y)` | default metric: R² for regressors, accuracy for classifiers. Four clusterers define it too (−inertia, or mean log-likelihood for `GaussianMixture`); transformers and outlier detectors throw |
| `get_params()` | constructor parameters, plus `step__param` aliases in a pipeline |
| `set_params(map)` / `set_param(name, value)` | write parameters back; rejects unknown keys; returns `self` |
| `clone()` | unfitted copy with the same parameters |
| `get_state()` / `set_state(m)` | fitted attributes, for persistence |
| `kind()` | the **class name** (`"Ridge"`) — used in error messages and as the persistence key |
| `family()` | the **family** (`"regressor"`, `"classifier"`, `"clusterer"`, `"transformer"`, `"outlier_detector"`) — used for default scoring |
| `is_fitted()` | whether `fit` has run |
| `describe()` | one-line summary, e.g. `Ridge(alpha=1.0, fit_intercept=true)` |
| `get_metadata()` / `set_metadata(key, value)` | free-form user metadata |

