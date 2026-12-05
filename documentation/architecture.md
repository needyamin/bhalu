# Architecture

This document explains how `ml` is put together: the layering, the estimator
hierarchy, the contract every estimator honours, and the language constraints
that forced particular design decisions.

- [Design goals](#design-goals)
- [Layers](#layers)
- [Module responsibilities](#module-responsibilities)
- [The estimator hierarchy](#the-estimator-hierarchy)
- [Lifecycle of an estimator](#lifecycle-of-an-estimator)
- [Parameters and cloning](#parameters-and-cloning)
- [Fitted state and serialisation](#fitted-state-and-serialisation)
- [Validation contract](#validation-contract)
- [Randomness](#randomness)
- [Numerical strategy](#numerical-strategy)
- [Spid3r constraints that shaped the code](#spid3r-constraints-that-shaped-the-code)
- [Tooling](#tooling)

## Design goals

1. **One obvious way to use an estimator.** Every fitted object answers the
   same calls: `fit`, `predict`, `transform`, `score`, `get_params`,
   `set_params`, `clone`. A function written against `BaseEstimator` works with
   a ridge regression, a random forest, a pipeline and an isolation forest
   without special cases. `cross_val_score`, `GridSearchCV` and
   `permutation_importance` are written exactly once because of this.
2. **Never reimplement numerics.** Anything that is linear algebra — solving,
   factorising, inverting, decomposing, quantiles of the normal, scalar
   minimisation — is delegated to `landlord`. `ml` contributes estimators,
   validation, and glue.
3. **Fail loudly.** A typo in a parameter name, a feature-count mismatch at
   predict time, a non-finite input, an unfitted estimator, a shape mismatch
   between `X` and `y` — all of these throw with a message that names the
   estimator, the method, and what was expected. Nothing is silently coerced.
4. **Honest approximations.** Where an algorithm is implemented in an
   approximate form (mini-batch k-means, sampled SHAP, histogram boosting,
   random-projection PCA), the documentation says so and the test suite asserts
   the behaviour that is actually guaranteed.

## Layers

```
                ┌──────────────────────────────────────────────┐
   user code →  │  src/lib.mt        facade: 299 re-exports     │
                ├──────────────────────────────────────────────┤
                │  src/cli.mt     bhalu version|catalogue|...  │
                ├──────────────────────────────────────────────┤
   composition  │  pipeline  model_selection  explain  persist │
                ├──────────────────────────────────────────────┤
   algorithms   │  preprocessing  regression  classification   │
                │  cluster  ensemble  decomposition  feature   │
                │  anomaly  metrics  neural  plot              │
                ├──────────────────────────────────────────────┤
   shared tree  │  src/tree.mt   CART arena used by every      │
                │                tree-based model              │
                ├──────────────────────────────────────────────┤
   contract     │  src/core.mt   validation + estimator bases  │
                ├──────────────────────────────────────────────┤
   numerics     │  src/utils.mt  RandomState, arrays, kernels  │
                │  vendor/landlord  (unmodified)               │
                └──────────────────────────────────────────────┘
```

Dependencies only ever point downwards. `utils` imports `landlord`; `core`
imports `utils`; algorithm modules import `core` and `utils`; composition
modules import algorithm modules; `lib` imports everything. There are no cycles,
which is why every module can be imported on its own.

## Module responsibilities

| Module | Lines | Classes | Responsibility |
|---|---:|---:|---|
| `utils.mt` | 1698 | 2 | `RandomState`, array construction and reshaping, distances, kernels, sampling, convergence checks, CV index generators |
| `core.mt` | 2238 | 6 | input validation, the six base classes, weighted statistics, impurity functions, one-hot encoding, `DataFrame` intake |
| `tree.mt` | 975 | 0 | the shared CART builder — a flat arena of `map`s, no per-node objects |
| `preprocessing.mt` | 3267 | 24 | 7 scalers, 7 encoders, 4 imputers, feature constructors |
| `regression.mt` | 5298 | 30 | linear, penalised, robust, quantile, tree, forest, boosting, kernel, Gaussian-process regressors |
| `classification.mt` | 5718 | 27 | linear, margin, tree, forest, boosting, naive Bayes, discriminant, multi-output, meta |
| `cluster.mt` | 3737 | 15 | centroid, density, hierarchical, spectral, mixture, fuzzy |
| `ensemble.mt` | 1571 | 10 | bagging, voting, stacking, blending, random subspace |
| `decomposition.mt` | 2010 | 10 | PCA family, ICA, factor analysis, NMF, random projection, feature agglomeration |
| `feature.mt` | 1611 | 11 | scorers, filters, wrappers, importance |
| `model_selection.mt` | 2444 | 14 | 10 splitters, CV entry points, four search strategies plus Bayesian search, learning curves |
| `metrics.mt` | 2388 | 0 | 40+ classification, regression and clustering scores, single- and multi-label |
| `anomaly.mt` | 1802 | 10 | isolation forest, LOF, one-class SVM, robust covariance, histogram, copula, distance |
| `forecast.mt` | 739 | 2 | exponential smoothing (additive/multiplicative trend and season) and ARIMA |
| `neighbors.mt` | 382 | 3 | `NearestNeighbors` plus the radius classifier and regressor |
| `pipeline.mt` | 1535 | 5 | `Pipeline`, `FeatureUnion`, `ColumnTransformer`, caching, `step__param` nesting, feature-name plumbing |
| `explain.mt` | 1046 | 0 | importance, permutation, SHAP, LIME, partial dependence, decision boundaries |
| `persistence.mt` | 872 | 0 | versioned, checksummed, code-free text format |
| `neural.mt` | 1021 | 4 | character tokeniser, causal self-attention with a hand-written backward pass, transformer block, `GPT` |
| `plot.mt` | 2823 | 5 | SVG canvas, scales, the `GG` layer grammar, 21 statistical figures, the HTML `Report` |
| `cli.mt` | 657 | 0 | the `bhalu` binary: catalogue, selftest, benchmarks |
| `lib.mt` | 1204 | 0 | generated facade |

`metrics`, `explain` and `persistence` are pure function modules — they have no
estimator state, so they are not classes. Everything else is an estimator or a
transformer, except `neural.mt`, whose four classes are a tokeniser, an attention
layer, a block and a model: only `GPT` sits in the estimator hierarchy (with
`family() == "language_model"`), and the three building blocks are composed by it.
`plot.mt` is the other exception: its five classes are drawing machinery
(`Canvas`, `LinearScale`, `Frame`, `GG`, `Report`) and deliberately do **not**
derive from `BaseEstimator` — a chart is not a fitted model, and giving it
`fit`/`predict` would be a lie.

## The estimator hierarchy

```
BaseEstimator                    fit/predict/score/get_params/set_params/clone
├── BaseRegressor                score = R²
├── BaseClassifier               adds predict_proba, decision_function, classes_, score = accuracy
├── BaseClusterer                adds labels_, cluster_centers_
├── BaseTransformer              adds transform, inverse_transform, get_feature_names_out
└── BaseOutlierDetector          adds decision_function (larger = more normal), predict → ±1
```

`BaseEstimator` holds exactly eight pieces of state:

| Field | Meaning |
|---|---|
| `_params` | the hyper-parameter map, one entry per constructor argument |
| `_fitted` | flipped to `true` by a successful `fit` |
| `_meta` | free-form user metadata (`set_metadata`) |
| `_kind` | the class name returned by `kind()` — used in error messages and as the persistence key |
| `_family` | the family returned by `family()` — `"regressor"`, `"classifier"`, … |
| `n_features_in_` | feature count seen during `fit` |
| `n_iter_` | iterations actually run, for iterative solvers |
| `converged_` | whether the solver hit its tolerance rather than its iteration cap |

Everything else lives on the concrete class as a trailing-underscore
attribute, following the scikit-learn convention: `coef_`, `intercept_`,
`classes_`, `labels_`, `cluster_centers_`, `components_`, `tree_`, and so on.
None of them exist before `fit`.

### Why subclasses call `_init_*` explicitly

Spid3r does not chain constructors. If `Ridge` extends `BaseRegressor` and only
`BaseEstimator` initialises `_params`, then `Ridge`'s fields are never created
and the first `get_params()` fails. Every concrete constructor therefore starts
with the matching helper:

```spid3r
public class Ridge extends BaseRegressor {
    fn new(alpha: float = 1.0, fit_intercept: bool = true) {
        self._init_reg("Ridge");                       // <- mandatory
        self._params = map("alpha", alpha, "fit_intercept", fit_intercept);
    }
}
```

`_init_reg` / `_init_clf` / `_init_clu` / `_init_tr` / `_init_od` each call
`_init(kind)` and then set the defaults specific to that family.

## Lifecycle of an estimator

```spid3r
import { Ridge } from "bhalu/regression";

let model = Ridge(0.5);        // 1. construct: parameters only, no state
model.fit(X, y);                   // 2. fit: validate, solve, store fitted attrs
let yhat = model.predict(Xte);     // 3. predict: validate, then use fitted attrs
let r2 = model.score(Xte, yte);    // 4. score: family default metric
let text = save_model(model, p);   // 5. persist: params + fitted state
```

Each stage has a fixed contract:

**Construct** — validates nothing except obvious type errors; stores every
constructor argument in `_params` under exactly the argument name. This is what
makes `get_params()` / `set_params()` / `GridSearchCV` work generically.

**Fit** — in this order: (a) coerce and validate `X` (and `y`); (b) check
`sample_weight` length if given; (c) run the solver; (d) store fitted
attributes; (e) set `_fitted = true`, `n_features_in_`, `n_iter_`,
`converged_`. If any step throws, the estimator is left unfitted.

**Predict** — first checks `_fitted`, then `n_features_in_` against
`X.shape[1]`, then finiteness. Predicting with a 7-column matrix on a model
fitted on 8 columns throws rather than producing garbage.

**Score** — `BaseRegressor.score` is R² and `BaseClassifier.score` is accuracy;
those are the only two families that define a default. Clusterers define `score`
individually (`KMeans`, `MiniBatchKMeans` and `BisectingKMeans` return negative
inertia, `GaussianMixture` returns mean log-likelihood). Transformers and
outlier detectors have no default: `score` throws `"<kind>.score: not
implemented"` rather than returning a number that means nothing. Use
`silhouette_score(X, labels)` for a clusterer whose class does not define one.

## Parameters and cloning

`get_params()` returns a shallow copy of `_params`, so mutating the result
cannot corrupt the estimator. `set_params(map)` validates **every** key before
writing **any** of them — an unknown key throws and leaves the estimator
untouched:

```spid3r
model.set_params(map("alpha", 2.0, "alph", 3.0));
// throws: Ridge.set_params: unknown parameter 'alph' (valid: alpha, fit_intercept)
```

`clone()` constructs a sibling of the same class, copies `_params` onto it, and
returns it unfitted. Every concrete class implements it as a three-line
`_inherit_params` call; `Pipeline.clone` recurses into its steps so that a
cloned pipeline holds cloned steps, not shared ones. This matters because
`GridSearchCV` and `cross_val_score` clone the estimator once per fold — a
shared reference would leak fitted state across folds and inflate scores.

## Fitted state and serialisation

Saving a model means saving two different things: the parameters (which the
constructor already knows how to reproduce) and the fitted attributes (which
only exist after `fit`). The first is trivial. The second is not, because
**Spid3r has no reflection** — there is no way to enumerate an object's fields
at runtime.

The solution is a declared, shared field block. `BaseEstimator` declares 153
`any`-typed fields named after every fitted attribute used anywhere in the
framework:

```spid3r
public let mean_: any;
public let scale_: any;
public let coef_: any;
public let tree_: any;
// ... 149 more
```

Concrete classes still declare their own typed copies (`public let coef_: list;`).
Spid3r resolves a field by name per instance, so the two declarations share one
slot — verified with a probe: a base-class method that assigns `self.z_ = 9.0`
does update a field declared only by the subclass. That lets `get_state` and
`set_state` on the base class read and write every attribute generically:

```spid3r
public fn get_state(self) -> map {
    let out = map();
    out["_fitted"] = self._fitted;
    out["n_features_in_"] = self.n_features_in_;
    if self.mean_ != null { out["mean_"] = self.mean_; }
    // ... one guarded read per field
    return out;
}
```

`set_state` is the mirror image. The `_fitted` flag is carried explicitly,
because without it a restored estimator still refuses to predict.

The field block is generated from the sources rather than written by hand — see
[Tooling](#tooling).

### What the format stores

`persistence.mt` writes a text file with a six-line header and a tagged
payload:

```
spid3r-ml-model
format_version 1
ml_version 0.1.0
created_ms 1732996800000
checksum 1734829
kind regressor
```

The payload uses one value per line, tagged by type — `N` null, `B` bool,
`I` int, `F` float, `S` string, `L` list, `M` map, `A` ndarray, `O` estimator.
An `O` record is a class name followed by `map("params", ..., "state", ...)`.
Loading reconstructs the estimator from the class name through a registry of
125 zero-argument factories, applies the stored parameters, then the stored
state. **No code from the file is ever executed** — an unknown class name is a
hard error that says so explicitly.

The checksum is a rolling hash over the payload lines:

```spid3r
h = (h * 131 + ord(s[j])) % 1000000007;
```

It catches truncation and corruption. It is not a signature and does not defend
against a deliberately crafted file; what prevents code execution is the format
itself, not the checksum. See [limitations](limitations.md).

## Validation contract

All input checking goes through `core.mt`, so every estimator rejects the same
things with the same wording:

| Helper | Checks |
|---|---|
| `to_2d(X, who)` | accepts a list of rows or an NDArray; returns a 2-D NDArray; rejects ragged rows, empty input, non-numeric cells |
| `to_1d(y, who)` | accepts a flat list or a 1-D NDArray; rejects nested input |
| `check_X(who, X)` | `to_2d` + finiteness |
| `check_Xy(who, X, y)` | `check_X` + `to_1d` + equal lengths |
| `check_finite(a, who)` | rejects NaN and ±inf with the offending index |
| `check_n_features(who, fitted, X)` | rejects a feature-count mismatch at predict time |

`Pipeline` uses a deliberately weaker entry check (`pipe_check_X`): dimensions
and emptiness only, no finiteness. A pipeline whose first step is an imputer
must be allowed to receive NaN — that is the whole point of the imputer.

`Pipeline.fit` hands its **first** step the caller's object, not the normalised
matrix it builds for the rest. That asymmetry is deliberate: a
`ColumnTransformer` at position 0 needs a landlord `DataFrame`'s column names to
resolve string selectors, and every later step consumes arrays only. Passing the
matrix to step 0 would silently strip the names and leave the selectors
unresolvable.

## Randomness

Every estimator that samples takes `random_state: int = null`. `null` means
"seed from the clock"; an integer means "reproduce exactly". Internally the
generator is `utils.RandomState`:

| Method | Signature |
|---|---|
| `normal()` | no arguments, standard normal |
| `uniform(lo, hi)` | one draw |
| `randint(n)` | one integer in `[0, n)` |
| `permutation(n)` | a shuffled `[0, n)` |
| `choice(n, k)` | `k` draws without replacement |

`RandomState` is a xorshift-style generator with its own state, so two
estimators with the same seed produce the same result regardless of the order
they are fitted in. `clone()` copies the seed but resets the stream, which is
what makes cross-validation folds comparable.

## Numerical strategy

| Problem | Approach | Why |
|---|---|---|
| least squares | normal equations, then `ll.solve`; falls back to `ll.lstsq` when the Gram matrix is singular | fast for the usual `n ≫ d` case, still correct when it is not |
| ridge | add `alpha·I` to the Gram matrix, then `ll.solve` | closed form, no iteration |
| lasso / elastic net | coordinate descent on centred data, soft-threshold, restore intercept | converges in a few dozen passes; `n_iter_` records how many |
| Gaussian elimination | `ll.solve`, `ll.solve_triangular`, `ll.cholesky` | landlord's kernels |
| eigen / SVD | `ll.svd`, `ll.det`, `ll.inv`, `ll.pinv` | never hand-rolled |
| log-sum-exp | `utils.log1p_stable`, `exp_clip` | keeps `exp` from overflowing on large margins |
| division | `utils.safe_div` | Spid3r throws on divide-by-zero; a zero denominator means "0 by convention" |
| normal quantile | `ll.norm_ppf` | quantile transformer, Gaussian process intervals |
| 1-D minimisation | `ll.minimize_scalar` | bandwidth search, Huber tuning |

All array arithmetic is flat-indexed on `.data`:

```spid3r
let a = A.data[i * d + j];
```

This is deliberate. `NDArray.data` is a plain mutable float list, so in-place
writes work and no temporary allocation is needed per element. Loops are
ordered so the inner index walks contiguous memory (row-major), which is the
closest an interpreter gets to vectorisation.

## Spid3r constraints that shaped the code

These are real behaviours of the runtime, discovered by testing, and each one
changed the design:

| Constraint | Consequence |
|---|---|
| No reflection (`get_field` / `set_field` do not exist) | the 153-field `any` block on `BaseEstimator` |
| Constructors are not chained | every concrete constructor calls `_init_*` |
| ~~Inherited methods resolve only when the base class is imported by name~~ — **fixed in Spid3r 1.5.5** | base classes are still imported by name in each module; it is harmless and keeps 1.5.4 compatibility |
| ~~`new ns.Class()` is a parse error~~ — **fixed in Spid3r 1.5.5** | classes are imported by name anyway; module-qualified construction now also works |
| ~~`new ClassName(...)` binds only the members declared on that class~~ — **fixed in Spid3r 1.5.5** | the bare `ClassName(...)` form remains the convention (it was the only safe spelling on 1.5.4, and every doc snippet uses it); `new X(args)` is now equally correct |
| A field may be declared only once per class | the generated field block excludes `n_features_in_`, `n_iter_`, `converged_` |
| Return annotations are checked statically | any class named in a `->` annotation is imported by name |
| ~~Division by zero throws~~ — **float division is IEEE-754 in Spid3r 1.5.5** (`1.0/0.0 = inf`, `0.0/0.0 = NaN`); integer division still traps | `safe_div` remains, but with its own contract: it returns a caller-chosen `fallback` (default `0.0`) rather than propagating `inf`/`NaN` |
| `list.remove(v)` removes **by value** | index-based removal uses `pop()` or a rebuild |
| No list slicing (the `0..n` range form exists since 1.5.5) | loops are `while i < n` with explicit indices |
| `for` over a list while mutating it misbehaves | keys are snapshotted into a list before removal |
| `RandomState.normal()` takes no arguments | `mu + sigma * rng.normal()` |
| A local variable named `ll` silently shadows the landlord alias | never name a local `ll` |
| `join(list, sep)` exists since Spid3r 1.5.5 | string building keeps the `+=` style where it is incremental; `join` is used where a list is rendered at once |
| `ord(ch)` but no `s.char_code()` | checksum uses `ord(s[j])` |
| `type_of(instance)` returns the **class name** since Spid3r 1.5.5 (was the generic `"instance"`) | type probes are exact now — landlord's `is_array` is `type_of(x) == "NDArray"`; nothing may test `type_of(v) == "instance"` |
| A missing loop increment manifests as out-of-memory, not an error | every `while` is reviewed for its increment |
| There is no autograd and `landlord.nn` ships no attention layer | `neural.mt` derives the forward *and* backward pass of causal self-attention by hand, and `tests/test_neural.mt` checks every parameter against a finite difference |

## Tooling

Four scripts keep the generated parts honest:

| Script | Output | Purpose |
|---|---|---|
| `tools/gen_facade.py` | `src/lib.mt` | parses every `public fn` signature and emits exact-argument re-export wrappers |
| `tools/gen_docs.py` | `documentation/api.md` | parses classes, constructors, methods, doc comments and constants into the reference |
| `tools/gen_doc_html.py` | `html/doc.html` | renders the same parsed data, plus the prose sections, as one self-contained page |
| `tools/run_tests.py` | stdout | runs every `tests/test_*.mt` through `spid3r run`, reports PASS/FAIL with timings |

`gen_facade.py` resolves duplicate names through an explicit `OWNERS` table and
keeps internal helpers out of the facade through an `EXCLUDE` set. `gen_docs.py`
imports that same table, so the reference marks exactly the functions that
`ml/lib` re-exports as module helpers. Edit the modules, then regenerate both.
