# Quickstart

A guided tour with the real output of the shipped examples. Every block below is
copied from an actual run; reproduce it with:

```bash
spid3r run examples/01_regression.mt
spid3r run examples/02_classification.mt
spid3r run examples/03_clustering.mt
spid3r run examples/04_full_workflow.mt
```

- [1. Regression](#1-regression)
- [2. Classification](#2-classification)
- [3. Clustering](#3-clustering)
- [4. The full workflow](#4-the-full-workflow)
- [5. The protocol in one page](#5-the-protocol-in-one-page)

## 1. Regression

`examples/01_regression.mt` generates data from a known process —
`y = 4·x0 − 2·x1 + 0.5·x2 + noise`, with `x3` pure noise — splits off 25 %, and
fits three models.

```spid3r
let rng = RandomState(2024);
let i = 0;
while i < 400 {
    let a = rng.normal();
    let b = rng.normal();
    let c = rng.normal();
    let d = rng.normal();
    rows.push(list(a, b, c, d));
    ys.push(4.0 * a - 2.0 * b + 0.5 * c + rng.normal() * 0.2);
    i += 1;
}
let X = u.from_rows(rows, 4);
let y = u.from_list(ys);
let split = train_test_split(X, y, 0.25, true, 7);
```

```
dataset: [400, 4]
train [300, 4]  test [100, 4]

LinearRegression
  coef[0] = 4.2356
  coef[1] = -1.9142
  coef[2] = 0.5302
  coef[3] = -0.0052
  intercept = -0.1700
  test r2   = 0.998079
  test rmse = 0.206381
```

The coefficients land on 4, −2, 0.5 and 0 — the generating process, recovered.
Note `coef[3] = -0.0052`: the noise feature is correctly driven to almost
nothing.

```spid3r
let ridge = Ridge(10.0);
ridge.fit(Xtr_s, ytr);
println("|coef[3]| = " + u.fmt_float(abs(ridge.coef_[3]), 6));
```

```
Ridge(alpha=10)
  test r2   = 0.996608
  |coef[3]| = 0.017346  (noise feature)
```

A random forest trades accuracy for non-linearity, and reports which features it
used:

```
RandomForestRegressor(40 trees, max_depth=6)
  test r2   = 0.957782
  importance[0] = 0.8380
  importance[1] = 0.1512
  importance[2] = 0.0078
  importance[3] = 0.0031
```

The importance ranking `x0 > x1 > x2 > x3 ≈ 0` matches the generating process
exactly.

## 2. Classification

`examples/02_classification.mt` builds three Gaussian blobs on a circle and
compares four classifiers on a stratified split.

```
model                       accuracy  f1_macro  log_loss
LogisticRegression            0.9889    0.9889    0.0370
KNeighborsClassifier          0.9889    0.9889    0.0182
DecisionTreeClassifier        0.9778    0.9777    0.7675
GaussianNB                    0.9889    0.9889    0.0181
```

`log_loss` is the interesting column: accuracy hides the difference between a
model that is right and confident (`0.0182`) and one that is right by a hair
(`0.7675`).

```spid3r
let cm = met.confusion_matrix(yte, knn.predict(Xte));
println(string(cm));
```

```
KNeighborsClassifier — confusion matrix (rows = truth, cols = prediction)
      59     0     1
       0    60     0
       0     1    59

  balanced accuracy = 0.9889
  matthews corrcoef = 0.9834
  cohen kappa       = 0.9833
  roc_auc (class 0 vs rest) = 1.0000
```

MCC and kappa agree to three decimals, which is the sanity check that the
multiclass MCC generalisation is implemented correctly (the binary formula
applied to flattened labels would give ≈ 0 here).

```
SVC(rbf) accuracy = 0.9611
```

## 3. Clustering

`examples/03_clustering.mt` builds four blobs with different spreads plus two
stray points, then compares five algorithms.

```
algorithm                     clusters   noise  silhouette  DB / CH
KMeans                               4       0       0.7681  0.3128 / 1096.4
AgglomerativeClustering              4       0       0.7681  0.3128 / 1096.4
GaussianMixture                      4       0       0.7681  0.3128 / 1096.4
DBSCAN                               4       2       0.7668  1.2157 / 742.9
MeanShift                            8       0       0.6490  0.4158 / 729.6
```

Three algorithms agree exactly, which is what should happen on well-separated
blobs. DBSCAN recovers the same four clusters *and* flags the two strays as noise
(`-1`) — its silhouette is computed on the non-noise points only. MeanShift
over-segments at 8 clusters with the default bandwidth; that is a genuine
property of mode seeking, not a bug.

Choosing `k` needs a sweep rather than a guess:

```spid3r
let sweep = k_sweep(X, 2, 6, 2);
```

```
KMeans elbow (inertia) and silhouette by k:
  k=2  inertia=   2492.28   silhouette=0.5018
  k=3  inertia=   1421.62   silhouette=0.5914
  k=4  inertia=    325.86   silhouette=0.7681
  k=5  inertia=    292.64   silhouette=0.6773
  k=6  inertia=    267.62   silhouette=0.5475
```

Inertia falls off a cliff between `k=3` and `k=4`, and silhouette peaks there —
both criteria pick 4, which is the ground truth.

A fitted clusterer is a predictor, not just a labelling:

```
KMeans assignments for probe points:
  (0.2, 0.1) -> cluster 2
  (6.1, 5.9) -> cluster 0
  (3.0, 3.0) -> cluster 2
  distance to each centre:
    c0=    8.396  c1=    5.982  c2=    0.216  c3=    5.863
    c0=    0.138  c1=    6.312  c2=    8.458  c3=    5.818
    c0=    4.366  c1=    4.440  c2=    4.213  c3=    4.231
```

The point at `(3, 3)` is equidistant from all four centres (`4.366 / 4.440 /
4.213 / 4.231`) — the exact middle of the four blobs, where any assignment is
arbitrary. Good data to see the tie.

## 4. The full workflow

`examples/04_full_workflow.mt` is the integration test for the whole framework:
`y` depends quadratically on `x0`, linearly on `x1`, and `x2`/`x3` are noise.

```spid3r
let pipe = Pipeline(list(
    map("name", "scale", "est", StandardScaler()),
    map("name", "poly",  "est", PolynomialFeatures(2, false, true)),
    map("name", "model", "est", Ridge(1.0))
));
```

```
pipeline: Pipeline(scale=StandardScaler(with_mean=true, with_std=true),
                   poly=PolynomialFeatures(degree=2, interaction_only=false, include_bias=true),
                   model=Ridge(alpha=1.0, fit_intercept=true))

cross_validate (5-fold, r2)
  scores  = [0.9991577927335443, 0.9982898005014333, 0.9987698432236233,
             0.9986641267646644, 0.9982308482038555]
  mean    = 0.998622  std = 0.000339
```

The variance across folds is tiny, which is what a correctly specified model on
500 clean rows looks like.

```spid3r
let search = GridSearchCV(pipe, map("model__alpha", list(0.001, 0.01, 0.1, 1.0, 10.0)), 5, "r2");
search.fit(Xtr, ytr);
```

```
GridSearchCV
  best params = map{model__alpha: 0.01}
  best score  = 0.998633
  hold-out r2 = 0.998390
```

`model__alpha` reaches through the pipeline into the ridge step. The hold-out
score agrees with the CV estimate — no optimistic bias.

```
nested_cross_validate
  outer mean = 0.998619  std = 0.000128
```

Nested CV, which re-runs the whole search inside each outer fold, gives the same
number. That is the evidence that the inner search is not leaking.

```
learning_curve
  train sizes = [37, 75, 112, 150, 187, 225, 262, 300, 337, 374]
  test score  = [0.9425, 0.9972, 0.9978, 0.9986, 0.9981, 0.9988, 0.9985, 0.9986, 0.9986, 0.9986]
```

The first point is the only one below 0.99: 37 training rows is not enough. The
curve is flat after ~75 rows, so more data would not help — the remaining error
is noise, not bias.

### Explainability

```
permutation importance (hold-out, 7 repeats)
  f0     mean =     1.247424  std = 0.140254
  f1     mean =     0.663433  std = 0.016051
  f2     mean =     0.185911  std = 0.008890
  f3     mean =     0.000003  std = 0.000022
```

`f3` is exactly zero — the noise feature the model never uses. `f0` (the
quadratic one) dominates.

```
SHAP for hold-out row 0 (exact = true)
  base value = 1.953575   prediction = 1.522382
  f1     contribution = 1.734555
  f3     contribution = -0.001428
  f2     contribution = -0.219782
  f0     contribution = -1.944538
```

The additive property holds exactly: `1.953575 + 1.734555 − 0.001428 − 0.219782
− 1.944538 = 1.522382`. That identity is asserted in `tests/test_expl.mt`.

```
partial dependence on x0 (the quadratic feature)
  x0=   -2.172  E[y] = 9.2515
  x0=   -0.383  E[y] = 0.1120
  x0=    0.512  E[y] = 0.3476
  x0=    2.300  E[y] = 10.4295
```

Symmetric, with a minimum near zero: the PDP recovered the parabola from the
pipeline without being told it was there.

### Persistence

```
saved 1880 bytes -> example_workflow.model
compatibility: ok=true (compatible)
reloaded: Pipeline(scale=StandardScaler(...), poly=PolynomialFeatures(...), model=Ridge(alpha=0.01, ...))
metadata: map{purpose: example 04, r2: 0.9986333390033183}
predictions identical: true
```

The reloaded pipeline keeps its fitted steps — `predictions identical: true`
compares every prediction, not just the first.

```
anomaly screening: 12/125 hold-out rows flagged (contamination 0.05)
```

## 5. The protocol in one page

```spid3r
import "bhalu/lib" as ml;                                  // every function
import { Ridge } from "bhalu/regression";                  // classes by name
import { StandardScaler } from "bhalu/preprocessing";
import { Pipeline } from "bhalu/pipeline";
import "bhalu/metrics" as met;
import "bhalu/persistence" as pers;

fn main() {
    // 0. some data — y = 3*x0 - x1 + 1, with a little wobble
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 80 {
        let a = float(i % 9) - 4.0;
        let b = float(i % 5) * 0.5;
        rows.push(list(a, b));
        ys.push(3.0 * a - b + 1.0 + float(i % 3) * 0.1);
        i += 1;
    }
    let X = ml.from_rows(rows, 2);
    let y = ml.from_list(ys);

    // 1. validate + split
    let split = ml.train_test_split(X, y, 0.2, true, 42);

    // 2. compose
    let pipe = Pipeline(list(
        map("name", "scale", "est", StandardScaler()),
        map("name", "model", "est", Ridge(1.0))
    ));

    // 3. fit / predict / score
    pipe.fit(split["X_train"], split["y_train"]);
    let yhat = pipe.predict(split["X_test"]);
    println("r2 = " + ml.fmt_float(pipe.score(split["X_test"], split["y_test"]), 4));

    // 4. introspect
    println(pipe.describe());                        // Pipeline(scale=..., model=Ridge(alpha=1.0, ...))
    println(pipe.family());                          // "regressor"
    println(string(pipe.get_params()["model__alpha"]));  // 1.0 — step__param nesting

    // 5. persist
    pers.save_model(pipe, "quickstart.model");
    let back = pers.load_model("quickstart.model");
    println(string(back.predict(split["X_test"]).data[0]));
}
```

Next: the [API reference](api.md) for exact signatures, [algorithms](algorithms.md)
for what each estimator solves, and [limitations](limitations.md) for the
performance envelope and statistical caveats.

---

## Where to go next

The results above are numbers. To see them, [`plotting.md`](plotting.md) covers the
21 figures in `ml/plot` and the `Report` class that collects them into one
self-contained HTML page; `examples/06_plots.mt` runs the whole loop.
