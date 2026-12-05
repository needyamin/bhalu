# `examples/` — eighteen runnable scripts

Every file is a complete program, not a fragment. Run from the package root:

```bash
spid3r run examples/01_regression.mt
```

Each prints its results; there is nothing to configure and no data to download —
the datasets are generated in-process with a seeded `RandomState`, so the output
is identical on every machine.

## What is where

| file | shows | read it when |
|---|---|---|
| `01_regression.mt` | data construction, `train_test_split`, `StandardScaler`, fitting five regressors, `score`, coefficients, a manual prediction | you want the shortest complete supervised workflow |
| `02_classification.mt` | a 3-class problem, stratified split, four classifiers, `confusion_matrix`, per-class precision/recall/F1, ROC-AUC on a binary sub-problem | you are evaluating a classifier and need to know which metrics to report |
| `03_clustering.mt` | `KMeans`, `AgglomerativeClustering`, `DBSCAN` and `GaussianMixture` on one dataset, internal indices (`silhouette`, `davies_bouldin`, `calinski_harabasz`), a k sweep, labelling new points | you have unlabelled data and no obvious k |
| `04_full_workflow.mt` | a leakage-safe `Pipeline`, `cross_val_score`, `GridSearchCV` over `step__param` names, nested CV, permutation importance + SHAP + PDP, save/load with an integrity check | you are modelling for real and want the whole professional loop |
| `05_gpt.mt` | `GPT` trained on a small corpus: the loss curve, `score` and perplexity, temperature and top-k sampling | you want to see a transformer's forward *and* backward pass written out by hand |
| `06_plots.mt` | 18 figures from real models — histograms, box/violin by class, pair plot, correlation matrix, confusion matrix, ROC, PR, learning curve, residuals, importance, SHAP waterfall, silhouette, scree — collected into `html/plots_report.html` | you have results and need them on a page |

The first six are the teaching sequence. The next twelve are a **coverage
catalogue**: every one of the 178 public classes and every one of the 394
module-level functions appears in at least one of them, in running code. They
are written to be read next to `documentation/api.md` — each section is one
class, one function, or one tight group, and the table it prints is the point.

| file | covers |
|---|---|
| `07_preprocessing.mt` | all 24 preprocessing classes — 7 scalers applied to the same matrix so the definitions are comparable, 7 encoders (label / one-hot / ordinal / target / binary / frequency / binariser), 4 imputers on a table with 14 missing cells, and the constructors (`PolynomialFeatures`, `Binarizer`, `KBinsDiscretizer`, `FunctionTransformer`, `OutlierClipper`, `SMOTE`) |
| `08_regression_zoo.mt` | all 30 regressors, held-out R² and RMSE in one table; the log-link GLMs on a positive target; `IsotonicRegression` on a single monotone feature; `MultiOutputRegressor` on two targets |
| `09_classification_zoo.mt` | all 27 classifiers: 22 on real-valued features, the 4 count-based naive Bayes variants on counts (they reject negative input), `MultiOutputClassifier` on two labels |
| `10_clustering_zoo.mt` | all 15 clusterers against a known truth — clusters found, noise, silhouette, Davies-Bouldin, Calinski-Harabasz and adjusted Rand side by side; hard vs soft assignment; which models can label a new point |
| `11_ensemble.mt` | all 10 combiners, each against the same single tree, for classification and regression; what a fitted ensemble contains; whether the members actually disagree |
| `12_decomposition_feature.mt` | all 10 decomposers on rank-2 data (with the reconstruction cost and a Johnson-Lindenstrauss check), all 11 feature transformers, and what selection is worth when columns outnumber rows |
| `13_model_selection.mt` | all 9 splitters with fold sizes, the CV entry points, all 5 search objects over `model__alpha`, and the nested-CV comparison |
| `14_anomaly_neighbors_forecast.mt` | all 10 anomaly detectors against 10 planted outliers, plus how much they agree; `NearestNeighbors` and the radius estimators; `ExponentialSmoothing` and `ARIMA` with `select_order` |
| `15_metrics.mt` | every metric on fixed predictions, grouped by what it punishes — so accuracy vs balanced accuracy, AUC vs log-loss, ARI vs homogeneity/completeness can be compared directly |
| `16_pipeline_explain_persist.mt` | all 5 pipeline objects, every explanation method (impurity, permutation, SHAP, LIME, PDP 1-D and 2-D, ICE, decision boundary) plus the `explain_prediction` dispatcher, and the text model format end to end |
| `17_numerics_layer.mt` | the arithmetic under the estimators: 9 distances and `mahalanobis`, 5 kernels, the log-domain activations, array/stat helpers, class weights and stratification, input validation, and the solvers (`lstsq_coef`, `ridge_fit`, `coord_descent_fit`, `glm_irls_fit`, the k-means steps) called one at a time |
| `18_engine_internals.mt` | what the classes call: linkage and eigen-decomposition under clustering, the score functions under `SelectKBest`, the fold builders and Bayesian machinery under the searches, probability alignment in ensembles, isolation-tree paths and COPOD/ECOD tails, the parameter plumbing in `Pipeline`, and the text codec under save/load |
| `19_frame_pipeline.mt` | a landlord `DataFrame` into a `Pipeline`: string selectors resolve by name, `get_feature_names_out()` derives from the frame, the names label the forest's importances, and a new frame goes through the fitted mapping | when your data arrives as a named table |

## Reading order

`01` → `02` → `03` → `04`. Each one introduces the vocabulary the next assumes:
`01` establishes `X`, `y` and the fit/score rhythm; `02` adds evaluation;
`03` drops the labels; `04` puts all of it behind a pipeline and a search.

`06_plots.mt` is the output side of the package: it fits two classifiers, a
regressor and a clusterer, then plots what they produced. It writes
`html/plots_report.html` (about 300 KB, 18 inline SVGs, no scripts, no network).

`05_gpt.mt` stands apart: it shares the protocol (`fit`, `score`, `get_params`,
`clone`) but not the problem. It takes about a minute because it trains a real
model by hand-derived backpropagation. Read
[`src/neural.mt`](../src/neural.mt) alongside it — the header explains the
architecture and why the attention gradient is written out.

`07`–`19` can be read in any order; each one stands alone. `17` and `18` are
the reference layer: they assume you already know what a model is for and want
to know what it is made of.

## Note on output formatting

Spid3r's `string(float)` prints the full binary expansion
(`0.9888999999999991`). The language gained `to_fixed`/`to_sci`/`format` in
1.5.5, but `to_fixed` rounds half-to-even and prints `-0.00`, which reads badly
in tables — so every example still calls `u.fmt_float(value, digits)` and
`u.pad_left` / `u.pad_right` from `src/utils.mt` (half-up rounding, no negative
zero). If you copy a snippet into your own program, copy those helpers too —
otherwise your columns will not line up.

One wrinkle worth knowing, because `07_preprocessing.mt` and `17_numerics_layer.mt`
hit it: `u.fmt_float` cannot render `NaN` (it compares against zero, and
comparing `NaN` throws), and its integer scaling overflows for magnitudes above
about 1e15. If a value may be missing or large, format it with a wrapper that
checks `v != v` and the magnitude first — that is what `fmt_any` in `07` and `f`
in `17` do.

## Note on construction

Write `Ridge(...)`. Since Spid3r 1.5.5 `new Ridge(...)` also works — the old
narrowed-static-type defect is fixed — but the bare form remains the convention:
every doc snippet, example and test uses it, and it is the only spelling that
also compiles on 1.5.4. See
[`documentation/limitations.md`](../documentation/limitations.md).

## Note on what the numbers mean

The zoo files report held-out scores, and several of them are *not* flattering:
`SVC` and `KernelSVM` score well below the linear models on the overlapping
three-blob problem in `09`, `HDBSCAN` collapses to a single cluster in `10`, and
`RandomSubspaceClassifier` loses to a plain tree in `11`. Those are the real
outputs, left in on purpose. `documentation/limitations.md` records which ones
are known defects and which are the models behaving correctly on data that does
not suit them.
