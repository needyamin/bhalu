# `examples/` — six runnable scripts

Every file is a complete program, not a fragment. Run from the package root:

```bash
spid3r run examples/01_regression.mt
```

Each prints its results; there is nothing to configure and no data to download —
the datasets are generated in-process with a seeded `RandomState`, so the output
is identical on every machine.

| file | shows | read it when |
|---|---|---|
| `01_regression.mt` | data construction, `train_test_split`, `StandardScaler`, fitting five regressors, `score`, coefficients, a manual prediction | you want the shortest complete supervised workflow |
| `02_classification.mt` | a 3-class problem, stratified split, four classifiers, `confusion_matrix`, per-class precision/recall/F1, ROC-AUC on a binary sub-problem | you are evaluating a classifier and need to know which metrics to report |
| `03_clustering.mt` | `KMeans`, `AgglomerativeClustering`, `DBSCAN` and `GaussianMixture` on one dataset, internal indices (`silhouette`, `davies_bouldin`, `calinski_harabasz`), a k sweep, labelling new points | you have unlabelled data and no obvious k |
| `04_full_workflow.mt` | a leakage-safe `Pipeline`, `cross_val_score`, `GridSearchCV` over `step__param` names, nested CV, permutation importance + SHAP + PDP, save/load with an integrity check | you are modelling for real and want the whole professional loop |
| `05_gpt.mt` | `GPT` trained on a small corpus: the loss curve, `score` and perplexity, temperature and top-k sampling | you want to see a transformer's forward *and* backward pass written out by hand |
| `06_plots.mt` | 18 figures from real models — histograms, box/violin by class, pair plot, correlation matrix, confusion matrix, ROC, PR, learning curve, residuals, importance, SHAP waterfall, silhouette, scree — collected into `html/plots_report.html` | you have results and need them on a page |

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

## Note on output formatting

Spid3r's `string(float)` prints the full binary expansion
(`0.9888999999999991`). The language gained `to_fixed`/`to_sci`/`format` in
1.5.5, but `to_fixed` rounds half-to-even and prints `-0.00`, which reads badly
in tables — so every example still calls `u.fmt_float(value, digits)` and
`u.pad_left` / `u.pad_right` from `src/utils.mt` (half-up rounding, no negative
zero). If you copy a snippet into your own program, copy those helpers too —
otherwise your columns will not line up.

## Note on construction

Write `Ridge(...)`. Since Spid3r 1.5.5 `new Ridge(...)` also works — the old
narrowed-static-type defect is fixed — but the bare form remains the convention:
every doc snippet, example and test uses it, and it is the only spelling that
also compiles on 1.5.4. See
[`documentation/limitations.md`](../documentation/limitations.md).
