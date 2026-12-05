# bhalu — integration & parity roadmap

*Status 2026-12-05. This is the bhalu slice of the stack plan. The full
roadmap — including the runtime prerequisites this document depends on and the
landlord-side phases — lives at
[`landlord/docs/stack-roadmap.md`](https://github.com/needyamin/landlord/blob/main/docs/stack-roadmap.md).*

## Where bhalu stands

| | today |
|---|---|
| surface | 22 modules, 341 functions, 178 classes |
| suites | 22/22 |
| vendored landlord | 0.5.0 (manifest-verified) |
| registry | 0.3.1 published |

Semantically close to scikit-learn: the estimator families are there
(SVM family, Gaussian processes, histogram boosting, HDBSCAN/OPTICS/BIRCH,
stacking/voting/blending, calibration, SMOTE, `IterativeImputer`,
`TargetEncoder`), plus ARIMA/exponential smoothing and a real decoder-only
transformer. The gaps are structural and performance-shaped, not algorithmic.

## What is missing, and what it depends on

### Can ship now (no runtime work needed)

| item | why it matters | effort |
|---|---|---|
| **DataFrame wiring** — landlord already has a DataFrame engine and bhalu ignores it. Estimators should accept a `Frame`, `ColumnTransformer` selectors should resolve by name, fitted models should carry feature names, and `get_feature_names_out()` should derive from the frame. | cheapest large ergonomics win in the entire stack | M+S |
| multi-label metrics (`hamming_loss`, micro/macro/samples `f1`, label ranking) | `MultiOutputClassifier` cannot be scored properly today | M |
| `warm_start` for trees, forests and boosting | refitting from scratch blocks incremental workflows | M |
| `sample_weight` audit | support it wherever statistically meaningful; `get_params()` must tell the truth about which estimators have it | M |
| tuned default hyper-parameters | defaults are reasonable, not tuned — needs a benchmark suite, not judgement | L |
| ONNX / PMML export | today only the native text format | L |
| a NumPy-derived cross-check harness | the 5-defect tool that exists for landlord does not exist here; preprocessing + metrics is the highest-value slice | M |

### Blocked by the spid3r runtime

| item | blocked by | what it buys |
|---|---|---|
| targeting the native backend | R5 — the backend currently panics compiling parts of this package | ~40× on elementwise loops, the largest lever available |
| sparse-input support | L4 — CSR/CSC/COO in landlord, which itself needs views (R2) | `OneHotEncoder` on high-cardinality columns becomes survivable |
| transformer at real scale | R6 — measured throughput is ~1.1M multiply-adds/s on the VM | a usable `neural` module |

The honest performance picture: `Ridge` on 2000×8 fits in 81 ms, but
`KNeighborsRegressor.predict` on the same data takes 87 seconds and
`AgglomerativeClustering` 7.5 s. These are correct, not fast. Until the
runtime work lands, prefer models whose cost is linear in `n`.

## Deliberately out of scope

GPU; autograd (meaningless before operator dispatch exists); replicating BLAS
in pure Spid3r (slower than what exists); MCMC / GAM / mixed models / survival
(separate libraries by design).

## Definition of done for any item

1. Implementation in `src/`, never in `vendor/` — vendor stays verbatim.
2. All 22 suites green; the vendored landlord unchanged unless it is a
   documented upgrade.
3. A cross-check or suite covering the new behaviour, so it cannot regress
   silently.
4. `documentation/limitations.md` updated in the same commit — this file is
   the honest record, and a stale entry is worse than a missing one.
5. Registry releases in order: landlord, verify signature, bhalu, verify,
   commit the registry.
