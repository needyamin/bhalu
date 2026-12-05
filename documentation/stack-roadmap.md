# bhalu — integration & parity roadmap

*Status 2026-12-06. This is the bhalu slice of the stack plan. The full
roadmap — including the runtime prerequisites this document depends on and the
landlord-side phases — lives at
[`landlord/docs/stack-roadmap.md`](https://github.com/needyamin/landlord/blob/main/docs/stack-roadmap.md).*

## Where bhalu stands

| | today |
|---|---|
| surface | 22 modules, 346 functions, 178 classes |
| suites | 23/23 |
| vendored landlord | 0.6.0 (manifest-verified) |
| registry | 0.4.0 published |

Semantically close to scikit-learn: the estimator families are there
(SVM family, Gaussian processes, histogram boosting, HDBSCAN/OPTICS/BIRCH,
stacking/voting/blending, calibration, SMOTE, `IterativeImputer`,
`TargetEncoder`), plus ARIMA/exponential smoothing and a real decoder-only
transformer. The gaps are structural and performance-shaped, not algorithmic.

## Landed since the roadmap was written

| item | where it shows |
|---|---|
| **B1 DataFrame wiring** — every estimator takes a landlord `Frame`; `ColumnTransformer` selectors resolve by name; fitted models carry `feature_names_in_`; `get_feature_names_out()` derives from the frame, and a `Pipeline` delegates to its last transformer step so names survive the chain | `tests/test_frame.mt`, `examples/19_frame_pipeline.mt` |
| **B2.1 multi-label metrics** — `hamming_loss`, micro/macro/weighted/samples PRF over indicator matrices | `tests/test_metrics.mt` |
| **B2.2 `warm_start`** — forests, extra trees, gradient boosting and bagging extend an existing fit instead of rebuilding | `tests/test_ens.mt` |
| **P0.4 cross-check harness** — a NumPy-derived differential harness for preprocessing and metrics | `tools/crosscheck_numpy.py` |

The pipeline detail worth remembering: a `Pipeline` hands its **first** step the
caller's object, not the normalised matrix it builds for the rest. That is what
lets a `ColumnTransformer` at position 0 read a frame's column names — every
later step only ever sees arrays.

## What is missing, and what it depends on

### Can ship now (no runtime work needed)

| item | why it matters | effort |
|---|---|---|
| `sample_weight` audit | support it wherever statistically meaningful; `get_params()` must tell the truth about which estimators have it | M |
| tuned default hyper-parameters | defaults are reasonable, not tuned — needs a benchmark suite, not judgement | L |
| ONNX / PMML export | today only the native text format | L |
| label-ranking losses (`coverage_error`, `label_ranking_loss`) | the remaining hole in multi-label scoring | S |
| classifier chains | `MultiOutputClassifier` predicts each label independently | M |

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
2. All 23 suites green; the vendored landlord unchanged unless it is a
   documented upgrade.
3. A cross-check or suite covering the new behaviour, so it cannot regress
   silently.
4. `documentation/limitations.md` updated in the same commit — this file is
   the honest record, and a stale entry is worse than a missing one.
5. Registry releases in order: landlord, verify signature, bhalu, verify,
   commit the registry.
