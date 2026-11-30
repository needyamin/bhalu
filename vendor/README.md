# `vendor/` — third-party code, verbatim

`vendor/landlord/` is the [landlord](https://github.com/spid3r-lang/landlord)
numerical package, copied in unmodified so that `ml` runs with no install step at
all. Every `.mt` file here is upstream's.

| module | what `ml` takes from it |
|---|---|
| `linalg.mt` | `solve`, `lstsq`, `cholesky`, `svd`, `eig`, `qr`, `inv`, `pinv`, `det` |
| `numerics.mt` | normal/t/chi-square quantiles, `erf`, root finding |
| `optimize.mt` | scalar minimisation (L-BFGS-style) |
| `distributions.mt` | densities and CDFs used by the statistical models |
| `rand.mt` | the MT19937 core behind `ml`'s `RandomState` |
| `core.mt` | `NDArray` — the single array type the whole framework uses |
| `stats.mt` | means, variances, correlations, histograms |
| `lib.mt` | the flat facade, imported as `ll` throughout `src/` |

`ml` imports it as `import "landlord/lib" as ll;`. All linear algebra, all
factorisations, all quantiles and all scalar optimisation come from here — `ml`
contributes estimators, validation and glue, not numerics. That split is why the
`ml` sources stay readable.

## Rules

- **Do not edit anything under `vendor/landlord/`.** A local fix becomes an
  invisible fork: the next upgrade silently reverts it, and the difference never
  shows up in review.
- If something is genuinely broken upstream, fix it in `ml` — wrap the call, work
  around it, and note the workaround in `documentation/limitations.md`.
- `vendor/landlord/tests.mt` is upstream's own suite, not ours. `tools/run_tests.py`
  runs `tests/test_*.mt` only, so it is never picked up by accident.

## Upgrading

1. Replace the contents of `vendor/landlord/` wholesale from the upstream release.
2. `python tools/run_tests.py` — all 16 suites must pass unchanged.
3. `spid3r run benchmarks/run_benchmarks.mt > benchmarks/results.md` and commit the
   new table if timings moved materially.
4. `python tools/gen_doc_html.py` so the published page carries the new numbers.

The version floor is declared in `spider.toml` (`landlord = { version = ">=0.4.0" }`).
