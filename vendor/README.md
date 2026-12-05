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

## Staying current

Vendoring is a **pin, not a subscription**. When landlord ships a fix or a feature,
nothing here changes and nothing warns you — `ml` keeps running the release it was
stamped against. That is the point (reproducible builds) and the cost (you are
responsible for noticing).

`vendor/landlord.manifest.json` records the upstream version and a SHA-256 of every
vendored file, and `tools/vendor_check.py` compares reality against it:

| command | answers |
|---|---|
| `python tools/vendor_check.py verify` | has anyone edited `vendor/`? (exit 1 if so) |
| `python tools/vendor_check.py diff <checkout>` | what changed in a newer release? |
| `python tools/vendor_check.py stamp <checkout>` | record the release after upgrading |

`verify` is the one to run in CI and before a release: it is what turns "someone
patched a vendored file eight months ago" from an invisible fork into a failing
check. `diff` is the one to run when upstream announces a release — it lists changed
files with `+added -removed` line counts and, with `--patch`, the actual hunks, so
an upgrade is a reviewable diff rather than a blind copy-paste.

## Upgrading

1. `python tools/vendor_check.py diff <path-to-landlord-checkout>` — read what is
   actually changing before copying anything. If the only differences are files
   `ml` never imports, the upgrade may not be worth the churn.
2. Replace the contents of `vendor/landlord/` wholesale from the release.
3. `python tools/vendor_check.py stamp <path-to-landlord-checkout>` — records the new
   version and hashes. Commit this **in the same commit** as the files; a manifest
   that lags the tree is worse than no manifest.
4. `python tools/run_tests.py` — all 23 suites must pass unchanged.
5. `spid3r run benchmarks/run_benchmarks.mt > benchmarks/results.md` and commit the
   new table if timings moved materially.
6. `python tools/gen_doc_html.py` so the published page carries the new numbers.

The version floor is declared in `spider.toml` (`landlord = { version = "^0.6.0" }`).
Keep it in step with the manifest: the floor is what a package manager reads, the
manifest is what the vendored tree actually is.

> **Note on the sibling `landlord/` folder.** `Spid3r Packages/landlord` is not on
> `SPID3R_PATH` and is not what `ml` imports — `vendor/landlord/` wins because it sits
> inside this project. Upgrading the sibling package therefore does nothing for `ml`;
> only re-stamping `vendor/` does.

## Upgrade log

### 0.5.0 -> 0.6.0 (2026-12-06)

Same 30 files, no new modules. This is the L1 API-width batch: 12 files
rewritten, ~1,900 lines added. Four of the changes alter what a call *returns*,
which is why upstream took a minor bump.

Observable behaviour that changed upstream, and whether `ml` cares:

| upstream change | does `ml` use it? |
|---|---|
| `dot` dispatches on ndim — a 2-D x 2-D call returns a matrix, not a flattened scalar | no (`grep '\.dot(' src/` is empty) |
| `cov`/`corrcoef` return matrices with `rowvar`/`bias`/`ddof`/weights | no |
| `percentile` takes a list of `q`, plus `axis` and `method` | no |
| `tensordot` accepts axis pairs; `einsum` is a real engine; `norm` covers every ord; `histogram` has bin strategies | no |
| `genfromtxt`/`fromfile` exist, `loadtxt` is wider | no (`ml` reads no files but its own model format) |
| `linalg.mt` +420/-182, `linalgx.mt` +262/-98 — internal rewrites around the above | **the risky part**: `ml` calls `solve`, `svd`, `inv`, `cholesky`, `lstsq`, `matmul` and `transpose_axes` 55 times |

The risk was the linalg rewrite, not the renamed semantics, so it was tested
rather than argued: `ml`'s 23 suites were run against landlord 0.6.0 **before**
this re-vendor and passed unchanged, then again after. No source change was
needed in `ml` — the floor in `spider.toml` moved from `^0.5.0` to `^0.6.0`
because that is what the vendored tree now is.

### 0.4.1 -> 0.5.0 (2026-12-05)

21 -> 30 files. The nine new modules (`creation`, `advanced`, `ufunc`, `aggx`,
`random`, `linalgx`, `fftx`, `poly`, `npyio`) are vendored because `lib.mt`
imports them; `ml` itself calls none of them, so they cost tree size, not risk.

Observable behaviour that changed upstream, and whether `ml` cares:

| upstream change | does `ml` use it? |
|---|---|
| `fft`/`ifft`/`fft2` no longer return the conjugate for even n >= 4 | no (`grep fft src/` is empty) |
| `degrees`/`radians` conversion factors were swapped, now correct | no |
| `modulo` is floor-based, not C `fmod` | no |
| `digitize` returns 1-based bins | no |
| `dtype_of()` returns numpy names (`"float64"`, not `"float"`) | no (`ml` never calls it) |
| `MT19937.random()` builds 53-bit doubles | no (`ml`'s RandomState rides `rand.mt`, untouched) |
| `NDArray` gained an optional 4th field `dname` | **compatible** — all 158 `new NDArray(...)` call sites pass 3 args and `.dtype` still reports the storage kind |

So the upgrade is a safety win (0.4.x carried the defects above) with no
source changes required in `ml`: all suites passed on the first run.
