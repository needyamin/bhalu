# `tools/` — build and verification scripts

Python 3, standard library only. No install step, no dependencies, no virtualenv.
All seven are run from the package root.

| script | writes | run it when |
|---|---|---|
| `gen_facade.py` | `src/lib.mt` | you added, renamed or re-typed a `public fn` |
| `gen_docs.py` | `documentation/api.md` | you changed a signature, a default or a `///` doc comment |
| `gen_doc_html.py` | `html/doc.html` | after either of the above, or after `benchmarks/results.md` changes |
| `run_tests.py` | nothing (runs the suites) | before every commit |
| `check_installable.py` | nothing (builds a temp vendor/ layout) | before every publish |
| `check_docs.py` | nothing (runs the README/quickstart programs) | after editing a `spid3r` block in the docs |
| `vendor_check.py` | `vendor/landlord.manifest.json` (stamp only) | in CI, and whenever landlord ships a release |

```bash
python tools/gen_facade.py
python tools/gen_docs.py
python tools/gen_doc_html.py
python tools/run_tests.py
python tools/check_installable.py
python tools/check_docs.py
python tools/vendor_check.py verify
```

## Why generation instead of hand-writing

Three artefacts would otherwise be maintained by hand and would drift:
`src/lib.mt` (346 re-exports), `documentation/api.md` (~5000 lines)
and `html/doc.html` (~245 KB). Each generator reads the real sources — class
declarations, constructor signatures, `///` comments, line counts — so a
signature change cannot leave a stale document behind.

`gen_docs.py` and `gen_doc_html.py` share the `OWNERS` table defined in
`gen_facade.py`, which is why the reference marks exactly the functions the facade
re-exports and nothing else.

## Ordering matters

`gen_facade.py` → `gen_docs.py` → `gen_doc_html.py`. The docs generators read
`src/`, not `src/lib.mt`, so a stale facade will not corrupt the reference — but
running the facade first keeps the three outputs describing the same commit.

## Adding a public function

1. Write it in its module with a `///` doc comment above it.
2. Add the name to `OWNERS` in `gen_facade.py`.
3. Regenerate all three artefacts.
4. `python tools/run_tests.py` — `test_lib.mt` will catch a facade that does not
   compile.

## `run_tests.py`

```bash
python tools/run_tests.py              # all 23 suites, about 105 s
python tools/run_tests.py -v           # echo each program's output
python tools/run_tests.py reg pipe     # substring filters on the suite name
```

It shells out to `spid3r run` for each `tests/test_*.mt`, reports pass/fail and
elapsed time per suite, and exits non-zero if any suite fails — which is what CI
should key on.

## `check_docs.py`

A fenced `spid3r` block that has both `import` and `fn main` reads as a program
the reader is meant to save and run. This runs exactly those blocks — in the
flattened `vendor/<pkg>/` layout, so the imports resolve the way they do after
`spkg install` — and fails on the first one that does not compile.

Narrative fragments are skipped by design: they are excerpts of an example that
already runs in `examples/`.

```bash
python tools/check_docs.py         # exit 0 if every program block runs
python tools/check_docs.py -v      # keep the temp dir, echo each program's output
```

It caught two real defects the day it was written: the quickstart's "protocol in
one page" program never defined `X`/`y`, and the README's regression block called
`ll.from_list`, which landlord does not export.

## `check_installable.py`

The test suites run against the repository layout, which is **not** the layout a
user gets. `spkg install` flattens `src/` into `vendor/bhalu/`, so a module that
imports `"src/utils"` resolves in the repo and fails for every consumer — there is
no `src/` directory after install.

```bash
python tools/check_installable.py        # exit 0 if a consumer can import it
python tools/check_installable.py -v     # keep the temp dir, echo the output
```

It does two things: scans `src/` for `"src/"`-prefixed imports (fast, points at the
exact file and line), then copies the modules flat into a temp `vendor/bhalu/`
alongside `vendor/landlord/` and runs a smoke program that fits a model and
transforms an array. bhalu 0.1.0 shipped 38 such imports across five modules and
passed all 23 suites while being unimportable; this is the check that catches it.

Run it before every publish. A package that fails here will publish successfully
and then fail on the first `import` a user writes.

## `vendor_check.py`

`vendor/landlord/` is a pinned copy of the landlord package (see `vendor/README.md`),
so upstream fixes never arrive on their own. This script makes that pin explicit and
checkable:

```bash
python tools/vendor_check.py verify                          # CI gate: exit 1 if vendor/ drifted
python tools/vendor_check.py diff <path-to-landlord-checkout> # what changed upstream?
python tools/vendor_check.py diff <checkout> --patch          # ...with the actual hunks
python tools/vendor_check.py stamp <checkout>                 # record a new release
```

`verify` hashes every vendored file against `vendor/landlord.manifest.json` and
reports three kinds of drift: `EDITED` (a local patch that will vanish on the next
upgrade), `MISSING` and `EXTRA`. Line endings are normalised to LF before hashing,
so a fresh clone with `autocrlf` enabled still verifies clean.

`diff` compares the vendored tree with any landlord checkout and prints the version
change plus per-file `+added -removed` counts — enough to decide whether an upgrade
is worth it before touching anything. Files that `ml` never imports still show up,
which is the useful signal: a release that only touches `timeseries.mt` cannot break
this package.
