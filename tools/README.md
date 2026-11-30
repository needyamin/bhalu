# `tools/` — build and verification scripts

Python 3, standard library only. No install step, no dependencies, no virtualenv.
All four are run from the package root.

| script | writes | run it when |
|---|---|---|
| `gen_facade.py` | `src/lib.mt` | you added, renamed or re-typed a `public fn` |
| `gen_docs.py` | `documentation/api.md` | you changed a signature, a default or a `///` doc comment |
| `gen_doc_html.py` | `html/doc.html` | after either of the above, or after `benchmarks/results.md` changes |
| `run_tests.py` | nothing (runs the suites) | before every commit |

```bash
python tools/gen_facade.py
python tools/gen_docs.py
python tools/gen_doc_html.py
python tools/run_tests.py
```

## Why generation instead of hand-writing

Three artefacts would otherwise be maintained by hand and would drift:
`src/lib.mt` (326 re-exports), `documentation/api.md` (4567 lines)
and `html/doc.html` (~240 KB). Each generator reads the real sources — class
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
python tools/run_tests.py              # all 18 suites, about 70 s
python tools/run_tests.py -v           # echo each program's output
python tools/run_tests.py reg pipe     # substring filters on the suite name
```

It shells out to `spid3r run` for each `tests/test_*.mt`, reports pass/fail and
elapsed time per suite, and exits non-zero if any suite fails — which is what CI
should key on.
