# Documentation

| document | read it when |
|---|---|
| [plotting.md](plotting.md) | you want to draw a result: the layer grammar, the 21 figures, reports, and what text-only SVG cannot do |
| [quickstart.md](quickstart.md) | you want to see the framework working, with real output from the shipped examples |
| [api.md](api.md) | you need an exact signature — every class, constructor, method, function and constant, generated from the sources |
| [architecture.md](architecture.md) | you are extending the package: layering, the estimator hierarchy, fitted-state and serialisation design, and the Spid3r constraints that shaped the code |
| [algorithms.md](algorithms.md) | you want to know what an estimator actually solves, and which approximations are documented |
| [limitations.md](limitations.md) | you are choosing an algorithm, or deciding whether to trust a result |
| [spec/task.txt](spec/task.txt) | you want the original brief this package was built against |
| [../html/doc.html](../html/doc.html) | you want all of it as one browsable page — task guides, every class and function, troubleshooting and the benchmarks, self-contained, with a filter box. **Start here.** |

## The one-paragraph version

`ml` is a Scikit-learn-shaped framework for Spid3r. Every fitted object derives
from `BaseEstimator` and answers `fit`, `predict`, `transform`, `score`,
`get_params`, `set_params`, `clone`, `get_state`, `set_state`, `kind`, `family`
and `is_fitted`. That uniformity is what makes `cross_val_score`, `GridSearchCV`,
`Pipeline` and `permutation_importance` written once instead of per algorithm.
All numerics — solves, factorisations, decompositions, the normal quantile,
scalar minimisation — are delegated to `landlord`; `ml` contributes estimators,
validation and glue. Fitted state is serialised through a declared field block
(Spid3r has no reflection) into a checksummed, code-free text format.

## Regenerating `api.md`

`api.md` is generated. Edit the modules, then:

```bash
python tools/gen_docs.py      # documentation/api.md
python tools/gen_facade.py    # src/lib.mt
python tools/gen_doc_html.py  # html/doc.html
```

`gen_docs.py` reads the same ownership table as `gen_facade.py`, so the reference
marks exactly the functions that `ml/lib` re-exports.
