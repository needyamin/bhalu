"""Generate `documentation/api.md` from the `ml` sources.

The reference is derived from the real code, never hand-maintained:

  * every `public class` (name, base class, `///` doc comment, constructor
    signature, public methods)
  * every top-level `public fn` (signature + `///` doc comment)
  * every exported constant

Run from the package root:

    python tools/gen_docs.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "documentation" / "api.md"

# the facade generator owns the list of names that `ml/lib` re-exports
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_facade  # noqa: E402

PROTOCOL = {
    "fit", "predict", "predict_proba", "transform", "fit_transform", "score",
    "get_params", "set_params", "clone", "get_state", "set_state", "kind",
    "is_fitted", "decision_function", "predict_score", "get_metadata",
    "set_metadata",
}


def ml_version() -> str:
    """The version the code reports — read from the source, never typed here."""
    text = (SRC / "utils.mt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r'public const ML_VERSION: string = "([^"]+)"', text)
    return m.group(1) if m else "0.0.0"


def facade_names() -> set[str]:
    """Names that `ml/lib` re-exports (same rules as gen_facade)."""
    seen: dict[str, str] = {}
    for mod, _alias in gen_facade.MODULES:
        path = SRC / f"{mod}.mt"
        if not path.exists():
            continue
        for name, _params, _ret in gen_facade.parse_functions(
                path.read_text(encoding="utf-8")):
            if name in gen_facade.EXCLUDE:
                continue
            if name in seen:
                if gen_facade.OWNERS.get(name) != mod:
                    continue
            seen[name] = mod
    return set(seen)

# (module, section title, one-line purpose) — the order is the reading order
MODULES = [
    ("utils", "Utilities", "random state, array helpers, distances, kernels, sampling, CV indices"),
    ("core", "Core", "validation and the estimator hierarchy"),
    ("preprocessing", "Preprocessing", "scalers, encoders, imputers, feature construction"),
    ("regression", "Regression", "continuous-target estimators"),
    ("classification", "Classification", "discrete-target estimators"),
    ("cluster", "Clustering", "unsupervised partitioning"),
    ("neighbors", "Neighbors", "nearest-neighbour queries and radius estimators"),
    ("forecast", "Forecasting", "exponential smoothing and ARIMA time-series models"),
    ("ensemble", "Ensemble", "voting, bagging, stacking, boosting"),
    ("decomposition", "Decomposition", "linear and manifold dimensionality reduction"),
    ("feature", "Feature engineering", "scoring, selection, importance"),
    ("model_selection", "Model selection", "splitters, cross-validation, search"),
    ("metrics", "Metrics", "classification, regression and clustering scores"),
    ("anomaly", "Anomaly detection", "outlier and novelty detectors"),
    ("pipeline", "Pipelines", "composition, caching, column routing"),
    ("explain", "Explainability", "importance, SHAP, LIME, partial dependence"),
    ("persistence", "Persistence", "versioned text model format"),
    ("neural", "Neural", "a character-level transformer trained from scratch"),
    ("plot", "Plotting", "SVG figures, a layer grammar and an HTML report"),
]


def split_top(text: str) -> list[str]:
    out, buf, depth, quote = [], [], 0, None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    if buf:
        out.append("".join(buf))
    return [p.strip() for p in out if p.strip()]


def balanced(text: str, i: int) -> int:
    """Index just past the bracket group opening at text[i].

    Line comments are skipped: prose like "each head's own Q, K, V" contains an
    apostrophe, and treating it as a string delimiter swallows the closing brace
    and silently merges the next class into this one.
    """
    opener = text[i]
    closer = {"(": ")", "{": "}", "[": "]"}[opener]
    depth = 0
    quote = None
    j = i
    while j < len(text):
        ch = text[j]
        if quote:
            if ch == quote and text[j - 1] != "\\":
                quote = None
        elif ch == "/" and text[j + 1:j + 2] == "/":
            nl = text.find("\n", j)
            if nl < 0:
                return len(text)
            j = nl
            ch = "\n"
        elif ch in "\"'":
            quote = ch
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return len(text)


def doc_above(lines: list[str], idx: int) -> str:
    """Collect the `///` block immediately above line `idx`."""
    block: list[str] = []
    k = idx - 1
    while k >= 0:
        s = lines[k].strip()
        if s.startswith("///"):
            block.append(s[3:].strip())
            k -= 1
            continue
        if s == "" and not block:
            k -= 1
            continue
        break
    block.reverse()
    return " ".join(b for b in block if b).strip()


def fn_sig(params: str) -> str:
    """`a: float = 1.0, b` -> markdown-friendly `a = 1.0, b` argument list."""
    parts = []
    for p in split_top(params):
        name = p
        for sep in ("=", ":"):
            idx = name.find(sep)
            if idx >= 0:
                name = name[:idx]
        name = name.strip()
        default = ""
        if "=" in p:
            default = p[p.find("=") + 1:].strip()
        parts.append(f"{name}={default}" if default else name)
    return ", ".join(parts)


def parse_module(path: Path):
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")

    classes = []
    for m in re.finditer(r"^public class ([A-Za-z_][A-Za-z_0-9]*)(?:\s+extends\s+([A-Za-z_][A-Za-z_0-9]*))?\s*\{", text, re.M):
        name, base = m.group(1), m.group(2) or ""
        body_start = m.end() - 1
        body_end = balanced(text, body_start)
        body = text[body_start:body_end]
        line_no = text.count("\n", 0, m.start())

        ctor = ""
        cm = re.search(r"\n\s*fn new\s*\(", body)
        if cm:
            p_open = body.index("(", cm.end() - 1)
            p_close = balanced(body, p_open)
            ctor = body[p_open + 1:p_close - 1].strip()

        methods = []
        for mm in re.finditer(r"^    public fn ([A-Za-z_][A-Za-z_0-9]*)\s*\(", body, re.M):
            p_open = body.index("(", mm.end() - 1)
            p_close = balanced(body, p_open)
            params = body[p_open + 1:p_close - 1].strip()
            if params.startswith("self"):
                params = params[4:].lstrip(", ")
            methods.append((mm.group(1), params))

        classes.append({
            "name": name,
            "base": base,
            "doc": doc_above(lines, line_no),
            "ctor": ctor,
            "methods": methods,
        })

    fns = []
    for m in re.finditer(r"^public fn ([A-Za-z_][A-Za-z_0-9]*)\s*\(", text, re.M):
        p_open = m.end() - 1
        p_close = balanced(text, p_open)
        params = text[p_open + 1:p_close - 1].strip()
        rest = text[p_close:]
        brace = rest.find("{")
        ret = ""
        head = rest[:brace].strip()
        if head.startswith("->"):
            ret = head[2:].strip()
        line_no = text.count("\n", 0, m.start())
        fns.append({
            "name": m.group(1),
            "params": params,
            "ret": ret,
            "doc": doc_above(lines, line_no),
        })

    consts = re.findall(r"^public const ([A-Za-z_][A-Za-z_0-9]*)\s*=", text, re.M)
    return classes, fns, consts


def main() -> int:
    out: list[str] = []
    w = out.append
    facade = facade_names()

    total_classes = total_fns = 0
    parsed = {}

    for mod, title, purpose in MODULES:
        path = SRC / f"{mod}.mt"
        if not path.exists():
            continue
        classes, fns, consts = parse_module(path)
        parsed[mod] = (title, purpose, classes, fns, consts)
        total_classes += len(classes)
        total_fns += len(fns)

    w("# SPID3R ML — API reference")
    w("")
    w("Generated from the sources by `tools/gen_docs.py`. Do not edit by hand.")
    w("")
    w(f"- `ml` version {ml_version()}")
    w(f"- {total_classes} classes (estimators, transformers, splitters, search objects, bases)")
    w(f"- {total_fns} module-level functions, "
      f"{len(facade)} of them re-exported by `ml/lib`")
    w("")
    w("Every class and function lives in one of the modules below. Import the")
    w("module to reach the functions, and import the class by name to construct")
    w("it:")
    w("")
    w("```spid3r")
    w('import "bhalu/lib" as ml;')
    w('import { Ridge, RandomForestRegressor } from "bhalu/regression";')
    w('import { StandardScaler } from "bhalu/preprocessing";')
    w("")
    w("let sc = StandardScaler();")
    w("let model = Ridge(0.5);")
    w("```")
    w("")
    w("`ml/lib` re-exports every public function in the table of contents below.")
    w("Classes are not re-exported; take them from their own module so the type")
    w("checker can resolve the name in return annotations.")
    w("")

    # ---- table of contents ------------------------------------------------
    w("## Contents")
    w("")
    for mod, title, purpose, classes, fns, consts in [
        (m, *parsed[m]) for m, _t, _p in MODULES if m in parsed
    ]:
        w(f"- [{title}](#{title.lower().replace(' ', '-')}) — {purpose} "
          f"({len(classes)} classes, {len(fns)} functions)")
    w("")

    # ---- per module -------------------------------------------------------
    for mod, title, purpose, classes, fns, consts in [
        (m, *parsed[m]) for m, _t, _p in MODULES if m in parsed
    ]:
        w(f"## {title}")
        w("")
        w(f"`ml/{mod}` — {purpose}.")
        w("")

        if consts:
            w("**Constants**")
            w("")
            for c in consts:
                w(f"- `{c}`")
            w("")

        if classes:
            w("### Classes")
            w("")
            w("| Class | Base | Constructor |")
            w("|---|---|---|")
            for c in classes:
                ctor = fn_sig(c["ctor"]) if c["ctor"] else "—"
                base = f"`{c['base']}`" if c["base"] else "—"
                w(f"| `{c['name']}` | {base} | `{ctor}` |")
            w("")
            for c in classes:
                w(f"#### `{c['name']}`")
                w("")
                if c["base"]:
                    w(f"Extends `{c['base']}`.")
                    w("")
                if c["doc"]:
                    w(c["doc"])
                    w("")
                if c["ctor"]:
                    w("```spid3r")
                    w(f"{c['name']}({c['ctor']})")
                    w("```")
                    w("")
                extra = [(n, p) for n, p in c["methods"] if n not in PROTOCOL]
                if extra:
                    w("Methods beyond the estimator protocol:")
                    w("")
                    for n, p in extra:
                        w(f"- `{n}({fn_sig(p)})`")
                    w("")

        if fns:
            w("### Functions")
            w("")
            for f in fns:
                sig = f"ml.{f['name']}({f['params']})"
                if f["ret"]:
                    sig += f" -> {f['ret']}"
                w("```spid3r")
                w(sig)
                w("```")
                if f["doc"]:
                    w("")
                    w(f["doc"])
                if f["name"] not in facade:
                    w("")
                    w("*Module helper — call it through the module alias "
                      f"(`ml.{mod}`), it is not re-exported by `ml/lib`.*")
                w("")

    w("## Estimator protocol")
    w("")
    w("Every fitted object derives from `BaseEstimator` in `ml/core` and answers")
    w("the same calls:")
    w("")
    w("| Call | Meaning |")
    w("|---|---|")
    w("| `fit(X, y, sample_weight)` | train; `y` is ignored by transformers and clusterers |")
    w("| `predict(X)` | regressors, classifiers, clusterers, detectors |")
    w("| `predict_proba(X)` | classifiers |")
    w("| `transform(X)` | transformers |")
    w("| `fit_transform(X, y)` | fit then transform |")
    w("| `score(X, y)` | default metric: R² for regressors, accuracy for classifiers. "
      "Four clusterers define it too (−inertia, or mean log-likelihood for `GaussianMixture`); "
      "transformers and outlier detectors throw |")
    w("| `get_params()` | constructor parameters, plus `step__param` aliases in a pipeline |")
    w("| `set_params(map)` / `set_param(name, value)` | write parameters back; rejects unknown keys; returns `self` |")
    w("| `clone()` | unfitted copy with the same parameters |")
    w("| `get_state()` / `set_state(m)` | fitted attributes, for persistence |")
    w("| `kind()` | the **class name** (`\"Ridge\"`) — used in error messages and as the persistence key |")
    w("| `family()` | the **family** (`\"regressor\"`, `\"classifier\"`, `\"clusterer\"`, `\"transformer\"`, `\"outlier_detector\"`) — used for default scoring |")
    w("| `is_fitted()` | whether `fit` has run |")
    w("| `describe()` | one-line summary, e.g. `Ridge(alpha=1.0, fit_intercept=true)` |")
    w("| `get_metadata()` / `set_metadata(key, value)` | free-form user metadata |")
    w("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(out)} lines, {total_classes} classes, {total_fns} functions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
