#!/usr/bin/env python3
"""tools/crosscheck_numpy.py — differential test of bhalu against real NumPy.

Hand-written tests can freeze a shared misconception in place: if an expected
value was written by hand and is wrong, both the test and the implementation
agree on the wrong answer. This tool derives every expectation from NumPy
expressions at runtime, emits one Spid3r program that exercises the same
inputs, runs it with `spid3r run`, parses the `@@label payload` lines and
compares them numerically. Scikit-learn is not installed here, so the
sklearn-specific averaging rules are written out as NumPy formulas rather
than copied as magic constants (see ``prf`` / ``prf_matrix`` below).

Adapted from landlord's ``tools/crosscheck_numpy.py`` (arr_expr /
parse_payload / compare / build_registry / build_source). That repo is not
modified by this tool.

Usage:
    python tools/crosscheck_numpy.py              # run everything
    python tools/crosscheck_numpy.py -v           # per-case detail
    python tools/crosscheck_numpy.py -k samples   # labels containing "samples"
    python tools/crosscheck_numpy.py --keep       # keep the generated .mt file

Exit code is 0 only when every case passes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.join(ROOT, "build", "tmp")
GEN_FILE = os.path.join(GEN_DIR, "crosscheck.mt")

# bhalu's reductions walk the data in language-level order, so 1e-9 relative
# is far tighter than any real disagreement while still ignoring last-bit
# noise from different summation orders.
RTOL = 1e-9
ATOL = 1e-12


# ---------------------------------------------------------------------------
# Spid3r literal emission
# ---------------------------------------------------------------------------

def num_lit(v) -> str:
    """Render a Python scalar as a Spid3r literal."""
    if isinstance(v, (bool, np.bool_)):
        return "true" if bool(v) else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    f = float(v)
    if np.isnan(f):
        return "nan()"
    if np.isinf(f):
        return "inf()" if f > 0 else "-inf()"
    return repr(f)


def arr_lit(a) -> str:
    """Render a NumPy array as a nested `list(...)` expression."""
    a = np.asarray(a)
    if a.ndim == 0:
        return num_lit(a.item())
    return "list(" + ", ".join(arr_lit(x) for x in a) + ")"


def arr_expr(a) -> str:
    """A Spid3r expression that builds the given array.

    bhalu's ``core.to_1d`` / ``core.to_2d`` accept plain nested lists, so no
    ``ll.array`` wrapper is needed (unlike landlord's harness).
    """
    return arr_lit(a)


def flat(a) -> np.ndarray:
    return np.asarray(a, dtype=float).ravel()


# ---------------------------------------------------------------------------
# NumPy-derived expectations for the sklearn-specific averaging rules
# ---------------------------------------------------------------------------

def prf_one(tp, pred, true, kind: str, beta: float = 1.0) -> float:
    """One set of sufficient statistics -> precision / recall / F-beta.

    Mirrors sklearn's ``_prf_divide`` with ``zero_division=0``: a 0/0 division
    yields 0, not NaN. ``pred`` is TP+FP and ``true`` is TP+FN.
    """
    b2 = beta * beta

    def div(num, den):
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        return np.divide(num, den, out=np.zeros_like(num), where=den != 0)

    if kind == "precision":
        return float(div(tp, pred))
    if kind == "recall":
        return float(div(tp, true))
    p, r = div(tp, pred), div(tp, true)
    # F-beta = (1+b^2) p r / (b^2 p + r), with a zero denominator -> 0.
    den = b2 * p + r
    return float(np.divide((1 + b2) * p * r, den,
                           out=np.zeros_like(p), where=den != 0))


def prf_matrix(y_true, y_pred, kind: str, average: str, beta: float = 1.0) -> float:
    """sklearn's multilabel-indicator averaging, computed with NumPy.

    Columns are labels, rows are samples. sklearn's multilabel confusion
    counts *all* cells of the indicator matrix (it does not slice by the
    inferred 0/1 label values):

      * micro    -- sum TP, TP+FP and TP+FN over every cell, then divide once;
      * macro    -- score each column independently and take an unweighted
                    mean, including columns with zero support (score 0);
      * weighted -- score each column and weight by its true-support count;
      * samples  -- score each row independently and take the mean over rows.

    Every 0/0 division follows zero_division=0.
    """
    yt = np.asarray(y_true) == 1
    yp = np.asarray(y_pred) == 1
    tp = (yt & yp)
    rows = {
        "micro": (np.array([tp.sum()]), np.array([yp.sum()]), np.array([yt.sum()])),
        "macro": (tp.sum(axis=0), yp.sum(axis=0), yt.sum(axis=0)),
        "weighted": (tp.sum(axis=0), yp.sum(axis=0), yt.sum(axis=0)),
        "samples": (tp.sum(axis=1), yp.sum(axis=1), yt.sum(axis=1)),
    }
    t, p, tr = rows[average]
    scores = np.array([prf_one(t[i], p[i], tr[i], kind, beta) for i in range(len(t))])
    if average in ("micro", "samples"):
        return float(scores.mean())
    if average == "macro":
        return float(scores.mean())
    weights = tr
    return float(np.average(scores, weights=weights) if weights.sum() else 0.0)


def prf_binary(y_true, y_pred, kind: str, beta: float = 1.0) -> float:
    """Binary 1-D precision / recall / F-beta from NumPy counts."""
    yt, yp = np.asarray(y_true) == 1, np.asarray(y_pred) == 1
    return prf_one((yt & yp).sum(), yp.sum(), yt.sum(), kind, beta)


def confusion(y_true, y_pred, labels) -> np.ndarray:
    """Unnormalised confusion matrix with an explicit label order."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    return np.array([[np.sum((yt == a) & (yp == b)) for b in labels] for a in labels])


# ---------------------------------------------------------------------------
# Case registry
# ---------------------------------------------------------------------------

class Registry:
    def __init__(self) -> None:
        self.cases: list[dict] = []

    def add(self, label: str, expr: str, want, kind: str = "array",
            rtol: float = RTOL, atol: float = ATOL) -> None:
        self.cases.append({
            "label": label, "expr": expr, "want": flat(want),
            "kind": kind, "rtol": rtol, "atol": atol,
        })


def build_registry() -> Registry:
    reg = Registry()

    # --- inputs (chosen by hand; every *expectation* below is derived) ----
    # 1-D binary: precision != recall != f1, so all three are distinguishable.
    y1 = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    p1 = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    # 2-D binary indicator matrix: 4 samples x 3 labels.
    yt2 = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=float)
    yp2 = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)

    y1e, p1e = arr_expr(y1), arr_expr(p1)
    yt2e, yp2e = arr_expr(yt2), arr_expr(yp2)

    # --- 1-D classification ---------------------------------------------
    reg.add("acc.binary", f"ml.accuracy_score({y1e}, {p1e})",
            np.mean(y1 == p1), kind="scalar")
    for label, kind in (("precision", "precision"), ("recall", "recall"), ("f1", "f1")):
        reg.add(f"{label}.binary", f"ml.{label}_score({y1e}, {p1e})",
                prf_binary(y1, p1, kind), kind="scalar")
    reg.add("hamming.binary", f"ml.hamming_loss({y1e}, {p1e})",
            np.mean(y1 != p1), kind="scalar")
    cm = confusion(y1, p1, [0.0, 1.0])
    reg.add("confusion.binary",
            f'll.flatten(ml.confusion_matrix({y1e}, {p1e}, list(0.0, 1.0))).to_list()',
            cm)

    # --- 2-D indicator matrix: micro / macro / weighted / samples --------
    for average in ("micro", "macro", "weighted", "samples"):
        for label, kind in (("precision", "precision"), ("recall", "recall"),
                            ("f1", "f1")):
            reg.add(f"{label}.{average}",
                    f'ml.{label}_score({yt2e}, {yp2e}, "{average}")',
                    prf_matrix(yt2, yp2, kind, average), kind="scalar")
    reg.add("hamming.multilabel", f"ml.hamming_loss({yt2e}, {yp2e})",
            np.mean(yt2 != yp2), kind="scalar")

    # --- regression ------------------------------------------------------
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([1.1, 1.9, 3.2, 3.8, 5.2])
    ae, be = arr_expr(a), arr_expr(b)
    reg.add("reg.mae", f"ml.mean_absolute_error({ae}, {be})",
            np.mean(np.abs(a - b)), kind="scalar")
    reg.add("reg.mse", f"ml.mean_squared_error({ae}, {be})",
            np.mean((a - b) ** 2), kind="scalar")
    ss_res = np.sum((a - b) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    reg.add("reg.r2", f"ml.r2_score({ae}, {be})",
            1.0 - ss_res / ss_tot, kind="scalar")

    # --- preprocessing ---------------------------------------------------
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    xe = arr_expr(X)
    reg.add("scale.standard",
            f"ll.flatten(StandardScaler().fit_transform({xe})).to_list()",
            (X - np.mean(X, axis=0)) / np.std(X, axis=0, ddof=0))
    reg.add("scale.minmax",
            f"ll.flatten(MinMaxScaler().fit_transform({xe})).to_list()",
            (X - np.min(X, axis=0)) / (np.max(X, axis=0) - np.min(X, axis=0)))

    return reg


# ---------------------------------------------------------------------------
# Emit, run, compare
# ---------------------------------------------------------------------------

HEADER = """// AUTO-GENERATED by tools/crosscheck_numpy.py -- do not edit by hand.
// Expectations come from a real NumPy installation; see the tool's docstring.
import "landlord/lib" as ll;
import "src/lib" as ml;
import { StandardScaler, MinMaxScaler } from "src/preprocessing";

fn main() {
"""


def build_source(reg: Registry) -> str:
    out = [HEADER]
    for c in reg.cases:
        body = c["expr"] if c["kind"] == "scalar" else c["expr"]
        out.append(f'    println("@@{c["label"]} " + string({body}));\n')
    out.append("}\n")
    return "".join(out)


# Numbers plus the special float tokens the Spid3r formatter emits, so a
# NaN/inf result survives the string round-trip.
NUM_RE = re.compile(r"[-+]?(?:nan|inf|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)",
                    re.IGNORECASE)


def parse_payload(text: str) -> np.ndarray:
    """Pull every number out of a printed list/scalar (NaN/inf included)."""
    return np.asarray([float(x) for x in NUM_RE.findall(text)], dtype=float)


def compare(got: np.ndarray, want: np.ndarray, rtol: float, atol: float):
    want = np.asarray(want, dtype=float).ravel()
    if got.size != want.size:
        return False, f"size {got.size} != {want.size}"
    nan_want = np.isnan(want)
    if nan_want.any():
        if not np.isnan(got[nan_want]).all():
            return False, "expected NaN"
        keep = ~nan_want
        got, want = got[keep], want[keep]
        if got.size == 0:
            return True, "all NaN"
    diff = np.abs(got - want)
    tol = atol + rtol * np.abs(want)
    bad = diff > tol
    if bad.any():
        i = int(np.argmax(diff - tol))
        return False, f"[{i}] got {got[i]:.12g} want {want[i]:.12g} |d|={diff[i]:.3g}"
    worst = float(np.max(diff / np.maximum(np.abs(want), 1e-300))) if got.size else 0.0
    return True, f"max rel {worst:.2e}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-check bhalu against NumPy.")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every case")
    ap.add_argument("-k", "--filter", default=None, help="only labels containing this")
    ap.add_argument("--keep", action="store_true", help="keep the generated .mt file")
    args = ap.parse_args()

    reg = build_registry()
    if args.filter:
        reg.cases = [c for c in reg.cases if args.filter in c["label"]]
    if not reg.cases:
        print("no cases matched", file=sys.stderr)
        return 2

    os.makedirs(GEN_DIR, exist_ok=True)
    with open(GEN_FILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_source(reg))

    proc = subprocess.run(
        ["spid3r", "run", os.path.relpath(GEN_FILE, ROOT)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print("spid3r run failed:\n" + (proc.stderr or proc.stdout), file=sys.stderr)
        return 2

    seen: dict[str, np.ndarray] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("@@"):
            continue
        label, _, payload = line[2:].partition(" ")
        seen[label] = parse_payload(payload)

    passed = 0
    failures: list[str] = []
    for c in reg.cases:
        label = c["label"]
        if label not in seen:
            failures.append(f"{label}: no output")
            continue
        ok, detail = compare(seen[label], c["want"], c["rtol"], c["atol"])
        if ok:
            passed += 1
            if args.verbose:
                print(f"  ok   {label:<24} {detail}")
        else:
            failures.append(f"{label}: {detail}")

    for f in failures:
        print(f"FAIL {f}")

    if not args.keep:
        try:
            os.remove(GEN_FILE)
        except OSError:
            pass

    total = len(reg.cases)
    print(f"\ncrosscheck vs numpy {np.__version__}: {passed}/{total} passed, "
          f"{len(failures)} failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
