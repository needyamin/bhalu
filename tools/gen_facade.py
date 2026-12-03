"""Generate `src/lib.mt`, the public facade of the `bhalu` package.

Mirrors the approach used by `landlord`: every `public fn` in every module gets
an exact re-export wrapper (same parameter names, types and defaults), so that

    import "bhalu/lib" as ml;

exposes the whole framework while `import { Ridge } from "bhalu/regression";`
still gives the class types.

Run from the package root:

    python tools/gen_facade.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# order matters only for readability of the generated file
MODULES = [
    ("utils", "u"),
    ("core", "core"),
    ("metrics", "met"),
    ("preprocessing", "pp"),
    ("tree", "tree"),
    ("regression", "reg"),
    ("classification", "clf"),
    ("cluster", "clu"),
    ("neighbors", "nb"),
    ("forecast", "fc"),
    ("ensemble", "ens"),
    ("decomposition", "dc"),
    ("feature", "feat"),
    ("model_selection", "ms"),
    ("anomaly", "anom"),
    ("pipeline", "pl"),
    ("explain", "ex"),
    ("persistence", "pers"),
    ("plot", "plot"),
]

# when two modules export the same name the first one listed wins
OWNERS = {
    "permutation_importance": "feature",
    "feature_importance": "explain",
    "default_names": "explain",
    "check_X": "core",
    "check_Xy": "core",
    "to_2d": "core",
    "to_1d": "core",
    "median_of": "metrics",
}

# internal helpers that stay module-private in the facade
EXCLUDE = {
    "value_str", "array_hash", "step_index", "nested_get_params",
    "apply_nested_params", "check_steps", "param_signature",
    "encode_value", "decode_value", "hash_lines", "split_tokens",
    "cursor_next", "is_estimator", "serialisable_params",
    "model_values", "row_of", "popcount", "factorial", "subsample",
    "pow2", "background_rows", "coalition_mean",
    "tree_params", "clf_tree_params", "new_arena", "tree_apply_row",
    "build_regression_tree", "build_classification_tree",
    "kmeans_run", "kmeans_fit", "assign_to_centers", "inertia_of",
    "quantile_sorted", "quantile", "ecdf", "skewness",
    "contamination_threshold", "contamination_threshold_low",
    "copod_tails", "copod_score", "ecod_score",
    "itree_build", "itree_path", "average_path_length", "cov_of",
    "list_of", "resolve_names", "row_list",
    # plotting internals: option access, formatting, colour arithmetic, geometry
    "opt", "truthy", "f2", "fmt_axis", "esc", "as_floats", "as_items",
    "min2", "max2", "lo_of", "hi_of", "hex_rgb", "rgb_hex", "mix_color",
    "seq_color", "div_color", "ink_on", "kde_list", "box_stats",
    "quantile_sorted_list", "ols_fit", "matrix_rows", "strip_svg",
}

CONSTANTS = {
    "utils": ["ML_VERSION", "EPS"],
    "persistence": ["MODEL_MAGIC", "FORMAT_VERSION"],
}


def split_top(text: str) -> list[str]:
    """Split a parameter list on commas that are not nested."""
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


def parse_functions(text: str) -> list[tuple[str, str, str]]:
    """Return (name, params_text, return_text) for every top-level public fn."""
    found = []
    for m in re.finditer(r"^public fn ([A-Za-z_][A-Za-z_0-9]*)\s*\(", text, re.M):
        name = m.group(1)
        i = m.end() - 1  # at '('
        depth = 0
        start = i + 1
        j = i
        while j < len(text):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        params = text[start:j]
        # optional return annotation before the body brace
        k = text.find("{", j)
        between = text[j + 1:k].strip()
        ret = ""
        if between.startswith("->"):
            ret = between[2:].strip()
        found.append((name, params.strip(), ret))
    return found


def param_name(p: str) -> str:
    head = p
    for sep in ("=", ":"):
        idx = head.find(sep)
        if idx >= 0:
            head = head[:idx]
    return head.strip()


def main() -> int:
    registry: dict[str, tuple[str, str]] = {}
    per_module: dict[str, list[tuple[str, str, str]]] = {}

    for mod, _alias in MODULES:
        path = SRC / f"{mod}.mt"
        if not path.exists():
            print(f"skip missing module {mod}", file=sys.stderr)
            continue
        fns = parse_functions(path.read_text(encoding="utf-8"))
        per_module[mod] = fns
        for name, params, ret in fns:
            if name in EXCLUDE:
                continue
            if name in registry:
                owner = OWNERS.get(name)
                if owner is None:
                    print(f"WARNING: duplicate public fn '{name}' in {mod} "
                          f"and {registry[name][0]}", file=sys.stderr)
                    continue
                if owner != mod:
                    continue
            registry[name] = (mod, params)

    alias_of = {m: a for m, a in MODULES}
    lines: list[str] = []
    lines.append("// lib.mt — public facade for the `ml` package.")
    lines.append("//")
    lines.append("// One import gives you the whole framework:")
    lines.append("//")
    lines.append('//   import "bhalu/lib" as ml;')
    lines.append("//")
    lines.append("//   let X = ml.from_rows(rows, 3);")
    lines.append("//   let sc = StandardScaler();   // no `new` — see documentation/limitations.md")
    lines.append("//")
    lines.append("// Class types are imported from their own module, exactly like")
    lines.append("// `landlord`:")
    lines.append("//")
    lines.append('//   import { Ridge } from "bhalu/regression";')
    lines.append('//   import { Pipeline } from "bhalu/pipeline";')
    lines.append("//")
    lines.append("// Every function below is a thin re-export; the implementations live in")
    lines.append("// the modules named in each section header.")
    lines.append("//")
    lines.append("// Generated by tools/gen_facade.py — edit the modules, then regenerate.")
    lines.append("")
    for mod, alias in MODULES:
        lines.append(f'import "{mod}" as {alias};')
    # class types used in return annotations must be imported by name
    lines.append('import { NDArray } from "landlord/core";')
    lines.append('import { RandomState } from "utils";')
    lines.append('import { Pipeline, FeatureUnion, ColumnTransformer } from "pipeline";')
    lines.append("")
    lines.append("// ---------------------------------------------------------------------------")
    lines.append("// constants")
    lines.append("// ---------------------------------------------------------------------------")
    lines.append("")
    for mod, names in CONSTANTS.items():
        alias = alias_of[mod]
        for n in names:
            lines.append(f"public const {n} = {alias}.{n};")
    lines.append("")

    emitted = 0
    for mod, alias in MODULES:
        fns = per_module.get(mod, [])
        kept = []
        for name, params, ret in fns:
            if name in EXCLUDE:
                continue
            if registry.get(name, (None,))[0] != mod:
                continue
            kept.append((name, params, ret))
        if not kept:
            continue
        lines.append("// ---------------------------------------------------------------------------")
        lines.append(f"// {mod}.mt")
        lines.append("// ---------------------------------------------------------------------------")
        lines.append("")
        for name, params, ret in kept:
            plist = split_top(params)
            args = ", ".join(param_name(p) for p in plist)
            sig = f"public fn {name}({params})"
            if ret:
                sig += f" -> {ret}"
            lines.append(sig + " {")
            lines.append(f"    return {alias}.{name}({args});")
            lines.append("}")
            emitted += 1
        lines.append("")

    out = SRC / "lib.mt"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {out} with {emitted} re-exported functions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
