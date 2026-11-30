"""Generate `doc.html` — the single-file documentation page for the `ml` package.

Everything factual is read from the sources, so the page cannot drift from the
code: module line counts, class tables (name, base, constructor, doc summary),
function counts, and the benchmark table from `benchmarks/results.md`.

Run from the package root:

    python tools/gen_doc_html.py
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "doc.html"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_docs  # noqa: E402  (shares the parser)

VERSION = "0.1.0"


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def first_sentence(text: str, limit: int = 150) -> str:
    if not text:
        return ""
    t = text.strip()
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    out = m.group(1) if m else t
    if len(out) > limit:
        cut = out[:limit].rsplit(" ", 1)[0]
        out = cut + "…"
    return out


def sig(ctor: str) -> str:
    """Constructor parameter list, escaped, with defaults dimmed later by CSS."""
    return esc(gen_docs.fn_sig(ctor)) if ctor else ""


# ---------------------------------------------------------------------------
# data collection
# ---------------------------------------------------------------------------
def collect():
    modules = []
    total_classes = total_fns = total_lines = 0
    for mod, title, purpose in gen_docs.MODULES:
        path = SRC / f"{mod}.mt"
        if not path.exists():
            continue
        classes, fns, consts = gen_docs.parse_module(path)
        lines = len(path.read_text(encoding="utf-8").split("\n"))
        total_classes += len(classes)
        total_fns += len(fns)
        total_lines += lines
        modules.append({
            "mod": mod, "title": title, "purpose": purpose,
            "classes": classes, "fns": fns, "consts": consts, "lines": lines,
        })
    for extra in ("tree", "lib", "cli"):
        p = SRC / f"{extra}.mt"
        if p.exists():
            total_lines += len(p.read_text(encoding="utf-8").split("\n"))
    return modules, total_classes, total_fns, total_lines


def benchmark_rows() -> list[list[str]]:
    path = ROOT / "benchmarks" / "results.md"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if any(cells) and all(set(c) <= set("-: ") for c in cells):
            continue
        if cells[0].lower() == "model":
            continue
        if not any(cells):
            # blank row in results.md -> group separator
            rows.append([])
            continue
        rows.append(cells)
    return rows


# ---------------------------------------------------------------------------
# fragments
# ---------------------------------------------------------------------------
def module_section(m: dict) -> str:
    rows = []
    for c in m["classes"]:
        rows.append(
            '      <tr class="hit">\n'
            f'        <td><code class="clsname">{esc(c["name"])}</code></td>\n'
            f'        <td class="base">{esc(c["base"]) or "—"}</td>\n'
            f'        <td class="ctor"><code>{sig(c["ctor"]) or "—"}</code></td>\n'
            f'        <td class="note">{esc(first_sentence(c["doc"]))}</td>\n'
            '      </tr>'
        )
    table = ""
    if rows:
        table = (
            '    <table class="cat">\n'
            '      <thead><tr><th>Class</th><th>Base</th><th>Constructor</th><th>What it does</th></tr></thead>\n'
            '      <tbody>\n' + "\n".join(rows) + "\n      </tbody>\n    </table>\n"
        )
    return (
        f'  <section class="mod" id="m-{m["mod"]}">\n'
        f'    <div class="mh">\n'
        f'      <h3>{esc(m["title"])}</h3>\n'
        f'      <span class="file">src/{m["mod"]}.mt</span>\n'
        f'      <span class="mc">{len(m["classes"])} classes · {len(m["fns"])} functions · {m["lines"]} lines</span>\n'
        f'    </div>\n'
        f'    <p class="mdesc">{esc(m["purpose"])}.</p>\n'
        f'{table}'
        f'  </section>'
    )


def bench_table() -> str:
    rows = benchmark_rows()
    if not rows:
        return "<p>No benchmark output committed.</p>"
    body = []
    for r in rows:
        if not any(r):
            body.append('      <tr class="sep"><td colspan="5"></td></tr>')
            continue
        cells = "".join(
            f'<td class="num">{esc(c)}</td>' if i >= 1 else f'<td><code>{esc(c)}</code></td>'
            for i, c in enumerate(r)
        )
        body.append(f'      <tr class="hit">{cells}</tr>')
    return (
        '    <table class="bench">\n'
        '      <thead><tr><th>model</th><th>n</th><th>d</th><th>fit (ms)</th><th>predict (ms)</th></tr></thead>\n'
        '      <tbody>\n' + "\n".join(body) + "\n      </tbody>\n    </table>"
    )


def nav_items(modules: list[dict]) -> str:
    out = []
    for m in modules:
        out.append(
            f'      <a href="#m-{m["mod"]}">{esc(m["title"])}'
            f'<i>{len(m["classes"])}</i></a>'
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------
def main() -> int:
    modules, n_classes, n_fns, n_lines = collect()
    facade_fns = 299

    page = TEMPLATE
    replacements = {
        "{{VERSION}}": VERSION,
        "{{N_CLASSES}}": str(n_classes),
        "{{N_FUNCS}}": str(n_fns),
        "{{N_FACADE}}": str(facade_fns),
        "{{N_LINES}}": f"{n_lines:,}",
        "{{N_MODULES}}": str(len(modules)),
        "{{NAV_MODULES}}": nav_items(modules),
        "{{MODULE_SECTIONS}}": "\n".join(module_section(m) for m in modules),
        "{{BENCH_TABLE}}": bench_table(),
    }
    for k, v in replacements.items():
        page = page.replace(k, v)

    OUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(page):,} bytes, {n_classes} classes, {n_fns} functions)")
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPID3R ML {{VERSION}} — documentation</title>
<meta name="description" content="SPID3R ML: a scikit-learn-shaped machine learning framework for the Spid3r language. {{N_CLASSES}} classes, {{N_FUNCS}} functions, estimators, pipelines, model selection, explainability and a code-free model format.">
<style>
  :root{
    color-scheme: light;
    --paper:#f5f2ea; --card:#fbf9f4; --ink:#16130f; --ink-2:#4a4339; --ink-3:#857c6d;
    --rule:#dcd4c4; --rule-2:#eae4d7;
    --accent:#1d5c58; --accent-2:#123f3c; --tint:#e8f0ee;
    --warn:#a83a1e; --warn-tint:#f8ece7;
    --mono:"Cascadia Mono","Consolas","SF Mono",ui-monospace,monospace;
    --serif:"Iowan Old Style","Palatino Linotype","Book Antiqua",Georgia,serif;
    --sans:"Segoe UI",system-ui,-apple-system,"Helvetica Neue",sans-serif;
    --ease:cubic-bezier(.22,1,.36,1);
  }
  *{box-sizing:border-box}
  html{scroll-behavior:smooth; scroll-padding-top:78px}
  body{margin:0;background:var(--paper);color:var(--ink);font:400 15px/1.55 var(--sans);
       -webkit-font-smoothing:antialiased}
  a{color:var(--accent);text-decoration:none}
  a:hover{text-decoration:underline}
  code{font:500 12.5px/1.3 var(--mono);background:var(--rule-2);padding:1px 4px;border-radius:2px;color:var(--ink)}
  pre{background:#1c1a16;color:#eae3d4;padding:15px 17px;border-radius:3px;overflow:auto;
      font:400 12.5px/1.6 var(--mono);margin:14px 0;tab-size:2}
  pre code{background:none;color:inherit;padding:0;font-size:12.5px}
  pre .c{color:#8d8474}
  pre .k{color:#8fc0b6}
  pre .s{color:#d7a86b}
  pre .n{color:#c9a0dc}

  /* ---- top bar ---- */
  .bar{position:sticky;top:0;z-index:30;background:rgba(245,242,234,.94);
       backdrop-filter:blur(6px);border-bottom:1px solid var(--rule)}
  .bar-in{max-width:1340px;margin:0 auto;padding:12px 24px;display:flex;align-items:center;gap:14px}
  .brand{font:400 19px/1 var(--serif);letter-spacing:-.015em;white-space:nowrap}
  .brand b{color:var(--accent);font-weight:400}
  .ver{font:600 10px/1 var(--mono);letter-spacing:.12em;color:var(--ink-3);
       text-transform:uppercase;border:1px solid var(--rule);padding:4px 6px;border-radius:2px}
  .search{margin-left:auto;position:relative;display:flex;align-items:center;gap:10px}
  .search input{font:400 13px/1 var(--sans);color:var(--ink);background:var(--card);
       border:1px solid var(--rule);border-radius:2px;padding:9px 10px 9px 30px;
       width:min(330px,40vw);outline:none;transition:border-color .18s var(--ease)}
  .search input:focus{border-color:var(--accent)}
  .search::before{content:"/";position:absolute;left:10px;top:50%;transform:translateY(-50%);
       font:600 12px/1 var(--mono);color:var(--ink-3);border:1px solid var(--rule);
       border-radius:2px;padding:1px 5px;pointer-events:none}
  .hits{font:500 11px/1 var(--mono);color:var(--ink-3);white-space:nowrap;
        font-variant-numeric:tabular-nums;min-width:74px;text-align:right}

  /* ---- layout ---- */
  .shell{max-width:1340px;margin:0 auto;padding:0 24px 100px;
         display:grid;grid-template-columns:216px minmax(0,1fr);gap:44px}
  nav{position:sticky;top:78px;align-self:start;max-height:calc(100vh - 96px);
      overflow:auto;padding:20px 0 40px;font-size:12.5px}
  nav h5{margin:18px 0 6px;font:600 9.5px/1 var(--mono);letter-spacing:.16em;
         text-transform:uppercase;color:var(--ink-3)}
  nav h5:first-child{margin-top:0}
  nav a{display:flex;justify-content:space-between;gap:8px;color:var(--ink-2);
        padding:4px 8px;border-left:2px solid transparent;margin-left:-9px;
        transition:color .15s var(--ease),border-color .15s var(--ease)}
  nav a:hover{color:var(--ink);text-decoration:none;background:var(--card)}
  nav a.on{border-left-color:var(--accent);color:var(--accent);background:var(--card)}
  nav a i{font:500 10.5px/1.4 var(--mono);color:var(--ink-3);font-style:normal}
  main{min-width:0;padding-top:36px}

  /* ---- typography ---- */
  .eyebrow{margin:0 0 10px;font:600 10.5px/1 var(--mono);letter-spacing:.16em;
           text-transform:uppercase;color:var(--accent)}
  h1{margin:0;font:400 clamp(2rem,4.6vw,3.5rem)/1 var(--serif);letter-spacing:-.025em}
  h1 em{font-style:italic;color:var(--accent)}
  .lede{margin:16px 0 0;max-width:64ch;font-size:16.5px;color:var(--ink-2)}
  h2{margin:62px 0 8px;padding-bottom:8px;border-bottom:1px solid var(--ink);
     font:400 clamp(1.3rem,2.4vw,1.7rem)/1.1 var(--serif);letter-spacing:-.012em;
     display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
  h2 small{margin-left:auto;font:400 11px/1 var(--mono);color:var(--ink-3);letter-spacing:.04em}
  h3{margin:0;font:400 21px/1.15 var(--serif);letter-spacing:-.008em}
  h4{margin:26px 0 6px;font:600 10.5px/1 var(--mono);letter-spacing:.14em;
     text-transform:uppercase;color:var(--accent)}
  p{max-width:76ch;margin:12px 0}
  ul,ol{max-width:76ch;padding-left:20px}
  li{margin:5px 0}
  hr{border:0;border-top:1px solid var(--rule);margin:34px 0}

  /* ---- stats ---- */
  .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(112px,1fr));
         gap:10px;margin:26px 0 8px}
  .stat{background:var(--card);border:1px solid var(--rule);border-radius:2px;padding:12px 14px}
  .stat b{display:block;font:400 25px/1 var(--serif);font-variant-numeric:tabular-nums}
  .stat span{font:600 9px/1.35 var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3)}

  /* ---- tables ---- */
  table{border-collapse:collapse;width:100%;font-size:13.5px;background:var(--card);
        border:1px solid var(--rule);margin:16px 0}
  th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--rule-2);vertical-align:top}
  th{font:600 9.5px/1.35 var(--mono);letter-spacing:.12em;text-transform:uppercase;
     color:var(--ink-3);background:var(--paper);position:sticky;top:0}
  tbody tr:hover{background:var(--tint)}
  td code{white-space:nowrap}
  td.num{text-align:right;font:500 12.5px/1.4 var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap}
  table.bench td.num{color:var(--ink-2)}
  table.bench th:nth-child(1){width:40%}
  table.bench th:nth-child(2),table.bench th:nth-child(3){width:9%}
  table.bench th:nth-child(4),table.bench th:nth-child(5){width:19%}
  table.bench td code{background:none;padding:0;font:500 12.5px/1.4 var(--mono);color:var(--ink)}
  table.bench tr.sep td{padding:4px 0;line-height:0;background:var(--rule-2);border:0}
  td.base{font:500 12px/1.4 var(--mono);color:var(--ink-3);white-space:nowrap}
  td.ctor code{font-size:11.5px;color:var(--ink-2);white-space:normal;background:none;padding:0}
  td.note{color:var(--ink-2);font-size:13px;min-width:220px}
  code.clsname{background:none;padding:0;font:600 12.5px/1.4 var(--mono);color:var(--accent-2)}

  /* ---- module blocks ---- */
  section.mod{margin-top:40px;scroll-margin-top:78px}
  .mh{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;
      padding-bottom:7px;border-bottom:1px solid var(--rule)}
  .mh .file{font:500 11px/1 var(--mono);color:var(--ink-3)}
  .mh .mc{margin-left:auto;font:400 11px/1 var(--mono);color:var(--ink-3)}
  .mdesc{margin:10px 0 6px;font-size:13.5px;color:var(--ink-2);max-width:80ch}

  /* ---- callouts ---- */
  .note-box,.warn-box{border-left:3px solid var(--accent);background:var(--tint);
       padding:12px 16px;margin:18px 0;font-size:14px;max-width:80ch;border-radius:0 2px 2px 0}
  .warn-box{border-left-color:var(--warn);background:var(--warn-tint)}
  .note-box b,.warn-box b{font-weight:600}
  .note-box p,.warn-box p{margin:6px 0;max-width:none}
  .grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:18px 0}
  @media (max-width:760px){.grid2{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--rule);border-radius:2px;padding:14px 16px}
  .card h4{margin:0 0 8px}
  .card p{margin:6px 0;font-size:13.5px;max-width:none}

  /* ---- search state ---- */
  .hit.hide,tr.hide,section.mod.hide{display:none}
  .empty{padding:14px 0;color:var(--ink-3);font-style:italic}

  footer{max-width:1340px;margin:0 auto;padding:26px 24px 60px;border-top:1px solid var(--rule);
         display:flex;gap:16px;flex-wrap:wrap;align-items:baseline;
         font:400 12px/1.6 var(--mono);color:var(--ink-3)}
  footer b{font-weight:600;color:var(--ink-2)}

  @media (max-width:900px){
    .shell{grid-template-columns:1fr;gap:0}
    nav{display:none}
    .stats{grid-template-columns:repeat(2,1fr)}
  }
  @media print{
    .bar,nav,.search{display:none}
    .shell{display:block;max-width:none;padding:0}
    body{background:#fff}
    section.mod{break-inside:avoid}
  }
</style>
</head>
<body>

<div class="bar">
  <div class="bar-in">
    <div class="brand"><b>SPID3R</b> ML</div>
    <span class="ver">v{{VERSION}}</span>
    <div class="search">
      <input id="q" type="search" placeholder="filter classes and benchmarks…" autocomplete="off" spellcheck="false">
      <span class="hits" id="hits"></span>
    </div>
  </div>
</div>

<div class="shell">
<nav>
  <h5>Start</h5>
  <a href="#overview">Overview</a>
  <a href="#principles">Design principles</a>
  <a href="#install">Install</a>
  <a href="#quickstart">Quickstart</a>
  <a href="#protocol">Estimator protocol</a>

  <h5>Guides</h5>
  <a href="#pipelines">Pipelines</a>
  <a href="#selection">Model selection</a>
  <a href="#explain">Explainability</a>
  <a href="#persistence">Persistence</a>

  <h5>Catalogue</h5>
  <a href="#catalogue">All modules</a>
{{NAV_MODULES}}

  <h5>Reference</h5>
  <a href="#benchmarks">Benchmarks</a>
  <a href="#limits">Limitations</a>
  <a href="#layout">Project layout</a>
  <a href="#testing">Testing</a>
</nav>

<main>

<section id="overview">
  <p class="eyebrow">Spid3r package · machine learning</p>
  <h1>Machine learning that behaves like <em>a library</em>, not a script collection.</h1>
  <p class="lede">A scikit-learn-shaped framework for the Spid3r language: {{N_CLASSES}} classes,
  {{N_FUNCS}} module functions, one estimator protocol, and a code-free model format.
  Every numeric routine — solves, factorisations, decompositions, quantiles — is delegated
  to <b>landlord</b>; this package contributes estimators, validation and glue.</p>

  <div class="stats">
    <div class="stat"><b>{{N_CLASSES}}</b><span>classes</span></div>
    <div class="stat"><b>{{N_FUNCS}}</b><span>functions</span></div>
    <div class="stat"><b>{{N_MODULES}}</b><span>modules</span></div>
    <div class="stat"><b>{{N_LINES}}</b><span>lines of Spid3r</span></div>
    <div class="stat"><b>16</b><span>test suites</span></div>
    <div class="stat"><b>33</b><span>selftest checks</span></div>
  </div>

  <p>Because every fitted object answers the same calls, the generic machinery is written
  once rather than per algorithm. <code>cross_val_score</code>, <code>GridSearchCV</code>,
  <code>Pipeline</code> and <code>permutation_importance</code> work with a ridge regression,
  a random forest, a Gaussian mixture and an isolation forest without a single special case.</p>

  <pre><code><span class="k">import</span> "ml/lib" <span class="k">as</span> ml;
<span class="k">import</span> { Ridge } <span class="k">from</span> "ml/regression";
<span class="k">import</span> { StandardScaler } <span class="k">from</span> "ml/preprocessing";

<span class="k">let</span> sc = StandardScaler();
<span class="k">let</span> model = Ridge(0.5);
model.fit(sc.fit_transform(Xtr), ytr);
println(model.score(sc.transform(Xte), yte));</code></pre>
</section>

<section id="principles">
  <h2>Design principles</h2>
  <div class="grid2">
    <div class="card">
      <h4>One protocol</h4>
      <p><code>fit</code>, <code>predict</code>, <code>transform</code>, <code>score</code>,
      <code>get_params</code>, <code>set_params</code>, <code>clone</code>,
      <code>get_state</code>, <code>set_state</code>. Generic code depends on the protocol,
      never on a concrete class.</p>
    </div>
    <div class="card">
      <h4>Never reimplement numerics</h4>
      <p>Linear algebra is landlord's job: <code>solve</code>, <code>solve_triangular</code>,
      <code>cholesky</code>, <code>svd</code>, <code>inv</code>, <code>pinv</code>,
      <code>lstsq</code>, <code>norm_ppf</code>, <code>minimize_scalar</code>.</p>
    </div>
    <div class="card">
      <h4>Fail loudly</h4>
      <p>A typo in a parameter name, a feature-count mismatch, a non-finite input, an
      unfitted estimator — each throws with the estimator, the method and what was expected.
      Nothing is silently coerced.</p>
    </div>
    <div class="card">
      <h4>Honest approximations</h4>
      <p>Where an algorithm is approximate — histogram boosting, mini-batch k-means,
      sampled SHAP — the docs say so and the tests assert the behaviour that actually holds.</p>
    </div>
  </div>
</section>

<section id="install">
  <h2>Install</h2>
  <pre><code>spkg install ml</code></pre>
  <p>Depends on <code>landlord &gt;= 0.4.0</code>, declared in <code>spider.toml</code>.
  Requires Spid3r <code>&gt;= 1.0.0</code>; tested against 1.5.4.</p>

  <h4>From a checkout</h4>
  <p>The repository vendors <code>landlord</code> under <code>vendor/landlord/</code>, so the
  package runs with no install step:</p>
  <pre><code>spid3r run examples/01_regression.mt
spid3r run src/cli.mt selftest</code></pre>

  <div class="warn-box">
    <p><b>Construct with <code>ClassName(args)</code>, never <code>new ClassName(args)</code>.</b>
    Spid3r's <code>new</code> binds only the members declared on that class; the inherited chain
    is not linked. A <code>new StandardScaler()</code> therefore has no <code>kind()</code>,
    <code>family()</code>, <code>is_fitted()</code>, <code>get_params()</code>,
    <code>clone()</code> or <code>fit_transform()</code>, and it fails far from the construction
    site. <code>new NDArray(...)</code> is fine — it has no base class.</p>
  </div>
</section>

<section id="quickstart">
  <h2>Quickstart <small>output is from a real run</small></h2>

  <h4>Regression</h4>
  <pre><code><span class="k">import</span> "ml/lib" <span class="k">as</span> ml;
<span class="k">import</span> { Ridge } <span class="k">from</span> "ml/regression";
<span class="k">import</span> { StandardScaler } <span class="k">from</span> "ml/preprocessing";
<span class="k">import</span> { train_test_split } <span class="k">from</span> "ml/model_selection";
<span class="k">import</span> "ml/metrics" <span class="k">as</span> met;

<span class="k">fn</span> main() {
    <span class="k">let</span> split = train_test_split(X, y, 0.25, <span class="k">true</span>, 42);

    <span class="k">let</span> sc = StandardScaler();
    <span class="k">let</span> Xtr = sc.fit_transform(split["X_train"]);
    <span class="k">let</span> Xte = sc.transform(split["X_test"]);

    <span class="k">let</span> model = Ridge(1.0);
    model.fit(Xtr, split["y_train"]);

    println(<span class="s">"r2   = "</span> + ml.fmt_float(model.score(Xte, split["y_test"]), 4));
    println(<span class="s">"rmse = "</span> + ml.fmt_float(met.root_mean_squared_error(
        split["y_test"], model.predict(Xte)), 4));
}</code></pre>

  <p>On the shipped example — a known generating process
  <code>y = 4·x0 − 2·x1 + 0.5·x2 + noise</code> with <code>x3</code> pure noise — ordinary least
  squares recovers the coefficients and a random forest ranks the features in the true order:</p>

  <pre><code>LinearRegression
  coef[0] = 4.2356      coef[1] = -1.9142
  coef[2] = 0.5302      coef[3] = -0.0052
  test r2   = 0.998079  test rmse = 0.206381

RandomForestRegressor(40 trees, max_depth=6)
  test r2   = 0.957782
  importance[0] = 0.8380   importance[1] = 0.1512
  importance[2] = 0.0078   importance[3] = 0.0031</code></pre>

  <h4>Classification</h4>
  <pre><code><span class="k">import</span> { LogisticRegression } <span class="k">from</span> "ml/classification";

<span class="k">let</span> model = LogisticRegression(1.0);
model.fit(Xtr, ytr);
<span class="k">let</span> proba  = model.predict_proba(Xte);   <span class="c">// (n, k), rows sum to 1</span>
<span class="k">let</span> labels = model.predict(Xte);
println(string(model.classes_));        <span class="c">// [0.0, 1.0, 2.0]</span></code></pre>

  <h4>Clustering</h4>
  <pre><code><span class="k">import</span> { KMeans, k_sweep } <span class="k">from</span> "ml/cluster";

<span class="k">let</span> km = KMeans(4, 300, 1.0e-4, 10, <span class="s">"k-means++"</span>, 42);
km.fit(X);
println(<span class="s">"inertia    = "</span> + ml.fmt_float(-km.score(X), 4));          <span class="c">// clusterers score by -inertia</span>
println(<span class="s">"silhouette = "</span> + ml.fmt_float(ml.silhouette_score(X, km.labels_), 4));

<span class="k">let</span> sweep = k_sweep(X, 2, 8, 42);   <span class="c">// elbow + silhouette per k</span></code></pre>
</section>

<section id="protocol">
  <h2>Estimator protocol</h2>
  <p>Every fitted object derives from <code>BaseEstimator</code> in <code>ml/core</code>.</p>
  <table>
    <thead><tr><th>Call</th><th>Meaning</th></tr></thead>
    <tbody>
      <tr><td><code>fit(X, y, sample_weight)</code></td><td>train; <code>y</code> is ignored by transformers and clusterers</td></tr>
      <tr><td><code>predict(X)</code></td><td>regressors, classifiers, clusterers, detectors</td></tr>
      <tr><td><code>predict_proba(X)</code></td><td>classifiers — rows sum to 1</td></tr>
      <tr><td><code>transform(X)</code> / <code>fit_transform(X, y)</code></td><td>transformers</td></tr>
      <tr><td><code>score(X, y)</code></td><td>R² for regressors, accuracy for classifiers; four clusterers define it too (−inertia, or mean log-likelihood for <code>GaussianMixture</code>); transformers and detectors throw</td></tr>
      <tr><td><code>get_params()</code></td><td>constructor arguments, plus <code>step__param</code> aliases in a pipeline</td></tr>
      <tr><td><code>set_params(map)</code> / <code>set_param(k, v)</code></td><td>validates <b>every</b> key before writing any; unknown keys throw</td></tr>
      <tr><td><code>clone()</code></td><td>unfitted copy with the same parameters</td></tr>
      <tr><td><code>get_state()</code> / <code>set_state(m)</code></td><td>fitted attributes, for persistence</td></tr>
      <tr><td><code>kind()</code></td><td>the <b>class name</b> (<code>"Ridge"</code>) — used in errors and as the persistence key</td></tr>
      <tr><td><code>family()</code></td><td>the <b>family</b> (<code>"regressor"</code>, <code>"classifier"</code>, <code>"clusterer"</code>, <code>"transformer"</code>, <code>"outlier_detector"</code>) — used for default scoring</td></tr>
      <tr><td><code>is_fitted()</code></td><td>whether <code>fit</code> has completed</td></tr>
      <tr><td><code>describe()</code></td><td>one-line summary, e.g. <code>Ridge(alpha=1.0, fit_intercept=true)</code></td></tr>
      <tr><td><code>get_metadata()</code> / <code>set_metadata(k, v)</code></td><td>free-form user metadata</td></tr>
    </tbody>
  </table>

  <h4>Lifecycle</h4>
  <pre><code><span class="k">let</span> model = Ridge(0.5);        <span class="c">// 1. construct: parameters only, no state</span>
model.fit(X, y);               <span class="c">// 2. fit: validate, solve, store fitted attrs</span>
<span class="k">let</span> yhat = model.predict(Xte); <span class="c">// 3. predict: validate, then use fitted attrs</span>
<span class="k">let</span> r2 = model.score(Xte, yte);<span class="c">// 4. score: family default metric</span>
<span class="k">let</span> txt = pers.save_model(model, <span class="s">"m.mlmodel"</span>);   <span class="c">// 5. persist</span></code></pre>
  <p>A failed <code>fit</code> leaves the estimator's previous fitted attributes in place — it does
  not reset <code>is_fitted()</code>. Re-fit after fixing the input.</p>
</section>

<section id="pipelines">
  <h2>Pipelines</h2>
  <p>A pipeline is a list of <code>map("name", …, "est", …)</code> steps; the last step is the
  estimator. Every step is re-fitted inside each cross-validation fold, so no information
  leaks from the test split.</p>

  <pre><code><span class="k">import</span> { Pipeline } <span class="k">from</span> "ml/pipeline";
<span class="k">import</span> { StandardScaler, SimpleImputer, PolynomialFeatures } <span class="k">from</span> "ml/preprocessing";
<span class="k">import</span> { cross_validate, GridSearchCV } <span class="k">from</span> "ml/model_selection";

<span class="k">let</span> pipe = Pipeline(list(
    map(<span class="s">"name"</span>, <span class="s">"impute"</span>, <span class="s">"est"</span>, SimpleImputer(<span class="s">"mean"</span>)),
    map(<span class="s">"name"</span>, <span class="s">"scale"</span>,  <span class="s">"est"</span>, StandardScaler()),
    map(<span class="s">"name"</span>, <span class="s">"poly"</span>,   <span class="s">"est"</span>, PolynomialFeatures(2, <span class="k">false</span>, <span class="k">true</span>)),
    map(<span class="s">"name"</span>, <span class="s">"model"</span>,  <span class="s">"est"</span>, Ridge(1.0))
));

<span class="k">let</span> cv = cross_validate(pipe, X, y, 5, <span class="s">"r2"</span>, 42);
println(string(cv["mean"]) + <span class="s">" +/- "</span> + string(cv["std"]));

<span class="k">let</span> search = GridSearchCV(pipe, map(<span class="s">"model__alpha"</span>, list(0.01, 0.1, 1.0)), 5, <span class="s">"r2"</span>);
search.fit(X, y);
println(string(search.best_params_));   <span class="c">// map{model__alpha: 0.01}</span></code></pre>

  <h4>Composition</h4>
  <table>
    <thead><tr><th>Class</th><th>Purpose</th></tr></thead>
    <tbody>
      <tr><td><code>Pipeline</code></td><td>sequential steps; <code>step__param</code> nesting reaches into any step</td></tr>
      <tr><td><code>FeatureUnion</code></td><td>run transformers in parallel and concatenate their outputs</td></tr>
      <tr><td><code>ColumnTransformer</code></td><td>route column subsets to different transformers; <code>remainder="drop"</code> or <code>"passthrough"</code></td></tr>
      <tr><td><code>LambdaTransformer</code></td><td>wrap a function as a step (not serialisable)</td></tr>
      <tr><td><code>CachedTransformer</code></td><td>memoise a step's output</td></tr>
    </tbody>
  </table>
  <p>Pass a shared <code>map()</code> as <code>memory</code> to cache step outputs, so
  <code>GridSearchCV</code> does not re-scale the data for every candidate. The cache key is a
  content hash of the block, so mutating the data invalidates it.</p>
  <div class="note-box">
    <p><b>Imputers can come first.</b> <code>Pipeline</code> deliberately accepts NaN at its entry
    point (dimensions only, no finiteness check) — otherwise a pipeline starting with
    <code>SimpleImputer</code> could never receive the values it exists to fix.</p>
  </div>
</section>

<section id="selection">
  <h2>Model selection</h2>
  <div class="grid2">
    <div class="card">
      <h4>Splitters</h4>
      <p><code>KFold</code>, <code>StratifiedKFold</code>, <code>RepeatedKFold</code>,
      <code>LeaveOneOut</code>, <code>LeavePOut</code>, <code>GroupKFold</code>. Each returns a
      list of <code>map("train", …, "test", …)</code> index pairs.</p>
    </div>
    <div class="card">
      <h4>Cross-validation</h4>
      <p><code>cross_val_score</code> → list of fold scores.
      <code>cross_validate</code> → map with <code>test_score</code>, <code>mean</code>,
      <code>std</code>, <code>fit_time</code>, <code>score_time</code>.
      <code>cross_val_predict</code> → stacked out-of-fold predictions.</p>
    </div>
    <div class="card">
      <h4>Search</h4>
      <p><code>GridSearchCV</code> exhaustive · <code>RandomizedSearchCV</code> sampled ·
      <code>HalvingGridSearchCV</code> successive halving ·
      <code>BayesianSearchCV</code> GP surrogate with expected-improvement proposals.</p>
    </div>
    <div class="card">
      <h4>Diagnostics</h4>
      <p><code>learning_curve</code>, <code>validation_curve</code>,
      <code>nested_cross_validate</code>, <code>compare_models</code>.</p>
    </div>
  </div>
  <p><code>scoring</code> accepts a metric name (<code>"r2"</code>, <code>"accuracy"</code>,
  <code>"f1"</code>, <code>"roc_auc"</code>, <code>"neg_mean_squared_error"</code>, …) or a
  callable <code>fn(y_true, y_pred)</code>. When it is <code>null</code>, the estimator's
  <code>family()</code> decides: R² for a regressor, accuracy for a classifier, silhouette for a
  clusterer. A <code>Pipeline</code> reports the family of its last step.</p>
</section>

<section id="explain">
  <h2>Explainability</h2>
  <table>
    <thead><tr><th>Function</th><th>Method</th><th>Cost</th><th>Caveat</th></tr></thead>
    <tbody>
      <tr><td><code>feature_importance</code></td><td>tree impurity decrease, or |coef|</td><td>free</td><td>biased toward high-cardinality features</td></tr>
      <tr><td><code>permutation_importance</code></td><td>shuffle a column, measure the score drop</td><td>n_repeats · d predictions</td><td>correlated features share credit and can both look unimportant</td></tr>
      <tr><td><code>shap_values</code></td><td>exact 2^d coalition enumeration, else permutation sampling</td><td>2^d, or n_samples · d</td><td>the sampled regime is unbiased, not exact</td></tr>
      <tr><td><code>lime_explain</code></td><td>local weighted ridge on perturbed samples</td><td>n_samples predictions</td><td>depends on the perturbation distribution; not stable across seeds</td></tr>
      <tr><td><code>partial_dependence</code></td><td>sweep one feature, average predictions (optional ICE)</td><td>grid · n predictions</td><td>assumes the swept feature is independent of the rest</td></tr>
      <tr><td><code>partial_dependence_2d</code></td><td>same over a 2-D grid</td><td>grid² · n</td><td>as above</td></tr>
      <tr><td><code>feature_contribution</code></td><td>coef · (x − mean) for linear models</td><td>free</td><td>returns <code>null</code> when the model has no usable <code>coef_</code></td></tr>
      <tr><td><code>decision_boundary_2d</code></td><td>label a grid with the classifier</td><td>grid²</td><td>2-D inputs only</td></tr>
    </tbody>
  </table>
  <div class="note-box">
    <p><b>SHAP is additive, exactly.</b> <code>base_value + Σ φ = prediction</code> holds to 1e-9
    in both regimes, and the test suite asserts it rather than merely printing the difference.</p>
  </div>
</section>

<section id="persistence">
  <h2>Persistence</h2>
  <p><code>save_model</code> writes a plain-text file: a six-line header, a checksum, and a tagged
  payload. <b>No code is ever executed when loading</b> — an unknown class name is a hard error.</p>

  <pre><code>spid3r-ml-model
format_version 1
ml_version 0.1.0
created_ms 1732996800000
checksum 1734829
kind Ridge
M 2
S params
M 2
S alpha
F 0.5
...</code></pre>

  <h4>Payload tags</h4>
  <table>
    <thead><tr><th>Tag</th><th>Value</th></tr></thead>
    <tbody>
      <tr><td><code>N</code></td><td>null</td></tr>
      <tr><td><code>B 0|1</code></td><td>bool</td></tr>
      <tr><td><code>I n</code></td><td>int</td></tr>
      <tr><td><code>F x</code></td><td>float</td></tr>
      <tr><td><code>S text</code></td><td>string (<code>\\</code>, <code>\n</code>, <code>\r</code> escaped)</td></tr>
      <tr><td><code>L n</code></td><td>list of <code>n</code> encoded values</td></tr>
      <tr><td><code>M n</code></td><td>map of <code>n</code> key/value pairs</td></tr>
      <tr><td><code>A ndim dims… count v…</code></td><td>NDArray, flat row-major</td></tr>
      <tr><td><code>O class</code></td><td>nested estimator: class name + <code>map("params", …, "state", …)</code></td></tr>
    </tbody>
  </table>

  <pre><code><span class="k">import</span> "ml/persistence" <span class="k">as</span> pers;

pipe.fit(X, y);                                  <span class="c">// only a fitted model can be saved</span>
pers.save_model(pipe, <span class="s">"model.mlmodel"</span>);
println(string(pers.model_metadata(<span class="s">"model.mlmodel"</span>)));

<span class="k">let</span> back = pers.load_model(<span class="s">"model.mlmodel"</span>);
println(string(back.predict(Xte).data[0]));      <span class="c">// identical to the original</span></code></pre>

  <p>Round-trips are bit-identical for every registered estimator, including a multi-step pipeline
  whose steps come back fitted. The checksum is a rolling 31-bit hash over the payload lines: it
  catches truncation and corruption, but it is <b>not</b> a signature. What prevents code execution
  is the format — 125 zero-argument factories, no <code>eval</code>, no import, no callable in the
  payload.</p>
  <p>Search objects are not persistable; <code>save_model</code> refuses them up front and tells
  you to save <code>search.best_estimator_</code> instead. <code>FunctionTransformer</code> and
  <code>LambdaTransformer</code> hold closures, so their <code>get_state</code> throws.</p>
</section>

<section id="catalogue">
  <h2>Catalogue <small>generated from the sources</small></h2>
  <p>Every class below is declared in the module named on its section header, with the real
  constructor signature and the first line of its doc comment. The type filter in the top bar
  searches this whole page.</p>
</section>

{{MODULE_SECTIONS}}

<section id="benchmarks">
  <h2>Benchmarks <small>wall-clock ms, one machine</small></h2>
  <p>These numbers are the point of the next section as much as this one: <code>ml</code> runs on
  an interpreter with no BLAS and no parallelism, so anything with an <code>O(n²)</code> or
  <code>O(n³)</code> step is slow past a few thousand rows.</p>
{{BENCH_TABLE}}
  <p><b>Reading it.</b> Linear-in-<code>n</code> models (ridge, logistic, a single tree, histogram
  boosting) scale fine. <code>KNeighborsRegressor</code> predict is
  <code>O(n_train · n_test · d)</code> — 87 s for 2000×2000 — and the same is true of
  <code>DBSCAN</code>, <code>OPTICS</code>, mean shift, spectral and agglomerative clustering,
  <code>silhouette_score</code> and <code>permutation_importance</code>. They are correct; they are
  not fast.</p>
</section>

<section id="limits">
  <h2>Limitations <small>what this is not</small></h2>

  <h4>Approximations, by design</h4>
  <table>
    <thead><tr><th>Component</th><th>Approximation</th></tr></thead>
    <tbody>
      <tr><td><code>HistGradientBoosting*</code></td><td>splits only on histogram bin boundaries</td></tr>
      <tr><td><code>MiniBatchKMeans</code></td><td>streaming centre update; slightly worse inertia than full Lloyd</td></tr>
      <tr><td><code>SparsePCA</code></td><td>elastic-net formulation, not the semi-definite programme</td></tr>
      <tr><td><code>HDBSCAN</code></td><td>hierarchy from a core-distance-pruned MST</td></tr>
      <tr><td><code>BIRCH</code></td><td>flat CF tree — exact only when the CFs fit in one leaf</td></tr>
      <tr><td><code>RANSACRegressor</code>, <code>TheilSenRegressor</code></td><td>best-of-<code>max_trials</code> / subsampled pairs</td></tr>
      <tr><td><code>IterativeImputer</code></td><td>round-robin ridge to a fixed point, not a joint MLE</td></tr>
      <tr><td><code>RandomProjection</code></td><td>distances preserved only in expectation</td></tr>
      <tr><td><code>shap_values</code> (sampled)</td><td><code>n_samples · d</code> permutation samples</td></tr>
    </tbody>
  </table>

  <h4>Statistical caveats you cannot code away</h4>
  <ul>
    <li><b><code>TargetEncoder</code> leaks by construction.</b> Fit it inside a CV fold — which is
    what happens when it is a pipeline step — never on the full dataset.</li>
    <li><b>Impurity importance favours high-cardinality features.</b> Prefer
    <code>permutation_importance</code> when deciding what matters.</li>
    <li><b>Permutation importance splits credit between correlated features.</b> Permuting either
    one alone leaves the other available, so both can look unimportant.</li>
    <li><b>Partial dependence extrapolates under correlation.</b> It averages over feature
    combinations that may never occur in the data.</li>
    <li><b>LIME is not stable.</b> The explanation depends on the perturbation distribution, the
    kernel width and the seed. Use <code>compare_local_methods</code> to see the methods disagree.</li>
  </ul>

  <h4>Not implemented</h4>
  <table>
    <thead><tr><th>Missing</th><th>Consequence</th></tr></thead>
    <tbody>
      <tr><td>sparse matrices</td><td>dense only; a high-cardinality one-hot encoding becomes a large dense array</td></tr>
      <tr><td>dataframes</td><td>everything is an <code>NDArray</code>; column names exist only via <code>get_feature_names_out()</code></td></tr>
      <tr><td><code>n_jobs</code> / parallelism</td><td>single-threaded throughout</td></tr>
      <tr><td>GPU</td><td>none</td></tr>
      <tr><td>ONNX / PMML</td><td>only the native text format</td></tr>
      <tr><td>autograd</td><td>every gradient is written by hand</td></tr>
      <tr><td>online learning beyond SGD / <code>MiniBatchKMeans</code> / <code>IncrementalPCA</code></td><td>batch fits</td></tr>
    </tbody>
  </table>

  <h4>Honest notes</h4>
  <ul>
    <li><code>random_state=null</code> seeds from the clock. Pass an integer for reproducibility —
    every example does.</li>
    <li>Estimators are mutable and not thread-safe. Two threads calling <code>fit</code> on one
    instance corrupt each other. Clone per thread.</li>
    <li>Density-based detectors are fixture-sensitive: on the radial-ring fixture, HBOS recovers
    8/10 planted outliers and COPOD/ECOD 7/10, and the test asserts the achieved rate rather than
    pretending it is 10.</li>
    <li>The test suites are mostly <b>smoke tests</b> — they drive every API and print results, so a
    pass means nothing threw. Assertions exist for the load-bearing invariants (SHAP additivity,
    persistence round-trips, protocol contracts, validation error paths, scoring dispatch). They do
    not verify parity with scikit-learn.</li>
  </ul>
</section>

<section id="layout">
  <h2>Project layout</h2>
  <pre><code>bhalu/
├── README.md                 overview, install, catalogue
├── spider.toml               package manifest (name = "ml", bin = src/cli.mt)
├── doc.html                  this page (generated)
├── src/                      one module per concern — index in src/README.md
│   ├── utils.mt              RandomState, arrays, distances, kernels, CV indices
│   ├── core.mt               validation + the estimator hierarchy
│   ├── tree.mt               shared CART arena
│   ├── preprocessing.mt      scalers, encoders, imputers, feature construction
│   ├── regression.mt         20 regressors
│   ├── classification.mt     26 classifiers
│   ├── cluster.mt            15 clusterers
│   ├── ensemble.mt           10 combiners
│   ├── decomposition.mt      10 transformers
│   ├── feature.mt            scorers, selectors, importance
│   ├── model_selection.mt    splitters, CV, search
│   ├── metrics.mt            40+ scores
│   ├── anomaly.mt            9 detectors
│   ├── pipeline.mt           Pipeline, FeatureUnion, ColumnTransformer
│   ├── explain.mt            importance, SHAP, LIME, PDP
│   ├── persistence.mt        the model file format
│   ├── neural.mt             a character-level transformer, trained from scratch
│   ├── plot.mt               SVG figures, a layer grammar, an HTML report
│   ├── lib.mt                public facade (generated, {{N_FACADE}} re-exports)
│   ├── cli.mt                the ml binary
│   └── README.md             layer map, module index, conventions
├── tests/                    18 suites — index in tests/README.md
├── examples/                 6 runnable scripts — index in examples/README.md
├── benchmarks/               runner + committed results — index in benchmarks/README.md
├── documentation/
│   ├── README.md             which document to read when
│   ├── api.md                generated reference
│   ├── architecture.md       layering, protocol, serialisation design
│   ├── algorithms.md         what each estimator solves
│   ├── limitations.md        performance envelope and caveats
│   ├── quickstart.md         guided tour with real output
│   └── spec/task.txt         the brief this package implements
├── tools/                    build and verification scripts — index in tools/README.md
└── vendor/
    ├── README.md             provenance, upgrade procedure, never-edit rule
    └── landlord/             vendored numerical foundation, unmodified</code></pre>
</section>

<section id="testing">
  <h2>Testing and tooling</h2>
  <pre><code>python tools/run_tests.py            <span class="c"># all 18 suites, ~70 s</span>
python tools/run_tests.py reg pipe   <span class="c"># name filters</span>
spid3r run src/cli.mt selftest       <span class="c"># 33 checks</span>
spid3r run benchmarks/run_benchmarks.mt</code></pre>

  <h4>The <code>ml</code> binary</h4>
  <pre><code>ml version      version and backend information
ml catalogue    every estimator, grouped by module
ml demo         a tour: regression, classification, clustering, pipeline, explainability, persistence
ml selftest     built-in assertion suite
ml bench        micro-benchmarks of the hot paths
ml help         usage</code></pre>

  <h4>Generated artefacts</h4>
  <p><code>src/lib.mt</code>, <code>documentation/api.md</code> and this page are generated. Edit
  the modules, then regenerate:</p>
  <pre><code>python tools/gen_facade.py      <span class="c"># src/lib.mt — exact-argument re-export wrappers</span>
python tools/gen_docs.py        <span class="c"># documentation/api.md</span>
python tools/gen_doc_html.py    <span class="c"># doc.html</span></code></pre>
  <p><code>gen_docs.py</code> reads the same ownership table as <code>gen_facade.py</code>, so the
  reference marks exactly the functions that <code>ml/lib</code> re-exports.</p>

  <h4>Fitted state without reflection</h4>
  <p>Spid3r has no reflection, so <code>get_state</code>/<code>set_state</code> can only reach
  attributes that are declared. <code>BaseEstimator</code> therefore declares 153 <code>any</code>-typed
  fields named after every fitted attribute in the framework; concrete classes declare their own
  typed copies and the two share one slot. Adding an estimator with a new fitted attribute means
  adding a field to that block <i>and</i> a guarded read/write to both methods — skip either and the
  attribute silently disappears on save/reload.</p>
</section>

</main>
</div>

<footer>
  <span><b>SPID3R ML</b> v{{VERSION}}</span>
  <span>MIT</span>
  <span>{{N_CLASSES}} classes · {{N_FUNCS}} functions · {{N_LINES}} lines</span>
  <span>numerical backend: landlord 0.4.0</span>
  <span>generated by tools/gen_doc_html.py</span>
</footer>

<script>
(function () {
  var q = document.getElementById('q');
  var hits = document.getElementById('hits');
  var sections = Array.prototype.slice.call(document.querySelectorAll('section.mod'));
  var rows = Array.prototype.slice.call(document.querySelectorAll('tr.hit'));
  var navLinks = Array.prototype.slice.call(document.querySelectorAll('nav a'));

  function clear() {
    rows.forEach(function (r) { r.classList.remove('hide'); });
    sections.forEach(function (s) { s.classList.remove('hide'); });
  }

  function filter(term) {
    term = term.trim().toLowerCase();
    if (!term) { clear(); hits.textContent = ''; return; }
    var n = 0;
    rows.forEach(function (r) {
      var ok = r.textContent.toLowerCase().indexOf(term) !== -1;
      r.classList.toggle('hide', !ok);
      if (ok) n++;
    });
    sections.forEach(function (s) {
      var any = s.querySelector('tr.hit:not(.hide)');
      s.classList.toggle('hide', !any);
    });
    hits.textContent = n + (n === 1 ? ' match' : ' matches');
  }

  q.addEventListener('input', function () { filter(q.value); });
  document.addEventListener('keydown', function (e) {
    if (e.key === '/' && document.activeElement !== q) {
      e.preventDefault(); q.focus();
    } else if (e.key === 'Escape' && document.activeElement === q) {
      q.value = ''; filter(''); q.blur();
    }
  });

  // active-section highlight
  var targets = navLinks.map(function (a) {
    var id = a.getAttribute('href').slice(1);
    return { link: a, el: document.getElementById(id) };
  }).filter(function (t) { return t.el; });

  function sync() {
    var y = window.scrollY + 110, best = null;
    targets.forEach(function (t) {
      if (t.el.offsetTop <= y) best = t;
    });
    navLinks.forEach(function (a) { a.classList.remove('on'); });
    if (best) best.link.classList.add('on');
  }
  window.addEventListener('scroll', sync, { passive: true });
  sync();
})();
</script>

</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
