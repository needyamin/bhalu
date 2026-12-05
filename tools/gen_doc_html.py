"""Generate `html/doc.html` — the single-file documentation page for the `ml` package.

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
OUT = ROOT / "html" / "doc.html"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_docs  # noqa: E402  (shares the parser)
import gen_facade  # noqa: E402  (shares the list of internal helpers)

def _read(path: Path, pattern: str, fallback: str) -> str:
    if not path.exists():
        return fallback
    m = re.search(pattern, path.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
    return m.group(1) if m else fallback


# Every number and version on the page is read, never typed: a hand-written
# "18 test suites" survives four releases and then the page is wrong.
VERSION = _read(SRC / "utils.mt", r'public const ML_VERSION: string = "([^"]+)"', "0.0.0")
LANDLORD_VERSION = _read(ROOT / "vendor" / "landlord.manifest.json",
                         r'"version":\s*"([^"]+)"', "unknown")
N_SUITES = len(sorted((ROOT / "tests").glob("test_*.mt")))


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

    frows = []
    hidden = 0
    for f in m["fns"]:
        # Public only so that other modules can call it. gen_facade keeps the
        # same names out of the `ml` façade, so keep them out of the reference
        # too — a reader looking up `plot` should not meet `opt(o, k, d)`.
        if f["name"] in gen_facade.EXCLUDE:
            hidden += 1
            continue
        frows.append(
            '      <tr class="hit">\n'
            f'        <td class="ctor"><code>{esc(f["name"])}({esc(f["params"])})</code></td>\n'
            f'        <td class="base">{esc(f["ret"]) or "—"}</td>\n'
            f'        <td class="note">{esc(first_sentence(f["doc"]))}</td>\n'
            '      </tr>'
        )
    ftable = ""
    if frows:
        note = f" <small>({hidden} internal helpers not listed)</small>" if hidden else ""
        ftable = (
            f'    <p class="fnh">{len(frows)} module functions{note}</p>\n'
            '    <table class="cat fn">\n'
            '      <thead><tr><th>Function</th><th>Returns</th><th>What it does</th></tr></thead>\n'
            '      <tbody>\n' + "\n".join(frows) + "\n      </tbody>\n    </table>\n"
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
        f'{ftable}'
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
    facade_fns = len(gen_docs.facade_names())

    page = TEMPLATE
    replacements = {
        "{{VERSION}}": VERSION,
        "{{N_CLASSES}}": str(n_classes),
        "{{N_FUNCS}}": str(n_fns),
        "{{N_FACADE}}": str(facade_fns),
        "{{N_LINES}}": f"{n_lines:,}",
        "{{N_MODULES}}": str(len(modules)),
        "{{N_SUITES}}": str(N_SUITES),
        "{{LANDLORD_VERSION}}": LANDLORD_VERSION,
        "{{NAV_MODULES}}": nav_items(modules),
        "{{MODULE_SECTIONS}}": "\n".join(module_section(m) for m in modules),
        "{{BENCH_TABLE}}": bench_table(),
    }
    for k, v in replacements.items():
        page = page.replace(k, v)

    OUT.parent.mkdir(parents=True, exist_ok=True)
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
  kbd{font:600 11px/1 var(--mono);background:var(--card);border:1px solid var(--rule);
      border-bottom-width:2px;border-radius:3px;padding:2px 5px;color:var(--ink-2)}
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
  table.fn{margin-top:-2px}
  table.fn th:nth-child(1){width:48%}
  table.fn th:nth-child(2){width:15%}
  table.fn td.ctor code{word-break:break-word}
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
  .fnh{margin:16px 0 6px;font:600 9.5px/1.35 var(--mono);letter-spacing:.12em;
       text-transform:uppercase;color:var(--ink-3)}
  .fnh small{font:400 10.5px/1 var(--sans);letter-spacing:0;text-transform:none;color:var(--ink-3)}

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
      <input id="q" type="search" placeholder="filter classes, functions and benchmarks…" autocomplete="off" spellcheck="false">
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
  <a href="#data">Getting data in</a>
  <a href="#quickstart">Quickstart</a>
  <a href="#protocol">Estimator protocol</a>

  <h5>Guides</h5>
  <a href="#choosing">Choosing a model</a>
  <a href="#classification">Classification</a>
  <a href="#regression">Regression</a>
  <a href="#clustering">Clustering</a>
  <a href="#preprocessing">Preprocessing</a>
  <a href="#decomposition">Decomposition</a>
  <a href="#anomaly">Outliers</a>
  <a href="#neural">Language model</a>
  <a href="#pipelines">Pipelines</a>
  <a href="#selection">Model selection</a>
  <a href="#explain">Explainability</a>
  <a href="#plotting">Plotting</a>
  <a href="#persistence">Persistence</a>

  <h5>Catalogue</h5>
  <a href="#catalogue">All modules</a>
{{NAV_MODULES}}

  <h5>Reference</h5>
  <a href="#cli">Command line</a>
  <a href="#benchmarks">Benchmarks</a>
  <a href="#trouble">Troubleshooting</a>
  <a href="#limits">Limitations</a>
  <a href="#reading">Reading the API</a>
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
    <div class="stat"><b>21</b><span>figure types</span></div>
    <div class="stat"><b>{{N_SUITES}}</b><span>test suites</span></div>
    <div class="stat"><b>33</b><span>selftest checks</span></div>
  </div>

  <p>Because every fitted object answers the same calls, the generic machinery is written
  once rather than per algorithm. <code>cross_val_score</code>, <code>GridSearchCV</code>,
  <code>Pipeline</code> and <code>permutation_importance</code> work with a ridge regression,
  a random forest, a Gaussian mixture and an isolation forest without a single special case.</p>

  <pre><code><span class="k">import</span> "bhalu/lib" <span class="k">as</span> ml;
<span class="k">import</span> { Ridge } <span class="k">from</span> "bhalu/regression";
<span class="k">import</span> { StandardScaler } <span class="k">from</span> "bhalu/preprocessing";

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
  <p>Depends on <code>landlord ^0.4.1</code>, declared in <code>spider.toml</code>.
  Requires Spid3r <code>&gt;= 1.5.5</code>.</p>

  <h4>From a checkout</h4>
  <p>The repository vendors <code>landlord</code> under <code>vendor/landlord/</code>, so the
  package runs with no install step:</p>
  <pre><code>spid3r run examples/01_regression.mt
spid3r run src/cli.mt selftest</code></pre>

  <div class="warn-box">
    <p><b>Construct with <code>ClassName(args)</code>.</b> Since Spid3r 1.5.5,
    <code>new ClassName(args)</code> also works — the old narrowed-static-type defect
    is fixed — but the bare form remains the convention: every doc snippet, example
    and test uses it, and it is the only spelling that also compiles on 1.5.4.</p>
  </div>
</section>

<section id="data">
  <h2>Getting data in</h2>
  <p>There is no <code>DataFrame</code> in this package. <code>X</code> is a 2-D
  <code>NDArray</code> of shape <code>[n_samples, n_features]</code> and <code>y</code> is a 1-D
  array of shape <code>[n_samples]</code>. Column names are a separate list of strings you pass
  wherever a name is needed — a plot label, an importance ranking, an error message. Nothing is
  inferred from the container.</p>

  <pre><code><span class="k">import</span> "src/utils" <span class="k">as</span> u;
<span class="k">import</span> { RandomState } <span class="k">from</span> "src/utils";

<span class="k">let</span> rng = RandomState(3);
<span class="k">let</span> rows = list();          <span class="c">// one inner list per sample</span>
<span class="k">let</span> y    = list();
<span class="k">let</span> i = 0;
<span class="k">while</span> i &lt; 120 {
    <span class="k">let</span> a = rng.normal_dist(0.0, 1.0);
    <span class="k">let</span> b = rng.normal_dist(0.0, 1.0);
    rows.push(list(a, b));
    y.push(2.0 * a - b + rng.normal_dist(0.0, 0.3));
    i += 1;
}

<span class="k">let</span> X = u.from_rows(rows, 2);   <span class="c">// shape [120, 2] — 2 is the column count</span>
<span class="k">let</span> yv = u.from_list(y);       <span class="c">// shape [120]</span>
<span class="k">let</span> col0 = u.col_array(X, 0);   <span class="c">// one column, for a plot or a test</span>

println(string(X.shape));          <span class="c">// [120, 2]</span></code></pre>

  <table>
    <thead><tr><th>Helper</th><th>Takes</th><th>Gives</th></tr></thead>
    <tbody>
      <tr><td><code>u.from_rows(rows, d)</code></td><td>list of equal-length lists, column count</td><td><code>[n, d]</code> array; throws if a row is short</td></tr>
      <tr><td><code>u.from_list(xs)</code></td><td>flat list of numbers</td><td><code>[n]</code> array</td></tr>
      <tr><td><code>u.col_array(X, j)</code></td><td>array, column index</td><td><code>[n]</code> array — one feature</td></tr>
      <tr><td><code>a.to_list()</code></td><td>array <small>(a method, not a <code>u.</code> helper)</small></td><td>nested lists, for printing or plotting</td></tr>
      <tr><td><code>ll.array(nested, "float")</code></td><td>nested list, dtype</td><td>array with the shape inferred</td></tr>
    </tbody>
  </table>

  <h4>Labels</h4>
  <p>Class labels are numbers. A classifier stores the sorted unique values in
  <code>classes_</code>, so <code>[1.0, 0.0, 2.0]</code> becomes <code>[0.0, 1.0, 2.0]</code> and
  <code>predict</code> returns values from that list. If your labels are strings, map them to
  integers yourself and keep the mapping — <code>LabelEncoder</code> is numeric-only and will
  reject a list of strings.</p>

  <h4>Missing values</h4>
  <p>A missing cell is <code>nan()</code>, and only the imputers accept it. Every estimator that
  consumes <code>X</code> checks finiteness and throws otherwise, so an unhandled <code>NaN</code>
  fails at the call site rather than quietly poisoning the arithmetic.</p>

  <pre><code><span class="k">import</span> "landlord/lib" <span class="k">as</span> ll;
<span class="k">import</span> { SimpleImputer } <span class="k">from</span> "src/preprocessing";

<span class="k">let</span> m = ll.array(list(list(1.0, 2.0), list(nan(), 4.0), list(5.0, 6.0)), <span class="s">"float"</span>);

<span class="k">let</span> imp = SimpleImputer(<span class="s">"mean"</span>);
<span class="k">let</span> filled = imp.fit_transform(m);   <span class="c">// [[1,2],[3,4],[5,6]]</span></code></pre>

  <div class="note-box">
    <p><b>Fit the preprocessing on the training split only.</b> A scaler fitted on all of
    <code>X</code> has already seen the test set's mean and variance. Use a
    <code>Pipeline</code> (see <a href="#pipelines">Pipelines</a>) and the refit happens inside
    every fold for you.</p>
  </div>
</section>

<section id="quickstart">
  <h2>Quickstart <small>output is from a real run</small></h2>

  <h4>Regression</h4>
  <pre><code><span class="k">import</span> "bhalu/lib" <span class="k">as</span> ml;
<span class="k">import</span> { Ridge } <span class="k">from</span> "bhalu/regression";
<span class="k">import</span> { StandardScaler } <span class="k">from</span> "bhalu/preprocessing";
<span class="k">import</span> { train_test_split } <span class="k">from</span> "bhalu/model_selection";
<span class="k">import</span> "bhalu/metrics" <span class="k">as</span> met;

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
  <pre><code><span class="k">import</span> { LogisticRegression } <span class="k">from</span> "bhalu/classification";

<span class="k">let</span> model = LogisticRegression(1.0);
model.fit(Xtr, ytr);
<span class="k">let</span> proba  = model.predict_proba(Xte);   <span class="c">// (n, k), rows sum to 1</span>
<span class="k">let</span> labels = model.predict(Xte);
println(string(model.classes_));        <span class="c">// [0.0, 1.0, 2.0]</span></code></pre>

  <h4>Clustering</h4>
  <pre><code><span class="k">import</span> { KMeans, k_sweep } <span class="k">from</span> "bhalu/cluster";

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

<section id="choosing">
  <h2>Choosing a model</h2>
  <p>Fit a baseline before anything clever. A linear model that scores 0.71 tells you the problem
  is learnable and gives every later model something to beat; a forest that scores 0.72 has told
  you almost nothing about whether the signal is linear.</p>

  <table>
    <thead><tr><th>You want to…</th><th>Start with</th><th>Reach for instead when</th></tr></thead>
    <tbody>
      <tr>
        <td>predict a continuous value</td>
        <td><code>LinearRegression</code></td>
        <td><code>Ridge</code>/<code>Lasso</code> if features are collinear or p&nbsp;&gt;&nbsp;n;
        <code>RandomForestRegressor</code> or <code>HistGradientBoostingRegressor</code> if the
        relation is non-linear; <code>QuantileRegressor</code> if you need intervals, not a point</td>
      </tr>
      <tr>
        <td>predict a class</td>
        <td><code>LogisticRegression</code></td>
        <td><code>SVC</code> or <code>RandomForestClassifier</code> if the boundary is non-linear;
        <code>SGDClassifier</code> if n is large; <code>HistGradientBoostingClassifier</code> for
        the best tabular accuracy per unit of effort</td>
      </tr>
      <tr>
        <td>survive outliers in y</td>
        <td><code>HuberRegressor</code></td>
        <td><code>RANSACRegressor</code> if a minority of rows are grossly wrong;
        <code>TheilSenRegressor</code> for a median-of-slopes fit on small n</td>
      </tr>
      <tr>
        <td>group unlabelled rows</td>
        <td><code>KMeans</code></td>
        <td><code>DBSCAN</code>/<code>HDBSCAN</code> if clusters are non-convex or you cannot pick
        k; <code>AgglomerativeClustering</code> for a hierarchy;
        <code>GaussianMixture</code> for soft membership</td>
      </tr>
      <tr>
        <td>reduce dimensions</td>
        <td><code>PCA</code></td>
        <td><code>TruncatedSVD</code> if the matrix is sparse; <code>FastICA</code> for independent
        sources; <code>NMF</code> if the data is non-negative; <code>IncrementalPCA</code> if it
        does not fit in memory</td>
      </tr>
      <tr>
        <td>flag unusual rows</td>
        <td><code>IsolationForest</code></td>
        <td><code>LocalOutlierFactor</code> for local density;
        <code>OneClassSVM</code> for a learned boundary; <code>EllipticEnvelope</code> if the bulk
        is roughly Gaussian</td>
      </tr>
      <tr>
        <td>fill missing cells</td>
        <td><code>SimpleImputer</code></td>
        <td><code>KNNImputer</code> if neighbouring rows are informative;
        <code>IterativeImputer</code> if columns are correlated</td>
      </tr>
      <tr>
        <td>explain a prediction</td>
        <td><code>feature_importance</code></td>
        <td><code>shap_values</code> for per-row attribution; <code>partial_dependence</code> for
        the shape of a single feature's effect; <code>lime_explain</code> for a local linear
        surrogate</td>
      </tr>
      <tr>
        <td>generate text</td>
        <td><code>GPT</code></td>
        <td>nothing here — it is a teaching implementation, see
        <a href="#limits">Limitations</a></td>
      </tr>
    </tbody>
  </table>

  <div class="note-box">
    <p><b>Every model in the table answers the same calls.</b> That is what makes the choice
    cheap: <code>cross_validate</code>, <code>GridSearchCV</code> and <code>Pipeline</code> work
    identically on all of them, so swapping <code>Ridge</code> for
    <code>RandomForestRegressor</code> is a one-line edit and the surrounding code is unchanged.</p>
  </div>
</section>

<section id="classification">
  <h2>Classification</h2>
  <p>The full loop: split, fit, predict, score, inspect. Output below is from a real run on 120
  rows of two overlapping Gaussian blobs.</p>

  <pre><code><span class="k">import</span> "src/metrics" <span class="k">as</span> met;
<span class="k">import</span> { train_test_split } <span class="k">from</span> "src/model_selection";
<span class="k">import</span> { LogisticRegression } <span class="k">from</span> "src/classification";

<span class="k">let</span> sp = train_test_split(X, yc, 0.25, <span class="k">true</span>, 7);   <span class="c">// stratify = true</span>

<span class="k">let</span> clf = LogisticRegression(1.0);
clf.fit(sp[<span class="s">"X_train"</span>], sp[<span class="s">"y_train"</span>]);

<span class="k">let</span> pred  = clf.predict(sp[<span class="s">"X_test"</span>]);          <span class="c">// [n] labels</span>
<span class="k">let</span> proba = clf.predict_proba(sp[<span class="s">"X_test"</span>]);    <span class="c">// [n, k], rows sum to 1</span>

println(string(clf.classes_));                 <span class="c">// [0.0, 1.0]</span>
println(string(proba.shape));                  <span class="c">// [30, 2]</span>
println(u.fmt_float(met.accuracy_score(sp[<span class="s">"y_test"</span>], pred), 4));

println(string(met.confusion_matrix(sp[<span class="s">"y_test"</span>], pred)));
println(met.classification_report(sp[<span class="s">"y_test"</span>], pred));</code></pre>

  <pre><code>classes = [0.0, 1.0]
proba shape = [30, 2]
accuracy = 1.0000
NDArray {shape: [2, 2], data: [16.0, 0.0, 0.0, 14.0], dtype: float}
              precision    recall  f1-score   support

0.0                  1.0      1.0      1.0      16.0
1.0                  1.0      1.0      1.0      14.0

macro avg            1.0      1.0      1.0
accuracy                                1.0</code></pre>

  <p><code>confusion_matrix</code> returns an array whose rows are true labels and columns are
  predicted labels, in <code>classes_</code> order. <code>classification_report</code> returns a
  formatted string — print it, do not parse it.</p>

  <h4>Which metric</h4>
  <table>
    <thead><tr><th>Call</th><th>Use it when</th></tr></thead>
    <tbody>
      <tr><td><code>accuracy_score</code></td><td>classes are balanced and errors cost the same</td></tr>
      <tr><td><code>balanced_accuracy_score</code></td><td>classes are imbalanced — averages per-class recall</td></tr>
      <tr><td><code>precision_score</code> / <code>recall_score</code> / <code>f1_score</code></td><td>one class matters more; pass <code>average="macro"</code> or <code>"weighted"</code> for multiclass</td></tr>
      <tr><td><code>roc_auc_score</code></td><td>you care about ranking, not the threshold; takes scores, not labels</td></tr>
      <tr><td><code>average_precision_score</code></td><td>the same, but with a rare positive class</td></tr>
      <tr><td><code>log_loss</code> / <code>brier_score_loss</code></td><td>the probabilities themselves are the product</td></tr>
      <tr><td><code>matthews_corrcoef</code></td><td>a single balanced number for a binary problem</td></tr>
      <tr><td><code>top_k_accuracy_score</code></td><td>many classes and a short list is acceptable</td></tr>
    </tbody>
  </table>

  <h4>Imbalanced classes</h4>
  <pre><code><span class="k">let</span> clf = LogisticRegression(1.0, <span class="s">"l2"</span>, <span class="k">true</span>, 200, 1.0e-6, <span class="s">"balanced"</span>);
<span class="c">//                                           class_weight ─────┘</span></code></pre>
  <p><code>class_weight="balanced"</code> re-weights the loss by inverse class frequency. It is
  available on the linear classifiers, the tree ensembles and <code>SVC</code>. Pair it with
  <code>balanced_accuracy_score</code> or <code>f1_score</code>, because plain accuracy will look
  excellent while the minority class is ignored.</p>

  <h4>More than two classes</h4>
  <p>Multiclass is native for logistic regression, the naive Bayes variants, the trees and the
  ensembles — nothing to wrap. For algorithms that are binary by construction
  (<code>LinearSVC</code>, <code>SVC</code> with <code>decision_function_shape="ovr"</code>), wrap
  them:</p>
  <pre><code><span class="k">import</span> { OneVsRestClassifier } <span class="k">from</span> "src/classification";
<span class="k">let</span> clf = OneVsRestClassifier(LinearSVC(1.0));</code></pre>
  <p>For several label columns at once, <code>MultiOutputClassifier</code> fits one estimator per
  column and stacks the predictions.</p>
</section>

<section id="regression">
  <h2>Regression</h2>
  <pre><code><span class="k">import</span> { LinearRegression, Ridge, Lasso, ElasticNet } <span class="k">from</span> "src/regression";
<span class="k">import</span> "src/metrics" <span class="k">as</span> met;

<span class="k">let</span> lr = LinearRegression();
lr.fit(X, y);
println(string(lr.coef_));        <span class="c">// [1.9846, -0.9994]</span>
println(string(lr.intercept_));   <span class="c">// 0.0489</span>
println(u.fmt_float(lr.score(X, y), 4));   <span class="c">// r2 = 0.9776</span></code></pre>

  <p>The coefficients recover the generating process — <code>y = 2·a − b + noise</code> — which is
  the point of fitting on data you built yourself before fitting on data you did not.</p>

  <h4>The regularised family</h4>
  <table>
    <thead><tr><th>Class</th><th>Penalty</th><th>What it buys</th></tr></thead>
    <tbody>
      <tr><td><code>Ridge(alpha)</code></td><td>L2</td><td>stable coefficients under collinearity; shrinks, never zeroes</td></tr>
      <tr><td><code>Lasso(alpha)</code></td><td>L1</td><td>sparse coefficients — a crude feature selector</td></tr>
      <tr><td><code>ElasticNet(alpha, l1_ratio)</code></td><td>L1 + L2</td><td>sparsity without dropping correlated features arbitrarily</td></tr>
      <tr><td><code>BayesianRidge()</code></td><td>L2, learned</td><td>the penalty is inferred, and you get a posterior variance</td></tr>
      <tr><td><code>PolynomialRegression(degree)</code></td><td>none</td><td>a polynomial basis, fitted by least squares</td></tr>
    </tbody>
  </table>
  <p><code>alpha</code> is not a learning rate: larger means more shrinkage. Choose it by
  <code>GridSearchCV</code> over a log grid, never by hand on the test set.</p>

  <h4>Error metrics</h4>
  <pre><code><span class="k">let</span> yhat = lr.predict(X);
println(u.fmt_float(met.r2_score(y, yhat), 4));                    <span class="c">// 0.9776</span>
println(u.fmt_float(met.root_mean_squared_error(y, yhat), 4));     <span class="c">// same units as y</span>
println(u.fmt_float(met.mean_absolute_error(y, yhat), 4));
println(u.fmt_float(met.mean_absolute_percentage_error(y, yhat), 4));</code></pre>
  <p>Report RMSE alongside R². R² is scale-free and therefore easy to over-read: 0.98 on a noisy
  sensor and 0.98 on a physics simulation mean different things.</p>
</section>

<section id="clustering">
  <h2>Clustering</h2>
  <pre><code><span class="k">import</span> { KMeans, k_sweep } <span class="k">from</span> "src/cluster";

<span class="k">let</span> km = KMeans(2, 200, 1.0e-4, 5, <span class="s">"k-means++"</span>, 5);
<span class="c">//        k  max_iter  tol  n_init  init      seed</span>
km.fit(X);

println(string(km.labels_));                                   <span class="c">// [n] ints</span>
println(u.fmt_float(-km.score(X), 4));                         <span class="c">// inertia</span>
println(u.fmt_float(met.silhouette_score(X, km.labels_), 4));  <span class="c">// 0.3044</span></code></pre>

  <p>A clusterer's <code>score</code> is <b>negated inertia</b>, so that "higher is better" holds
  across the whole library. The inertia itself is <code>-score</code>, and it is unbounded — only
  comparable between runs on the same data.</p>

  <h4>Choosing k</h4>
  <pre><code><span class="k">let</span> sweep = k_sweep(X, 2, 8, 5);   <span class="c">// k from 2 to 8, seed 5</span>
<span class="c">// [map{k: 2, inertia: 152.749, silhouette: 0.3069},
//  map{k: 3, inertia: 100.088, silhouette: 0.3280},
//  map{k: 4, inertia:  77.150, silhouette: 0.3247}]</span></code></pre>
  <p>Plot inertia (look for the elbow) and silhouette (look for the peak). They often disagree;
  when they do, prefer silhouette — inertia always decreases with k and will push you toward more
  clusters than the data supports.</p>

  <h4>When k-means is the wrong tool</h4>
  <table>
    <thead><tr><th>Shape of the data</th><th>Use</th></tr></thead>
    <tbody>
      <tr><td>non-convex, arbitrary shape, noise present</td><td><code>DBSCAN(eps, min_samples)</code> — labels of <code>-1</code> are noise</td></tr>
      <tr><td>the same, but eps is hard to pick</td><td><code>HDBSCAN(min_cluster_size)</code></td></tr>
      <tr><td>you want a hierarchy or a dendrogram</td><td><code>AgglomerativeClustering(n, linkage)</code></td></tr>
      <tr><td>soft membership — a row can be 60% cluster A</td><td><code>GaussianMixture(k).predict_proba(X)</code></td></tr>
      <tr><td>too large for one pass</td><td><code>MiniBatchKMeans(n_clusters, max_iter, batch_size)</code></td></tr>
      <tr><td>a non-Euclidean affinity</td><td><code>SpectralClustering(n_clusters, gamma, n_neighbors)</code></td></tr>
    </tbody>
  </table>

  <h4>Validating a partition</h4>
  <pre><code>met.silhouette_score(X, labels)      <span class="c">// -1..1, higher is better</span>
met.davies_bouldin_score(X, labels)  <span class="c">// 0..inf, lower is better</span>
met.calinski_harabasz_score(X, labels)  <span class="c">// higher is better</span>
met.adjusted_rand_score(a, b)        <span class="c">// agreement between two labellings</span></code></pre>
  <p>All of these need at least two clusters and at least one row in each; they throw otherwise.
  With ground truth, use <code>adjusted_rand_score</code> or
  <code>normalized_mutual_info_score</code> — both are corrected for chance, so 0 means
  "no better than random".</p>
</section>

<section id="preprocessing">
  <h2>Preprocessing</h2>
  <p>Transformers follow the same protocol: <code>fit(X)</code> learns, <code>transform(X)</code>
  applies, <code>fit_transform(X)</code> does both. Fitted state lives in attributes ending in an
  underscore — <code>mean_</code>, <code>scale_</code>, <code>categories_</code> — and
  <code>get_params()</code> returns only the constructor arguments, so a transformer can always be
  rebuilt from its parameters and re-fitted.</p>

  <table>
    <thead><tr><th>Class</th><th>Effect</th></tr></thead>
    <tbody>
      <tr><td><code>StandardScaler()</code></td><td>(x − mean) / std — the default for anything distance- or gradient-based</td></tr>
      <tr><td><code>MinMaxScaler(feature_min, feature_max)</code></td><td>affine map into a range; keeps zeros meaningful</td></tr>
      <tr><td><code>RobustScaler()</code></td><td>median and IQR — for data with outliers</td></tr>
      <tr><td><code>MaxAbsScaler()</code></td><td>divides by the max absolute value; preserves sparsity</td></tr>
      <tr><td><code>Normalizer(norm)</code></td><td>scales each <b>row</b> to unit norm, not each column</td></tr>
      <tr><td><code>QuantileTransformer(n_quantiles, output_distribution)</code></td><td>maps to a uniform or normal distribution</td></tr>
      <tr><td><code>PowerTransformer()</code></td><td>Yeo–Johnson, to reduce skew</td></tr>
      <tr><td><code>PolynomialFeatures(deg, interaction_only, bias)</code></td><td>all products up to a degree</td></tr>
      <tr><td><code>KBinsDiscretizer(n_bins, encode, strategy)</code></td><td>continuous to ordinal bins</td></tr>
      <tr><td><code>Binarizer(threshold)</code></td><td>0/1 by threshold</td></tr>
      <tr><td><code>OutlierClipper(lower, upper)</code></td><td>clips to a quantile range (0.05/0.95 by default)</td></tr>
      <tr><td><code>SimpleImputer(strategy)</code></td><td><code>"mean"</code>, <code>"median"</code>, <code>"most_frequent"</code>, <code>"constant"</code></td></tr>
    </tbody>
  </table>

  <pre><code><span class="k">let</span> sc = StandardScaler();
<span class="k">let</span> Xs = sc.fit_transform(X);      <span class="c">// fit on train …</span>
println(string(sc.mean_));          <span class="c">// [0.0505, -0.0685]</span>

<span class="k">let</span> poly = PolynomialFeatures(2, <span class="k">false</span>, <span class="k">true</span>);
<span class="k">let</span> Xp = poly.fit_transform(X);    <span class="c">// 2 features -> 6 columns</span>
println(string(Xp.shape));          <span class="c">// [120, 6]</span></code></pre>

  <div class="warn-box">
    <p><b>Never <code>fit_transform</code> the test set.</b> That re-learns the mean, the
    categories, the quantiles — from the rows you are about to be judged on. Fit on train,
    <code>transform</code> on test, or let a <code>Pipeline</code> do it.</p>
  </div>

  <h4>Encoders</h4>
  <p><code>OneHotEncoder</code>, <code>OrdinalEncoder</code>, <code>BinaryEncoder</code> and
  <code>FrequencyEncoder</code> all operate on <b>numeric</b> category codes, not strings. Map your
  strings to integers once, keep the mapping, and pass the integers.</p>
  <pre><code><span class="k">import</span> { OneHotEncoder } <span class="k">from</span> "src/preprocessing";

<span class="k">let</span> ohe = OneHotEncoder(<span class="k">false</span>, <span class="s">"ignore"</span>);  <span class="c">// keep all levels, unseen -> zeros</span>
<span class="k">let</span> hot = ohe.fit_transform(codes);    <span class="c">// [4, 1] codes -> [4, 3] one-hot</span></code></pre>
  <p><code>handle_unknown="error"</code> (the default) throws on a category it never saw during
  <code>fit</code>; <code>"ignore"</code> emits an all-zero row instead. In production the second
  behaviour is usually what you want.</p>
</section>

<section id="decomposition">
  <h2>Decomposition</h2>
  <pre><code><span class="k">import</span> { PCA } <span class="k">from</span> "src/decomposition";

<span class="k">let</span> pca = PCA(2);
pca.fit(X);
println(string(pca.explained_variance_ratio_));   <span class="c">// [0.5012, 0.4988]</span>
<span class="k">let</span> Z = pca.transform(X);                      <span class="c">// [120, 2]</span>
<span class="k">let</span> back = pca.inverse_transform(Z);             <span class="c">// [120, 2] — original space</span></code></pre>

  <p><code>n_components</code> is an integer or <code>null</code> (keep everything).
  <code>explained_variance_ratio_</code> sums to 1 and tells you how much of the total variance
  each component carries — the scree plot is just that list.</p>

  <table>
    <thead><tr><th>Class</th><th>Choose it when</th></tr></thead>
    <tbody>
      <tr><td><code>PCA(n, whiten)</code></td><td>dense, roughly linear structure — the default</td></tr>
      <tr><td><code>TruncatedSVD(n)</code></td><td>the matrix is sparse; no centring, so it stays sparse</td></tr>
      <tr><td><code>IncrementalPCA(n, batch_size)</code></td><td>the matrix does not fit in memory</td></tr>
      <tr><td><code>FastICA(n)</code></td><td>you want statistically independent sources, not just uncorrelated ones</td></tr>
      <tr><td><code>NMF(n)</code></td><td>the data is non-negative and parts-based (text counts, spectra)</td></tr>
      <tr><td><code>KernelPCA(n, kernel, gamma)</code></td><td>the structure is non-linear</td></tr>
      <tr><td><code>SparsePCA(n_components, alpha)</code></td><td>you want interpretable components with few non-zeros</td></tr>
      <tr><td><code>RandomProjection(n)</code></td><td>you need speed and can accept a distortion bound</td></tr>
    </tbody>
  </table>

  <div class="note-box">
    <p><b>Scale before PCA.</b> PCA maximises variance, so a feature measured in millimetres will
    dominate one measured in metres. <code>StandardScaler</code> then <code>PCA</code> is the
    default order; <code>Pipeline</code> keeps it honest across folds.</p>
  </div>
</section>

<section id="anomaly">
  <h2>Outliers</h2>
  <p>Detectors are fitted on the <b>normal</b> data and asked to flag what does not fit. They are
  a separate family: <code>family()</code> returns <code>"outlier_detector"</code>, and
  <code>score</code> throws because "accuracy" has no meaning without labels.</p>

  <pre><code><span class="k">import</span> { IsolationForest } <span class="k">from</span> "src/anomaly";

<span class="k">let</span> iso = IsolationForest(100, null, 0.05, 42);
iso.fit(X_clean);                       <span class="c">// fit on data you believe is normal</span>
<span class="k">let</span> flags = iso.predict(X_new);        <span class="c">//  1 = inlier, -1 = outlier</span>
<span class="k">let</span> score = iso.decision_function(X_new);  <span class="c">// lower = more anomalous</span></code></pre>

  <table>
    <thead><tr><th>Class</th><th>Assumes</th></tr></thead>
    <tbody>
      <tr><td><code>IsolationForest</code></td><td>anomalies are few and separable — the safe default</td></tr>
      <tr><td><code>LocalOutlierFactor(k)</code></td><td>anomalies are locally sparse, not globally far</td></tr>
      <tr><td><code>OneClassSVM(nu)</code></td><td>a smooth boundary around the bulk</td></tr>
      <tr><td><code>EllipticEnvelope()</code></td><td>the bulk is Gaussian</td></tr>
      <tr><td><code>MahalanobisDetector()</code></td><td>the bulk is Gaussian and you want a distance in σ</td></tr>
      <tr><td><code>HBOS</code>, <code>ECOD</code>, <code>COPOD</code></td><td>you want a fast, univariate-ish score</td></tr>
    </tbody>
  </table>
  <p><code>contamination</code> is the expected fraction of outliers. It sets the threshold, so it
  is a modelling decision, not a technical detail: 0.05 promises that about one row in twenty is
  flagged.</p>
</section>

<section id="neural">
  <h2>Language model <small>toy scale, on purpose</small></h2>
  <p>A character-level transformer with hand-written forward and backward passes. It exists to
  show that the gradient of attention is derivable in a few dozen lines, and to give the test
  suite something with 960 real parameters to finite-difference. It is <b>not</b> a tool for
  training a useful language model.</p>

  <pre><code><span class="k">import</span> { GPT } <span class="k">from</span> "src/neural";

<span class="k">let</span> gpt = GPT(16, 2, 1, 16, 0.02, 40, 1, 1.0);
<span class="c">//        d_model heads layers max_len lr steps seed clip</span>

gpt.fit(<span class="s">"the cat sat on the mat. the cat ate. "</span>);

println(string(gpt.vocab_size_));        <span class="c">// 11 characters seen</span>
println(string(gpt.loss_history[0]));    <span class="c">// 2.4092</span>
println(string(gpt.loss_history[len(gpt.loss_history) - 1]));  <span class="c">// 1.1498</span>
println(gpt.generate(<span class="s">"the "</span>, 12, 0.7, 0));           <span class="c">// "the mathe .hethe"</span></code></pre>

  <table>
    <thead><tr><th>Piece</th><th>What it is</th></tr></thead>
    <tbody>
      <tr><td><code>CharTokenizer</code></td><td>character vocabulary in first-seen order; unknown characters alias id 0, and <code>unk</code> is reserved</td></tr>
      <tr><td><code>CausalSelfAttention</code></td><td>multi-head attention with a causal mask, plus the backward pass</td></tr>
      <tr><td><code>GPTBlock</code></td><td>LayerNorm, attention, residual, LayerNorm, MLP, residual</td></tr>
      <tr><td><code>GPT</code></td><td>embeddings, blocks, final LayerNorm, Adam with gradient clipping</td></tr>
    </tbody>
  </table>

  <p><code>fit</code> takes raw text and runs <code>steps</code> Adam steps on random windows of
  length <code>max_len</code>. <code>loss_history</code> holds one value per step — that is your
  training curve, and <code>plot_learning_curve</code> or <code>sparkline</code> will draw it.
  <code>generate</code> samples <code>n_tokens</code> characters at a given temperature;
  <code>temperature = 0</code> is greedy.</p>

  <div class="warn-box">
    <p><b>Why it will not scale.</b> The vocabulary is characters, there is no batching, no
    KV-cache, and every parameter is a plain Spid3r float. At <code>d_model = 16</code> it trains
    in a second and memorises a sentence; it has no mechanism for learning anything larger. See
    <a href="#limits">Limitations → The transformer is toy scale</a> for the measurements.</p>
  </div>
</section>

<section id="pipelines">
  <h2>Pipelines</h2>
  <p>A pipeline is a list of <code>map("name", …, "est", …)</code> steps; the last step is the
  estimator. Every step is re-fitted inside each cross-validation fold, so no information
  leaks from the test split.</p>

  <pre><code><span class="k">import</span> { Pipeline } <span class="k">from</span> "bhalu/pipeline";
<span class="k">import</span> { StandardScaler, SimpleImputer, PolynomialFeatures } <span class="k">from</span> "bhalu/preprocessing";
<span class="k">import</span> { cross_validate, GridSearchCV } <span class="k">from</span> "bhalu/model_selection";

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

<section id="plotting">
  <h2>Plotting <small>SVG text, no graphics runtime</small></h2>
  <p>A figure here is a string containing SVG. There is no canvas, no display server and no
  rasteriser — which is exactly why it works everywhere a Spid3r program runs. The output is
  vector, so it stays sharp at any size, it is diff-able in a test, and it inlines into an HTML
  page with no scripts and no network.</p>

  <h4>Two APIs</h4>
  <p>One call per figure when you know what you want:</p>
  <pre><code><span class="k">import</span> "src/plot" <span class="k">as</span> P;

<span class="k">let</span> svg = P.plot_hist(u.col_array(X, 0), map(<span class="s">"bins"</span>, 14, <span class="s">"density"</span>, <span class="k">true</span>));
P.save_svg(svg, <span class="s">"hist.svg"</span>);</code></pre>

  <p>Or the grammar, when you want to compose layers yourself:</p>
  <pre><code>P.GG(u.col_array(X, 0), y)
  .point()
  .smooth()
  .title(<span class="s">"Response against the first feature"</span>)
  .xlab(<span class="s">"a"</span>)
  .ylab(<span class="s">"y"</span>)
  .save(<span class="s">"scatter.svg"</span>);</code></pre>

  <p>Layers: <code>.point()</code> <code>.line()</code> <code>.bar()</code> <code>.hist()</code>
  <code>.box()</code> <code>.violin()</code> <code>.ecdf()</code> <code>.smooth()</code>
  <code>.hline()</code> <code>.vline()</code>.
  Options: <code>.title()</code> <code>.subtitle()</code> <code>.xlab()</code>
  <code>.ylab()</code> <code>.size(w, h)</code> <code>.xlim()</code> <code>.ylim()</code>
  <code>.xticks(labels)</code> <code>.nogrid()</code>.</p>

  <h4>Every figure</h4>
  <table>
    <thead><tr><th>Call</th><th>Draws</th><th>Fed by</th></tr></thead>
    <tbody>
      <tr><td><code>plot_scatter(x, y)</code></td><td>points, optional least-squares line</td><td>two feature columns</td></tr>
      <tr><td><code>plot_line(x, series)</code></td><td>one or more series</td><td>a loss curve, a sweep</td></tr>
      <tr><td><code>plot_hist(x, opts)</code></td><td>bins, optional KDE overlay</td><td>one column</td></tr>
      <tr><td><code>plot_bar(labels, values)</code></td><td>vertical bars</td><td>counts, scores</td></tr>
      <tr><td><code>plot_box(samples)</code></td><td>boxes with 1.5·IQR whiskers</td><td>one list per group</td></tr>
      <tr><td><code>plot_violin(samples)</code></td><td>kernel density per group</td><td>one list per group</td></tr>
      <tr><td><code>plot_ecdf(x)</code></td><td>staircase empirical CDF</td><td>one column</td></tr>
      <tr><td><code>plot_qq(x)</code></td><td>quantiles against a normal reference</td><td>one column</td></tr>
      <tr><td><code>plot_heatmap(m)</code></td><td>a matrix as colour</td><td>any 2-D array</td></tr>
      <tr><td><code>plot_corr(X, names)</code></td><td>correlation matrix, diverging at 0</td><td>the design matrix</td></tr>
      <tr><td><code>plot_confusion(y_true, y_pred)</code></td><td>a confusion matrix, counts annotated</td><td>labels and predictions</td></tr>
      <tr><td><code>plot_roc(y, scores)</code></td><td>ROC with the diagonal reference</td><td><code>predict_proba</code></td></tr>
      <tr><td><code>plot_pr(y, scores)</code></td><td>precision–recall</td><td><code>predict_proba</code></td></tr>
      <tr><td><code>plot_residuals(y, yhat)</code></td><td>residuals against fitted, zero line</td><td>a fitted regressor</td></tr>
      <tr><td><code>plot_learning_curve(sizes, tr, te)</code></td><td>train and validation against n</td><td>the <code>learning_curve</code> map</td></tr>
      <tr><td><code>plot_validation_curve(params, tr, te)</code></td><td>score against a hyperparameter</td><td>the <code>validation_curve</code> map</td></tr>
      <tr><td><code>plot_importance(names, values)</code></td><td>ranked horizontal bars</td><td><code>explain.feature_importance</code></td></tr>
      <tr><td><code>plot_waterfall(names, φ, base, pred)</code></td><td>SHAP contributions from base to prediction</td><td><code>explain.shap_values</code></td></tr>
      <tr><td><code>plot_scree(evr)</code></td><td>individual and cumulative variance</td><td><code>pca.explained_variance_ratio_</code></td></tr>
      <tr><td><code>plot_silhouette(X, labels)</code></td><td>per-row silhouette, sorted</td><td><code>KMeans.labels_</code></td></tr>
      <tr><td><code>plot_pairplot(X, names)</code></td><td>an n×n grid, histograms on the diagonal</td><td>the design matrix</td></tr>
    </tbody>
  </table>

  <p>For a terminal, <code>sparkline(xs)</code> returns one line of block characters and
  <code>ascii_hist(xs, bins)</code> returns a text histogram — no file, no viewer.</p>

  <h4>A report</h4>
  <pre><code><span class="k">import</span> { Report } <span class="k">from</span> "src/plot";

<span class="k">let</span> rep = Report(<span class="s">"Model report"</span>, <span class="s">"fitted 2026-11-30"</span>);
rep.add(<span class="s">"Residuals"</span>, P.plot_residuals(yte, yhat), <span class="s">"R2 = 0.91"</span>);
rep.add(<span class="s">"Importance"</span>, P.plot_importance(names, ex.feature_importance(model, names)));
rep.save(<span class="s">"html/report.html"</span>);</code></pre>

  <p><code>Report</code> writes one self-contained page: every figure inlined, no scripts, no
  external requests. It opens offline and survives being emailed.</p>

  <div class="note-box">
    <p><b>Where the files go.</b> Generated pages live in <code>html/</code>:
    <code>html/doc.html</code> (this page), <code>html/ml_plots.html</code> from
    <code>ml plots</code>, and <code>html/plots_report.html</code> from
    <code>examples/06_plots.mt</code>. Run that example to see all 21 figure types on real fitted
    models.</p>
  </div>

  <div class="warn-box">
    <p><b>Text is not measured.</b> With no font metrics the renderer assumes 0.55 em per
    character, so very long tick labels on a narrow axis can still collide, and a tick that falls
    outside the panel is dropped rather than drawn. See
    <a href="#limits">Limitations → Plotting</a>.</p>
  </div>
</section>

<section id="persistence">
  <h2>Persistence</h2>
  <p><code>save_model</code> writes a plain-text file: a six-line header, a checksum, and a tagged
  payload. <b>No code is ever executed when loading</b> — an unknown class name is a hard error.</p>

  <pre><code>spid3r-ml-model
format_version 1
ml_version {{VERSION}}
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

  <pre><code><span class="k">import</span> "bhalu/persistence" <span class="k">as</span> pers;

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

<section id="cli">
  <h2>Command line</h2>
  <p><code>src/cli.mt</code> is a small program that exercises the package from the outside — useful
  as a smoke test after an upgrade, and as a worked example of every workflow.</p>

  <pre><code>spid3r run src/cli.mt &lt;command&gt;</code></pre>

  <table>
    <thead><tr><th>Command</th><th>Does</th></tr></thead>
    <tbody>
      <tr><td><code>version</code></td><td>version string, module count, class and function counts</td></tr>
      <tr><td><code>catalogue</code></td><td>every estimator, grouped by module, with its constructor</td></tr>
      <tr><td><code>demo</code></td><td>a guided tour: regression, classification, clustering, a pipeline, persistence</td></tr>
      <tr><td><code>selftest</code></td><td>33 assertions on the live objects — identities, round-trips, error paths</td></tr>
      <tr><td><code>bench</code></td><td>micro-benchmarks of the hot paths, as a table</td></tr>
      <tr><td><code>plots</code></td><td>writes <code>html/ml_plots.html</code>, ten figures from synthetic data</td></tr>
      <tr><td><code>help</code></td><td>the list above</td></tr>
    </tbody>
  </table>

  <p>Exit status is 0 on success and non-zero when an assertion fails, so
  <code>selftest</code> works as a CI gate.</p>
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

<section id="trouble">
  <h2>Troubleshooting</h2>
  <p>These are the errors people actually hit, in the order they hit them. Most are Spid3r
  language rules rather than bugs in the package — the message points at the right place, but the
  fix is not always obvious from the message alone.</p>

  <table>
    <thead><tr><th>Message</th><th>What happened</th><th>Fix</th></tr></thead>
    <tbody>
      <tr>
        <td><code>cannot multiply instance and float</code></td>
        <td>a landlord routine returned an <code>NDArray</code> where you expected a number —
        <code>ll.sin(x)</code>, <code>ll.floor(x)</code>, <code>ll.abs(x)</code> all return a 0-d
        array even for a scalar</td>
        <td>use the builtins <code>sin</code>, <code>floor</code>, <code>ceil</code>,
        <code>abs</code>, <code>sqrt</code>, <code>log10</code>, which return floats</td>
      </tr>
      <tr>
        <td><code>int values have no methods</code></td>
        <td>a scalar was passed where an options map is expected —
        <code>plot_hist(x, 12)</code></td>
        <td>wrap it: <code>plot_hist(x, map("bins", 12))</code>. Every <code>o = null</code>
        parameter is an options map</td>
      </tr>
      <tr>
        <td><code>cannot add list and list</code></td>
        <td><code>xs = xs + [v]</code> — lists do not support <code>+</code> in Spid3r</td>
        <td><code>xs.push(v)</code></td>
      </tr>
      <tr>
        <td><code>expected '{', found 'is'</code></td>
        <td>there is no <code>is</code> operator</td>
        <td><code>type_of(v) == "list"</code>, or <code>ll.is_array(v)</code> for an array</td>
      </tr>
      <tr>
        <td><code>instance has no length</code></td>
        <td>an <code>NDArray</code> is not a list; <code>len()</code> does not apply</td>
        <td><code>a.shape[0]</code> for rows, <code>a.to_list()</code> for a real list</td>
      </tr>
      <tr>
        <td><code>expected a number, found map</code></td>
        <td>a list of maps was passed where a list of numbers belongs — usually
        <code>explain.feature_importance</code> results fed into a function expecting values</td>
        <td><code>plot_importance</code> accepts the list of maps directly; otherwise extract the
        field with <code>rows[i]["importance"]</code></td>
      </tr>
      <tr>
        <td><code>cannot mix strings with numeric elements</code></td>
        <td><code>ll.array</code> is numeric only, so a list of strings cannot become an array —
        this is what <code>LabelEncoder</code> and the encoders reject</td>
        <td>map your strings to integer codes yourself and keep the mapping</td>
      </tr>
      <tr>
        <td><code>X has 3 features, the estimator was fitted with 2</code></td>
        <td>a scaler or selector was applied to one matrix and not the other</td>
        <td>put every step in a <code>Pipeline</code> so <code>predict</code> sees the same
        transformations as <code>fit</code></td>
      </tr>
      <tr>
        <td><code>… is not fitted</code></td>
        <td><code>predict</code> before <code>fit</code>, or <code>clone()</code> was called and
        the copy was never fitted — <code>clone</code> is unfitted by design</td>
        <td>call <code>fit</code>; <code>is_fitted()</code> tells you the state</td>
      </tr>
      <tr>
        <td><code>Unknown parameter 'alpah'</code></td>
        <td><code>set_params</code> validates every key before writing any</td>
        <td><code>get_params()</code> lists the accepted names</td>
      </tr>
      <tr>
        <td>a method is missing on a model you just built</td>
        <td>on Spid3r 1.5.4, <code>new ClassName(...)</code> bound only that class's own
        members; fixed in 1.5.5</td>
        <td>construct with <code>ClassName(...)</code> — the convention everywhere in this package</td>
      </tr>
    </tbody>
  </table>

  <h4>When the numbers look wrong</h4>
  <ul>
    <li><b>Score far too good.</b> Something leaked: a scaler fitted on the whole matrix, a target
    column left in <code>X</code>, or a split done before a group-aware split was needed. Use
    <code>cross_validate</code> on a <code>Pipeline</code> and the number will fall to something
    believable.</li>
    <li><b>Score far too bad.</b> Check the scale — an unscaled distance-based model on features
    with different units behaves like a model that ignores the small ones. Check the label encoding
    too: <code>classes_</code> is sorted, so class 1 is not necessarily the one you meant.</li>
    <li><b>Different numbers on every run.</b> Pass <code>random_state</code>. K-means, the forests,
    <code>SGDClassifier</code>, <code>train_test_split</code> and the CV splitters all accept one.</li>
    <li><b>Accuracy looks great, the minority class is never predicted.</b> That is what accuracy
    does under imbalance. Switch to <code>balanced_accuracy_score</code> and
    <code>class_weight="balanced"</code>.</li>
  </ul>
</section>

<section id="reading">
  <h2>Reading the API</h2>
  <p>Every module below is generated by parsing the source, so it cannot drift from the code. The
  columns mean:</p>

  <table>
    <thead><tr><th>Column</th><th>Meaning</th></tr></thead>
    <tbody>
      <tr><td><b>Class</b></td><td>the constructor name you write</td></tr>
      <tr><td><b>Base</b></td><td>the class it inherits from — this is what decides which calls exist. Everything under <code>BaseEstimator</code> answers <code>fit</code>/<code>get_params</code>/<code>clone</code>; a <code>BaseTransformer</code> additionally answers <code>transform</code></td></tr>
      <tr><td><b>Constructor</b></td><td>the arguments and their defaults. A default of <code>null</code> usually means "decide from the data"</td></tr>
      <tr><td><b>What it does</b></td><td>the first sentence of the class's own doc comment</td></tr>
      <tr><td><b>Function</b></td><td>module-level helpers: <code>ml.fn_name(...)</code> or imported by name. The signature shows the parameters as declared</td></tr>
    </tbody>
  </table>

  <p>The filter box in the header narrows the tables as you type — it matches class names,
  function names, bases and descriptions. Press <kbd>/</kbd> to jump to it.</p>

  <p>Fitted attributes are not listed in these tables. The convention is consistent: anything
  ending in an underscore exists only after <code>fit</code> — <code>coef_</code>,
  <code>classes_</code>, <code>labels_</code>, <code>mean_</code>, <code>components_</code>,
  <code>explained_variance_ratio_</code>, <code>feature_importances_</code>,
  <code>n_features_in_</code>. Reading one before <code>fit</code> gives you <code>null</code>,
  not an error.</p>

  <div class="note-box">
    <p><b>Full signatures with every default</b> live in
    <code>documentation/api.md</code>, which also lists each method per class. This page lists the
    classes and module functions; <code>api.md</code> is the method-level reference. Both are
    generated from the same parse, so they always agree.</p>
    <p>Helpers that are public only so another module can call them — <code>opt</code>,
    <code>hex_rgb</code>, <code>strip_svg</code> and friends — are left out of the tables here and
    counted under <i>internal helpers not listed</i>. They are not re-exported by
    <code>ml/lib</code>, so code that depends on them is depending on a private detail.</p>
  </div>
</section>

<section id="layout">
  <h2>Project layout</h2>
  <pre><code>bhalu/
├── README.md                 overview, install, catalogue
├── spider.toml               package manifest (name = "bhalu", bin = src/cli.mt)
├── html/                     generated pages — open html/doc.html first
│   ├── doc.html              this page
│   ├── ml_plots.html         figure gallery from `bhalu plots`
│   └── plots_report.html     18 figures from examples/06_plots.mt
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
│   ├── plotting.md           the figure grammar, the catalogue, the limits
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
ml plots        write html/ml_plots.html — ten figures
ml help         usage</code></pre>

  <h4>Generated artefacts</h4>
  <p><code>src/lib.mt</code>, <code>documentation/api.md</code> and this page are generated. Edit
  the modules, then regenerate:</p>
  <pre><code>python tools/gen_facade.py      <span class="c"># src/lib.mt — exact-argument re-export wrappers</span>
python tools/gen_docs.py        <span class="c"># documentation/api.md</span>
python tools/gen_doc_html.py    <span class="c"># html/doc.html</span></code></pre>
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
  <span>numerical backend: landlord {{LANDLORD_VERSION}}</span>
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
