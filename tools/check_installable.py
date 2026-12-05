#!/usr/bin/env python3
"""check_installable.py -- run the package the way a consumer receives it.

`spkg install` flattens a package's `src/` into `vendor/<name>/`. That layout is
not what the repository looks like: during development a module can import
"utils" and find `src/utils.mt` beside it, and an import written as "src/utils"
also resolves because the project root contains `src/`. After install there is
no `src/` directory at all, so every `"src/..."` import fails for consumers.

bhalu 0.1.0 shipped with 38 such imports across five modules: it passed 18 test
suites in the repository and could not be imported by a single user. This script
is the check that would have caught it.

It builds the flattened layout in a temp directory -- package modules plus the
vendored dependencies -- and runs a smoke program against it.

    python tools/check_installable.py          # exit 0 if a consumer can use it
    python tools/check_installable.py -v       # keep the temp dir and echo output
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
VENDOR = ROOT / "vendor"

SMOKE = """\
import "{name}/lib" as ml;
import "landlord/lib" as ll;
import {{ LinearRegression }} from "{name}/regression";
import {{ StandardScaler }} from "{name}/preprocessing";

fn main() {{
    let a = ll.arange(0.0, 4.0, 1.0);
    if len(a.to_list()) != 4 {{ throw "landlord did not resolve"; }}

    let rows = list();
    let y = list();
    let i = 0;
    while i < 20 {{
        let x1 = float(i);
        let x2 = float(i % 5);
        rows.push(list(x1, x2));
        y.push(2.0 * x1 + 0.5 * x2 + 1.0);
        i += 1;
    }}
    let X = ml.from_rows(rows, 2);

    let model = LinearRegression();
    model.fit(X, y);
    if ml.r2_score(y, model.predict(X)) < 0.99 {{ throw "model did not fit"; }}

    let sc = StandardScaler();
    sc.fit(X);
    if len(sc.transform(X).to_list()) != 20 {{ throw "transformer failed"; }}

    println("RESULT OK");
}}
"""


def package_name() -> str:
    text = (ROOT / "spider.toml").read_text(encoding="utf-8", errors="replace")
    m = re.search(r'^\s*name\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        sys.exit("error: no [package] name in spider.toml")
    return m.group(1)


def declared_version() -> str:
    text = (ROOT / "spider.toml").read_text(encoding="utf-8", errors="replace")
    m = re.search(r'^\s*version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1) if m else ""


def code_version() -> str:
    text = (SRC / "utils.mt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r'public const ML_VERSION: string = "([^"]+)"', text)
    return m.group(1) if m else ""


def scan_prefixed_imports() -> list:
    """Imports that only resolve from the repository, not from vendor/."""
    bad = []
    for path in sorted(SRC.rglob("*.mt")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(r'(import\s+"src/|from\s+"src/)', line):
                bad.append(f"{path.relative_to(ROOT).as_posix()}:{lineno}: {line.strip()}")
    return bad


def main(argv) -> int:
    verbose = "-v" in argv
    name = package_name()

    print(f"checking {name} the way `spkg install` delivers it")

    # 1. the cheap, precise check
    bad = scan_prefixed_imports()
    if bad:
        print(f"  FAIL  {len(bad)} import(s) use the 'src/' prefix and will break after install:")
        for line in bad[:10]:
            print(f"        {line}")
        if len(bad) > 10:
            print(f"        ... and {len(bad) - 10} more")
        print("        write them relative to the file instead: import \"utils\" as u;")
        return 1
    print("  ok    no 'src/'-prefixed imports in src/")

    # 1b. the banner and `ml version` must not disagree with the manifest
    declared, code = declared_version(), code_version()
    if not declared or not code:
        print("  FAIL  could not read a version from spider.toml or src/utils.mt")
        return 1
    if declared != code:
        print(f"  FAIL  spider.toml says {declared} but ML_VERSION says {code};")
        print("        `ml version` would print the wrong number")
        return 1
    print(f"  ok    ML_VERSION matches spider.toml ({declared})")

    # 2. the real proof: build the flattened layout and run against it
    tmp = Path(tempfile.mkdtemp(prefix="bhalu-install-"))
    try:
        pkg_dir = tmp / "vendor" / name
        pkg_dir.mkdir(parents=True)
        n = 0
        for path in SRC.rglob("*"):
            if path.is_file():
                shutil.copy2(path, pkg_dir / path.name)
                n += 1

        dep_src = VENDOR / "landlord"
        if dep_src.is_dir():
            dep_dst = tmp / "vendor" / "landlord"
            dep_dst.mkdir(parents=True)
            for path in dep_src.glob("*.mt"):
                shutil.copy2(path, dep_dst / path.name)

        (tmp / "smoke.mt").write_text(SMOKE.format(name=name), encoding="utf-8")

        proc = subprocess.run(
            ["spid3r", "run", "smoke.mt"],
            cwd=tmp,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        out = (proc.stdout or "") + (proc.stderr or "")

        if proc.returncode != 0 or "RESULT OK" not in out:
            print(f"  FAIL  smoke program failed against the flattened layout ({n} files)")
            for line in out.strip().splitlines()[:12]:
                if not line.startswith("warning[pkg]"):
                    print(f"        {line}")
            if verbose:
                print(f"        temp dir kept: {tmp}")
            return 1

        print(f"  ok    smoke program ran against vendor/{name}/ ({n} files)")
        print("  PASS  installable from the registry")
        return 0
    finally:
        if not verbose:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"  note  temp dir kept: {tmp}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
