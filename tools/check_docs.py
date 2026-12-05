"""Run the documentation's paste-able programs.

A fenced `spid3r` block that contains both `import` and `fn main` reads as a
program the reader is meant to save and run. Those blocks are the ones this
script executes, in the flattened `vendor/<pkg>/` layout `spkg install`
produces, so a snippet cannot rot into "unknown name 'X'" without a failure.

Narrative fragments (no `import`, no `main`) are deliberately skipped — they
are excerpts of an example that already runs in `examples/`.

    python tools/check_docs.py          # exit 0 if every program block runs
    python tools/check_docs.py -v       # keep the temp dir and echo output
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
VENDOR = ROOT / "vendor"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_installable import package_name  # noqa: E402

DOCS = [ROOT / "README.md"] + sorted((ROOT / "documentation").glob("*.md"))


def program_blocks(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.findall(r"```spid3r\n(.*?)```", text, re.S)
    return [b for b in blocks if "import " in b and "fn main" in b]


def build_layout(tmp: Path, name: str) -> None:
    pkg = tmp / "vendor" / name
    pkg.mkdir(parents=True)
    for path in SRC.rglob("*"):
        if path.is_file():
            shutil.copy2(path, pkg / path.name)
    dep_src = VENDOR / "landlord"
    if dep_src.is_dir():
        dep = tmp / "vendor" / "landlord"
        dep.mkdir(parents=True)
        for path in dep_src.glob("*.mt"):
            shutil.copy2(path, dep / path.name)


def main(argv: list[str]) -> int:
    verbose = "-v" in argv
    name = package_name()

    cases = []
    for doc in DOCS:
        if not doc.is_file():
            continue
        for i, block in enumerate(program_blocks(doc)):
            cases.append((doc, i, block))

    if not cases:
        print("no runnable documentation blocks found", file=sys.stderr)
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="bhalu-docs-"))
    failures = []
    try:
        build_layout(tmp, name)
        for doc, i, block in cases:
            rel = doc.relative_to(ROOT).as_posix()
            fname = f"doc_{doc.stem}_{i}.mt"
            (tmp / fname).write_text(block, encoding="utf-8")
            proc = subprocess.run(
                ["spid3r", "run", fname],
                cwd=tmp,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            ok = proc.returncode == 0
            print(f"{'PASS' if ok else 'FAIL'}  {rel} block {i}")
            if not ok:
                detail = ((proc.stderr or "") + (proc.stdout or "")).strip()
                failures.append((rel, i, detail))
            elif verbose:
                for line in (proc.stdout or "").strip().splitlines()[:6]:
                    print(f"      | {line}")

        if failures:
            for rel, i, detail in failures:
                print(f"\n--- {rel} block {i} ---")
                print(detail[:1500])
            return 1

        print(f"\n{len(cases)}/{len(cases)} documentation programs ran")
        return 0
    finally:
        if verbose:
            print(f"note  temp dir kept: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
