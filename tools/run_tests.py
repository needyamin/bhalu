"""Run every `tests/test_*.mt` file with the real Spid3r runtime.

Each test file is a standalone program; a non-zero exit code means failure.
Run from the package root:

    python tools/run_tests.py            # run everything
    python tools/run_tests.py -v         # also print each program's output
    python tools/run_tests.py pipe expl  # only tests whose name contains these
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"


def main(argv: list[str]) -> int:
    verbose = False
    filters: list[str] = []
    for a in argv:
        if a in ("-v", "--verbose"):
            verbose = True
        else:
            filters.append(a)

    files = sorted(TESTS.glob("test_*.mt"))
    if filters:
        files = [f for f in files if any(k in f.stem for k in filters)]
    if not files:
        print("no tests matched", file=sys.stderr)
        return 1

    failures: list[tuple[str, str]] = []
    # Suites that exercise persistence write *.model files next to the working
    # directory. Snapshot first so the run can remove exactly what it created and
    # leave the package root as clean as it found it.
    models_before = set(ROOT.glob("*.model"))
    t_start = time.time()
    for path in files:
        t0 = time.time()
        proc = subprocess.run(
            ["spid3r", "run", str(path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        dt = time.time() - t0
        ok = proc.returncode == 0
        print(f"{'PASS' if ok else 'FAIL'}  {path.name:<20} {dt:6.2f}s")
        if verbose and proc.stdout.strip():
            for line in proc.stdout.rstrip().splitlines():
                print(f"      | {line}")
        if not ok:
            detail = (proc.stderr or proc.stdout).strip()
            failures.append((path.name, detail))

    # `test_plot.mt` writes a figure and a report to prove the writers work.
    for scratch in list(ROOT.glob("_plot_test.*")):
        try:
            scratch.unlink()
        except OSError as exc:
            print(f"warning: could not remove {scratch.name}: {exc}", file=sys.stderr)

    for leftover in sorted(set(ROOT.glob("*.model")) - models_before):
        try:
            leftover.unlink()
        except OSError as exc:
            print(f"warning: could not remove {leftover.name}: {exc}", file=sys.stderr)

    total = time.time() - t_start
    print()
    print(f"{len(files) - len(failures)}/{len(files)} suites passed in {total:.2f}s")
    for name, detail in failures:
        print()
        print(f"--- {name} ---")
        print(detail[:4000])
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
