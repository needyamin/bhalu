#!/usr/bin/env python3
"""vendor_check.py -- keep vendor/landlord honest.

`ml` vendors landlord (see vendor/README.md) so it runs with no install step.
The trade-off is that upstream fixes do not arrive by themselves, and a local
edit silently becomes an invisible fork. This tool makes both visible.

    python tools/vendor_check.py verify
        Hash every file in vendor/landlord against the recorded manifest.
        Fails if anything was edited, added or removed -- i.e. if the copy is
        no longer exactly the release it claims to be.

    python tools/vendor_check.py diff <path-to-landlord-checkout>
        Compare the vendored copy with an upstream checkout (or a newer
        release) and list what changed, so an upgrade is a reviewable diff
        instead of a blind copy-paste.

    python tools/vendor_check.py stamp <path-to-landlord-checkout>
        Rewrite the manifest from that checkout. Run this in the same commit
        as the new files.

Line endings are normalised to LF before hashing, so the manifest survives
git's autocrlf conversion on a fresh checkout.
"""

import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "landlord"
MANIFEST = ROOT / "vendor" / "landlord.manifest.json"
UPSTREAM_URL = "https://github.com/spid3r-lang/landlord"


# ---------------------------------------------------------------- helpers

def read_normalised(path: Path) -> str:
    """Text with CRLF folded to LF, so hashes are checkout-independent."""
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


def sha_of(path: Path) -> str:
    return hashlib.sha256(read_normalised(path).encode("utf-8")).hexdigest()


def mt_files(directory: Path) -> dict:
    """basename -> Path, for *.mt directly inside `directory`."""
    return {p.name: p for p in sorted(directory.glob("*.mt"))}


def upstream_src(checkout: Path) -> Path:
    """Upstream keeps sources in src/; the vendored copy is flat."""
    src = checkout / "src"
    if not src.is_dir():
        sys.exit(f"error: {checkout} has no src/ directory -- is that a landlord checkout?")
    return src


def upstream_version(checkout: Path) -> str:
    manifest = checkout / "spider.toml"
    if not manifest.is_file():
        return "unknown"
    text = read_normalised(manifest)
    m = re.search(r'^\s*version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1) if m else "unknown"


def load_manifest() -> dict:
    if not MANIFEST.is_file():
        sys.exit(
            f"error: {MANIFEST.relative_to(ROOT)} is missing.\n"
            "       run: python tools/vendor_check.py stamp <path-to-landlord-checkout>"
        )
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def line_counts(old: str, new: str) -> tuple:
    """(added, removed) line counts between two texts."""
    import difflib

    added = removed = 0
    for line in difflib.unified_diff(
        old.splitlines(), new.splitlines(), lineterm="", n=0
    ):
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


# ---------------------------------------------------------------- commands

def cmd_verify() -> int:
    manifest = load_manifest()
    recorded = manifest["files"]
    actual = mt_files(VENDOR)

    edited, missing, extra = [], [], []
    for name, digest in sorted(recorded.items()):
        if name not in actual:
            missing.append(name)
        elif sha_of(actual[name]) != digest:
            edited.append(name)
    for name in sorted(actual):
        if name not in recorded:
            extra.append(name)

    print(f"vendor/landlord  vs  landlord {manifest['version']}  ({len(recorded)} files)")

    if not (edited or missing or extra):
        print(f"  ok    all {len(recorded)} files match the recorded release")
        return 0

    for name in edited:
        print(f"  EDITED   {name:<20} local edit -- this is now an invisible fork")
    for name in missing:
        print(f"  MISSING  {name:<20} expected from the release but gone")
    for name in extra:
        print(f"  EXTRA    {name:<20} not part of the release")

    print()
    print(f"  {len(edited) + len(missing) + len(extra)} problem(s): vendor/ is no longer landlord {manifest['version']}")
    print("  Either revert the change, or -- if it is a real fix -- send it upstream")
    print("  and upgrade properly: python tools/vendor_check.py stamp <checkout>")
    return 1


def cmd_diff(checkout: Path, show_patch: bool) -> int:
    manifest = load_manifest()
    src = upstream_src(checkout)
    old_files = mt_files(VENDOR)
    new_files = mt_files(src)

    print(f"vendored: landlord {manifest['version']}")
    print(f"upstream: landlord {upstream_version(checkout)}  ({checkout})")

    up_ver = upstream_version(checkout)
    if up_ver != manifest["version"]:
        print(f"  version   {manifest['version']} -> {up_ver}")
    else:
        print(f"  version   unchanged ({manifest['version']})")

    changed, added, removed = [], [], []
    for name, new_path in sorted(new_files.items()):
        if name not in old_files:
            added.append(name)
        else:
            old_text = read_normalised(old_files[name])
            new_text = read_normalised(new_path)
            if old_text != new_text:
                a, r = line_counts(old_text, new_text)
                changed.append((name, a, r))
    for name in sorted(old_files):
        if name not in new_files:
            removed.append(name)

    for name, a, r in changed:
        print(f"  changed   {name:<20} +{a} -{r}")
    for name in added:
        n = len(read_normalised(new_files[name]).splitlines())
        print(f"  added     {name:<20} {n} lines")
    for name in removed:
        print(f"  removed   {name:<20}")

    total = len(changed) + len(added) + len(removed)
    print()
    if total == 0:
        print("  identical -- vendor/ is exactly this checkout")
        return 0

    print(f"  {total} file(s) differ")
    if show_patch:
        import difflib

        for name, _, _ in changed:
            print()
            print(f"--- {name} ---")
            diff = difflib.unified_diff(
                read_normalised(old_files[name]).splitlines(),
                read_normalised(src / name).splitlines(),
                fromfile=f"vendor/landlord/{name}",
                tofile=f"upstream/{name}",
                lineterm="",
                n=2,
            )
            for line in diff:
                print(line)
    else:
        print("  re-run with --patch to see the actual changes")
    return 0


def cmd_stamp(checkout: Path) -> int:
    src = upstream_src(checkout)
    files = mt_files(src)
    if not files:
        sys.exit(f"error: no *.mt files in {src}")

    manifest = {
        "package": "landlord",
        "version": upstream_version(checkout),
        "source": UPSTREAM_URL,
        "stamped": date.today().isoformat(),
        "note": "generated by tools/vendor_check.py stamp; line endings normalised to LF before hashing",
        "files": {name: sha_of(path) for name, path in files.items()},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"stamped landlord {manifest['version']}: {len(files)} files -> {MANIFEST.relative_to(ROOT)}")
    return 0


# ---------------------------------------------------------------- entry point

def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0

    cmd = argv[0]
    if cmd == "verify":
        return cmd_verify()
    if cmd == "diff":
        if len(argv) < 2:
            sys.exit("error: diff needs a path to a landlord checkout")
        return cmd_diff(Path(argv[1]).resolve(), "--patch" in argv)
    if cmd == "stamp":
        if len(argv) < 2:
            sys.exit("error: stamp needs a path to a landlord checkout")
        return cmd_stamp(Path(argv[1]).resolve())

    sys.exit(f"error: unknown command '{cmd}' (try --help)")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
