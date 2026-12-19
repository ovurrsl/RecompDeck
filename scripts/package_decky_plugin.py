# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""
Package RecompDeck into an All-in-One Decky Loader plugin .zip (< 10 MB)
while strictly enforcing Legal Hygiene (zero keys/firmware/ROMs) and Native Linux invariants (zero .exe/.dll).
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path
from typing import List, Tuple

MAX_PLUGIN_ZIP_BYTES = 10 * 1024 * 1024  # Strict < 10 MB Decky plugin zip invariant

FORBIDDEN_FILENAMES = {"prod.keys", "title.keys", "dev.keys", "console.keys"}
FORBIDDEN_SUFFIXES = {".nsp", ".xci", ".nca", ".nsz", ".xcz", ".exe", ".dll"}

REQUIRED_RELATIVE_PATHS = (
    "plugin.json",
    "package.json",
    "main.py",
    "NOTICE.txt",
    "native_runner/include/recomp_host_api.h",
    "assets/open_sysdata/pua_glyph_map.json",
    "assets/open_sysdata/open_mii_default.json",
    "assets/banner.svg",
)


SKIP_AUDIT_DIRS = {"node_modules", ".git", "target", "__pycache__", "external_refs"}


def audit_tree_hygiene(repo_root: Path) -> List[Path]:
    """Scan workspace for forbidden proprietary keys, title dumps, or Win32 PE files."""
    violations: List[Path] = []
    for p in repo_root.rglob("*"):
        if any(part in SKIP_AUDIT_DIRS for part in p.relative_to(repo_root).parts):
            continue
        if not p.is_file():
            continue
        if p.name.lower() in FORBIDDEN_FILENAMES or p.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(p)
    return violations


def build_decky_plugin_zip(
    repo_root: Path, out_zip: Path, require_runner: bool = True
) -> Tuple[Path, str, int]:
    """
    Create a Decky Loader installable RecompDeck.zip (< 10 MB) with top-level `RecompDeck/` folder.
    Returns (zip_path, sha256_hex, size_bytes).

    With ``require_runner=True`` (the default) a missing native runner binary is a
    hard error: a plugin zip without ``bin/deck-recomp-runner`` installs but cannot
    launch games. Pass ``require_runner=False`` only for dev-only packages that
    intentionally omit the runner (exposed on the CLI as ``--allow-no-runner``).
    """
    violations = audit_tree_hygiene(repo_root)
    if violations:
        names = ", ".join(str(v.relative_to(repo_root)) for v in violations)
        raise ValueError(f"Legal/Architecture hygiene violation — forbidden files present: {names}")

    for req in REQUIRED_RELATIVE_PATHS:
        if not (repo_root / req).is_file():
            raise FileNotFoundError(f"Missing required plugin file: {req}")

    include_files: List[Path] = [repo_root / r for r in REQUIRED_RELATIVE_PATHS]
    include_files.extend(sorted((repo_root / "py_modules").glob("*.py")))
    if (repo_root / "src").is_dir():
        include_files.extend(sorted((repo_root / "src").glob("*.ts")))
        include_files.extend(sorted((repo_root / "src").glob("*.tsx")))
    runner_bin = repo_root / "native_runner" / "deck-recomp-runner"
    if runner_bin.is_file():
        include_files.append(runner_bin)
    elif require_runner:
        raise FileNotFoundError(
            "Missing native runner binary: native_runner/deck-recomp-runner — "
            "build it first with `make -C native_runner`, or pass "
            "require_runner=False / --allow-no-runner for a dev-only package"
        )
    dist_js = repo_root / "dist" / "index.js"
    if dist_js.is_file():
        include_files.append(dist_js)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in include_files:
            rel = file_path.relative_to(repo_root).as_posix()
            if rel == "native_runner/deck-recomp-runner":
                rel = "bin/deck-recomp-runner"  # official Decky layout: binaries under bin/
            zf.write(file_path, arcname=f"RecompDeck/{rel}")
        if not dist_js.is_file():
            zf.writestr(
                "RecompDeck/dist/index.js",
                "/* Built by `rollup -c` from src/index.tsx during CI release */\n",
            )

    size_bytes = out_zip.stat().st_size
    if size_bytes >= MAX_PLUGIN_ZIP_BYTES:
        out_zip.unlink(missing_ok=True)
        raise ValueError(
            f"Plugin zip {size_bytes} bytes exceeds 10 MB limit ({MAX_PLUGIN_ZIP_BYTES} bytes)"
        )

    sha256_hex = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    return out_zip, sha256_hex, size_bytes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Package RecompDeck into a Decky Loader plugin zip.")
    parser.add_argument(
        "--allow-no-runner",
        action="store_true",
        help=(
            "Build a dev-only package even when native_runner/deck-recomp-runner "
            "has not been built yet (the resulting plugin cannot launch games)"
        ),
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    out_zip = repo_root / "build" / "RecompDeck-v0.0.1.zip"
    try:
        zip_path, digest, sz = build_decky_plugin_zip(
            repo_root, out_zip, require_runner=not args.allow_no_runner
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.allow_no_runner and not (repo_root / "native_runner" / "deck-recomp-runner").is_file():
        print("warning: packaged without bin/deck-recomp-runner (--allow-no-runner)", file=sys.stderr)
    print(f"Packaged {zip_path} ({sz} bytes < 10 MB, sha256={digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
