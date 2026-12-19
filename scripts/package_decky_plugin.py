# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""
Package RecompDeck into an All-in-One Decky Loader plugin .zip (< 10 MB)
while strictly enforcing Legal Hygiene (zero keys/firmware/ROMs) and Native Linux invariants (zero .exe/.dll).

The archive is reproducible: entries are sorted, timestamps are fixed
(``SOURCE_DATE_EPOCH`` when set, otherwise 1980-01-01), permissions are
normalized and no host user or group data is stored. A ``SHA256SUMS`` manifest
of every packaged file is written inside the zip, and ``<zip>.sha256`` next to it.
The version comes from ``package.json`` only.
"""

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MAX_PLUGIN_ZIP_BYTES = 10 * 1024 * 1024  # Strict < 10 MB Decky plugin zip invariant

PLUGIN_DIR_NAME = "RecompDeck"
MANIFEST_NAME = "SHA256SUMS"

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

RUNNER_SOURCE_REL = "native_runner/deck-recomp-runner"
RUNNER_PACKAGED_REL = "bin/deck-recomp-runner"  # official Decky layout: binaries under bin/
DIST_JS_REL = "dist/index.js"

# Fixed timestamp used when SOURCE_DATE_EPOCH is not set (earliest zip date).
DEFAULT_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
FILE_MODE = 0o644
EXEC_MODE = 0o755

SKIP_AUDIT_DIRS = {"node_modules", ".git", "target", "__pycache__", "external_refs"}

# "name = <long hex>" lines, the shape of key dump text files.
_KEY_LINE_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*[0-9A-Fa-f]{32,}\s*$")
_KEY_LINE_THRESHOLD = 1


class PackageIntegrityError(ValueError):
    """Raised when the tree or a built package fails an integrity check."""


def audit_tree_hygiene(repo_root: Path) -> List[Path]:
    """Scan workspace for forbidden proprietary keys, title dumps, or Win32 PE files (by name)."""
    violations: List[Path] = []
    for p in repo_root.rglob("*"):
        if any(part in SKIP_AUDIT_DIRS for part in p.relative_to(repo_root).parts):
            continue
        if not p.is_file():
            continue
        if p.name.lower() in FORBIDDEN_FILENAMES or p.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(p)
    return violations


def classify_forbidden_content(data: bytes) -> Optional[str]:
    """
    Return a short reason when ``data`` looks like an executable module, a game
    container, a Windows PE image or a key dump; ``None`` when it is acceptable.
    Detection is by magic bytes (the formats the loaders in py_modules recognize)
    and by key-like text lines, independent of the file name.
    """
    head = data[:4]
    if head == b"NSO0":
        return "NSO executable module"
    if head == b"PFS0":
        return "PFS0 container"
    if head == b"HFS0":
        return "HFS0 container"
    if data[0x10:0x14] == b"NRO0":
        return "NRO executable module"
    if data[0x100:0x104] == b"HEAD":
        return "cartridge image container"
    if data[:2] == b"MZ" and len(data) >= 0x40:
        pe_off = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe_off:pe_off + 4] == b"PE\x00\x00":
            return "Windows PE image"
    if b"\x00" not in data[:8192]:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return None
        hits = sum(1 for line in text.splitlines() if _KEY_LINE_RE.match(line))
        if hits >= _KEY_LINE_THRESHOLD:
            return "key-like text (name = long hex)"
    return None


def read_package_version(repo_root: Path) -> str:
    """Return the single-source version from ``package.json``; fail when packaged metadata disagree."""
    try:
        pkg = json.loads((repo_root / "package.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError("Missing required plugin file: package.json") from None
    version = pkg.get("version")
    if not isinstance(version, str) or not version.strip():
        raise PackageIntegrityError("package.json has no version string")
    version = version.strip()
    plugin_json = repo_root / "plugin.json"
    if plugin_json.is_file():
        meta = json.loads(plugin_json.read_text(encoding="utf-8"))
        other = meta.get("version")
        if other is not None and other != version:
            raise PackageIntegrityError(
                f"Version mismatch: package.json has {version!r} but plugin.json has {other!r}"
            )
    return version


def zip_name_for_version(version: str) -> str:
    return f"{PLUGIN_DIR_NAME}-v{version}.zip"


def default_zip_path(repo_root: Path) -> Path:
    return repo_root / "build" / zip_name_for_version(read_package_version(repo_root))


def _is_placeholder_bundle(data: bytes) -> bool:
    """True when the bundle has no code: empty, whitespace or comments only."""
    text = data.decode("utf-8", errors="replace")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"(?m)^\s*//.*$", "", text)
    return not text.strip()


def _zip_date_time() -> Tuple[int, int, int, int, int, int]:
    raw = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if not raw:
        return DEFAULT_ZIP_DATE_TIME
    try:
        epoch = int(raw)
    except ValueError:
        raise PackageIntegrityError(f"SOURCE_DATE_EPOCH is not an integer: {raw!r}") from None
    tm = time.gmtime(max(epoch, 0))
    if tm.tm_year < 1980:
        return DEFAULT_ZIP_DATE_TIME
    if tm.tm_year > 2107:
        raise PackageIntegrityError("SOURCE_DATE_EPOCH is beyond the zip date range (2107)")
    # Zip stores seconds with 2-second resolution; round down for a stable value.
    return (tm.tm_year, tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec - tm.tm_sec % 2)


def collect_package_files(repo_root: Path, require_runner: bool = True) -> Dict[str, Path]:
    """
    Map packaged path (relative to the plugin folder) -> source file in the tree.
    Raises when a required file, the runner (unless allowed) or a real UI bundle is missing.
    """
    for req in REQUIRED_RELATIVE_PATHS:
        if not (repo_root / req).is_file():
            raise FileNotFoundError(f"Missing required plugin file: {req}")

    include_files: List[Path] = [repo_root / r for r in REQUIRED_RELATIVE_PATHS]
    include_files.extend(sorted((repo_root / "py_modules").glob("*.py")))
    if (repo_root / "src").is_dir():
        include_files.extend(sorted((repo_root / "src").glob("*.ts")))
        include_files.extend(sorted((repo_root / "src").glob("*.tsx")))
    runner_bin = repo_root / RUNNER_SOURCE_REL
    if runner_bin.is_file():
        include_files.append(runner_bin)
    elif require_runner:
        raise FileNotFoundError(
            "Missing native runner binary: native_runner/deck-recomp-runner — "
            "build it first with `make -C native_runner`, or pass "
            "require_runner=False / --allow-no-runner for a dev-only package"
        )
    dist_js = repo_root / DIST_JS_REL
    if not dist_js.is_file():
        raise FileNotFoundError(
            "Missing UI bundle: dist/index.js — build it first with `npm ci && npm run build`"
        )
    if _is_placeholder_bundle(dist_js.read_bytes()):
        raise PackageIntegrityError(
            "dist/index.js is an empty or comment-only placeholder — rebuild it with `npm run build`"
        )
    include_files.append(dist_js)

    files: Dict[str, Path] = {}
    for file_path in include_files:
        rel = file_path.relative_to(repo_root).as_posix()
        if rel == RUNNER_SOURCE_REL:
            rel = RUNNER_PACKAGED_REL
        files[rel] = file_path
    return files


def _mode_for(rel: str) -> int:
    return EXEC_MODE if rel.startswith("bin/") else FILE_MODE


def _zip_info(arcname: str, mode: int, date_time: Tuple[int, int, int, int, int, int]) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=date_time)
    info.create_system = 3  # Unix, so external_attr carries POSIX permission bits
    info.external_attr = (0o100000 | mode) << 16  # regular file; no uid/gid extra fields
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def render_manifest(entries: Dict[str, bytes]) -> bytes:
    """``sha256sum``-compatible manifest: ``<hex>  <path>`` lines, sorted by path."""
    lines = [f"{hashlib.sha256(data).hexdigest()}  {rel}\n" for rel, data in sorted(entries.items())]
    return "".join(lines).encode("utf-8")


def parse_manifest(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, sep, rel = line.partition("  ")
        if not sep or len(digest) != 64:
            raise PackageIntegrityError(f"Malformed {MANIFEST_NAME} line: {line!r}")
        out[rel] = digest.lower()
    return out


def build_decky_plugin_zip(
    repo_root: Path, out_zip: Optional[Path] = None, require_runner: bool = True
) -> Tuple[Path, str, int]:
    """
    Create a Decky Loader installable RecompDeck.zip (< 10 MB) with top-level `RecompDeck/` folder.
    Returns (zip_path, sha256_hex, size_bytes). ``out_zip`` defaults to
    ``build/RecompDeck-v<package.json version>.zip``.

    With ``require_runner=True`` (the default) a missing native runner binary is a
    hard error: a plugin zip without ``bin/deck-recomp-runner`` installs but cannot
    launch games. Pass ``require_runner=False`` only for dev-only packages that
    intentionally omit the runner (exposed on the CLI as ``--allow-no-runner``).
    """
    violations = audit_tree_hygiene(repo_root)
    if violations:
        names = ", ".join(str(v.relative_to(repo_root)) for v in violations)
        raise ValueError(f"Legal/Architecture hygiene violation — forbidden files present: {names}")

    version = read_package_version(repo_root)
    if out_zip is None:
        out_zip = repo_root / "build" / zip_name_for_version(version)

    files = collect_package_files(repo_root, require_runner=require_runner)
    contents: Dict[str, bytes] = {rel: path.read_bytes() for rel, path in files.items()}

    bad = []
    for rel, data in sorted(contents.items()):
        reason = classify_forbidden_content(data)
        if reason:
            bad.append(f"{rel} ({reason})")
    if bad:
        raise ValueError(
            "Legal/Architecture hygiene violation — forbidden content in packaged files: " + ", ".join(bad)
        )

    contents[MANIFEST_NAME] = render_manifest(contents)
    date_time = _zip_date_time()

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    sidecar = out_zip.with_name(out_zip.name + ".sha256")
    sidecar.unlink(missing_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in sorted(contents):
            info = _zip_info(f"{PLUGIN_DIR_NAME}/{rel}", _mode_for(rel), date_time)
            zf.writestr(info, contents[rel], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    size_bytes = out_zip.stat().st_size
    if size_bytes >= MAX_PLUGIN_ZIP_BYTES:
        out_zip.unlink(missing_ok=True)
        raise ValueError(
            f"Plugin zip {size_bytes} bytes exceeds 10 MB limit ({MAX_PLUGIN_ZIP_BYTES} bytes)"
        )

    sha256_hex = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    sidecar.write_bytes(f"{sha256_hex}  {out_zip.name}\n".encode("utf-8"))
    return out_zip, sha256_hex, size_bytes


def verify_plugin_zip(repo_root: Path, zip_path: Path) -> None:
    """
    Refuse a plugin zip that does not match the tree: wrong version, missing or
    inconsistent SHA256SUMS, a stale ``<zip>.sha256``, or packaged files whose
    hashes differ from what the tree would package now.
    """
    version = read_package_version(repo_root)
    if zip_path.name != zip_name_for_version(version):
        raise PackageIntegrityError(
            f"{zip_path.name} does not match package.json version {version} "
            f"(expected {zip_name_for_version(version)})"
        )
    if not zip_path.is_file():
        raise FileNotFoundError(f"Missing plugin archive: {zip_path}")

    prefix = f"{PLUGIN_DIR_NAME}/"
    with zipfile.ZipFile(zip_path) as zf:
        packaged: Dict[str, bytes] = {}
        for name in zf.namelist():
            if not name.startswith(prefix):
                raise PackageIntegrityError(f"Unexpected entry outside {prefix}: {name}")
            packaged[name[len(prefix):]] = zf.read(name)
    if MANIFEST_NAME not in packaged:
        raise PackageIntegrityError(f"{zip_path.name} has no {MANIFEST_NAME} manifest")
    manifest = parse_manifest(packaged.pop(MANIFEST_NAME).decode("utf-8"))

    if set(manifest) != set(packaged):
        raise PackageIntegrityError(f"{MANIFEST_NAME} does not list exactly the packaged files")
    for rel, data in packaged.items():
        if hashlib.sha256(data).hexdigest() != manifest[rel]:
            raise PackageIntegrityError(f"{MANIFEST_NAME} mismatch for packaged file {rel}")

    pkg_meta = json.loads(packaged.get("package.json", b"{}").decode("utf-8"))
    if pkg_meta.get("version") != version:
        raise PackageIntegrityError(
            f"Packaged package.json version {pkg_meta.get('version')!r} != tree version {version!r}"
        )

    sidecar = zip_path.with_name(zip_path.name + ".sha256")
    if sidecar.is_file():
        expected = sidecar.read_text(encoding="utf-8").split()[0].lower()
        if hashlib.sha256(zip_path.read_bytes()).hexdigest() != expected:
            raise PackageIntegrityError(f"{zip_path.name} does not match {sidecar.name}")

    tree_files = collect_package_files(repo_root, require_runner=RUNNER_PACKAGED_REL in manifest)
    if set(tree_files) != set(manifest):
        raise PackageIntegrityError(f"{zip_path.name} file list differs from the tree; rebuild it")
    for rel, path in tree_files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[rel]:
            raise PackageIntegrityError(f"{zip_path.name} is stale: {rel} changed in the tree; rebuild it")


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
    parser.add_argument(
        "--print-zip-path",
        action="store_true",
        help="Print the zip path derived from the package.json version and exit",
    )
    parser.add_argument(
        "--verify",
        metavar="ZIP",
        type=Path,
        help="Verify an existing zip against the tree (version, SHA256SUMS, file hashes) and exit",
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    try:
        if args.print_zip_path:
            print(default_zip_path(repo_root))
            return 0
        if args.verify is not None:
            verify_plugin_zip(repo_root, args.verify)
            print(f"Verified {args.verify}")
            return 0
        zip_path, digest, sz = build_decky_plugin_zip(
            repo_root, None, require_runner=not args.allow_no_runner
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.allow_no_runner and not (repo_root / RUNNER_SOURCE_REL).is_file():
        print("warning: packaged without bin/deck-recomp-runner (--allow-no-runner)", file=sys.stderr)
    print(f"Packaged {zip_path} ({sz} bytes < 10 MB, sha256={digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
