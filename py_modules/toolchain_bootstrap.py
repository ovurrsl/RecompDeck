# SPDX-License-Identifier: MIT
import hashlib
import shutil
import tarfile
from pathlib import Path
from typing import Optional

from py_modules.zst_archive import extract_tar_zst


def sha256_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_binary_sha256(path: Path, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    return sha256_digest(path).lower() == expected_sha256.strip().lower()


def install_or_upgrade_runner_binary(
    staged_runner: Path,
    bin_dir: Path,
    expected_sha256: Optional[str] = None,
) -> Path:
    """
    Install or upgrade deck-recomp-runner inside /home/deck/homebrew/data/RecompDeck/bin/
    while retaining deck-recomp-runner.prev for instant 1-click engine rollback.
    """
    if expected_sha256 and not verify_binary_sha256(staged_runner, expected_sha256):
        raise ValueError("SHA-256 verification failed for staged deck-recomp-runner")

    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / "deck-recomp-runner"
    prev = bin_dir / "deck-recomp-runner.prev"
    tmp_target = bin_dir / "deck-recomp-runner.new"

    shutil.copy2(staged_runner, tmp_target)
    tmp_target.chmod(0o755)

    if target.is_file():
        shutil.copy2(target, prev)
        prev.chmod(0o755)

    tmp_target.replace(target)
    return target


def bootstrap_portable_zig(
    archive_path: Path,
    bin_dir: Path,
    expected_sha256: Optional[str] = None,
) -> Path:
    """
    Extract and verify portable zig toolchain into /home/deck/homebrew/data/RecompDeck/bin/
    on first launch so the initial Decky plugin zip stays < 10 MB.
    """
    if expected_sha256 and not verify_binary_sha256(archive_path, expected_sha256):
        raise ValueError("SHA-256 verification failed for portable zig archive")

    bin_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.name.endswith(".tar.zst"):
        extract_tar_zst(archive_path, bin_dir)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(bin_dir, filter="data")

    for candidate in bin_dir.rglob("zig"):
        if candidate.is_file():
            candidate.chmod(0o755)
            direct_zig = bin_dir / "zig"
            if candidate != direct_zig and not direct_zig.exists():
                direct_zig.symlink_to(candidate.relative_to(bin_dir))
            return direct_zig

    raise FileNotFoundError("Portable zig binary not found inside extracted toolchain archive")
