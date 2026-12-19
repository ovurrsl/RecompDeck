# SPDX-License-Identifier: MIT
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Optional, Tuple

from py_modules.zst_archive import create_tar_zst, extract_tar_zst


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def park_game_to_lan(game_dir: Path, lan_dest_dir: Path, title_id: str) -> Tuple[Path, Path]:
    """
    Package /RecompGames/<TitleID>/ (libgame.so + manifest.json + shaders/*.foz + cover/)
    into <TitleID>.tar.zst + <TitleID>.tar.zst.sha256 preserving Linux permissions even on
    NTFS/exFAT SMB shares, then free Deck SSD space.
    """
    lan_dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = lan_dest_dir / f"{title_id}.tar.zst"
    sha_path = lan_dest_dir / f"{title_id}.tar.zst.sha256"

    create_tar_zst(game_dir, archive_path, arcname=title_id)

    digest = sha256_file(archive_path)
    sha_path.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")

    # Free local Deck SSD space after verified archive creation
    shutil.rmtree(game_dir)
    return archive_path, sha_path


def verify_archive_checksum(archive_path: Path, sha_path: Path) -> None:
    """Raise ValueError unless archive_path matches the SHA-256 recorded in sha_path."""
    fields = sha_path.read_text(encoding="utf-8").strip().split()
    if not fields:
        raise ValueError(f"Empty SHA-256 file for {archive_path.name}")
    expected = fields[0].lower()
    actual = sha256_file(archive_path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {archive_path.name}: expected {expected}, got {actual}")


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.name.endswith(".tar.zst"):
        extract_tar_zst(archive_path, dest_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir, filter="data")


def restore_game_from_lan(archive_path: Path, sha_path: Path, games_root: Path) -> Path:
    """Verify SHA-256 and restore a parked .tar.zst (or legacy .tar.gz) game archive."""
    verify_archive_checksum(archive_path, sha_path)
    _extract_archive(archive_path, games_root)
    title_id = archive_path.name.split(".")[0]
    return games_root / title_id


def restore_game_into_place(
    archive_path: Path,
    sha_path: Path,
    target_dir: Path,
    required_file: Optional[str] = None,
) -> Path:
    """
    Restore a parked archive over target_dir without losing target_dir on failure.

    Order: verify the checksum, extract into a staging directory next to the
    target, check the extracted tree, then swap it into place. If any step
    fails, target_dir (including its parked marker) is left untouched and the
    error is raised.
    """
    verify_archive_checksum(archive_path, sha_path)

    parent = target_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target_dir.name}.restore-", dir=parent))
    backup: Optional[Path] = None
    try:
        _extract_archive(archive_path, staging)
        extracted = staging / target_dir.name
        if not extracted.is_dir():
            raise ValueError(f"{archive_path.name} does not contain {target_dir.name}/")
        if required_file is not None and not (extracted / required_file).is_file():
            raise ValueError(f"{archive_path.name} does not contain {target_dir.name}/{required_file}")

        if target_dir.exists():
            backup = parent / f"{staging.name}.previous"
            target_dir.rename(backup)
        try:
            extracted.rename(target_dir)
        except OSError:
            if backup is not None:
                backup.rename(target_dir)
                backup = None
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    return target_dir
