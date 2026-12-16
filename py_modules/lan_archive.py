# SPDX-License-Identifier: MIT
import asyncio
import hashlib
import shutil
import tarfile
from pathlib import Path
from typing import Tuple

from py_modules.zst_archive import create_tar_zst, extract_tar_zst

WEB_DROPZONE_PORT = 8484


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


def restore_game_from_lan(archive_path: Path, sha_path: Path, games_root: Path) -> Path:
    """Verify SHA-256 and restore a parked .tar.zst (or legacy .tar.gz) game archive."""
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(archive_path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {archive_path.name}: expected {expected}, got {actual}")

    games_root.mkdir(parents=True, exist_ok=True)
    if archive_path.name.endswith(".tar.zst"):
        extract_tar_zst(archive_path, games_root)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(games_root, filter="data")

    title_id = archive_path.name.split(".")[0]
    return games_root / title_id


async def start_web_dropzone_server(
    upload_dir: Path,
    host: str = "0.0.0.0",
    port: int = WEB_DROPZONE_PORT,
) -> asyncio.AbstractServer:
    """Temporary local web dropzone (http://steamdeck.local:8484) for .nsp/.xci uploads."""
    upload_dir.mkdir(parents=True, exist_ok=True)

    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = await reader.readline()
            if not request_line:
                return
            parts = request_line.decode("utf-8", "replace").strip().split(" ")
            method = parts[0] if parts else "GET"

            headers = {}
            while True:
                line = await reader.readline()
                if not line or line == b"\r\n":
                    break
                if b":" in line:
                    k, v = line.decode("utf-8", "replace").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if method == "POST":
                length = int(headers.get("content-length", "0"))
                body = await reader.readexactly(length) if length > 0 else b""
                filename = headers.get("x-filename", "upload.nsp").replace("/", "_")
                dest = upload_dir / filename
                dest.write_bytes(body)
                resp = b'{"status":"ok","saved":"' + filename.encode("utf-8") + b'"}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(resp)}\r\n\r\n".encode("ascii")
                    + resp
                )
            else:
                html = (
                    b"<html><body><h1>RecompDeck Dropzone</h1>"
                    b"<p>POST .nsp/.xci to /upload with X-Filename header.</p></body></html>"
                )
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                    + f"Content-Length: {len(html)}\r\n\r\n".encode("ascii")
                    + html
                )
            await writer.drain()
        finally:
            writer.close()

    return await asyncio.start_server(_handle_client, host, port)
