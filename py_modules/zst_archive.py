# SPDX-License-Identifier: MIT
import io
import shutil
import struct
import subprocess
import tarfile
from pathlib import Path

ZSTD_MAGIC = 0xFD2FB528
MAX_RAW_BLOCK = 128 * 1024  # 128 KiB RFC 8878 max block size


def zstd_compress_bytes(data: bytes) -> bytes:
    """
    Compress bytes to Zstandard (.zst). Uses native `zstd` binary when present on SteamOS,
    falling back to an RFC 8878-compliant Zstandard Raw_Block frame in minimal containers.
    """
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        res = subprocess.run([zstd_bin, "-q", "-c"], input=data, capture_output=True, check=True)
        return res.stdout

    # RFC 8878 Zstandard Frame: Magic (4B) + Descriptor 0xA0 (Single_Segment=1, FCS=4B) + FCS (4B)
    out = bytearray(struct.pack("<IBI", ZSTD_MAGIC, 0xA0, len(data)))
    if not data:
        # Single empty Last_Block=1, Block_Type=0 (Raw), Block_Size=0 -> 3-byte header 0x01 0x00 0x00
        out.extend(b"\x01\x00\x00")
        return bytes(out)

    offset = 0
    total = len(data)
    while offset < total:
        chunk = data[offset : offset + MAX_RAW_BLOCK]
        offset += len(chunk)
        last_flag = 1 if offset >= total else 0
        block_hdr = last_flag | (0 << 1) | (len(chunk) << 3)
        out.extend(block_hdr.to_bytes(3, "little"))
        out.extend(chunk)
    return bytes(out)


def zstd_decompress_bytes(frame: bytes) -> bytes:
    """Decompress a Zstandard (.zst) byte buffer via `zstd -d` or RFC 8878 Raw_Block parser."""
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        res = subprocess.run([zstd_bin, "-d", "-q", "-c"], input=frame, capture_output=True, check=True)
        return res.stdout

    if len(frame) < 9:
        raise ValueError("Invalid Zstandard frame: too short")
    magic, desc = struct.unpack_from("<IB", frame, 0)
    if magic != ZSTD_MAGIC:
        raise ValueError(f"Invalid Zstandard magic: {magic:#x}")

    pos = 5
    fcs_flag = (desc >> 6) & 0x3
    single_seg = (desc >> 5) & 0x1
    if not single_seg:
        pos += 1  # Window_Descriptor
    fcs_sizes = {0: 1 if single_seg else 0, 1: 2, 2: 4, 3: 8}
    pos += fcs_sizes[fcs_flag]

    out = bytearray()
    while pos + 3 <= len(frame):
        bh = int.from_bytes(frame[pos : pos + 3], "little")
        pos += 3
        last_block = bh & 1
        block_type = (bh >> 1) & 3
        block_size = bh >> 3
        if block_type == 0:  # Raw_Block
            out.extend(frame[pos : pos + block_size])
            pos += block_size
        elif block_type == 1:  # RLE_Block
            out.extend(frame[pos : pos + 1] * block_size)
            pos += 1
        else:
            raise RuntimeError("Compressed zstd block requires native `zstd` binary")
        if last_block:
            break
    return bytes(out)


def create_tar_zst(source_dir: Path, archive_path: Path, arcname: str) -> Path:
    """Package source_dir into a .tar.zst archive preserving POSIX permissions."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        if source_dir.exists():
            tf.add(source_dir, arcname=arcname)
    archive_path.write_bytes(zstd_compress_bytes(buf.getvalue()))
    return archive_path


def extract_tar_zst(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .tar.zst archive safely into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tar_bytes = zstd_decompress_bytes(archive_path.read_bytes())
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r") as tf:
        tf.extractall(dest_dir, filter="data")
