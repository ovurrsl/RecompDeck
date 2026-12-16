# SPDX-License-Identifier: MIT
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass(frozen=True)
class PatchEntry:
    offset: int
    data: bytes


def parse_pchtxt(pchtxt_path: Path) -> List[PatchEntry]:
    """
    Parse a Switch .pchtxt file into (offset, bytes) entries for runtime patching
    without recompiling libgame.so.
    """
    entries: List[PatchEntry] = []
    enabled = False
    for raw_line in pchtxt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("@enabled"):
            enabled = True
            continue
        if line.startswith("@disabled"):
            enabled = False
            continue
        if line.startswith("@") or not enabled:
            continue
        parts = line.split()
        if len(parts) >= 2:
            offset = int(parts[0], 16)
            data = bytes.fromhex(parts[1])
            entries.append(PatchEntry(offset=offset, data=data))
    return entries


def parse_ips(ips_path: Path) -> List[PatchEntry]:
    """
    Parse binary .ips ('PATCH'...'EOF', 24-bit offsets) and IPS32 ('IPS32'...'EEOF',
    32-bit offsets, including RLE hunks) runtime mods without recompiling libgame.so.
    """
    raw = ips_path.read_bytes()
    if raw.startswith(b"IPS32"):
        pos = 5
        off_len = 4
        eof_marker = b"EEOF"
    elif raw.startswith(b"PATCH"):
        pos = 5
        off_len = 3
        eof_marker = b"EOF"
    else:
        raise ValueError(f"Unsupported IPS header in {ips_path.name}")

    entries: List[PatchEntry] = []
    while pos + len(eof_marker) <= len(raw):
        if raw[pos : pos + len(eof_marker)] == eof_marker:
            break
        if pos + off_len + 2 > len(raw):
            break
        offset = int.from_bytes(raw[pos : pos + off_len], "big")
        pos += off_len
        size = int.from_bytes(raw[pos : pos + 2], "big")
        pos += 2
        if size == 0:
            # RLE hunk: 2-byte repeat count + 1-byte value
            if pos + 3 > len(raw):
                break
            rle_count = int.from_bytes(raw[pos : pos + 2], "big")
            rle_val = raw[pos + 2 : pos + 3]
            pos += 3
            entries.append(PatchEntry(offset=offset, data=rle_val * rle_count))
        else:
            data = raw[pos : pos + size]
            pos += size
            entries.append(PatchEntry(offset=offset, data=data))
    return entries


def apply_patches_to_buffer(buf: bytearray, entries: List[PatchEntry]) -> int:
    applied = 0
    for entry in entries:
        end = entry.offset + len(entry.data)
        if 0 <= entry.offset and end <= len(buf):
            buf[entry.offset : end] = entry.data
            applied += 1
    return applied


# Runner patch-script wire format: "RDPT" magic, u32 count, then per entry
# {u64 absolute guest addr, u32 len, payload}. The native runner applies it
# into the guest arena before the guest entry point runs (see main.c).
PATCH_SCRIPT_MAGIC = b"RDPT"


def build_patch_script_bytes(entries: List[PatchEntry], base_addr: int) -> bytes:
    """Serialize patch entries to absolute guest addresses (base + offset)."""
    out = bytearray(PATCH_SCRIPT_MAGIC)
    out += struct.pack("<I", len(entries))
    for entry in entries:
        out += struct.pack("<QI", base_addr + entry.offset, len(entry.data))
        out += entry.data
    return bytes(out)


def collect_title_patch_script(mods_dir: Path, base_addr: int) -> Tuple[bytes, int]:
    """
    Discover *.pchtxt/*.ips mods in <title>/mods/ (Switch mod layout), parse
    them, and build one runner patch script. Malformed mod files are skipped
    so a single bad mod can never block launching a working title.
    Returns (script_bytes, mod_files_applied); script is b"" when no mods.
    """
    if not mods_dir.is_dir():
        return b"", 0
    entries: List[PatchEntry] = []
    applied_files = 0
    for path in sorted(mods_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pchtxt":
                entries.extend(parse_pchtxt(path))
            elif suffix == ".ips":
                entries.extend(parse_ips(path))
            else:
                continue
        except Exception:
            continue
        applied_files += 1
    if applied_files == 0:
        return b"", 0
    return build_patch_script_bytes(entries, base_addr), applied_files
