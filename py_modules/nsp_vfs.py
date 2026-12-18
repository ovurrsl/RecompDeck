# SPDX-License-Identifier: MIT
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PFS0_MAGIC = b"PFS0"
HFS0_MAGIC = b"HFS0"
XCI_HEAD_MAGIC = b"HEAD"
NSO0_MAGIC = b"NSO0"

EXEFS_CODE_NAMES = ("rtld", "main", "subsdk0", "subsdk1", "subsdk2", "sdk")


@dataclass(frozen=True)
class VfsFileSlice:
    container_path: Path
    name: str
    offset: int
    size: int

    def read_bytes(self, max_bytes: Optional[int] = None) -> bytes:
        to_read = self.size if max_bytes is None else min(self.size, max_bytes)
        with self.container_path.open("rb") as f:
            f.seek(self.offset)
            return f.read(to_read)


@dataclass(frozen=True)
class NsoHeaderInfo:
    build_id_hex: str
    text_file_offset: int
    text_mem_offset: int
    text_size: int
    text_compressed_size: int
    rodata_mem_offset: int
    rodata_size: int
    data_mem_offset: int
    data_size: int
    bss_size: int
    is_text_compressed: bool
    rodata_file_offset: int = 0
    rodata_compressed_size: int = 0
    data_file_offset: int = 0
    is_rodata_compressed: bool = False
    is_data_compressed: bool = False


def parse_prod_keys(keys_path: Path) -> Dict[str, bytes]:
    """
    Parse user-provided prod.keys ('key_name = hex_bytes') at runtime.
    RecompDeck ships ZERO hardcoded proprietary keys.
    """
    if not keys_path.is_file():
        return {}
    keys: Dict[str, bytes] = {}
    for raw_line in keys_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.split("#", 1)[0].split(";", 1)[0].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key_name = k.strip().lower()
        hex_str = v.strip()
        if key_name and len(hex_str) % 2 == 0:
            try:
                keys[key_name] = bytes.fromhex(hex_str)
            except ValueError:
                continue
    return keys


_NATIVE_LZ4 = False


def _get_native_lz4():
    """Return ctypes handle to liblz4 LZ4_decompress_safe if present on host."""
    global _NATIVE_LZ4
    if _NATIVE_LZ4 is not False:
        return _NATIVE_LZ4
    import ctypes
    for soname in ("liblz4.so.1", "liblz4.so"):
        try:
            lib = ctypes.CDLL(soname)
            fn = lib.LZ4_decompress_safe
            fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            fn.restype = ctypes.c_int
            _NATIVE_LZ4 = fn
            return fn
        except OSError:
            continue
    _NATIVE_LZ4 = None
    return None


def lz4_decompress_block(src: bytes, uncompressed_size: int) -> bytes:
    """
    Raw LZ4 block decompressor for guest NSO0 (.text/.rodata/.data) segments.
    Uses native liblz4 when available and falls back to the pure-Python loop.
    """
    if uncompressed_size > 0 and src:
        native_fn = _get_native_lz4()
        if native_fn is not None:
            import ctypes
            dst = ctypes.create_string_buffer(uncompressed_size)
            if native_fn(src, dst, len(src), uncompressed_size) == uncompressed_size:
                return dst.raw

    out = bytearray()
    pos = 0
    src_len = len(src)
    while pos < src_len and len(out) < uncompressed_size:
        token = src[pos]
        pos += 1

        lit_len = token >> 4
        if lit_len == 15:
            while pos < src_len:
                extra = src[pos]
                pos += 1
                lit_len += extra
                if extra != 255:
                    break

        out.extend(src[pos : pos + lit_len])
        pos += lit_len
        if pos >= src_len or len(out) >= uncompressed_size:
            break

        if pos + 2 > src_len:
            raise ValueError("Truncated LZ4 match offset in NSO0 segment")
        offset = src[pos] | (src[pos + 1] << 8)
        pos += 2
        if offset == 0 or offset > len(out):
            raise ValueError(f"Invalid LZ4 backward offset {offset} (output len {len(out)})")

        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while pos < src_len:
                extra = src[pos]
                pos += 1
                match_len += extra
                if extra != 255:
                    break

        match_start = len(out) - offset
        for i in range(match_len):
            out.append(out[match_start + i])

    if len(out) != uncompressed_size:
        raise ValueError(f"NSO0 LZ4 size mismatch: expected {uncompressed_size}, got {len(out)}")
    return bytes(out)


def parse_pfs0_index(nsp_path: Path, base_offset: int = 0) -> List[VfsFileSlice]:
    """
    Zero-unpacking PFS0 (.nsp) parser: reads only the header & string table in place
    without extracting payloads to temporary disk storage.
    """
    with nsp_path.open("rb") as f:
        f.seek(base_offset)
        hdr = f.read(16)
        if len(hdr) < 16 or hdr[:4] != PFS0_MAGIC:
            raise ValueError(f"{nsp_path.name} is not a valid PFS0 archive")
        num_files, str_table_size, _reserved = struct.unpack_from("<III", hdr, 4)
        entry_table = f.read(num_files * 24)
        str_table = f.read(str_table_size)

    data_base = base_offset + 16 + (num_files * 24) + str_table_size
    slices: List[VfsFileSlice] = []
    for i in range(num_files):
        data_off, data_sz, str_off, _pad = struct.unpack_from("<QQII", entry_table, i * 24)
        end_nul = str_table.find(b"\x00", str_off)
        raw_name = str_table[str_off:end_nul] if end_nul != -1 else str_table[str_off:]
        name = raw_name.decode("utf-8", "replace")
        slices.append(
            VfsFileSlice(
                container_path=nsp_path,
                name=name,
                offset=data_base + data_off,
                size=data_sz,
            )
        )
    return slices


def parse_xci_or_nsp_index(container_path: Path) -> List[VfsFileSlice]:
    """Detect PFS0 (.nsp) or XCI (HEAD -> HFS0) container without unpacking."""
    with container_path.open("rb") as f:
        head0 = f.read(16)
        if head0[:4] == PFS0_MAGIC:
            return parse_pfs0_index(container_path, 0)
        f.seek(0x100)
        xci_hdr = f.read(0x40)
        if len(xci_hdr) >= 0x40 and xci_hdr[:4] == XCI_HEAD_MAGIC:
            hfs0_offset, _hfs0_hdr_size = struct.unpack_from("<QQ", xci_hdr, 0x30)
            f.seek(hfs0_offset)
            hfs_hdr = f.read(16)
            if hfs_hdr[:4] == HFS0_MAGIC:
                num_files, str_sz, _ = struct.unpack_from("<III", hfs_hdr, 4)
                entries = f.read(num_files * 64)
                str_tbl = f.read(str_sz)
                data_base = hfs0_offset + 16 + num_files * 64 + str_sz
                out: List[VfsFileSlice] = []
                for i in range(num_files):
                    d_off, d_sz, s_off = struct.unpack_from("<QQI", entries, i * 64)
                    nul = str_tbl.find(b"\x00", s_off)
                    nm = (str_tbl[s_off:nul] if nul != -1 else str_tbl[s_off:]).decode("utf-8", "replace")
                    out.append(VfsFileSlice(container_path, nm, data_base + d_off, d_sz))
                return out
    raise ValueError(f"Unsupported ARM64 package container format: {container_path.name}")


def parse_nso0_header(nso_bytes: bytes) -> NsoHeaderInfo:
    """Parse ExeFS NSO0 binary header including 32-byte BuildId and compressed text size."""
    if len(nso_bytes) < 0x64 or nso_bytes[:4] != NSO0_MAGIC:
        raise ValueError("Invalid NSO0 header magic")
    flags = struct.unpack_from("<I", nso_bytes, 0x0C)[0]
    t_foff, t_moff, t_sz = struct.unpack_from("<III", nso_bytes, 0x10)
    r_foff, r_moff, r_sz = struct.unpack_from("<III", nso_bytes, 0x20)
    d_foff, d_moff, d_sz = struct.unpack_from("<III", nso_bytes, 0x30)
    bss_sz = struct.unpack_from("<I", nso_bytes, 0x3C)[0]
    build_id = nso_bytes[0x40:0x60].rstrip(b"\x00").hex().upper()
    t_comp_sz = struct.unpack_from("<I", nso_bytes, 0x60)[0]
    r_comp_sz = struct.unpack_from("<I", nso_bytes, 0x64)[0] if len(nso_bytes) >= 0x68 else 0
    return NsoHeaderInfo(
        build_id_hex=build_id,
        text_file_offset=t_foff,
        text_mem_offset=t_moff,
        text_size=t_sz,
        text_compressed_size=t_comp_sz if (flags & 1) else t_sz,
        rodata_mem_offset=r_moff,
        rodata_size=r_sz,
        data_mem_offset=d_moff,
        data_size=d_sz,
        bss_size=bss_sz,
        is_text_compressed=bool(flags & 1),
        rodata_file_offset=r_foff,
        rodata_compressed_size=r_comp_sz if (flags & 2) else r_sz,
        data_file_offset=d_foff,
        is_rodata_compressed=bool(flags & 2),
        is_data_compressed=bool(flags & 4),
    )


def extract_nso_text(nso_slice: VfsFileSlice) -> tuple[NsoHeaderInfo, bytes]:
    """Extract .text from NSO0, transparently decompressing LZ4-compressed NSO0 segments."""
    raw = nso_slice.read_bytes()
    info = parse_nso0_header(raw)
    if info.is_text_compressed:
        comp_end = info.text_file_offset + info.text_compressed_size
        decompressed = lz4_decompress_block(raw[info.text_file_offset : comp_end], info.text_size)
        return info, decompressed
    end = info.text_file_offset + info.text_size
    return info, raw[info.text_file_offset : end]


# Backwards-compatible alias
extract_uncompressed_nso_text = extract_nso_text


def extract_nso_rodata(nso_slice: VfsFileSlice) -> tuple[NsoHeaderInfo, bytes]:
    """Extract .rodata from NSO0 (home of .eh_frame), decompressing if needed."""
    raw = nso_slice.read_bytes()
    info = parse_nso0_header(raw)
    if info.rodata_size == 0:
        return info, b""
    if info.is_rodata_compressed:
        comp_end = info.rodata_file_offset + info.rodata_compressed_size
        decompressed = lz4_decompress_block(raw[info.rodata_file_offset : comp_end], info.rodata_size)
        return info, decompressed
    end = info.rodata_file_offset + info.rodata_size
    return info, raw[info.rodata_file_offset : end]


def extract_nso_data(nso_slice: VfsFileSlice) -> tuple[NsoHeaderInfo, bytes]:
    """Extract .data from NSO0, decompressing if needed.

    The NSO header carries no compressed size for .data; .data is the last
    segment in the file, so a compressed .data runs to EOF.
    """
    raw = nso_slice.read_bytes()
    info = parse_nso0_header(raw)
    if info.data_size == 0:
        return info, b""
    if info.is_data_compressed:
        decompressed = lz4_decompress_block(raw[info.data_file_offset :], info.data_size)
        return info, decompressed
    end = info.data_file_offset + info.data_size
    return info, raw[info.data_file_offset : end]


class VirtualRomFsOverlay:
    """
    Zero-unpacking layered Virtual Filesystem mounting Base + Update + DLC data slices.
    - Update RomFS overrides Base RomFS entries transparently.
    - DLCs mount as additive NCM data archives with ZERO code compilation.
    """

    def __init__(self) -> None:
        self._merged_files: Dict[str, VfsFileSlice] = {}
        self._dlc_mounts: Dict[str, List[VfsFileSlice]] = {}

    def mount_base_or_update(self, container_path: Path) -> None:
        for sl in parse_xci_or_nsp_index(container_path):
            if sl.name not in EXEFS_CODE_NAMES:
                self._merged_files[sl.name] = sl

    def mount_extracted_romfs(self, romfs_dir: Path, mount_id: Optional[str] = None) -> int:
        """
        Register an already-extracted RomFS directory tree (loose files).
        File names are registered as POSIX paths relative to romfs_dir.
        With mount_id the files land in a DLC mount instead of the merged view.
        Returns the number of files registered.
        """
        if not romfs_dir.is_dir():
            return 0
        registered: List[VfsFileSlice] = []
        for path in sorted(romfs_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(romfs_dir).as_posix()
                registered.append(VfsFileSlice(path, rel, 0, path.stat().st_size))
        if mount_id is not None:
            self._dlc_mounts[mount_id] = registered
        else:
            for sl in registered:
                self._merged_files[sl.name] = sl
        return len(registered)

    def mount_dlc(self, dlc_id: str, container_path: Path) -> None:
        dlc_slices = [
            sl for sl in parse_xci_or_nsp_index(container_path) if sl.name not in EXEFS_CODE_NAMES
        ]
        self._dlc_mounts[dlc_id] = dlc_slices

    def resolve(self, virtual_path: str) -> Optional[VfsFileSlice]:
        return self._merged_files.get(virtual_path)

    def list_dlc_ids(self) -> Sequence[str]:
        return tuple(self._dlc_mounts.keys())
