# SPDX-License-Identifier: MIT
"""Multi-module title preparation.

Turns an extracted title directory into everything the runner needs besides
the recompiled library itself:

    <title>/exefs/main.npdm         program metadata (source of the title id)
    <title>/exefs/rtld              optional runtime loader (discovered, not loaded)
    <title>/exefs/main              main program module (required)
    <title>/exefs/subsdk0..subsdk9  optional SDK sub-modules
    <title>/exefs/sdk               optional SDK module
    <title>/romfs/                  optional read-only data

Outputs (all below ``<title>/prep/`` except the launch file):

    prep/segments/<module>/rodata.bin, data.bin   segment images
    prep/patches.bin                              RDPA relocation patches
    prep/staging/<module>/main                    per-module build inputs
    recompdeck.launch                             launch file (docs/LAUNCH_FILE.md)

Module load order
-----------------
The platform loader maps the code modules in this order::

    rtld, main, subsdk0, subsdk1, ..., subsdk9, sdk

(the same order as ``nsp_vfs.EXEFS_CODE_NAMES``).  ``rtld`` is the runtime
loader; its work (relocation and symbol binding) is done ahead of time here by
the relocation patch file, so it is discovered and reported but never loaded.
Symbol resolution walks the loaded modules in load order: the first strong
definition wins, then the first weak one.  Note that the developer scripts
resolved in ``main, sdk, subsdk0`` order; the two orders only differ when
``sdk`` and a ``subsdkN`` export the same strong symbol.

Initialisers run dependencies first, which is the reverse of the load order
(``sdk, subsdk9..subsdk0, main``).  For the classic three-module layout this
is ``sdk -> subsdk0 -> main``, the order the developer scripts used.

Guest base addresses keep the developer-script layout and extend it: ``main``
at 0x7100000000, ``sdk`` at 0x7200000000 and ``subsdkN`` at
0x7300000000 + N * 0x100000000, so every module owns a 4 GiB slot.
"""
from __future__ import annotations

import os
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from py_modules.compiler_pipeline import ModuleBuildSpec, TitlePackage
from py_modules.launch_file import (
    ENTRY_CALL,
    ENTRY_INIT_ARRAYS,
    LAUNCH_FILE_NAME,
    LaunchEntry,
    LaunchFixup,
    LaunchInitArray,
    LaunchModule,
    LaunchSegment,
    LaunchSpec,
    write_launch_file,
)
from py_modules.nso_rtld import (
    R_AARCH64_ABS64,
    R_AARCH64_GLOB_DAT,
    R_AARCH64_JUMP_SLOT,
    Mod0ElfRelocInfo,
    build_exact_rdpa_patches,
    parse_mod0_elf_info,
)
from py_modules.nsp_vfs import (
    NSO0_MAGIC,
    VfsFileSlice,
    extract_nso_data,
    extract_nso_rodata,
    extract_nso_text,
)

MAIN_BASE = 0x7100000000
SDK_BASE = 0x7200000000
SUBSDK0_BASE = 0x7300000000
MODULE_SLOT_SIZE = 0x100000000
PAGE_SIZE = 0x1000

RTLD_NAME = "rtld"
SUBSDK_NAMES: Tuple[str, ...] = tuple(f"subsdk{i}" for i in range(10))
# Platform load order of the code modules (rtld is never loaded here).
PLATFORM_LOAD_ORDER: Tuple[str, ...] = (RTLD_NAME, "main") + SUBSDK_NAMES + ("sdk",)
LOADED_MODULE_NAMES: Tuple[str, ...] = PLATFORM_LOAD_ORDER[1:]
NPDM_NAME = "main.npdm"

PREP_DIR_NAME = "prep"
DEFAULT_LIBRARY = f"{PREP_DIR_NAME}/libgame_multi.so"

# Pre-entry fixups keyed by module build id (64 uppercase hex digits):
# a sequence of (module offset, replacement bytes).  Intentionally empty.
PRE_ENTRY_FIXUPS: Dict[str, Tuple[Tuple[int, bytes], ...]] = {}


class TitlePrepError(ValueError):
    """Raised when a title directory cannot be prepared."""


# ---------------------------------------------------------------------------
# Program metadata (exefs/main.npdm)
# ---------------------------------------------------------------------------

_META_HEADER_SIZE = 0x80
_ACI0_HEADER_SIZE = 0x40
_ACID_HEADER_SIZE = 0x240


@dataclass(frozen=True)
class ProgramMetadata:
    program_id: int
    name: str

    @property
    def title_id_hex(self) -> str:
        return format_title_id(self.program_id)


def format_title_id(program_id: int) -> str:
    return f"{program_id:016X}"


def _region(blob_len: int, offset: int, size: int, what: str) -> None:
    if offset < 0 or size < 0 or offset > blob_len or size > blob_len - offset:
        raise TitlePrepError(f"program metadata: {what} (offset 0x{offset:X}, size 0x{size:X}) exceeds the file")


def parse_program_metadata(blob: bytes) -> ProgramMetadata:
    """Parse the META header and return the program id of its ACI0 section.

    Every offset and size is validated against the file; the ACI0 inner
    sections must stay inside ACI0, and when an ACID section is present the
    program id must lie inside its allowed range.
    """
    n = len(blob)
    if n < _META_HEADER_SIZE or blob[0:4] != b"META":
        raise TitlePrepError("program metadata: missing META header")
    raw_name = blob[0x20:0x30].split(b"\x00", 1)[0]
    name = raw_name.decode("ascii", "replace")
    aci_off, aci_size, acid_off, acid_size = struct.unpack_from("<4I", blob, 0x70)

    if aci_size < _ACI0_HEADER_SIZE:
        raise TitlePrepError("program metadata: ACI0 section too small")
    if aci_off < _META_HEADER_SIZE:
        raise TitlePrepError("program metadata: ACI0 section overlaps the META header")
    _region(n, aci_off, aci_size, "ACI0 section")
    if blob[aci_off : aci_off + 4] != b"ACI0":
        raise TitlePrepError("program metadata: bad ACI0 magic")
    (program_id,) = struct.unpack_from("<Q", blob, aci_off + 0x10)
    for label, rel in (("file access", 0x20), ("service access", 0x28), ("kernel capability", 0x30)):
        sub_off, sub_size = struct.unpack_from("<II", blob, aci_off + rel)
        if sub_size:
            _region(aci_size, sub_off, sub_size, f"ACI0 {label} section")

    if acid_size:
        if acid_size < _ACID_HEADER_SIZE:
            raise TitlePrepError("program metadata: ACID section too small")
        if acid_off < _META_HEADER_SIZE:
            raise TitlePrepError("program metadata: ACID section overlaps the META header")
        _region(n, acid_off, acid_size, "ACID section")
        if blob[acid_off + 0x200 : acid_off + 0x204] != b"ACID":
            raise TitlePrepError("program metadata: bad ACID magic")
        id_min, id_max = struct.unpack_from("<QQ", blob, acid_off + 0x210)
        if id_min > id_max or not (id_min <= program_id <= id_max):
            raise TitlePrepError("program metadata: program id outside the ACID range")
    elif acid_off:
        raise TitlePrepError("program metadata: ACID offset without size")

    if program_id == 0:
        raise TitlePrepError("program metadata: program id is zero")
    return ProgramMetadata(program_id=program_id, name=name)


def read_program_metadata(path: Path, max_bytes: int = 1 << 20) -> ProgramMetadata:
    size = path.stat().st_size
    if size > max_bytes:
        raise TitlePrepError(f"program metadata larger than {max_bytes} bytes")
    return parse_program_metadata(path.read_bytes())


# ---------------------------------------------------------------------------
# Module discovery and layout
# ---------------------------------------------------------------------------


def module_base(name: str) -> int:
    if name == "main":
        return MAIN_BASE
    if name == "sdk":
        return SDK_BASE
    if name in SUBSDK_NAMES:
        return SUBSDK0_BASE + int(name[len("subsdk") :]) * MODULE_SLOT_SIZE
    raise TitlePrepError(f"module {name!r} has no guest base")


def load_order(names: Sequence[str]) -> List[str]:
    """Sort loaded module names into platform load order."""
    rank = {n: i for i, n in enumerate(PLATFORM_LOAD_ORDER)}
    return sorted(names, key=lambda n: rank[n])


def init_order(names: Sequence[str]) -> List[str]:
    """Initialiser order: reverse load order (dependencies first)."""
    return list(reversed(load_order(names)))


@dataclass(frozen=True)
class DiscoveredModule:
    name: str
    path: Path
    loaded: bool


def resolve_exefs_and_romfs(title_dir: Path) -> Tuple[Path, Optional[Path]]:
    exefs = title_dir / "exefs"
    if not (exefs / "main").is_file():
        raise TitlePrepError(f"'{title_dir}' does not contain exefs/main")
    romfs = title_dir / "romfs"
    return exefs, (romfs if romfs.is_dir() else None)


def discover_modules(exefs_dir: Path) -> Tuple[List[DiscoveredModule], List[str]]:
    """Return the code modules of ``exefs_dir`` in platform load order.

    Unknown entries are reported as warnings and ignored.
    """
    found: List[DiscoveredModule] = []
    warnings: List[str] = []
    for name in PLATFORM_LOAD_ORDER:
        path = exefs_dir / name
        if path.is_file():
            found.append(DiscoveredModule(name=name, path=path, loaded=(name != RTLD_NAME)))
    known = set(PLATFORM_LOAD_ORDER) | {NPDM_NAME}
    for entry in sorted(exefs_dir.iterdir(), key=lambda p: p.name):
        if entry.name not in known:
            warnings.append(f"ignored unknown exefs entry '{entry.name}'")
    if not any(m.name == "main" for m in found):
        raise TitlePrepError(f"required module missing: {exefs_dir / 'main'}")
    return found, warnings


# ---------------------------------------------------------------------------
# Logic carried over from the developer launch scripts
# ---------------------------------------------------------------------------


def _write_if_changed(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    path.write_bytes(data)


def _stage_module_dir(stage_root: Path, mod_name: str, src_nso: Path) -> Path:
    """Expose ``src_nso`` as ``<stage_root>/<mod_name>/main`` for the build step."""
    stage_dir = stage_root / mod_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    dst = stage_dir / "main"
    src_stat = src_nso.stat()
    if dst.is_symlink():
        try:
            if Path(os.readlink(dst)) == src_nso:
                return stage_dir
        except OSError:
            pass
        dst.unlink()
    elif dst.exists():
        dst_stat = dst.stat()
        if dst_stat.st_size == src_stat.st_size and int(dst_stat.st_mtime) == int(src_stat.st_mtime):
            return stage_dir
        dst.unlink()
    try:
        os.symlink(src_nso, dst)
    except OSError:
        try:
            os.link(src_nso, dst)
        except OSError:
            shutil.copy2(src_nso, dst)
    return stage_dir


_STARTUP_PREFIX = (
    "_init_libc0",
    "nnosInitialize",
    "_init_libc1",
    "nninitInitializeSdkModule",
    "nninitStartup",
    "_init_libc2",
)
_STARTUP_MAIN = "nnMain"
_START_SYMS = frozenset((*_STARTUP_PREFIX, _STARTUP_MAIN))


def collect_extra_starts(mod_info: Mod0ElfRelocInfo, data_bytes: bytes, text_size: int, data_mem_offset: int, base: int) -> List[int]:
    """Function starts the lifter must seed: DT_INIT, function symbols and
    text pointers stored in relocated data slots."""
    starts = set()
    if mod_info.init_pc and 0 < mod_info.init_pc < text_size:
        starts.add(base + mod_info.init_pc)
    for sym in mod_info.syms:
        if sym.shndx != 0 and 0 < sym.value < text_size and (sym.value % 4) == 0:
            sym_type = sym.info & 0x0F
            if sym_type == 2 or (sym_type == 0 and sym.name in _START_SYMS):
                starts.add(base + sym.value)
    for r_off, r_type, _sym_idx, _addend in mod_info.rela_entries:
        if r_type in (R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
            rel = r_off - data_mem_offset
            if 0 <= rel and rel + 8 <= len(data_bytes):
                (val,) = struct.unpack_from("<Q", data_bytes, rel)
                if 0 < val < text_size and (val % 4) == 0:
                    starts.add(base + val)
    return sorted(starts)


def collect_exported_symbols(ordered: Sequence[Tuple[str, int, Mod0ElfRelocInfo]]) -> Dict[str, int]:
    """Exported symbol VAs across modules in load order (strong > weak > local)."""
    strong: Dict[str, int] = {}
    weak: Dict[str, int] = {}
    local: Dict[str, int] = {}
    for _name, base_va, mod0 in ordered:
        for sym in mod0.syms:
            if not sym.name or sym.shndx == 0:
                continue
            va = sym.value if sym.shndx == 0xFFF1 else (base_va + sym.value)
            bind = sym.info >> 4
            if bind == 1:
                strong.setdefault(sym.name, va)
            elif bind == 2:
                weak.setdefault(sym.name, va)
            elif bind == 0 and sym.value != 0:
                local.setdefault(sym.name, va)
    exported = dict(strong)
    for name, va in weak.items():
        exported.setdefault(name, va)
    for name, va in local.items():
        exported.setdefault(name, va)
    return exported


@dataclass(frozen=True)
class InitArray:
    module: str
    address: int
    count: int


def collect_init_arrays(init_ordered: Sequence[Tuple[str, int, Mod0ElfRelocInfo]]) -> List[InitArray]:
    """DT_INIT_ARRAY descriptors, only for modules without DT_INIT."""
    out: List[InitArray] = []
    for name, base_va, mod0 in init_ordered:
        if mod0.init_pc:
            continue
        arr_off, arr_sz = mod0.init_array
        if arr_off > 0 and arr_sz >= 8:
            out.append(InitArray(module=name, address=base_va + arr_off, count=arr_sz // 8))
    return out


def build_entry_sequence(
    init_ordered: Sequence[Tuple[str, int, Mod0ElfRelocInfo]],
    exported_syms: Mapping[str, int],
    init_arrays: Sequence[InitArray],
) -> List[str]:
    """Startup sequence in the runner's token form.

    With the SDK startup symbols present: the startup prefix, every DT_INIT
    in init order, the init arrays, then the program entry.  Otherwise the
    legacy form: DT_INIT offsets relative to the main base.
    """
    if "nnosInitialize" in exported_syms and _STARTUP_MAIN in exported_syms:
        seq: List[str] = []
        for sym_name in _STARTUP_PREFIX:
            va = exported_syms.get(sym_name)
            if va:
                seq.append(f"va:0x{va:X}")
        for _name, base_va, mod0 in init_ordered:
            if mod0.init_pc:
                seq.append(f"va:0x{base_va + mod0.init_pc:X}")
        if init_arrays:
            seq.append("init_arrays")
        seq.append(f"va:0x{exported_syms[_STARTUP_MAIN]:X}")
        return seq

    seq = []
    for _name, base_va, mod0 in init_ordered:
        if mod0.init_pc:
            seq.append(f"0x{(base_va - MAIN_BASE) + mod0.init_pc:X}")
    return seq


def entry_tokens_to_launch_entries(tokens: Sequence[str]) -> List[LaunchEntry]:
    out: List[LaunchEntry] = []
    for tok in tokens:
        if tok == "init_arrays":
            out.append(LaunchEntry(ENTRY_INIT_ARRAYS))
        elif tok.startswith("va:"):
            out.append(LaunchEntry(ENTRY_CALL, int(tok[3:], 16)))
        else:
            out.append(LaunchEntry(ENTRY_CALL, MAIN_BASE + int(tok, 16)))
    return out


def find_unresolved_strong(
    ordered: Sequence[Tuple[str, int, Mod0ElfRelocInfo]],
) -> List[Tuple[str, str]]:
    """(module, symbol) pairs for strong imports no loaded module defines.

    Mirrors the resolution rule of ``nso_rtld.build_exact_rdpa_patches``,
    which only counts them.
    """
    defined = set()
    for _name, _base, mod0 in ordered:
        for sym in mod0.syms:
            if sym.name and sym.shndx != 0 and (sym.info >> 4) in (1, 2):
                defined.add(sym.name)
    out: List[Tuple[str, str]] = []
    seen = set()
    for name, _base, mod0 in ordered:
        for _r_off, r_type, sym_idx, _addend in mod0.rela_entries:
            if r_type not in (R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
                continue
            if sym_idx == 0 or sym_idx >= len(mod0.syms):
                continue
            sym = mod0.syms[sym_idx]
            bind = sym.info >> 4
            if bind in (0, 2) or sym.shndx != 0 or sym.name in defined:
                continue
            key = (name, sym.name)
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModuleReport:
    name: str
    source: str  # path relative to the title directory
    loaded: bool
    base: int = 0
    image_size: int = 0
    build_id: str = ""
    text_size: int = 0
    rodata_size: int = 0
    data_size: int = 0
    bss_size: int = 0
    init_pc: int = 0
    extra_starts: int = 0


@dataclass(frozen=True)
class SegmentReport:
    module: str
    kind: str  # "rodata" or "data"
    path: str  # relative to the title directory
    address: int
    size: int
    perm: str


@dataclass
class TitlePrepReport:
    title_dir: Path
    title_id: str
    program_name: str
    modules: List[ModuleReport]
    segments: List[SegmentReport]
    relocation_counts: Dict[str, int]
    relocations_path: str
    unresolved_strong: List[Tuple[str, str]]
    init_arrays: List[InitArray]
    entry_sequence: List[str]
    exported_symbols: Dict[str, int]
    build_specs: List[ModuleBuildSpec]
    launch: LaunchSpec
    launch_path: Optional[Path]
    warnings: List[str] = field(default_factory=list)

    @property
    def loaded_modules(self) -> List[ModuleReport]:
        return [m for m in self.modules if m.loaded]

    @property
    def entry_offs(self) -> str:
        """Entry sequence in the runner's RECOMPDECK_ENTRY_OFF form."""
        return ",".join(self.entry_sequence)

    def to_dict(self) -> Dict[str, object]:
        return {
            "title_id": self.title_id,
            "program_name": self.program_name,
            "modules": [
                {
                    "name": m.name,
                    "source": m.source,
                    "loaded": m.loaded,
                    "base_hex": f"0x{m.base:X}",
                    "image_size_hex": f"0x{m.image_size:X}",
                    "build_id": m.build_id,
                    "init_pc_hex": f"0x{m.init_pc:X}",
                    "extra_starts": m.extra_starts,
                }
                for m in self.modules
            ],
            "segments": [
                {
                    "module": s.module,
                    "kind": s.kind,
                    "path": s.path,
                    "va_hex": f"0x{s.address:X}",
                    "size_hex": f"0x{s.size:X}",
                    "perm": s.perm,
                }
                for s in self.segments
            ],
            "relocations": dict(self.relocation_counts),
            "relocations_path": self.relocations_path,
            "unresolved_strong": [{"module": m, "symbol": s} for m, s in self.unresolved_strong],
            "init_arrays": [
                {"module": a.module, "va_hex": f"0x{a.address:X}", "count": a.count} for a in self.init_arrays
            ],
            "entry_offs": self.entry_offs,
            "warnings": list(self.warnings),
        }


def _round_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def _rel(title_dir: Path, path: Path) -> str:
    return path.relative_to(title_dir).as_posix()


def prepare_title(
    title_dir: Path,
    library: str = DEFAULT_LIBRARY,
    write_launch: bool = True,
    fixups: Optional[Mapping[str, Sequence[Tuple[int, bytes]]]] = None,
) -> TitlePrepReport:
    """Prepare every module of an extracted title (no compiler is invoked).

    Writes segment images, the relocation patch file, per-module staging
    directories and (unless ``write_launch`` is false) the launch file, and
    returns a report.  Unresolved strong imports are warnings, not errors.
    """
    title_dir = Path(title_dir).resolve()
    exefs_dir, romfs_dir = resolve_exefs_and_romfs(title_dir)
    npdm = exefs_dir / NPDM_NAME
    if not npdm.is_file():
        raise TitlePrepError(f"program metadata missing: {npdm}")
    meta = read_program_metadata(npdm)
    title_id = meta.title_id_hex

    discovered, warnings = discover_modules(exefs_dir)
    prep_dir = title_dir / PREP_DIR_NAME
    seg_root = prep_dir / "segments"
    stage_root = prep_dir / "staging"

    modules: List[ModuleReport] = []
    segments: List[SegmentReport] = []
    ordered: List[Tuple[str, int, Mod0ElfRelocInfo]] = []
    build_specs: List[ModuleBuildSpec] = []

    for disc in discovered:
        source = _rel(title_dir, disc.path)
        if not disc.loaded:
            modules.append(ModuleReport(name=disc.name, source=source, loaded=False))
            continue
        base_va = module_base(disc.name)
        size = disc.path.stat().st_size
        sl = VfsFileSlice(disc.path, disc.name, 0, size)
        header = sl.read_bytes(0x60)
        if len(header) < 0x60 or header[:4] != NSO0_MAGIC:
            raise TitlePrepError(f"module {disc.name}: not an NSO0 image")
        build_id = header[0x40:0x60].hex().upper()
        try:
            ti, text_bytes = extract_nso_text(sl)
            _ri, rodata_bytes = extract_nso_rodata(sl)
            _di, data_bytes = extract_nso_data(sl)
        except ValueError as exc:
            raise TitlePrepError(f"module {disc.name}: {exc}") from exc
        if (
            ti.text_mem_offset != 0
            or len(text_bytes) != ti.text_size
            or len(rodata_bytes) != ti.rodata_size
            or len(data_bytes) != ti.data_size
        ):
            raise TitlePrepError(f"module {disc.name}: truncated or inconsistent segment table")
        image_end = max(
            ti.text_size,
            ti.rodata_mem_offset + ti.rodata_size,
            ti.data_mem_offset + ti.data_size + ti.bss_size,
        )
        image_size = _round_up(max(image_end, 1), PAGE_SIZE)
        if image_size > MODULE_SLOT_SIZE:
            raise TitlePrepError(f"module {disc.name}: image of 0x{image_size:X} bytes exceeds its slot")

        for kind, payload, mem_off, perm in (
            ("rodata", rodata_bytes, ti.rodata_mem_offset, "r"),
            ("data", data_bytes, ti.data_mem_offset, "rw"),
        ):
            if not payload:
                continue
            seg_path = seg_root / disc.name / f"{kind}.bin"
            _write_if_changed(seg_path, payload)
            segments.append(
                SegmentReport(
                    module=disc.name,
                    kind=kind,
                    path=_rel(title_dir, seg_path),
                    address=base_va + mem_off,
                    size=len(payload),
                    perm=perm,
                )
            )

        try:
            mod0 = parse_mod0_elf_info(
                text_bytes,
                rodata_bytes,
                data_bytes,
                ti.rodata_mem_offset,
                ti.data_mem_offset,
                base=base_va,
            )
        except ValueError as exc:
            raise TitlePrepError(f"module {disc.name}: {exc}") from exc
        ordered.append((disc.name, base_va, mod0))

        extra_starts = collect_extra_starts(mod0, data_bytes, ti.text_size, ti.data_mem_offset, base_va)
        staged_dir = _stage_module_dir(stage_root, disc.name, disc.path)
        pkg_id = title_id if disc.name == "main" else disc.name
        build_specs.append(
            ModuleBuildSpec(
                pkg=TitlePackage(title_id=pkg_id, base_path=staged_dir),
                text_base=base_va,
                extra_starts_extra=extra_starts,
            )
        )
        modules.append(
            ModuleReport(
                name=disc.name,
                source=source,
                loaded=True,
                base=base_va,
                image_size=image_size,
                build_id=build_id,
                text_size=ti.text_size,
                rodata_size=ti.rodata_size,
                data_size=ti.data_size,
                bss_size=ti.bss_size,
                init_pc=mod0.init_pc,
                extra_starts=len(extra_starts),
            )
        )

    rdpa_blob, rdpa_stats = build_exact_rdpa_patches([m for _n, _b, m in ordered])
    patches_path = prep_dir / "patches.bin"
    _write_if_changed(patches_path, rdpa_blob)

    unresolved = find_unresolved_strong(ordered)
    for mod_name, sym_name in unresolved:
        warnings.append(f"unresolved strong import '{sym_name}' in module {mod_name}")

    init_ordered = list(reversed(ordered))
    exported = collect_exported_symbols(ordered)
    init_arrays = collect_init_arrays(init_ordered)
    entry_seq = build_entry_sequence(init_ordered, exported, init_arrays)

    fixup_table = PRE_ENTRY_FIXUPS if fixups is None else fixups
    launch_fixups: List[LaunchFixup] = []
    for mod in modules:
        if not mod.loaded:
            continue
        for offset, data in fixup_table.get(mod.build_id, ()):
            launch_fixups.append(LaunchFixup(build_id=mod.build_id, offset=offset, data=bytes(data)))

    launch = LaunchSpec(
        title_id=meta.program_id,
        library=library,
        modules=[
            LaunchModule(name=m.name, base=m.base, image_size=m.image_size, build_id=m.build_id)
            for m in modules
            if m.loaded
        ],
        relocations_path=_rel(title_dir, patches_path),
        relocations_count=rdpa_stats["total"],
        segments=[
            LaunchSegment(module=s.module, path=s.path, address=s.address, size=s.size, perm=s.perm)
            for s in segments
        ],
        init_arrays=[LaunchInitArray(address=a.address, count=a.count) for a in init_arrays],
        entries=entry_tokens_to_launch_entries(entry_seq),
        romfs=_rel(title_dir, romfs_dir) if romfs_dir is not None else None,
        save_rule="per-title",
        fixups=launch_fixups,
    )
    launch_path: Optional[Path] = None
    if write_launch:
        launch_path = write_launch_file(title_dir / LAUNCH_FILE_NAME, launch)

    return TitlePrepReport(
        title_dir=title_dir,
        title_id=title_id,
        program_name=meta.name,
        modules=modules,
        segments=segments,
        relocation_counts=dict(rdpa_stats),
        relocations_path=_rel(title_dir, patches_path),
        unresolved_strong=unresolved,
        init_arrays=init_arrays,
        entry_sequence=entry_seq,
        exported_symbols=exported,
        build_specs=build_specs,
        launch=launch,
        launch_path=launch_path,
        warnings=warnings,
    )
