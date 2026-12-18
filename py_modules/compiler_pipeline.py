# SPDX-License-Identifier: MIT
import asyncio
import contextlib
import hashlib
import logging
import os
import shutil
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

CHUNK_FUNCTION_LIMIT = 2000
MAX_COMPILE_WORKERS = 6  # Leave 2 threads on 8-thread Zen 2 for SteamOS UI responsiveness
# Giant TUs (tens of MB of lifted C) can each take multiple GB of compiler
# RAM; running several at once OOM-kills one of them (observed on a large
# multi-module build: chunk_005 died under 6-way parallelism but compiles
# fine alone).  Cap concurrent big-chunk compiles separately.
BIG_CHUNK_BYTES = 28_000_000
HUGE_CHUNK_BYTES = 42_000_000
# A single 54 MB TU peaked at 12.6 GB RSS on the Deck (14.8 GB total):
# big chunks must never overlap each other, hence 1.
BIG_CHUNK_WORKERS = 1
RECOMP_PCS_MAGIC = 0x53435052  # 'RPCS'


@dataclass(frozen=True)
class TitlePackage:
    title_id: str
    base_path: Path
    update_path: Optional[Path] = None
    dlc_paths: Sequence[Path] = ()
    base_version: int = 0
    update_version: int = 0


def select_highest_exefs_source(pkg: TitlePackage) -> Path:
    """Select Base or Update ExeFS (highest version) while DLCs remain data-only."""
    if pkg.update_path is not None and pkg.update_version > pkg.base_version:
        return pkg.update_path
    return pkg.base_path


def partition_functions_to_chunks(
    functions: Sequence[str],
    out_dir: Path,
    chunk_size: int = CHUNK_FUNCTION_LIMIT,
    header_includes: str = '#include "recomp_host_api.h"\n',
    decl_pcs: Optional[Sequence[int]] = None,
) -> List[Path]:
    """
    Partition lifted C functions into chunk_000.c ... chunk_N.c (max 2,000 funcs each).

    When decl_pcs is given, one declaration block for every lifted function is
    prepended to each chunk file (once per TU, not per function) so cross-chunk
    BL targets resolve. Emitting it per function would be O(F^2) output.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: List[Path] = []
    if not functions:
        return chunk_paths

    decl_block = ""
    if decl_pcs:
        decl_block = "".join(
            f"uint64_t recomp_fn_{pc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);\n"
            for pc in decl_pcs
        )

    for idx in range(0, len(functions), chunk_size):
        chunk_idx = idx // chunk_size
        chunk_file = out_dir / f"chunk_{chunk_idx:03d}.c"
        body = header_includes + decl_block + "\n".join(functions[idx : idx + chunk_size]) + "\n"
        chunk_file.write_text(body, encoding="utf-8")
        chunk_paths.append(chunk_file)
    return chunk_paths


def hash_chunk_source(chunk_path: Path) -> str:
    return hashlib.sha256(chunk_path.read_bytes()).hexdigest()


def resolve_compiler(zig_bin: Optional[Path] = None, target: Optional[str] = None) -> List[str]:
    """Prefer portable zig cc targeting x86_64-linux-gnu.2.35 -mcpu=znver2; fallback to gcc.

    When ``target`` targets Windows (e.g. ``x86_64-windows-gnu``), emit
    ``[zig, "cc", "-target", target, "-mcpu=x86_64_v3"]``.
    """
    zig: Optional[str] = str(zig_bin) if (zig_bin and zig_bin.is_file()) else shutil.which("zig")
    if target is not None and "windows" in target.lower():
        if zig is None and os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA", "")
            if local_app:
                portable = Path(local_app) / "RecompDeck-tools" / "zig" / "zig.exe"
                if portable.is_file():
                    zig = str(portable)
        return [zig or (str(zig_bin) if zig_bin else "zig"), "cc", "-target", target, "-mcpu=x86_64_v3"]
    if zig:
        return [zig, "cc", "-target", target or "x86_64-linux-gnu.2.35", "-mcpu=znver2"]
    return [shutil.which("gcc") or "gcc", "-march=znver2"]


def wrap_systemd_inhibit(cmd: List[str]) -> List[str]:
    if os.name == "nt":
        return cmd
    if shutil.which("systemd-inhibit"):
        import subprocess
        probe = subprocess.run(
            ["systemd-inhibit", "--what=sleep:idle", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return ["systemd-inhibit", "--what=sleep:idle", "--who=RecompDeck", "--why=Compiling libgame.so", *cmd]
    return cmd


def emit_recomp_pcs_table(entries: Sequence[Tuple[int, int]], out_path: Path) -> Path:
    """
    Emit compact binary .recomp_pcs table mapping sorted host_offset -> guest_arm_pc
    for async-signal-safe dual_unwinder crash forensics.
    """
    sorted_entries = sorted(entries, key=lambda pair: pair[0])
    buf = bytearray(struct.pack("<II", RECOMP_PCS_MAGIC, len(sorted_entries)))
    for host_off, arm_pc in sorted_entries:
        buf.extend(struct.pack("<QQ", host_off, arm_pc))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return out_path


LTO_MAX_FUNCTIONS = 50_000
LTO_MIN_MEM_KB = 8 * 1024 * 1024
FUNCS_PER_CHUNK = 2000
_ALLOWED_UND_PREFIXES = ("recomp_",)


def mem_available_kb() -> int:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def lto_allowed(chunk_count: int, mem_kb: Optional[int] = None) -> bool:
    """ThinLTO only for small modules (<=50k funcs) AND MemAvailable > 8 GB."""
    mem = mem_available_kb() if mem_kb is None else mem_kb
    return chunk_count * FUNCS_PER_CHUNK <= LTO_MAX_FUNCTIONS and mem > LTO_MIN_MEM_KB


def _undefined_symbols_via_nm(so_path: Path) -> List[Tuple[str, bool]]:
    """(versioned_name, is_weak) for undefined dynamic symbols, via binutils nm."""
    import subprocess

    r = subprocess.run(["nm", "-D", "--undefined-only", str(so_path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nm failed: {r.stderr}")
    undef: List[Tuple[str, bool]] = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        is_weak = len(parts) >= 2 and parts[-2] == "w"  # e.g. __gmon_start__
        undef.append((parts[-1], is_weak))
    return undef


def _undefined_symbols_via_elf(so_path: Path) -> List[Tuple[str, bool]]:
    """
    Fallback used when binutils `nm` is unavailable (e.g. SteamOS): parse the
    ELF64 .dynsym/.dynstr sections directly and re-attach symbol versions
    from .gnu.version/.gnu.version_d so the GLIBC_* check keeps working.
    """
    data = so_path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        raise RuntimeError(f"ELF fallback requires ELF64: {so_path.name}")
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)

    def section(idx: int):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type = struct.unpack_from("<II", data, off)
        sh_offset, sh_size, sh_link = struct.unpack_from("<QQI", data, off + 0x18)
        sh_entsize = struct.unpack_from("<Q", data, off + 0x38)[0]
        return sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize

    sections = [section(i) for i in range(e_shnum)]
    dynsym = next((s for s in sections if s[1] == 11), None)  # SHT_DYNSYM
    if dynsym is None:
        return []
    _n, _t, sym_off, sym_size, str_link, sym_ent = dynsym
    str_off, str_size = sections[str_link][2], sections[str_link][3]

    def dynstr_at(offset: int) -> str:
        end = data.find(b"\x00", str_off + offset, str_off + str_size)
        return data[str_off + offset : end].decode("utf-8", "replace") if end >= 0 else ""

    # Symbol versions: .gnu.version (versym) + .gnu.version_d (verneed names).
    versions: dict[int, str] = {}
    verneed = next((s for s in sections if s[1] == 0x6FFFFFFD), None)
    if verneed is not None:
        _n, _t, vn_off, vn_size, _l, _e = verneed
        cur = vn_off
        while cur < vn_off + vn_size:
            _vd_version, _vd_cnt, _vd_file, vd_aux, vd_next = struct.unpack_from("<HHIII", data, cur)
            aux = cur + vd_aux
            while True:
                _hash, _flags, vna_other, vna_name, vna_next = struct.unpack_from("<IHHII", data, aux)
                if vna_other:
                    versions[vna_other] = dynstr_at(vna_name)
                if vna_next == 0:
                    break
                aux += vna_next
            if vd_next == 0:
                break
            cur += vd_next
    versym_off = next((s[2] for s in sections if s[1] == 0x6FFFFFFF), None)

    undef: List[Tuple[str, bool]] = []
    count = sym_size // sym_ent if sym_ent else 0
    for i in range(count):
        off = sym_off + i * sym_ent
        st_name, st_info, _other, st_shndx = struct.unpack_from("<IBBH", data, off)
        if st_name == 0 or st_shndx != 0:
            continue
        name = dynstr_at(st_name)
        if not name:
            continue
        is_weak = (st_info >> 4) == 2  # STB_WEAK
        version = ""
        if versym_off is not None:
            (ver_idx,) = struct.unpack_from("<H", data, versym_off + 2 * i)
            version = versions.get(ver_idx & 0x7FFF, "")
        undef.append((f"{name}@{version}" if version else name, is_weak))
    return undef


# DT_NEEDED libraries a libgame.so may link against (libc/libm family only).
_ALLOWED_NEEDED_LIBS = {
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "libutil.so.1",
    "libgcc_s.so.1",
    "ld-linux-x86-64.so.2",
    "linux-vdso.so.1",
}
# Undefined-symbol prefixes that must never appear (Vulkan/SDL/audio backends).
_FORBIDDEN_UND_PREFIXES = ("vk", "SDL_", "al", "pa_")


def _elf_needed_libraries(so_path: Path) -> List[str]:
    """DT_NEEDED entries of an ELF64, parsed directly (no binutils needed)."""
    data = so_path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return []
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)

    def section(idx: int):
        off = e_shoff + idx * e_shentsize
        sh_type = struct.unpack_from("<I", data, off + 4)[0]
        sh_offset, sh_size, sh_link = struct.unpack_from("<QQI", data, off + 0x18)
        sh_entsize = struct.unpack_from("<Q", data, off + 0x38)[0]
        return sh_type, sh_offset, sh_size, sh_link, sh_entsize

    sections = [section(i) for i in range(e_shnum)]
    dynamic = next((s for s in sections if s[0] == 6), None)  # SHT_DYNAMIC
    if dynamic is None:
        return []
    _t, dyn_off, dyn_size, str_link, dyn_ent = dynamic
    str_off, str_size = sections[str_link][1], sections[str_link][2]

    def str_at(offset: int) -> str:
        end = data.find(b"\x00", str_off + offset, str_off + str_size)
        return data[str_off + offset : end].decode("utf-8", "replace") if end >= 0 else ""

    needed: List[str] = []
    for i in range(dyn_size // dyn_ent if dyn_ent else 0):
        d_tag, d_val = struct.unpack_from("<qQ", data, dyn_off + i * dyn_ent)
        if d_tag == 1:  # DT_NEEDED
            needed.append(str_at(d_val))
        elif d_tag == 0:
            break
    return needed


def audit_undefined_symbols(so_path: Path) -> List[str]:
    """
    Reject libgame.so whose undefined symbols are not glibc/libm or recomp_*.

    Versioned symbols must carry a GLIBC_* version. Some linkers (zig cc/lld
    against bundled stubs) emit no symbol versions at all; then an unversioned
    symbol is accepted only when every DT_NEEDED library is from the
    libc/libm family, so foreign linkage is still caught. Vulkan/SDL/audio
    prefixes are always rejected.
    """
    if shutil.which("nm"):
        undef = _undefined_symbols_via_nm(so_path)
    else:
        undef = _undefined_symbols_via_elf(so_path)
    foreign_needed = [n for n in _elf_needed_libraries(so_path) if n not in _ALLOWED_NEEDED_LIBS]
    bad: List[str] = []
    for name, is_weak in undef:
        if is_weak:
            continue  # weak (e.g. __gmon_start__)
        base, _, ver = name.partition("@")
        if base.startswith(_ALLOWED_UND_PREFIXES) or base.startswith("__"):
            continue
        if base.startswith(_FORBIDDEN_UND_PREFIXES):
            bad.append(base)
            continue
        if ver:
            if not ver.startswith("GLIBC_"):
                bad.append(base)
            continue
        if foreign_needed:
            bad.append(base)
    return bad


_FORBIDDEN_PE_IMPORT_PREFIXES = ("vk", "SDL_", "pa_", "snd_")
_FORBIDDEN_PE_DLL_PREFIXES = ("vulkan", "sdl", "pulse", "libpulse", "openal", "asound")


def _parse_pe_imports(dll_path: Path) -> List[Tuple[str, str]]:
    """Pure-Python PE32/PE32+ import directory parser returning ``(dll_name, symbol)`` pairs."""
    data = dll_path.read_bytes()
    if len(data) < 64 or data[:2] != b"MZ":
        raise RuntimeError(f"PE import audit requires PE32/PE32+ image: {dll_path.name}")
    (e_lfanew,) = struct.unpack_from("<I", data, 0x3C)
    if e_lfanew + 24 > len(data) or data[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
        raise RuntimeError(f"PE import audit requires valid PE signature: {dll_path.name}")

    num_sections = struct.unpack_from("<H", data, e_lfanew + 6)[0]
    size_opt = struct.unpack_from("<H", data, e_lfanew + 20)[0]
    opt_off = e_lfanew + 24
    if size_opt < 2 or opt_off + size_opt > len(data):
        raise RuntimeError(f"Invalid PE optional header in {dll_path.name}")

    (magic,) = struct.unpack_from("<H", data, opt_off)
    if magic == 0x20B:  # PE32+
        is_pe32_plus = True
        nrva_off, dd_off = 108, 112
    elif magic == 0x10B:  # PE32
        is_pe32_plus = False
        nrva_off, dd_off = 92, 96
    else:
        raise RuntimeError(f"Unsupported PE optional magic 0x{magic:04x} in {dll_path.name}")

    size_of_headers = struct.unpack_from("<I", data, opt_off + 60)[0] if size_opt >= 64 else 0
    num_rva = struct.unpack_from("<I", data, opt_off + nrva_off)[0] if size_opt >= nrva_off + 4 else 0
    if num_rva < 2 or size_opt < dd_off + 16:
        return []

    imp_rva, imp_size = struct.unpack_from("<II", data, opt_off + dd_off + 8)
    if imp_rva == 0 or imp_size == 0:
        return []

    sec_off = opt_off + size_opt
    sections: List[Tuple[int, int, int]] = []
    for i in range(num_sections):
        hdr_off = sec_off + i * 40
        if hdr_off + 40 > len(data):
            break
        _vsz, va, rsize, rptr = struct.unpack_from("<4I", data, hdr_off + 8)
        sections.append((va, rsize, rptr))

    def rva_to_off(rva: int) -> Optional[int]:
        for va, rsize, rptr in sections:
            if va <= rva < va + rsize:
                off = rptr + (rva - va)
                return off if off < len(data) else None
        if 0 <= rva < size_of_headers and rva < len(data):
            return rva
        return None

    def read_cstr(off: Optional[int]) -> str:
        if off is None or off < 0 or off >= len(data):
            return ""
        end = data.find(b"\x00", off)
        if end < 0:
            end = len(data)
        return data[off:end].decode("ascii", "replace")

    imports: List[Tuple[str, str]] = []
    dir_off = rva_to_off(imp_rva)
    if dir_off is None:
        return imports

    step = 8 if is_pe32_plus else 4
    thunk_fmt = "<Q" if is_pe32_plus else "<I"
    ordinal_bit = (1 << 63) if is_pe32_plus else (1 << 31)

    pos = dir_off
    while pos + 20 <= len(data):
        oft, ts, fwd, name_rva, ft = struct.unpack_from("<5I", data, pos)
        if oft == 0 and ts == 0 and fwd == 0 and name_rva == 0 and ft == 0:
            break
        dll_name = read_cstr(rva_to_off(name_rva))
        thunk_rva = oft if oft != 0 else ft
        toff = rva_to_off(thunk_rva)
        while toff is not None and toff + step <= len(data):
            (val,) = struct.unpack_from(thunk_fmt, data, toff)
            if val == 0:
                break
            if val & ordinal_bit:
                imports.append((dll_name, f"#{val & 0xFFFF}"))
            else:
                hint_off = rva_to_off(val & 0x7FFFFFFF)
                if hint_off is not None and hint_off + 2 < len(data):
                    sym_name = read_cstr(hint_off + 2)
                    if sym_name:
                        imports.append((dll_name, sym_name))
            toff += step
        pos += 20
    return imports


def _audit_pe_imports(dll_path: Path) -> List[str]:
    """Reject Windows PE DLLs importing Vulkan/SDL/audio backend symbols."""
    bad: List[str] = []
    seen: set[str] = set()
    for dll_name, sym_name in _parse_pe_imports(dll_path):
        if sym_name.startswith(_FORBIDDEN_PE_IMPORT_PREFIXES):
            if sym_name not in seen:
                seen.add(sym_name)
                bad.append(sym_name)
        elif dll_name.lower().startswith(_FORBIDDEN_PE_DLL_PREFIXES):
            label = f"{dll_name}!{sym_name}"
            if label not in seen:
                seen.add(label)
                bad.append(label)
    return bad



async def compile_chunks_to_shared_lib(
    chunk_files: Sequence[Path],
    cache_dir: Path,
    output_so: Path,
    include_dir: Path,
    zig_bin: Optional[Path] = None,
    keep_obj_cache: bool = True,
    max_workers: int = MAX_COMPILE_WORKERS,
    on_progress: Optional[Callable[[int, int], None]] = None,
    pc_map_entries: Sequence[Tuple[int, int]] = (),
    on_process_start: Optional[Callable[[int], None]] = None,
    on_process_end: Optional[Callable[[int], None]] = None,
    proc_kwargs: Optional[dict] = None,
    allow_lto: bool = False,
    allow_multiple_definition: bool = False,
) -> Path:
    """Compile uncached .c chunks in parallel and link into a single shared library (.so or .dll)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    is_win_dll = output_so.suffix.lower() == ".dll"
    cc_cmd = resolve_compiler(zig_bin, target="x86_64-windows-gnu" if is_win_dll else None)
    is_zig = len(cc_cmd) >= 2 and cc_cmd[1] == "cc"
    pk = dict(proc_kwargs or {})
    if os.name != "nt":
        pk["start_new_session"] = True  # own process group: pid == pgid, killpg freezes whole tree
    else:
        pk.pop("start_new_session", None)
    use_lto = allow_lto and is_zig and not is_win_dll and lto_allowed(len(chunk_files))

    sem = asyncio.Semaphore(max_workers)
    big_sem = asyncio.Semaphore(BIG_CHUNK_WORKERS)
    huge_sem = asyncio.Semaphore(1)
    obj_files: List[Path] = []
    completed = 0
    total = len(chunk_files)

    async def _compile_one(chunk_c: Path) -> Path:
        nonlocal completed
        digest = hash_chunk_source(chunk_c)
        # Oversized TUs (giant lifted functions) make -O3/-O1 superlinear in
        # both time and RAM (large chunk_006.c: 48 MB, >15 min unfinished at
        # -O3, >5 min at -O1; -O0 finished in ~6 min). Drop those to -O0;
        # normal chunks keep full -O3.
        chunk_bytes = chunk_c.stat().st_size
        opt_level = "-O0" if chunk_bytes > BIG_CHUNK_BYTES else "-O3"
        # zig cc -O0 is Debug mode and instruments every load/store with
        # UBSan. ARM64 guest code legally uses unaligned STUR/LDR; the
        # checker aborts those. -O3 (ReleaseFast) does not instrument.
        # Separate object name so the old sanitized -O0 cache is not reused.
        obj_tag = ("_win" if is_win_dll else "") + ("_nosan" if opt_level == "-O0" else "")
        obj_path = cache_dir / f"{chunk_c.stem}_{digest[:16]}{obj_tag}.o"
        was_cached = obj_path.is_file()
        if not was_cached:
            if is_win_dll:
                target_flags = ["-fvisibility=hidden", "-Wa,-mbig-obj"]
            else:
                target_flags = ["-fno-plt", "-fno-semantic-interposition", "-fPIC"]
            cmd = [
                *cc_cmd,
                "-c",
                opt_level,
                "-fno-sanitize=undefined",
                *target_flags,
                *(["-flto=thin"] if use_lto else []),
                f"-I{include_dir}",
                str(chunk_c),
                "-o",
                str(obj_path),
            ]
            # Tiered concurrency: every compile holds a general slot; big
            # chunks additionally hold a big slot; huge chunks run alone.
            # (Separate semaphores alone would let 6 normal + 2 big compiles
            # run at once and OOM the Deck again.)
            async with sem:
                async with contextlib.AsyncExitStack() as stack:
                    if chunk_bytes > BIG_CHUNK_BYTES:
                        await stack.enter_async_context(big_sem)
                    if chunk_bytes > HUGE_CHUNK_BYTES:
                        await stack.enter_async_context(huge_sem)
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        **pk,
                    )
                    if on_process_start and proc.pid is not None:
                        on_process_start(proc.pid)
                    try:
                        _, stderr = await proc.communicate()
                    finally:
                        if on_process_end and proc.pid is not None:
                            on_process_end(proc.pid)
                    if proc.returncode != 0:
                        raise RuntimeError(f"Compile failed for {chunk_c.name}: {stderr.decode('utf-8', 'replace')}")
        # Delete temporary .c file immediately after compilation
        try:
            chunk_c.unlink()
        except FileNotFoundError:
            pass
        completed += 1
        log.info(
            "[compile] chunk %s %d/%d%s",
            "cached" if was_cached else "compiled",
            completed,
            total,
            "" if was_cached else f" ({opt_level}, {chunk_bytes // 1_000_000} MB)",
        )
        if on_progress:
            on_progress(completed, total)
        return obj_path

    log.info("[compile] %d chunk(s) to build (compiler: %s)", total, " ".join(cc_cmd))
    obj_files = await asyncio.gather(*(_compile_one(c) for c in chunk_files))

    if output_so.is_file():
        prev_so = output_so.with_name(
            f"{output_so.stem}.prev{output_so.suffix}" if is_win_dll else "libgame.prev.so"
        )
        shutil.copy2(output_so, prev_so)

    pre_link_flags = [] if is_win_dll else ["-Wl,-Bsymbolic"]
    lto_link_flags = ["-flto=thin", "-Wl,--thinlto-jobs=4"] if use_lto else []
    libs_link_flags = ["-lkernel32", "-lm"] if is_win_dll else ["-lm"]
    link_cmd = [
        *cc_cmd,
        "-shared",
        *pre_link_flags,
        # Multi-module merges carry one identical TLS definition piece
        # (recomp_xaddr/recomp_xval/recomp_v) per module; the linker keeps
        # the first, which is correct because they are byte-identical.
        *(["-Wl,--allow-multiple-definition"] if allow_multiple_definition else []),
        *lto_link_flags,
        *(str(o) for o in obj_files),
        *libs_link_flags,
        "-o",
        str(output_so),
    ]
    link_proc = await asyncio.create_subprocess_exec(
        *wrap_systemd_inhibit(link_cmd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **pk,
    )
    if on_process_start and link_proc.pid is not None:
        on_process_start(link_proc.pid)
    try:
        _, link_err = await link_proc.communicate()
    finally:
        if on_process_end and link_proc.pid is not None:
            on_process_end(link_proc.pid)
    if link_proc.returncode != 0:
        raise RuntimeError(f"Link failed for {output_so}: {link_err.decode('utf-8', 'replace')}")
    log.info("[link] %s linked (%d bytes)", output_so.name, output_so.stat().st_size)

    bad = _audit_pe_imports(output_so) if is_win_dll else audit_undefined_symbols(output_so)
    if bad:
        kind = "PE imports" if is_win_dll else "undefined symbols"
        raise RuntimeError(f"ABI symbol lock: forbidden {kind} in {output_so.name}: {bad}")
    log.info("[audit] ABI symbol lock passed for %s", output_so.name)

    emit_recomp_pcs_table(pc_map_entries, output_so.with_suffix(".recomp_pcs"))

    if not keep_obj_cache:
        for obj in obj_files:
            try:
                obj.unlink()
            except FileNotFoundError:
                pass

    return output_so


def resolve_exefs_main_slice(pkg: TitlePackage, vfs: "VirtualRomFsOverlay") -> "VfsFileSlice":
    """
    Resolve the ExeFS `main` NSO0 slice for a title and mount RomFS data.

    Two layouts are supported:
    - NSP/XCI container(s) (retail or homebrew PFS0 with loose ExeFS entries),
      highest-version update wins for code, DLCs mount data-only.
    - Loose extracted ExeFS directory (<dir>/main): the extracted layout used
      by nsptools/hactool dumps, with an optional sibling `romfs/` directory
      mounted as data. This is how dumped titles are compiled without an
      NCA decryption layer.
    """
    from py_modules.nsp_vfs import VfsFileSlice, parse_xci_or_nsp_index

    source = select_highest_exefs_source(pkg)

    def romfs_dir_for(candidate: Path) -> Optional[Path]:
        # Extracted dumps keep romfs/ either inside the given dir or next to
        # it (layout: <root>/exefs + <root>/romfs with base_path=<root>/exefs).
        for romfs_dir in (candidate / "romfs", candidate.parent / "romfs"):
            if romfs_dir.is_dir():
                return romfs_dir
        return None

    if source.is_dir() and (source / "main").is_file():
        # Loose extracted layout: mount romfs siblings base-first so the
        # update's files override the base's in the merged view.
        for candidate in (pkg.base_path, pkg.update_path):
            if candidate is not None and candidate.is_dir():
                romfs_dir = romfs_dir_for(candidate)
                if romfs_dir is not None:
                    vfs.mount_extracted_romfs(romfs_dir)
        for idx, dlc_path in enumerate(pkg.dlc_paths):
            mount_id = f"{pkg.title_id}_dlc_{idx:02d}"
            if dlc_path.is_dir():
                romfs_dir = romfs_dir_for(dlc_path)
                vfs.mount_extracted_romfs(romfs_dir if romfs_dir is not None else dlc_path, mount_id)
            else:
                vfs.mount_dlc(mount_id, dlc_path)
        main_path = source / "main"
        return VfsFileSlice(main_path, "main", 0, main_path.stat().st_size)

    vfs.mount_base_or_update(pkg.base_path)
    if pkg.update_path is not None:
        vfs.mount_base_or_update(pkg.update_path)
    for idx, dlc_path in enumerate(pkg.dlc_paths):
        vfs.mount_dlc(f"{pkg.title_id}_dlc_{idx:02d}", dlc_path)

    slices = {sl.name: sl for sl in parse_xci_or_nsp_index(source)}
    main_slice = slices.get("main")
    if main_slice is None:
        raise ValueError(f"No ExeFS 'main' NSO0 binary found in {source.name}")
    return main_slice


@dataclass(frozen=True)
class ModuleBuildSpec:
    """One NSO module (main / sdk / subsdkN) of a multi-module build."""

    pkg: TitlePackage
    text_base: int
    extra_starts_extra: Sequence[int] = ()


def _lift_module_slice(main_slice, base_pc: int, extra_starts_extra: Sequence[int] = (), label: str = ""):
    """Decompress .text, scan .eh_frame for starts, lift one NSO module."""
    from py_modules.a64_lifter import find_eh_frame_functions, find_jumptable_targets, lift_arm64_text_to_c
    from py_modules.nsp_vfs import extract_nso_rodata, extract_uncompressed_nso_text

    tag = f"[{label}] " if label else ""
    phase_t0 = time.monotonic()
    _nso_info, text_bytes = extract_uncompressed_nso_text(main_slice)
    log.info(
        "%s[extract] .text decompressed: %s bytes in %.1fs",
        tag,
        f"{len(text_bytes):,}",
        time.monotonic() - phase_t0,
    )

    # .eh_frame FDE starts are ground truth for function boundaries that pure
    # BL-target discovery misses (tail calls, PLT-resolved indirect calls).
    # Any failure in the heuristic scan must never break the build: fall back
    # to BL-only discovery with extra_starts=().
    extra_starts: List[int] = []
    rodata_bytes = b""
    rodata_vaddr = 0
    phase_t0 = time.monotonic()
    try:
        _ro_info, rodata_bytes = extract_nso_rodata(main_slice)
        if rodata_bytes:
            module_base = base_pc - _ro_info.text_mem_offset
            rodata_vaddr = module_base + _ro_info.rodata_mem_offset
            eh_ranges = find_eh_frame_functions(
                rodata_bytes, rodata_vaddr, text_base=base_pc, text_size=_nso_info.text_size
            )
            extra_starts = [start_pc for start_pc, _end_pc in eh_ranges]
            log.info(
                "%s[eh_frame] %d FDE function ranges found in %.1fs",
                tag,
                len(eh_ranges),
                time.monotonic() - phase_t0,
            )
        else:
            log.info("%s[eh_frame] no .rodata to scan (%.1fs)", tag, time.monotonic() - phase_t0)
    except Exception as exc:  # never break the build on heuristic scan failure
        log.warning("%s[eh_frame] scan failed (%s); falling back to BL-only discovery", tag, exc)
        extra_starts = []

    if extra_starts_extra:
        merged_starts = set(extra_starts)
        merged_starts.update(extra_starts_extra)
        extra_starts = sorted(merged_starts)
        log.info("%s[lift] +%d caller-supplied extra starts (total %d)", tag, len(extra_starts_extra), len(extra_starts))

    phase_t0 = time.monotonic()
    n_insns = len(text_bytes) // 4
    log.info("%s[lift] lifting %s instructions (%d starts)...", tag, f"{n_insns:,}", len(extra_starts))
    last_lift_log = phase_t0

    def _lift_progress(done: int, total: int) -> None:
        nonlocal last_lift_log
        now = time.monotonic()
        if now - last_lift_log >= 10.0:
            last_lift_log = now
            log.info("%s[lift] %d/%d functions (%.1fs elapsed)", tag, done, total, now - phase_t0)

    jump_tables: dict = {}
    if rodata_bytes:
        try:
            jump_tables = find_jumptable_targets(text_bytes, base_pc, rodata_bytes, rodata_vaddr)
            log.info(
                "%s[jumptable] %d tables, %d arms",
                tag, len(jump_tables), sum(len(v) for v in jump_tables.values()),
            )
        except Exception as exc:
            log.warning("%s[jumptable] scan failed (%s); BR targets stay indirect", tag, exc)
            jump_tables = {}

    lifted = lift_arm64_text_to_c(
        text_bytes, base_pc, extra_starts=extra_starts,
        jump_tables=jump_tables, progress_cb=_lift_progress,
    )
    log.info(
        "%s[lift] done: %d functions (incl. dispatch/entry) in %.1fs",
        tag,
        len(lifted.c_functions),
        time.monotonic() - phase_t0,
    )
    return lifted


def _build_union_dispatcher(pcs: Sequence[int]) -> str:
    """Regenerate the dispatch table / lookup / recomp_call_pc for the union
    of several modules' functions (sorted by guest PC for binary search)."""
    from py_modules.a64_lifter import UNRESOLVED_PC_TRAP_C

    decls = "".join(
        f"uint64_t recomp_fn_{pc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);\n"
        for pc in pcs
    )
    entries = "".join(f"  {{0x{pc:X}ULL, recomp_fn_{pc:010X}}},\n" for pc in pcs)
    return (
        decls
        + "typedef uint64_t (*recomp_fn_t)(const RecompHostAPI_v1 *, uint64_t *, uint64_t);\n"
        + "typedef struct { uint64_t pc; recomp_fn_t fn; } recomp_dispatch_ent;\n"
        + "static const recomp_dispatch_ent recomp_dispatch_table[] = {\n"
        + entries
        + "};\n"
        + "#ifdef _WIN32\n__declspec(dllexport)\n#endif\n"
        + "recomp_fn_t recomp_lookup_fn(uint64_t pc) {\n"
        + "  unsigned lo = 0, hi = (unsigned)(sizeof(recomp_dispatch_table) / sizeof(recomp_dispatch_table[0]));\n"
        + "  while (lo < hi) { unsigned mid = (lo + hi) / 2;\n"
        + "    if (recomp_dispatch_table[mid].pc == pc) return recomp_dispatch_table[mid].fn;\n"
        + "    if (recomp_dispatch_table[mid].pc < pc) lo = mid + 1; else hi = mid; }\n"
        + "  return 0;\n"
        + "}\n"
        + "uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp) {\n"
        + "  if (api->snapshot_regs) api->snapshot_regs(x, sp, pc);\n"
        + "  recomp_fn_t f = recomp_lookup_fn(pc);\n"
        + UNRESOLVED_PC_TRAP_C
        + "  return f(api, x, sp);\n"
        + "}\n"
    )


def _merge_lifted_programs(programs):
    """Merge several modules' lifted output into one function list with a
    single union dispatcher and a single module entry (the first module's).

    Returns ``(c_functions, pc_map_entries)`` with host PCs renumbered
    globally (0x1000 + idx*0x40) so every guest PC stays unique.
    """
    all_pcs = set()
    for prog in programs:
        for _host_pc, guest_pc in prog.pc_map_entries:
            all_pcs.add(guest_pc)
    sorted_pcs = sorted(all_pcs)
    union_dispatcher = _build_union_dispatcher(sorted_pcs)

    functions: List[str] = []
    for idx, prog in enumerate(programs):
        for piece in prog.c_functions:
            if "recomp_dispatch_table[]" in piece:
                if idx == 0:
                    functions.append(union_dispatcher)
                continue
            if "int recomp_module_entry(const RecompHostAPI_v1 *api) {" in piece and idx > 0:
                continue
            if idx > 0:
                # Drop this module's __thread *definitions* (module 0 keeps
                # the single definition).  Duplicates fail the plain zig cc
                # link, and zig cc rejects --allow-multiple-definition, so
                # source-level dedup is the only working path.
                kept = [ln for ln in piece.splitlines()
                        if not (ln.strip().startswith("__thread")
                                and ("recomp_xaddr" in ln or "recomp_tpidr_el0" in ln or "recomp_v[32]" in ln))]
                piece = "\n".join(kept) + ("\n" if piece.endswith("\n") else "")
            functions.append(piece)
    pc_map_entries = [(0x1000 + i * 0x40, pc) for i, pc in enumerate(sorted_pcs)]
    return functions, pc_map_entries


async def build_title_package_to_libgame(
    pkg: TitlePackage,
    work_dir: Path,
    cache_dir: Path,
    output_so: Path,
    include_dir: Path,
    zig_bin: Optional[Path] = None,
    keep_obj_cache: bool = True,
    on_progress: Optional[Callable[[int, int], None]] = None,
    on_process_start: Optional[Callable[[int], None]] = None,
    on_process_end: Optional[Callable[[int], None]] = None,
    proc_kwargs: Optional[dict] = None,
    text_base: Optional[int] = None,
    extra_starts_extra: Sequence[int] = (),
    max_workers: int = MAX_COMPILE_WORKERS,
) -> Tuple[Path, "VirtualRomFsOverlay"]:
    """
    Full zero-unpacking NSP/XCI -> ARM64 lifter -> 2,000-fn chunks -> single libgame.so pipeline.
    DLCs are mounted strictly as VirtualRomFsOverlay data with zero compilation.
    """
    from py_modules.a64_lifter import GUEST_TEXT_BASE, find_eh_frame_functions, lift_arm64_text_to_c
    from py_modules.nsp_vfs import (
        VirtualRomFsOverlay,
        extract_nso_rodata,
        extract_uncompressed_nso_text,
    )

    base_pc = GUEST_TEXT_BASE if text_base is None else text_base
    log.info("[build] title %s: resolving ExeFS (text base 0x%X)", pkg.title_id, base_pc)
    vfs = VirtualRomFsOverlay()
    main_slice = resolve_exefs_main_slice(pkg, vfs)
    log.info(
        "[build] ExeFS '%s' resolved (%s bytes)",
        main_slice.name,
        f"{getattr(main_slice, 'size', 0):,}",
    )

    lifted = _lift_module_slice(main_slice, base_pc, extra_starts_extra)

    decl_pcs = [pc for _host_pc, pc in lifted.pc_map_entries]
    chunks = partition_functions_to_chunks(lifted.c_functions, work_dir / "chunks", decl_pcs=decl_pcs)
    log.info("[partition] %d chunk file(s) written to %s", len(chunks), work_dir / "chunks")
    so_path = await compile_chunks_to_shared_lib(
        chunk_files=chunks,
        cache_dir=cache_dir / pkg.title_id,
        output_so=output_so,
        include_dir=include_dir,
        zig_bin=zig_bin,
        keep_obj_cache=keep_obj_cache,
        max_workers=max_workers,
        on_progress=on_progress,
        pc_map_entries=lifted.pc_map_entries,
        on_process_start=on_process_start,
        on_process_end=on_process_end,
        proc_kwargs=proc_kwargs,
    )
    return so_path, vfs


async def build_multi_module_to_libgame(
    specs: Sequence[ModuleBuildSpec],
    work_dir: Path,
    cache_dir: Path,
    output_so: Path,
    include_dir: Path,
    zig_bin: Optional[Path] = None,
    keep_obj_cache: bool = True,
    on_progress: Optional[Callable[[int, int], None]] = None,
    on_process_start: Optional[Callable[[int], None]] = None,
    on_process_end: Optional[Callable[[int], None]] = None,
    proc_kwargs: Optional[dict] = None,
    max_workers: int = MAX_COMPILE_WORKERS,
) -> Tuple[Path, "VirtualRomFsOverlay"]:
    """Lift several NSO modules (main + sdk + subsdkN at distinct guest
    bases) and link them into ONE libgame.so with a union dispatcher, so
    cross-module indirect calls (GOT/PLT resolved at load) dispatch
    correctly.  The first spec is the primary module (its ``recomp_module_entry``
    and RomFS overlay are the ones kept)."""
    from py_modules.nsp_vfs import VirtualRomFsOverlay

    if not specs:
        raise ValueError("build_multi_module_to_libgame needs at least one module spec")
    programs = []
    primary_vfs: Optional[VirtualRomFsOverlay] = None
    for idx, spec in enumerate(specs):
        vfs = VirtualRomFsOverlay()
        main_slice = resolve_exefs_main_slice(spec.pkg, vfs)
        if idx == 0:
            primary_vfs = vfs
        log.info(
            "[build] module %d (%s) at text base 0x%X: ExeFS '%s' (%s bytes)",
            idx,
            spec.pkg.title_id,
            spec.text_base,
            main_slice.name,
            f"{getattr(main_slice, 'size', 0):,}",
        )
        programs.append(_lift_module_slice(main_slice, spec.text_base, spec.extra_starts_extra, label=spec.pkg.title_id))

    functions, pc_map_entries = _merge_lifted_programs(programs)
    decl_pcs = [pc for _host_pc, pc in pc_map_entries]
    log.info("[merge] %d functions across %d module(s)", len(decl_pcs), len(programs))
    chunks = partition_functions_to_chunks(functions, work_dir / "chunks", decl_pcs=decl_pcs)
    log.info("[partition] %d chunk file(s) written to %s", len(chunks), work_dir / "chunks")
    so_path = await compile_chunks_to_shared_lib(
        chunk_files=chunks,
        cache_dir=cache_dir / specs[0].pkg.title_id,
        output_so=output_so,
        include_dir=include_dir,
        zig_bin=zig_bin,
        keep_obj_cache=keep_obj_cache,
        max_workers=max_workers,
        on_progress=on_progress,
        pc_map_entries=pc_map_entries,
        on_process_start=on_process_start,
        on_process_end=on_process_end,
        proc_kwargs=proc_kwargs,
        # allow_multiple_definition stays False: _merge_lifted_programs now
        # strips duplicate __thread definitions at source level (zig cc
        # rejects --allow-multiple-definition outright).
    )
    assert primary_vfs is not None
    return so_path, primary_vfs
