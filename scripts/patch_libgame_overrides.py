#!/usr/bin/env python3
"""Incremental function-override patcher for cached multi-module RecompDeck builds.

Re-lifts only targeted functions (system-register TLS accessors, recovered
jump-table switch functions, and/or bit-manipulation/NEON popcount functions) from extracted NSO modules, compiles them in small
-O0 shards, weakens colliding symbols in recent cached object chunks via
`objcopy`, links a patched shared library without touching non-target chunks,
and disarms recoverable UBSan handlers (`push rbp` -> `ret`).
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "py_modules"))

from a64_lifter import (  # noqa: E402
    GUEST_TLS_BASE,
    RECOMP_CRYPTO_HELPERS_C,
    UNRESOLVED_PC_TRAP_FN_C,
    build_recomp_dispatch_c,
    find_bitops_functions,
    find_crypto_dsp_functions,
    find_fpsimd_functions,
    find_jumptable_targets,
    find_tpidr_functions,
    lift_arm64_text_to_c,
)
from nsp_vfs import (  # noqa: E402
    VfsFileSlice,
    extract_nso_rodata,
    extract_nso_text,
)

RECOMP_PCS_MAGIC = 0x53435052  # 'RPCS'

RECOVERABLE_UBSAN_HANDLERS = (
    "__ubsan_handle_type_mismatch_v1",
    "__ubsan_handle_pointer_overflow",
    "__ubsan_handle_add_overflow",
    "__ubsan_handle_sub_overflow",
    "__ubsan_handle_mul_overflow",
    "__ubsan_handle_negate_overflow",
    "__ubsan_handle_shift_out_of_bounds",
)

_FN_DEF_RE = re.compile(
    r"^uint64_t\s+(recomp_fn_([0-9A-Fa-f]{10}))\s*\([^)]*\)\s*\{",
    re.MULTILINE,
)
_FN_CALL_RE = re.compile(r"\b(recomp_fn_[0-9A-Fa-f]{10})\(")
_OLD_OVERRIDE_SYM_RE = re.compile(r"^__recomp_old_\d+_(.+)$")


@dataclass(frozen=True)
class ModuleInput:
    name: str
    nso_path: Path
    base_va: int


def parse_module_arg(spec: str) -> ModuleInput:
    """Parse `name=sdk,nso=/path/sdk,base=0x7200000000` CLI module spec."""
    kv: Dict[str, str] = {}
    for part in spec.split(","):
        if "=" not in part:
            raise ValueError(f"Invalid --module entry (expected key=value): {part!r}")
        k, v = part.split("=", 1)
        kv[k.strip()] = v.strip()
    for req in ("name", "nso", "base"):
        if req not in kv:
            raise ValueError(f"Missing {req!r} in --module spec: {spec!r}")
    return ModuleInput(
        name=kv["name"],
        nso_path=Path(kv["nso"]),
        base_va=int(kv["base"], 0),
    )


def load_recomp_pcs(pcs_path: Path) -> List[int]:
    """Load sorted unique guest ARM64 function start PCs from a `.recomp_pcs` table."""
    raw = pcs_path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid .recomp_pcs file (too short): {pcs_path}")
    magic, count = struct.unpack_from("<II", raw, 0)
    if magic != RECOMP_PCS_MAGIC:
        raise ValueError(f"Bad .recomp_pcs magic 0x{magic:08x} in {pcs_path}")
    expected = 8 + count * 16
    if len(raw) < expected:
        raise ValueError(f"Truncated .recomp_pcs table: expected {expected} bytes, got {len(raw)}")
    pcs = {struct.unpack_from("<QQ", raw, 8 + i * 16)[1] for i in range(count)}
    return sorted(pcs)


def find_target_pcs_for_module(
    text: bytes,
    text_base: int,
    rodata: bytes,
    rodata_base: int,
    module_fn_starts: Sequence[int],
    modes: Set[str],
) -> Tuple[List[int], Dict[int, List[int]]]:
    """Identify sorted target function VAs and jump-table maps for one module."""
    sorted_starts = sorted({pc for pc in module_fn_starts if text_base <= pc < text_base + len(text)})
    targets: Set[int] = set()
    jt_map: Dict[int, List[int]] = {}
    eff_modes = set(modes)
    if "all" in eff_modes:
        eff_modes.update(("tpidr", "jumptable", "bitops", "fpsimd"))

    if "tpidr" in eff_modes:
        targets.update(find_tpidr_functions(text, text_base, sorted_starts))

    if "bitops" in eff_modes or "extr" in eff_modes:
        targets.update(find_bitops_functions(text, text_base, sorted_starts))

    if "fpsimd" in eff_modes or "fp_simd" in eff_modes:
        targets.update(find_fpsimd_functions(text, text_base, sorted_starts))
    elif "crypto" in eff_modes or "dsp" in eff_modes:
        targets.update(find_crypto_dsp_functions(text, text_base, sorted_starts))

    if "jumptable" in eff_modes and rodata:
        jt_map = find_jumptable_targets(text, text_base, rodata, rodata_base)
        for br_pc in jt_map:
            idx = bisect.bisect_right(sorted_starts, br_pc) - 1
            if idx >= 0:
                targets.add(sorted_starts[idx])

    return sorted(targets), jt_map


def extract_lifted_fn_definition(c_func_blob: str) -> Tuple[str, str]:
    """Strip lifted preamble/forward-decl block, returning `(fn_symbol, fn_c_source)`."""
    m = _FN_DEF_RE.search(c_func_blob)
    if not m:
        raise ValueError("Could not locate recomp_fn_* definition in lifted function output")
    return m.group(1), c_func_blob[m.start() :]


def build_shard_c_source(fn_defs: Sequence[Tuple[str, str]]) -> str:
    """Assemble a standalone C99 shard with minimal forward declarations."""
    defined_syms = {sym for sym, _ in fn_defs}
    referenced_syms: Set[str] = set()
    for _, body in fn_defs:
        referenced_syms.update(_FN_CALL_RE.findall(body))
    external_refs = sorted(referenced_syms - defined_syms)

    lines = [
        '#include "recomp_host_api.h"',
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <string.h>",
        "",
        "#ifndef RECOMP_VREG_DEFINED",
        "#define RECOMP_VREG_DEFINED",
        "typedef union __attribute__((aligned(16))) {",
        "  uint8_t b[16]; uint16_t h[8]; uint32_t w[4]; uint64_t d[2];",
        "  int8_t sb[16]; int16_t sh[8]; int32_t sw[4]; int64_t sd[2];",
        "  float f[4]; double df[2];",
        "} recomp_vreg_t;",
        "#endif",
        "",
    ]
    if any(
        tok in body
        for _, body in fn_defs
        for tok in ("recomp_aes_", "recomp_sha", "recomp_pmull", "recomp_f16_", "_recomp_rol32")
    ):
        lines.extend([RECOMP_CRYPTO_HELPERS_C, ""])
    lines.extend([
        "extern __thread uint64_t recomp_xaddr, recomp_xval, recomp_tpidr_el0;",
        "extern __thread recomp_vreg_t recomp_v[32];",
        "uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp);",
    ])
    for sym in sorted(defined_syms):
        lines.append(f"uint64_t {sym}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);")
    for sym in external_refs:
        lines.append(f"uint64_t {sym}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);")
    lines.append("")
    for _, body in fn_defs:
        lines.append(body)
        lines.append("")
    return "\n".join(lines)


def build_override_dispatch_c(pcs: Sequence[int]) -> str:
    """Build O(1) direct-mapped `recomp_lookup_fn` + `recomp_call_pc` dispatch TU."""
    return (
        '#include "recomp_host_api.h"\n'
        "#include <stdint.h>\n\n"
        + build_recomp_dispatch_c(pcs)
        + "\n"
    )


def build_override_globals_c(emit_tpidr_el0: bool, emit_call_pc: bool) -> str:
    """Build small globals/dispatch C unit for missing TLS globals and/or `recomp_call_pc`."""
    lines = [
        '#include "recomp_host_api.h"',
        "#include <stdint.h>",
        "",
    ]
    if emit_tpidr_el0:
        lines.append(f"__thread uint64_t recomp_tpidr_el0 = 0x{GUEST_TLS_BASE:X}ULL;")
        lines.append("")
    if emit_call_pc:
        lines.extend([
            "#ifdef _MSC_VER",
            "#define RECOMP_UNLIKELY(x) (x)",
            "#define RECOMP_NOINLINE_COLD __declspec(noinline)",
            "#define RECOMP_NORETURN __declspec(noreturn)",
            "#else",
            "#define RECOMP_UNLIKELY(x) __builtin_expect(!!(x), 0)",
            "#define RECOMP_NOINLINE_COLD __attribute__((noinline, cold))",
            "#define RECOMP_NORETURN __attribute__((noreturn))",
            "#endif",
            "typedef uint64_t (*recomp_fn_t)(const RecompHostAPI_v1 *, uint64_t *, uint64_t);",
            "recomp_fn_t recomp_lookup_fn(uint64_t pc);",
            UNRESOLVED_PC_TRAP_FN_C.rstrip("\n"),
            "uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp) {",
            "  if (RECOMP_UNLIKELY(api->snapshot_regs)) api->snapshot_regs(x, sp, pc);",
            "  recomp_fn_t f = recomp_lookup_fn(pc);",
            "  if (RECOMP_UNLIKELY(!f)) recomp_trap_unresolved(api, pc);",
            "  return f(api, x, sp);",
            "}",
        ])
    return "\n".join(lines) + "\n"


def select_recent_chunk_objects(cache_dir: Path, window_hours: float) -> Tuple[List[Path], List[Path]]:
    """Select active `chunk_*.o` files within `window_hours` of the newest chunk mtime."""
    all_chunks = sorted(cache_dir.glob("chunk_*.o"))
    if not all_chunks:
        raise FileNotFoundError(f"No chunk_*.o files found in {cache_dir}")
    if window_hours <= 0:
        return all_chunks, []
    newest_mtime = max(p.stat().st_mtime for p in all_chunks)
    cutoff = newest_mtime - window_hours * 3600.0
    kept = [p for p in all_chunks if p.stat().st_mtime >= cutoff]
    skipped = [p for p in all_chunks if p.stat().st_mtime < cutoff]
    return kept, skipped


def scan_defined_global_symbols(obj_paths: Sequence[Path], nm_bin: str = "nm") -> Dict[Path, Set[str]]:
    """Map each `.o` path to its defined external symbol names using `nm -g --defined-only -A`."""
    mapping: Dict[Path, Set[str]] = {p: set() for p in obj_paths}
    if not obj_paths:
        return mapping
    # Batch nm invocations to stay comfortably below OS argument length limits.
    batch_size = 50
    for i in range(0, len(obj_paths), batch_size):
        batch = obj_paths[i : i + batch_size]
        res = subprocess.run(
            [nm_bin, "-g", "--defined-only", "-A", *[str(p) for p in batch]],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in res.stdout.splitlines():
            # Format: "/path/to/chunk_000.o:0000000000000000 T recomp_fn_7100000000" (or ": " on some nm builds)
            if ":" not in line:
                continue
            path_str, rest = line.split(":", 1)
            parts = rest.strip().split()
            if len(parts) >= 2:
                sym = parts[-1]
                p = Path(path_str)
                if p in mapping:
                    mapping[p].add(sym)
    return mapping


def build_redefine_syms_lines(overlap: Sequence[str], chunk_idx: int) -> List[str]:
    """Format `old new` rename pairs for `objcopy --redefine-syms`."""
    return [f"{sym} __recomp_old_{chunk_idx}_{sym}" for sym in overlap]


def weaken_colliding_objects(
    chunk_objs: Sequence[Path],
    chunk_syms: Dict[Path, Set[str]],
    override_syms: Set[str],
    weak_dir: Path,
    objcopy_bin: str = "objcopy",
) -> Tuple[List[Path], int]:
    """Copy colliding chunks to `weak_dir` and rename overridden symbols via `objcopy --redefine-syms`."""
    weak_dir.mkdir(parents=True, exist_ok=True)
    final_objs: List[Path] = []
    renamed_count = 0
    for idx, obj in enumerate(chunk_objs):
        overlap = sorted(chunk_syms.get(obj, set()) & override_syms)
        if not overlap:
            final_objs.append(obj)
            continue
        dst = weak_dir / obj.name
        sym_file = weak_dir / f"{obj.stem}.redefine.txt"
        shutil.copy2(obj, dst)
        sym_file.write_text("\n".join(build_redefine_syms_lines(overlap, idx)) + "\n", encoding="utf-8")
        subprocess.run(
            [objcopy_bin, f"--redefine-syms={sym_file}", str(dst)],
            check=True,
        )
        final_objs.append(dst)
        renamed_count += 1
    return final_objs, renamed_count


def _read_elf64_load_segments(fh) -> List[Tuple[int, int, int, int]]:
    """Return `(p_vaddr, p_vaddr + p_filesz, p_offset, p_filesz)` tuples for ELF64 `PT_LOAD` segments."""
    fh.seek(0)
    ehdr = fh.read(64)
    if len(ehdr) < 64 or ehdr[:4] != b"\x7fELF" or ehdr[4] != 2:
        raise ValueError("Expected 64-bit ELF shared object")
    e_phoff = struct.unpack_from("<Q", ehdr, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", ehdr, 54)
    segments: List[Tuple[int, int, int, int]] = []
    for idx in range(e_phnum):
        fh.seek(e_phoff + idx * e_phentsize)
        ph = fh.read(56)
        if len(ph) < 56:
            continue
        p_type = struct.unpack_from("<I", ph, 0)[0]
        if p_type == 1:  # PT_LOAD
            p_offset, p_vaddr, _, p_filesz = struct.unpack_from("<QQQQ", ph, 8)
            segments.append((p_vaddr, p_vaddr + p_filesz, p_offset, p_filesz))
    return segments


def _va_to_file_offset(
    segments: Sequence[Tuple[int, int, int, int]],
    va: int,
    needed_bytes: int = 1,
) -> Optional[int]:
    """Map an ELF virtual address range `[va, va + needed_bytes)` to a file offset."""
    for seg_start, seg_end, p_off, _ in segments:
        if seg_start <= va and va + needed_bytes <= seg_end:
            return p_off + (va - seg_start)
    return None


def parse_nm_defined_symbols(nm_stdout: str) -> Dict[str, Tuple[int, Optional[int], str]]:
    """Parse `nm --defined-only [-S]` lines into `{sym_name: (va, size_or_none, sym_type)}`."""
    parsed: Dict[str, Tuple[int, Optional[int], str]] = {}
    for line in nm_stdout.splitlines():
        parts = line.strip().split()
        if len(parts) == 4:
            addr_s, size_s, sym_type, sym_name = parts
            if len(sym_type) != 1:
                continue
            try:
                va = int(addr_s, 16)
                size: Optional[int] = int(size_s, 16)
            except ValueError:
                continue
        elif len(parts) == 3:
            addr_s, sym_type, sym_name = parts
            if len(sym_type) != 1:
                continue
            try:
                va = int(addr_s, 16)
            except ValueError:
                continue
            size = None
        else:
            continue
        parsed[sym_name] = (va, size, sym_type)
    return parsed


def patch_override_trampolines(so_path: Path, nm_bin: str = "nm") -> List[str]:
    """Patch 5-byte `jmp rel32` (`E9`) trampolines from renamed old chunk functions to active overrides."""
    res = subprocess.run(
        [nm_bin, "--defined-only", "-S", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    syms = parse_nm_defined_symbols(res.stdout)
    trampolines: List[Tuple[str, int, int]] = []
    for sym_name, (old_va, old_size, sym_type) in syms.items():
        m = _OLD_OVERRIDE_SYM_RE.match(sym_name)
        if not m or sym_type not in ("T", "t", "W", "w"):
            continue
        if old_size is not None and old_size < 5:
            continue
        target_name = m.group(1)
        target_info = syms.get(target_name)
        if target_info is None:
            continue
        new_va, _, new_type = target_info
        if new_type not in ("T", "t", "W", "w"):
            continue
        trampolines.append((sym_name, old_va, new_va))

    if not trampolines:
        return []

    patched: List[str] = []
    with so_path.open("r+b") as fh:
        segments = _read_elf64_load_segments(fh)
        for sym_name, old_va, new_va in sorted(trampolines):
            file_off = _va_to_file_offset(segments, old_va, needed_bytes=5)
            if file_off is None:
                continue
            delta = new_va - (old_va + 5)
            if not (-(1 << 31) <= delta < (1 << 31)):
                raise ValueError(
                    f"Trampoline jump out of int32 range for {sym_name}: 0x{old_va:x} -> 0x{new_va:x} (delta={delta})"
                )
            fh.seek(file_off)
            fh.write(b"\xe9" + struct.pack("<i", delta))
            patched.append(sym_name)
    return patched


def patch_ubsan_handlers(so_path: Path, nm_bin: str = "nm") -> List[str]:
    """Replace `push rbp` (0x55) prologue with `ret` (0xc3) on recoverable UBSan handlers."""
    res = subprocess.run(
        [nm_bin, "--defined-only", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    target_set = set(RECOVERABLE_UBSAN_HANDLERS)
    syms = parse_nm_defined_symbols(res.stdout)
    va_by_name = {name: info[0] for name, info in syms.items() if name in target_set}

    if not va_by_name:
        return []

    patched: List[str] = []
    with so_path.open("r+b") as fh:
        segments = _read_elf64_load_segments(fh)
        for name in RECOVERABLE_UBSAN_HANDLERS:
            va = va_by_name.get(name)
            if va is None:
                continue
            file_off = _va_to_file_offset(segments, va, needed_bytes=1)
            if file_off is None:
                continue
            fh.seek(file_off)
            first_byte = fh.read(1)
            if first_byte == b"\x55":
                fh.seek(file_off)
                fh.write(b"\xc3")
                patched.append(name)
            elif first_byte == b"\xc3":
                patched.append(f"{name}(already)")
    return patched


def lift_selected_pcs_for_module(
    mod: ModuleInput,
    all_pcs: Sequence[int],
    selected_pcs: Optional[Sequence[int]] = None,
    modes: Optional[Set[str]] = None,
    include_jumptables: bool = True,
    exclude_pcs: Optional[Set[int]] = None,
) -> List[Tuple[str, str]]:
    """Lift either explicit `selected_pcs` or `modes`-discovered targets from one NSO module."""
    sl = VfsFileSlice(mod.nso_path, mod.name, 0, mod.nso_path.stat().st_size)
    info, text = extract_nso_text(sl)
    text_base = mod.base_va + info.text_mem_offset
    mod_end = text_base + len(text)
    module_pcs = [pc for pc in all_pcs if text_base <= pc < mod_end]
    if not module_pcs:
        return []

    rodata = b""
    rodata_base = 0
    need_rodata = include_jumptables or (modes is not None and "jumptable" in modes)
    if need_rodata:
        r_info, rodata = extract_nso_rodata(sl)
        rodata_base = mod.base_va + r_info.rodata_mem_offset

    if selected_pcs is not None:
        module_pc_set = set(module_pcs)
        target_pcs = sorted({pc for pc in selected_pcs if pc in module_pc_set})
        jt_map = find_jumptable_targets(text, text_base, rodata, rodata_base) if (rodata and target_pcs) else {}
    else:
        target_pcs, jt_map = find_target_pcs_for_module(
            text, text_base, rodata, rodata_base, module_pcs, set(modes or ())
        )
    if exclude_pcs:
        target_pcs = [pc for pc in target_pcs if pc not in exclude_pcs]
    if not target_pcs:
        return []

    jt_by_fn: Dict[int, Dict[int, List[int]]] = {}
    for k, arms in jt_map.items():
        j_idx = bisect.bisect_right(module_pcs, k) - 1
        if j_idx >= 0:
            jt_by_fn.setdefault(module_pcs[j_idx], {})[k] = arms

    module_pc_fset = frozenset(module_pcs)
    pc_to_idx = {pc: i for i, pc in enumerate(module_pcs)}
    results: List[Tuple[str, str]] = []
    for fn_pc in target_pcs:
        i = pc_to_idx[fn_pc]
        fn_end = module_pcs[i + 1] if i + 1 < len(module_pcs) else mod_end
        slice_bytes = text[fn_pc - text_base : fn_end - text_base]
        slice_jt = jt_by_fn.get(fn_pc, {})
        slice_labels = sorted(
            {t for arms in slice_jt.values() for t in arms if fn_pc <= t < fn_end}
        )
        prog = lift_arm64_text_to_c(
            slice_bytes,
            base_pc=fn_pc,
            extra_labels=slice_labels,
            jump_tables=slice_jt,
            external_fn_pcs=module_pc_fset,
        )
        if len(prog.c_functions) < 4:
            continue
        # Only take the function body (the primary start at fn_pc; module_pcs already partitions all functions).
        sym, c_def = extract_lifted_fn_definition(prog.c_functions[0])
        results.append((sym, c_def))
    return results


def lift_module_overrides(
    mod: ModuleInput,
    all_pcs: Sequence[int],
    modes: Set[str],
) -> List[Tuple[str, str]]:
    """Lift only targeted functions from one NSO module into `(symbol, c_source)` pairs."""
    return lift_selected_pcs_for_module(
        mod,
        all_pcs,
        selected_pcs=None,
        modes=modes,
        include_jumptables=("jumptable" in modes),
    )


def partition_fn_defs_by_bytes(
    fn_defs: Sequence[Tuple[str, str]],
    max_shard_bytes: int = 1_500_000,
    isolate_fn_bytes: int = 250_000,
) -> List[List[Tuple[str, str]]]:
    """Pack `(sym, c_source)` pairs into byte-bounded shards, isolating large functions."""
    shards: List[List[Tuple[str, str]]] = []
    cur_batch: List[Tuple[str, str]] = []
    cur_bytes = 0
    for item in fn_defs:
        item_bytes = len(item[1])
        is_isolated = item_bytes > isolate_fn_bytes
        if cur_batch and (is_isolated or cur_bytes + item_bytes > max_shard_bytes):
            shards.append(cur_batch)
            cur_batch = []
            cur_bytes = 0
        cur_batch.append(item)
        cur_bytes += item_bytes
        if is_isolated or cur_bytes > max_shard_bytes:
            shards.append(cur_batch)
            cur_batch = []
            cur_bytes = 0
    if cur_batch:
        shards.append(cur_batch)
    return shards


def _max_fn_body_bytes(c_path: Path) -> int:
    text = c_path.read_text(encoding="utf-8", errors="ignore")
    starts = [m.start() for m in _FN_DEF_RE.finditer(text)]
    if not starts:
        return 0
    n = len(text)
    return max((starts[i + 1] if i + 1 < len(starts) else n) - starts[i] for i in range(len(starts)))


def _write_text_if_changed(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


def _compile_shard(args: Tuple[str, Path, Path, Path]) -> Path:
    zig_bin, include_dir, c_path, o_path = args
    if o_path.is_file() and o_path.stat().st_size > 0 and o_path.stat().st_mtime >= c_path.stat().st_mtime:
        return o_path
    c_bytes = c_path.stat().st_size
    if c_path.name == "override_dispatch.c":
        # Dispatch table C file can exceed 10 MB of static entries while its two
        # tiny functions (recomp_lookup_fn / recomp_call_pc) want full -O3.
        opt_flag = "-O3"
    else:
        # zig cc maps -O1 to Clang -O2, which goes superlinear on giant lifted
        # functions (>300 KB C body or >2.5 MB shard); drop those to -O0 (still no UBSan).
        opt_flag = "-O0" if (c_bytes > 2_500_000 or _max_fn_body_bytes(c_path) > 300_000) else "-O2"

    def _run_cc(flag: str, timeout_s: Optional[int]) -> None:
        subprocess.run(
            [
                zig_bin,
                "cc",
                "-target",
                "x86_64-linux-gnu.2.35",
                "-mcpu=znver2",
                flag,
                "-fno-sanitize=undefined",
                "-fno-semantic-interposition",
                "-fPIC",
                "-fno-plt",
                "-ftls-model=initial-exec",
                "-Wno-parentheses-equality",
                f"-I{include_dir}",
                "-c",
                str(c_path),
                "-o",
                str(o_path),
            ],
            check=True,
            timeout=timeout_s,
        )

    if opt_flag == "-O2":
        try:
            _run_cc("-O2", 60)
        except subprocess.TimeoutExpired:
            _run_cc("-O0", None)
    else:
        _run_cc(opt_flag, None)
    return o_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--module",
        action="append",
        required=True,
        help="Module spec: name=<name>,nso=<path>,base=<hex_va>",
    )
    parser.add_argument("--recomp-pcs", required=True, type=Path, help="Input .recomp_pcs file")
    parser.add_argument("--cache-dir", required=True, type=Path, help="Directory holding cached chunk_*.o")
    parser.add_argument("--work-dir", required=True, type=Path, help="NVMe scratch dir for shards and weakened .o")
    parser.add_argument("--output-so", required=True, type=Path, help="Destination patched shared library")
    parser.add_argument(
        "--modes",
        default="tpidr,jumptable,bitops,fpsimd",
        help="Comma-separated override modes: tpidr,jumptable,bitops,fpsimd (default: tpidr,jumptable,bitops,fpsimd)",
    )
    parser.add_argument("--zig", default="/home/deck/zig/zig", help="Path to zig compiler binary")
    parser.add_argument("--nm", default="nm", help="Path to nm binary")
    parser.add_argument("--objcopy", default="objcopy", help="Path to objcopy binary")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel compile workers (default: 4)")
    parser.add_argument("--shard-size", type=int, default=40, help="Functions per C shard (default: 40)")
    parser.add_argument(
        "--chunk-window-hours",
        type=float,
        default=2.0,
        help="Only keep cached chunks within N hours of newest mtime (default: 2.0, 0=all)",
    )
    parser.add_argument(
        "--no-override-call-pc",
        action="store_true",
        help="Skip overriding recomp_call_pc",
    )
    args = parser.parse_args(argv)

    modes = {m.strip().lower() for m in args.modes.split(",") if m.strip()}
    unknown = modes - {"tpidr", "jumptable", "bitops", "extr", "fpsimd", "fp_simd", "crypto", "dsp", "all"}
    if unknown:
        raise SystemExit(f"Unknown --modes values: {sorted(unknown)}")

    modules = [parse_module_arg(m) for m in args.module]
    all_pcs = load_recomp_pcs(args.recomp_pcs)
    print(f"[patch] Loaded {len(all_pcs)} function PCs from {args.recomp_pcs}")

    all_fn_defs: List[Tuple[str, str]] = []
    for mod in modules:
        defs = lift_module_overrides(mod, all_pcs, modes)
        print(f"[patch] {mod.name}: {len(defs)} override functions ({','.join(sorted(modes))})")
        all_fn_defs.extend(defs)

    if not all_fn_defs:
        raise SystemExit("No target functions found to override; aborting")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.work_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    chunk_objs, skipped_chunks = select_recent_chunk_objects(args.cache_dir, args.chunk_window_hours)
    print(f"[patch] Selected {len(chunk_objs)} cached chunks (skipped {len(skipped_chunks)} stale)")
    chunk_syms = scan_defined_global_symbols(chunk_objs, nm_bin=args.nm)
    all_cached_syms: Set[str] = set()
    for syms in chunk_syms.values():
        all_cached_syms.update(syms)

    need_tpidr_el0 = "recomp_tpidr_el0" not in all_cached_syms
    emit_call_pc = (not args.no_override_call_pc) and ("recomp_lookup_fn" in all_cached_syms)
    include_dir = REPO_ROOT / "native_runner" / "include"
    compile_tasks: List[Tuple[str, Path, Path, Path]] = []

    if need_tpidr_el0:
        print("[patch] Defining missing TLS global recomp_tpidr_el0")
        g_c = shard_dir / "override_globals.c"
        g_o = shard_dir / "override_globals_opt.o"
        _write_text_if_changed(g_c, build_override_globals_c(True, False))
        compile_tasks.append((args.zig, include_dir, g_c, g_o))

    if emit_call_pc:
        dispatch_pcs = [pc for pc in all_pcs if f"recomp_fn_{pc:010X}" in all_cached_syms]
        print(
            f"[patch] Including O(1) dispatch override "
            f"({len(dispatch_pcs)} PCs: recomp_lookup_fn + recomp_call_pc)"
        )
        d_c = shard_dir / "override_dispatch.c"
        d_o = shard_dir / "override_dispatch_opt.o"
        _write_text_if_changed(d_c, build_override_dispatch_c(dispatch_pcs))
        compile_tasks.append((args.zig, include_dir, d_c, d_o))

    for shard_idx, off in enumerate(range(0, len(all_fn_defs), args.shard_size)):
        batch = all_fn_defs[off : off + args.shard_size]
        c_path = shard_dir / f"override_{shard_idx:03d}.c"
        o_path = shard_dir / f"override_{shard_idx:03d}_opt.o"
        _write_text_if_changed(c_path, build_shard_c_source(batch))
        compile_tasks.append((args.zig, include_dir, c_path, o_path))

    print(f"[patch] Compiling {len(compile_tasks)} shards with -j{args.jobs}...")
    override_objs: List[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for o_path in pool.map(_compile_shard, compile_tasks):
            override_objs.append(o_path)

    override_syms = {sym for sym, _ in all_fn_defs}
    if emit_call_pc:
        override_syms.add("recomp_call_pc")
        override_syms.add("recomp_lookup_fn")

    link_chunks, weakened_count = weaken_colliding_objects(
        chunk_objs,
        chunk_syms,
        override_syms,
        args.work_dir / "weak_chunks",
        objcopy_bin=args.objcopy,
    )
    print(f"[patch] Renamed colliding symbols in {weakened_count}/{len(chunk_objs)} cached chunks")

    args.output_so.parent.mkdir(parents=True, exist_ok=True)
    print(f"[patch] Linking {args.output_so}...")
    subprocess.run(
        [
            args.zig,
            "cc",
            "-target",
            "x86_64-linux-gnu.2.35",
            "-mcpu=znver2",
            "-shared",
            "-Wl,-Bsymbolic",
            "-o",
            str(args.output_so),
            *[str(p) for p in link_chunks],
            *[str(p) for p in override_objs],
            "-lm",
        ],
        check=True,
    )

    dst_pcs = args.output_so.with_suffix(".recomp_pcs")
    if args.recomp_pcs.resolve() != dst_pcs.resolve():
        shutil.copy2(args.recomp_pcs, dst_pcs)

    patched_trampolines = patch_override_trampolines(args.output_so, nm_bin=args.nm)
    print(f"[patch] Patched {len(patched_trampolines)} intra-chunk override trampolines")

    patched_ubsan = patch_ubsan_handlers(args.output_so, nm_bin=args.nm)
    print(f"[patch] UBSan handlers disarmed: {len(patched_ubsan)} ({', '.join(patched_ubsan)})")
    print(f"[patch] Done: {args.output_so} ({args.output_so.stat().st_size / (1024 * 1024):.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
