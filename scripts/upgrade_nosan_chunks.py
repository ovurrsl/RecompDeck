#!/usr/bin/env python3
"""Replace unoptimized `_nosan.o` base chunks without rebuilding `-O3` chunks.

Collects all `recomp_fn_<PC>` symbols from `*_nosan.o` objects in `--cache-dir`,
re-lifts only those functions from the input NSOs using the current lifter
(`_rv` and `_tpidr` local caching), compiles them in <= 1.5 MB shards with
`-O2 -fno-sanitize=undefined -fno-semantic-interposition -ftls-model=initial-exec`
(keeping `-O0` only for isolated single functions > 2.5 MB), emits the O(1)
cached dispatch TU and any TLS/entry globals previously owned by `_nosan.o`,
and links only the retained `-O3` chunks plus the newly compiled shards.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "py_modules"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from a64_lifter import GUEST_TLS_BASE  # noqa: E402
from patch_libgame_overrides import (  # noqa: E402
    _compile_shard,
    _write_text_if_changed,
    build_override_dispatch_c,
    build_shard_c_source,
    lift_selected_pcs_for_module,
    load_recomp_pcs,
    parse_module_arg,
    partition_fn_defs_by_bytes,
    patch_override_trampolines,
    patch_ubsan_handlers,
    scan_defined_global_symbols,
    select_recent_chunk_objects,
    weaken_colliding_objects,
)

_VALID_OVERRIDE_MODES = {"tpidr", "jumptable", "bitops", "extr", "fpsimd", "fp_simd", "crypto", "dsp", "all"}


def extract_recomp_pcs_from_symbol_map(sym_map: Dict[Path, Set[str]]) -> List[int]:
    """Extract sorted unique guest PCs from `recomp_fn_<HEX>` symbol sets."""
    pcs: Set[int] = set()
    for syms in sym_map.values():
        for sym in syms:
            if sym.startswith("recomp_fn_"):
                try:
                    pcs.add(int(sym[10:], 16))
                except ValueError:
                    continue
    return sorted(pcs)


def build_upgrade_globals_c(
    *,
    emit_tpidr_el0: bool,
    emit_vregs: bool,
    emit_xregs: bool,
    entry_pc: Optional[int],
) -> str:
    """Emit TLS runtime globals and/or `recomp_module_entry` missing after dropping `_nosan.o`."""
    lines = [
        '#include "recomp_host_api.h"',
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
    if emit_xregs:
        lines.append("__thread uint64_t recomp_xaddr = ~0ULL, recomp_xval;")
    if emit_tpidr_el0:
        lines.append(f"__thread uint64_t recomp_tpidr_el0 = 0x{GUEST_TLS_BASE:X}ULL;")
    elif entry_pc is not None:
        lines.append("extern __thread uint64_t recomp_tpidr_el0;")
    if emit_vregs:
        lines.append("__thread recomp_vreg_t recomp_v[32];")
    elif entry_pc is not None:
        lines.append("extern __thread recomp_vreg_t recomp_v[32];")
    if entry_pc is not None:
        lines.extend([
            "",
            f"uint64_t recomp_fn_{entry_pc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);",
            "#ifdef _WIN32",
            "__declspec(dllexport)",
            "#endif",
            "int recomp_module_entry(const RecompHostAPI_v1 *api) {",
            "  if (!api || api->abi_version != RECOMP_HOST_ABI_VERSION_1 || !api->guest_base) return -1;",
            "  uint64_t init_x[32] = {0};",
            "  memset(recomp_v, 0, sizeof(recomp_v));",
            f"  recomp_tpidr_el0 = 0x{GUEST_TLS_BASE:X}ULL;",
            "  uint64_t sp = 0x70200000ULL - 0x100ULL;",
            f"  return (int)recomp_fn_{entry_pc:010X}(api, init_x, sp);",
            "}",
        ])
    return "\n".join(lines) + "\n"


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
        "--override-modes",
        default="tpidr,jumptable,bitops,fpsimd",
        help="Override modes to also refresh on kept -O3 chunks (default: tpidr,jumptable,bitops,fpsimd; empty to skip)",
    )
    parser.add_argument("--zig", default="/home/deck/zig/zig", help="Path to zig compiler binary")
    parser.add_argument("--nm", default="nm", help="Path to nm binary")
    parser.add_argument("--objcopy", default="objcopy", help="Path to objcopy binary")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel compile workers (default: 4)")
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=1_500_000,
        help="Maximum C source bytes per non-oversized shard (default: 1500000)",
    )
    parser.add_argument(
        "--chunk-window-hours",
        type=float,
        default=0.0,
        help="Only keep cached chunks within N hours of newest mtime (default: 0=all)",
    )
    parser.add_argument("--no-override-call-pc", action="store_true", help="Skip emitting O(1) dispatch TU")
    args = parser.parse_args(argv)

    override_modes = {m.strip().lower() for m in args.override_modes.split(",") if m.strip()}
    unknown = override_modes - _VALID_OVERRIDE_MODES
    if unknown:
        raise SystemExit(f"Unknown --override-modes values: {sorted(unknown)}")

    modules = [parse_module_arg(m) for m in args.module]
    all_pcs = load_recomp_pcs(args.recomp_pcs)
    print(f"[upgrade] Loaded {len(all_pcs)} function PCs from {args.recomp_pcs}")

    chunk_objs, skipped_chunks = select_recent_chunk_objects(args.cache_dir, args.chunk_window_hours)
    nosan_chunks = [p for p in chunk_objs if p.name.endswith("_nosan.o")]
    kept_chunks = [p for p in chunk_objs if not p.name.endswith("_nosan.o")]
    print(
        f"[upgrade] Cached chunks: {len(chunk_objs)} total "
        f"({len(nosan_chunks)} _nosan.o to replace, {len(kept_chunks)} -O3 kept, {len(skipped_chunks)} stale)"
    )

    nosan_syms = scan_defined_global_symbols(nosan_chunks, nm_bin=args.nm)
    nosan_pcs = extract_recomp_pcs_from_symbol_map(nosan_syms)
    nosan_pc_set = set(nosan_pcs)
    kept_syms_by_obj = scan_defined_global_symbols(kept_chunks, nm_bin=args.nm)
    kept_syms: Set[str] = set()
    for syms in kept_syms_by_obj.values():
        kept_syms.update(syms)

    upgraded_defs: List[Tuple[str, str]] = []
    override_defs: List[Tuple[str, str]] = []
    for mod in modules:
        if nosan_pcs:
            defs = lift_selected_pcs_for_module(
                mod, all_pcs, selected_pcs=nosan_pcs, include_jumptables=True
            )
            print(f"[upgrade] {mod.name}: re-lifted {len(defs)} _nosan functions")
            upgraded_defs.extend(defs)
        if override_modes:
            ov_defs = lift_selected_pcs_for_module(
                mod,
                all_pcs,
                selected_pcs=None,
                modes=override_modes,
                include_jumptables=("jumptable" in override_modes),
                exclude_pcs=nosan_pc_set,
            )
            print(f"[upgrade] {mod.name}: {len(ov_defs)} kept-chunk overrides ({','.join(sorted(override_modes))})")
            override_defs.extend(ov_defs)

    all_fn_defs = upgraded_defs + override_defs
    if not all_fn_defs:
        raise SystemExit("No target functions found to upgrade or override; aborting")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.work_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    include_dir = REPO_ROOT / "native_runner" / "include"
    compile_tasks: List[Tuple[str, Path, Path, Path]] = []

    need_tpidr = "recomp_tpidr_el0" not in kept_syms
    need_vregs = "recomp_v" not in kept_syms
    need_xregs = ("recomp_xaddr" not in kept_syms) or ("recomp_xval" not in kept_syms)
    need_entry = "recomp_module_entry" not in kept_syms
    if need_tpidr or need_vregs or need_xregs or need_entry:
        g_c = shard_dir / "upgrade_globals.c"
        g_o = shard_dir / "upgrade_globals_opt.o"
        entry_pc = min(all_pcs) if (need_entry and all_pcs) else None
        _write_text_if_changed(
            g_c,
            build_upgrade_globals_c(
                emit_tpidr_el0=need_tpidr,
                emit_vregs=need_vregs,
                emit_xregs=need_xregs,
                entry_pc=entry_pc,
            ),
        )
        compile_tasks.append((args.zig, include_dir, g_c, g_o))

    upgraded_sym_set = {sym for sym, _ in all_fn_defs}
    emit_dispatch = (not args.no_override_call_pc) and (
        ("recomp_lookup_fn" in kept_syms)
        or any("recomp_lookup_fn" in syms for syms in nosan_syms.values())
    )
    if emit_dispatch:
        available_syms = kept_syms | upgraded_sym_set
        dispatch_pcs = [pc for pc in all_pcs if f"recomp_fn_{pc:010X}" in available_syms]
        print(f"[upgrade] Emitting O(1) dispatch TU ({len(dispatch_pcs)} PCs: recomp_lookup_fn + recomp_call_pc)")
        d_c = shard_dir / "override_dispatch.c"
        d_o = shard_dir / "override_dispatch_opt.o"
        _write_text_if_changed(d_c, build_override_dispatch_c(dispatch_pcs))
        compile_tasks.append((args.zig, include_dir, d_c, d_o))

    batches = partition_fn_defs_by_bytes(all_fn_defs, max_shard_bytes=args.max_shard_bytes)
    for shard_idx, batch in enumerate(batches):
        c_path = shard_dir / f"upgrade_{shard_idx:03d}.c"
        o_path = shard_dir / f"upgrade_{shard_idx:03d}_opt.o"
        _write_text_if_changed(c_path, build_shard_c_source(batch))
        compile_tasks.append((args.zig, include_dir, c_path, o_path))

    print(f"[upgrade] Compiling {len(compile_tasks)} TUs ({len(batches)} byte-bounded shards) with -j{args.jobs}...")
    upgrade_objs: List[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for o_path in pool.map(_compile_shard, compile_tasks):
            upgrade_objs.append(o_path)

    weaken_syms = {sym for sym, _ in override_defs}
    if emit_dispatch:
        weaken_syms.update(("recomp_call_pc", "recomp_lookup_fn"))
    for sym, needed in (
        ("recomp_tpidr_el0", need_tpidr),
        ("recomp_v", need_vregs),
        ("recomp_xaddr", need_xregs),
        ("recomp_xval", need_xregs),
        ("recomp_module_entry", need_entry),
    ):
        if needed:
            weaken_syms.add(sym)

    link_chunks, weakened_count = weaken_colliding_objects(
        kept_chunks,
        kept_syms_by_obj,
        weaken_syms,
        args.work_dir / "weak_chunks",
        objcopy_bin=args.objcopy,
    )
    print(f"[upgrade] Weakened colliding symbols in {weakened_count}/{len(kept_chunks)} kept chunks")

    args.output_so.parent.mkdir(parents=True, exist_ok=True)
    print(f"[upgrade] Linking {args.output_so}...")
    import subprocess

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
            *[str(p) for p in upgrade_objs],
            "-lm",
        ],
        check=True,
    )

    dst_pcs = args.output_so.with_suffix(".recomp_pcs")
    if args.recomp_pcs.resolve() != dst_pcs.resolve():
        shutil.copy2(args.recomp_pcs, dst_pcs)

    patched_trampolines = patch_override_trampolines(args.output_so, nm_bin=args.nm)
    print(f"[upgrade] Patched {len(patched_trampolines)} intra-chunk override trampolines")

    patched_ubsan = patch_ubsan_handlers(args.output_so, nm_bin=args.nm)
    print(f"[upgrade] UBSan handlers disarmed: {len(patched_ubsan)} ({', '.join(patched_ubsan)})")
    print(f"[upgrade] Done: {args.output_so} ({args.output_so.stat().st_size / (1024 * 1024):.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
