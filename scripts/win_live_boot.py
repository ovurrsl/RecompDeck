#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Native Windows build, segment/relocation prep, and live-boot launcher."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from py_modules.compiler_pipeline import (  # noqa: E402
    ModuleBuildSpec,
    TitlePackage,
    build_multi_module_to_libgame,
)
from py_modules.nso_rtld import (  # noqa: E402
    R_AARCH64_ABS64,
    R_AARCH64_GLOB_DAT,
    R_AARCH64_JUMP_SLOT,
    build_exact_rdpa_patches,
    parse_mod0_elf_info,
)
from py_modules.nsp_vfs import (  # noqa: E402
    VfsFileSlice,
    extract_nso_data,
    extract_nso_rodata,
    extract_nso_text,
)

MAIN_BASE = 0x7100000000
MODULE_LAYOUT = (
    ("main", MAIN_BASE),
    ("sdk", 0x7200000000),
    ("subsdk0", 0x7300000000),
)
# Dependency init order: sdk -> subsdk0 -> main
INIT_ORDER = ("sdk", "subsdk0", "main")
DEFAULT_TITLE_ID = "01007EF00011E000"


def _local_appdata_dir() -> Path:
    val = os.environ.get("LOCALAPPDATA", "")
    if val:
        return Path(val)
    return Path.home() / "AppData" / "Local"


def _log(msg: str) -> None:
    print(f"[win-live-boot] {msg}")


def resolve_zig_bin(cli_zig: Optional[str]) -> Optional[Path]:
    """Discover zig.exe: --zig -> RECOMPDECK_ZIG_BIN -> %LOCALAPPDATA%\\RecompDeck-tools\\zig\\zig.exe -> PATH."""
    if cli_zig:
        p = Path(cli_zig)
        if p.is_file():
            return p
        raise SystemExit(f"error: --zig binary not found: {p}")

    env_zig = os.environ.get("RECOMPDECK_ZIG_BIN", "").strip()
    if env_zig:
        p = Path(env_zig)
        if p.is_file():
            return p

    portable = _local_appdata_dir() / "RecompDeck-tools" / "zig" / "zig.exe"
    if portable.is_file():
        return portable

    which_zig = shutil.which("zig")
    if which_zig:
        return Path(which_zig)
    return None


def resolve_sdl3_dll(cli_sdl3: Optional[str], game_dir: Optional[Path]) -> Optional[Path]:
    """Discover SDL3.dll: --sdl3 -> RECOMPDECK_SDL3_PATH -> <game-dir>/../SDL3.dll -> <repo>/native_runner/SDL3.dll."""
    if cli_sdl3:
        p = Path(cli_sdl3)
        if p.is_file():
            return p
        raise SystemExit(f"error: --sdl3 DLL not found: {p}")

    env_sdl3 = os.environ.get("RECOMPDECK_SDL3_PATH", "").strip()
    if env_sdl3:
        p = Path(env_sdl3)
        if p.is_file():
            return p

    candidates: List[Path] = []
    if game_dir is not None:
        candidates.append(game_dir.parent / "SDL3.dll")
    candidates.append(REPO_DIR / "native_runner" / "SDL3.dll")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def auto_discover_game_dir() -> Optional[Path]:
    candidates = [
        REPO_DIR / "extracted",
        _local_appdata_dir() / "RecompDeck-game" / "extracted",
        Path.home() / "recomp_game" / "extracted",
    ]
    for cand in candidates:
        if (cand / "exefs" / "main").is_file() or (cand / "main").is_file():
            return cand
    return None


def resolve_exefs_and_romfs(game_dir: Path) -> Tuple[Path, Path]:
    if (game_dir / "exefs" / "main").is_file():
        return game_dir / "exefs", game_dir / "romfs"
    if (game_dir / "main").is_file():
        romfs_dir = (game_dir / "romfs") if (game_dir / "romfs").is_dir() else (game_dir.parent / "romfs")
        return game_dir, romfs_dir
    raise SystemExit(f"error: '{game_dir}' does not contain exefs/main or main")


def _write_if_changed(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    path.write_bytes(data)


def _stage_module_dir(work_dir: Path, mod_name: str, src_nso: Path) -> Path:
    stage_dir = work_dir / "exefs_staging" / mod_name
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


_HORIZON_INIT_PREFIX = (
    "_init_libc0",
    "nnosInitialize",
    "_init_libc1",
    "nninitInitializeSdkModule",
    "nninitStartup",
    "_init_libc2",
)
_HORIZON_START_SYMS = frozenset((*_HORIZON_INIT_PREFIX, "nnMain"))


def _collect_extra_starts(mod_info, data_bytes: bytes, ti, base: int) -> List[int]:
    starts = set()
    if mod_info.init_pc and 0 < mod_info.init_pc < ti.text_size:
        starts.add(base + mod_info.init_pc)
    for sym in mod_info.syms:
        if sym.shndx != 0 and 0 < sym.value < ti.text_size and (sym.value % 4) == 0:
            sym_type = sym.info & 0x0F
            if sym_type == 2 or (sym_type == 0 and sym.name in _HORIZON_START_SYMS):
                starts.add(base + sym.value)
    for r_off, r_type, _sym_idx, _addend in mod_info.rela_entries:
        if r_type in (R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
            rel = r_off - ti.data_mem_offset
            if 0 <= rel and rel + 8 <= len(data_bytes):
                (val,) = struct.unpack_from("<Q", data_bytes, rel)
                if 0 < val < ti.text_size and (val % 4) == 0:
                    starts.add(base + val)
    return sorted(starts)


def _collect_exported_symbols(
    mod0_by_name: Dict[str, Tuple[int, object]],
) -> Dict[str, int]:
    """Collect exported symbol VAs across loaded modules (strong > weak > local)."""
    ordered_names = [name for name, _ in MODULE_LAYOUT if name in mod0_by_name]
    for name in mod0_by_name:
        if name not in ordered_names:
            ordered_names.append(name)

    strong: Dict[str, int] = {}
    weak: Dict[str, int] = {}
    local: Dict[str, int] = {}
    for mod_name in ordered_names:
        base_va, mod0 = mod0_by_name[mod_name]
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


def _collect_init_arrays(
    mod0_by_name: Dict[str, Tuple[int, object]],
) -> List[Dict[str, object]]:
    """Collect DT_INIT_ARRAY descriptors only for modules without DT_INIT."""
    init_arrays: List[Dict[str, object]] = []
    for name in INIT_ORDER:
        if name not in mod0_by_name:
            continue
        base_va, mod0 = mod0_by_name[name]
        if getattr(mod0, "init_pc", 0):
            continue
        arr_off, arr_sz = mod0.init_array
        if arr_off > 0 and arr_sz >= 8:
            init_arrays.append(
                {
                    "module": name,
                    "va_hex": f"0x{base_va + arr_off:X}",
                    "count": arr_sz // 8,
                }
            )
    return init_arrays


def _build_entry_offs(
    mod0_by_name: Dict[str, Tuple[int, object]],
    exported_syms: Dict[str, int],
    init_arrays: Sequence[Dict[str, object]],
) -> List[str]:
    """Build Horizon nn::init::Start entry sequence when available, else DT_INIT fallback."""
    if "nnosInitialize" in exported_syms and "nnMain" in exported_syms:
        entry_offs: List[str] = []
        for sym_name in _HORIZON_INIT_PREFIX:
            va = exported_syms.get(sym_name)
            if va:
                entry_offs.append(f"va:0x{va:X}")
        for name in INIT_ORDER:
            if name not in mod0_by_name:
                continue
            base_va, mod0 = mod0_by_name[name]
            if mod0.init_pc:
                entry_offs.append(f"va:0x{base_va + mod0.init_pc:X}")
        if init_arrays:
            entry_offs.append("init_arrays")
        entry_offs.append(f"va:0x{exported_syms['nnMain']:X}")
        return entry_offs

    entry_offs = []
    for name in INIT_ORDER:
        if name not in mod0_by_name:
            continue
        base_va, mod0 = mod0_by_name[name]
        if mod0.init_pc:
            entry_offs.append(f"0x{(base_va - MAIN_BASE) + mod0.init_pc:X}")
    return entry_offs


def build_runner_launch_cmd(
    runner_exe: Path,
    title_id: str,
    output_dll: Path,
    patches_path: Path,
    manifest: Dict[str, object],
    save_dir: Path,
    headless: bool,
) -> List[str]:
    """Build the deck-recomp-runner.exe command line from the segments manifest."""
    cmd = [
        str(runner_exe),
        "--title-id",
        title_id,
        "--lib",
        str(output_dll),
        "--patches",
        str(patches_path),
    ]
    for item in manifest.get("loads", []):
        cmd.extend(["--load", f"{item['path']}@{item['va_hex']}"])
    for item in manifest.get("init_arrays", []):
        cmd.extend(["--init-array", f"{item['va_hex']}:{item['count']}"])

    romfs_resolved = manifest.get("romfs_dir")
    if isinstance(romfs_resolved, str) and Path(romfs_resolved).is_dir():
        cmd.extend(["--romfs", romfs_resolved])
    else:
        _log("warning: romfs directory not found; launching without --romfs")

    cmd.extend(["--save-dir", str(save_dir)])
    if not headless:
        cmd.append("--windowed")
    return cmd


def ensure_win_runner_built(
    runner_exe: Path,
    zig_bin: Optional[Path],
    sdl3_path: Optional[Path],
    rebuild: bool,
) -> None:
    if runner_exe.is_file() and not rebuild:
        return
    build_script = REPO_DIR / "scripts" / "build_win_runner.py"
    if not build_script.is_file():
        raise SystemExit(
            f"error: {runner_exe} missing and build helper {build_script} not found"
        )
    cmd = [sys.executable, str(build_script)]
    if zig_bin is not None:
        cmd.extend(["--zig", str(zig_bin)])
    if sdl3_path is not None:
        cmd.extend(["--sdl3", str(sdl3_path)])
    _log(f"Building {runner_exe.name} via {build_script.name}...")
    subprocess.run(cmd, cwd=str(REPO_DIR), check=True)


def prepare_and_build_modules(
    exefs_dir: Path,
    romfs_dir: Path,
    work_dir: Path,
    cache_dir: Path,
    title_id: str,
    zig_bin: Path,
    jobs: int,
    force_rebuild: bool,
    keep_cache: bool,
) -> Tuple[Path, Path, Dict[str, object]]:
    """Extract NSO segments, resolve RDPA relocations, write manifest, and compile libgame_multi.dll."""
    loads: List[Dict[str, str]] = []
    modules_meta: List[Dict[str, str]] = []
    mod0_by_name: Dict[str, Tuple[int, object]] = {}
    mod0_list = []
    build_specs: List[ModuleBuildSpec] = []
    latest_nso_mtime = 0.0

    for mod_name, base_va in MODULE_LAYOUT:
        nso_path = exefs_dir / mod_name
        if not nso_path.is_file():
            if mod_name == "main":
                raise SystemExit(f"error: required module missing: {nso_path}")
            continue

        latest_nso_mtime = max(latest_nso_mtime, nso_path.stat().st_mtime)
        sl = VfsFileSlice(nso_path, mod_name, 0, nso_path.stat().st_size)
        ti, text_bytes = extract_nso_text(sl)
        _ri, rodata_bytes = extract_nso_rodata(sl)
        _di, data_bytes = extract_nso_data(sl)

        seg_dir = work_dir / f"segments_{mod_name}"
        if rodata_bytes:
            ro_path = seg_dir / "rodata.bin"
            _write_if_changed(ro_path, rodata_bytes)
            loads.append({"path": str(ro_path), "va_hex": f"0x{base_va + ti.rodata_mem_offset:X}"})
        if data_bytes:
            da_path = seg_dir / "data.bin"
            _write_if_changed(da_path, data_bytes)
            loads.append({"path": str(da_path), "va_hex": f"0x{base_va + ti.data_mem_offset:X}"})

        mod0 = parse_mod0_elf_info(
            text_bytes,
            rodata_bytes,
            data_bytes,
            ti.rodata_mem_offset,
            ti.data_mem_offset,
            base=base_va,
        )
        mod0_by_name[mod_name] = (base_va, mod0)
        mod0_list.append(mod0)
        modules_meta.append({"name": mod_name, "nso": str(nso_path), "base_hex": f"0x{base_va:X}"})

        staged_dir = _stage_module_dir(work_dir, mod_name, nso_path)
        pkg_id = title_id if mod_name == "main" else mod_name
        extra_starts = _collect_extra_starts(mod0, data_bytes, ti, base_va)
        build_specs.append(
            ModuleBuildSpec(
                pkg=TitlePackage(title_id=pkg_id, base_path=staged_dir),
                text_base=base_va,
                extra_starts_extra=extra_starts,
            )
        )
        _log(
            f"[prep] {mod_name}: text=0x{len(text_bytes):X} rodata=0x{len(rodata_bytes):X} "
            f"data=0x{len(data_bytes):X} init_pc=0x{mod0.init_pc:X}"
        )

    rdpa_blob, rdpa_stats = build_exact_rdpa_patches(mod0_list)
    patches_path = work_dir / "patches.bin"
    _write_if_changed(patches_path, rdpa_blob)
    _log(f"[prep] patches.bin: {rdpa_stats}")

    exported_syms = _collect_exported_symbols(mod0_by_name)
    init_arrays = _collect_init_arrays(mod0_by_name)
    entry_offs = _build_entry_offs(mod0_by_name, exported_syms, init_arrays)

    manifest: Dict[str, object] = {
        "title_id": title_id,
        "loads": loads,
        "modules": modules_meta,
        "init_arrays": init_arrays,
        "entry_offs": ",".join(entry_offs),
        "romfs_dir": str(romfs_dir.resolve()) if romfs_dir.is_dir() else None,
    }
    manifest_path = work_dir / "segments_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    output_dll = work_dir / "libgame_multi.dll"
    output_pcs = output_dll.with_suffix(".recomp_pcs")
    include_dir = REPO_DIR / "native_runner" / "include"

    need_build = force_rebuild or not output_dll.is_file() or not output_pcs.is_file()
    if not need_build and output_dll.stat().st_mtime < latest_nso_mtime:
        need_build = True

    if need_build:
        _log(f"Compiling multi-module {output_dll.name} (cache={cache_dir / title_id})...")
        asyncio.run(
            build_multi_module_to_libgame(
                specs=build_specs,
                work_dir=work_dir / "pipeline_work",
                cache_dir=cache_dir,
                output_so=output_dll,
                include_dir=include_dir,
                zig_bin=zig_bin,
                keep_obj_cache=keep_cache,
                max_workers=max(1, jobs),
            )
        )
    else:
        _log(f"Reusing up-to-date {output_dll}")

    return output_dll, patches_path, manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RecompDeck Windows PE DLL build, NSO relocation prep, and live-boot launcher."
    )
    parser.add_argument(
        "--game-dir",
        "--extracted-dir",
        dest="game_dir",
        default=os.environ.get("RECOMPDECK_GAME_DIR", ""),
        help="Extracted title root (with exefs/ + romfs/) or env RECOMPDECK_GAME_DIR",
    )
    parser.add_argument(
        "--work-dir",
        default=os.environ.get("RECOMPDECK_WORK_DIR", str(_local_appdata_dir() / "RecompDeck-work")),
        help="Working directory (default: %%LOCALAPPDATA%%\\RecompDeck-work)",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("RECOMPDECK_CACHE_DIR", ""),
        help="Object chunk cache (default: <work-dir>/cache)",
    )
    parser.add_argument(
        "--save-dir",
        default=os.environ.get("RECOMPDECK_SAVE_DIR", ""),
        help="Save directory (default: %%LOCALAPPDATA%%\\RecompDeck-saves\\<title-id>)",
    )
    parser.add_argument(
        "--title-id",
        default=os.environ.get("RECOMPDECK_TITLE_ID", DEFAULT_TITLE_ID),
        help=f"Title ID hex string (default: {DEFAULT_TITLE_ID})",
    )
    parser.add_argument("--zig", default=None, help="Path to zig.exe compiler binary")
    parser.add_argument("--sdl3", default=None, help="Path to SDL3.dll")
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 4,
        help="Parallel compile jobs (default: CPU count)",
    )
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of runner and libgame_multi.dll")
    parser.add_argument("--no-cache", action="store_true", help="Disable object chunk cache")
    parser.add_argument("--build-only", action="store_true", help="Build runner, segments, patches.bin, and DLL only")
    parser.add_argument("--headless", action="store_true", help="Run without windowed display (RECOMPDECK_HEADLESS=1)")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved paths and actions without building/running")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    game_dir_str = args.game_dir.strip()
    game_dir = Path(game_dir_str) if game_dir_str else auto_discover_game_dir()
    if game_dir is None or not game_dir.is_dir():
        print(
            "error: extracted title directory not found.\n"
            "Pass --game-dir <path> or set RECOMPDECK_GAME_DIR to a directory with exefs/main and romfs/.",
            file=sys.stderr,
        )
        return 1

    exefs_dir, romfs_dir = resolve_exefs_and_romfs(game_dir)
    work_dir = Path(args.work_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir.strip() else (work_dir / "cache")
    title_id = args.title_id.strip() or DEFAULT_TITLE_ID
    save_dir = (
        Path(args.save_dir).resolve()
        if args.save_dir.strip()
        else (_local_appdata_dir() / "RecompDeck-saves" / title_id).resolve()
    )

    zig_bin = resolve_zig_bin(args.zig)
    sdl3_path = resolve_sdl3_dll(args.sdl3, game_dir)
    runner_exe = REPO_DIR / "native_runner" / "deck-recomp-runner.exe"
    build_runner_py = REPO_DIR / "scripts" / "build_win_runner.py"
    output_dll = work_dir / "libgame_multi.dll"

    if args.dry_run:
        _log(f"[dry-run] REPO_DIR={REPO_DIR}")
        _log(f"[dry-run] EXEFS_DIR={exefs_dir}")
        _log(f"[dry-run] ROMFS_DIR={romfs_dir}")
        _log(f"[dry-run] WORK_DIR={work_dir}")
        _log(f"[dry-run] CACHE_DIR={cache_dir}")
        _log(f"[dry-run] SAVE_DIR={save_dir}")
        _log(f"[dry-run] TITLE_ID={title_id}")
        _log(f"[dry-run] ZIG_BIN={zig_bin if zig_bin else '<not found>'}")
        _log(f"[dry-run] SDL3_DLL={sdl3_path if sdl3_path else '<not found>'}")
        _log(f"[dry-run] RUNNER_BIN={runner_exe}")
        _log(f"[dry-run] BUILD_RUNNER_SCRIPT={build_runner_py} (exists={build_runner_py.is_file()})")
        _log(f"[dry-run] OUTPUT_DLL={output_dll}")
        _log(f"[dry-run] BUILD_ONLY={int(args.build_only)} HEADLESS={int(args.headless)}")
        return 0

    if zig_bin is None:
        print(
            "error: zig.exe not found; pass --zig, set RECOMPDECK_ZIG_BIN, or install under "
            "%LOCALAPPDATA%\\RecompDeck-tools\\zig\\zig.exe",
            file=sys.stderr,
        )
        return 1

    ensure_win_runner_built(runner_exe, zig_bin, sdl3_path, rebuild=args.rebuild)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    _log(f"Preparing segments, RDPA patches.bin, and {output_dll.name} in {work_dir}...")
    output_dll, patches_path, manifest = prepare_and_build_modules(
        exefs_dir=exefs_dir,
        romfs_dir=romfs_dir,
        work_dir=work_dir,
        cache_dir=cache_dir,
        title_id=title_id,
        zig_bin=zig_bin,
        jobs=args.jobs,
        force_rebuild=args.rebuild,
        keep_cache=not args.no_cache,
    )

    if args.build_only:
        _log("Build complete (--build-only):")
        _log(f"  Runner:   {runner_exe}")
        _log(f"  Library:  {output_dll}")
        _log(f"  Patches:  {patches_path}")
        _log(f"  Manifest: {work_dir / 'segments_manifest.json'}")
        return 0

    save_dir.mkdir(parents=True, exist_ok=True)
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("RECOMPDECK_DATA_DIR", str(data_dir))
    env.setdefault("RECOMPDECK_BLACKBOX_PATH", str(work_dir / "blackbox.shm"))
    env["RECOMPDECK_SAVE_DIR"] = str(save_dir)
    entry_offs_str = str(manifest.get("entry_offs") or "")
    if entry_offs_str and not env.get("RECOMPDECK_ENTRY_OFF"):
        env["RECOMPDECK_ENTRY_OFF"] = entry_offs_str
    if sdl3_path is not None:
        if args.sdl3:
            env["RECOMPDECK_SDL3_PATH"] = str(sdl3_path)
        else:
            env.setdefault("RECOMPDECK_SDL3_PATH", str(sdl3_path))

    if args.headless:
        env["RECOMPDECK_HEADLESS"] = "1"
    cmd = build_runner_launch_cmd(
        runner_exe=runner_exe,
        title_id=title_id,
        output_dll=output_dll,
        patches_path=patches_path,
        manifest=manifest,
        save_dir=save_dir,
        headless=args.headless,
    )

    _log(f"Launching {runner_exe} (title={title_id}, save={save_dir})...")
    proc = subprocess.run(cmd, env=env)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
