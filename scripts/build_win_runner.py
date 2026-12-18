#!/usr/bin/env python3
"""Build native_runner/deck-recomp-runner.exe natively on Windows via Zig."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_RUNNER_DIR = REPO_ROOT / "native_runner"
DEFAULT_OUT_EXE = NATIVE_RUNNER_DIR / "deck-recomp-runner.exe"
OBJ_DIR = NATIVE_RUNNER_DIR / "build_obj_win"

FIRST_PARTY_CSRCS = [
    "src/main.c",
    "src/blackbox_shm.c",
    "src/dual_unwinder.c",
    "src/atomic_save.c",
    "src/open_sysdata.c",
    "src/nvdec_vaapi.c",
    "src/uma_memory.c",
    "src/hle_kernel.c",
    "src/hle/hle_mem.c",
    "src/hle/hle_svc_am.c",
    "src/hle/hle_svc_fs.c",
    "src/hle/hle_svc_sys.c",
    "src/hle/hle_svc_vi.c",
    "src/hle/hle_svc_nvdrv.c",
    "src/hle/hle_svc_media.c",
    "gpu_edenvk/gpu_edenvk.c",
    "deck_hw/lra_haptics.c",
    "deck_hw/dock_monitor.c",
    "deck_hw/deck_input.c",
    "deck_hw/deck_audio_out.c",
    "deck_hw/virtual_clock.c",
    "deck_hw/swkbd_osk.c",
]

THIRD_PARTY_CSRCS = [
    "third_party/volk/volk.c",
    "third_party/miniaudio/miniaudio_impl.c",
]

FIRST_PARTY_CXXSRCS = [
    "gpu_edenvk/edenvk_vma_sirit.cpp",
    "gpu_edenvk/edenvk_maxwell_recomp.cpp",
    "gpu_edenvk/edenvk_maxwell_gpu.cpp",
]

SIRIT_CXXSRCS = [
    "third_party/sirit/src/sirit.cpp",
    "third_party/sirit/src/stream.cpp",
    "third_party/sirit/src/instructions/annotation.cpp",
    "third_party/sirit/src/instructions/arithmetic.cpp",
    "third_party/sirit/src/instructions/atomic.cpp",
    "third_party/sirit/src/instructions/barrier.cpp",
    "third_party/sirit/src/instructions/bit.cpp",
    "third_party/sirit/src/instructions/constant.cpp",
    "third_party/sirit/src/instructions/conversion.cpp",
    "third_party/sirit/src/instructions/debug.cpp",
    "third_party/sirit/src/instructions/derivatives.cpp",
    "third_party/sirit/src/instructions/extension.cpp",
    "third_party/sirit/src/instructions/flow.cpp",
    "third_party/sirit/src/instructions/function.cpp",
    "third_party/sirit/src/instructions/group.cpp",
    "third_party/sirit/src/instructions/image.cpp",
    "third_party/sirit/src/instructions/logical.cpp",
    "third_party/sirit/src/instructions/memory.cpp",
    "third_party/sirit/src/instructions/misc.cpp",
    "third_party/sirit/src/instructions/type.cpp",
]

SHADER_RECOMP_DIRS = [
    "third_party/shader_recompiler/backend/spirv",
    "third_party/shader_recompiler/frontend/ir",
    "third_party/shader_recompiler/frontend/maxwell",
    "third_party/shader_recompiler/frontend/maxwell/translate",
    "third_party/shader_recompiler/frontend/maxwell/translate/impl",
    "third_party/shader_recompiler/ir_opt",
]


def discover_zig(explicit: Optional[str] = None) -> Path:
    """Resolve zig executable from --zig, RECOMPDECK_ZIG_BIN, %LOCALAPPDATA%, or PATH."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_zig = os.environ.get("RECOMPDECK_ZIG_BIN")
    if env_zig:
        candidates.append(Path(env_zig))
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "RecompDeck-tools" / "zig" / "zig.exe")
    which_zig = shutil.which("zig")
    if which_zig:
        candidates.append(Path(which_zig))

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Unable to locate zig.exe (checked --zig, RECOMPDECK_ZIG_BIN, "
        "%LOCALAPPDATA%\\RecompDeck-tools\\zig\\zig.exe, and PATH)"
    )


def gather_third_party_cxxsrcs() -> List[str]:
    srcs = list(SIRIT_CXXSRCS)
    for rel_dir in SHADER_RECOMP_DIRS:
        d = NATIVE_RUNNER_DIR / rel_dir
        if d.is_dir():
            for p in sorted(d.glob("*.cpp")):
                srcs.append(p.relative_to(NATIVE_RUNNER_DIR).as_posix())
    return srcs


def latest_header_mtime(paths: Iterable[Path]) -> float:
    newest = 0.0
    for root in paths:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix in (".h", ".hpp") and p.is_file():
                mt = p.stat().st_mtime
                if mt > newest:
                    newest = mt
    return newest


def needs_rebuild(src: Path, obj: Path, dep_mtime: float, force: bool) -> bool:
    if force or not obj.is_file():
        return True
    obj_mtime = obj.stat().st_mtime
    return obj_mtime < max(src.stat().st_mtime, dep_mtime)


def compile_unit(
    cmd: Sequence[str],
    src_rel: str,
    obj_path: Path,
    verbose: bool,
) -> Tuple[str, int, str]:
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(" ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(NATIVE_RUNNER_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return src_rel, proc.returncode, proc.stdout


def build_runner(
    zig_bin: Path,
    out_exe: Path,
    sdl3_path: Optional[Path] = None,
    jobs: int = 0,
    rebuild: bool = False,
    verbose: bool = False,
) -> Path:
    if jobs <= 0:
        jobs = max(1, os.cpu_count() or 4)

    common_win_defs = [
        "-DVK_NO_PROTOTYPES",
        "-DWIN32_LEAN_AND_MEAN",
        "-DNOMINMAX",
    ]
    c_flags = [
        str(zig_bin),
        "cc",
        "-target",
        "x86_64-windows-gnu",
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        *common_win_defs,
        "-Iinclude/win32_compat",
        "-include",
        "win32_posix_shim.h",
        "-Iinclude",
        "-Ideck_hw",
        "-Igpu_edenvk",
        "-Isrc",
        "-isystem",
        "third_party",
    ]
    tp_c_flags = [
        str(zig_bin),
        "cc",
        "-target",
        "x86_64-windows-gnu",
        "-std=c99",
        "-O2",
        *common_win_defs,
        "-Ithird_party",
    ]
    cxx_flags = [
        str(zig_bin),
        "c++",
        "-target",
        "x86_64-windows-gnu",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DFMT_HEADER_ONLY",
        *common_win_defs,
        "-Iinclude/win32_compat",
        "-include",
        "win32_posix_shim.h",
        "-Iinclude",
        "-Ideck_hw",
        "-Igpu_edenvk",
        "-Isrc",
        "-isystem",
        "third_party",
        "-isystem",
        "third_party/vma",
        "-isystem",
        "third_party/sirit/include",
        "-isystem",
        "third_party/sirit/externals/SPIRV-Headers/include",
        "-isystem",
        "third_party/eden_common",
        "-isystem",
        "third_party/fmt",
        "-isystem",
        "third_party/boost",
        "-isystem",
        "third_party/xbyak",
    ]
    tp_cxx_flags = [
        str(zig_bin),
        "c++",
        "-target",
        "x86_64-windows-gnu",
        "-std=c++20",
        "-O2",
        "-fbracket-depth=1024",
        "-DFMT_HEADER_ONLY",
        *common_win_defs,
        "-Ithird_party/sirit/include",
        "-Ithird_party/sirit/src",
        "-Ithird_party/sirit/externals/SPIRV-Headers/include",
        "-isystem",
        "third_party/eden_common",
        "-isystem",
        "third_party/fmt",
        "-isystem",
        "third_party/boost",
        "-Ithird_party",
    ]

    first_party_hdr_mtime = max(
        latest_header_mtime(
            [
                NATIVE_RUNNER_DIR / "include",
                NATIVE_RUNNER_DIR / "src",
                NATIVE_RUNNER_DIR / "deck_hw",
                NATIVE_RUNNER_DIR / "gpu_edenvk",
            ]
        ),
        Path(__file__).stat().st_mtime,
    )
    miniaudio_cfg_mtime = (
        NATIVE_RUNNER_DIR / "third_party" / "miniaudio" / "miniaudio_cfg.h"
    ).stat().st_mtime

    tp_cxxsrcs = gather_third_party_cxxsrcs()
    units: List[Tuple[str, List[str], Path, float]] = []

    for rel in FIRST_PARTY_CSRCS:
        obj = OBJ_DIR / Path(rel).with_suffix(".o")
        cmd = [*c_flags, "-c", rel, "-o", obj.relative_to(NATIVE_RUNNER_DIR).as_posix()]
        units.append((rel, cmd, obj, first_party_hdr_mtime))

    for rel in THIRD_PARTY_CSRCS:
        obj = OBJ_DIR / Path(rel).with_suffix(".o")
        dep = max(miniaudio_cfg_mtime, Path(__file__).stat().st_mtime)
        cmd = [*tp_c_flags, "-c", rel, "-o", obj.relative_to(NATIVE_RUNNER_DIR).as_posix()]
        units.append((rel, cmd, obj, dep))

    for rel in FIRST_PARTY_CXXSRCS:
        obj = OBJ_DIR / Path(rel).with_suffix(".o")
        cmd = [*cxx_flags, "-c", rel, "-o", obj.relative_to(NATIVE_RUNNER_DIR).as_posix()]
        units.append((rel, cmd, obj, first_party_hdr_mtime))

    for rel in tp_cxxsrcs:
        obj = OBJ_DIR / Path(rel).with_suffix(".o")
        cmd = [*tp_cxx_flags, "-c", rel, "-o", obj.relative_to(NATIVE_RUNNER_DIR).as_posix()]
        units.append((rel, cmd, obj, Path(__file__).stat().st_mtime))

    to_compile = [
        (rel, cmd, obj)
        for rel, cmd, obj, dep in units
        if needs_rebuild(NATIVE_RUNNER_DIR / rel, obj, dep, rebuild)
    ]

    if to_compile:
        print(
            f"[build_win_runner] Compiling {len(to_compile)}/{len(units)} translation units "
            f"with {jobs} workers...",
            flush=True,
        )
        failures: List[Tuple[str, int, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [
                pool.submit(compile_unit, cmd, rel, obj, verbose)
                for rel, cmd, obj in to_compile
            ]
            for fut in concurrent.futures.as_completed(futs):
                rel, rc, out = fut.result()
                if rc != 0:
                    failures.append((rel, rc, out))
                elif out.strip() and verbose:
                    print(out.strip(), flush=True)
        if failures:
            for rel, rc, out in failures:
                sys.stderr.write(f"--- FAILED ({rc}): {rel} ---\n{out}\n")
            raise RuntimeError(f"{len(failures)} translation unit(s) failed to compile")

    OBJ_DIR.mkdir(parents=True, exist_ok=True)
    rsp_path = OBJ_DIR / "objs.rsp"
    all_objs = [obj.relative_to(NATIVE_RUNNER_DIR).as_posix() for _, _, obj, _ in units]
    rsp_path.write_text("\n".join(all_objs) + "\n", encoding="utf-8")

    out_exe.parent.mkdir(parents=True, exist_ok=True)
    link_cmd = [
        str(zig_bin),
        "c++",
        "-target",
        "x86_64-windows-gnu",
        f"@{rsp_path.relative_to(NATIVE_RUNNER_DIR).as_posix()}",
        "-o",
        str(out_exe),
        "-Wl,-s",
        "-Wl,--stack,16777216",
        "-luser32",
        "-lkernel32",
        "-lole32",
        "-lwinmm",
        "-luuid",
        "-lgdi32",
    ]
    print(f"[build_win_runner] Linking {out_exe}...", flush=True)
    if verbose:
        print(" ".join(link_cmd), flush=True)
    link_proc = subprocess.run(link_cmd, cwd=str(NATIVE_RUNNER_DIR))
    if link_proc.returncode != 0:
        raise RuntimeError(f"Linking failed with exit code {link_proc.returncode}")

    if sdl3_path is not None:
        if not sdl3_path.is_file():
            raise FileNotFoundError(f"SDL3.dll not found: {sdl3_path}")
        dst_sdl = out_exe.parent / "SDL3.dll"
        if sdl3_path.resolve() != dst_sdl.resolve():
            shutil.copy2(sdl3_path, dst_sdl)
            print(f"[build_win_runner] Copied {sdl3_path} -> {dst_sdl}", flush=True)

    return out_exe


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build native_runner on Windows x64 via Zig")
    parser.add_argument("--zig", help="Path to zig.exe")
    parser.add_argument("--sdl3", help="Optional path to SDL3.dll to copy beside the exe")
    parser.add_argument("--out", default=str(DEFAULT_OUT_EXE), help="Output executable path")
    parser.add_argument("-j", "--jobs", type=int, default=0, help="Parallel compile jobs")
    parser.add_argument("--rebuild", "--clean", action="store_true", help="Force full recompile")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print compile commands")
    args = parser.parse_args(argv)

    zig_bin = discover_zig(args.zig)
    sdl3_path = Path(args.sdl3).resolve() if args.sdl3 else None
    out_exe = Path(args.out).resolve()
    built = build_runner(
        zig_bin=zig_bin,
        out_exe=out_exe,
        sdl3_path=sdl3_path,
        jobs=args.jobs,
        rebuild=args.rebuild,
        verbose=args.verbose,
    )
    print(f"[build_win_runner] Built: {built}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
