#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# WSL2 Ubuntu/WSLg end-to-end build, segment/relocation prep, and live-boot script.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/bin:$PATH"

EXTRACTED_DIR="${RECOMPDECK_GAME_DIR:-}"
WORK_DIR="${RECOMPDECK_WORK_DIR:-$HOME/recomp_work}"
CACHE_DIR="${RECOMPDECK_CACHE_DIR:-}"
TITLE_ID="${RECOMPDECK_TITLE_ID:-01007EF00011E000}"
SAVE_DIR="${RECOMPDECK_SAVE_DIR:-}"
OVERRIDE_MODES="${RECOMPDECK_OVERRIDE_MODES:-tpidr,jumptable,bitops,fpsimd}"
ZIG_BIN="${RECOMPDECK_ZIG_BIN:-}"
JOBS="$(nproc 2>/dev/null || echo 4)"
BUILD_ONLY=0
TEST_ONLY=0
REBUILD=0
NO_CACHE=0
NO_PATCH_OVERRIDES=0
HEADLESS=0
DRY_RUN=0
EXTRA_TEST_ARGS=()

usage() {
  cat <<'EOF'
Usage: scripts/wsl_live_boot.sh [options]

Options:
  --game-dir, --extracted-dir <dir>  Extracted title root (with exefs/ + romfs/)
                                     or env RECOMPDECK_GAME_DIR
  --work-dir <dir>                   Working directory (default: $HOME/recomp_work)
  --cache-dir <dir>                  Object chunk cache (default: <work-dir>/cache)
  --save-dir <dir>                   Save directory (default: $HOME/recomp_saves/<title-id>)
  --title-id <hex>                   Title ID hex string (default: 01007EF00011E000)
  --modes <list>                     Override patch modes: all or comma-separated
                                     tpidr,jumptable,bitops,fpsimd (default: all)
  --jobs <n>                         Parallel compile jobs (default: nproc)
  --zig <path>                       Path to zig compiler binary
  --rebuild                          Force re-link of libgame_multi.so
  --no-cache                         Disable object chunk cache
  --no-patch-overrides               Skip patch_libgame_overrides.py step
  --headless                         Run without windowed display (RECOMPDECK_HEADLESS=1)
  --build-only                       Build runner, segments, patches.bin, libgame_multi.so only
  --test-only                        Run python3 -m unittest discover -s tests and exit
  --dry-run                          Print resolved paths and actions without running
  -h, --help                         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --game-dir|--extracted-dir)
      [[ $# -ge 2 ]] || { echo "error: $1 requires a directory path" >&2; exit 2; }
      EXTRACTED_DIR="$2"
      shift 2
      ;;
    --work-dir)
      [[ $# -ge 2 ]] || { echo "error: --work-dir requires a directory path" >&2; exit 2; }
      WORK_DIR="$2"
      shift 2
      ;;
    --cache-dir)
      [[ $# -ge 2 ]] || { echo "error: --cache-dir requires a directory path" >&2; exit 2; }
      CACHE_DIR="$2"
      shift 2
      ;;
    --save-dir)
      [[ $# -ge 2 ]] || { echo "error: --save-dir requires a directory path" >&2; exit 2; }
      SAVE_DIR="$2"
      shift 2
      ;;
    --title-id)
      [[ $# -ge 2 ]] || { echo "error: --title-id requires a value" >&2; exit 2; }
      TITLE_ID="$2"
      shift 2
      ;;
    --modes)
      [[ $# -ge 2 ]] || { echo "error: --modes requires a value" >&2; exit 2; }
      OVERRIDE_MODES="$2"
      shift 2
      ;;
    --jobs)
      [[ $# -ge 2 ]] || { echo "error: --jobs requires a number" >&2; exit 2; }
      JOBS="$2"
      shift 2
      ;;
    --zig)
      [[ $# -ge 2 ]] || { echo "error: --zig requires a path" >&2; exit 2; }
      ZIG_BIN="$2"
      shift 2
      ;;
    --rebuild)
      REBUILD=1
      shift
      ;;
    --no-cache)
      NO_CACHE=1
      shift
      ;;
    --no-patch-overrides)
      NO_PATCH_OVERRIDES=1
      shift
      ;;
    --headless)
      HEADLESS=1
      shift
      ;;
    --build-only)
      BUILD_ONLY=1
      shift
      ;;
    --test-only)
      TEST_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --)
      shift
      EXTRA_TEST_ARGS=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

CACHE_DIR="${CACHE_DIR:-$WORK_DIR/cache}"
SAVE_DIR="${SAVE_DIR:-$HOME/recomp_saves/$TITLE_ID}"
RUNNER_BIN="$REPO_DIR/native_runner/deck-recomp-runner"

if [[ "$OVERRIDE_MODES" == "all" ]]; then
  OVERRIDE_MODES="tpidr,jumptable,bitops,fpsimd"
fi

log() {
  printf '[wsl-live-boot] %s\n' "$*"
}

resolve_zig_bin() {
  if [[ -n "$ZIG_BIN" && -x "$ZIG_BIN" ]]; then
    printf '%s\n' "$ZIG_BIN"
    return 0
  fi
  if [[ -x "$HOME/zig/zig" ]]; then
    printf '%s\n' "$HOME/zig/zig"
    return 0
  fi
  if command -v zig >/dev/null 2>&1; then
    command -v zig
    return 0
  fi
  return 1
}

ensure_runner_built() {
  if [[ -x "$RUNNER_BIN" && "$REBUILD" -eq 0 ]]; then
    return 0
  fi
  local zig_path=""
  zig_path="$(resolve_zig_bin || true)"
  log "Building native_runner/deck-recomp-runner..."
  if [[ -n "$zig_path" ]]; then
    make -C "$REPO_DIR/native_runner" \
      CC="$zig_path cc -target x86_64-linux-gnu" \
      CXX="$zig_path c++ -target x86_64-linux-gnu" \
      -j"$JOBS"
  else
    make -C "$REPO_DIR/native_runner" -j"$JOBS"
  fi
}

auto_discover_extracted_dir() {
  local candidates=(
    "$REPO_DIR/extracted"
    "$HOME/recomp_game/extracted"
  )
  local cand
  for cand in /mnt/c/Users/*/Desktop/*/extracted; do
    if [[ -d "$cand" ]]; then
      candidates+=("$cand")
    fi
  done
  for cand in "${candidates[@]}"; do
    if [[ -f "$cand/exefs/main" || -f "$cand/main" ]]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

select_vulkan_icd() {
  if [[ -n "${VK_ICD_FILENAMES:-}" ]]; then
    return 0
  fi
  local icd_dir="/usr/share/vulkan/icd.d"
  if [[ ! -d "$icd_dir" ]]; then
    return 0
  fi
  local ordered=(
    "$icd_dir/radeon_icd.x86_64.json"
    "$icd_dir/nvidia_icd.json"
    "$icd_dir/intel_icd.x86_64.json"
    "$icd_dir/dzn_icd.x86_64.json"
    "$icd_dir/lvp_icd.x86_64.json"
  )
  local found=()
  local f
  for f in "${ordered[@]}"; do
    if [[ -f "$f" ]]; then
      found+=("$f")
    fi
  done
  if [[ "${#found[@]}" -eq 0 ]]; then
    for f in "$icd_dir"/*.json; do
      if [[ -f "$f" ]]; then
        found+=("$f")
      fi
    done
  fi
  if [[ "${#found[@]}" -gt 0 ]]; then
    local joined
    joined="$(IFS=:; echo "${found[*]}")"
    export VK_ICD_FILENAMES="$joined"
  fi
}

if [[ "$TEST_ONLY" -eq 1 ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "[dry-run] Would ensure $RUNNER_BIN and run python3 -m unittest discover -s $REPO_DIR/tests"
    exit 0
  fi
  ensure_runner_built
  select_vulkan_icd
  cd "$REPO_DIR"
  if [[ "${#EXTRA_TEST_ARGS[@]}" -gt 0 ]]; then
    exec python3 -m unittest ${EXTRA_TEST_ARGS[@]+"${EXTRA_TEST_ARGS[@]}"}
  fi
  exec python3 -m unittest discover -s "$REPO_DIR/tests" -v
fi

if [[ -z "$EXTRACTED_DIR" ]]; then
  EXTRACTED_DIR="$(auto_discover_extracted_dir || true)"
fi

if [[ -z "$EXTRACTED_DIR" || ! -d "$EXTRACTED_DIR" ]]; then
  echo "error: extracted title directory not found." >&2
  echo "Pass --game-dir <path> or set RECOMPDECK_GAME_DIR to a directory with exefs/main and romfs/." >&2
  exit 1
fi

if [[ -f "$EXTRACTED_DIR/exefs/main" ]]; then
  EXEFS_DIR="$EXTRACTED_DIR/exefs"
  ROMFS_DIR="$EXTRACTED_DIR/romfs"
elif [[ -f "$EXTRACTED_DIR/main" ]]; then
  EXEFS_DIR="$EXTRACTED_DIR"
  if [[ -d "$EXTRACTED_DIR/romfs" ]]; then
    ROMFS_DIR="$EXTRACTED_DIR/romfs"
  else
    ROMFS_DIR="$EXTRACTED_DIR/../romfs"
  fi
else
  echo "error: '$EXTRACTED_DIR' does not contain exefs/main or main" >&2
  exit 1
fi

ZIG_RESOLVED="$(resolve_zig_bin || true)"
if [[ -z "$ZIG_RESOLVED" ]]; then
  echo "error: zig compiler not found; run scripts/wsl_bootstrap.sh first" >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  log "[dry-run] REPO_DIR=$REPO_DIR"
  log "[dry-run] EXEFS_DIR=$EXEFS_DIR"
  log "[dry-run] ROMFS_DIR=$ROMFS_DIR"
  log "[dry-run] WORK_DIR=$WORK_DIR"
  log "[dry-run] CACHE_DIR=$CACHE_DIR"
  log "[dry-run] SAVE_DIR=$SAVE_DIR"
  log "[dry-run] TITLE_ID=$TITLE_ID"
  log "[dry-run] ZIG_BIN=$ZIG_RESOLVED"
  log "[dry-run] OVERRIDE_MODES=$OVERRIDE_MODES"
  log "[dry-run] BUILD_ONLY=$BUILD_ONLY HEADLESS=$HEADLESS"
  exit 0
fi

ensure_runner_built
mkdir -p "$WORK_DIR" "$CACHE_DIR"

log "Preparing segments, RDPA patches.bin, and libgame_multi.so in $WORK_DIR..."
python3 - \
  "$REPO_DIR" \
  "$EXEFS_DIR" \
  "$ROMFS_DIR" \
  "$WORK_DIR" \
  "$CACHE_DIR" \
  "$TITLE_ID" \
  "$ZIG_RESOLVED" \
  "$OVERRIDE_MODES" \
  "$JOBS" \
  "$REBUILD" \
  "$NO_CACHE" \
  "$NO_PATCH_OVERRIDES" <<'PYEOF'
import asyncio
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

(
    repo_dir_s,
    exefs_dir_s,
    romfs_dir_s,
    work_dir_s,
    cache_dir_s,
    title_id,
    zig_bin_s,
    override_modes,
    jobs_s,
    rebuild_s,
    no_cache_s,
    no_patch_s,
) = sys.argv[1:]

repo_dir = Path(repo_dir_s).resolve()
exefs_dir = Path(exefs_dir_s).resolve()
romfs_dir = Path(romfs_dir_s)
work_dir = Path(work_dir_s).resolve()
cache_dir = Path(cache_dir_s).resolve()
zig_bin = Path(zig_bin_s)
jobs = max(1, int(jobs_s))
force_rebuild = rebuild_s == "1"
keep_cache = no_cache_s != "1"
run_override_patch = no_patch_s != "1"

sys.path.insert(0, str(repo_dir))

from py_modules.compiler_pipeline import (
    ModuleBuildSpec,
    TitlePackage,
    build_multi_module_to_libgame,
)
from py_modules.nso_rtld import (
    R_AARCH64_ABS64,
    R_AARCH64_GLOB_DAT,
    R_AARCH64_JUMP_SLOT,
    build_exact_rdpa_patches,
    parse_mod0_elf_info,
)
from py_modules.nsp_vfs import (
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


def write_if_changed(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    path.write_bytes(data)


def stage_module_dir(mod_name: str, src_nso: Path) -> Path:
    stage_dir = work_dir / "exefs_staging" / mod_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    dst = stage_dir / "main"
    if dst.is_symlink():
        if os.readlink(dst) == str(src_nso):
            return stage_dir
        dst.unlink()
    elif dst.exists():
        dst.unlink()
    try:
        os.symlink(src_nso, dst)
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


def collect_extra_starts(mod_info, text_bytes: bytes, data_bytes: bytes, ti, base: int) -> list[int]:
    starts: set[int] = set()
    if mod_info.init_pc and 0 < mod_info.init_pc < ti.text_size:
        starts.add(base + mod_info.init_pc)
    for sym in mod_info.syms:
        if sym.shndx != 0 and 0 < sym.value < ti.text_size and (sym.value % 4) == 0:
            sym_type = sym.info & 0x0F
            if sym_type == 2 or (sym_type == 0 and sym.name in _HORIZON_START_SYMS):
                starts.add(base + sym.value)
    # Scan GOT/data slots referenced by dynamic relocations for initial text pointers
    for r_off, r_type, _sym_idx, _addend in mod_info.rela_entries:
        if r_type in (R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
            rel = r_off - ti.data_mem_offset
            if 0 <= rel and rel + 8 <= len(data_bytes):
                (val,) = struct.unpack_from("<Q", data_bytes, rel)
                if 0 < val < ti.text_size and (val % 4) == 0:
                    starts.add(base + val)
    return sorted(starts)


loads = []
modules_meta = []
mod0_by_name = {}
mod0_list = []
build_specs = []
latest_nso_mtime = 0.0

for mod_name, base_va in MODULE_LAYOUT:
    nso_path = exefs_dir / mod_name
    if not nso_path.is_file():
        if mod_name == "main":
            raise SystemExit(f"Required module missing: {nso_path}")
        continue

    latest_nso_mtime = max(latest_nso_mtime, nso_path.stat().st_mtime)
    sl = VfsFileSlice(nso_path, mod_name, 0, nso_path.stat().st_size)
    ti, text_bytes = extract_nso_text(sl)
    _ri, rodata_bytes = extract_nso_rodata(sl)
    _di, data_bytes = extract_nso_data(sl)

    seg_dir = work_dir / f"segments_{mod_name}"
    if rodata_bytes:
        ro_path = seg_dir / "rodata.bin"
        write_if_changed(ro_path, rodata_bytes)
        loads.append({"path": str(ro_path), "va_hex": f"0x{base_va + ti.rodata_mem_offset:X}"})
    if data_bytes:
        da_path = seg_dir / "data.bin"
        write_if_changed(da_path, data_bytes)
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

    staged_dir = stage_module_dir(mod_name, nso_path)
    pkg_id = title_id if mod_name == "main" else mod_name
    extra_starts = collect_extra_starts(mod0, text_bytes, data_bytes, ti, base_va)
    build_specs.append(
        ModuleBuildSpec(
            pkg=TitlePackage(title_id=pkg_id, base_path=staged_dir),
            text_base=base_va,
            extra_starts_extra=extra_starts,
        )
    )
    print(
        f"[prep] {mod_name}: text=0x{len(text_bytes):X} rodata=0x{len(rodata_bytes):X} "
        f"data=0x{len(data_bytes):X} init_pc=0x{mod0.init_pc:X}"
    )

rdpa_blob, rdpa_stats = build_exact_rdpa_patches(mod0_list)
patches_path = work_dir / "patches.bin"
write_if_changed(patches_path, rdpa_blob)
print(f"[prep] patches.bin: {rdpa_stats}")

def collect_exported_symbols(mod0_by_name):
    ordered_names = [name for name, _ in MODULE_LAYOUT if name in mod0_by_name]
    for name in mod0_by_name:
        if name not in ordered_names:
            ordered_names.append(name)

    strong, weak, local = {}, {}, {}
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


def collect_init_arrays(mod0_by_name):
    init_arrays = []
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


def build_entry_offs(mod0_by_name, exported_syms, init_arrays):
    if "nnosInitialize" in exported_syms and "nnMain" in exported_syms:
        seq = []
        for sym_name in _HORIZON_INIT_PREFIX:
            va = exported_syms.get(sym_name)
            if va:
                seq.append(f"va:0x{va:X}")
        for name in INIT_ORDER:
            if name not in mod0_by_name:
                continue
            base_va, mod0 = mod0_by_name[name]
            if mod0.init_pc:
                seq.append(f"va:0x{base_va + mod0.init_pc:X}")
        if init_arrays:
            seq.append("init_arrays")
        seq.append(f"va:0x{exported_syms['nnMain']:X}")
        return seq

    seq = []
    for name in INIT_ORDER:
        if name not in mod0_by_name:
            continue
        base_va, mod0 = mod0_by_name[name]
        if mod0.init_pc:
            seq.append(f"0x{(base_va - MAIN_BASE) + mod0.init_pc:X}")
    return seq


exported_syms = collect_exported_symbols(mod0_by_name)
init_arrays = collect_init_arrays(mod0_by_name)
entry_offs = build_entry_offs(mod0_by_name, exported_syms, init_arrays)

manifest = {
    "title_id": title_id,
    "loads": loads,
    "modules": modules_meta,
    "init_arrays": init_arrays,
    "entry_offs": ",".join(entry_offs),
    "romfs_dir": str(romfs_dir.resolve()) if romfs_dir.is_dir() else None,
}
manifest_path = work_dir / "segments_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

output_so = work_dir / "libgame_multi.so"
output_pcs = output_so.with_suffix(".recomp_pcs")
include_dir = repo_dir / "native_runner" / "include"

need_build = force_rebuild or not output_so.is_file() or not output_pcs.is_file()
if not need_build and output_so.stat().st_mtime < latest_nso_mtime:
    need_build = True

if need_build:
    print(f"[build] Compiling multi-module libgame_multi.so (cache={cache_dir / title_id})...")
    asyncio.run(
        build_multi_module_to_libgame(
            specs=build_specs,
            work_dir=work_dir / "pipeline_work",
            cache_dir=cache_dir,
            output_so=output_so,
            include_dir=include_dir,
            zig_bin=zig_bin,
            keep_obj_cache=keep_cache,
        )
    )
else:
    print(f"[build] Reusing up-to-date {output_so}")

if run_override_patch and override_modes.strip():
    title_cache = cache_dir / title_id
    active_dir = work_dir / "active_chunks"
    if active_dir.exists():
        shutil.rmtree(active_dir)
    active_dir.mkdir(parents=True, exist_ok=True)

    # Select newest cached .o per chunk_NNN prefix so stale hashes never collide
    # and older cached chunks are never dropped by a time window.
    chunk_re = re.compile(r"^(chunk_\d+)_.*\.o$")
    newest_by_stem = {}
    for obj in sorted(title_cache.glob("chunk_*.o")):
        m = chunk_re.match(obj.name)
        key = m.group(1) if m else obj.stem
        mtime = obj.stat().st_mtime
        if key not in newest_by_stem or mtime >= newest_by_stem[key][0]:
            newest_by_stem[key] = (mtime, obj)

    for _key, (_mtime, obj) in sorted(newest_by_stem.items()):
        link_path = active_dir / obj.name
        try:
            os.symlink(obj, link_path)
        except OSError:
            shutil.copy2(obj, link_path)

    if newest_by_stem:
        cmd = [
            sys.executable,
            str(repo_dir / "scripts" / "patch_libgame_overrides.py"),
            "--recomp-pcs",
            str(output_pcs),
            "--cache-dir",
            str(active_dir),
            "--work-dir",
            str(work_dir / "override_work"),
            "--output-so",
            str(output_so),
            "--modes",
            override_modes,
            "--zig",
            str(zig_bin),
            "--jobs",
            str(jobs),
            "--chunk-window-hours",
            "0",
        ]
        for mod in modules_meta:
            cmd.extend(["--module", f"name={mod['name']},nso={mod['nso']},base={mod['base_hex']}"])
        print(f"[patch] Running patch_libgame_overrides.py --modes {override_modes}...")
        subprocess.run(cmd, check=True)
PYEOF

if [[ "$BUILD_ONLY" -eq 1 ]]; then
  log "Build complete (--build-only):"
  log "  Runner:   $RUNNER_BIN"
  log "  Library:  $WORK_DIR/libgame_multi.so"
  log "  Patches:  $WORK_DIR/patches.bin"
  log "  Manifest: $WORK_DIR/segments_manifest.json"
  exit 0
fi

MANIFEST_PATH="$WORK_DIR/segments_manifest.json"
if [[ ! -f "$MANIFEST_PATH" ]]; then
  echo "error: missing manifest $MANIFEST_PATH" >&2
  exit 1
fi

LOAD_ARGS=()
while IFS= read -r spec; do
  [[ -n "$spec" ]] && LOAD_ARGS+=(--load "$spec")
done < <(python3 -c "
import json, sys
m = json.load(open(sys.argv[1], encoding='utf-8'))
for item in m.get('loads', []):
    print(f\"{item['path']}@{item['va_hex']}\")
" "$MANIFEST_PATH")

INIT_ARRAY_ARGS=()
while IFS= read -r spec; do
  [[ -n "$spec" ]] && INIT_ARRAY_ARGS+=(--init-array "$spec")
done < <(python3 -c "
import json, sys
m = json.load(open(sys.argv[1], encoding='utf-8'))
for item in m.get('init_arrays', []):
    print(f\"{item['va_hex']}:{item['count']}\")
" "$MANIFEST_PATH")

ENTRY_OFF_COMPUTED="$(python3 -c "
import json, sys
m = json.load(open(sys.argv[1], encoding='utf-8'))
print(m.get('entry_offs', ''))
" "$MANIFEST_PATH")"

ROMFS_RESOLVED="$(python3 -c "
import json, sys
m = json.load(open(sys.argv[1], encoding='utf-8'))
print(m.get('romfs_dir') or '')
" "$MANIFEST_PATH")"

ROMFS_ARGS=()
if [[ -n "$ROMFS_RESOLVED" && -d "$ROMFS_RESOLVED" ]]; then
  ROMFS_ARGS=(--romfs "$ROMFS_RESOLVED")
else
  log "warning: romfs directory not found; launching without --romfs"
fi

mkdir -p "$SAVE_DIR" "$WORK_DIR/data"
select_vulkan_icd

export LD_LIBRARY_PATH="/usr/local/lib:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RECOMPDECK_DATA_DIR="${RECOMPDECK_DATA_DIR:-$WORK_DIR/data}"
export RECOMPDECK_SOCK_PATH="${RECOMPDECK_SOCK_PATH:-$WORK_DIR/deck-recomp.sock}"
export RECOMPDECK_BLACKBOX_PATH="${RECOMPDECK_BLACKBOX_PATH:-$WORK_DIR/blackbox.shm}"
export RECOMPDECK_SAVE_DIR="$SAVE_DIR"
if [[ -z "${RECOMPDECK_ENTRY_OFF:-}" && -n "$ENTRY_OFF_COMPUTED" ]]; then
  export RECOMPDECK_ENTRY_OFF="$ENTRY_OFF_COMPUTED"
fi

WINDOW_ARGS=()
if [[ "$HEADLESS" -eq 1 ]]; then
  export RECOMPDECK_HEADLESS=1
else
  export DISPLAY="${DISPLAY:-:0}"
  WINDOW_ARGS=(--windowed)
fi

log "Launching $RUNNER_BIN (title=$TITLE_ID, save=$SAVE_DIR)..."
exec "$RUNNER_BIN" \
  --title-id "$TITLE_ID" \
  --lib "$WORK_DIR/libgame_multi.so" \
  --patches "$WORK_DIR/patches.bin" \
  ${LOAD_ARGS[@]+"${LOAD_ARGS[@]}"} \
  ${INIT_ARRAY_ARGS[@]+"${INIT_ARRAY_ARGS[@]}"} \
  ${ROMFS_ARGS[@]+"${ROMFS_ARGS[@]}"} \
  --save-dir "$SAVE_DIR" \
  ${WINDOW_ARGS[@]+"${WINDOW_ARGS[@]}"}
