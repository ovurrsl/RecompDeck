#!/usr/bin/env python3
"""Name guest code addresses using the exported symbols of a title's own modules.

Reads the module bases from a launch file and the module files from an extracted
code folder, then maps each address to module + offset + nearest exported
function. Addresses come from the command line or from `svcBreak frames:` lines
in a session log. Everything runs locally; nothing is written.

    python3 tools/symbolize_guest_pc.py --launch recompdeck.launch --code <exefs dir> \
        --log <session log> [0x7100123456 ...]
"""
from __future__ import annotations

import argparse
import bisect
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py_modules"))

from launch_file import read_launch_file  # noqa: E402
from nso_rtld import parse_mod0_elf_info  # noqa: E402
from nsp_vfs import VfsFileSlice, extract_nso_data, extract_nso_rodata, extract_nso_text  # noqa: E402

STT_FUNC = 2
FRAMES_RE = re.compile(r"svcBreak frames: (.*)$")
ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")


class ModuleSymbols:
    def __init__(self, name: str, base: int, size: int, functions: Sequence[Tuple[int, str, int]]) -> None:
        self.name = name
        self.base = base
        self.size = size
        self.functions = sorted(functions)
        self._starts = [f[0] for f in self.functions]

    def describe(self, offset: int) -> str:
        i = bisect.bisect_right(self._starts, offset) - 1
        if i < 0:
            return f"{self.name}+0x{offset:x}"
        start, sym, size = self.functions[i]
        inside = size == 0 or offset < start + size
        return f"{self.name}+0x{offset:x} {sym}+0x{offset - start:x}" + ("" if inside else " (after symbol end)")


def load_module(name: str, path: Path, base: int, size: int) -> ModuleSymbols:
    sl = VfsFileSlice(path, path.name, 0, path.stat().st_size)
    info, text = extract_nso_text(sl)
    _, rodata = extract_nso_rodata(sl)
    _, data = extract_nso_data(sl)
    mod = parse_mod0_elf_info(text, rodata, data, info.rodata_mem_offset, info.data_mem_offset)
    funcs = [(s.value, s.name, s.size) for s in mod.syms
             if s.name and s.shndx != 0 and s.value != 0 and (s.info & 0xF) == STT_FUNC]
    return ModuleSymbols(name, base, size, funcs)


def symbolize(addr: int, modules: Sequence[ModuleSymbols]) -> str:
    for m in modules:
        if m.base <= addr < m.base + m.size:
            return m.describe(addr - m.base)
    return "outside all modules"


def addresses_from_log(lines: Iterable[str]) -> List[List[int]]:
    out: List[List[int]] = []
    for line in lines:
        match = FRAMES_RE.search(line)
        if match:
            out.append([int(tok, 16) for tok in ADDR_RE.findall(match.group(1))])
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--launch", type=Path, required=True, help="launch file written by title_prep")
    ap.add_argument("--code", type=Path, required=True, help="extracted code folder holding main, subsdk*, sdk")
    ap.add_argument("--log", type=Path, help="session log to read 'svcBreak frames:' lines from")
    ap.add_argument("addresses", nargs="*", help="guest addresses in hex")
    args = ap.parse_args(argv)

    spec = read_launch_file(args.launch)
    modules: List[ModuleSymbols] = []
    for m in spec.modules:
        path = args.code / m.name
        if not path.is_file():
            print(f"warning: {path} not found; {m.name} stays unnamed", file=sys.stderr)
            modules.append(ModuleSymbols(m.name, m.base, m.image_size, []))
            continue
        modules.append(load_module(m.name, path, m.base, m.image_size))

    groups: List[List[int]] = []
    if args.log:
        groups.extend(addresses_from_log(args.log.read_text(encoding="utf-8", errors="replace").splitlines()))
    if args.addresses:
        groups.append([int(a, 16) for a in args.addresses])
    if not groups:
        ap.error("give addresses or a --log with 'svcBreak frames:' lines")
    for n, group in enumerate(groups, 1):
        print(f"# break {n}" if args.log else "# addresses")
        for addr in group:
            print(f"0x{addr:x}  {symbolize(addr, modules)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
