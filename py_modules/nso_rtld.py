"""nnrtld (Nintendo SDK runtime loader) metadata parsing for NSO modules.

An NSO ``.text`` starts with three u32 words (the loader header):
``version``, ``dynamic_off`` (offset of the MOD0/dynamic metadata inside the
module) and a reserved word.  The dynamic table that follows is a sequence
of 24-byte entries ``{u32 a0, u32 a1, u32 slot, u32 a3, u32 type, u32 aux}``
where ``slot`` is the module-relative offset of a GOT/data slot the loader
patches at load time:

* ``type == 0x101`` (RELATIVE): ``*(u64 *)(base + slot) = base + syms[aux].value + a0``.
  The file qword is 0; ``a0`` is a small extra addend (0, or 16 for an
  Itanium vtable pointer that skips the offset-to-top/typeinfo header).
  ``aux`` indexes the module dynsym, same as imports.
* ``type == 0x401`` (import, data): slot is filled with the address of the
  imported symbol ``syms[aux]`` (object/data imports bound at load)
* ``type == 0x402`` (import, func): slot behind a PLT stub is filled with the
  address of the imported function ``syms[aux]``

The module's dynamic symbol table (24-byte ELF-style entries) and string
table live in ``.rodata``.  Their exact offsets are not described by a field
we could rely on across titles, so they are located structurally: the
string table is the longest run of symbol-like C strings, and the symbol
table is the stride-24 run of entries whose name offsets land exactly on
string starts in that table.  Everything here is verified against the
retail BOTW ``main`` module (1621 dynamic entries, 510 symbols).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

DYN_RELATIVE = 0x101
DYN_IMPORT_DATA = 0x401
DYN_IMPORT_FUNC = 0x402
DYN_TYPES = frozenset((DYN_RELATIVE, DYN_IMPORT_DATA, DYN_IMPORT_FUNC))

_DYNAMIC_ENTRY = struct.Struct("<6I")
_DYN_SYM = struct.Struct("<IBBHQQ")


@dataclass(frozen=True)
class DynamicEntry:
    """One nnrtld dynamic-table entry (24 bytes in ``.rodata``)."""

    slot: int  # module-relative offset of the slot to patch
    type: int  # DYN_RELATIVE / DYN_IMPORT_DATA / DYN_IMPORT_FUNC
    aux: int  # dynsym index (addend symbol for RELATIVE, target for imports)
    addend: int = 0  # extra byte addend from the entry's a0 field (RELATIVE)


@dataclass
class DynSym:
    name: str
    value: int  # module-relative offset for defined symbols, 0 for imports
    size: int
    info: int  # ELF st_info (bind << 4 | type)
    other: int  # ELF st_other
    shndx: int  # ELF st_shndx (0 == undefined/import)

    @property
    def is_defined(self) -> bool:
        return self.shndx != 0 and self.value != 0

    @property
    def is_import(self) -> bool:
        return self.shndx == 0


@dataclass
class ModuleRtldInfo:
    entries: List[DynamicEntry] = field(default_factory=list)
    syms: List[DynSym] = field(default_factory=list)

    def defined_symbols(self) -> Dict[str, DynSym]:
        """name -> symbol for every symbol defined (exported) by this module."""
        return {s.name: s for s in self.syms if s.is_defined and s.name}

    def import_for_slot(self, entry: DynamicEntry) -> Optional[DynSym]:
        if entry.type in (DYN_IMPORT_DATA, DYN_IMPORT_FUNC) and 0 <= entry.aux < len(self.syms):
            return self.syms[entry.aux]
        return None


_SYMBOL_CHARS = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.$")


def _symbol_string_runs(rodata: bytes) -> List[Tuple[int, int, Set[int]]]:
    """Find runs of consecutive symbol-like C strings in ``rodata``.

    Returns ``(first_string_off, string_count, name_offsets_relative_to_run_start)``
    sorted by descending count.  A run is a maximal sequence of strings
    (charset ``[A-Za-z0-9_.$]``, length 2..256, NUL-terminated) packed
    back-to-back.
    """
    starts: List[Tuple[int, int]] = []  # (start, end_excluding_nul)
    i = 0
    n = len(rodata)
    prev_nul = True
    run_start: Optional[int] = None
    run: List[int] = []

    def flush(end_pos: int) -> None:
        nonlocal run_start, run
        if len(run) >= 8 and run_start is not None:
            starts.append((run_start, len(run)))
        run_start = None
        run = []

    while i < n:
        if prev_nul and rodata[i] in _SYMBOL_CHARS:
            j = i
            while j < n and rodata[j] in _SYMBOL_CHARS:
                j += 1
            if 2 <= j - i <= 256 and j < n and rodata[j] == 0:
                if run_start is None:
                    run_start = i
                run.append(i)
                i = j + 1
                prev_nul = True
                continue
            flush(i)
            i += 1
            prev_nul = False
            continue
        if rodata[i] != 0:
            flush(i)
        prev_nul = rodata[i] == 0
        i += 1
    flush(n)
    starts.sort(key=lambda t: -t[1])
    return [(s, c, set()) for s, c in starts[:8]]


def _string_starts(rodata: bytes, first: int) -> Set[int]:
    """Relative offsets (to ``first``) of every string start in the run."""
    out: Set[int] = set()
    p = first
    n = len(rodata)
    while p < n and rodata[p] in _SYMBOL_CHARS:
        s = p
        while p < n and rodata[p] in _SYMBOL_CHARS:
            p += 1
        if p >= n or rodata[p] != 0:
            break
        out.add(s - first)
        p += 1
    return out


def _sym_entry_ok(rodata: bytes, at: int, starts: Set[int]) -> bool:
    if at + _DYN_SYM.size > len(rodata):
        return False
    noff, info, _other, shndx, _val, size = _DYN_SYM.unpack_from(rodata, at)
    # The size cap rejects the dynamic table itself, whose entries happen
    # to satisfy the name-offset shape when reinterpreted as symbols
    # (their "size" field packs two large u32s).
    return noff in starts and (info >> 4) in (0, 1, 2) and shndx < 0x200 and size < 0x1000000


def _is_zero_entry(rodata: bytes, at: int) -> bool:
    return at + _DYN_SYM.size <= len(rodata) and rodata[at:at + _DYN_SYM.size] == b"\x00" * _DYN_SYM.size


def _sym_run_len(rodata: bytes, at: int, starts: Set[int]) -> int:
    """Run length of plausible dynsym entries at ``at``; an all-zero entry
    (the null symbol) counts only as the very first entry, so zero padding
    after the table does not inflate the count."""
    cnt = 0
    q = at
    if _is_zero_entry(rodata, q):
        cnt = 1
        q += _DYN_SYM.size
    while not _is_zero_entry(rodata, q) and _sym_entry_ok(rodata, q, starts):
        cnt += 1
        q += _DYN_SYM.size
    return cnt


def _locate_dynsym(rodata: bytes) -> Optional[Tuple[int, int, List[DynSym]]]:
    """Locate (symtab_off, dynstr_base_off, syms) in ``rodata`` or None."""
    for first, _count, _ in _symbol_string_runs(rodata):
        for delta in (1, 2, 0):
            base = first - delta
            if base < 0:
                continue
            starts_rel = {0}
            # name offsets are relative to dynstr base; string starts shift by delta
            raw_starts = _string_starts(rodata, first)
            starts = {s + delta for s in raw_starts}
            starts.add(0)
            # scan stride-24 candidate tables; collect every plausible run
            candidates: List[Tuple[int, int]] = []
            limit = len(rodata) - 3 * _DYN_SYM.size
            at = 0
            while at <= limit:
                cnt = _sym_run_len(rodata, at, starts)
                if cnt >= 64:
                    candidates.append((cnt, at))
                    at += _DYN_SYM.size
                else:
                    at += 4
            if not candidates:
                continue
            # Prefer the longest run whose symbol names are mostly distinct
            # (a real dynsym) and which starts with the all-zero null entry.
            def _scorecand(c: Tuple[int, int]) -> Tuple[int, int, int]:
                cnt_c, base_c = c
                seen = set()
                for k in range(min(cnt_c, 128)):
                    seen.add(struct.unpack_from("<I", rodata, base_c + k * _DYN_SYM.size)[0])
                null_start = 1 if rodata[base_c:base_c + _DYN_SYM.size] == b"\x00" * _DYN_SYM.size else 0
                distinct_ok = 1 if len(seen) * 2 >= min(cnt_c, 128) else 0
                return (distinct_ok, null_start, cnt_c)

            candidates.sort(key=_scorecand, reverse=True)
            if _scorecand(candidates[0])[0] == 0:
                continue
            cnt, sym_base = candidates[0]
            # Extend backwards to the true table start (the scan may have
            # entered the table a few entries late, which would shift every
            # symbol index and corrupt import resolution).
            while sym_base >= _DYN_SYM.size:
                prev = sym_base - _DYN_SYM.size
                if _is_zero_entry(rodata, prev):
                    if not _is_zero_entry(rodata, sym_base):
                        sym_base = prev
                        cnt += 1
                    break
                if not _sym_entry_ok(rodata, prev, starts):
                    break
                sym_base = prev
                cnt += 1
            syms: List[DynSym] = []
            for k in range(cnt):
                noff, info, other, shndx, val, size = _DYN_SYM.unpack_from(rodata, sym_base + k * _DYN_SYM.size)
                end = rodata.find(b"\x00", base + noff)
                name = rodata[base + noff:end].decode("utf-8", "replace") if end != -1 else ""
                syms.append(DynSym(name=name, value=val, size=size, info=info, other=other, shndx=shndx))
            return sym_base, base, syms
    return None


def parse_dynamic_entries(
    text: bytes,
    rodata: bytes,
    rodata_mem_offset: int,
    data_mem_offset: int,
    data_size: int,
    bss_size: int,
) -> List[DynamicEntry]:
    """Parse the nnrtld dynamic table from the loader header in ``.text``."""
    if len(text) < 12:
        return []
    # Loader header words: [version, mod0_off, dynamic_off].  A small header
    # (1-2 words: a count-like 0x14 word, sometimes a (5, 22) pair) sits
    # between dynamic_off and the first 24-byte entry; the exact gap varies
    # by module (BOTW main/subsdk0: 4 bytes, sdk: 8 bytes).  Try the
    # plausible gaps and keep the longest valid run.
    _version, _mod0_off, dynamic_off = struct.unpack_from("<3I", text, 0)
    data_lo = data_mem_offset
    data_hi = data_mem_offset + data_size + bss_size

    def _parse_run(start: int) -> List[DynamicEntry]:
        out: List[DynamicEntry] = []
        at = start
        while at + _DYNAMIC_ENTRY.size <= len(rodata):
            a0, _a1, slot, _a3, typ, aux = _DYNAMIC_ENTRY.unpack_from(rodata, at)
            if typ not in DYN_TYPES or not (data_lo <= slot < data_hi):
                break
            out.append(DynamicEntry(slot=slot, type=typ, aux=aux, addend=a0))
            at += _DYNAMIC_ENTRY.size
        return out

    best: List[DynamicEntry] = []
    for delta in (4, 8, 0, 12, 16, 20, 24, 28, 32):
        entries_off = dynamic_off + delta - rodata_mem_offset
        if not (0 <= entries_off < len(rodata)):
            continue
        run = _parse_run(entries_off)
        if len(run) > len(best):
            best = run
    return best


def parse_module_rtld(
    text: bytes,
    rodata: bytes,
    rodata_mem_offset: int,
    data_mem_offset: int,
    data_size: int,
    bss_size: int,
) -> ModuleRtldInfo:
    """Parse dynamic entries + dynsym/dynstr for one NSO module."""
    entries = parse_dynamic_entries(text, rodata, rodata_mem_offset, data_mem_offset, data_size, bss_size)
    located = _locate_dynsym(rodata) if rodata else None
    syms = located[2] if located else []
    return ModuleRtldInfo(entries=entries, syms=syms)


_BR_X17 = 0xD61F0220  # br x17


def _plt_stub_starts(text: bytes, import_slots: Set[int], module_base: int, text_mem_offset: int) -> Set[int]:
    """Find PLT stubs: ``adrp x16, GOT; ldr x17, [x16, #imm]; add x16, x16,
    #imm; br x17`` sequences whose GOT address is a known import slot."""
    out: Set[int] = set()
    if len(text) < 16:
        return out
    needle = struct.pack("<I", _BR_X17)
    p = 0
    while True:
        p = text.find(needle, p)
        if p == -1 or p < 12:
            if p == -1:
                break
            p += 4
            continue
        stub = p - 12
        if stub % 4 == 0:
            w0, w1, w2, w3 = struct.unpack_from("<4I", text, stub)
            if (
                (w0 & 0x9F00001F) == 0x90000010  # adrp x16, page
                and (w1 & 0xFFC003FF) == 0xF9400211  # ldr x17, [x16, #imm]
                and (w2 & 0xFFC003FF) == 0x91000210  # add x16, x16, #imm
            ):
                imm21 = (((w0 >> 5) & 0x7FFFF) << 2) | ((w0 >> 29) & 0x3)
                if imm21 & (1 << 20):
                    imm21 -= 1 << 21
                page_off = imm21 << 12
                imm = ((w1 >> 10) & 0xFFF) << 3
                abs_pc = module_base + text_mem_offset + stub
                got_va = (abs_pc & ~0xFFF) + page_off + imm
                if got_va in import_slots:
                    out.add(abs_pc)
        p += 4
    return out


def discover_extra_starts(
    info: ModuleRtldInfo,
    text: bytes,
    data: bytes,
    data_mem_offset: int,
    text_mem_offset: int,
    text_size: int,
    module_base: int,
) -> List[int]:
    """Absolute VAs (under ``module_base``) of functions worth lifting that
    pure BL/eh_frame discovery misses: PLT stubs (incl. PLT0 reached only
    through GOT slot initial values) and function pointers stored in
    patched GOT/data slots."""
    starts: Set[int] = set()
    import_slots: Set[int] = set()
    for e in info.entries:
        if e.type in (DYN_IMPORT_DATA, DYN_IMPORT_FUNC):
            import_slots.add(module_base + e.slot)
        rel = e.slot - data_mem_offset
        if 0 <= rel + 8 <= len(data):
            v, = struct.unpack_from("<Q", data, rel)
            if 0 < v < text_size and v % 4 == 0:
                starts.add(module_base + v)
    starts.update(_plt_stub_starts(text, import_slots, module_base, text_mem_offset))
    return sorted(starts)
