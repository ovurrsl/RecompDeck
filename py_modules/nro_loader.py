# SPDX-License-Identifier: MIT
"""NRO0 loader: parses segments, builds a guest image, applies R_AARCH64_RELATIVE relocations.

Relocated pointers hold *guest virtual addresses* (base + addend), never host
pointers: lifted code adds guest_base on each access.
"""
import struct
from dataclasses import dataclass
from typing import List

R_AARCH64_RELATIVE = 1027
DT_RELA, DT_RELASZ, DT_NULL = 7, 8, 0
NRO_HEADER_SIZE = 0x80


@dataclass
class NroImage:
    base: int
    image: bytearray          # text+ro+data (+bss zero-filled), indexed from base
    text_off: int
    text_size: int
    entry_off: int
    relocs_applied: int

    @property
    def code(self) -> bytes:
        return bytes(self.image[self.entry_off:self.text_off + self.text_size])


def load_nro(blob: bytes, base: int) -> NroImage:
    if blob[0x10:0x14] != b"NRO0":
        raise ValueError("not an NRO0 file")
    (size,) = struct.unpack_from("<I", blob, 0x18)
    segs = struct.unpack_from("<6I", blob, 0x20)
    (bss,) = struct.unpack_from("<I", blob, 0x38)
    (text_off, text_sz, ro_off, ro_sz, data_off, data_sz) = segs
    if size > len(blob) or data_off + data_sz > len(blob):
        raise ValueError("truncated NRO")
    total = data_off + data_sz + bss
    image = bytearray(total)
    image[:data_off + data_sz] = blob[:data_off + data_sz]  # .bss stays zero
    applied = 0
    (mod_off,) = struct.unpack_from("<I", blob, 4)
    if mod_off and blob[mod_off:mod_off + 4] == b"MOD0":
        dyn_rel = struct.unpack_from("<i", blob, mod_off + 4)[0]
        dyn = mod_off + dyn_rel
        rela = relasz = 0
        while True:
            tag, val = struct.unpack_from("<qQ", blob, dyn)
            dyn += 16
            if tag == DT_NULL:
                break
            if tag == DT_RELA:
                rela = val
            elif tag == DT_RELASZ:
                relasz = val
        for i in range(0, relasz, 24):
            r_off, r_info, r_add = struct.unpack_from("<QQq", blob, rela + i)
            if (r_info & 0xFFFFFFFF) == R_AARCH64_RELATIVE:
                struct.pack_into("<Q", image, r_off, (base + r_add) & 0xFFFFFFFFFFFFFFFF)
                applied += 1
    return NroImage(base, image, text_off, text_sz, NRO_HEADER_SIZE, applied)


def find_code_pointers(img: NroImage) -> List[int]:
    """Function-start hints: 8-byte aligned guest pointers in non-text segments that land in .text."""
    lo, hi = img.base + img.entry_off, img.base + img.text_off + img.text_size
    out = set()
    for off in range(img.text_off + img.text_size, len(img.image) - 7, 8):
        (v,) = struct.unpack_from("<Q", img.image, off)
        if lo <= v < hi and v % 4 == 0:
            out.add(v)
    return sorted(out)
