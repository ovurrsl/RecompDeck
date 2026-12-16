#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Survey an NSO0 (already extracted from ExeFS on YOUR machine): prints a statistics report only.

No game data is written or uploaded; paste the printed report back to the developer.
Usage: python3 scripts/survey_nso.py path/to/main [--json report.json]
"""
import argparse, collections, json, struct, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from py_modules.nsp_vfs import VfsFileSlice, extract_nso_text
from py_modules.a64_lifter import decode_a64_instruction


def classify(insn: int) -> str:
    op0 = (insn >> 25) & 0xF
    if op0 in (0x7, 0xF, 0x5, 0xD) and (op0 & 0x7) in (5, 7):   # data-processing SIMD/FP
        return "simd_fp"
    if (op0 & 0x5) == 0x4 and (insn >> 26) & 1:                   # SIMD/FP load/store (V=1)
        return "simd_fp_ldst"
    return "other"


def survey(nso: Path) -> dict:
    info, text = extract_nso_text(VfsFileSlice(nso, nso.name, 0, nso.stat().st_size))
    n = len(text) // 4
    words = struct.unpack_from(f"<{n}I", text)
    unhandled = collections.Counter()
    classes = collections.Counter()
    svcs = collections.Counter()
    br_cnt = blr_cnt = bl_cnt = ret_cnt = 0
    bl_targets = set()
    for i, w in enumerate(words):
        pc = info.text_mem_offset + 4 * i
        if (w & 0xFFE0001F) == 0xD4000001:
            svcs[(w >> 5) & 0xFFFF] += 1
        if (w & 0xFFFFFC1F) == 0xD61F0000: br_cnt += 1
        elif (w & 0xFFFFFC1F) == 0xD63F0000: blr_cnt += 1
        elif (w & 0xFC000000) == 0x94000000:
            bl_cnt += 1
            t = i + ((w & 0x3FFFFFF) ^ 0x2000000) - 0x2000000
            if 0 <= t < n: bl_targets.add(t)
        elif (w & 0xFFFFFC1F) == 0xD65F0000: ret_cnt += 1
        out = decode_a64_instruction(w, pc, (), None)
        if "unhandled a64" in out:
            classes[classify(w)] += 1
            unhandled[f"0x{w & 0xFFE0FC00:08X}"] += 1
    total_unh = sum(classes.values())
    return {
        "build_id": info.build_id_hex, "text_bytes": len(text), "instructions": n,
        "functions_est_bl_targets": len(bl_targets), "bl": bl_cnt, "blr": blr_cnt, "br_indirect": br_cnt, "ret": ret_cnt,
        "unhandled_total": total_unh, "unhandled_pct": round(100.0 * total_unh / max(n, 1), 3),
        "unhandled_by_class": dict(classes),
        "unhandled_top_encodings": unhandled.most_common(40),
        "svc_ids_used": {f"0x{k:02X}": v for k, v in sorted(svcs.items())},
        "rodata_bytes": info.rodata_size, "data_bytes": info.data_size, "bss_bytes": info.bss_size,
        "lz4_compressed": info.is_text_compressed,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("nso"); ap.add_argument("--json")
    a = ap.parse_args()
    r = survey(Path(a.nso))
    print(json.dumps(r, indent=2))
    if a.json: Path(a.json).write_text(json.dumps(r, indent=2))
