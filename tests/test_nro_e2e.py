import asyncio, os, struct, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from py_modules.nro_loader import load_nro
from py_modules.a64_lifter import lift_arm64_text_to_c, GUEST_TEXT_BASE, decode_bit_masks
from py_modules.compiler_pipeline import partition_functions_to_chunks, compile_chunks_to_shared_lib
RUNNER = ROOT / "native_runner" / "deck-recomp-runner"
INC = ROOT / "native_runner" / "include"


def adr(rd, delta):
    return ((delta & 3) << 29) | (0x10 << 24) | (((delta >> 2) & 0x7FFFF) << 5) | rd


def build_nro(code_words, ro_val):
    code = b"".join(struct.pack("<I", w) for w in code_words)
    text_size = 0x80 + len(code)
    ro_off = (text_size + 0xFFF) & ~0xFFF
    ro = struct.pack("<I", ro_val).ljust(0x100, b"\0")
    # MOD0 + .dynamic + RELA live in ro
    mod_off = ro_off + 0x20
    dyn_off = mod_off + 0x10
    rela_off = dyn_off + 0x30
    ro = bytearray(ro.ljust(0x100, b"\0"))
    struct.pack_into("<4sI", ro, 0x20 - 0x00 + 0, b"MOD0", dyn_off - mod_off)
    struct.pack_into("<qQqQqQ", ro, 0x30, 7, rela_off, 8, 24, 0, 0)
    data_off = ro_off + 0x1000
    slot = data_off  # data slot -> pointer to ro value (guest vaddr = base + ro_off)
    struct.pack_into("<QQq", ro, rela_off - ro_off, slot, 1027, ro_off)
    f = bytearray(data_off + 0x1000)
    f[0x80:0x80 + len(code)] = code
    f[ro_off:ro_off + len(ro)] = ro
    f[0x10:0x14] = b"NRO0"
    struct.pack_into("<I", f, 4, mod_off)
    struct.pack_into("<I", f, 0x18, len(f))
    struct.pack_into("<6I", f, 0x20, 0, text_size, ro_off, 0x1000, data_off, 0x1000)
    struct.pack_into("<I", f, 0x38, 0x1000)
    return bytes(f), slot


class NroE2E(unittest.TestCase):
    def test_logical_imm_masks(self):
        self.assertEqual(decode_bit_masks(1, 0b000111, 0, True), 0xFF)         # and x,#0xff
        self.assertEqual(decode_bit_masks(0, 0b111100, 0, False), 0x55555555)
        self.assertIsNone(decode_bit_masks(0, 0b111111, 0, False))

    def test_synthetic_nro_runs(self):
        base = GUEST_TEXT_BASE
        # code at nro offset 0x80: adr x1, slot; ldr x2,[x1]; ldr w0,[x2]; and x0,x0,#0xff; ubfx x0,x0,#0,#7?; ret
        def prog(slot):
            return [adr(1, slot - 0x80),
                    0xF9400022,   # ldr x2, [x1]
                    0xB9400040,   # ldr w0, [x2]   (32-bit unsigned offset load)
                    0x92401C00,   # and x0, x0, #0xff
                    0xD65F03C0]
        _, slot = build_nro([0] * 5, 0)
        blob, slot = build_nro(prog(slot), 0x1234562A)  # low byte 0x2A = 42
        img = load_nro(blob, base)
        self.assertEqual(img.relocs_applied, 1)
        ptr = struct.unpack_from("<Q", img.image, slot)[0]
        self.assertEqual(ptr, base + (slot - 0x1000))  # guest vaddr, not host ptr
        lifted = lift_arm64_text_to_c(img.code, base + 0x80)
        joined = "\n".join(lifted.c_functions)
        self.assertNotIn("unhandled", joined)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "img.bin").write_bytes(bytes(img.image))
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so = asyncio.run(compile_chunks_to_shared_lib(
                chunk_files=chunks, cache_dir=root / "cache", output_so=root / "libgame.so", include_dir=INC))
            env = dict(os.environ, RECOMPDECK_SOCK_PATH=str(root / "s.sock"), RECOMPDECK_BLACKBOX_PATH=str(root / "bb"))
            async def run():
                p = await asyncio.create_subprocess_exec(str(RUNNER), "--lib", str(so),
                        "--load", f"{root/'img.bin'}@{base:X}", env=env,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                await p.communicate(); return p.returncode
            self.assertEqual(asyncio.run(run()), 42)

if __name__ == "__main__":
    unittest.main()


class IndirectBranch(unittest.TestCase):
    def test_blr_br_dispatch(self):
        import struct as st
        base = GUEST_TEXT_BASE
        # fn0: adr x9, fn1 ; blr x9 ; adr x9, fn2 ; mov x10,x0 ; br x9 (tail)
        # fn1: movz x0,#40 ; ret      fn2: add x0,x0,#2 ; ret
        insns = [adr(9, 0x24 - 0x0), 0xD63F0120, adr(9, 0x2C - 0x8), 0xD61F0120, 0xD65F03C0,
                 0, 0, 0, 0]
        # layout: 0:adr 4:blr 8:adr 0xC:br 0x10:ret(fn0 end) 0x14:movz 0x18:ret 0x1C:add 0x20:ret
        insns = [adr(9, 0x14), 0xD63F0120, adr(9, 0x1C - 8), 0xD61F0120, 0xD65F03C0,
                 0xD2800500, 0xD65F03C0, 0x91000800, 0xD65F03C0]
        lifted = lift_arm64_text_to_c(b"".join(st.pack("<I", w) for w in insns), base)
        joined = "\n".join(lifted.c_functions)
        self.assertNotIn("unhandled", joined)
        self.assertIn("recomp_call_pc", joined)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so = asyncio.run(compile_chunks_to_shared_lib(chunk_files=chunks, cache_dir=root / "cache",
                              output_so=root / "libgame.so", include_dir=INC))
            env = dict(os.environ, RECOMPDECK_SOCK_PATH=str(root / "s.sock"), RECOMPDECK_BLACKBOX_PATH=str(root / "bb"))
            async def run():
                p = await asyncio.create_subprocess_exec(str(RUNNER), "--lib", str(so), env=env,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                await p.communicate(); return p.returncode
            self.assertEqual(asyncio.run(run()), 42)
