# SPDX-License-Identifier: MIT
"""Compile freestanding aarch64 C with clang+lld and wrap into an NRO0 (no MOD0: static link at guest base)."""
import shutil, struct, subprocess, sys, tempfile
from pathlib import Path
BASE = 0x7100000000
HERE = Path(__file__).parent

REQUIRED_TOOLS = ("clang", "ld.lld", "llvm-objcopy", "llvm-objdump")


def missing_tools() -> list:
    """Names of the LLVM tools this builder needs that are not on PATH."""
    return [t for t in REQUIRED_TOOLS if shutil.which(t) is None]


def build(c_src: str, opt: str = "-O1", extra_flags=(), general_regs_only=True) -> bytes:
    missing = missing_tools()
    if missing:
        raise FileNotFoundError("aarch64 test builds need these LLVM tools on PATH: " + ", ".join(missing))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); (td / "t.c").write_text(c_src)
        cmd = ["clang", "--target=aarch64-none-elf", opt, *extra_flags, "-ffreestanding", "-fno-pic",
               "-fno-stack-protector", "-mno-outline-atomics",
               *(["-mgeneral-regs-only"] if general_regs_only else []),
               "-c", str(td / "t.c"), "-o", str(td / "t.o")]
        subprocess.check_call(cmd)
        subprocess.check_call(["ld.lld", "-T", str(HERE / "link.ld"), "-z", "max-page-size=4096", str(td / "t.o"), "-o", str(td / "t.elf")])
        subprocess.check_call(["llvm-objcopy", "-O", "binary", "--set-section-flags", ".bss=alloc,load,contents", str(td / "t.elf"), str(td / "t.bin")])
        raw = (td / "t.bin").read_bytes()  # starts at BASE+0x80
        secs = subprocess.check_output(["llvm-objdump", "-h", str(td / "t.elf")], text=True).splitlines()
        sz = {l.split()[1]: (int(l.split()[2], 16), int(l.split()[3], 16)) for l in secs if len(l.split()) >= 5 and l.split()[1].startswith(".")}
    text_sz = sz[".text"][0]
    ro = sz.get(".rodata", (0, 0x1000)); 
    ro_off = sz[".rodata"][1] - BASE if ".rodata" in sz else (0x80 + text_sz + 0xFFF) & ~0xFFF
    data_off = sz[".data"][1] - BASE if ".data" in sz else ro_off + 0x1000
    data_sz = sz.get(".data", (0, 0))[0]
    end = data_off + data_sz
    blob = bytearray(end); blob[0x80:0x80 + len(raw)] = raw[:end - 0x80]
    blob[0x10:0x14] = b"NRO0"; struct.pack_into("<I", blob, 0x18, end)
    struct.pack_into("<6I", blob, 0x20, 0, 0x80 + text_sz, ro_off, max(ro[0], 0), data_off, data_sz)
    bss = sz.get(".bss", (0, 0))[0]
    struct.pack_into("<I", blob, 0x38, bss)
    return bytes(blob)
