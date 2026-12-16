# SPDX-License-Identifier: MIT
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

STANDARD_EMU_ROOTS = (
    Path("/home/deck/.local/share/yuzu"),
    Path("/home/deck/.config/Ryujinx"),
    Path("/home/deck/.local/share/eden"),
    Path("/home/deck/Emulation/roms/switch"),
    Path("/home/deck/Emulation/bios"),
)


@dataclass(frozen=True)
class DiscoveryResult:
    prod_keys: Optional[Path]
    rom_files: List[Path]
    save_dirs: List[Path]


def scan_emulator_locations(roots: Sequence[Path] = STANDARD_EMU_ROOTS) -> DiscoveryResult:
    """Probe standard SteamOS/EmuDeck/SD card locations for prod.keys, .nsp/.xci, and NAND saves."""
    found_keys: Optional[Path] = None
    roms: List[Path] = []
    saves: List[Path] = []

    for root in roots:
        if not root.exists():
            continue
        if found_keys is None:
            for candidate in (root / "keys" / "prod.keys", root / "system" / "prod.keys", root / "prod.keys"):
                if candidate.is_file():
                    found_keys = candidate
                    break
        for ext in ("*.nsp", "*.xci"):
            roms.extend(sorted(root.rglob(ext)))
        nand_save = root / "nand" / "user" / "save"
        if nand_save.is_dir():
            saves.append(nand_save)

    return DiscoveryResult(prod_keys=found_keys, rom_files=roms, save_dirs=saves)
