# SPDX-License-Identifier: MIT
"""Versioned, line-based launch file shared by the title preparation step and
the native runner.

The format is specified in ``docs/LAUNCH_FILE.md``.  It is deliberately small
so that a C99 reader can parse it with fixed-size buffers: ASCII only, one
record per LF-terminated line, whitespace-separated tokens, ``0x``-prefixed
hexadecimal numbers, a fixed record vocabulary in a fixed order, and explicit
per-record and total limits.

``format_launch_file`` / ``write_launch_file`` produce the file and
``parse_launch_file`` / ``read_launch_file`` validate it strictly.  The writer
re-parses its own output, so anything it emits is accepted by the parser.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

LAUNCH_FILE_NAME = "recompdeck.launch"
LAUNCH_MAGIC = "recompdeck-launch"
LAUNCH_VERSION = 1

# Limits (shared with the C reader; see docs/LAUNCH_FILE.md).
MAX_FILE_BYTES = 64 * 1024
MAX_LINES = 256
MAX_LINE_CHARS = 511  # excluding the terminating LF
MAX_PATH_CHARS = 200
MAX_MODULES = 12
MAX_SEGMENTS = 36
MAX_INIT_ARRAYS = 16
MAX_INIT_ARRAY_COUNT = 0x100000
MAX_ENTRIES = 64
MAX_RELOCATION_COUNT = 0x1000000
MAX_FIXUPS = 64
MAX_FIXUP_BYTES = 64
BUILD_ID_HEX_DIGITS = 64

# Module names in platform load order; the rank is the position.
MODULE_LOAD_ORDER: Tuple[str, ...] = ("main",) + tuple(f"subsdk{i}" for i in range(10)) + ("sdk",)
_MODULE_RANK: Dict[str, int] = {name: idx for idx, name in enumerate(MODULE_LOAD_ORDER)}

SEGMENT_PERMS = ("r", "rw", "rx")
SAVE_RULES = ("per-title",)
ENTRY_CALL = "call"
ENTRY_INIT_ARRAYS = "init-arrays"

# Record order: every record kind has a rank; ranks must not decrease.
_RECORD_RANK = {
    "title": 1,
    "library": 2,
    "module": 3,
    "segment": 4,
    "relocations": 5,
    "init-array": 6,
    "entry": 7,
    "romfs": 8,
    "save": 9,
    "fixup": 10,
    "end": 11,
}

_HEX_NUMBER_RE = re.compile(r"0x[0-9A-Fa-f]{1,16}")
_BUILD_ID_RE = re.compile(r"[0-9A-Fa-f]{%d}" % BUILD_ID_HEX_DIGITS)
_FIXUP_BYTES_RE = re.compile(r"(?:[0-9A-Fa-f]{2}){1,%d}" % MAX_FIXUP_BYTES)
_PATH_COMPONENT_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
_TOKEN_SPLIT_RE = re.compile(r"[ \t]+")


class LaunchFileError(ValueError):
    """Raised when a launch file (or a spec to be written) is invalid."""

    def __init__(self, message: str, line: int = 0) -> None:
        self.line = line
        super().__init__(f"line {line}: {message}" if line else message)


@dataclass(frozen=True)
class LaunchModule:
    name: str
    base: int
    image_size: int
    build_id: str  # 64 uppercase hex digits (32 raw bytes)


@dataclass(frozen=True)
class LaunchSegment:
    module: str
    path: str
    address: int
    size: int
    perm: str


@dataclass(frozen=True)
class LaunchInitArray:
    address: int
    count: int


@dataclass(frozen=True)
class LaunchEntry:
    kind: str  # ENTRY_CALL or ENTRY_INIT_ARRAYS
    address: int = 0


@dataclass(frozen=True)
class LaunchFixup:
    build_id: str
    offset: int
    data: bytes


@dataclass
class LaunchSpec:
    title_id: int
    library: str
    modules: List[LaunchModule]
    relocations_path: str
    relocations_count: int
    segments: List[LaunchSegment] = field(default_factory=list)
    init_arrays: List[LaunchInitArray] = field(default_factory=list)
    entries: List[LaunchEntry] = field(default_factory=list)
    romfs: Optional[str] = None
    save_rule: str = "per-title"
    fixups: List[LaunchFixup] = field(default_factory=list)

    def entry_sequence_string(self) -> str:
        """Render the entry sequence in the runner's comma-separated form."""
        parts: List[str] = []
        for entry in self.entries:
            if entry.kind == ENTRY_INIT_ARRAYS:
                parts.append("init_arrays")
            else:
                parts.append(f"va:0x{entry.address:X}")
        return ",".join(parts)


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------


def _hex(value: int) -> str:
    return f"0x{value:X}"


def _parse_hex(token: str, what: str, line: int) -> int:
    if not _HEX_NUMBER_RE.fullmatch(token):
        raise LaunchFileError(f"malformed {what} {token!r} (expected 0x followed by 1-16 hex digits)", line)
    return int(token[2:], 16)


def validate_relative_path(path: str, line: int = 0) -> str:
    """Accept only a relative, '/'-separated path below the title directory."""
    if not path or len(path) > MAX_PATH_CHARS:
        raise LaunchFileError(f"path length must be 1..{MAX_PATH_CHARS}: {path!r}", line)
    for comp in path.split("/"):
        if not _PATH_COMPONENT_RE.fullmatch(comp):
            raise LaunchFileError(
                f"path {path!r} is not a relative path of [A-Za-z0-9._-] components "
                "(no absolute paths, no '.' or '..', no empty or hidden components)",
                line,
            )
    return path


def _check_build_id(token: str, line: int) -> str:
    if not _BUILD_ID_RE.fullmatch(token):
        raise LaunchFileError(f"build id must be exactly {BUILD_ID_HEX_DIGITS} hex digits: {token!r}", line)
    return token.upper()


# ---------------------------------------------------------------------------
# Semantic validation shared by writer and parser
# ---------------------------------------------------------------------------


def _module_for_range(modules: Sequence[LaunchModule], start: int, length: int) -> Optional[LaunchModule]:
    for mod in modules:
        if mod.base <= start and start + length <= mod.base + mod.image_size:
            return mod
    return None


def _validate_spec(spec: LaunchSpec) -> None:
    if not (0 < spec.title_id <= 0xFFFFFFFFFFFFFFFF):
        raise LaunchFileError("title id must be a non-zero 64-bit value")
    validate_relative_path(spec.library)
    validate_relative_path(spec.relocations_path)
    if spec.romfs is not None:
        validate_relative_path(spec.romfs)
    if spec.save_rule not in SAVE_RULES:
        raise LaunchFileError(f"unknown save rule {spec.save_rule!r}")

    if not spec.modules:
        raise LaunchFileError("at least one module (main) is required")
    if len(spec.modules) > MAX_MODULES:
        raise LaunchFileError(f"too many modules ({len(spec.modules)} > {MAX_MODULES})")
    if spec.modules[0].name != "main":
        raise LaunchFileError("the first module must be 'main'")
    prev_rank = -1
    by_name: Dict[str, LaunchModule] = {}
    for mod in spec.modules:
        rank = _MODULE_RANK.get(mod.name)
        if rank is None:
            raise LaunchFileError(f"unknown module name {mod.name!r}")
        if rank <= prev_rank:
            raise LaunchFileError(f"module {mod.name!r} is out of load order or duplicated")
        prev_rank = rank
        if mod.base % 0x1000 or mod.image_size <= 0 or mod.image_size % 0x1000:
            raise LaunchFileError(f"module {mod.name!r} base and size must be non-zero multiples of 0x1000")
        if mod.base + mod.image_size > 0xFFFFFFFFFFFFFFFF:
            raise LaunchFileError(f"module {mod.name!r} range overflows")
        _check_build_id(mod.build_id, 0)
        by_name[mod.name] = mod
    ranges = sorted((m.base, m.base + m.image_size, m.name) for m in spec.modules)
    for (_b0, e0, n0), (b1, _e1, n1) in zip(ranges, ranges[1:]):
        if b1 < e0:
            raise LaunchFileError(f"modules {n0!r} and {n1!r} overlap")

    if len(spec.segments) > MAX_SEGMENTS:
        raise LaunchFileError(f"too many segments ({len(spec.segments)} > {MAX_SEGMENTS})")
    prev_key: Tuple[int, int] = (-1, -1)
    for seg in spec.segments:
        mod = by_name.get(seg.module)
        if mod is None:
            raise LaunchFileError(f"segment refers to undeclared module {seg.module!r}")
        validate_relative_path(seg.path)
        if seg.perm not in SEGMENT_PERMS:
            raise LaunchFileError(f"unknown segment permission {seg.perm!r}")
        if seg.size <= 0 or not (mod.base <= seg.address and seg.address + seg.size <= mod.base + mod.image_size):
            raise LaunchFileError(f"segment {seg.path!r} lies outside module {seg.module!r}")
        key = (_MODULE_RANK[seg.module], seg.address)
        if key <= prev_key:
            raise LaunchFileError(f"segment {seg.path!r} is out of order (module load order, then address)")
        prev_key = key

    if not (0 <= spec.relocations_count <= MAX_RELOCATION_COUNT):
        raise LaunchFileError(f"relocation count must be 0..{_hex(MAX_RELOCATION_COUNT)}")

    if len(spec.init_arrays) > MAX_INIT_ARRAYS:
        raise LaunchFileError(f"too many init arrays ({len(spec.init_arrays)} > {MAX_INIT_ARRAYS})")
    for arr in spec.init_arrays:
        if not (1 <= arr.count <= MAX_INIT_ARRAY_COUNT):
            raise LaunchFileError(f"init array count must be 1..{_hex(MAX_INIT_ARRAY_COUNT)}")
        if arr.address % 8 or _module_for_range(spec.modules, arr.address, arr.count * 8) is None:
            raise LaunchFileError(f"init array {_hex(arr.address)} is unaligned or outside every module")

    if len(spec.entries) > MAX_ENTRIES:
        raise LaunchFileError(f"too many entries ({len(spec.entries)} > {MAX_ENTRIES})")
    init_steps = 0
    for entry in spec.entries:
        if entry.kind == ENTRY_INIT_ARRAYS:
            init_steps += 1
        elif entry.kind == ENTRY_CALL:
            if entry.address % 4 or _module_for_range(spec.modules, entry.address, 4) is None:
                raise LaunchFileError(f"entry {_hex(entry.address)} is unaligned or outside every module")
        else:
            raise LaunchFileError(f"unknown entry kind {entry.kind!r}")
    if init_steps > 1:
        raise LaunchFileError("the init-arrays entry may appear at most once")
    if init_steps and not spec.init_arrays:
        raise LaunchFileError("an init-arrays entry needs at least one init-array record")

    if len(spec.fixups) > MAX_FIXUPS:
        raise LaunchFileError(f"too many fixups ({len(spec.fixups)} > {MAX_FIXUPS})")
    for fix in spec.fixups:
        matches = [m for m in spec.modules if m.build_id.upper() == fix.build_id.upper()]
        if len(matches) != 1:
            raise LaunchFileError(f"fixup build id {fix.build_id} must match exactly one declared module")
        mod = matches[0]
        if not (1 <= len(fix.data) <= MAX_FIXUP_BYTES):
            raise LaunchFileError(f"fixup data must be 1..{MAX_FIXUP_BYTES} bytes")
        if fix.offset + len(fix.data) > mod.image_size:
            raise LaunchFileError(f"fixup at {_hex(fix.offset)} lies outside module {mod.name!r}")


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def format_launch_file(spec: LaunchSpec) -> str:
    """Render ``spec`` as launch-file text (LF line endings, trailing LF)."""
    _validate_spec(spec)
    lines: List[str] = [f"{LAUNCH_MAGIC} {LAUNCH_VERSION}"]
    lines.append(f"title 0x{spec.title_id:016X}")
    lines.append(f"library {spec.library}")
    for mod in spec.modules:
        lines.append(f"module {mod.name} {_hex(mod.base)} {_hex(mod.image_size)} {mod.build_id.upper()}")
    for seg in spec.segments:
        lines.append(f"segment {seg.module} {seg.path} {_hex(seg.address)} {_hex(seg.size)} {seg.perm}")
    lines.append(f"relocations {spec.relocations_path} {_hex(spec.relocations_count)}")
    for arr in spec.init_arrays:
        lines.append(f"init-array {_hex(arr.address)} {_hex(arr.count)}")
    for entry in spec.entries:
        if entry.kind == ENTRY_INIT_ARRAYS:
            lines.append(f"entry {ENTRY_INIT_ARRAYS}")
        else:
            lines.append(f"entry {ENTRY_CALL} {_hex(entry.address)}")
    if spec.romfs is not None:
        lines.append(f"romfs {spec.romfs}")
    lines.append(f"save {spec.save_rule}")
    for fix in spec.fixups:
        lines.append(f"fixup {fix.build_id.upper()} {_hex(fix.offset)} {fix.data.hex().upper()}")
    lines.append("end")
    text = "\n".join(lines) + "\n"
    # The writer must never emit a file its own parser rejects.
    parse_launch_file(text)
    return text


def write_launch_file(path: Path, spec: LaunchSpec) -> Path:
    data = format_launch_file(spec).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _expect_args(tokens: Sequence[str], count: int, line: int) -> None:
    if len(tokens) != count + 1:
        raise LaunchFileError(f"record {tokens[0]!r} takes {count} argument(s), got {len(tokens) - 1}", line)


def parse_launch_file(data: Union[str, bytes]) -> LaunchSpec:
    """Strictly parse launch-file text; raise ``LaunchFileError`` on any defect."""
    if isinstance(data, str):
        try:
            raw = data.encode("ascii")
        except UnicodeEncodeError:
            raise LaunchFileError("launch file must be ASCII") from None
    else:
        raw = bytes(data)
    if len(raw) > MAX_FILE_BYTES:
        raise LaunchFileError(f"launch file larger than {MAX_FILE_BYTES} bytes")
    if not raw.endswith(b"\n"):
        raise LaunchFileError("launch file must end with a line feed")
    for byte in raw:
        if byte > 0x7E or (byte < 0x20 and byte not in (0x09, 0x0A)):
            raise LaunchFileError(f"forbidden byte 0x{byte:02X} (ASCII text, LF line endings only)")
    lines = raw[:-1].decode("ascii").split("\n")
    if len(lines) > MAX_LINES:
        raise LaunchFileError(f"more than {MAX_LINES} lines")

    title_id: Optional[int] = None
    library: Optional[str] = None
    relocations: Optional[Tuple[str, int]] = None
    romfs: Optional[str] = None
    save_rule: Optional[str] = None
    modules: List[LaunchModule] = []
    segments: List[LaunchSegment] = []
    init_arrays: List[LaunchInitArray] = []
    entries: List[LaunchEntry] = []
    fixups: List[LaunchFixup] = []
    seen_end = False
    prev_rank = 0

    for idx, text in enumerate(lines, start=1):
        if len(text) > MAX_LINE_CHARS:
            raise LaunchFileError(f"line longer than {MAX_LINE_CHARS} characters", idx)
        stripped = text.strip(" \t")
        if not stripped:
            raise LaunchFileError("empty line", idx)
        tokens = _TOKEN_SPLIT_RE.split(stripped)
        if idx == 1:
            if len(tokens) != 2 or tokens[0] != LAUNCH_MAGIC:
                raise LaunchFileError(f"first line must be '{LAUNCH_MAGIC} {LAUNCH_VERSION}'", idx)
            if tokens[1] != str(LAUNCH_VERSION):
                raise LaunchFileError(f"unsupported launch file version {tokens[1]!r}", idx)
            continue
        if seen_end:
            raise LaunchFileError("content after 'end'", idx)
        kind = tokens[0]
        rank = _RECORD_RANK.get(kind)
        if rank is None:
            raise LaunchFileError(f"unknown record {kind!r}", idx)
        if rank < prev_rank:
            raise LaunchFileError(f"record {kind!r} is out of order", idx)
        prev_rank = rank

        if kind == "title":
            _expect_args(tokens, 1, idx)
            if title_id is not None:
                raise LaunchFileError("duplicate 'title' record", idx)
            if not re.fullmatch(r"0x[0-9A-Fa-f]{16}", tokens[1]):
                raise LaunchFileError("title id must be 0x followed by exactly 16 hex digits", idx)
            title_id = int(tokens[1][2:], 16)
            if title_id == 0:
                raise LaunchFileError("title id must be non-zero", idx)
        elif kind == "library":
            _expect_args(tokens, 1, idx)
            if library is not None:
                raise LaunchFileError("duplicate 'library' record", idx)
            library = validate_relative_path(tokens[1], idx)
        elif kind == "module":
            _expect_args(tokens, 4, idx)
            if len(modules) >= MAX_MODULES:
                raise LaunchFileError(f"more than {MAX_MODULES} modules", idx)
            name = tokens[1]
            if name not in _MODULE_RANK:
                raise LaunchFileError(f"unknown module name {name!r}", idx)
            modules.append(
                LaunchModule(
                    name=name,
                    base=_parse_hex(tokens[2], "module base", idx),
                    image_size=_parse_hex(tokens[3], "module size", idx),
                    build_id=_check_build_id(tokens[4], idx),
                )
            )
        elif kind == "segment":
            _expect_args(tokens, 5, idx)
            if len(segments) >= MAX_SEGMENTS:
                raise LaunchFileError(f"more than {MAX_SEGMENTS} segments", idx)
            if tokens[5] not in SEGMENT_PERMS:
                raise LaunchFileError(f"unknown segment permission {tokens[5]!r}", idx)
            segments.append(
                LaunchSegment(
                    module=tokens[1],
                    path=validate_relative_path(tokens[2], idx),
                    address=_parse_hex(tokens[3], "segment address", idx),
                    size=_parse_hex(tokens[4], "segment size", idx),
                    perm=tokens[5],
                )
            )
        elif kind == "relocations":
            _expect_args(tokens, 2, idx)
            if relocations is not None:
                raise LaunchFileError("duplicate 'relocations' record", idx)
            count = _parse_hex(tokens[2], "relocation count", idx)
            if count > MAX_RELOCATION_COUNT:
                raise LaunchFileError(f"relocation count above {_hex(MAX_RELOCATION_COUNT)}", idx)
            relocations = (validate_relative_path(tokens[1], idx), count)
        elif kind == "init-array":
            _expect_args(tokens, 2, idx)
            if len(init_arrays) >= MAX_INIT_ARRAYS:
                raise LaunchFileError(f"more than {MAX_INIT_ARRAYS} init-array records", idx)
            count = _parse_hex(tokens[2], "init array count", idx)
            if not (1 <= count <= MAX_INIT_ARRAY_COUNT):
                raise LaunchFileError(f"init array count must be 1..{_hex(MAX_INIT_ARRAY_COUNT)}", idx)
            init_arrays.append(LaunchInitArray(_parse_hex(tokens[1], "init array address", idx), count))
        elif kind == "entry":
            if len(entries) >= MAX_ENTRIES:
                raise LaunchFileError(f"more than {MAX_ENTRIES} entry records", idx)
            if len(tokens) >= 2 and tokens[1] == ENTRY_INIT_ARRAYS:
                _expect_args(tokens, 1, idx)
                entries.append(LaunchEntry(ENTRY_INIT_ARRAYS))
            elif len(tokens) >= 2 and tokens[1] == ENTRY_CALL:
                _expect_args(tokens, 2, idx)
                entries.append(LaunchEntry(ENTRY_CALL, _parse_hex(tokens[2], "entry address", idx)))
            else:
                raise LaunchFileError("entry record must be 'entry call <address>' or 'entry init-arrays'", idx)
        elif kind == "romfs":
            _expect_args(tokens, 1, idx)
            if romfs is not None:
                raise LaunchFileError("duplicate 'romfs' record", idx)
            romfs = validate_relative_path(tokens[1], idx)
        elif kind == "save":
            _expect_args(tokens, 1, idx)
            if save_rule is not None:
                raise LaunchFileError("duplicate 'save' record", idx)
            if tokens[1] not in SAVE_RULES:
                raise LaunchFileError(f"unknown save rule {tokens[1]!r}", idx)
            save_rule = tokens[1]
        elif kind == "fixup":
            _expect_args(tokens, 3, idx)
            if len(fixups) >= MAX_FIXUPS:
                raise LaunchFileError(f"more than {MAX_FIXUPS} fixups", idx)
            if not _FIXUP_BYTES_RE.fullmatch(tokens[3]):
                raise LaunchFileError(f"fixup data must be 1..{MAX_FIXUP_BYTES} bytes as hex digit pairs", idx)
            fixups.append(
                LaunchFixup(
                    build_id=_check_build_id(tokens[1], idx),
                    offset=_parse_hex(tokens[2], "fixup offset", idx),
                    data=bytes.fromhex(tokens[3]),
                )
            )
        elif kind == "end":
            _expect_args(tokens, 0, idx)
            seen_end = True

    if not seen_end:
        raise LaunchFileError("missing 'end' record (truncated file?)")
    for name, value in (("title", title_id), ("library", library), ("relocations", relocations), ("save", save_rule)):
        if value is None:
            raise LaunchFileError(f"missing required '{name}' record")
    assert title_id is not None and library is not None and relocations is not None and save_rule is not None

    spec = LaunchSpec(
        title_id=title_id,
        library=library,
        modules=modules,
        relocations_path=relocations[0],
        relocations_count=relocations[1],
        segments=segments,
        init_arrays=init_arrays,
        entries=entries,
        romfs=romfs,
        save_rule=save_rule,
        fixups=fixups,
    )
    _validate_spec(spec)
    return spec


def read_launch_file(path: Path) -> LaunchSpec:
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise LaunchFileError(f"launch file larger than {MAX_FILE_BYTES} bytes")
    return parse_launch_file(path.read_bytes())
