# Launch File Format (version 1)

The launch file tells the native runner how to start a prepared title. It is
written by `py_modules/title_prep.py` (through `py_modules/launch_file.py`)
as `recompdeck.launch` in the title directory and is meant to be read by a
small C99 parser with fixed-size buffers. The Python parser in
`py_modules/launch_file.py` is the reference implementation of the rules
below; the writer re-parses its own output, so a written file always passes.

## Lexical rules

- ASCII text only. Allowed bytes: printable ASCII (0x20-0x7E), horizontal tab
  (0x09) and line feed (0x0A). Carriage returns and all other control bytes
  are rejected.
- One record per line. Lines end with LF; the file must end with LF. Empty
  lines are rejected. There are no comments.
- A line is a sequence of tokens separated by one or more spaces or tabs.
  Leading and trailing spaces or tabs are ignored. The writer always uses a
  single space.
- Numbers are hexadecimal: `0x` followed by 1 to 16 hex digits (either case;
  the writer emits upper-case digits). No sign, no decimal numbers.
- Build ids are exactly 64 hex digits without `0x` (the 32 raw bytes of the
  module build id field). The writer emits upper case; comparisons ignore case.
- Paths are relative to the title directory (the directory holding the
  launch file): components separated by `/`, each matching
  `[A-Za-z0-9_-][A-Za-z0-9._-]*`. This forbids absolute paths, drive letters,
  backslashes, whitespace, empty components, `.` and `..` and hidden names.
  At most 200 characters.

## Limits

| Item | Limit |
| --- | --- |
| File size | 65536 bytes |
| Lines | 256 |
| Line length | 511 characters (without LF) |
| `module` records | 1..12 |
| `segment` records | 0..36 |
| `init-array` records | 0..16 (count per record 1..0x100000) |
| `entry` records | 0..64 |
| `relocations` count | 0..0x1000000 |
| `fixup` records | 0..64 (1..64 bytes each) |

## Records

The first line is always the header:

```
recompdeck-launch 1
```

A different magic or version is rejected. The remaining records must appear
in the order of this table (a record kind may not appear after a later kind):

| # | Record | Occurs | Meaning |
| --- | --- | --- | --- |
| 1 | `title <id>` | exactly 1 | Program id, `0x` + exactly 16 hex digits, non-zero. Taken from the program metadata file, never from a file name. |
| 2 | `library <path>` | exactly 1 | The recompiled library to load. |
| 3 | `module <name> <base> <size> <build-id>` | 1..12 | A loaded code module. `name` is `main`, `subsdk0`..`subsdk9` or `sdk`; records follow the load order `main, subsdk0..subsdk9, sdk`, so `main` is first and names are unique. `base` and `size` are non-zero multiples of 0x1000; module ranges must not overlap. |
| 4 | `segment <module> <path> <address> <size> <perm>` | 0..36 | A segment image copied to `address`. `module` must be declared; `[address, address+size)` must lie inside that module; `perm` is `r`, `rw` or `rx`. Ordered by module load order, then by address. The reader must check that the file is exactly `size` bytes. |
| 5 | `relocations <path> <count>` | exactly 1 | RDPA relocation patch file and its record count (see `native_runner/src/main.c`). |
| 6 | `init-array <address> <count>` | 0..16 | An initialiser array of `count` 8-byte slots; 8-byte aligned and inside one module. |
| 7 | `entry call <address>` / `entry init-arrays` | 0..64 | Startup sequence, executed in file order. `call` targets are 4-byte aligned and inside a module. `init-arrays` runs all init-array records; it may appear once and only when init-array records exist. |
| 8 | `romfs <path>` | 0..1 | Read-only data directory. |
| 9 | `save <rule>` | exactly 1 | Save-root rule. Version 1 defines only `per-title`: the save root is the runner's save base directory joined with the title id as 16 upper-case hex digits. |
| 10 | `fixup <build-id> <offset> <bytes>` | 0..64 | Pre-entry fixup: write `bytes` (1..64 bytes as hex digit pairs) at module offset `offset` of the module whose build id matches (exactly one module must match). Applied after relocations, before the first entry. |
| 11 | `end` | exactly 1 | Last line. Detects truncation; nothing may follow it. |

Any other first token is an unknown record and rejects the file. Every
record takes exactly the listed number of tokens.

## Example

```
recompdeck-launch 1
title 0x0123456789ABC000
library prep/libgame_multi.so
module main 0x7100000000 0x2000 00112233445566778899AABBCCDDEEFF00112233445566778899AABBCCDDEEFF
module sdk 0x7200000000 0x2000 FFEEDDCCBBAA99887766554433221100FFEEDDCCBBAA99887766554433221100
segment main prep/segments/main/rodata.bin 0x7100000400 0x800 r
segment main prep/segments/main/data.bin 0x7100000C00 0x200 rw
segment sdk prep/segments/sdk/rodata.bin 0x7200000400 0x800 r
segment sdk prep/segments/sdk/data.bin 0x7200000C00 0x200 rw
relocations prep/patches.bin 0x3
init-array 0x7100000C20 0x3
entry call 0x7200000060
entry init-arrays
entry call 0x7100000140
romfs romfs
save per-title
end
```

## Relation to the current runner command line

The runner today takes the same information as command-line options:
`--lib` (library), `--load <file>@<addr>` (segment), `--patches`
(relocations), `--init-array <addr>:<count>`, `RECOMPDECK_ENTRY_OFF`
(entry sequence; `LaunchSpec.entry_sequence_string()` renders it),
`--romfs` and `--save-dir`. A C reader for this file is a separate work item.
