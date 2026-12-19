# RecompDeck Copilot Instructions

RecompDeck (`0.0.1`) is a native ARM64-to-x86_64 static recompilation engine, host runtime (`native_runner`), and Decky Loader plugin.

## Target Platform & Scope
- **SteamOS / Linux only:** RecompDeck targets **Steam Deck LCD**, **Steam Deck OLED**, and **Steam Machine (2026)** on SteamOS / Linux.
- **Windows is dev-only:** Local Windows builds/tests exist solely for developer convenience. Never expose Windows as a user-facing platform option, runtime target, or support target in UI, documentation, or issue/discussion templates.
- **English-only repository:** All source code, comments, documentation, templates, commit messages, and PR titles/descriptions must be in English.
- **Clean naming & zero assets:** Never mention third-party game titles, third-party console/brand names, or emulator names in any new repository text: code, identifiers, comments, docs, tests, commits, PRs, and metadata. The only exceptions are vendored code under `native_runner/third_party/` and the license attribution its licenses require. Do not reuse legacy identifiers that embed such names in new files or symbols. Never commit, embed, or reference decryption keys, firmware, or game dumps. New code must not add key handling and must accept only game folders the user has already extracted; the remaining key and container handling is being removed (#183).

## Native Runner & ABI Invariants (`native_runner/`)
- **Strict C99 & C++20 builds:** C files in `native_runner/` must compile without warnings under `-std=c99 -Wall -Wextra -Werror` (and C++ files under `-std=c++20 -Wall -Wextra -Werror`).
- **Guest memory safety:** Always validate guest address ranges with `hle_guest_range_ok` (or `hle_internal_guest_range_ok`) before reading/writing guest memory, and avoid integer overflows and TOCTOU file-path races.
- **`libgame.so` ABI isolation:** Recompiled game modules (`libgame.so`) communicate exclusively through `RecompHostAPI_v1` (`native_runner/include/recomp_host_api.h`, entry symbol `recomp_module_entry`). Do not link `libgame.so` directly against SDL3, `libvulkan`, or host runner globals, and never break existing `RecompHostAPI_v1` field offsets (new v1 extensions must be trailing fields guarded by `struct_size`).

## Decky Plugin & Tooling (`src/`, `main.py`, `plugin.json`)
- Keep version metadata at `0.0.1` unless a release bump is explicitly requested.
- TypeScript changes must pass `npm run typecheck` (`tsc --noEmit`) and bundle cleanly with `npm run build` (`rollup -c`).
- Maintain dual-mode UX expectations: keep the default console experience simple and gate advanced/developer controls behind Developer Mode.

## PR Review Checklist
When reviewing pull requests, flag:
1. Any user-facing Windows option or non-SteamOS target assumption.
2. Unchecked guest memory access, integer overflow, TOCTOU patterns, or `-Wall -Wextra -Werror` regressions in C99/C++20 code.
3. Breaking changes to `RecompHostAPI_v1` or direct `libgame.so` coupling to host libraries.
4. Any keys, firmware, game dumps, non-English repo text, or third-party game, console/brand, or emulator names (vendored code and its license attribution excepted).
