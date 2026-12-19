# Vendored third-party code

This file records every third-party component copied into
`native_runner/third_party/`: where it came from, which revision, under which
licenses, which subset was imported, and which files were changed locally after
import. All paths below are relative to `native_runner/third_party/`.

License texts sit next to each component. Every license text was downloaded
unmodified from the URL listed in the component's "License texts" entry. One
exception in line endings only: `xbyak/COPYRIGHT` uses CRLF line endings
upstream and is stored here with LF line endings; its text is otherwise
unmodified.

How revisions were determined: unless a section says otherwise, the vendored
files were compared byte for byte with the upstream repository at the stated
tag or commit (as committed in this repository, before working-tree line-ending
conversion). "Unknown" means no upstream revision reproduced the imported files.

Build usage: `Makefile` and `scripts/build_win_runner.py` compile
`volk/volk.c`, `miniaudio/miniaudio_impl.c`, the `sirit/src` sources and every
`*.cpp` file under `shader_recompiler/` into the native runner, and put
`vma`, `sirit/include`, `sirit/externals/SPIRV-Headers/include`, `eden_common`,
`fmt`, `boost` and `xbyak` on the header search path.

| Component | Path | Revision | SPDX license(s) |
| --- | --- | --- | --- |
| Shader recompiler | `shader_recompiler/` | unknown | GPL-2.0-or-later, GPL-3.0-or-later, WTFPL |
| Common support headers | `eden_common/` | unknown | GPL-2.0-or-later, GPL-3.0-or-later, BSD-3-Clause AND GPL-2.0-or-later, CC0-1.0 |
| Boost | `boost/` | 1.86.0 | BSL-1.0 |
| {fmt} | `fmt/` | 11.1.4 | MIT |
| sirit | `sirit/` (without `externals/`) | upstream commit 7b9a59b | BSD-3-Clause |
| SPIRV-Headers | `sirit/externals/SPIRV-Headers/` | upstream commit 1260380 | MIT |
| Vulkan-Headers | `vulkan/`, `vk_video/` | v1.4.371 | Apache-2.0 OR MIT |
| volk | `volk/` | upstream commit d22bc3b (header version 371) | MIT |
| Vulkan Memory Allocator | `vma/` | v3.5.0 | MIT |
| Xbyak | `xbyak/` | v7.40.1 | BSD-3-Clause |
| miniaudio | `miniaudio/miniaudio.h` | 0.11.26 | Unlicense OR MIT-0 |

## shader_recompiler

- Path: `shader_recompiler/`
- Upstream: the `src/shader_recompiler` directory of the Eden project,
  https://git.eden-emu.dev/eden-emu/eden (itself derived from the earlier
  yuzu project; file headers carry copyright lines of both projects).
- Version: unknown; imported in commit
  `60d61452a03e121b2bb3ef826e6100b70ea17c27` on 2026-12-17. Upstream `master`
  has since been restructured (C++ modules, `std::format`), so 125 of the 189
  imported files no longer match it and the import revision could not be
  identified.
- License: every file carries `GPL-2.0-or-later`; 64 files additionally carry
  a `GPL-3.0-or-later` line for later upstream changes, so those files are
  effectively GPL-3.0-or-later.
  `frontend/maxwell/translate/impl/logic_operation_three_input_lut3.py`
  (a generator script, not compiled) is `WTFPL`.
- Imported subset: 189 files: top-level headers, `backend/bindings.h`,
  `backend/spirv/`, `frontend/ir/`, `frontend/maxwell/` (including
  `translate/` and `translate/impl/`) and `ir_opt/`. 140 `*.cpp` files are
  compiled into the native runner. Other upstream backends (GLSL, GLASM) are
  not included.
- Local modifications after import:
  - `frontend/maxwell/decode.cpp` (line 49): commit
    `4fd801db04e27a3188167370d4a3f15310a8a490` (PR #92) replaced the
    assert-and-return-NOP fallback for an undecodable instruction with a thrown
    `Shader::InvalidArgument`.
  - Whether any file was edited at import time cannot be determined, because
    the import revision is unknown and differences can therefore not be
    separated from upstream changes.
- License texts:
  - `shader_recompiler/LICENSE-GPL-2.0.txt` from
    https://www.gnu.org/licenses/old-licenses/gpl-2.0.txt
  - `shader_recompiler/LICENSE-GPL-3.0.txt` from
    https://www.gnu.org/licenses/gpl-3.0.txt
  - `shader_recompiler/LICENSE-WTFPL.txt` from
    https://raw.githubusercontent.com/spdx/license-list-data/main/text/WTFPL.txt

## eden_common

- Path: `eden_common/common/`
- Upstream: the `src/common` directory of the Eden project,
  https://git.eden-emu.dev/eden-emu/eden, for the files listed as upstream
  below.
- Version: unknown; imported in commit
  `60d61452a03e121b2bb3ef826e6100b70ea17c27` on 2026-12-17. Several of these
  headers no longer exist under the same name upstream.
- Upstream files and their licenses (from each file's own SPDX header):
  - `alignment.h`: GPL-3.0-or-later and CC0-1.0
  - `bit_field.h`: GPL-3.0-or-later and (BSD-3-Clause AND GPL-2.0-or-later)
  - `bit_util.h`, `common_funcs.h`, `common_types.h`, `swap.h`:
    GPL-3.0-or-later and GPL-2.0-or-later
  - `div_ceil.h`: GPL-2.0-or-later
- First-party compatibility code (not upstream code): `assert.h`,
  `logging.h`, `settings.h`, `container/unordered_map.h` and
  `container/unordered_set.h` are small replacement headers written for this
  project so that `shader_recompiler/` builds without the rest of the upstream
  `common` library. They carry an `SPDX-License-Identifier: MIT` line and no
  upstream copyright line. Their licensing follows the first-party license
  decision, which has not been made yet (see `NOTICE.txt`).
- Imported subset: the 7 upstream headers listed above.
- Local modifications after import: none recorded in Git history.
- License texts:
  - `eden_common/LICENSE-GPL-2.0.txt` from
    https://www.gnu.org/licenses/old-licenses/gpl-2.0.txt
  - `eden_common/LICENSE-GPL-3.0.txt` from
    https://www.gnu.org/licenses/gpl-3.0.txt
  - `eden_common/LICENSE-BSD-3-Clause.txt` from
    https://raw.githubusercontent.com/spdx/license-list-data/main/text/BSD-3-Clause.txt
    (SPDX template; the copyright holders are named in `bit_field.h`)
  - `eden_common/LICENSE-CC0-1.0.txt` from
    https://raw.githubusercontent.com/spdx/license-list-data/main/text/CC0-1.0.txt

## Boost

- Path: `boost/boost/`
- Upstream: Boost C++ Libraries, https://www.boost.org/ (modular sources at
  https://github.com/boostorg)
- Version: 1.86.0 (`BOOST_LIB_VERSION "1_86"`). All 232 vendored headers are
  byte-identical to the `boost-1.86.0` tags of `boostorg/config`,
  `boostorg/assert`, `boostorg/intrusive`, `boostorg/move` and
  `boostorg/container`.
- License: BSL-1.0
- Imported subset: imported in full in commit
  `60d61452a03e121b2bb3ef826e6100b70ea17c27` on 2026-12-17, then reduced to
  232 headers in commit `a9a8e8965210d4b3eafc50272adb81e9be4a778c` (PR #132)
  on 2026-12-19: `config/` (90), `intrusive/` (59), `move/` (40),
  `container/` (37) and the top-level `assert.hpp`, `config.hpp`,
  `cstdint.hpp`, `current_function.hpp`, `limits.hpp`, `version.hpp`.
  Header-only; used by `shader_recompiler/`.
- Local modifications after import: none.
- License text: `boost/LICENSE_1_0.txt` from
  https://raw.githubusercontent.com/boostorg/boost/boost-1.86.0/LICENSE_1_0.txt

## {fmt}

- Path: `fmt/fmt/`
- Upstream: https://github.com/fmtlib/fmt
- Version: 11.1.4 (`FMT_VERSION 110104`); all 14 headers are byte-identical to
  tag `11.1.4`. Imported in commit `60d61452a03e121b2bb3ef826e6100b70ea17c27`
  on 2026-12-17.
- License: MIT (the upstream license file also grants an optional exception
  for object-code redistribution)
- Imported subset: the public headers from `include/fmt/`; used header-only
  (`-DFMT_HEADER_ONLY`).
- Local modifications after import: none.
- License text: `fmt/LICENSE` from
  https://raw.githubusercontent.com/fmtlib/fmt/11.1.4/LICENSE

## sirit

- Path: `sirit/include/`, `sirit/src/`
- Upstream: https://github.com/ReinUsesLisp/sirit
- Version: unknown; imported in commit
  `07379bd94b1684f9033c5b988d041856d9e9f07d` on 2026-12-17. The 23 imported
  files, as imported, are byte-identical to upstream commit
  `7b9a59b7c803df9f861b6d5619a75ef3e46bbed5` (the upstream head at the time of
  this check).
- License: BSD-3-Clause (stated in each file header and the upstream license
  file)
- Imported subset: `include/sirit/sirit.h` and `src/` (all sources are
  compiled into the native runner).
- Local modifications after import (commit
  `60d61452a03e121b2bb3ef826e6100b70ea17c27`, 2026-12-17):
  - `include/sirit/sirit.h`: added a `PatchDeferredPhi` overload that can
    rewrite both value and parent block, and `OpGroupNonUniformQuadBroadcast`.
  - `src/sirit.cpp`: implementation of the new `PatchDeferredPhi` overload.
  - `src/instructions/group.cpp`: implementation of
    `OpGroupNonUniformQuadBroadcast`.
- License text: `sirit/LICENSE.txt` from
  https://raw.githubusercontent.com/ReinUsesLisp/sirit/7b9a59b7c803df9f861b6d5619a75ef3e46bbed5/LICENSE.txt

## SPIRV-Headers

- Path: `sirit/externals/SPIRV-Headers/include/spirv/unified1/`
- Upstream: https://github.com/KhronosGroup/SPIRV-Headers
- Version: upstream commit `126038020c2bd47efaa942ccc364ca5353ffccde` (the
  revision the sirit repository pins as its submodule); all 42 files are
  byte-identical to it. Imported in commit
  `07379bd94b1684f9033c5b988d041856d9e9f07d` on 2026-12-17.
- License: MIT (Khronos MIT-style terms; see the license file)
- Imported subset: `include/spirv/unified1/` only; header-only.
- Local modifications after import: none.
- License text: `sirit/externals/SPIRV-Headers/LICENSE` from
  https://raw.githubusercontent.com/KhronosGroup/SPIRV-Headers/126038020c2bd47efaa942ccc364ca5353ffccde/LICENSE

## Vulkan-Headers

- Paths: `vulkan/` (`vk_platform.h`, `vulkan.h`, `vulkan_core.h`) and
  `vk_video/` (12 video codec headers included by `vulkan_core.h`)
- Upstream: https://github.com/KhronosGroup/Vulkan-Headers
- Version: v1.4.371 (`VK_HEADER_VERSION 371`); all 15 headers are
  byte-identical to tag `v1.4.371`. Imported in commit
  `07379bd94b1684f9033c5b988d041856d9e9f07d` on 2026-12-17.
- License: Apache-2.0 OR MIT
- Imported subset: the three core C headers from `include/vulkan/` and all of
  `include/vk_video/`; header-only.
- Local modifications after import: none.
- License texts (they cover both `vulkan/` and `vk_video/`):
  - `vulkan/LICENSE.md` from
    https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.4.371/LICENSE.md
  - `vulkan/LICENSE-Apache-2.0.txt` from
    https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.4.371/LICENSES/Apache-2.0.txt
  - `vulkan/LICENSE-MIT.txt` from
    https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.4.371/LICENSES/MIT.txt

## volk

- Path: `volk/`
- Upstream: https://github.com/zeux/volk
- Version: upstream commit `d22bc3b00f04a76a21628cdc25fd2a3f2dfe7b08`
  ("Update to 1.4.371", `VOLK_HEADER_VERSION 371`); `volk.c` and `volk.h` are
  byte-identical to it. Imported in commit
  `07379bd94b1684f9033c5b988d041856d9e9f07d` on 2026-12-17.
- License: MIT (stated in `volk.h`)
- Imported subset: `volk.c`, `volk.h`; `volk.c` is compiled into the native
  runner.
- Local modifications after import: none.
- License text: `volk/LICENSE.md` from
  https://raw.githubusercontent.com/zeux/volk/d22bc3b00f04a76a21628cdc25fd2a3f2dfe7b08/LICENSE.md

## Vulkan Memory Allocator

- Path: `vma/vk_mem_alloc.h`
- Upstream: https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator
- Version: v3.5.0; byte-identical to `include/vk_mem_alloc.h` at tag
  `v3.5.0`. Imported in commit `07379bd94b1684f9033c5b988d041856d9e9f07d` on
  2026-12-17.
- License: MIT (stated in the header)
- Imported subset: the single header.
- Local modifications after import: none.
- License text: `vma/LICENSE.txt` from
  https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/v3.5.0/LICENSE.txt

## Xbyak

- Path: `xbyak/xbyak/`
- Upstream: https://github.com/herumi/xbyak
- Version: v7.40.1 (`VERSION = 0x7401`). Imported in commit
  `4e901b55ffac05c7a7cb07ae5569a0906cdee262` (PR #155) on 2026-12-19.
- License: BSD-3-Clause ("modified new BSD license" in the header)
- Imported subset: `xbyak.h`, `xbyak_bin2hex.h`, `xbyak_mnemonic.h`,
  `xbyak_util.h`; header-only.
- Local modifications: `xbyak_util.h` differs from tag `v7.40.1` in one line
  (line 1348, already in the import commit `4e901b5`): the
  `XBYAK_WINSDK_HAS_EFFICIENCY_CLASS` detection is additionally guarded with
  `!defined(__MINGW32__)`, with a trailing comment, because the MinGW-w64
  headers lack the `EfficiencyClass` field. The other three headers are
  byte-identical to the tag.
- License text: `xbyak/COPYRIGHT` from
  https://raw.githubusercontent.com/herumi/xbyak/v7.40.1/COPYRIGHT

## miniaudio

- Path: `miniaudio/miniaudio.h`
- Upstream: https://github.com/mackron/miniaudio
- Version: 0.11.26; byte-identical to tag `0.11.26`. Imported in commit
  `473265519c97b8826a5918fb5d6f74d928275165` on 2026-12-17.
- License: Unlicense OR MIT-0 (public-domain dedication or MIT No
  Attribution, at the user's choice)
- Imported subset: the single-file library header.
- Local modifications after import: none.
- First-party compatibility code (not upstream code): `miniaudio/miniaudio_cfg.h`
  (backend selection) and `miniaudio/miniaudio_impl.c` (the translation unit
  that compiles the library) were written for this project and carry an
  `SPDX-License-Identifier: MIT-0` line. `miniaudio_cfg.h` was changed in
  commit `d76df8e618fc590021720236978a3ea2b3b4d098` on 2026-12-18 to select the
  Windows audio backends on `_WIN32`.
- License text: `miniaudio/LICENSE` from
  https://raw.githubusercontent.com/mackron/miniaudio/0.11.26/LICENSE
