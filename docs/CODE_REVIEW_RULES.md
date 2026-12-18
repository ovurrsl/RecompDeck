# RecompDeck Code Review Rules

- **C99 and Memory Safety (`native_runner/`):** All C files must compile cleanly with `-std=c99 -Wall -Wextra -Werror`. 512 GiB `PROT_NONE` guest arena addresses must never be accessed directly without `hle_guest_range_ok` validation.
- **ABI Isolation (`libgame.so`):** The generated `libgame.so` must never link against SDL3 or Vulkan; only `deck-recomp-runner` loads system `libSDL3.so.0`, `libvulkan.so.1`, and `libpipewire-0.3.so.0` dynamically via `dlopen`.
- **Data Separation:** Local keys and game files are never embedded in source code or committed to the repository, and are provided by the user at runtime; third-party brand or game names must not appear in descriptions or metadata fields.
- **Version:** Because the project is in early development, the version remains `0.0.1`.
