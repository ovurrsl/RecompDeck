# RecompDeck Code Review Rules

- **C99 and Memory Safety (`native_runner/`):** All C files must compile cleanly with `-std=c99 -Wall -Wextra -Werror`. 512 GiB `PROT_NONE` guest arena addresses must never be accessed directly without `hle_guest_range_ok` validation.
- **ABI Isolation (`libgame.so`):** The generated `libgame.so` must never link against SDL3 or Vulkan; only `deck-recomp-runner` loads system `libSDL3.so.0`, `libvulkan.so.1`, and `libpipewire-0.3.so.0` dynamically via `dlopen`.
- **Data Separation:** Keys, firmware, and game files are never embedded in source code or committed to the repository. New code must not add key handling and must accept only game folders the user has already extracted; the remaining key and container handling is being removed (#183). Third-party game titles, console or brand names, and emulator names must not appear in new repository text, including descriptions and metadata fields; vendored code and the license attribution it requires are the only exceptions.
- **Version:** Because the project is in early development, the version remains `0.0.1`.
