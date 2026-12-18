# RecompDeck (`v0.0.1-dev`)

**SteamOS** çalıştıran **Steam Deck (LCD)**, **Steam Deck (OLED)** ve **Steam Machine (2026)** cihazlarına özel, yerel `ARM64 -> x86_64` statik yeniden derleme motoru ve **Decky Loader** eklentisi (`-mcpu=znver2`, RADV Vulkan + SDL3 + PipeWire, uyumluluk katmanı olmadan yerel yürütme).

> [!NOTE]
> Proje erken geliştirme aşamasındadır (`v0.0.1-dev`). Son kullanıcı için yalnızca yukarıdaki 3 SteamOS cihazı hedeflenir; derleme işlemleri cihaz üzerinde yerel yapılır ve SteamOS / Gamescope performans kontrolleriyle tam uyumlu çalışır.

## Hedef Cihazlar
- **Steam Deck LCD (800p / 60Hz):** Zen 2 yerli derleme, RADV Vulkan, canlı Dock geçişleri, Dual-LRA titreşim ve Gamescope TDP/FPS denetimi.
- **Steam Deck OLED (90Hz / HDR):** OLED panel zamanlaması, güç profili ve yüksek yenileme hızıyla kare senkronizasyonu.
- **Steam Machine (2026):** SteamOS masaüstü/TV ortamı için yüksek çözünürlüklü Vulkan ölçekleme ve performans profilleri.

## Dizin Yapısı
- `native_runner/` — Yerel C/C++ çalışma zamanı, Vulkan GPU yürütücüsü (`gpu_edenvk/`), donanım katmanı (`deck_hw/`) ve işletim sistemi servis köprüleri (`src/hle/`).
- `py_modules/` — ARM64->C99 dönüştürücü, sanal dosya sistemi (`PFS0`/`NSO0`), derleme hattı ve Decky arka uç yardımcıları.
- `src/` & `main.py` — Decky Loader arayüzü (Basit Konsol Menüsü / Geliştirici Modu) ve Python eklenti köprüsü.
- `recompforge/` — Hızlı çevrimdışı analiz ve paket hazırlama için Rust tabanlı yardımcı araç.
- `docs/` — Türkçe mimari ve teknik karar belgeleri.
- `tests/` — Birim ve entegrasyon doğrulama testleri.

## Doğrulama Testleri
Python testlerinin çoğu `native_runner/deck-recomp-runner` ikili dosyasını kullanır; önce onu derleyin (GCC 13+ veya Clang):
```bash
make -C native_runner -j"$(nproc)"
python3 -m unittest discover -s tests -v
cd recompforge && cargo test
```
