# RecompDeck — Birleştirilmiş Tam Mimari, Rakip Analizi, Telemetri ve Geliştirme Arşivi (v2.0)

Bu doküman; RecompDeck projesinin tüm kesinleşmiş mimari kurallarını, emülatör/doğal port araştırmasından eklenen özellikleri, Steam Deck donanım/Dock/bulut/LAN katmanlarını, `/dev/shm` ikili kara kutu telemetrisini ve Faz 1–4 dil evrimi yol haritasını özetler.

## 1. Çekirdek Mimari Kurallar
- **%100 Saf Linux ELF**: Proton/`.exe` yok. `zig cc -target x86_64-linux-gnu.2.35 -mcpu=znver2 -O3 -fno-plt -fPIC -shared -Wl,-Bsymbolic -flto=thin`.
- **Tek `libgame.so` + Parçalı Nesne Önbelleği**: 2.000 fonksiyonluk `.o` önbelleği (`cache/build_chunks/<TitleID>/`), geri dönüş için `libgame.prev.so`, DLC'ler sıfır derleme ile veri olarak bağlanır.
- **Sabit C ABI (`recomp_host_api.h`)**: `RecompHostAPI_v1` ve `deck-recomp-runner --run <TitleID>`.
- **Resmi SteamOS Saflığı**: `sudo` veya `vm.mmap_min_addr=0` yok (`guest_base` sanal bellek arenası).

## 2. Modül Haritası
- **Decky UI & Backend**: `plugin.json`, `package.json`, `rollup.config.js`, `src/index.tsx`, `main.py`
- **Native Runner & Donanım**: `native_runner/include/recomp_host_api.h`, `native_runner/src/{main.c,blackbox_shm.c,dual_unwinder.c}`, `native_runner/deck_hw/{lra_haptics.c,dock_monitor.c,deck_input.c}`
- **Python Orkestratör & Araçlar**: `py_modules/{compiler_pipeline.py,auto_discovery.py,diagnostics.py,cloud_drive.py,lan_archive.py,ldn_discovery.py,patch_loader.py}`
- **Rust Başsız Derleyici (Faz 4)**: `recompforge/{Cargo.toml,src/lib.rs,src/main.rs}`
- **Antigravity Skills**: `.agent/skills/{recomp-abi-and-zig,decky-dual-mode-ux,blackbox-telemetry,steamos-hardware-integration}/SKILL.md`
