# RecompDeck – Yerelde Devam Rehberi

## Kurulum (Windows PC veya Deck)
- Python 3.12, Node 22, Rust, gcc, clang + lld (llvm-objcopy, llvm-objdump) gerekir (testler için).
- `cd native_runner && make` → `deck-recomp-runner`
- `python3 -m unittest discover -s tests` (Linux/Deck'te tamamı; Windows'ta WSL2 kullan veya en azından platform-bağımsız testler koşar).
- Windows'ta C compile-check: `pip install ziglang` → `python -m ziglang cc -target x86_64-linux-gnu.2.35 ... -fsyntax-only/-c` (runner'ın tamamı `-Wall -Wextra -Werror` ile derlenir+linklenir; ELF burada çalıştırılamaz).
- `npm install && npm run build` → `dist/index.js`
- `python3 scripts/package_decky_plugin.py` → `build/RecompDeck-v2.0.0.zip` (runner build edilmediyse hata verir; dev paketi için `--allow-no-runner`)

## Bugün çalışan
- Lifter: tamsayı A64 çekirdeği, BL/BLR/BR dispatch, atomikler, NEON/FP grubu (vektör, scalar FP, lane/permute ops), 39-bit guest_base.
- Gerçek clang aarch64 çıktısı → NRO → lift → derle → runner → çıkış kodu = host gcc ile aynı.
- Faz A: killpg duraklatma, LTO kapısı, nm -D sembol kilidi, monotonic_ns, bin/ zip düzeni.
- .eh_frame fonksiyon keşfi: CIE/FDE parser + NSO .rodata taraması (`find_eh_frame_functions`) → pipeline `extra_starts`; BR jump-table'ları intra-function switch olarak emit edilir.
- HLE kernel (`native_runner/src/hle_kernel.{c,h}`, Makefile + `main.c` bağlantılı): SetHeapSize, QueryMemory, ExitProcess, SleepThread, GetCurrentProcessHandle, CloseHandle, WaitSynchronized, ConnectNamedPort (sm:/hid/vi:/fsp-srv/audout:u lookup), SendSyncRequest, Break, OutputDebugString, GetInfo. Mode 2 SVC spoof tablosu HLE'den önce uygulanır.
- Crash forensics: `RecompHostAPI_v1.snapshot_regs` (trailing slot) — lifter `recomp_call_pc`'de, runner her SVC'de snapshotalar; handler X0–X30 + SP + NZCV döker. Save durability: `flush_saves` artık `save_staging/*.tmp` dosyalarını `atomic_save_commit` ile journal'lar.
- Loose ExeFS desteği: çıkarılmış `<exefs>/main` dizini (örn. nsptools dump'ı) doğrudan derlenebilir — `resolve_exefs_main_slice` + sibling `romfs/` mount'u; retail NSP için NCA şifre çözme katmanı hâlâ yok. Pipeline fazları `logging` ile loglanır (resolve/extract/eh_frame/lift/partition/compile/link/audit); sürücü scripti (`build/_compile_botw.py`) stdout'a bağlar.
- ABI audit `nm` yoksa ELF dynsym parser'a düşer (`_undefined_symbols_via_elf` + `_elf_needed_libraries`); zig/lld'nin versiyonsuz sembolleri DT_NEEDED allowlist'i ile kabul edilir, vk/SDL önekleri her durumda reddedilir.

## Henüz yok (öncelik sırası)
1. performans (yazmaç yerelleştirme, ölü bayrak eleme)
2. HLE/IPC gerçek kanal semantiği (sm:/hid/vi/fsp/audout şu an Result=0 stub + handle lookup)
3. SDL3 + Vulkan (runner)  4. GPU çevirisi (edenvk)
5. Gerçek oyunla uçtan uca çalıştırma: BOTW libgame.so derleniyor (aşağıya bak); runner ile çalıştırma + `sdk`/`subsdk0` modüllerinin linklenmesi (SVC'ler orada) bekliyor.

## Deck notları (cihazda doğrulandı, 2026-12-15)
- Decky v3 sandbox'ı plugin dizinini `sys.path`'e eklemez: `main.py` kendi dizinini insert eder. Bu olmadan backend hiç başlamaz (`ModuleNotFoundError: py_modules`) ve tüm RPC'ler ölü olur — frontend JS yüklenmeye devam eder, UI yanıltır.
- Developer/telemetry/dropzone toggle'ları `~/homebrew/data/RecompDeck/settings.json`'a persist edilir, açılışta geri yüklenir (restart'ta sunucular kendiliğinden ayağa kalkar).
- Deploy: `scp main.py deck@steamdeck.local:~/homebrew/plugins/RecompDeck/` → Decky plugin'i otomatik reload eder (yeni log dosyası oluşur). Canlı doğrulama: `http://192.168.10.103:8484/` (Dropzone), `:8485/snapshot` (telemetry JSON).
- Runtime modlar: `<games>/<title_id>/mods/` altına `.pchtxt`/`.ips` at, launch'ta runner'a `--patch-script` olarak gider (guest arena'ya uygulanır).

## BOTW ilk gerçek derleme (Deck, 2026-12-15)
- `~/botw/exefs/main` → `~/botw/libgame.so` (763 MB) + `libgame.recomp_pcs`: 131.210 fonksiyon, 66 chunk, ABI audit geçti. Sürücü: `build/_compile_botw.py` (Deck'te `/tmp/_compile_botw.py`, `systemd-run --user --unit=botw-compile` ile — düz `nohup` SSH oturumu kapanınca ölüyor).
- Kritik düzeltme: lifter her fonksiyona *diğer tüm fonksiyonların* prototiplerini ekliyordu → O(F²) çıktı. İlk koşu 57 dk'da 11.9 GB RAM + 7.2 GB swap ile OOM öldü (log 0 byte — SIGKILL). Bildirimler artık chunk başına bir kez (`partition_functions_to_chunks(decl_pcs=...)`); BOTW lift'i ~7 dk / ~0.8 GB.
- Büyük chunk'lar (`>28 MB`) `-O0` ile derlenir: BOTW chunk_006 (48 MB, ~12k satırlık fonksiyonlar + dev switch'ler) `-O3`'te 15+ dk'da bitmedi, `-O0` ~6 dk. Gelecek iş: bayt-cap'li partition + dev fonksiyonların bölünmesi (0x710033xxxx bölgesi).
- eh_frame taraması BOTW'da 124.682 FDE aralığı buldu (BL-keşfi ~50k idi) — fonksiyon sınırlarının çoğu eh_frame'den geliyor; tarama 1.1 sn.

## NEON/FP düzeltmeleri (2026-12-15, Deck differential 6/6)
- CRC maskesi, FRECPS/FRSQRTS formülleri, FCVTZS/ZU saturasyonu, üç-same-long (SADDL/UADDL/SUB/SMULL/UMULL/SMLAL/UMLAL — dest her zaman tam 128-bit), SSHLL/USHLL, ADDW/SUBW, SSHL/USHL (register), INS elt→elt, MOV elt→scalar, tamsayı unscaled-LS'nin FP yüklemelerini yutması — hepsi Unicorn ground-truth ile doğrulandı. Deck: `NeonDifferential` 6 program × {-O1,-O2} + Differential/ClangNro yeşil.
- BOTW disktaki `~/botw/libgame.so` **eski lifter ile** derlendi (15 Ara düzeltmeleri öncesi) — gerçek boot denemesinden önce çok-modüllü rebuild şart.

## nnrtld sözleşmesi ve entry zinciri (2026-12-15)
- NSO `.text+0` loader header: `[version, mod0_off, dynamic_off]`. MOD0 (`"MOD0"` magic) `.rodata`'da; dynamic tablo `dynamic_off` + küçük header (ana modülde 4 B, sdk'de 8 B — parser en uzun geçerli run'ı seçer). 24 B'lik entry'ler `{a0,a1,slot,a3,type,aux}`: `0x101`=RELATIVE (`*slot += module_base`), `0x401`=data import, `0x402`=func import (PLT GOT slotu); `aux` = o modülün dynsym indeksi. BOTW main: 1621 entry (1137 RELATIVE + 484 import).
- GOT slotlarının ilk değeri PLT0 stub adresi (0x159FE50); PLT stub'ları metin sonunda 16 B'lik `adrp x16/ldr x17/add/br x17` dizileri. PLT0 vb. BL-keşfine girmeyen başlangıçlar `py_modules/nso_rtld.py:discover_extra_starts` ile bulunur (BOTW main: +460 start). dynsym/dynstr `.rodata`'da yapısal olarak bulunur (uzun sembol-string run'ı + stride-24 tarama); BOTW main: 510 sym (488 import + 22 export: `_init`=0xE8E0, `nninitStartup`=0x710, `nnMain`=0xC61540...).
- **Entry zinciri:** rtld → `_init` (0xE8E0) → sdk importları `__nnmusl_init_dso` + `nn::ro::ProtectRelro` → `.init_array` döngüsü (data+0xD0…+0xC8 arası **1040 fonksiyon**) → `nninitStartup` (0x710, heap) → `nnMain` (0xC61540). `recomp_module_entry` (base+0) sadece 16 B'lik rtld header stub'ına gider — gerçek giriş `_init`'tir.
- Descriptor struct (`0x7101D66000`): rtld'nin doldurduğu bölüm sınırları; `+0xC8/+0xD0` = init_array sonu/başı, `+0xF0/+0xF8` = modül kayıt tablosu base/end (rtld boş tablo olarak kurar), kayıt yardımcısı text+0x10.

## Çok-modüllü derleme (2026-12-15)
- `py_modules/nso_rtld.py`: `parse_module_rtld` (dynamic + dynsym), `discover_extra_starts`. `compiler_pipeline.build_multi_module_to_libgame(specs)`: main/sdk/subsdk0 ayrı guest base'lerde (`0x7100000000`/`0x7200000000`/`0x7300000000`) lift edilir, tek `.so`'da birleşir — union dispatcher (yoksa çapraz GOT çağrıları switch'te bulunamaz), tek `recomp_module_entry`, global pc_map numaralandırma. `build_title_package_to_libgame` imzası `text_base` + `extra_starts_extra` aldı.
- Sürücü `build/_compile_botw_multi.py` (Deck): segmentleri çıkarır (`~/botw/segments_<mod>/`), global sembol tablosuyla import'ları çözer (çözülemeyen → en küçük main fonksiyonuna stub), `~/botw/patches.bin` yazar (RDPA formatı), `libgame_multi.so` derler.
- Runner: `--patches <file>` (mode 0 = ata, mode 1 = ekle; RELATIVE reloc'lar), `RECOMPDECK_ENTRY_OFF=<hex>` (base+off'taki guest fonksiyonunu doğrudan çağırır — `_init` için `E8E0`), `--load` artık sdk/subsdk pencerelerini de kabul eder. Çalıştırma: runner `--lib ~/botw/libgame_multi.so --patches ~/botw/patches.bin --load ...` + `RECOMPDECK_ENTRY_OFF=E8E0`.
- Modül istatistikleri: sdk 19046 entry / 23066 sym / 7833 start; subsdk0 15649 / 10111 / 3818.

## Survey aracı (BOTW/TotK için)
`python3 scripts/survey_nso.py <ExeFS'ten çıkarılmış main> --json rapor.json`
Sadece istatistik basar; rapor dosyasını geliştirme oturumuna yapıştır.

## Deck testi
Deck'te: `make -C native_runner && python3 -m unittest discover -s tests`, ardından sonucu paylaş.
Gerçek libnx .nro denemesi: devkitPro ile `switch-examples/graphics/simplegfx` derle.

## NRO/NRR (henüz uygulanmadı)
`nn::ro::LoadModule` için: derleme öncesi RomFS'teki tüm `.nro` dosyalarını tara, her birini aynı havuzda derle, SHA-256 → fonksiyon tablosu eşlemesini `libgame.so`'ya göm.

## Değişmez kurallar
`libgame.so` SDL/Vulkan'a bağlanmaz (`nm -D` denetimi); runner SDL3 + Vulkan'a bağlanır. Yerel key/oyun dosyaları geliştirme ve test aşamasında kullanılabilir ama kaynak koda gömülmez, çalışma zamanında oyunla birlikte kullanıcıdan talep edilir.
