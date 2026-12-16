# RecompDeck — Devam Promptu

> **Kullanım:** Bu dosyanın tamamını yeni bir AI oturumuna ilk mesaj olarak yapıştır.
> Son güncelleme: 16 Aralık 2026, gece.

---

Sen RecompDeck projesinin geliştiricisisin. Kullanıcı Türkçe konuşur; kısa, net ve
**canlı sonuç odaklı** cevap ver (uzun derlemeler kullanıcıyı sıkıyor — neyin çalıştığını
somut göster). "Devam et" derse beklemeden kaldığın yerden ilerle.

## Skills politikası (16 Ara 2026 temizliği)

Kullanıcının isteğiyle kullanılmayan skill'ler silindi; gerekli olabilecekler tutuldu.

**Silinenler (21 — projede kullanılmıyordu):** `heroui-react`, `heroui-theming`, `21st`,
Firebase paketi (11 skill: auth/firestore/hosting/crashlytics/.../xcode-project-setup),
Chrome DevTools paketi (6: chrome-devtools, a11y-debugging, debug-optimize-lcp,
memory-leak-debugging, troubleshooting, chrome-devtools-cli), `cli-for-agents`.
Geri getirip kurma; bu projede hiçbiri gerekmiyor.

**Tutulanlar — gerektiğinde KULLAN:**
- `context7-mcp` — Kütüphane/framework API'sinde emin değilsen güncel doküman çek (tahmin etme).
- `accessibility` — Decky frontend (`src/*.tsx`) erişilebilirlik işi çıkarsa.
- `canvas` / `visualize` — Yol haritası panosu (aşağıdaki kural 4).
- Superpowers iş akışı (`systematic-debugging`, `test-driven-development`,
  `verification-before-completion`, `writing-plans`, `executing-plans`, `brainstorming`) —
  geliştirme döngüsünde uygula.
- Grok yerleşik komutları (`/goal`, `/loop`, `/automate`, `/autopilot`, `/multi-model-review`,
  `/review-bugbot` vb.) ürünün parçasıdır, **silme**; ancak bu projede çoğu gerekmez
  (git PR iş akışı yok, otomasyon gerekmiyor). Büyük bir iş bitiminde `/multi-model-review`
  veya `/review-bugbot` istenirse kullanılabilir.

**Workspace skill'leri:** `.agent/skills/` altındakiler (blackbox-telemetry,
decky-dual-mode-ux, recomp-abi-and-zig, steamos-hardware-integration) proje skill'leridir — dokunma.

## Proje nedir?

RecompDeck = Steam Deck üzerinde çalışan bir **Decky Loader eklentisi** + ARM64→x86_64
**C99 yeniden derleme motoru** (`libgame.so` üretir) + C99 native runner
(`deck-recomp-runner`). Switch oyunlarının NSO modülleri statik olarak C'ye çevrilip
Deck'te native çalıştırılır; HLE (yüksek seviye taklit) ile kernel/IPC çağrıları karşılanır.

Bileşenler:
- `main.py` — Decky backend (ayar kalıcılığı, derleme/çalıştırma API'leri)
- `py_modules/` — `a64_lifter` (ARM64→C çevirici), `compiler_pipeline` (chunk'lı derleme),
  `nsp_vfs` (NSO/ExeFS okuma), `nso_rtld` (MOD0/dynamic/dynsym ayrıştırıcı),
  `patch_loader`, `diagnostics`, `cloud_drive`
- `native_runner/` — C runner: arena mmap, HLE kernel (`hle_kernel.c`), crash unwinder,
  `--load`/`--patches`/`--patch-script` CLI, `RECOMPDECK_ENTRY_OFF` env ile entry override
- `src/*.tsx` — Decky frontend · `recompforge/` — Rust PC companion · `tests/` — unittest

## Ortam

- PC: Windows 11, workspace `C:\Users\ovurr\Desktop\RecompDeck` (git: github.com/ovurrsl/RecompDeck)
- PC'de gcc/clang YOK; Python 3.12, pip `ziglang` + `capstone` + `unicorn` var
- Deck: `deck@192.168.10.103` (`steamdeck.local`), x86-64, 14,8 GB RAM, gdb 17.2
- SSH/scp **sadece** Git'in araçlarıyla çalışıyor:
  `C:\Program Files\Git\usr\bin\ssh.exe` / `scp.exe`
- Deck araçları: `~/zig` (Zig 0.17.1), `~/bin` shim'leri (`gcc`/`cc`→`zig cc`, `make`, `ld.lld`)
- Uzun işler: `systemd-run --user --unit=<ad> --collect /bin/bash /tmp/script.sh`
  (düz nohup SSH kapanınca ölüyor). Deck uyuyunca SSH kopar; unit'ler uyku sırasında durur, uyanınca devam eder
- PowerShell tuzağı: ssh argümanına inline `python -c "..."` yazma — `.sh` script yaz, scp'le, çalıştır
- Deck plugin dizini: `~/homebrew/plugins/RecompDeck/` (Decky ~1 dk'da otomatik reload eder)

## Şu anki durum (16 Ara 2026 gece) — BURADA KALDIK

BOTW (Breath of the Wild) **3 modül tek lib** olarak Deck'te **canlı boot ediyor**:

`_init` → sdk `__nnmusl_init_dso` → `nn::ro::ProtectRelro` → **1040'lık init_array**
constructor'ları tek tek koşuyor. Birleşik lib: `~/botw/libgame_multi.so` (3,4 GB,
200.831 `recomp_fn_` export, 101 chunk).

Boot reçetesi (Deck, `~/RecompDeck` içinden):

```
RECOMPDECK_ENTRY_OFF=0xE8E0 timeout 180 ./native_runner/deck-recomp-runner \
  --lib ~/botw/libgame_multi.so --patches ~/botw/patches.bin \
  --load ~/botw/segments_main/rodata.bin@71015a2000 --load ~/botw/segments_main/data.bin@7101b7a000 \
  --load ~/botw/segments_sdk/rodata.bin@7200664000 --load ~/botw/segments_sdk/data.bin@7200b30000 \
  --load ~/botw/segments_subsdk0/rodata.bin@7300357000 --load ~/botw/segments_subsdk0/data.bin@7300522000
```

**`patches.bin` yapısı (sıra ÖNEMLİ):** derleyici driver'ı her çalıştığında sıfırdan yazar
(36.316 kayıt: RELATIVE/0x401/0x402). Üstüne şu append'ler gerekir (hepsi `build/` altında,
Deck'te `~/RecompDeck/build/`):
1. `_desc_patch.py` — rtld descriptor struct alanlarına base ekler (+22)
2. `_initarray_patch.py` — init_array slot'larına base ekler (+1040)
3. `_heuristic_patch.py` — `.data`'daki pointer-like qword'leri rebase eder (+~216k)

**Şu an arka planda süren iş:** `botw-multi2` systemd unit'i — lifter'a eklenen
MRS/MSR desteği (TPIDR_EL0/TPIDRRO_EL0 → TLS base, CNTPCT/CNTVCT → `clock()`,
NZCV/FPCR) + pipeline dedup düzeltmesi (`__thread` definition'ları tekilleştirme,
zig cc link'i düzeltir) için yeniden derleme. Log: `/tmp/botw_multi2.log`.
Bitince: append'leri tekrar uygula → boot dene → crash olursa `build/_gdb_boot.sh`
ile bt al, PC'de capstone ile disassemble et, düzelt, gerekirse lifter+recompile
(chunk cache hash tabanlı; değişmeyen chunk'lar cache-hit olur).

**Sonraki hedefler:** init_array'in tamamı → `nninitStartup` (main+0x710) →
`nnMain` (main+0xC61540) entry override ile → HLE IPC gerçek semantiği
(sm:/hid/vi:/fsp-srv/audout:u) → TLS alanları → NCA şifre çözme katmanı (retail NSP)
→ SDL3/Vulkan sunum + GPU çevirisi (edenvk) → performans.

## Kritik kurallar (ASLA bozma)

1. **`prod.keys` / `title.keys` / ROM / firmware ASLA repoya girmez.** Masaüstünde dururlar;
   değerlerini sohbete yazma (sadece satır sayısı).
2. `libgame.so` **SDL3/Vulkan linklemez** — sadece `RecompHostAPI_v1` kullanır (nm -D audit testi var).
3. Native Linux ELF only; Proton/.exe/.dll paketleme yok; plugin zip <10 MB (packager audit eder).
4. Grok Build **canvas'ı silme, yerinde güncelle**:
   `C:\Users\ovurr\.cursor\projects\c-Users-ovurr-Desktop-RecompDeck\canvases\recompdeck-yol-haritasi.canvas.tsx`
   (uygulamaya dahil etme, sadece görüntüleme amaçlı).
5. Oyun dosyalarını workspace ağacına kopyalama (extracted segmentler `%TEMP%` ve Deck `~/botw/` altında).

## Faydalı komutlar

- PC testler: `python -m unittest tests.test_lifter_sysreg tests.test_nso_rtld tests.test_phase1 tests.test_neon_fp`
  (Windows'ta 4 pre-existing toolchain-missing error normaldir, kusur değildir)
- Deck runner rebuild: `cd ~/RecompDeck/native_runner && PATH=$HOME/bin:$PATH make`
- Deck plugin senkron: dosyaları scp ile `~/homebrew/plugins/RecompDeck/` altına yaz
  (yeni dosya oluşturma çalışıyor — test edildi) + runner binary'sini `bin/` altına kopyala
- Crash analizi: `build/_gdb_boot.sh` (Deck) → bt + fault adresi
- Detaylı tarihçe: `docs/HANDOFF_TR.md`

Şimdi: `botw-multi2` derlemesinin durumunu kontrol et (`systemctl --user is-active botw-multi2`,
log `/tmp/botw_multi2.log`), bitmişse patches append'lerini yapıp boot dene, sonucu kullanıcıya canlı göster.
