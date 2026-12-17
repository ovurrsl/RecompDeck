# RecompDeck Programlama Dili Denetimi ve Mimari Kararları

Bu belge, RecompDeck kod tabanında kullanılan programlama dillerinin teknik dökümünü, alternatiflerin neden elendiğini ve onaylanan uzun vadeli mimari kararları özetler.

## 1. Mevcut Birinci Parti Dil Envanteri

| Katman | Dizin / Dosya | Dil | Boyut | Rol |
|---|---|---|---|---|
| Eklenti Arayüzü | `src/*.tsx` | TypeScript + React | 4 dosya, ~445 satır | SteamUI / Decky Loader arayüz bileşenleri |
| Eklenti Arka Ucu | `main.py` | Python | 1 dosya, ~670 satır | Decky Loader eklenti köprüsü ve IPC yönetimi |
| Lifter ve Derleme Hattı | `py_modules/`, `scripts/`, `tests/` | Python | 33 dosya, ~12.002 satır | İkili çözümleme, relokasyon, C99 kod üretimi, artımlı yama ve testler |
| PC Derleyici İskeleti | `recompforge/src/*.rs` | Rust | 2 dosya, ~492 satır | Başsız (headless) PC derleyici ve LAN dağıtım taslağı |
| Native Runner ve HLE | `native_runner/` (`.c` / `.h`) | C99 | 22 `.c` (~6.285 satır), 19 `.h` (~839 satır) | Donmuş ABI (`RecompHostAPI_v1`), çekirdek HLE servisleri, donanım, sinyal/kilitlenme çözümleme |
| GPU ve Shader Derleyici | `native_runner/gpu_edenvk/*.cpp` | C++20 | 3 `.cpp` (~3.037 satır) + üçüncü parti yığın | Komut işleme ve SPIR-V shader yeniden derleme |
| Üretilen Hedef Kod | `libgame.so` | Üretilen C99 + `zig cc` | Dinamik çıktı | `-target x86_64-linux-gnu.2.35 -mcpu=znver2 -Wl,-Bsymbolic` ile statik AOT kitaplık |

## 2. Neden Bu Diller Seçildi, Artılar / Eksiler ve Alternatifler

### A. Eklenti Arayüzü: TypeScript + React (`src/`)
- **Neden:** Decky Loader çalışma zamanı, arayüz bileşenlerini doğrudan `@decky/ui` ve React 18 üzerinden yükler.
- **Artıları:** Tip denetimi (`tsc --noEmit`), küçük paket boyutu, ek çalışma zamanı yükü olmaması.
- **Eksileri:** Tarayıcı/CEF ortamına sıkı bağlıdır.
- **Elenen alternatifler:** Vue, Svelte veya saf WebAssembly UI çözümleri `@decky/ui` bileşen sözleşmesiyle doğrudan uyumsuzdur.

### B. Eklenti Arka Ucu ve Mevcut Lifter Hattı: Python (`main.py`, `py_modules/`, `scripts/`) + Rust (`recompforge/`)
- **Neden:** Decky Loader eklenti arka ucunu doğrudan Python `Plugin` sınıfıyla çalıştırır. İkili çözümleme ve AOT lifter prototiplemesi de aynı ortamda hızlı ilerlemek için Python'da geliştirildi; uzaktan PC derleme aracı içinse ayrı bir Rust taslağı açıldı.
- **Artıları:** Python tarafında çok hızlı deney ve test döngüsü (`patch_libgame_overrides.py` gibi araçların saatler içinde yazılabilmesi).
- **Eksileri:** ~200 bin fonksiyon ölçeğinde saf Python döngüleri yüksek CPU/RAM tüketir; ayrıca Python + Rust şeklinde iki ayrı lifter hattının bakımı bölünme riski taşır.
- **Elenen alternatifler:** Go, C#/.NET veya Java/Kotlin gibi diller SteamOS eklenti kökünde ek çalışma zamanı ve bellek/GC yükü getirir. Uzun vadede tek bir native dilde (C++20 veya Rust) birleşmek daha temiz ve hızlıdır.

### C. Native Runner, Çekirdek ABI ve Sinyal Yönetimi: C99 (`native_runner/src`, `deck_hw`)
- **Neden:** `libgame.so` ile runner arasındaki ikili sözleşme (`RecompHostAPI_v1`) katı bir C ABI'dir. Bellek koruma ihlalleri ve async-signal-safe çökme yakalayıcıları (`dual_unwinder`, `blackbox_shm`) C seviyesinde öngörülebilir davranış gerektirir.
- **Artıları:** Sıfır runtime yükü, deterministik bellek ve iş parçacığı kontrolü, doğrudan `pthread`/POSIX/Vulkan uyumu.
- **Eksileri:** Karmaşık HLE servislerinde dinamik tablolar, eşzamanlılık kilitleri ve durum yönetimi elle yazıldığında kod tekrarı artar.
- **Elenen alternatifler:** Go (kendi sinyal işleyicileriyle `SIGSEGV` zincirini bozar ve CGO çağrı maliyeti yüksektir), C#/.NET / JVM (GC duraklamaları kare süresini bozar, SteamOS üzerinde ağır çalışma zamanı bağımlılığı oluşturur).

### D. GPU ve Shader Yeniden Derleme: C++20 (`gpu_edenvk/`)
- **Neden:** `shader_recompiler`, `sirit` (SPIR-V üretimi) ve `VMA` ekosistemi doğrudan modern C++20 üzerine kuruludur.
- **Artıları:** Kanıtlanmış shader dönüşüm ve önbellekleme altyapısını sıfırdan yazmadan doğrudan entegre edebilme.
- **Eksileri:** C99'a göre daha uzun derleme süresi ve ağır başlık dosyası bağımlılıkları.
- **Elenen alternatifler:** Saf C99 veya Rust ile sıfırdan SPIR-V/shader IR hattı yazmak aylar sürecek gereksiz tekrara yol açar.

### E. Üretilen Hedef İkili ve Çapraz Derleme: Üretilen C99 + `zig cc`
- **Neden:** SteamOS üzerinde ek sistem derleyicisi kurmadan taşınabilir tek bir ikili ile `x86_64-linux-gnu.2.35` ve Zen 2 (`-mcpu=znver2`, `-Wl,-Bsymbolic`) hedeflemesi yapılabilir; üretilen C99 kodu gdb ve kaynak incelemesi için okunabilirdir.
- **Artıları:** Hızlı hata ayıklama, artımlı yama ile (~53 saniyede) seçili fonksiyonları güncelleyebilme, deterministik linkleme.
- **Eksileri:** `-O0` tam derlemelerde büyük `.so` boyutu (~3,6 GB) ve tam `-O3`/LTO derlemelerinde yüksek bellek/süre ihtiyacı.
- **Elenen alternatifler:** JIT (Dynarmic benzeri) yaklaşımı statik AOT mimarisine aykırıdır ve çalışma zamanı takılmalarına yol açar. Doğrudan LLVM IR / Cranelift arka ucu ise optimizasyon aşamasında anlamlıdır; bugünkü açılış geliştirme hızını yavaşlatır.

## 3. Onaylanan Mimari Kararlar

1. **Lifter ve Derleme Hattı:** Canlı açılış ve ilk kare çizimi netleşene kadar mevcut Python lifter/yama hattı korunur. Çift dil bölünmesini (`py_modules/` vs `recompforge/`) bitirecek tek native dile geçiş ise ileriki aşamaya bırakılır.
2. **Runner ve HLE Katmanı:** Çekirdek ABI (`RecompHostAPI_v1`), bellek haritası ve async-signal-safe çökme/sinyal işleyicileri saf C99 olarak kalır. Yeni karmaşık HLE ve GPU alt sistemlerinde, hazır açık kaynak C++ bileşenlerini doğrudan entegre edebilmek için C++20 kullanımına izin verilir.
3. **Statik Yeniden Derleme Arka Ucu:** Canlı açılış ve ilk görüntü alınana kadar C99 üretimi + `zig cc` + artımlı yama (`scripts/patch_libgame_overrides.py`) akışıyla devam edilir; optimizasyon aşamasında doğrudan LLVM IR veya daha kompakt bir ara temsil (IR) arka ucu ayrıca değerlendirilir.
