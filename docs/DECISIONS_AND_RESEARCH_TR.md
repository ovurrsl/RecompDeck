# Karar ve Araştırma Gerektiren Konular

## A. Karar gerekenler (senin onayın lazım)
1. **Lifter stratejisi:** Python lifter'ı büyütmek mi, yoksa mevcut açık kaynak recomp altyapısını (Switch2RECOMP-turbo, AGPLv3) Linux'a port edip kullanmak mı? Port = lisans yükümlülüğü (tüm proje AGPLv3 olur). Sıfırdan yazmak = aylar.
2. **Proje lisansı:** AGPLv3 / GPLv3 / MIT? Eden (GPLv3) ve Switch2RECOMP (AGPLv3) kodu alınırsa MIT mümkün değil.
3. **GPU backend:** edenvk kodunu (GPLv3) gömmek mi, NVN→Vulkan'ı sıfırdan yazmak mı?
4. **Pencere/giriş:** SDL3 (runner'a bağlanır) mı, doğrudan Wayland/gamescope mu? "Runner SDL3'e bağlanmaz" kuralı ile çelişir; kuralı gevşetmek gerekebilir.
5. **Google Drive OAuth:** Kendi client_id/secret'ını kim sağlayacak? Device Flow'da `drive.file` kapsamı yeterli mi? Secret'ı eklentiye gömmek güvenli değil; kullanıcı kendi anahtarını mı girsin?
6. **Zip boyutu vs. gömülü ikili:** Runner ikilisi (~43 KB) zip'te. Zig (~80 MB) ilk açılışta indirilecek: hangi URL/sürüm sabitlensin, hash doğrulama kaynağı ne?
7. **Hedef doğruluk ölçütü:** İlk "çalışan oyun" hedefi hangi başlık? (Küçük bir homebrew/NRO ile başlamak önerilir.)
8. **Yazı tipi:** Hangi açık lisanslı Latin/CJK fontu (Noto, OFL) ve PUA ikon seti kim tarafından çizilecek?

## B. Araştırılması gerekenler
1. **LTO belleği:** 200.000+ fonksiyonda `-flto=thin` tek `libgame.so` bağlama RAM tepe değeri (Deck 16 GB, hedef 2.5 GB). Küçük/orta modülde ölçüm gerekli; gerekirse LTO'yu kapat.
2. **NSO sıkıştırma/relokasyon:** .text dışında .rodata/.data/.bss yükleme, MOD0 ve dinamik relokasyonlar; bugün sadece .text lift ediliyor.
3. **Eksik A64 sınıfları:** Logical immediate (AND/ORR/EOR imm, `mov` takma adları), bitfield (UBFM/SBFM/LSL imm/UXTB), extend-register, LDR literal, pre/post-index tekli LDR/STR, register-offset LDR/STR, LDXR/STXR/CAS atomikleri, NEON/FP, `BR`/`BLR` (dolaylı dallanma → jump table çözümü), `MRS` (CNTPCT, TPIDR), `SVC` argüman ABI'si.
4. **Dolaylı dallanma/jump table:** `BR`/`BLR` statik olarak çözülemez; adres-tablosu analizi veya çalışma zamanı dispatch tablosu gerek.
5. **Fonksiyon sınırı keşfi:** Şu an RET'te bölünüyor; çok çıkışlı/kuyruk çağrılı fonksiyonlarda hatalı. Gerçek yaklaşım: giriş noktaları + BL hedefleri + symbol/exception tablosu.
6. **Guest bellek modeli:** `% arena_size` sarma ile adresleme gerçek 0x7100000000 tabanlarını doğru eşlemiyor; `guest_base` + sabit sanal harita (code/heap/stack/TLS) tasarlanmalı.
7. **HLE yüzeyi:** nn::fs/hid/audio/vi/nifm/ldn/account servis listesi ve öncelik; hangi oyunlar hangi servisleri ister (Eden kaynak kodundan çıkarılabilir).
8. **Steam Deck donanım yolları:** hidraw Neptune/DualSense paket formatları (doğrulama cihaz üstünde), VA-API'nin RADV/Mesa sürümünde H.264/VP9 desteği, Gamescope 40 Hz mod ayarı API'si.
9. **Decky API:** `plugin.json` alanları, `@decky/api` `call`/event kullanımı ve Steam shortcut ekleme API'sinin (`SteamClient.Apps.AddShortcut`) güncel imzası; gerçek cihazda test.
10. **PrepareForSleep:** `dbus-monitor` yerine `jeepney`/`dbus-next` bağımlılığı veya login1 inhibitor kullanımı.
11. **Hukuki:** Firmware-free boot için font/Mii eşdeğerlerinin türev eser sayılmaması; `prod.keys` yalnızca kullanıcı dosyasından okunması; yerel hukuk görüşü.
12. **Gerçek cihaz testi:** Bu ortamda Steam Deck/RADV/Gamescope yok; tüm performans iddiaları (+%8–12 FPS, <60 sn güncelleme) ölçülmedi.

## C. Bu turda bulunan ve düzeltilen hata
- STP/LDP maskesi yanlıştı (komutlar "unhandled" yorumuna düşüyordu); düzeltildi ve test artık "unhandled" varlığını reddediyor.
