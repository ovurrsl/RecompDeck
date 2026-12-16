# Lisans ve Süreç İzolasyonu Politikası

- **Decky eklentisi (UI + Python + Cloud/LAN):** bağımsız süreç; MIT/MPL-2.0 kalır. Hiçbir (A)GPL kodu içe aktarılmaz veya bağlanmaz.
- **Ön-işlemci:** yalnızca MIT/ISC araçlar (nstool, hactool-ISC referansı). GPLv2-only kod (ör. Atmosphere) karıştırılmaz.
- **Çevirici/Runner (AGPLv3 türevi kod alınırsa):** ayrı ikili, CLI alt süreç; kendi lisansını korur. Eklenti ile yalnızca soket/CLI üzerinden konuşur.
- **`recomp_host_api.h`:** temiz MIT/BSD arayüz tanımı.
- GPLv2-only ile AGPLv3 tek ikilide birleştirilemez; alınacak her kod için SPDX başlığı + NOTICE kaydı şart.
- Mevcut durum: bu depodaki kodun tamamı özgündür; üçüncü taraf kodu kopyalanmadı (NOTICE yalnızca referans verir). Nihai lisans kararı bekliyor.

## NRO/NRR (henüz uygulanmadı)
`nn::ro::LoadModule` için: derleme öncesi RomFS'teki tüm `.nro` dosyalarını tara, her birini aynı havuzda derle, SHA-256 → fonksiyon tablosu eşlemesini `libgame.so`'ya göm. Tasarım netleşti, kod yazılmadı.
