# RecompDeck Çalışma Düzeni ve Kurallar

Bu belge, RecompDeck deposundaki geliştirme kurallarını, rol dağılımını ve PR akışını özetler.

## Temel Kurallar

1. **Hedef Platform:** Uygulama yalnızca SteamOS / Linux üzerinde (Steam Deck LCD, Steam Deck OLED ve Steam Machine 2026) çalışacak şekilde geliştirilir. Windows yalnızca geliştirme ortamıdır; kullanıcıya sunulan bir hedef değildir.
2. **Depo Temizliği:** Depoda işe yaramayan dosyalar tutulmaz. Yerel geliştirme ortamında kullanılan yardımcı Windows betikleri depoya eklenmez, yalnızca yerel kopyada kalır.
3. **Skill ve Kural Dosyaları:** Depodaki `.agent/skills/` klasörü ve mevcut kural belgeleri proje sahibine sorulmadan değiştirilmez.
4. **Korumalı `main` Dalı:** `main` dalına doğrudan push yapılamaz (yöneticiler dahil), force push ve dal silme kapalıdır. Değişiklikler yalnızca PR üzerinden ve squash birleştirme ile aktarılır.

## Rol Dağılımı

- **Claude:** Depo ayarları ve yönetimi (kurallar, planlama, issue açma, PR incelemesi).
- **Antigravity:** Kod geliştirme, dosya düzenleme, dal açma, PR oluşturma ve birleştirme sonrası yerel `main` dalını güncelleme.
- **Proje Sahibi:** PR onaylama ve `main` dalına birleştirme.

## İş Akışı

1. Claude ilgili görevi issue olarak açar.
2. Antigravity ayrı bir dalda kodlamayı ve doğrulamayı tamamlayıp PR açar.
3. Claude açılan PR'ı inceler.
4. Proje sahibi onaylayıp `main` dalına squash ile birleştirir.
5. Antigravity yerel `main` dalını günceller.
