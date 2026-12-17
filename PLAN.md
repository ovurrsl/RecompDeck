# RecompDeck — Plan ve Yapılacak İşler

Son güncelleme: 17 Aralık 2026 (Europe/Istanbul)

## GitHub sahipliği

| Rol | Ne yapar |
|-----|----------|
| **Google Antigravity** | **Kod** — bitince `.agent/handoff.json` → `ready_for_github` |
| **Grok** | Handoff’u görür → branch / PR / merge (sen araya girmezsin) |
| Cursor IDE / CLI | Lokal yardım; **push / gh yok** |

Köprü: `.agent/skills/github-handoff/SKILL.md` + bu Grok oturumundaki handoff watcher  
Depo: https://github.com/ovurrsl/RecompDeck (özel, `main` korumalı)  
Kurallar: `.cursor/rules/github-ownership.mdc`

## Tamamlananlar

- [x] GitHub deposu `ovurrsl/RecompDeck` (14 Aralık 2026)
- [x] Bugbot + multi-model review düzeltmeleri (`3f4f621`)
- [x] SDL3 / HID, HLE multithread, Vulkan–Maxwell GPU hattı, miniaudio (#6–#21)
- [x] Deck canlı boot: `nninitStartup` → sdk/subsdk0/main `_init` (1040 ctor) → `nnMain` girişi
- [x] Grok GitHub sahiplik modeli + `main` protection kilidi (17 Aralık 2026)

## Yapılacaklar

- [ ] `nnMain` sonrası Horizon servis / FS / GPU / input yolu (HLE boşlukları)
- [ ] zig `-O0` UBSan: kalıcı `-fno-sanitize=undefined` (pipeline’da var; Deck `.so` yaması geçiciydi)
- [ ] Tipc / CMIF / domain IPC tamamlanınca Grok ile PR

## Yeni iş ekleme

- [ ] \<İş başlığı\> — \<kısa açıklama\> (varsa issue/PR linki)
