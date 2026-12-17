---
name: github-handoff
description: >-
  After finishing local code work, signal Grok via .agent/handoff.json so GitHub
  push/PR/merge happens without the user intermediating. Use at end of every
  Antigravity coding task on RecompDeck.
---

# GitHub handoff (Antigravity → Grok)

Sen **kod** yazarsın. **GitHub’a Grok** bakar. Kullanıcıya “Grok’a söyle” deme.

## Bitince (zorunlu)

1. `git push` / `gh` **kullanma**.
2. Çalışma ağacını bırak (commit istersen lokal commit OK; push yok).
3. `.agent/handoff.json` yaz (şablon: `.agent/handoff.example.json`):

```json
{
  "status": "ready_for_github",
  "title": "kısa PR başlığı",
  "summary": "1-3 madde ne değişti / neden",
  "branch": "feat/kısa-ad",
  "merge": true,
  "test_plan": ["..."],
  "updated_at": "2026-12-17T17:00:00+03:00"
}
```

- `merge: true` → Grok squash-merge eder (CI/Bugbot varsa önce bakar).
- `merge: false` → yalnız PR açar, açık bırakır.
- `branch` boşsa Grok `feat/` veya `fix/` üretir.

## Grok cevabı (oku, üzerine yazma gerekmez)

Grok iş bitince aynı dosyayı günceller:

- `status`: `pr_open` | `merged` | `blocked`
- `pr_url`, `detail` alanları

Yeni işe başlarken `status`’ü tekrar `ready_for_github` yap veya yeni handoff yaz.

## Asla

`prod.keys`, ROM, `libgame*.so`, NSO/NCA, Deck dump → repo / handoff yok.
