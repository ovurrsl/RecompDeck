# RecompDeck Workflow and Repository Rules

This document summarizes the development rules, role split, and pull request workflow for the RecompDeck repository.

## Core Rules

1. **Target Platform:** RecompDeck targets SteamOS / Linux exclusively (Steam Deck LCD, Steam Deck OLED, and Steam Machine 2026). Windows is strictly an internal development environment, not an end-user target.
2. **Repository Hygiene:** Unused files must not remain in the repository. Local Windows helper scripts stay on the developer machine only and are never committed.
3. **Skills and Rule Files:** `.agent/skills/` and existing rule documents must not be modified without asking the project owner first.
4. **Protected `main` Branch:** Direct pushes to `main` are blocked (including administrators), force pushes and deletions are disabled, and all changes land via PRs with squash merge only.
5. **Repository Language Policy:** All repository content—code, comments, documentation, templates, commits, and pull requests—must be in English.

## Role Split

- **Claude:** Owns repository oversight. Claude reviews every pull request and checks it against these rules, whoever wrote it, and is the default implementing agent: planning, issue authoring, implementation on dedicated branches, verification, and opening and updating pull requests.
- **Other implementing agents (for example Antigravity):** May implement tasks the project owner assigns them. Their pull requests go through the same Claude review before the owner merges.
- **Project Owner:** Pull request approval and squash merging into `main`, repository and security settings, `v*` tags, and release publication.

Agents never merge or approve pull requests, never push tags, never publish releases, and never change repository or security settings.

Commit messages, commit trailers, pull request titles and bodies, and issues follow the same naming rule as the code: no third-party game titles or abbreviations, console or brand names, or emulator names. Co-author trailers name only the tools that actually wrote the change.

## Workflow

1. Every task is an English issue or a work package listed in a tracking issue.
2. The implementing agent branches from the latest `main`, implements the change, and verifies it with local checks, CI, and on-device checks where the change needs them.
3. Before the pull request is opened, an independent review pass checks the diff. Its findings are fixed or answered in the pull request. Claude reviews pull requests from other agents in the same way before the owner merges them.
4. The pull request follows the pull request template and references its issue. Pull request bodies are written with `gh pr create --body-file`, never through shell-escaped strings.
5. The project owner approves and squash-merges the pull request. A pull request that depends on an unmerged one waits for it; after that merge the agent rebases it on `main`.

## Privacy in Pull Requests

Squash merges copy the pull request body into the commit message on the public `main` branch. Pull request titles and bodies, commits, and issues must not contain private network addresses, user names, device identifiers, or raw device logs. Use a sanitized summary instead.

## On-Device Verification

Checks on a SteamOS device run from a separate scratch directory, with `RECOMPDECK_DATA_DIR`, `RECOMPDECK_SAVE_DIR`, `RECOMPDECK_SOCK_PATH`, and `RECOMPDECK_BLACKBOX_PATH` pointing into it. They never use the installed plugin's data, saves, or IPC socket, and they never run while a game is running.

## Releases

Release builds must be created as drafts. Only the project owner creates `v*` tags and publishes releases; the `version-tags` ruleset prevents deleting or moving `v*` tags, so a tag is permanent once pushed.
