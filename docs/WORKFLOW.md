# RecompDeck Workflow and Repository Rules

This document summarizes the development rules, role split, and pull request workflow for the RecompDeck repository.

## Core Rules

1. **Target Platform:** RecompDeck targets SteamOS / Linux exclusively (Steam Deck LCD, Steam Deck OLED, and Steam Machine 2026). Windows is strictly an internal development environment, not an end-user target.
2. **Repository Hygiene:** Unused files must not remain in the repository. Local Windows helper scripts stay on the developer machine only and are never committed.
3. **Skills and Rule Files:** `.agent/skills/` and existing rule documents must not be modified without asking the project owner first.
4. **Protected `main` Branch:** Direct pushes to `main` are blocked (including administrators), force pushes and deletions are disabled, and all changes land via PRs with squash merge only.
5. **Repository Language Policy:** All repository content—code, comments, documentation, templates, commits, and pull requests—must be in English.

## Role Split

- **Claude:** Repository settings and management (rules, planning, issue authoring, PR review).
- **Antigravity:** Implementation, file edits, branching, PR creation, and updating local `main` after merges.
- **Project Owner:** PR approval and squash merging into `main`.

## Workflow

1. Claude opens an issue describing the task.
2. Antigravity implements and verifies the changes on a dedicated branch and opens a PR.
3. Claude reviews the PR.
4. The project owner approves and squash-merges the PR into `main`.
5. Antigravity updates the local `main` branch.
