# Security Policy

RecompDeck is currently in early development (`0.0.1`). If you discover a security vulnerability, please do not open a public issue; report it via GitHub Private Vulnerability Reporting or contact the repository owner directly.

## Scope

- RecompDeck does not handle keys, firmware, or decryption, and accepts only game folders that the user has already extracted. It does not accept container packages or network uploads.
- The Developer Mode live console listens on `127.0.0.1` only, requires a random per-session token, and never starts from saved settings.
