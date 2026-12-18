# SPDX-License-Identifier: MIT
import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

PROFILE_SCHEMA_VERSION = "recomplauncher.profile.v1"
ACHIEVEMENTS_SCHEMA_VERSION = "recomplauncher.achievements.v1"

# Titles with fixed 60Hz physics loops that slow down at 40Hz Gamescope refresh
KNOWN_FIXED_60HZ_TITLES = {
    "0100152000022000",  # Fixed-60Hz physics title
    "01006A800016E000",  # Fixed-60Hz physics title
    "0100000000010000",  # Fixed-60Hz physics title
}


@dataclass
class GameProfile:
    title_id: str
    name: str
    schema: str = PROFILE_SCHEMA_VERSION
    drs_locked: bool = True
    fsr31_fg: bool = False
    audio_latency_ms: int = 15
    swap_ab_glyphs: bool = False
    requires_60hz_physics: bool = False
    active_mods: List[str] = field(default_factory=list)
    cover_art: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.title_id.upper() in KNOWN_FIXED_60HZ_TITLES:
            self.requires_60hz_physics = True


@dataclass
class AchievementUnlock:
    achievement_id: str
    title: str
    unlocked_at_unix: int


def verify_dump_sha256(dump_path: Path, expected_sha256: str) -> bool:
    """Standardized RecompLauncher-SDK SHA-256 game dump verification."""
    if not dump_path.is_file():
        return False
    h = hashlib.sha256()
    with dump_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.strip().lower()


def save_game_profile(profile: GameProfile, game_dir: Path) -> Path:
    game_dir.mkdir(parents=True, exist_ok=True)
    out = game_dir / "profile.json"
    out.write_text(json.dumps(asdict(profile), indent=2) + "\n", encoding="utf-8")
    return out


def load_game_profile(game_dir: Path, fallback_title_id: str = "0000000000000000") -> GameProfile:
    p = game_dir / "profile.json"
    if not p.is_file():
        return GameProfile(title_id=fallback_title_id, name=fallback_title_id)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return GameProfile(
        title_id=str(raw.get("title_id", fallback_title_id)),
        name=str(raw.get("name", fallback_title_id)),
        schema=str(raw.get("schema", PROFILE_SCHEMA_VERSION)),
        drs_locked=bool(raw.get("drs_locked", True)),
        fsr31_fg=bool(raw.get("fsr31_fg", False)),
        audio_latency_ms=int(raw.get("audio_latency_ms", 15)),
        swap_ab_glyphs=bool(raw.get("swap_ab_glyphs", False)),
        requires_60hz_physics=bool(raw.get("requires_60hz_physics", False)),
        active_mods=list(raw.get("active_mods", [])),
        cover_art=dict(raw.get("cover_art", {})),
    )


def stage_cover_art(game_dir: Path, kind: str, source_image: Path) -> Path:
    """
    Stage local or SteamGridDB artwork (grid, hero, logo, icon) under
    /RecompGames/<TitleID>/cover/ so LAN archives and Steam shortcuts stay self-contained.
    """
    if kind not in ("grid", "hero", "logo", "icon"):
        raise ValueError(f"Unsupported cover art kind: {kind}")
    cover_dir = game_dir / "cover"
    cover_dir.mkdir(parents=True, exist_ok=True)
    ext = source_image.suffix or ".png"
    dest = cover_dir / f"{kind}{ext}"
    shutil.copy2(source_image, dest)
    return dest


class RecompAchievementsTracker:
    """RecompLauncher-SDK standardized achievements tracker persisted per SteamID64."""

    def __init__(self, storage_path: Path, title_id: str) -> None:
        self.storage_path = storage_path
        self.title_id = title_id
        self._unlocked: Dict[str, AchievementUnlock] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.is_file():
            return
        data = json.loads(self.storage_path.read_text(encoding="utf-8"))
        for item in data.get("unlocked", []):
            ach = AchievementUnlock(
                achievement_id=str(item["achievement_id"]),
                title=str(item["title"]),
                unlocked_at_unix=int(item["unlocked_at_unix"]),
            )
            self._unlocked[ach.achievement_id] = ach

    def unlock(self, achievement_id: str, title: str, timestamp: Optional[int] = None) -> bool:
        if achievement_id in self._unlocked:
            return False
        ts = timestamp if timestamp is not None else int(time.time())
        self._unlocked[achievement_id] = AchievementUnlock(
            achievement_id=achievement_id,
            title=title,
            unlocked_at_unix=ts,
        )
        self._save()
        return True

    def list_unlocked(self) -> List[AchievementUnlock]:
        return list(self._unlocked.values())

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": ACHIEVEMENTS_SCHEMA_VERSION,
            "title_id": self.title_id,
            "unlocked": [asdict(a) for a in self._unlocked.values()],
        }
        self.storage_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
