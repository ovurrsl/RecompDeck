# SPDX-License-Identifier: MIT
import asyncio
import json
import os
import sys
import time
import shutil
import signal
import socket
from pathlib import Path
from typing import Any, Dict, List, Optional

# Decky Loader v3 sandboxed plugins are exec'd in isolated mode WITHOUT the
# plugin directory on sys.path, so `import py_modules...` fails with
# ModuleNotFoundError and the backend never starts (verified on device:
# all backend RPCs dead while the frontend JS still loads). Insert the
# plugin root explicitly — harmless when the loader already does it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from py_modules.cloud_drive import render_device_auth_qr_svg
from py_modules.diagnostics import (
    LIVE_CONSOLE_HOST,
    LIVE_CONSOLE_PORT,
    HleSpoofRegistry,
    generate_console_token,
    harvest_blackbox_shm,
    start_live_console_server,
)
from py_modules.event_log import EventLog, describe_exit
from py_modules.lan_archive import park_game_to_lan, restore_game_into_place

# Persistent data root outside immutable SteamOS /usr partition
DATA_ROOT = Path(os.environ.get("RECOMPDECK_DATA_DIR", "/home/deck/homebrew/data/RecompDeck"))
BIN_DIR = DATA_ROOT / "bin"
GAMES_DIR = DATA_ROOT / "games"
SAVES_DIR = DATA_ROOT / "saves"
LOGS_DIR = DATA_ROOT / "logs"
CACHE_DIR = DATA_ROOT / "cache" / "build_chunks"
LAN_COLD_DIR = DATA_ROOT / "lan_archive"
SETTINGS_PATH = DATA_ROOT / "settings.json"
PIPELINE_CACHE_PATH = DATA_ROOT / "vk_pipeline_cache.bin"
RUNTIME_FLAG_ENV_MAP = {
    "enable_compute": "RECOMPDECK_ENABLE_COMPUTE",
    "zero_copy": "RECOMPDECK_ZERO_COPY",
    "crash_trace": "RECOMPDECK_CRASH_TRACE",
    "force_docked": "RECOMPDECK_FORCE_DOCKED",
}
VALID_RUNTIME_FLAG_VALUES = {"auto", "0", "1"}
RUNNER_BIN = BIN_DIR / "deck-recomp-runner"
RUNNER_PREV_BIN = BIN_DIR / "deck-recomp-runner.prev"
IPC_SOCK_PATH = os.environ.get("RECOMPDECK_SOCK_PATH", "/tmp/deck-recomp.sock")
BLACKBOX_SHM_PATH = Path(os.environ.get("RECOMPDECK_BLACKBOX_PATH", "/dev/shm/recomp_blackbox.bin"))
PLUGIN_ROOT = Path(__file__).resolve().parent
# Container package formats RecompDeck refuses: v0.1.0 accepts only a game
# folder the user has already extracted, and never handles keys or decryption.
UNSUPPORTED_CONTAINER_SUFFIXES = frozenset({".nsp", ".xci", ".nsz", ".xcz"})
EXTRACT_FIRST_MESSAGE = (
    "RecompDeck only accepts a game folder you have already extracted. "
    "Extract the game first, then select the extracted folder."
)


DECK_UID = int(os.environ.get("RECOMPDECK_UID", "1000"))
DECK_GID = int(os.environ.get("RECOMPDECK_GID", "1000"))


def deck_proc_kwargs() -> Dict[str, Any]:
    """Decky runs plugins as root: drop children (compiler, runner) to the deck user."""
    return {"user": DECK_UID, "group": DECK_GID} if os.geteuid() == 0 else {}


def chown_deck(path: Path, recursive: bool = False) -> None:
    if os.geteuid() != 0:
        return
    targets = [path] + (list(path.rglob("*")) if recursive and path.is_dir() else [])
    for t in targets:
        try:
            os.chown(t, DECK_UID, DECK_GID, follow_symlinks=False)
        except OSError:
            pass


HID_UDEV_RULE = '/etc/udev/rules.d/99-recompdeck-hid.rules'


def install_hid_udev_rule(path: str = HID_UDEV_RULE) -> bool:
    """One-time (root) udev rule so the deck user can open Neptune/DualSense hidraw for LRA haptics."""
    if os.geteuid() != 0 or os.path.exists(path):
        return False
    rule = (
        'KERNEL=="hidraw*", ATTRS{idVendor}=="28de", MODE="0660", TAG+="uaccess"\n'
        'KERNEL=="hidraw*", ATTRS{idVendor}=="054c", ATTRS{idProduct}=="0ce6", MODE="0660", TAG+="uaccess"\n'
    )
    try:
        Path(path).write_text(rule)
        os.system("udevadm control --reload >/dev/null 2>&1")
        return True
    except OSError:
        return False


class Plugin:
    def __init__(self) -> None:
        self._active_build_pids: List[int] = []
        self._game_running: bool = False
        self._game_proc: Optional[asyncio.subprocess.Process] = None
        self._current_title_id: Optional[str] = None
        self._developer_mode: bool = False
        self._telemetry_mode: int = 0
        self._fps_cap: int = 60
        self._runtime_flags: Dict[str, str] = {k: "auto" for k in RUNTIME_FLAG_ENV_MAP}
        self._spoof_registry: HleSpoofRegistry = HleSpoofRegistry()
        self._live_console_server: Optional[asyncio.AbstractServer] = None
        self._live_console_token: Optional[str] = None
        self._build_progress_pct: int = 0
        self._build_active_title: Optional[str] = None
        self._build_chunk_detail: str = ""
        self._sleeping: bool = False
        self._pending_sync: set = set()
        self._event_log: EventLog = EventLog(LOGS_DIR, on_create=chown_deck)
        self._session_log_path: Optional[Path] = None
        self._session_log_file: Optional[Any] = None
        self._session_guard: Optional[asyncio.Task] = None
        self._stop_requested: bool = False

    def _load_settings(self) -> None:
        """Restore persisted developer toggles and runtime flags (survive plugin restarts)."""
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        self._developer_mode = bool(data.get("developer_mode", False))
        mode = data.get("telemetry_mode", 0)
        self._telemetry_mode = max(0, min(3, int(mode))) if isinstance(mode, int) else 0
        if not self._developer_mode:
            self._telemetry_mode = 0
        raw_cap = data.get("fps_cap", 60)
        if isinstance(raw_cap, int) and not isinstance(raw_cap, bool):
            self._fps_cap = 0 if raw_cap <= 0 else max(30, min(120, raw_cap))
        for flag_key in RUNTIME_FLAG_ENV_MAP:
            normalized = self._normalize_runtime_flag_value(data.get(flag_key, "auto"))
            if normalized is not None:
                self._runtime_flags[flag_key] = normalized

    @staticmethod
    def _normalize_runtime_flag_value(value: Any) -> Optional[str]:
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, str):
            low = value.strip().lower()
            if low in VALID_RUNTIME_FLAG_VALUES:
                return low
            if low == "docked":
                return "1"
            if low == "handheld":
                return "0"
        return None

    def _save_settings(self) -> None:
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = SETTINGS_PATH.with_suffix(".tmp")
            payload: Dict[str, Any] = {
                "developer_mode": self._developer_mode,
                "telemetry_mode": self._telemetry_mode,
                "fps_cap": self._fps_cap,
                **self._runtime_flags,
            }
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(SETTINGS_PATH)
            chown_deck(SETTINGS_PATH)
        except OSError:
            pass  # persistence must never crash a toggle at runtime

    async def _main(self) -> None:
        for d in (DATA_ROOT, BIN_DIR, GAMES_DIR, SAVES_DIR, LOGS_DIR, CACHE_DIR, LAN_COLD_DIR):
            d.mkdir(parents=True, exist_ok=True)
        chown_deck(DATA_ROOT, recursive=False)
        for d in (DATA_ROOT, BIN_DIR, GAMES_DIR, SAVES_DIR, LOGS_DIR, CACHE_DIR, LAN_COLD_DIR):
            chown_deck(d)
        install_hid_udev_rule()
        self._load_settings()
        self._event_log.start()
        chown_deck(LOGS_DIR, recursive=True)
        self._event_log.event("plugin_start", runner_present=RUNNER_BIN.is_file())
        self._event_log.enforce_cap()
        # The live console is never started from saved settings: it only starts
        # when the user selects a console telemetry mode in this session.
        asyncio.create_task(self._watch_prepare_for_sleep())

    async def _watch_prepare_for_sleep(self) -> None:
        """
        On PrepareForSleep D-Bus signal:
        - If game is running: freeze/unfreeze virtual ARM clock via Unix socket IPC.
        - If idle: safe window for pre-sleep cloud/LAN sync.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "dbus-monitor",
                "--system",
                "type='signal',interface='org.freedesktop.login1.Manager',member='PrepareForSleep'",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            if not proc.stdout:
                return
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                if b"boolean true" in line:
                    self._sleeping = True  # never touch the network while suspending
                    if self._game_running:
                        try:
                            await self._ipc_request({"cmd": "prepare_for_sleep", "enabled": True, "host_ns": time.monotonic_ns()})
                        except Exception:
                            pass
                elif b"boolean false" in line and not self._game_running:
                    self._sleeping = False
                    asyncio.create_task(self._flush_pending_sync(delay=10.0))
                elif b"boolean false" in line and self._game_running:
                    self._sleeping = False
                    try:
                        await self._ipc_request({"cmd": "prepare_for_sleep", "enabled": False, "host_ns": time.monotonic_ns()})
                    except Exception:
                        pass
        except FileNotFoundError:
            pass

    async def _unload(self) -> None:
        await self._stop_live_console()
        self._resume_builds()
        if self._session_log_file is not None:
            # The runner keeps its own handle and output; only the plugin's copy is closed.
            try:
                self._session_log_file.close()
            except OSError:
                pass
            self._event_log.event("session_orphaned", title_id=self._current_title_id,
                                  session_log=str(self._session_log_path) if self._session_log_path else None)
            self._session_log_file = None
        if self._session_guard is not None:
            self._session_guard.cancel()
            self._session_guard = None
        self._event_log.event("plugin_stop", game_running=self._game_running)
        self._event_log.stop()

    async def _forward_spoof_to_runner(self, svc_id: int, result_code: Optional[int]) -> None:
        if not self._developer_mode:
            return
        try:
            if result_code is None:
                await self._ipc_request({"cmd": "clear_spoof_svc", "svc_id": int(svc_id)})
            else:
                await self._ipc_request({"cmd": "spoof_svc", "svc_id": int(svc_id), "result": int(result_code)})
        except Exception:
            pass

    async def set_hle_spoof(self, service: str, result: int = 0, svc_id: Optional[int] = None) -> Dict[str, Any]:
        """Developer Mode live HLE/SVC spoof RPC: updates registry and forwards to runner IPC."""
        if not self._developer_mode:
            return {"status": "developer_mode_off", "spoofs": {}}
        from py_modules.diagnostics import parse_svc_id

        self._spoof_registry.set_override(service, result)
        resolved = parse_svc_id(service, svc_id)
        if resolved is not None:
            await self._forward_spoof_to_runner(resolved, result)
        return {"status": "ok", "spoofs": self._spoof_registry.snapshot()}

    async def clear_hle_spoof(self, service: str, svc_id: Optional[int] = None) -> Dict[str, Any]:
        from py_modules.diagnostics import parse_svc_id

        self._spoof_registry.clear_override(service)
        resolved = parse_svc_id(service, svc_id)
        if resolved is not None:
            await self._forward_spoof_to_runner(resolved, None)
        return {"status": "ok", "spoofs": self._spoof_registry.snapshot()}

    async def _sync_live_console_lifecycle(self, allow_start: bool = False) -> None:
        """
        Allocate the loopback-only live console ONLY when Developer Mode is ON and
        Telemetry Mode >= 2. It starts only on an explicit telemetry mode choice
        (allow_start=True); other callers can only stop it.
        """
        should_run = self._developer_mode and self._telemetry_mode >= 2
        if should_run and allow_start and self._live_console_server is None:
            token = generate_console_token()
            try:
                self._live_console_server = await start_live_console_server(
                    BLACKBOX_SHM_PATH,
                    self._spoof_registry,
                    token=token,
                    on_spoof_ipc=self._forward_spoof_to_runner,
                )
                self._live_console_token = token
            except OSError:
                self._live_console_server = None
                self._live_console_token = None
        elif not should_run and self._live_console_server is not None:
            await self._stop_live_console()

    async def _stop_live_console(self) -> None:
        if self._live_console_server is not None:
            self._live_console_server.close()
            await self._live_console_server.wait_closed()
            self._live_console_server = None
        self._live_console_token = None

    async def get_live_console_info(self) -> Dict[str, Any]:
        """Developer Mode only: whether the live console runs and its tokenized loopback URL."""
        if not self._developer_mode or self._live_console_server is None or not self._live_console_token:
            return {"active": False, "url": ""}
        return {
            "active": True,
            "url": f"http://{LIVE_CONSOLE_HOST}:{LIVE_CONSOLE_PORT}/?token={self._live_console_token}",
        }

    def _register_build_pid(self, pid: int) -> None:
        if pid not in self._active_build_pids:
            self._active_build_pids.append(pid)
        if self._game_running:
            try:
                os.killpg(pid, signal.SIGSTOP)
            except (ProcessLookupError, PermissionError):
                pass

    def _unregister_build_pid(self, pid: int) -> None:
        if pid in self._active_build_pids:
            self._active_build_pids.remove(pid)

    def _pause_builds(self) -> None:
        """Pause background compilation jobs (SIGSTOP) when a game starts."""
        for pid in list(self._active_build_pids):
            try:
                os.killpg(pid, signal.SIGSTOP)
            except ProcessLookupError:
                self._unregister_build_pid(pid)
            except PermissionError:
                pass

    def _resume_builds(self) -> None:
        """Resume background compilation jobs (SIGCONT) when a game exits."""
        for pid in list(self._active_build_pids):
            try:
                os.killpg(pid, signal.SIGCONT)
            except ProcessLookupError:
                self._unregister_build_pid(pid)
            except PermissionError:
                pass

    async def get_studio_state(self) -> Dict[str, Any]:
        games: List[Dict[str, Any]] = []
        if GAMES_DIR.is_dir():
            for entry in sorted(GAMES_DIR.iterdir()):
                if not entry.is_dir():
                    continue
                has_so = any(
                    (entry / fname).is_file()
                    for fname in (
                        "libgame.so",
                        "libgame_multi_opt3.so",
                        "libgame_multi_opt2.so",
                        "libgame_multi_opt.so",
                        "libgame_multi.so",
                    )
                )
                parked = (entry / "PARKED_ON_LAN").is_file()
                if has_so or parked:
                    manifest_path = entry / "manifest.json"
                    name = entry.name
                    if manifest_path.is_file():
                        try:
                            name = json.loads(manifest_path.read_text()).get("name", entry.name)
                        except Exception:
                            pass
                    games.append(
                        {
                            "title_id": entry.name,
                            "name": name,
                            "status": "Parked on LAN" if (parked and not has_so) else "Ready",
                            "parked": bool(parked and not has_so),
                            "has_rollback": (entry / "libgame.prev.so").is_file(),
                            "has_dlc": (entry / "dlc").is_dir(),
                            "has_patch_romfs": (entry / "patch_romfs").is_dir(),
                        }
                    )
        return {
            "developer_mode": self._developer_mode,
            "runner_has_rollback": RUNNER_PREV_BIN.is_file(),
            "build_active_title": self._build_active_title,
            "build_progress_pct": self._build_progress_pct,
            "build_chunk_detail": self._build_chunk_detail if self._developer_mode else "",
            "games": games,
        }

    async def start_title_build(self, title_id: str, source_path: str) -> Dict[str, Any]:
        """
        Validate a build request. v0.1.0 accepts only a game folder the user has
        already extracted; container packages and any other non-directory input
        are refused with a structured error. Building from a folder is not wired
        up yet, so a valid folder gets a structured "not available" result.
        """
        if self._game_running:
            self._event_log.event("build_request", title_id=title_id, error_code="blocked_during_gameplay")
            return {"status": "blocked_during_gameplay"}
        src: Optional[Path] = None
        is_dir = False
        if isinstance(source_path, str) and source_path.strip():
            try:
                src = Path(source_path)
                # Relative paths would resolve against the plugin's working directory.
                is_dir = src.is_absolute() and src.is_dir()
            except (ValueError, OSError):
                is_dir = False
        if not is_dir:
            if src is not None and src.suffix.lower() in UNSUPPORTED_CONTAINER_SUFFIXES:
                message = "Container packages are not supported. " + EXTRACT_FIRST_MESSAGE
            else:
                message = "The selected path is not a folder. " + EXTRACT_FIRST_MESSAGE
            self._event_log.event("build_request", title_id=title_id, error_code="unsupported_input")
            return {"status": "error", "error_code": "unsupported_input", "message": message}
        self._event_log.event("build_request", title_id=title_id, error_code="folder_build_unavailable")
        return {
            "status": "error",
            "error_code": "folder_build_unavailable",
            "message": "Building from an extracted game folder is not available yet.",
        }

    async def park_game_on_lan(self, title_id: str, lan_dir: Optional[str] = None) -> bool:
        """Archive game to .tar.zst + .sha256 on LAN share, free SSD space, and retain Parked marker."""
        if self._game_running:
            return False
        game_dir = GAMES_DIR / title_id
        if not (game_dir / "libgame.so").is_file():
            return False
        manifest_backup = (game_dir / "manifest.json").read_text(encoding="utf-8") if (game_dir / "manifest.json").is_file() else None
        dest_root = Path(lan_dir) if lan_dir else LAN_COLD_DIR
        archive_path, sha_path = park_game_to_lan(game_dir, dest_root, title_id)

        # Leave tiny marker directory so Studio UI lists title as "Parked on LAN"
        game_dir.mkdir(parents=True, exist_ok=True)
        if manifest_backup:
            (game_dir / "manifest.json").write_text(manifest_backup, encoding="utf-8")
        (game_dir / "PARKED_ON_LAN").write_text(
            json.dumps({"archive": str(archive_path), "sha256_file": str(sha_path)}),
            encoding="utf-8",
        )
        return True

    async def restore_parked_game(self, title_id: str) -> bool:
        """
        Verify SHA-256 and restore a Parked on LAN game back to the active SSD library.
        The checksum is verified first and the archive is extracted into a staging
        directory next to the title before it is swapped in, so a corrupt or
        incomplete archive leaves the parked marker in place.
        """
        if self._game_running:
            return False
        game_dir = GAMES_DIR / title_id
        marker = game_dir / "PARKED_ON_LAN"
        if not marker.is_file():
            return False
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            archive_path = Path(info["archive"])
            sha_path = Path(info["sha256_file"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        try:
            await asyncio.to_thread(
                restore_game_into_place, archive_path, sha_path, game_dir, "libgame.so"
            )
        except Exception:
            return False
        return (game_dir / "libgame.so").is_file()

    async def rollback_game_version(self, title_id: str) -> bool:
        """1-click rollback from libgame.prev.so -> libgame.so."""
        if self._game_running:
            return False
        game_dir = GAMES_DIR / title_id
        prev_so = game_dir / "libgame.prev.so"
        cur_so = game_dir / "libgame.so"
        if not prev_so.is_file():
            return False
        shutil.copy2(prev_so, cur_so)
        return True

    async def rollback_runner_engine(self) -> bool:
        """1-click engine rollback from deck-recomp-runner.prev -> deck-recomp-runner."""
        if self._game_running or not RUNNER_PREV_BIN.is_file():
            return False
        shutil.copy2(RUNNER_PREV_BIN, RUNNER_BIN)
        RUNNER_BIN.chmod(0o755)
        return True

    async def get_gdrive_qr_prompt(self, user_code: str = "DECK-SYNC") -> Dict[str, Any]:
        """Generate OAuth 2.0 Device Flow scannable QR SVG prompt for StudioPage.tsx (blocked during gameplay)."""
        if self._game_running:
            return {"status": "blocked_during_gameplay", "qr_svg": "", "user_code": ""}
        url = "https://www.google.com/device"
        return {
            "status": "ok",
            "verification_url": url,
            "user_code": user_code,
            "qr_svg": render_device_auth_qr_svg(url, user_code),
        }

    async def start_gdrive_device_auth(self, client_id: str, endpoint: Optional[str] = None) -> Dict[str, Any]:
        """Initiate live OAuth 2.0 Device Authorization Grant and return scannable QR SVG + device_code."""
        if self._game_running:
            return {"status": "blocked_during_gameplay"}
        from py_modules.cloud_drive import GOOGLE_DEVICE_CODE_URL, request_google_device_code

        prompt = await asyncio.to_thread(
            request_google_device_code, client_id, endpoint or GOOGLE_DEVICE_CODE_URL
        )
        return {
            "status": "ok",
            "device_code": prompt.device_code,
            "user_code": prompt.user_code,
            "verification_url": prompt.verification_url,
            "expires_in": prompt.expires_in,
            "interval": prompt.interval,
            "qr_svg": prompt.qr_svg,
        }

    async def poll_gdrive_device_auth(
        self,
        client_id: str,
        client_secret: str,
        device_code: str,
        endpoint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Poll OAuth 2.0 Device Flow token endpoint and persist tokens to DATA_ROOT/cloud_tokens.json (0600)."""
        if self._game_running:
            return {"status": "blocked_during_gameplay"}
        from py_modules.cloud_drive import GOOGLE_TOKEN_URL, poll_google_device_token, save_oauth_tokens

        tokens = await asyncio.to_thread(
            poll_google_device_token,
            client_id,
            client_secret,
            device_code,
            endpoint or GOOGLE_TOKEN_URL,
        )
        if "access_token" in tokens:
            save_oauth_tokens(DATA_ROOT / "cloud_tokens.json", tokens)
            return {"status": "linked", "has_refresh_token": "refresh_token" in tokens}
        return {"status": "pending", "detail": tokens}

    async def sync_title_to_cloud(
        self,
        title_id: str,
        steam_id64: str = "default",
        parent_folder_id: str = "root",
        upload_endpoint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Archive rolling 5-slot .tar.zst save + .foz shaders and upload to Google Drive (blocked during gameplay)."""
        if self._game_running:
            return {"status": "blocked_during_gameplay"}
        from py_modules.cloud_drive import (
            GOOGLE_DRIVE_UPLOAD_URL,
            create_rolling_save_archive,
            load_oauth_tokens,
            upload_file_to_gdrive,
        )

        save_dir = SAVES_DIR / steam_id64 / title_id
        if not save_dir.is_dir():
            return {"status": "no_save_dir"}
        game_dir = GAMES_DIR / title_id
        profile_json = game_dir / "profile.json"
        foz_cache = game_dir / f"{title_id}.foz"
        archive_path = create_rolling_save_archive(
            save_dir=save_dir,
            out_dir=DATA_ROOT / "cloud_staging",
            steam_id64=steam_id64,
            title_id=title_id,
            profile_json=profile_json if profile_json.is_file() else None,
            foz_shader_cache=foz_cache if foz_cache.is_file() else None,
        )
        tokens = load_oauth_tokens(DATA_ROOT / "cloud_tokens.json")
        if not tokens or not tokens.get("access_token"):
            return {"status": "staged_local_only", "archive": str(archive_path)}
        res = await asyncio.to_thread(
            upload_file_to_gdrive,
            archive_path,
            str(tokens["access_token"]),
            parent_folder_id,
            "application/zstd",
            upload_endpoint or GOOGLE_DRIVE_UPLOAD_URL,
        )
        return {"status": "uploaded", "archive": str(archive_path), "drive_response": res}

    async def get_runner_status(self) -> Dict[str, Any]:
        default_state: Dict[str, Any] = {
            "running": False,
            "title_id": None,
            "fps": 0.0,
            "refresh_hz": 60,
            "docked": False,
            "split_joycon": False,
            "audio_latency_ms": 15,
            "swap_ab_glyphs": False,
            "drs_locked": True,
            "fsr31_fg": False,
            "r5_turbo": 1,
            "time_travel_sec": 0,
            "developer_mode": self._developer_mode,
            "telemetry_mode": self._telemetry_mode,
            "device_profile": "SteamOS / Linux",
            "max_refresh_hz": 60,
            "target_fps_cap": 60,
            "vrr_supported": False,
            "dynamic_fps_limiter": False,
            "hdr_supported": False,
            "apu_watts": 0.0,
            "temp_c": 0.0,
            "battery_pct": -1,
            "battery_charging": False,
            "gpu_mhz": 0,
            "cpu_mhz": 0,
        }
        if not os.path.exists(IPC_SOCK_PATH):
            return default_state
        try:
            res = await self._ipc_request({"cmd": "status"})
            return {**default_state, **res}
        except Exception:
            return default_state

    async def set_split_joycon(self, enabled: bool) -> bool:
        return await self._simple_ipc_bool("set_split_joycon", "enabled", bool(enabled))

    async def set_audio_latency(self, ms: int) -> bool:
        try:
            await self._ipc_request({"cmd": "set_audio_latency", "ms": int(ms)})
            return True
        except Exception:
            return False

    async def set_swap_ab_glyphs(self, enabled: bool) -> bool:
        return await self._simple_ipc_bool("set_swap_ab_glyphs", "enabled", bool(enabled))

    async def set_drs_lock(self, enabled: bool) -> bool:
        return await self._simple_ipc_bool("set_drs_lock", "enabled", bool(enabled))

    async def set_fsr31_fg(self, enabled: bool) -> bool:
        return await self._simple_ipc_bool("set_fsr31_fg", "enabled", bool(enabled))

    async def set_r5_turbo(self, multiplier: int) -> bool:
        return await self._simple_ipc({"cmd": "set_r5_turbo", "multiplier": max(1, min(3, int(multiplier)))})

    async def set_time_travel_hours(self, hours: int) -> bool:
        return await self._simple_ipc({"cmd": "set_time_travel", "offset_sec": int(hours) * 3600})

    async def set_fps_cap(self, fps_cap: int) -> bool:
        """Set target FPS cap (0 = uncapped, otherwise clamped to 30..120)."""
        raw_cap = int(fps_cap)
        clamped = 0 if raw_cap <= 0 else max(30, min(120, raw_cap))
        self._fps_cap = clamped
        self._save_settings()
        return await self._simple_ipc({"cmd": "set_fps_cap", "fps_cap": clamped})

    async def get_plugin_settings(self) -> Dict[str, Any]:
        """Return persisted plugin settings and runtime flag overrides."""
        return {
            **self._runtime_flags,
            "fps_cap": self._fps_cap,
            "developer_mode": self._developer_mode,
            "telemetry_mode": self._telemetry_mode,
        }

    async def set_runtime_flag(self, key: str, value: Any) -> bool:
        """Persist a runtime flag override ('auto' | '0' | '1') for next game launch."""
        if key not in RUNTIME_FLAG_ENV_MAP:
            return False
        normalized = self._normalize_runtime_flag_value(value)
        if normalized is None:
            return False
        self._runtime_flags[key] = normalized
        self._save_settings()
        return True

    async def get_pipeline_cache_info(self) -> Dict[str, Any]:
        """Return existence and size of <DATA_ROOT>/vk_pipeline_cache.bin."""
        cache_path = PIPELINE_CACHE_PATH
        try:
            if cache_path.is_file():
                size_bytes = cache_path.stat().st_size
                return {
                    "exists": True,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
                    "path": str(cache_path),
                }
        except OSError:
            pass
        return {
            "exists": False,
            "size_bytes": 0,
            "size_mb": 0.0,
            "path": str(cache_path),
        }

    async def clear_pipeline_cache(self) -> Dict[str, Any]:
        """Remove <DATA_ROOT>/vk_pipeline_cache.bin if present."""
        cache_path = PIPELINE_CACHE_PATH
        cleared_bytes = 0
        try:
            if cache_path.is_file():
                cleared_bytes = cache_path.stat().st_size
                cache_path.unlink(missing_ok=True)
            return {
                "ok": True,
                "cleared_bytes": cleared_bytes,
                "cleared_mb": round(cleared_bytes / (1024.0 * 1024.0), 2),
            }
        except OSError:
            return {
                "ok": False,
                "cleared_bytes": 0,
                "cleared_mb": 0.0,
            }

    async def stop_game(self) -> bool:
        """Stop the currently running game runner process if active."""
        proc = self._game_proc
        if proc is None:
            return False
        try:
            self._stop_requested = True
            self._event_log.event("stop_requested", title_id=self._current_title_id, pid=proc.pid)
            proc.terminate()
            return True
        except ProcessLookupError:
            self._game_proc = None
            self._game_running = False
            self._current_title_id = None
            return False
        except OSError:
            return False

    async def sync_gamescope_perf(self) -> bool:
        """Trigger immediate Gamescope / SteamOS profile synchronization in runner."""
        return await self._simple_ipc({"cmd": "sync_gamescope_perf"})

    async def _simple_ipc(self, payload: Dict[str, Any]) -> bool:
        try:
            await self._ipc_request(payload)
            return True
        except Exception:
            return False

    async def _simple_ipc_bool(self, cmd: str, key: str, val: bool) -> bool:
        return await self._simple_ipc({"cmd": cmd, key: val})

    async def set_developer_mode(self, enabled: bool) -> bool:
        self._developer_mode = bool(enabled)
        if not self._developer_mode:
            self._telemetry_mode = 0
        await self._sync_live_console_lifecycle()
        self._save_settings()
        try:
            await self._ipc_request({"cmd": "set_developer_mode", "enabled": self._developer_mode})
        except Exception:
            pass
        return self._developer_mode

    async def set_telemetry_mode(self, mode: int) -> int:
        if not self._developer_mode:
            self._telemetry_mode = 0
            await self._sync_live_console_lifecycle()
            self._save_settings()
            return 0
        clamped = max(0, min(3, int(mode)))
        self._telemetry_mode = clamped
        await self._sync_live_console_lifecycle(allow_start=True)
        self._save_settings()
        try:
            await self._ipc_request({"cmd": "set_telemetry_mode", "mode": clamped})
        except Exception:
            pass
        return clamped

    def _build_launch_spec(self, title_id: str) -> tuple[List[str], Dict[str, str]]:
        """Build runner CLI args and SteamOS environment for a compiled title."""
        game_dir = GAMES_DIR / title_id
        manifest: Dict[str, Any] = {}
        manifest_path = game_dir / "segments_manifest.json"
        if manifest_path.is_file():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    manifest = loaded
            except Exception:
                manifest = {}

        explicit_lib: Optional[Path] = None
        if isinstance(manifest.get("lib_path"), str) and Path(manifest["lib_path"]).is_file():
            explicit_lib = Path(manifest["lib_path"])
        else:
            for cand_name in (
                "libgame_multi_opt3.so",
                "libgame_multi_opt2.so",
                "libgame_multi_opt.so",
                "libgame_multi.so",
            ):
                cand_path = game_dir / cand_name
                if cand_path.is_file():
                    explicit_lib = cand_path
                    break

        if explicit_lib is not None:
            args: List[str] = [str(RUNNER_BIN), "--title-id", title_id, "--lib", str(explicit_lib)]
        else:
            args = [str(RUNNER_BIN), "--run", title_id]

        patches_candidate = manifest.get("patches")
        patches_path = Path(patches_candidate) if isinstance(patches_candidate, str) else (game_dir / "patches.bin")
        if patches_path.is_file():
            args.extend(["--patches", str(patches_path)])

        for item in manifest.get("loads", []):
            if isinstance(item, dict) and item.get("path") and item.get("va_hex"):
                args.extend(["--load", f"{item['path']}@{item['va_hex']}"])

        for item in manifest.get("init_arrays", []):
            if isinstance(item, dict) and item.get("va_hex") and item.get("count"):
                args.extend(["--init-array", f"{item['va_hex']}:{item['count']}"])

        romfs_candidate = manifest.get("romfs_dir")
        if isinstance(romfs_candidate, str) and Path(romfs_candidate).is_dir():
            args.extend(["--romfs", romfs_candidate])
        elif (game_dir / "romfs").is_dir():
            args.extend(["--romfs", str(game_dir / "romfs")])

        default_save = SAVES_DIR / "default" / title_id
        save_dir = default_save if default_save.is_dir() else (SAVES_DIR / title_id)
        args.extend(["--save-dir", str(save_dir)])

        # Runtime mods (<title>/mods/*.pchtxt|*.ips): parse in Python and hand
        # the runner one absolute-address patch script.
        mods_dir = game_dir / "mods"
        if mods_dir.is_dir():
            try:
                from py_modules.a64_lifter import GUEST_TEXT_BASE
                from py_modules.patch_loader import collect_title_patch_script

                script_bytes, _mod_files = collect_title_patch_script(mods_dir, GUEST_TEXT_BASE)
                if script_bytes:
                    script_path = game_dir / "patch_script.bin"
                    script_path.write_bytes(script_bytes)
                    chown_deck(script_path)
                    args.extend(["--patch-script", str(script_path)])
            except Exception:
                pass

        env = os.environ.copy()
        env["RECOMPDECK_DATA_DIR"] = str(DATA_ROOT)
        env["RECOMPDECK_SOCK_PATH"] = str(IPC_SOCK_PATH)
        env["RECOMPDECK_BLACKBOX_PATH"] = str(BLACKBOX_SHM_PATH)
        env["RECOMPDECK_SAVE_DIR"] = str(save_dir)
        patch_romfs_dir = game_dir / "patch_romfs"
        if patch_romfs_dir.is_dir() and not env.get("RECOMPDECK_PATCH_ROMFS_DIR"):
            env["RECOMPDECK_PATCH_ROMFS_DIR"] = str(patch_romfs_dir)
        dlc_dir = game_dir / "dlc"
        if dlc_dir.is_dir() and not env.get("RECOMPDECK_DLC_DIR"):
            env["RECOMPDECK_DLC_DIR"] = str(dlc_dir)
        entry_offs = manifest.get("entry_offs")
        if isinstance(entry_offs, str) and entry_offs.strip() and not env.get("RECOMPDECK_ENTRY_OFF"):
            env["RECOMPDECK_ENTRY_OFF"] = entry_offs.strip()
        for flag_key, env_var in RUNTIME_FLAG_ENV_MAP.items():
            flag_val = self._runtime_flags.get(flag_key, "auto")
            if flag_val in ("0", "1"):
                env[env_var] = flag_val
        runtime_dir = f"/run/user/{DECK_UID}"
        if not env.get("XDG_RUNTIME_DIR") and Path(runtime_dir).is_dir():
            env["XDG_RUNTIME_DIR"] = runtime_dir
        if env.get("RECOMPDECK_HEADLESS") != "1" and not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
            env["DISPLAY"] = ":0"
        return args, env

    async def launch_game(self, title_id: str) -> bool:
        if self._game_running:
            self._event_log.event("launch_failed", title_id=title_id, reason="already_running",
                                  running_title=self._current_title_id)
            return False
        if not RUNNER_BIN.is_file():
            self._event_log.event("launch_failed", title_id=title_id, reason="runner_missing", runner=str(RUNNER_BIN))
            return False
        self._pause_builds()
        args, env = self._build_launch_spec(title_id)
        try:
            DATA_ROOT.mkdir(parents=True, exist_ok=True)
            chown_deck(DATA_ROOT)
            save_dir = Path(env["RECOMPDECK_SAVE_DIR"])
            save_dir.mkdir(parents=True, exist_ok=True)
            chown_deck(save_dir)
        except OSError as exc:
            self._resume_builds()
            self._event_log.event("launch_failed", title_id=title_id, reason=type(exc).__name__, detail=str(exc))
            return False
        logged_flags = set(RUNTIME_FLAG_ENV_MAP.values()) | {"RECOMPDECK_HEADLESS", "RECOMPDECK_ENTRY_OFF"}
        flags = {k: env[k] for k in sorted(logged_flags) if k in env}
        log_path, log_file = self._event_log.open_run_log(
            "sessions", title_id, header=[f"title {title_id}", "command " + " ".join(args), f"flags {flags}"]
        )
        self._game_running = True
        self._current_title_id = title_id
        self._stop_requested = False
        output: Dict[str, Any] = {}
        if log_file is not None:
            output = {"stdout": log_file, "stderr": asyncio.subprocess.STDOUT}
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                env=env,
                **output,
                **deck_proc_kwargs(),
            )
        except Exception as exc:
            self._game_running = False
            self._current_title_id = None
            self._resume_builds()
            if log_file is not None:
                log_file.close()
            self._event_log.event("launch_failed", title_id=title_id, reason=type(exc).__name__, detail=str(exc))
            return False
        self._game_proc = proc
        self._session_log_path = log_path
        self._session_log_file = log_file
        self._event_log.event("launch", title_id=title_id, pid=proc.pid, session_log=str(log_path) if log_path else None)
        if log_path is not None:
            self._session_guard = asyncio.create_task(self._guard_session_log(log_path))
        asyncio.create_task(self._watch_game_exit(proc, title_id, log_path, log_file, time.monotonic()))
        return True

    async def _guard_session_log(self, log_path: Path, interval_s: float = 30.0) -> None:
        """While a game runs, keep its log under its own limit and the log tree under its cap."""
        try:
            while True:
                await asyncio.sleep(interval_s)
                self._event_log.trim_live_log(log_path)
                self._event_log.enforce_cap(keep=[log_path])
        except asyncio.CancelledError:
            pass

    async def _flush_pending_sync(self, delay: float = 0.0) -> None:
        """Upload queued saves only when idle, awake, and (after resume) 10 s after Wi-Fi had time to return."""
        if delay:
            await asyncio.sleep(delay)
        for tid in list(self._pending_sync):
            if self._game_running or self._sleeping:
                return
            self._pending_sync.discard(tid)
            try:
                await self.sync_title_to_cloud(tid)
            except Exception:
                self._pending_sync.add(tid)

    async def _watch_game_exit(self, proc: asyncio.subprocess.Process, title_id: Optional[str] = None,
                               log_path: Optional[Path] = None, log_file: Optional[Any] = None,
                               started_at: Optional[float] = None) -> None:
        rc = await proc.wait()
        exited_title = title_id if title_id is not None else self._current_title_id
        duration = time.monotonic() - started_at if started_at is not None else 0.0
        if log_file is not None:
            try:
                log_file.close()
            except OSError:
                pass
        stopped_by_user = self._stop_requested
        if self._game_proc is proc:
            self._game_proc = None
            self._game_running = False
            self._current_title_id = None
            self._stop_requested = False
            if self._session_log_file is log_file:
                self._session_log_file = None
                self._session_log_path = None
            if self._session_guard is not None:
                self._session_guard.cancel()
                self._session_guard = None
        self._event_log.event("session_end", title_id=exited_title, result=describe_exit(rc),
                              duration_s=round(duration, 1), stopped_by_user=stopped_by_user)
        crash: Optional[Path] = None
        if rc != 0 and not stopped_by_user:
            blackbox = harvest_blackbox_shm(BLACKBOX_SHM_PATH, max_events=512)
            crash = self._event_log.write_crash_summary(
                exited_title or "unknown", rc, duration, log_path,
                extra={"blackbox_events": len(blackbox)},
            )
            self._event_log.event("crash", title_id=exited_title, result=describe_exit(rc), summary=str(crash) if crash else None)
        self._event_log.enforce_cap(keep=[log_path, crash])
        self._resume_builds()
        if exited_title:
            self._pending_sync.add(exited_title)
            asyncio.create_task(self._flush_pending_sync())

    async def _ipc_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()

        def _sync_exchange() -> Dict[str, Any]:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(1.0)
                sock.connect(IPC_SOCK_PATH)
                sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
                data = sock.recv(4096).decode("utf-8").strip()
                return json.loads(data) if data else {}

        return await loop.run_in_executor(None, _sync_exchange)
