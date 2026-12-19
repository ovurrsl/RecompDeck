# SPDX-License-Identifier: MIT
"""Local, organized logs for builds and play sessions.

Layout under the plugin's log directory (one place for everything):

    README.txt            what each folder holds (written on start)
    plugin/plugin.log     backend log, rotated (plugin.log.1 ... .5)
    events/YYYY-MM-DD.jsonl
                          one JSON object per event: build requests, launches,
                          exits, crashes; easy to grep and to attach to bug reports
    sessions/<time>_<title>.log
                          everything the runner printed during one play session
    builds/<time>_<title>.log
                          output of one build job
    crashes/<time>_<title>.json
                          summary written when a session ends abnormally

Logs stay on the device. The whole tree is capped (oldest files are removed
first); exporting goes through the diagnostics sanitizer.
"""
from __future__ import annotations

import json
import os
import re
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, IO, Iterable, Optional, Tuple

DEFAULT_TREE_CAP_BYTES = 50 * 1024 * 1024
PLUGIN_LOG_MAX_BYTES = 2 * 1024 * 1024
PLUGIN_LOG_BACKUPS = 5
CRASH_TAIL_LINES = 200

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")

README_TEXT = """RecompDeck logs
===============
plugin/    backend log of the Decky plugin (rotated)
events/    one JSON line per event (build requests, launches, exits, crashes), one file per day
sessions/  everything the native runner printed during one play session
builds/    output of one build job
crashes/   short summary of each session that ended abnormally

Old files are deleted automatically when the folder grows past its size cap.
These files stay on this device; use the plugin's bug-report export to share them.
"""


def _stamp(now: Optional[float] = None) -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() if now is None else now))


def _safe(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name or "unknown").strip("._")
    return (cleaned or "unknown")[:64]


def describe_exit(returncode: Optional[int]) -> str:
    """Human-readable exit description: 'exit 0', 'exit 3' or 'signal SIGSEGV (11)'."""
    if returncode is None:
        return "unknown"
    if returncode < 0:
        sig = -returncode
        try:
            return f"signal {signal.Signals(sig).name} ({sig})"
        except ValueError:
            return f"signal {sig}"
    return f"exit {returncode}"


class EventLog:
    """Owns the log tree. All methods are safe to call when the disk is not writable:
    logging must never break a build or a game launch."""

    def __init__(self, root: Path, tree_cap_bytes: int = DEFAULT_TREE_CAP_BYTES) -> None:
        self.root = Path(root)
        self.tree_cap_bytes = tree_cap_bytes
        self._started = False

    # ----- setup -----------------------------------------------------------
    def start(self) -> None:
        try:
            for sub in ("plugin", "events", "sessions", "builds", "crashes"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
            readme = self.root / "README.txt"
            if not readme.is_file() or readme.read_text(encoding="utf-8") != README_TEXT:
                readme.write_text(README_TEXT, encoding="utf-8")
            self._started = True
        except OSError:
            pass

    def stop(self) -> None:
        self._started = False

    def info(self, message: str, now: Optional[float] = None) -> None:
        """Append one line to plugin/plugin.log. The file is opened per write (no handle is
        kept open) and rotated to plugin.log.1 .. .5 when it grows past its limit."""
        if not self._started:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() if now is None else now))
        path = self.root / "plugin" / "plugin.log"
        try:
            if path.is_file() and path.stat().st_size >= PLUGIN_LOG_MAX_BYTES:
                for i in range(PLUGIN_LOG_BACKUPS - 1, 0, -1):
                    older = path.with_name(f"plugin.log.{i}")
                    if older.exists():
                        os.replace(older, path.with_name(f"plugin.log.{i + 1}"))
                os.replace(path, path.with_name("plugin.log.1"))
            with path.open("a", encoding="utf-8") as f:
                f.write(f"{ts} {message}\n")
        except OSError:
            pass

    # ----- events ----------------------------------------------------------
    def event(self, kind: str, now: Optional[float] = None, **fields: Any) -> Dict[str, Any]:
        ts = time.time() if now is None else now
        record: Dict[str, Any] = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)),
            "event": kind,
        }
        record.update(fields)
        try:
            day = time.strftime("%Y-%m-%d", time.localtime(ts))
            path = self.root / "events" / f"{day}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        except OSError:
            pass
        self.info(f"{kind} {json.dumps(fields, sort_keys=True, default=str)}", now=ts)
        return record

    # ----- per-run files ---------------------------------------------------
    def open_run_log(self, kind: str, title_id: str, header: Iterable[str] = (),
                     now: Optional[float] = None) -> Tuple[Optional[Path], Optional[IO[bytes]]]:
        """Create sessions/ or builds/ file for one run; returns (path, binary file) or (None, None)."""
        if kind not in ("sessions", "builds"):
            raise ValueError(f"unknown run log kind: {kind}")
        path = self.root / kind / f"{_stamp(now)}_{_safe(title_id)}.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            f = path.open("ab")
            for line in header:
                f.write(("# " + line + "\n").encode("utf-8", "replace"))
            f.flush()
            return path, f
        except OSError:
            return None, None

    def write_crash_summary(self, title_id: str, returncode: Optional[int], duration_s: float,
                            session_log: Optional[Path], extra: Optional[Dict[str, Any]] = None,
                            now: Optional[float] = None) -> Optional[Path]:
        summary: Dict[str, Any] = {
            "title_id": title_id,
            "result": describe_exit(returncode),
            "returncode": returncode,
            "duration_s": round(duration_s, 1),
            "session_log": str(session_log) if session_log else None,
            "last_lines": tail_lines(session_log, CRASH_TAIL_LINES) if session_log else [],
        }
        if extra:
            summary.update(extra)
        path = self.root / "crashes" / f"{_stamp(now)}_{_safe(title_id)}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
            return path
        except OSError:
            return None

    # ----- size cap --------------------------------------------------------
    def enforce_cap(self, keep: Iterable[Path] = ()) -> int:
        """Delete the oldest files in the tree until it fits the cap; returns bytes removed.
        Files in keep (for example logs still being written) and README.txt are never removed."""
        protected = {Path(p).resolve() for p in keep}
        protected.add((self.root / "README.txt").resolve())
        files = []
        try:
            for dirpath, _dirs, names in os.walk(self.root):
                for n in names:
                    p = Path(dirpath) / n
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    files.append((st.st_mtime, st.st_size, p))
        except OSError:
            return 0
        total = sum(sz for _, sz, _ in files)
        removed = 0
        for _mtime, sz, p in sorted(files, key=lambda t: t[0]):
            if total <= self.tree_cap_bytes:
                break
            if p.resolve() in protected:
                continue
            try:
                p.unlink()
            except OSError:
                continue
            total -= sz
            removed += sz
        return removed


def tail_lines(path: Optional[Path], count: int) -> list:
    if path is None:
        return []
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as f:
            return [line.rstrip("\n") for line in deque(f, maxlen=count)]
    except OSError:
        return []
