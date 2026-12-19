# SPDX-License-Identifier: MIT
import asyncio
import base64
import hashlib
import hmac
import json
import re
import secrets
import struct
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlsplit

from py_modules.zst_archive import zstd_compress_bytes

MAX_LOG_BYTES = 50 * 1024 * 1024  # 50 MB strict FIFO cap
LIVE_CONSOLE_PORT = 8485
LIVE_CONSOLE_HOST = "127.0.0.1"
MAX_CONSOLE_LINE_BYTES = 8 * 1024  # request line / single header line
MAX_CONSOLE_HEADERS = 64
MAX_CONSOLE_BODY_BYTES = 16 * 1024
MAX_CONSOLE_FRAME_BYTES = 64 * 1024
CONSOLE_READ_TIMEOUT_SEC = 10.0
_LOOPBACK_BIND_HOSTS = frozenset({"127.0.0.1", "::1"})
_LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
BLACKBOX_MAGIC = 0x52424258  # 'RBBX'
BLACKBOX_HEADER_SIZE = 64
BLACKBOX_PACKET_SIZE = 64

_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_HOME_RE = re.compile(r"/home/[A-Za-z0-9._-]+")
_TOKEN_RE = re.compile(r"(ya29\.[A-Za-z0-9._-]+|Bearer\s+[A-Za-z0-9._-]+)")
_KEY_HASH_RE = re.compile(r"\b[0-9a-fA-F]{32,64}\b")


@dataclass(frozen=True)
class HarvestedTraceEvent:
    rdtsc_timestamp: int
    host_rip: int
    arg0: int
    arg1: int
    guest_arm_pc: int
    event_id: int
    channel_level: int
    core_id: int


class HleSpoofRegistry:
    """
    Mode 2 Live HLE Service Spoofing table: allows overriding return codes
    (e.g. 0x0 ResultSuccess) on stuck nn::* services at runtime without recompiling.
    """

    def __init__(self) -> None:
        self._overrides: Dict[str, int] = {}

    def set_override(self, service_name: str, result_code: int) -> None:
        self._overrides[service_name] = int(result_code) & 0xFFFFFFFF

    def clear_override(self, service_name: str) -> None:
        self._overrides.pop(service_name, None)

    def snapshot(self) -> Dict[str, int]:
        return dict(self._overrides)


def sanitize_diagnostic_text(raw: str) -> str:
    """Strip /home/deck user paths, IP addresses, key hashes, and OAuth tokens before export."""
    out = _HOME_RE.sub("/home/<user>", raw)
    out = _IP_RE.sub("<ip>", out)
    out = _TOKEN_RE.sub("<redacted_token>", out)
    out = _KEY_HASH_RE.sub("<redacted_hex>", out)
    return out


def enforce_log_fifo_cap(log_dir: Path, max_bytes: int = MAX_LOG_BYTES) -> int:
    """Enforce strict 50 MB FIFO cap on local diagnostic logs; returns bytes removed."""
    if not log_dir.is_dir():
        return 0
    files = sorted((p for p in log_dir.iterdir() if p.is_file()), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in files)
    removed = 0
    for p in files:
        if total <= max_bytes:
            break
        sz = p.stat().st_size
        p.unlink(missing_ok=True)
        total -= sz
        removed += sz
    return removed


def harvest_blackbox_shm(
    shm_path: Path = Path("/dev/shm/recomp_blackbox.bin"),
    max_events: int = 4096,
) -> List[HarvestedTraceEvent]:
    """
    Harvest the 4 MB /dev/shm binary ring buffer after game exit or SIGSEGV/SIGKILL crash.
    """
    if not shm_path.is_file():
        return []
    raw = shm_path.read_bytes()
    if len(raw) < BLACKBOX_HEADER_SIZE:
        return []

    magic, _version, write_idx, capacity = struct.unpack_from("<IIQQ", raw, 0)
    if magic != BLACKBOX_MAGIC or capacity == 0:
        return []

    count = min(write_idx, capacity, max_events)
    start_idx = write_idx - count
    events: List[HarvestedTraceEvent] = []
    for i in range(start_idx, write_idx):
        slot = i % capacity
        off = BLACKBOX_HEADER_SIZE + slot * BLACKBOX_PACKET_SIZE
        if off + BLACKBOX_PACKET_SIZE > len(raw):
            break
        rdtsc, rip, a0, a1, arm_pc, ev_id, ch_lvl, core = struct.unpack_from(
            "<QQQQIHBB", raw, off
        )
        events.append(
            HarvestedTraceEvent(
                rdtsc_timestamp=rdtsc,
                host_rip=rip,
                arg0=a0,
                arg1=a1,
                guest_arm_pc=arm_pc,
                event_id=ev_id,
                channel_level=ch_lvl,
                core_id=core,
            )
        )
    return events


def rank_unimplemented_stubs(events: Sequence[HarvestedTraceEvent]) -> List[Tuple[int, int]]:
    """Mode 1 Micro-Profiler: return [(event_id, hit_count)] sorted by most frequent stub hits."""
    counts = Counter(ev.event_id for ev in events)
    return counts.most_common()


def export_forensic_jsonl_zst(
    events: Sequence[HarvestedTraceEvent],
    out_path: Path,
    log_dir_for_cap: Optional[Path] = None,
) -> Path:
    """Mode 3 Full Forensic Trace: export sanitized events as Zstandard-compressed .jsonl.zst."""
    lines = [sanitize_diagnostic_text(json.dumps(asdict(ev))) for ev in events]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(zstd_compress_bytes(payload))
    if log_dir_for_cap is not None:
        enforce_log_fifo_cap(log_dir_for_cap)
    return out_path


def _encode_ws_frame(opcode: int, payload: bytes) -> bytes:
    fin_op = 0x80 | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        return bytes([fin_op, n]) + payload
    if n < 65536:
        return bytes([fin_op, 126]) + struct.pack(">H", n) + payload
    return bytes([fin_op, 127]) + struct.pack(">Q", n) + payload


def _encode_ws_text_frame(text: str) -> bytes:
    return _encode_ws_frame(0x1, text.encode("utf-8"))


class _WsFrameTooLarge(Exception):
    """Client frame payload exceeds the console frame cap."""


async def _read_ws_client_frame(
    reader: asyncio.StreamReader,
    max_payload: int = MAX_CONSOLE_FRAME_BYTES,
    read_timeout: float = CONSOLE_READ_TIMEOUT_SEC,
) -> Optional[Tuple[int, bytes]]:
    """
    Decode a single RFC 6455 client-to-server WebSocket frame.
    Returns (opcode, payload), or None on EOF / timeout mid-frame.
    Raises _WsFrameTooLarge when the declared payload exceeds max_payload.
    """
    try:
        hdr = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None
    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    length = hdr[1] & 0x7F

    async def _rest() -> bytes:
        n = length
        if n == 126:
            n = struct.unpack(">H", await reader.readexactly(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", await reader.readexactly(8))[0]
        if n > max_payload:
            raise _WsFrameTooLarge(n)
        mask_key = await reader.readexactly(4) if masked else b""
        data = await reader.readexactly(n)
        return bytes(b ^ mask_key[i & 3] for i, b in enumerate(data)) if masked else data

    try:
        data = await asyncio.wait_for(_rest(), timeout=read_timeout)
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError):
        return None
    return opcode, data


def parse_svc_id(service: str, explicit_svc_id: Optional[int] = None) -> Optional[int]:
    if explicit_svc_id is not None:
        return int(explicit_svc_id) & 0xFF
    s = service.strip().lower()
    if s.startswith("svc:"):
        try:
            return int(s[4:], 0) & 0xFF
        except ValueError:
            return None
    try:
        return int(s, 0) & 0xFF
    except ValueError:
        return None


def _read_blackbox_write_idx(shm_path: Path) -> int:
    if not shm_path.is_file():
        return 0
    try:
        with shm_path.open("rb") as f:
            hdr = f.read(16)
        if len(hdr) < 16:
            return 0
        magic, _ver, write_idx = struct.unpack_from("<IIQ", hdr, 0)
        return write_idx if magic == BLACKBOX_MAGIC else 0
    except OSError:
        return 0


def generate_console_token() -> str:
    """Per-session random token required by every live console request."""
    return secrets.token_urlsafe(32)


def _is_loopback_bind_host(host: str) -> bool:
    return host in _LOOPBACK_BIND_HOSTS


def _hostname_of(authority: str) -> Optional[str]:
    try:
        return urlsplit("//" + authority).hostname
    except ValueError:
        return None


def _is_local_host_header(value: str) -> bool:
    return _hostname_of(value.strip()) in _LOCAL_HOSTNAMES


def _is_local_origin(value: str) -> bool:
    try:
        parts = urlsplit(value.strip())
        hostname = parts.hostname
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and hostname in _LOCAL_HOSTNAMES


def _http_response(status: str, ctype: bytes, body: bytes) -> bytes:
    return (
        f"HTTP/1.1 {status}\r\nContent-Type: ".encode("ascii")
        + ctype
        + f"\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
        + body
    )


def _json_error(status: str, message: str) -> bytes:
    return _http_response(status, b"application/json", json.dumps({"status": "error", "message": message}).encode("utf-8"))


async def start_live_console_server(
    shm_path: Path,
    spoof_registry: HleSpoofRegistry,
    *,
    token: str,
    host: str = LIVE_CONSOLE_HOST,
    port: int = LIVE_CONSOLE_PORT,
    on_spoof_ipc=None,
    stream_interval_sec: float = 0.25,
    max_body_bytes: int = MAX_CONSOLE_BODY_BYTES,
    max_frame_bytes: int = MAX_CONSOLE_FRAME_BYTES,
    read_timeout_sec: float = CONSOLE_READ_TIMEOUT_SEC,
) -> asyncio.AbstractServer:
    """
    Mode 2 Live Interactive Console (http://127.0.0.1:8485/?token=...).
    Allocated ONLY when Developer Mode is ON and the user selects a console telemetry mode.
    Security model:
      - binds loopback only (never the LAN);
      - every request must carry the per-session token (``?token=`` query or
        ``X-RecompDeck-Token`` header), including the WebSocket upgrade and POST;
      - Host and (when present) Origin must name a loopback host, which blocks
        cross-site and DNS-rebinding requests from browser pages;
      - header lines, header count, POST bodies and WebSocket frames are capped,
        and header/body/frame reads time out.
    Supports:
      - GET /ws       : RFC 6455 WebSocket continuously streaming /dev/shm trace events & handling client frames
      - GET /snapshot : [Snapshot Last 15s] JSON dump + stub rankings
      - POST /spoof   : Live HLE Service Spoofing ({"service": "nn::...", "svc_id": 33, "result": 0})
    """
    if not token:
        raise ValueError("live console requires a non-empty session token")
    if not _is_loopback_bind_host(host):
        raise ValueError(f"live console must bind a loopback address, not {host!r}")
    ws_guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
    expected_token = token.encode("utf-8")

    def _token_ok(query_token: str, header_token: str) -> bool:
        presented = (header_token or query_token).encode("utf-8")
        return hmac.compare_digest(presented, expected_token)

    async def _apply_spoof(service: str, result_code: int, svc_id: Optional[int], clear: bool = False) -> None:
        if clear:
            if service:
                spoof_registry.clear_override(service)
        elif service:
            spoof_registry.set_override(service, result_code)
        resolved_svc = parse_svc_id(service, svc_id)
        if on_spoof_ipc is not None and resolved_svc is not None:
            try:
                await on_spoof_ipc(resolved_svc, None if clear else (int(result_code) & 0xFFFFFFFF))
            except Exception:
                pass

    def _build_stream_payload(max_events: int = 64) -> str:
        events = harvest_blackbox_shm(shm_path, max_events=max_events)
        ranked = rank_unimplemented_stubs(events)
        return json.dumps(
            {
                "type": "blackbox_stream",
                "event_count": len(events),
                "stub_ranking": [{"event_id": eid, "hits": hits} for eid, hits in ranked],
                "spoofs": spoof_registry.snapshot(),
                "events": [asdict(e) for e in events[-16:]],
            }
        )

    async def _read_head(reader: asyncio.StreamReader) -> Optional[Tuple[str, str, Dict[str, str]]]:
        req_line = await reader.readline()
        if not req_line:
            return None
        parts = req_line.decode("utf-8", "replace").strip().split(" ")
        method = parts[0] if parts else "GET"
        target = parts[1] if len(parts) > 1 else "/"
        headers: Dict[str, str] = {}
        count = 0
        while True:
            line = await reader.readline()
            if not line or line == b"\r\n":
                break
            count += 1
            if count > MAX_CONSOLE_HEADERS:
                raise ValueError("too many headers")
            if b":" in line:
                k, v = line.decode("utf-8", "replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()
        return method, target, headers

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                head = await asyncio.wait_for(_read_head(reader), timeout=read_timeout_sec)
            except asyncio.TimeoutError:
                writer.write(_json_error("408 Request Timeout", "request header timeout"))
                await writer.drain()
                return
            except ValueError:  # header line over the reader limit, or too many headers
                writer.write(_json_error("431 Request Header Fields Too Large", "request headers too large"))
                await writer.drain()
                return
            if head is None:
                return
            method, target, headers = head
            url = urlsplit(target)
            path = url.path or "/"
            query_token = parse_qs(url.query).get("token", [""])[0]

            if not _is_local_host_header(headers.get("host", "")):
                writer.write(_json_error("403 Forbidden", "host not allowed"))
                await writer.drain()
                return
            origin = headers.get("origin")
            if origin is not None and not _is_local_origin(origin):
                writer.write(_json_error("403 Forbidden", "origin not allowed"))
                await writer.drain()
                return
            if not _token_ok(query_token, headers.get("x-recompdeck-token", "")):
                writer.write(_json_error("401 Unauthorized", "missing or invalid session token"))
                await writer.drain()
                return

            # RFC 6455 WebSocket upgrade on /ws
            if headers.get("upgrade", "").lower() == "websocket" and "sec-websocket-key" in headers:
                ws_key = headers["sec-websocket-key"]
                accept = base64.b64encode(
                    hashlib.sha1((ws_key + ws_guid).encode("ascii")).digest()
                ).decode("ascii")
                handshake = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                )
                writer.write(handshake.encode("ascii"))
                await writer.drain()

                last_idx = _read_blackbox_write_idx(shm_path)
                writer.write(_encode_ws_text_frame(_build_stream_payload(64)))
                await writer.drain()

                def _next_frame() -> "asyncio.Task[Optional[Tuple[int, bytes]]]":
                    return asyncio.create_task(_read_ws_client_frame(reader, max_frame_bytes, read_timeout_sec))

                # Continuous bidirectional loop: push updates when blackbox advances and handle client frames
                read_task = _next_frame()
                try:
                    while not writer.is_closing():
                        done, _ = await asyncio.wait({read_task}, timeout=stream_interval_sec)
                        if read_task in done:
                            try:
                                frame = read_task.result()
                            except _WsFrameTooLarge:
                                # 1009 Message Too Big
                                writer.write(_encode_ws_frame(0x8, struct.pack(">H", 1009)))
                                await writer.drain()
                                break
                            if frame is None:
                                break
                            opcode, payload = frame
                            if opcode == 0x8:  # Close
                                writer.write(_encode_ws_frame(0x8, b""))
                                await writer.drain()
                                break
                            if opcode == 0x9:  # Ping -> Pong
                                writer.write(_encode_ws_frame(0xA, payload))
                                await writer.drain()
                            elif opcode == 0x1:  # Text JSON command
                                try:
                                    msg = json.loads(payload.decode("utf-8", "replace"))
                                except Exception:
                                    msg = {}
                                if not isinstance(msg, dict):
                                    msg = {}
                                cmd = msg.get("cmd")
                                if cmd == "spoof":
                                    await _apply_spoof(
                                        str(msg.get("service", "")),
                                        int(msg.get("result", 0)),
                                        msg.get("svc_id"),
                                        clear=False,
                                    )
                                    writer.write(_encode_ws_text_frame(json.dumps({"type": "spoof_ack", "spoofs": spoof_registry.snapshot()})))
                                    await writer.drain()
                                elif cmd == "clear_spoof":
                                    await _apply_spoof(
                                        str(msg.get("service", "")),
                                        0,
                                        msg.get("svc_id"),
                                        clear=True,
                                    )
                                    writer.write(_encode_ws_text_frame(json.dumps({"type": "spoof_ack", "spoofs": spoof_registry.snapshot()})))
                                    await writer.drain()
                                elif cmd == "snapshot":
                                    writer.write(_encode_ws_text_frame(_build_stream_payload(256)))
                                    await writer.drain()
                            read_task = _next_frame()
                        else:
                            cur_idx = _read_blackbox_write_idx(shm_path)
                            if cur_idx != last_idx:
                                last_idx = cur_idx
                                writer.write(_encode_ws_text_frame(_build_stream_payload(64)))
                                await writer.drain()
                finally:
                    if not read_task.done():
                        read_task.cancel()
                        try:
                            await read_task
                        except (asyncio.CancelledError, Exception):
                            pass
                return

            if method == "POST" and path == "/spoof":
                try:
                    length = int(headers.get("content-length", "0"))
                except ValueError:
                    length = -1
                if length < 0:
                    writer.write(_json_error("400 Bad Request", "invalid Content-Length"))
                    await writer.drain()
                    return
                if length > max_body_bytes:
                    writer.write(_json_error("413 Payload Too Large", "request body too large"))
                    await writer.drain()
                    return
                try:
                    body = (
                        await asyncio.wait_for(reader.readexactly(length), timeout=read_timeout_sec)
                        if length > 0
                        else b"{}"
                    )
                except asyncio.TimeoutError:
                    writer.write(_json_error("408 Request Timeout", "request body timeout"))
                    await writer.drain()
                    return
                try:
                    data = json.loads(body.decode("utf-8"))
                    if not isinstance(data, dict):
                        raise ValueError("body must be a JSON object")
                    svc = str(data.get("service", ""))
                    res_code = int(data.get("result", 0))
                except (ValueError, TypeError):
                    writer.write(_json_error("400 Bad Request", "invalid JSON body"))
                    await writer.drain()
                    return
                svc_id = data.get("svc_id")
                clear = bool(data.get("clear", False))
                await _apply_spoof(svc, res_code, svc_id, clear=clear)
                resp = json.dumps({"status": "ok", "spoofs": spoof_registry.snapshot()}).encode("utf-8")
                ctype = b"application/json"
            elif method != "GET":
                writer.write(_json_error("405 Method Not Allowed", "method not allowed"))
                await writer.drain()
                return
            elif path == "/snapshot":
                events = harvest_blackbox_shm(shm_path, max_events=256)
                ranked = rank_unimplemented_stubs(events)
                resp = json.dumps(
                    {
                        "event_count": len(events),
                        "stub_ranking": [{"event_id": eid, "hits": hits} for eid, hits in ranked],
                        "spoofs": spoof_registry.snapshot(),
                        "recent_events": [asdict(e) for e in events[-32:]],
                    }
                ).encode("utf-8")
                ctype = b"application/json"
            else:
                resp = (
                    b"<!doctype html><html><body style='background:#12151c;color:#eee;font-family:monospace'>"
                    b"<h1>RecompDeck Live Dev Console</h1>"
                    b"<script>const t=encodeURIComponent(new URLSearchParams(location.search).get('token')||'');</script>"
                    b"<button onclick=\"fetch('/snapshot?token='+t).then(r=>r.json()).then(d=>out.textContent=JSON.stringify(d,null,2))\">"
                    b"[Snapshot Last 15s]</button>"
                    b"<pre id='out'>Connecting ws://.../ws ...</pre>"
                    b"<script>const ws=new WebSocket('ws://'+location.host+'/ws?token='+t);"
                    b"ws.onmessage=e=>{document.getElementById('out').textContent=e.data};</script>"
                    b"</body></html>"
                )
                ctype = b"text/html"

            writer.write(_http_response("200 OK", ctype, resp))
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    return await asyncio.start_server(_handle, host, port, limit=MAX_CONSOLE_LINE_BYTES)
