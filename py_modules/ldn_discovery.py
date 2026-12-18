# SPDX-License-Identifier: MIT
import asyncio
import base64
import json
import socket
import struct
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

LDN_MITM_UDP_PORT = 11452


@dataclass(frozen=True)
class LdnRoomBeacon:
    title_id: str
    host_name: str
    player_count: int
    max_players: int
    room_code: str

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self)).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> Optional["LdnRoomBeacon"]:
        try:
            obj = json.loads(data.decode("utf-8"))
            return cls(
                title_id=str(obj["title_id"]),
                host_name=str(obj["host_name"]),
                player_count=int(obj["player_count"]),
                max_players=int(obj["max_players"]),
                room_code=str(obj["room_code"]),
            )
        except Exception:
            return None


def validate_relay_endpoint(relay_url: str) -> str:
    """
    Guardrail: Nextendo shut down in December 2026 and MUST NOT be integrated.
    Only self-hosted / Rustendo / P2P endpoints are permitted.
    """
    if "nextendo" in relay_url.lower():
        raise ValueError("Nextendo was shut down in December 2026; use local nn::ldn or Rustendo/P2P rooms")
    return relay_url


def encode_rustendo_room_code(ipv4: str, port: int, title_tag: int = 0) -> str:
    """
    Encode a P2P / Rustendo peer endpoint (IPv4 + UDP port + 16-bit title tag) into a
    shareable room code (e.g. 'RSTD-XXXX-XXXX-XXXX') for zero-server Deck-to-Deck play.
    """
    ip_bytes = socket.inet_aton(ipv4)
    packed = ip_bytes + struct.pack(">HH", port & 0xFFFF, title_tag & 0xFFFF)
    b32 = base64.b32encode(packed).decode("ascii").rstrip("=")
    # 8 bytes -> 13 base32 chars
    return f"RSTD-{b32[:4]}-{b32[4:8]}-{b32[8:]}"


def decode_rustendo_room_code(room_code: str) -> Tuple[str, int, int]:
    """Decode a 'RSTD-...' room code back into (ipv4, port, title_tag)."""
    cleaned = room_code.strip().upper().replace("-", "")
    if not cleaned.startswith("RSTD"):
        raise ValueError("Invalid Rustendo/P2P room code prefix")
    b32_body = cleaned[4:]
    pad_len = (-len(b32_body)) % 8
    raw = base64.b32decode(b32_body + ("=" * pad_len))
    if len(raw) != 8:
        raise ValueError("Invalid Rustendo/P2P room code payload size")
    ipv4 = socket.inet_ntoa(raw[:4])
    port, title_tag = struct.unpack(">HH", raw[4:8])
    return ipv4, port, title_tag


def broadcast_ldn_beacon(
    beacon: LdnRoomBeacon,
    port: int = LDN_MITM_UDP_PORT,
    target_addr: str = "255.255.255.255",
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        if target_addr == "255.255.255.255":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(beacon.to_bytes(), (target_addr, port))


class _LdnBeaconCollector(asyncio.DatagramProtocol):
    def __init__(self) -> None:
        self.rooms: Dict[str, LdnRoomBeacon] = {}

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        beacon = LdnRoomBeacon.from_bytes(data)
        if beacon is not None:
            key = f"{addr[0]}:{beacon.title_id}:{beacon.room_code}"
            self.rooms[key] = beacon


async def listen_for_ldn_beacons(
    bind_host: str = "127.0.0.1",
    port: int = 0,
    duration_sec: float = 0.15,
) -> List[LdnRoomBeacon]:
    """Async ldn_mitm-compatible UDP LAN room scanner for Deck-to-Deck / Deck-to-console play."""
    loop = asyncio.get_running_loop()
    collector = _LdnBeaconCollector()
    transport, _ = await loop.create_datagram_endpoint(
        lambda: collector,
        local_addr=(bind_host, port),
    )
    try:
        await asyncio.sleep(duration_sec)
    finally:
        transport.close()
    return list(collector.rooms.values())
