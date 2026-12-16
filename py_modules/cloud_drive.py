# SPDX-License-Identifier: MIT
import hashlib
import html
import json
import shutil
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from py_modules.zst_archive import create_tar_zst, extract_tar_zst

MAX_ROLLING_SLOTS = 5
GOOGLE_DEVICE_CODE_URL = "https://oauth2.googleapis.com/device/code"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"


@dataclass(frozen=True)
class DeviceAuthPrompt:
    device_code: str
    user_code: str
    verification_url: str
    expires_in: int
    interval: int
    qr_svg: str = ""


def build_device_auth_payload(client_id: str) -> Dict[str, str]:
    return {"client_id": client_id, "scope": DRIVE_SCOPE}


# --- Pure-Python ISO/IEC 18004 QR Code Encoder (Versions 1..5, EC Level L, Byte Mode) ---
# (version): (size, total_data_codewords, ec_codewords, alignment_centers)
_QR_V_SPEC: Dict[int, Tuple[int, int, int, Tuple[int, ...]]] = {
    1: (21, 19, 7, ()),
    2: (25, 34, 10, (6, 18)),
    3: (29, 55, 15, (6, 22)),
    4: (33, 80, 20, (6, 26)),
    5: (37, 108, 26, (6, 30)),
}

# Format info bits for EC Level L (01) + Mask 0 (000) -> BCH(15,5) XOR 0x5412 = 0x77C4
_QR_FORMAT_L_MASK0 = 0x77C4


def _gf_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11D
        b >>= 1
    return res


def _rs_generator_poly(degree: int) -> List[int]:
    poly = [1]
    alpha = 1
    for _ in range(degree):
        nxt = [0] * (len(poly) + 1)
        for i, c in enumerate(poly):
            nxt[i] ^= c
            nxt[i + 1] ^= _gf_mul(c, alpha)
        poly = nxt
        alpha = _gf_mul(alpha, 2)
    return poly


def _rs_remainder(data: List[int], ec_count: int) -> List[int]:
    gen = _rs_generator_poly(ec_count)
    rem = [0] * ec_count
    for b in data:
        factor = b ^ rem[0]
        rem = rem[1:] + [0]
        for i in range(ec_count):
            rem[i] ^= _gf_mul(gen[i + 1], factor)
    return rem


def encode_qr_matrix(text: str) -> List[List[bool]]:
    """
    Encode UTF-8 text into a standard scannable ISO/IEC 18004 QR Code boolean matrix
    (Versions 1-5, Byte mode, EC Level L, Mask 0).
    """
    payload = text.encode("utf-8")
    version = None
    for v, (_sz, data_cw, _ec_cw, _align) in _QR_V_SPEC.items():
        if len(payload) <= data_cw - 2:
            version = v
            break
    if version is None:
        raise ValueError(f"QR payload too long ({len(payload)} bytes > 106 byte V5-L limit)")

    size, data_cw, ec_cw, align_centers = _QR_V_SPEC[version]

    # Bit stream: mode=0100 (byte), 8-bit length, payload, terminator, pad bytes
    bits: List[int] = [0, 1, 0, 0]
    for b in [len(payload)] + list(payload):
        for sh in range(7, -1, -1):
            bits.append((b >> sh) & 1)
    max_bits = data_cw * 8
    for _ in range(min(4, max_bits - len(bits))):
        bits.append(0)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_bytes = [
        sum(bits[i + k] << (7 - k) for k in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_cycle = (0xEC, 0x11)
    p_idx = 0
    while len(data_bytes) < data_cw:
        data_bytes.append(pad_cycle[p_idx & 1])
        p_idx += 1

    codewords = data_bytes + _rs_remainder(data_bytes, ec_cw)
    all_bits = [(cw >> sh) & 1 for cw in codewords for sh in range(7, -1, -1)]

    matrix: List[List[Optional[bool]]] = [[None] * size for _ in range(size)]
    reserved: List[List[bool]] = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            matrix[r][c] = val
            reserved[r][c] = True

    # Finder patterns + 1-module white separators
    for r0, c0 in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_center = 2 <= dr <= 4 and 2 <= dc <= 4
                    _set_func(r, c, in_outer and (on_border or in_center))

    # Alignment patterns (for Version >= 2)
    for r0 in align_centers:
        for c0 in align_centers:
            if reserved[r0][c0]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    val = max(abs(dr), abs(dc)) != 1
                    _set_func(r0 + dr, c0 + dc, val)

    # Timing patterns
    for i in range(8, size - 8):
        _set_func(6, i, (i % 2) == 0)
        _set_func(i, 6, (i % 2) == 0)

    # Dark module
    _set_func(4 * version + 9, 8, True)

    # Format information bits (15 bits, MSB=bit 14 -> LSB=bit 0)
    fmt_bits = [bool((_QR_FORMAT_L_MASK0 >> i) & 1) for i in range(15)]
    coords_a = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    coords_b = [
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
        (size - 5, 8), (size - 6, 8), (size - 7, 8), (8, size - 8),
        (8, size - 7), (8, size - 6), (8, size - 5), (8, size - 4),
        (8, size - 3), (8, size - 2), (8, size - 1),
    ]
    for idx in range(15):
        bit_val = fmt_bits[14 - idx]
        _set_func(coords_a[idx][0], coords_a[idx][1], bit_val)
        _set_func(coords_b[idx][0], coords_b[idx][1], bit_val)

    # Place data + EC bits in 2-column upward/downward zigzag + apply Mask 0 ((r + c) % 2 == 0)
    bit_i = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    raw_bit = bool(all_bits[bit_i]) if bit_i < len(all_bits) else False
                    bit_i += 1
                    masked = raw_bit ^ (((r + c) & 1) == 0)
                    matrix[r][c] = masked
        upward = not upward
        col -= 2

    return [[bool(cell) for cell in row] for row in matrix]


def render_device_auth_qr_svg(verification_url: str, user_code: str) -> str:
    """
    Generate a genuine scannable ISO/IEC 18004 QR Code + user_code SVG card
    for StudioPage.tsx (OAuth 2.0 Device Authorization Grant, zero desktop browser required).
    """
    qr_target = verification_url
    if user_code and "user_code=" not in qr_target:
        sep = "&" if "?" in qr_target else "?"
        qr_target = f"{qr_target}{sep}user_code={urllib.parse.quote(user_code)}"
    matrix = encode_qr_matrix(qr_target)
    grid = len(matrix)
    quiet = 2
    cell_px = 4
    qr_px = (grid + quiet * 2) * cell_px

    cells: List[str] = []
    for r, row in enumerate(matrix):
        for c, on in enumerate(row):
            if on:
                x = 8 + (c + quiet) * cell_px
                y = 8 + (r + quiet) * cell_px
                cells.append(f'<rect x="{x}" y="{y}" width="{cell_px}" height="{cell_px}" fill="#111"/>')

    text_x = qr_px + 20
    svg_w = max(340, text_x + 170)
    svg_h = max(160, qr_px + 16)
    safe_url = html.escape(verification_url)
    safe_code = html.escape(user_code)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">'
        f'<rect width="{svg_w}" height="{svg_h}" rx="10" fill="#fff"/>'
        + "".join(cells)
        + f'<text x="{text_x}" y="48" font-family="sans-serif" font-size="11" fill="#444">{safe_url}</text>'
        + f'<text x="{text_x}" y="88" font-family="monospace" font-weight="bold" font-size="20" fill="#000">{safe_code}</text>'
        + f'<text x="{text_x}" y="118" font-family="sans-serif" font-size="11" fill="#666">Google Drive Cloud Sync</text>'
        + "</svg>"
    )


def request_google_device_code(client_id: str, endpoint: str = GOOGLE_DEVICE_CODE_URL) -> DeviceAuthPrompt:
    data = urllib.parse.urlencode(build_device_auth_payload(client_id)).encode("utf-8")
    req = urllib.request.Request(endpoint, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    ver_url = str(obj.get("verification_url") or obj.get("verification_uri") or "https://www.google.com/device")
    u_code = str(obj["user_code"])
    return DeviceAuthPrompt(
        device_code=str(obj["device_code"]),
        user_code=u_code,
        verification_url=ver_url,
        expires_in=int(obj.get("expires_in", 1800)),
        interval=int(obj.get("interval", 5)),
        qr_svg=render_device_auth_qr_svg(ver_url, u_code),
    )


def poll_google_device_token(
    client_id: str,
    client_secret: str,
    device_code: str,
    endpoint: str = GOOGLE_TOKEN_URL,
) -> Dict[str, Any]:
    payload = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "device_code": device_code,
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        }
    ).encode("utf-8")
    req = urllib.request.Request(endpoint, data=payload, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def refresh_google_access_token(
    client_id: str,
    client_secret: str,
    refresh_token: str,
    endpoint: str = GOOGLE_TOKEN_URL,
) -> Dict[str, Any]:
    payload = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")
    req = urllib.request.Request(endpoint, data=payload, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def save_oauth_tokens(token_path: Path, tokens: Dict[str, Any]) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(tokens)
    if "expires_in" in record and "expires_at" not in record:
        record["expires_at"] = int(time.time()) + int(record["expires_in"])
    tmp = token_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(token_path)


def load_oauth_tokens(token_path: Path) -> Optional[Dict[str, Any]]:
    if not token_path.is_file():
        return None
    try:
        return json.loads(token_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_gdrive_multipart_upload(
    file_path: Path,
    parent_folder_id: str,
    mime_type: str = "application/zstd",
) -> Tuple[str, bytes]:
    """Build Google Drive REST v3 multipart upload body for .tar.zst saves / .foz shaders."""
    boundary = "recompdeck_gdrive_boundary_v2"
    meta = json.dumps({"name": file_path.name, "parents": [parent_folder_id]}).encode("utf-8")
    raw = file_path.read_bytes()
    body = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
        + meta
        + f"\r\n--{boundary}\r\nContent-Type: {mime_type}\r\n\r\n".encode("utf-8")
        + raw
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    return f"multipart/related; boundary={boundary}", body


def upload_file_to_gdrive(
    file_path: Path,
    access_token: str,
    parent_folder_id: str = "root",
    mime_type: str = "application/zstd",
    endpoint: str = GOOGLE_DRIVE_UPLOAD_URL,
) -> Dict[str, Any]:
    """Upload a .tar.zst save or .foz shader archive to Google Drive via REST v3 multipart."""
    ctype, body = build_gdrive_multipart_upload(file_path, parent_folder_id, mime_type=mime_type)
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": ctype,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def create_rolling_save_archive(
    save_dir: Path,
    out_dir: Path,
    steam_id64: str,
    title_id: str,
    timestamp: Optional[int] = None,
    profile_json: Optional[Path] = None,
    foz_shader_cache: Optional[Path] = None,
) -> Path:
    """
    Package /saves/<SteamID64>/<TitleID> into a timestamped .tar.zst archive,
    prune older slots beyond MAX_ROLLING_SLOTS (5), and sync profile.json + .foz shaders
    to DeckRecompCloud/games/<TitleID>/.
    """
    ts = timestamp if timestamp is not None else int(time.time())
    game_cloud_dir = out_dir / "DeckRecompCloud" / "games" / title_id
    slot_dir = game_cloud_dir / "saves" / steam_id64
    slot_dir.mkdir(parents=True, exist_ok=True)

    archive_path = slot_dir / f"save_{ts}.tar.zst"
    create_tar_zst(save_dir, archive_path, arcname=title_id)

    if profile_json and profile_json.is_file():
        shutil.copy2(profile_json, game_cloud_dir / "profile.json")
    if foz_shader_cache and foz_shader_cache.is_file():
        shaders_dir = game_cloud_dir / "shaders"
        shaders_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(foz_shader_cache, shaders_dir / foz_shader_cache.name)

    slots: List[Path] = sorted(slot_dir.glob("save_*.tar.*"), key=lambda p: p.name)
    while len(slots) > MAX_ROLLING_SLOTS:
        oldest = slots.pop(0)
        oldest.unlink(missing_ok=True)

    return archive_path


def restore_save_archive(archive_path: Path, dest_root: Path) -> None:
    extract_tar_zst(archive_path, dest_root)


def import_external_save(source_dir: Path, target_save_dir: Path) -> int:
    """1-click Save Importer from Eden/Ryujinx/Yuzu/Switch save directories."""
    if not source_dir.is_dir():
        return 0
    target_save_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in source_dir.rglob("*"):
        if item.is_file():
            rel = item.relative_to(source_dir)
            dest = target_save_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
            copied += 1
    return copied
