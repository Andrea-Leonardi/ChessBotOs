"""Zero-config local LAN auto-discovery for ChessBot ESP32 Wi-Fi nodes.

Automatically locates:
  - Overhead ESP32-S3-CAM (OV5640) via its HTTP /status camera register JSON
  - ESP32-S3 Clock Console (ES3C40P) via its HTTP /status console JSON

Checks the last-known IP cached in `src/config/last_devices.json` first (< 100 ms),
falling back to a parallel /24 subnet scan (~0.9 s) whenever the router assigns a new IP.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import socket
import urllib.request

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_CACHE_PATH = os.path.abspath(os.path.join(_BASE_DIR, "..", "config", "last_devices.json"))


def _get_local_subnet_prefix() -> str | None:
    """Return the local IPv4 /24 prefix (e.g. '192.168.1.') without sending network packets."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        parts = local_ip.split(".")
        if len(parts) == 4:
            return ".".join(parts[:3]) + "."
    except Exception:
        pass
    return None


def _load_cache() -> dict[str, str]:
    if os.path.exists(_CACHE_PATH):
        try:
            with open(_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


def _save_cache(data: dict[str, str]) -> None:
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        with open(_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def _classify_esp32_host(ip: str, timeout: float = 0.7) -> str | None:
    """Probe http://<ip>/status and return 'console', 'camera', or None."""
    try:
        with urllib.request.urlopen(f"http://{ip}/status", timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read(4096).decode("utf-8", errors="ignore")
            data = json.loads(raw)
            if not isinstance(data, dict):
                return None
            # Clock Console signature: {"online":true,"host_online":...,"screen":...,"phase":...}
            if "host_online" in data and "screen" in data:
                return "console"
            # ESP32-CAM signature: {"framesize":...} or OV5640 register dump {"0x3400":...}
            if any(k in data for k in ("framesize", "quality", "xclk", "0x3400", "0x3500", "pixformat")):
                return "camera"
    except Exception:
        pass
    return None


def discover_chessbot_devices(
    want_camera: bool = True,
    want_console: bool = True,
) -> dict[str, str]:
    """Locate ChessBot camera and/or clock console URLs on the local LAN.

    Returns dict containing found keys: 'camera' -> 'http://.../', 'console' -> 'http://.../'.
    """
    found: dict[str, str] = {}
    cache = _load_cache()

    # 1. Fast path: verify cached IPs first (2 quick tries so a busy ESP32 redraw doesn't miss!)
    for role, needed in (("camera", want_camera), ("console", want_console)):
        if not needed:
            continue
        cached_ip = cache.get(role, "").strip()
        if cached_ip:
            for attempt_timeout in (1.2, 1.8):
                if _classify_esp32_host(cached_ip, timeout=attempt_timeout) == role:
                    found[role] = f"http://{cached_ip}/"
                    break

    if (not want_camera or "camera" in found) and (not want_console or "console" in found):
        return found

    # 2. Parallel /24 subnet scan (~1.5 s across 254 IPs)
    prefix = _get_local_subnet_prefix()
    if not prefix:
        print("[DISCOVER WARN] Could not determine local LAN subnet.")
        return found

    print(f"[DISCOVER] Scansione automatica rete {prefix}1..254 per ESP32 ChessBot...")

    def _probe(host_idx: int) -> tuple[str, str] | None:
        ip = f"{prefix}{host_idx}"
        try:
            sock = socket.create_connection((ip, 80), timeout=0.55)
            sock.close()
        except Exception:
            return None
        role = _classify_esp32_host(ip, timeout=1.2)
        if role is not None:
            return role, ip
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=80) as ex:
        for res in ex.map(_probe, range(1, 255)):
            if res is None:
                continue
            role, ip = res
            if role == "camera" and want_camera and "camera" not in found:
                found["camera"] = f"http://{ip}/"
                cache["camera"] = ip
            elif role == "console" and want_console and "console" not in found:
                found["console"] = f"http://{ip}/"
                cache["console"] = ip

    if cache:
        _save_cache(cache)
    return found
