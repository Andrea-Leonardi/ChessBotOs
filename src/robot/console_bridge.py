"""Bidirectional communication bridge between PC Orchestrator and ESP32-S3 Clock Console (ES3C40P).

Supports BOTH transport modes with an identical API:
  - USB Serial  : e.g. 'COM8' (plug-and-play at 115200 baud, zero network config)
  - Wi-Fi HTTP  : e.g. 'http://192.168.1.85/' (wireless via Console's port-80 /events & /cmd API)
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.parse
import urllib.request

import serial


class ConsoleBridge:
    """Thread-safe event listener and command sender for the ChessBot Clock Console."""

    def __init__(self, target: str, baud: int = 115200, poll_interval_s: float = 0.20):
        self.target = target.strip()
        self.baud = baud
        self.poll_interval_s = poll_interval_s
        self.is_http = self.target.startswith(("http://", "https://")) or (
            "." in self.target and not self.target.upper().startswith("COM")
        )
        if self.is_http:
            if not self.target.startswith(("http://", "https://")):
                self.target = "http://" + self.target
            self.target = self.target.rstrip("/")

        self.ser: serial.Serial | None = None
        self.events: queue.Queue[dict] = queue.Queue()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.connected = False
        self.console_ip: str | None = None

    def start(self) -> bool:
        if self.is_http:
            print(f"[CONSOLE] Connecting via Wi-Fi HTTP to {self.target} ...")
            try:
                with urllib.request.urlopen(f"{self.target}/status", timeout=2.5) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        self.console_ip = data.get("ip")
                        self.connected = True
                        print(f"[CONSOLE] Connected over Wi-Fi! Status={data}")
            except Exception as exc:
                print(f"[CONSOLE WARN] Initial Wi-Fi ping failed ({exc}) — will keep polling in background.")
        else:
            try:
                print(f"[CONSOLE] Opening Serial {self.target} @ {self.baud} baud...")
                self.ser = serial.Serial(self.target, self.baud, timeout=0.1)
                self.connected = True
                time.sleep(0.4)
                self.send_cmd("HOST:ONLINE")
            except Exception as exc:
                print(f"[CONSOLE ERR] Could not open {self.target}: {exc}")
                return False

        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        with self._lock:
            if self.ser is not None and self.ser.is_open:
                self.ser.close()
                self.ser = None
        self.connected = False

    def send_cmd(self, cmd: str, retries: int = 3) -> bool:
        """Send a single-line Host -> Console command (e.g. 'STATE:HUMAN', 'CALIB:OK')."""
        cmd = cmd.strip()
        if not cmd:
            return False
        if self.is_http:
            url = f"{self.target}/cmd?c={urllib.parse.quote(cmd)}"
            last_exc: Exception | None = None
            for attempt in range(max(1, retries)):
                try:
                    # Serialize against _poll_loop so only one socket hits ESP32's single-threaded WebServer
                    with self._lock:
                        with urllib.request.urlopen(url, timeout=2.5) as resp:
                            if resp.status == 200:
                                self.connected = True
                                return True
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < retries:
                        time.sleep(0.35 * (attempt + 1))
            self.connected = False
            print(f"[CONSOLE WARN] HTTP send '{cmd}' failed after {retries} tries: {last_exc}")
            return False
        else:
            with self._lock:
                if self.ser is None or not self.ser.is_open:
                    return False
                try:
                    self.ser.write((cmd + "\n").encode("utf-8"))
                    self.ser.flush()
                    return True
                except Exception as exc:
                    print(f"[CONSOLE WARN] Serial send '{cmd}' failed: {exc}")
                    return False

    def get_event(self, timeout: float = 0.0) -> dict | None:
        """Pop the next queued user button event dict from the Console, or None."""
        try:
            return self.events.get(timeout=timeout) if timeout > 0 else self.events.get_nowait()
        except queue.Empty:
            return None

    def drain_events(self) -> list[dict]:
        out: list[dict] = []
        while True:
            ev = self.get_event(0.0)
            if ev is None:
                break
            out.append(ev)
        return out

    def _enqueue_json_line(self, raw: str) -> None:
        raw = raw.strip()
        if not raw:
            return
        if raw.startswith("{") and raw.endswith("}"):
            try:
                ev = json.loads(raw)
                if isinstance(ev, dict):
                    if ev.get("evt") == "pong":
                        if ev.get("ip"):
                            self.console_ip = str(ev["ip"])
                        return
                    self.events.put(ev)
                    return
            except json.JSONDecodeError:
                pass
        # Informational console log (Wi-Fi IP banner, etc.)
        if "[WIFI]" in raw or "[HTTP]" in raw or "Display:" in raw:
            print(f"  [CONSOLE LOG] {raw}")

    def _poll_loop(self) -> None:
        last_hb = 0.0
        fail_streak = 0
        while not self._stop_ev.is_set():
            now = time.time()
            if self.is_http:
                try:
                    with self._lock:
                        with urllib.request.urlopen(f"{self.target}/events", timeout=2.0) as resp:
                            if resp.status == 200:
                                if not self.connected:
                                    print(f"[CONSOLE] Reconnected via Wi-Fi ({self.target})!")
                                self.connected = True
                                fail_streak = 0
                                arr = json.loads(resp.read().decode("utf-8", errors="replace"))
                                if isinstance(arr, list):
                                    for ev in arr:
                                        if isinstance(ev, dict):
                                            self.events.put(ev)
                except Exception:
                    fail_streak += 1
                    if fail_streak == 5 and self.connected:
                        self.connected = False
                        print(f"[CONSOLE WARN] Wi-Fi momentaneamente perso ({self.target}), riconnessione automatica in corso...")
                time.sleep(self.poll_interval_s)
            else:
                # Periodic HOST:ONLINE heartbeat so the screen keeps the green 'PC ONLINE' pill
                if now - last_hb >= 4.0:
                    self.send_cmd("HOST:ONLINE")
                    last_hb = now

                line = ""
                with self._lock:
                    if self.ser is not None and self.ser.is_open and self.ser.in_waiting > 0:
                        try:
                            line = self.ser.readline().decode("utf-8", errors="replace").strip()
                        except Exception:
                            line = ""
                if line:
                    self._enqueue_json_line(line)
                else:
                    time.sleep(0.04)
