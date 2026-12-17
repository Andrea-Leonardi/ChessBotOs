"""Fast targeted & preset dataset collector for ChessBot (ESP32-S3-CAM v2).

Primary workflow (Targeted Piece Mode — default):
  1. Choose a piece + color (e.g. 'r' + 'c' -> black_rook).
  2. Place 1, 2, or more pieces of that type anywhere on the board.
  3. Press SPACE: grabs a fresh frame, automatically detects WHICH squares are occupied
     (using pure Lab contrast vs empty board — NO old neural net required!), and saves ONLY
     those occupied cells as 136x136 crops (~5.7 mm padding on every side so tall crowns are
     never clipped!).
  4. Move the pieces to new squares and press SPACE again!

Also includes:
  - Click on any square in the preview to manually toggle occupied/empty before saving
  - '0' to capture a clean Empty Board Reference (even higher occupancy accuracy!)
  - 'u' to undo/delete the last saved capture cleanly
  - '1..5' quick full-board presets (start, swap, center, empty, midgame) so you can also
    grab ~8-10 crowded-board shots where neighboring pieces appear inside the 5.7 mm margin!

Usage:
    python -m src.vision.collect_dataset --source http://192.168.1.79/
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import os
import shutil
import sys
import time
import urllib.request
from collections import Counter
from urllib.parse import urlparse

import cv2
import numpy as np

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.vision.board_detector import detect_chessboard_quad
from src.vision.piece_classifier import (
    CELL_PX,
    CLASSES,
    DEFAULT_CROP_PAD_PX,
    IMG_SIDE_PX,
    PIECE_SHORT,
    classify_pieces_grid,
    extract_cell_crop,
    get_default_classifier,
    warp_board_with_margin,
)

DATASET_DIR = os.path.join(_ROOT_DIR, "datasets", "v2_esp32s3")
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR_PARAMS = cv2.aruco.DetectorParameters()
DETECTOR_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, DETECTOR_PARAMS)

WARP_DST = np.array([
    [0.0, 0.0],
    [float(IMG_SIDE_PX), 0.0],
    [float(IMG_SIDE_PX), float(IMG_SIDE_PX)],
    [0.0, float(IMG_SIDE_PX)],
], dtype=np.float32)

FILES = "abcdefgh"
RANKS = "87654321"

FEN_TO_LABEL = {
    "P": "white_pawn", "R": "white_rook", "N": "white_knight",
    "B": "white_bishop", "Q": "white_queen", "K": "white_king",
    "p": "black_pawn", "r": "black_rook", "n": "black_knight",
    "b": "black_bishop", "q": "black_queen", "k": "black_king",
}

PRESETS: dict[str, tuple[str, str]] = {
    "start":   ("Posizione iniziale 32 pezzi (Bianchi 1-2, Neri 7-8)", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"),
    "swap":    ("Lati invertiti (Bianchi 7-8, Neri 1-2)",              "RNBQKBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbqkbnr"),
    "center":  ("32 pezzi al centro (righe 3-6)",                      "8/8/rnbqkbnr/pppppppp/PPPPPPPP/RNBQKBNR/8/8"),
    "empty":   ("Scacchiera vuota (64 celle empty)",                   "8/8/8/8/8/8/8/8"),
    "midgame": ("Mediogioco sparso (pezzi vicini tra loro)",           "r4rk1/pp2bppp/2n1bn2/3pp3/3PP3/2N1BN2/PP2BPPP/R4RK1"),
}
PRESET_KEYS = ["start", "swap", "center", "empty", "midgame"]

KEY_TO_PIECE = {
    ord("r"): "rook",   ord("R"): "rook",
    ord("n"): "knight", ord("N"): "knight",
    ord("b"): "bishop", ord("B"): "bishop",
    ord("q"): "queen",  ord("Q"): "queen",
    ord("k"): "king",   ord("K"): "king",
    ord("p"): "pawn",   ord("P"): "pawn",
}

PIECE_DEFAULT_COUNT = {
    "pawn": 8,
    "rook": 2,
    "knight": 2,
    "bishop": 2,
    "queen": 1,
    "king": 1,
}


def fen_to_grid(fen: str) -> list[list[str]]:
    """Expand the piece-placement field of a FEN string into an 8x8 list of class labels.

    Row 0 corresponds to rank 8 (top of the warped board image) and row 7 to rank 1 (bottom).
    Digits '1'..'8' represent consecutive empty squares along a rank.
    """
    rows = fen.strip().split()[0].split("/")
    if len(rows) != 8:
        raise ValueError(f"FEN non valido: {fen}")
    grid: list[list[str]] = []
    for row_s in rows:
        row: list[str] = []
        for ch in row_s:
            if ch.isdigit():
                row.extend(["empty"] * int(ch))
            elif ch in FEN_TO_LABEL:
                row.append(FEN_TO_LABEL[ch])
            else:
                raise ValueError(f"Carattere FEN sconosciuto '{ch}'")
        grid.append(row)
    return grid


def extract_base_url(raw: str) -> str | None:
    s = raw.strip()
    if s.isdigit():
        return None
    if not s.startswith(("http://", "https://")):
        s = "http://" + s
    p = urlparse(s)
    return f"{p.scheme}://{p.hostname}" if p.hostname else None


def configure_esp32_square(source_raw: str, size_px: int = 1024) -> None:
    """Ask the ESP32-S3-CAM HTTP server to crop its OV5640 sensor to a square aspect ratio.

    Cropping on-sensor reduces JPEG size/latency and matches our square 8x8 chessboard geometry.
    """
    base = extract_base_url(source_raw)
    if not base or size_px <= 0:
        return
    url = (
        f"{base}/resolution?sx=324&sy=0&ex=2299&ey=1951"
        f"&offx=16&offy=4&tx=2844&ty=1968&ox={size_px}&oy={size_px}&scale=1&binning=0"
    )
    try:
        with urllib.request.urlopen(url, timeout=4.0) as resp:
            resp.read()
        print(f"[CAM] Risoluzione quadrata ESP32-CAM impostata ({size_px}x{size_px})")
    except Exception as exc:
        print(f"[WARN] Impossibile impostare risoluzione {size_px}x{size_px}: {exc}")


class SnapshotCamera:
    """Low-latency snapshot fetcher for ESP32-S3-CAM (/capture) or local OpenCV webcam.

    Uses a persistent HTTP keep-alive connection (`http.client.HTTPConnection`) to avoid TCP
    handshake overhead on every shot, and flushes 1 buffered DMA frame (`fb_count=2`) before
    decoding the fresh frame so the image always reflects the board *after* moving pieces.
    """

    def __init__(self, source_raw: str):
        self.base = extract_base_url(source_raw)
        self.cap = None
        self._conn: http.client.HTTPConnection | None = None
        self._host: str = ""
        self._port: int = 80
        if self.base is not None:
            p = urlparse(self.base)
            self._host = p.hostname or ""
            self._port = p.port or 80
            self.url = f"{self.base}/capture"
        else:
            self.url = None
            idx = int(source_raw) if source_raw.strip().isdigit() else source_raw
            self.cap = cv2.VideoCapture(idx)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _fetch_http_bytes(self, timeout: float = 4.0) -> bytes | None:
        for _ in range(2):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
                self._conn.request("GET", "/capture", headers={"Connection": "keep-alive", "Cache-Control": "no-cache"})
                resp = self._conn.getresponse()
                data = resp.read()
                if resp.status == 200 and data:
                    return data
            except Exception:
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:
                    pass
                self._conn = None
        return None

    def _fetch_http(self, timeout: float = 4.0) -> np.ndarray | None:
        raw = self._fetch_http_bytes(timeout=timeout)
        if not raw:
            return None
        buf = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None

    def grab(self, flush: bool = True) -> np.ndarray | None:
        if self.url is not None:
            if flush:
                # Discard 1 stale double-buffer frame without wasting CPU decoding it!
                self._fetch_http_bytes(timeout=3.0)
            for attempt in range(3):
                im = self._fetch_http(timeout=4.0)
                if im is not None:
                    return im
                time.sleep(0.10 * (attempt + 1))
            return None
        if self.cap is not None and self.cap.isOpened():
            if flush:
                self.cap.grab()
            ok, im = self.cap.read()
            return im if ok else None
        return None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self.cap is not None:
            self.cap.release()


def load_csv_rows(csv_path: str) -> list[dict[str, str]]:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(csv_path: str, rows: list[dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["capture_id", "square", "rel_path", "label"])
        writer.writeheader()
        writer.writerows(rows)


def append_csv_rows(csv_path: str, rows: list[dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["capture_id", "square", "rel_path", "label"])
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def next_capture_id(dataset_dir: str) -> int:
    if not os.path.isdir(dataset_dir):
        return 1
    nums = []
    for name in os.listdir(dataset_dir):
        if name.startswith("scatto_") and os.path.isdir(os.path.join(dataset_dir, name)):
            try:
                nums.append(int(name.split("_")[1]))
            except (IndexError, ValueError):
                pass
    return (max(nums) + 1) if nums else 1


def detect_and_warp(
    frame: np.ndarray,
    pad_px: int = DEFAULT_CROP_PAD_PX,
    locked_corners: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict | None, dict[int, np.ndarray]]:
    """Locate the 8x8 board corners (or reuse `locked_corners` for ~2 ms speed) and warp with real margin.

    Returns (warped_800, warped_padded_836, board_info, marker_map).
    """
    if locked_corners is not None:
        warped, warped_padded = warp_board_with_margin(frame, locked_corners, pad_px=pad_px)
        return warped, warped_padded, {"corners": locked_corners, "method": "LOCKED"}, {4: np.zeros((1, 2)), 5: np.zeros((1, 2))}

    corners, ids, _ = DETECTOR.detectMarkers(frame)
    marker_map: dict[int, np.ndarray] = {}
    if ids is not None:
        for c, mid in zip(corners, ids.flatten()):
            marker_map[int(mid)] = c[0]
    p4_px = marker_map[4].mean(axis=0) if 4 in marker_map else None
    p5_px = marker_map[5].mean(axis=0) if 5 in marker_map else None
    board_info = detect_chessboard_quad(frame, p4_px=p4_px, p5_px=p5_px)
    if board_info is None:
        return None, None, None, marker_map
    warped, warped_padded = warp_board_with_margin(frame, board_info["corners"], pad_px=pad_px)
    return warped, warped_padded, board_info, marker_map


def detect_occupied_squares_cv(
    warped_bgr: np.ndarray,
    ref_empty_lab: np.ndarray | None = None,
    expected_k: int = 0,
    sensitivity_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect occupied squares WITHOUT any neural network using Lab contrast + Sobel edge gradient!

    When `expected_k > 0` (e.g. 8 for pawns, 2 for R/N/B, 1 for Q/K), selects the exact Top-K
    highest-scoring squares on the 8x8 board so lighting shifts never drop or add extra squares!
    """
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if ref_empty_lab is not None:
        diff = lab - ref_empty_lab
        dist_map = np.sqrt(
            (0.95 * diff[:, :, 0]) ** 2
            + (1.45 * diff[:, :, 1]) ** 2
            + (1.45 * diff[:, :, 2]) ** 2
        )
    else:
        # Estimate smooth empty-square color per parity from the clean majority of squares
        sq_med = np.zeros((8, 8, 3), dtype=np.float32)
        par_vals: dict[int, list[np.ndarray]] = {0: [], 1: []}
        for r in range(8):
            for c in range(8):
                patch = lab[r * CELL_PX + 16 : (r + 1) * CELL_PX - 16, c * CELL_PX + 16 : (c + 1) * CELL_PX - 16]
                m = np.median(patch.reshape(-1, 3), axis=0)
                sq_med[r, c] = m
                par_vals[(r + c) % 2].append(m)

        global_par = {par: np.median(np.array(vals), axis=0) for par, vals in par_vals.items()}
        clean_pool: dict[int, list[tuple[int, int, np.ndarray]]] = {0: [], 1: []}
        for r in range(8):
            for c in range(8):
                par = (r + c) % 2
                if float(np.linalg.norm(sq_med[r, c] - global_par[par])) < 18.0:
                    clean_pool[par].append((r, c, sq_med[r, c]))

        bg_map = np.zeros_like(lab)
        for r in range(8):
            for c in range(8):
                par = (r + c) % 2
                pool = clean_pool[par]
                if len(pool) >= 2:
                    cands = sorted(pool, key=lambda t: (t[0] - r) ** 2 + (t[1] - c) ** 2)[:6]
                    ws = [1.0 / (0.5 + (t[0] - r) ** 2 + (t[1] - c) ** 2) for t in cands]
                    bg_col = sum(w * t[2] for w, t in zip(ws, cands)) / sum(ws)
                else:
                    bg_col = global_par[par]
                bg_map[r * CELL_PX : (r + 1) * CELL_PX, c * CELL_PX : (c + 1) * CELL_PX] = bg_col

        diff = lab - bg_map
        dist_map = np.sqrt(
            (0.95 * diff[:, :, 0]) ** 2
            + (1.45 * diff[:, :, 1]) ** 2
            + (1.45 * diff[:, :, 2]) ** 2
        )

    # Edge/texture gradient boosts white pieces on white squares & dark pieces on dark squares!
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy) / 4.0

    # Inner 68x68 core per cell: a piece covers >=20% of core while neighbor leaning stays in outer 16px rim
    scores = np.zeros((8, 8), dtype=np.float32)
    margin = 16
    for r in range(8):
        for c in range(8):
            y1, y2 = r * CELL_PX + margin, (r + 1) * CELL_PX - margin
            x1, x2 = c * CELL_PX + margin, (c + 1) * CELL_PX - margin
            lab_s = float(np.percentile(dist_map[y1:y2, x1:x2], 86))
            grd_s = float(np.percentile(grad_mag[y1:y2, x1:x2], 88))
            scores[r, c] = lab_s + 0.45 * grd_s

    occ = np.zeros((8, 8), dtype=bool)
    if expected_k > 0:
        k = min(int(expected_k), 64)
        flat_idx = np.argsort(scores.ravel())[::-1][:k]
        for idx in flat_idx:
            occ[idx // 8, idx % 8] = True
    else:
        base_noise = float(np.percentile(scores, 50))
        thr = max(20.0, base_noise + 14.0) + sensitivity_offset
        occ = scores > thr
    return occ, scores


def draw_preview(
    warped: np.ndarray,
    cells_to_save: dict[tuple[int, int], str],
    scores: np.ndarray | None,
    header1: str,
    header2: str,
    header3: str,
    pad_px: int = DEFAULT_CROP_PAD_PX,
    confs: dict[tuple[int, int], float] | None = None,
    selected_rc: tuple[int, int] | None = None,
) -> np.ndarray:
    vis = warped.copy()
    for r in range(8):
        for c in range(8):
            x1, y1 = c * CELL_PX, r * CELL_PX
            lbl = cells_to_save.get((r, c))
            conf = confs.get((r, c), 1.0) if confs is not None else 1.0
            low_conf = (confs is not None and conf < 0.92)
            sq = f"{FILES[c]}{RANKS[r]}"
            if lbl is None:
                cv2.rectangle(vis, (x1, y1), (x1 + CELL_PX, y1 + CELL_PX), (85, 85, 85), 1)
            elif lbl == "empty":
                if low_conf:
                    cv2.rectangle(vis, (x1 + 2, y1 + 2), (x1 + CELL_PX - 2, y1 + CELL_PX - 2), (35, 95, 255), 3)
                    cv2.rectangle(vis, (x1 + 4, y1 + 4), (x1 + 66, y1 + 22), (25, 20, 40), -1)
                    cv2.putText(vis, f"-- {int(round(conf*100))}%", (x1 + 6, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 140, 255), 1, cv2.LINE_AA)
                else:
                    cv2.rectangle(vis, (x1 + 2, y1 + 2), (x1 + CELL_PX - 2, y1 + CELL_PX - 2), (140, 155, 175), 1)
            else:
                if low_conf:
                    col = (40, 100, 255)  # Red-orange highlight for low-confidence AI predictions!
                else:
                    col = (80, 245, 120) if lbl.startswith("white") else (60, 200, 255)
                if confs is None:
                    # Show 5.7mm padded crop box in target mode
                    px1 = max(0, x1 - pad_px)
                    py1 = max(0, y1 - pad_px)
                    px2 = min(IMG_SIDE_PX - 1, x1 + CELL_PX + pad_px)
                    py2 = min(IMG_SIDE_PX - 1, y1 + CELL_PX + pad_px)
                    cv2.rectangle(vis, (px1, py1), (px2, py2), (220, 180, 50), 1)
                cv2.rectangle(vis, (x1 + 2, y1 + 2), (x1 + CELL_PX - 2, y1 + CELL_PX - 2), col, 3)
                short = PIECE_SHORT.get(lbl, "??")
                if confs is not None:
                    tag_txt = f"{short} {int(round(conf*100))}%"
                    cv2.rectangle(vis, (x1 + 4, y1 + 4), (x1 + 78, y1 + 24), (16, 20, 26), -1)
                    cv2.putText(vis, tag_txt, (x1 + 7, y1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                else:
                    cv2.rectangle(vis, (x1 + 4, y1 + 4), (x1 + 44, y1 + 24), (16, 20, 26), -1)
                    cv2.putText(vis, short, (x1 + 8, y1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

            cv2.putText(vis, sq, (x1 + CELL_PX - 23, y1 + CELL_PX - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 185, 185), 1, cv2.LINE_AA)
            if scores is not None:
                cv2.putText(vis, f"{scores[r, c]:.0f}", (x1 + 5, y1 + CELL_PX - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (145, 160, 175), 1, cv2.LINE_AA)

    if selected_rc is not None:
        sr, sc = selected_rc
        sx1, sy1 = sc * CELL_PX, sr * CELL_PX
        cv2.rectangle(vis, (sx1 + 1, sy1 + 1), (sx1 + CELL_PX - 1, sy1 + CELL_PX - 1), (0, 255, 255), 4)

    hud_h = 86
    canvas = np.full((IMG_SIDE_PX + hud_h, IMG_SIDE_PX, 3), (20, 24, 32), dtype=np.uint8)
    canvas[hud_h:, :] = vis
    cv2.putText(canvas, header1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (90, 245, 140), 1, cv2.LINE_AA)
    cv2.putText(canvas, header2, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 230, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, header3, (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (165, 185, 210), 1, cv2.LINE_AA)
    return canvas


def select_ai_cells_to_save(ai_grid: dict[tuple[int, int], str], save_all_64: bool = False) -> dict[tuple[int, int], str]:
    """In AI-assisted mode, save ALL occupied cells + hard empty cells adjacent to pieces (up to 12)."""
    if save_all_64:
        return dict(ai_grid)
    occupied = {(r, c): lbl for (r, c), lbl in ai_grid.items() if lbl != "empty"}
    adj_empty: list[tuple[int, int]] = []
    for (r, c), lbl in ai_grid.items():
        if lbl != "empty":
            continue
        has_neighbor = any(
            (r + dr, c + dc) in occupied
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)
        )
        if has_neighbor:
            adj_empty.append((r, c))
    out = dict(occupied)
    for rc in adj_empty[:12]:
        out[rc] = "empty"
    return out


def save_selected_cells(
    warped: np.ndarray,
    warped_padded: np.ndarray,
    cells_to_save: dict[tuple[int, int], str],
    dataset_dir: str,
    csv_path: str,
    mode_tag: str,
    board_method: str,
    pad_px: int = DEFAULT_CROP_PAD_PX,
) -> tuple[str, int]:
    idx = next_capture_id(dataset_dir)
    cap_id = f"scatto_{idx:04d}"
    cap_dir = os.path.join(dataset_dir, cap_id)
    cells_dir = os.path.join(cap_dir, "cells")
    os.makedirs(cells_dir, exist_ok=True)

    # Fast disk I/O: save 1 high-quality JPEG for full padded board (~5ms vs ~400ms for 2 large PNGs)
    # and fast lossless PNG (level 1) for the small 136x136 cell crops!
    cv2.imwrite(os.path.join(cap_dir, "full_warped_padded.jpg"), warped_padded, [cv2.IMWRITE_JPEG_QUALITY, 95])

    png_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    rows_to_add: list[dict[str, str]] = []
    for (r, c), lbl in sorted(cells_to_save.items()):
        sq = f"{FILES[c]}{RANKS[r]}"
        crop = extract_cell_crop(warped, r, c, pad_px=pad_px, padded_board=warped_padded)
        fname = f"{sq}.png"
        cv2.imwrite(os.path.join(cells_dir, fname), crop, png_params)
        rows_to_add.append({
            "capture_id": cap_id,
            "square": sq,
            "rel_path": f"{cap_id}/cells/{fname}",
            "label": lbl,
        })

    meta = {
        "capture_id": cap_id,
        "mode": mode_tag,
        "board_method": board_method,
        "saved_cells": len(rows_to_add),
        "crop_pad_px": pad_px,
        "crop_pad_mm": round(pad_px * (254.0 / IMG_SIDE_PX), 2),
        "crop_size_px": CELL_PX + 2 * pad_px,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(cap_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    append_csv_rows(csv_path, rows_to_add)
    return cap_id, len(rows_to_add)


def undo_last_capture(dataset_dir: str, csv_path: str) -> str | None:
    rows = load_csv_rows(csv_path)
    if not rows:
        return None
    last_id = rows[-1]["capture_id"]
    kept = [r for r in rows if r["capture_id"] != last_id]
    write_csv_rows(csv_path, kept)
    cap_dir = os.path.join(dataset_dir, last_id)
    if os.path.isdir(cap_dir):
        shutil.rmtree(cap_dir, ignore_errors=True)
    return last_id


def print_dataset_stats(csv_path: str) -> None:
    rows = load_csv_rows(csv_path)
    caps = len({r["capture_id"] for r in rows})
    cnt = Counter(r["label"] for r in rows)
    print(f"[DATASET] Scatti: {caps} | Celle salvate: {len(rows)}")
    print("  " + " | ".join(f"{PIECE_SHORT[c]}:{cnt.get(c, 0)}" for c in CLASSES))


def main() -> None:
    parser = argparse.ArgumentParser(description="ChessBot Dataset v2 Collector (Targeted Piece + Presets, ~5.7mm padded crops)")
    parser.add_argument("--source", default="http://192.168.1.79/", help="ESP32-CAM IP/URL o indice webcam")
    parser.add_argument("--res", type=int, default=1024, help="Risoluzione quadrata ESP32-CAM (default 1024, 0=skip)")
    parser.add_argument("--pad", type=int, default=DEFAULT_CROP_PAD_PX, help="Padding per lato in px (default 18 px = 5.7 mm)")
    parser.add_argument("--ai", action="store_true", help="Avvia direttamente in modalita AI-Assisted (labeling supervisionato con modello allenato)")
    args = parser.parse_args()

    configure_esp32_square(args.source, args.res)
    cam = SnapshotCamera(args.source)

    # Active mode: "target" | "ai" (supervised auto-labeling!) | preset name ("start".."midgame")
    mode = "ai" if args.ai else "target"
    target_color = "black"
    target_piece = "rook"
    expected_k = PIECE_DEFAULT_COUNT[target_piece]
    ref_empty_lab: np.ndarray | None = None
    locked_corners: np.ndarray | None = None
    manual_overrides: dict[tuple[int, int], bool] = {}
    ai_grid: dict[tuple[int, int], str] = {}
    ai_confs: dict[tuple[int, int], float] = {}
    ai_selected: tuple[int, int] | None = (0, 0)
    need_ai_predict = args.ai

    pad_mm = args.pad * (254.0 / IMG_SIDE_PX)
    print(f"\n=== ChessBot Dataset v2 Collector (crop {CELL_PX + 2*args.pad}x{CELL_PX + 2*args.pad} px = +{pad_mm:.1f} mm per lato) ===")
    print("  MODALITA AI-ASSISTED (tasto 'a' o --ai — metti TANTI pezzi misti, l'AI etichetta, tu controlli!):")
    print("    SPAZIO      : scatta foto fresca + predice tutte le 64 celle con ConvNeXt-Tiny (~10ms)")
    print("    Click sx    : seleziona una cella sbagliata -> r/n/b/q/k/p pezzo, c/w/x colore, e=vuota")
    print("    Click dx    : imposta subito la cella cliccata come 'empty' (1 click!)")
    print("    INVIO       : CONFERMA e salva tutti i pezzi + fino a 12 celle vuote adiacenti (tasto 's' = tutte 64)")
    print("  MODALITA PEZZO SINGOLO (tasto 't'):")
    print("    r/n/b/q/k/p : scegli pezzo (P=8 | R,N,B=2 | Q,K=1) | c=colore | +/- cambia K | SPAZIO=scatta&salva")
    print("  UTILITA & PRESET:")
    print("    0=Ref vuota | l=Riaggancia angoli | 1..5=Preset (start/swap/center/empty/midgame) | u=Undo | f=Refresh | ESC=Esci\n")
    print_dataset_stats(LABELS_CSV)

    win = "ChessBot Dataset v2 (a=AI-Assisted | t=Pezzo Singolo | SPAZIO=scatta | INVIO=salva | l=riaggancia | u=undo | ESC=esci)"
    hud_h = 86
    state: dict = {"occ": np.zeros((8, 8), dtype=bool), "dirty": True}

    def on_mouse(event, x, y, flags, param):
        nonlocal ai_selected
        if y < hud_h:
            return
        cc = max(0, min(7, x // CELL_PX))
        rr = max(0, min(7, (y - hud_h) // CELL_PX))
        if mode == "target":
            if event == cv2.EVENT_LBUTTONDOWN:
                cur_val = manual_overrides.get((rr, cc), bool(state["occ"][rr, cc]))
                manual_overrides[(rr, cc)] = not cur_val
                state["dirty"] = True
        elif mode == "ai":
            if event == cv2.EVENT_LBUTTONDOWN:
                ai_selected = (rr, cc)
                state["dirty"] = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                ai_selected = (rr, cc)
                ai_grid[(rr, cc)] = "empty"
                ai_confs[(rr, cc)] = 1.0
                state["dirty"] = True

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    frame = cam.grab(flush=True)
    if frame is None:
        print("[ERR] Impossibile leggere dalla camera. Controlla IP/Wi-Fi.")
        cam.close()
        return

    warped: np.ndarray | None = None
    warped_padded: np.ndarray | None = None
    binfo: dict | None = None
    mmap: dict[int, np.ndarray] = {}
    cells_to_save: dict[tuple[int, int], str] = {}
    need_rewarp = True

    def render_current_view() -> None:
        nonlocal warped, warped_padded, binfo, mmap, cells_to_save, locked_corners, need_rewarp, need_ai_predict
        if need_rewarp:
            warped, warped_padded, binfo, mmap = detect_and_warp(frame, pad_px=args.pad, locked_corners=locked_corners)
            if binfo is not None and locked_corners is None:
                locked_corners = binfo["corners"].copy()
                print(f"[LOCK] Angoli scacchiera agganciati ({binfo['method']}) -> scatti successivi istantanei! (premi 'l' se sposti la scacchiera)")
            need_rewarp = False
            if mode == "ai":
                need_ai_predict = True

        if warped is None or binfo is None:
            preview = cv2.resize(frame, (IMG_SIDE_PX, IMG_SIDE_PX))
            cv2.putText(preview, "SCACCHIERA NON RILEVATA - premi 'f' o 'l' per riprovare", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 80, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, preview)
            cells_to_save = {}
            return

        rob_ok = "OK" if (4 in mmap and 5 in mmap) else "NO"
        ref_tag = "REF VUOTA:OK" if ref_empty_lab is not None else "REF:auto (0)"
        lock_tag = "LOCK:ON (l)" if locked_corners is not None else "LOCK:OFF"

        if mode == "ai":
            if need_ai_predict or not ai_grid:
                t_ai = time.perf_counter()
                preds = classify_pieces_grid(warped, padded_board=warped_padded)
                ai_grid.clear()
                ai_confs.clear()
                for r in range(8):
                    for c in range(8):
                        ai_grid[(r, c)] = preds[r][c][0]
                        ai_confs[(r, c)] = preds[r][c][1]
                need_ai_predict = False
                clf = get_default_classifier()
                print(f"[AI] Predette 64 celle con {clf.arch} in {1000*(time.perf_counter()-t_ai):.0f} ms")

            cells_to_save = dict(ai_grid)
            n_pieces = sum(1 for v in ai_grid.values() if v != "empty")
            n_low = sum(1 for v in ai_confs.values() if v < 0.92)
            sel_txt = ""
            if ai_selected is not None:
                sr, sc = ai_selected
                sel_txt = f" | Sel:{FILES[sc]}{RANKS[sr]}={ai_grid.get((sr, sc), 'empty')}"
            clf = get_default_classifier()
            h1 = f"AI-ASSISTED ({clf.arch}): {n_pieces} pezzi | Dubbie (<92%, ROSSE): {n_low}{sel_txt}"
            h2 = f"{lock_tag} | Colore attivo: {target_color.upper()} (c/w/x) | INVIO=SALVA pezzi+vuote vicine | s=Salva tutte 64"
            h3 = "SPAZIO=Nuovo scatto AI | ClickSx+r/n/b/q/k/p/e modifica | ClickDx=empty | u=Undo | t=Pezzo Singolo"
            vis = draw_preview(
                warped, cells_to_save, None, h1, h2, h3,
                pad_px=args.pad, confs=ai_confs, selected_rc=ai_selected,
            )
        elif mode == "target":
            occ, scores = detect_occupied_squares_cv(
                warped, ref_empty_lab=ref_empty_lab, expected_k=expected_k
            )
            state["occ"] = occ
            target_lbl = f"{target_color}_{target_piece}"
            cells_to_save = {}
            for r in range(8):
                for c in range(8):
                    is_occ = manual_overrides.get((r, c), bool(occ[r, c]))
                    if is_occ:
                        cells_to_save[(r, c)] = target_lbl
            sq_list = ", ".join(f"{FILES[c]}{RANKS[r]}" for (r, c) in sorted(cells_to_save.keys()))
            k_txt = f"Top-{expected_k}" if expected_k > 0 else "AUTO"
            h1 = f"TARGET: {target_lbl.upper()} ({PIECE_SHORT[target_lbl]}) [{k_txt}] | Celle ({len(cells_to_save)}): [{sq_list or 'nessuna'}]"
            h2 = f"{lock_tag} | ArUco4/5:{rob_ok} | {ref_tag} | K={expected_k} (+ / -) | pad=+{pad_mm:.1f}mm"
            h3 = "SPAZIO=Scatta & SALVA | a=Modalita AI | INVIO=Salva con click | f=Refresh | l=Riaggancia | r/n/b/q/k/p+c | u=Undo"
            vis = draw_preview(warped, cells_to_save, scores, h1, h2, h3, pad_px=args.pad)
        else:
            desc, fen_s = PRESETS[mode]
            grid_lbl = fen_to_grid(fen_s)
            cells_to_save = {(r, c): grid_lbl[r][c] for r in range(8) for c in range(8)}
            h1 = f"PRESET [{mode}]: {desc}"
            h2 = f"{lock_tag} | ArUco4/5:{rob_ok} | Salva tutte le 64 celle (+{pad_mm:.1f}mm)"
            h3 = "SPAZIO=Scatta & SALVA 64 celle | a=Modalita AI | f=Refresh | l=Riaggancia | t=Pezzo Singolo | 1-5=Preset | u=Undo"
            vis = draw_preview(warped, cells_to_save, None, h1, h2, h3, pad_px=args.pad)

        cv2.imshow(win, vis)
        state["dirty"] = False

    try:
        while True:
            if state["dirty"] or need_rewarp:
                render_current_view()

            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue
            if key == 27:  # ESC quits the collector ('q' is reserved for Queen!)
                break
            if key in (ord("f"), ord("F")):
                nf = cam.grab(flush=True)
                if nf is not None:
                    frame = nf
                    manual_overrides.clear()
                    need_rewarp = True
                continue
            if key in (ord("l"), ord("L")):
                print("[LOCK] Riaggancio angoli scacchiera su frame fresco...")
                locked_corners = None
                nf = cam.grab(flush=True)
                if nf is not None:
                    frame = nf
                manual_overrides.clear()
                need_rewarp = True
                continue
            if key in (ord("0"),):
                print("[REF] Scatto riferimento scacchiera VUOTA + riaggancio angoli...")
                locked_corners = None
                nf = cam.grab(flush=True)
                if nf is not None:
                    frame = nf
                    w_ref, wp_ref, b_ref, m_ref = detect_and_warp(frame, pad_px=args.pad, locked_corners=None)
                    if w_ref is not None and b_ref is not None:
                        warped, warped_padded, binfo, mmap = w_ref, wp_ref, b_ref, m_ref
                        locked_corners = b_ref["corners"].copy()
                        ref_empty_lab = cv2.cvtColor(w_ref, cv2.COLOR_BGR2LAB).astype(np.float32)
                        manual_overrides.clear()
                        need_rewarp = False
                        state["dirty"] = True
                        print("[REF] Scacchiera vuota + angoli salvati! (velocita e precisione massime)")
                continue
            if key in (ord("+"), ord("=")):
                expected_k = min(16, expected_k + 1)
                manual_overrides.clear()
                state["dirty"] = True
                print(f"[COUNT] Pezzi attesi K = {expected_k} (0 = soglia auto)")
                continue
            if key in (ord("-"), ord("_")):
                expected_k = max(0, expected_k - 1)
                manual_overrides.clear()
                state["dirty"] = True
                print(f"[COUNT] Pezzi attesi K = {expected_k} (0 = soglia auto)")
                continue
            if key in (ord("u"), ord("U")):
                undone = undo_last_capture(DATASET_DIR, LABELS_CSV)
                if undone:
                    print(f"[UNDO] Eliminato ultimo scatto: {undone}")
                    print_dataset_stats(LABELS_CSV)
                else:
                    print("[UNDO] Nessuno scatto da annullare.")
                continue
            if key in (ord("a"), ord("A")):
                mode = "ai"
                need_ai_predict = True
                state["dirty"] = True
                print("[MODE] AI-Assisted Labeling attivo! SPAZIO = scatta & predici | click = correggi | INVIO = salva")
                continue
            if key in (ord("t"), ord("T")):
                mode = "target"
                manual_overrides.clear()
                state["dirty"] = True
                print(f"[MODE] Pezzo singolo -> {target_color}_{target_piece}")
                continue
            if ord("1") <= key <= ord("5"):
                mode = PRESET_KEYS[key - ord("1")]
                manual_overrides.clear()
                state["dirty"] = True
                print(f"[MODE] Preset scacchiera piena -> {mode}")
                continue
            if key in (ord("e"), ord("E")) and mode == "ai" and ai_selected is not None:
                ai_grid[ai_selected] = "empty"
                ai_confs[ai_selected] = 1.0
                state["dirty"] = True
                continue
            if key in KEY_TO_PIECE:
                if mode == "ai" and ai_selected is not None:
                    ai_grid[ai_selected] = f"{target_color}_{KEY_TO_PIECE[key]}"
                    ai_confs[ai_selected] = 1.0
                    state["dirty"] = True
                else:
                    mode = "target"
                    target_piece = KEY_TO_PIECE[key]
                    expected_k = PIECE_DEFAULT_COUNT[target_piece]
                    manual_overrides.clear()
                    state["dirty"] = True
                    print(f"[TARGET] -> {target_color}_{target_piece} (attesi K={expected_k} pezzi)")
                continue
            if key in (ord("c"), ord("C")):
                target_color = "white" if target_color == "black" else "black"
                if mode == "ai" and ai_selected is not None:
                    cur_l = ai_grid.get(ai_selected, "empty")
                    if cur_l != "empty" and "_" in cur_l:
                        _, ptype = cur_l.split("_", 1)
                        new_c = "black" if cur_l.startswith("white") else "white"
                        target_color = new_c
                        ai_grid[ai_selected] = f"{new_c}_{ptype}"
                        ai_confs[ai_selected] = 1.0
                else:
                    mode = "target"
                    print(f"[TARGET] -> {target_color}_{target_piece}")
                state["dirty"] = True
                continue
            if key in (ord("w"), ord("W")):
                target_color = "white"
                if mode == "ai" and ai_selected is not None:
                    cur_l = ai_grid.get(ai_selected, "empty")
                    if cur_l != "empty" and "_" in cur_l:
                        _, ptype = cur_l.split("_", 1)
                        ai_grid[ai_selected] = f"white_{ptype}"
                        ai_confs[ai_selected] = 1.0
                else:
                    mode = "target"
                    print(f"[TARGET] -> {target_color}_{target_piece}")
                state["dirty"] = True
                continue
            if key in (ord("x"), ord("X")):
                target_color = "black"
                if mode == "ai" and ai_selected is not None:
                    cur_l = ai_grid.get(ai_selected, "empty")
                    if cur_l != "empty" and "_" in cur_l:
                        _, ptype = cur_l.split("_", 1)
                        ai_grid[ai_selected] = f"black_{ptype}"
                        ai_confs[ai_selected] = 1.0
                else:
                    mode = "target"
                    print(f"[TARGET] -> {target_color}_{target_piece}")
                state["dirty"] = True
                continue

            # ENTER (or 's' in AI mode to save all 64): save reviewed/selected cells!
            if key in (13, 10) or (mode == "ai" and key in (ord("s"), ord("S"))):
                if warped is None or warped_padded is None or binfo is None or not cells_to_save:
                    print("[WARN] Nessuna cella selezionata da salvare!")
                    continue
                if mode == "ai":
                    save_all = (key in (ord("s"), ord("S")))
                    to_save = select_ai_cells_to_save(ai_grid, save_all_64=save_all)
                    tag = "ai_supervised_all64" if save_all else "ai_supervised"
                else:
                    to_save = cells_to_save
                    tag = f"target_{target_color}_{target_piece}" if mode == "target" else f"preset_{mode}"
                cap_id, n_saved = save_selected_cells(
                    warped, warped_padded, to_save, DATASET_DIR, LABELS_CSV, tag, binfo["method"], pad_px=args.pad
                )
                n_occ = sum(1 for v in to_save.values() if v != "empty")
                n_emp = n_saved - n_occ
                print(f"[SALVATO] {cap_id} ({n_saved} celle: {n_occ} pezzi + {n_emp} empty -> {tag})")
                print_dataset_stats(LABELS_CSV)
                manual_overrides.clear()
                state["dirty"] = True
                continue

            # SPACE: in AI mode -> grab fresh frame & run AI for 1-second review (confirm with ENTER);
            #        in target/preset mode -> grab fresh frame, show immediately & save!
            if key == ord(" "):
                t0 = time.perf_counter()
                nf = cam.grab(flush=True)
                t_cam = time.perf_counter()
                if nf is None:
                    print("[WARN] Frame perso dalla camera, riprova.")
                    continue
                frame = nf
                manual_overrides.clear()
                need_rewarp = True
                if mode == "ai":
                    need_ai_predict = True
                render_current_view()
                cv2.waitKey(1)  # Immediately flush the fresh capture to the OpenCV window before disk I/O

                if mode == "ai":
                    print(f"[AI] Pronto per supervisione ({1000*(t_cam-t0):.0f}ms cam) -> controlla le celle ROSSE e premi INVIO per salvare!")
                    continue

                if warped is None or warped_padded is None or binfo is None or not cells_to_save:
                    print("[WARN] Scacchiera o celle non rilevate su questo scatto, riprova!")
                    continue

                tag = f"target_{target_color}_{target_piece}" if mode == "target" else f"preset_{mode}"
                cap_id, n_saved = save_selected_cells(
                    warped, warped_padded, cells_to_save, DATASET_DIR, LABELS_CSV, tag, binfo["method"], pad_px=args.pad
                )
                t_end = time.perf_counter()
                sqs = ", ".join(f"{FILES[c]}{RANKS[r]}" for (r, c) in sorted(cells_to_save.keys()))
                print(
                    f"[SALVATO] {cap_id} ({n_saved} celle -> {tag}: {sqs if n_saved <= 12 else '64 celle'}) "
                    f"[{1000*(t_cam-t0):.0f}ms cam + {1000*(t_end-t_cam):.0f}ms proc/save]"
                )
                print_dataset_stats(LABELS_CSV)
    finally:
        cv2.destroyAllWindows()
        cam.close()


if __name__ == "__main__":
    main()
