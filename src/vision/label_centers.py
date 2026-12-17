"""Ultra-fast 1-click Exact-Radius Circle Annotator for Z=0 chess piece base centers.

Displays existing 136x136 piece crops from `datasets/v2_esp32s3/` zoomed 4x (544x544) with a
live green circle matching that piece's EXACT physical base diameter locked to the mouse cursor.
Simply align the circle with the wooden base rim and LEFT-CLICK to save and advance (~1 sec/piece!).

Resumes automatically from `datasets/v2_esp32s3/centers.csv` — press ESC/q anytime to pause.

Usage (from ChessBotOs root):
    python -m src.vision.label_centers
    python -m src.vision.label_centers --target 300
    python -m src.vision.label_centers --piece rook
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.vision.piece_classifier import CELL_PX, DEFAULT_CROP_PAD_PX, IMG_SIDE_PX, PIECE_SHORT
from src.vision.piece_locator import DEFAULT_BASE_RADIUS_MM, MM_PER_PX, PIECE_BASE_RADIUS_MM

DATASET_DIR = os.path.join(_ROOT_DIR, "datasets", "v2_esp32s3")
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")
CENTERS_CSV = os.path.join(DATASET_DIR, "centers.csv")

ZOOM = 4
CROP_SIDE = CELL_PX + 2 * DEFAULT_CROP_PAD_PX  # 136 px
VIEW_SIDE = CROP_SIDE * ZOOM                   # 544 px
HUD_H = 84

CENTER_FIELDS = ["capture_id", "square", "rel_path", "label", "cx_px", "cy_px", "nadir_vx", "nadir_vy"]


def square_to_nadir_vec(sq: str, cam_nadir_uv: tuple[float, float] = (400.0, 400.0)) -> tuple[float, float]:
    """Compute normalized parallax lean vector `(sq_center - cam_nadir) / 400.0` in warped image coords.

    Points AWAY from the camera nadir (direction in which tall piece crowns lean due to perspective).
    """
    sq = sq.strip().lower()
    col = ord(sq[0]) - ord("a")
    row_img = 7 - (int(sq[1]) - 1)
    sq_cx = (col + 0.5) * CELL_PX
    sq_cy = (row_img + 0.5) * CELL_PX
    vx = (sq_cx - cam_nadir_uv[0]) / (IMG_SIDE_PX * 0.5)
    vy = (sq_cy - cam_nadir_uv[1]) / (IMG_SIDE_PX * 0.5)
    return float(vx), float(vy)


def piece_radius_crop_px(label: str) -> float:
    ptype = label.split("_", 1)[-1].lower()
    r_mm = PIECE_BASE_RADIUS_MM.get(ptype, DEFAULT_BASE_RADIUS_MM)
    return r_mm / MM_PER_PX


def load_centers(csv_path: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not os.path.exists(csv_path):
        return out
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = row.get("rel_path", "").strip()
            if rel:
                out[rel] = row
    return out


def save_centers(csv_path: str, records: dict[str, dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CENTER_FIELDS)
        w.writeheader()
        for rel in sorted(records.keys()):
            w.writerow(records[rel])
    os.replace(tmp, csv_path)


def build_balanced_queue(
    labels_csv: str,
    dataset_dir: str,
    already_labeled: set[str],
    piece_filter: str = "",
    seed: int = 42,
) -> list[dict[str, str]]:
    """Build a round-robin class-balanced queue so every 12 clicks cover all 12 piece types evenly."""
    if not os.path.exists(labels_csv):
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")

    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(labels_csv, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lbl = row["label"].strip()
            rel = row["rel_path"].strip()
            if lbl == "empty" or rel in already_labeled:
                continue
            if piece_filter and piece_filter.lower() not in lbl.lower():
                continue
            full_p = os.path.join(dataset_dir, rel)
            if os.path.exists(full_p):
                by_class[lbl].append(row)

    rng = random.Random(seed)
    for items in by_class.values():
        rng.shuffle(items)

    # Interleave classes round-robin (prioritizing least-labeled classes first!)
    queue: list[dict[str, str]] = []
    class_names = sorted(by_class.keys())
    max_len = max((len(v) for v in by_class.values()), default=0)
    for i in range(max_len):
        for cname in class_names:
            if i < len(by_class[cname]):
                queue.append(by_class[cname][i])
    return queue


def enhance_crop_for_viewing(
    crop_bgr: np.ndarray,
    view_mode: int = 0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Apply display-only contrast/edge enhancement so the wooden Z=0 base rim is crystal-clear to the eye.

    Does NOT modify the saved dataset PNGs; only improves visual visibility while annotating.
      view_mode 0: CLAHE contrast boost + Unsharp Mask (default)
      view_mode 1: Strong CLAHE + subtle edge highlight along the piece rim
      view_mode 2: Raw untouched image
    """
    img = crop_bgr.copy()
    if abs(gamma - 1.0) > 1e-2:
        inv_g = 1.0 / max(gamma, 0.2)
        lut = np.array([((i / 255.0) ** inv_g) * 255.0 for i in range(256)], dtype=np.uint8)
        img = cv2.LUT(img, lut)

    if view_mode == 2:
        return img

    # Boost local luminance contrast in Lab space (brings out dark-on-dark and white-on-white rims!)
    clip = 3.5 if view_mode == 0 else 6.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4))
    l_boost = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_boost, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # Unsharp mask to sharpen the circular wooden base edge
    blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
    out = cv2.addWeighted(out, 1.65, blur, -0.65, 0)

    if view_mode == 1:
        # Overlay subtle cyan gradient edges on top of high-contrast view
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        mag_u8 = np.clip(mag * 0.55, 0, 255).astype(np.uint8)
        edge_mask = mag_u8 > 55
        out[edge_mask] = (
            out[edge_mask].astype(np.float32) * 0.55
            + np.array([255.0, 220.0, 40.0], dtype=np.float32) * 0.45
        ).astype(np.uint8)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="1-Click Exact-Radius Circle Annotator for ChessBot DSNT Base Center")
    parser.add_argument("--dataset", default=DATASET_DIR, help="Dataset directory (default: datasets/v2_esp32s3)")
    parser.add_argument("--piece", default="", help="Optional filter (e.g. 'rook', 'white_queen', 'knight')")
    parser.add_argument("--target", type=int, default=300, help="Suggested session goal shown in HUD (default: 300)")
    args = parser.parse_args()

    labels_csv = os.path.join(args.dataset, "labels.csv")
    centers_csv = os.path.join(args.dataset, "centers.csv")

    records = load_centers(centers_csv)
    queue = build_balanced_queue(labels_csv, args.dataset, set(records.keys()), piece_filter=args.piece)

    if not queue:
        print("[INFO] All matching piece crops are already labeled in centers.csv!")
        return

    print("=== ChessBot 1-Click Base-Center Annotator (DSNT Ground Truth) ===")
    print(f"  Already labeled: {len(records)} | Remaining in queue: {len(queue)}")
    print("  Controls:")
    print("    LEFT-CLICK  : Align green circle with the piece's Z=0 wooden base & SAVE (auto-advances!)")
    print("    RIGHT-CLICK / s : Skip ambiguous/blurry crop")
    print("    v           : Cycle view contrast (0=CLAHE+Sharp [default] | 1=MaxContrast+Edges | 2=Raw)")
    print("    [ / ]       : Darker / Brighter gamma (great for dark-on-dark or bright-on-bright!)")
    print("    Mouse Wheel / +/- : Fine-tune visual guide circle radius (does not affect saved center)")
    print("    b / Backspace : Go back to previous image and re-label")
    print("    ESC / q     : Quit (progress is saved after every single click!)\n")

    win = "ChessBot Base-Center Annotator (LEFT-CLICK=save | v=contrast | [/]=gamma | b=back | ESC=quit)"
    cv2.namedWindow(win)

    state = {
        "mx": VIEW_SIDE // 2,
        "my": HUD_H + VIEW_SIDE // 2,
        "clicked": None,      # ("save", x, y) | ("skip", 0, 0)
        "rad_delta": 0.0,
        "view_mode": 0,       # 0=CLAHE+Sharp, 1=MaxContrast+Edges, 2=Raw
        "gamma": 1.0,
    }
    view_names = ["CLAHE+Sharp", "MaxContrast+Edges", "Raw"]

    def on_mouse(event, x, y, flags, param):
        state["mx"] = x
        state["my"] = y
        if event == cv2.EVENT_LBUTTONDOWN and y >= HUD_H:
            state["clicked"] = ("save", x, y - HUD_H)
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["clicked"] = ("skip", 0, 0)
        elif event == cv2.EVENT_MOUSEWHEEL:
            state["rad_delta"] += 1.0 if flags > 0 else -1.0
            state["rad_delta"] = float(np.clip(state["rad_delta"], -12.0, 12.0))

    cv2.setMouseCallback(win, on_mouse)

    idx = 0
    history: list[tuple[int, str]] = []  # (queue_idx, rel_path)

    try:
        while 0 <= idx < len(queue):
            row = queue[idx]
            rel = row["rel_path"].strip()
            lbl = row["label"].strip()
            sq = row["square"].strip()
            cap_id = row["capture_id"].strip()
            full_p = os.path.join(args.dataset, rel)

            crop = cv2.imread(full_p)
            if crop is None:
                idx += 1
                continue

            ch, cw = crop.shape[:2]
            vx, vy = square_to_nadir_vec(sq)
            nom_r_px = piece_radius_crop_px(lbl)
            state["rad_delta"] = 0.0
            state["clicked"] = None
            last_vm = -1
            last_gm = -1.0
            zoomed_base = np.zeros((VIEW_SIDE, VIEW_SIDE, 3), dtype=np.uint8)

            def rebuild_zoomed() -> np.ndarray:
                enh = enhance_crop_for_viewing(crop, view_mode=state["view_mode"], gamma=state["gamma"])
                zb = cv2.resize(enh, (VIEW_SIDE, VIEW_SIDE), interpolation=cv2.INTER_CUBIC)
                # Static reference overlays: square boundary (inner 100x100) + square center + parallax arrow
                pad_disp = int(round(DEFAULT_CROP_PAD_PX * ZOOM))
                cv2.rectangle(
                    zb,
                    (pad_disp, pad_disp),
                    (VIEW_SIDE - pad_disp, VIEW_SIDE - pad_disp),
                    (140, 140, 140),
                    1,
                )
                cv2.drawMarker(
                    zb,
                    (VIEW_SIDE // 2, VIEW_SIDE // 2),
                    (255, 160, 0),
                    cv2.MARKER_CROSS,
                    18,
                    1,
                )
                ar_x, ar_y = 48, 48
                cv2.circle(zb, (ar_x, ar_y), 30, (24, 28, 36), -1)
                cv2.circle(zb, (ar_x, ar_y), 30, (100, 130, 160), 1)
                end_x = int(round(ar_x + vx * 24.0))
                end_y = int(round(ar_y + vy * 24.0))
                cv2.arrowedLine(zb, (ar_x, ar_y), (end_x, end_y), (255, 220, 0), 2, cv2.LINE_AA, tipLength=0.35)
                cv2.putText(zb, "LEAN", (ar_x - 18, ar_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 220, 0), 1, cv2.LINE_AA)
                return zb

            # Inner live cursor render loop
            while True:
                if state["view_mode"] != last_vm or abs(state["gamma"] - last_gm) > 1e-3:
                    zoomed_base = rebuild_zoomed()
                    last_vm = state["view_mode"]
                    last_gm = state["gamma"]

                canvas = np.full((VIEW_SIDE + HUD_H, VIEW_SIDE, 3), (20, 24, 32), dtype=np.uint8)
                view = zoomed_base.copy()

                # Draw crisp thin exact-radius green base circle (with dark outer halo so edge stays 100% visible!)
                mx = int(np.clip(state["mx"], 0, VIEW_SIDE - 1))
                my = int(np.clip(state["my"] - HUD_H, 0, VIEW_SIDE - 1))
                r_disp = int(round((nom_r_px + state["rad_delta"]) * ZOOM))

                cv2.circle(view, (mx, my), r_disp + 1, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.circle(view, (mx, my), r_disp, (0, 255, 80), 1, cv2.LINE_AA)
                cv2.drawMarker(view, (mx, my), (0, 0, 0), cv2.MARKER_CROSS, 16, 3)
                cv2.drawMarker(view, (mx, my), (0, 255, 80), cv2.MARKER_CROSS, 14, 1)

                # Live offset readout from square center in mm
                cx_live = (mx / float(VIEW_SIDE)) * cw
                cy_live = (my / float(VIEW_SIDE)) * ch
                dx_mm = (cx_live - cw * 0.5) * MM_PER_PX
                dy_mm = -(cy_live - ch * 0.5) * MM_PER_PX

                canvas[HUD_H:, :] = view
                cnt_lbl = sum(1 for r in records.values() if r["label"] == lbl)
                h1 = f"Labeled: {len(records)}/{args.target} | {PIECE_SHORT.get(lbl, lbl)} ({lbl}: {cnt_lbl}) on {sq} [{cap_id}]"
                h2 = (
                    f"Offset: ({dx_mm:+.1f},{dy_mm:+.1f})mm | View: {view_names[state['view_mode']]} (v) "
                    f"| Gamma: {state['gamma']:.2f} ([ / ])"
                )
                h3 = "LEFT-CLICK=Save | RIGHT-CLICK/s=Skip | v=Contrast | [/]=Gamma | Wheel/+/-=Circle | b=Back | ESC=Quit"
                cv2.putText(canvas, h1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 245, 140), 1, cv2.LINE_AA)
                cv2.putText(canvas, h2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 232, 245), 1, cv2.LINE_AA)
                cv2.putText(canvas, h3, (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (165, 185, 210), 1, cv2.LINE_AA)

                cv2.imshow(win, canvas)
                k = cv2.waitKey(15) & 0xFF

                if state["clicked"] is not None:
                    action, cx_v, cy_v = state["clicked"]
                    state["clicked"] = None
                    if action == "save":
                        cx_px = (cx_v / float(VIEW_SIDE)) * cw
                        cy_px = (cy_v / float(VIEW_SIDE)) * ch
                        records[rel] = {
                            "capture_id": cap_id,
                            "square": sq,
                            "rel_path": rel,
                            "label": lbl,
                            "cx_px": f"{cx_px:.2f}",
                            "cy_px": f"{cy_px:.2f}",
                            "nadir_vx": f"{vx:.4f}",
                            "nadir_vy": f"{vy:.4f}",
                        }
                        save_centers(centers_csv, records)
                        history.append((idx, rel))
                        idx += 1
                        break
                    if action == "skip":
                        history.append((idx, ""))
                        idx += 1
                        break

                if k in (27, ord("q"), ord("Q")):
                    idx = len(queue)
                    break
                if k in (ord("s"), ord("S")):
                    history.append((idx, ""))
                    idx += 1
                    break
                if k in (ord("b"), ord("B"), 8) and history:
                    prev_idx, prev_rel = history.pop()
                    if prev_rel and prev_rel in records:
                        del records[prev_rel]
                        save_centers(centers_csv, records)
                    idx = prev_idx
                    break
                if k in (ord("+"), ord("=")):
                    state["rad_delta"] = min(12.0, state["rad_delta"] + 1.0)
                elif k in (ord("-"), ord("_")):
                    state["rad_delta"] = max(-12.0, state["rad_delta"] - 1.0)
                elif k in (ord("v"), ord("V")):
                    state["view_mode"] = (state["view_mode"] + 1) % 3
                elif k == ord("["):
                    state["gamma"] = max(0.40, round(state["gamma"] - 0.15, 2))
                elif k == ord("]"):
                    state["gamma"] = min(2.50, round(state["gamma"] + 0.15, 2))
    finally:
        cv2.destroyAllWindows()

    cnt = Counter(r["label"] for r in records.values())
    print(f"\n[SAVED] Total labeled centers in {centers_csv}: {len(records)}")
    print("  " + " | ".join(f"{PIECE_SHORT.get(k, k)}:{v}" for k, v in sorted(cnt.items())))


if __name__ == "__main__":
    main()
