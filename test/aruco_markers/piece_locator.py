"""Parallax-free chess piece base center localization on an 800x800 warped board."""

from __future__ import annotations

import os
import cv2
import numpy as np

GRID_SIDE_MM = 254.0
IMG_SIDE_PX = 800
CELL_PX = IMG_SIDE_PX // 8  # 100 px per square
MM_PER_PX = GRID_SIDE_MM / IMG_SIDE_PX
MAX_OFFSET_MM = 9.0  # safety clamp so a glitch can never send the gripper outside the square

_RESNET3_CACHE: dict = {}
_RESNET13_CACHE: dict = {}

SHORT_PIECE_NAME = {
    "white_rook": "W-R",
    "white_knight": "W-N",
    "white_bishop": "W-B",
    "white_queen": "W-Q",
    "white_king": "W-K",
    "white_pawn": "W-P",
    "black_rook": "B-R",
    "black_knight": "B-N",
    "black_bishop": "B-B",
    "black_queen": "B-Q",
    "black_king": "B-K",
    "black_pawn": "B-P",
    "empty": ".",
}


def load_occupancy_model() -> tuple | None:
    """Lazy-load the 3-class ResNet-18 (empty / white / black) if available."""
    if "loaded" in _RESNET3_CACHE:
        return _RESNET3_CACHE["loaded"]
    try:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.abspath(
            os.path.join(base_dir, "..", "resnet18", "models", "best_resnet18.pth")
        )
        if not os.path.exists(model_path):
            _RESNET3_CACHE["loaded"] = None
            return None

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(model_path, map_location=device, weights_only=True)
        classes = ckpt["classes"]
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()

        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        _RESNET3_CACHE["loaded"] = (model, classes, tf, device)
        return _RESNET3_CACHE["loaded"]
    except Exception as exc:
        print(f"[WARN] Could not load 3-class ResNet-18 for occupancy: {exc}")
        _RESNET3_CACHE["loaded"] = None
        return None


def load_piece_classifier() -> tuple | None:
    """Lazy-load the 13-class ResNet-18 piece classifier (best_resnet18_pieces.pth) if available."""
    if "loaded" in _RESNET13_CACHE:
        return _RESNET13_CACHE["loaded"]
    try:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.abspath(
            os.path.join(base_dir, "..", "resnet18", "models", "best_resnet18_pieces.pth")
        )
        if not os.path.exists(model_path):
            _RESNET13_CACHE["loaded"] = None
            return None

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(model_path, map_location=device, weights_only=True)
        classes = ckpt["classes"]
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()

        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        _RESNET13_CACHE["loaded"] = (model, classes, tf, device)
        return _RESNET13_CACHE["loaded"]
    except Exception as exc:
        print(f"[WARN] Could not load 13-class ResNet-18 piece classifier: {exc}")
        _RESNET13_CACHE["loaded"] = None
        return None


def classify_pieces_grid(warped_bgr: np.ndarray) -> list[list[tuple[str, float]]] | None:
    """Return 8x8 grid of (piece_label, confidence) using 13-class ResNet-18."""
    bundle = load_piece_classifier()
    if bundle is None:
        return None
    import torch
    from PIL import Image

    model, classes, tf, device = bundle
    batch = []
    for r in range(8):
        for c in range(8):
            cell = warped_bgr[r * CELL_PX : (r + 1) * CELL_PX, c * CELL_PX : (c + 1) * CELL_PX]
            rgb = cv2.cvtColor(cell, cv2.COLOR_BGR2RGB)
            batch.append(tf(Image.fromarray(rgb)))
    with torch.no_grad():
        logits = model(torch.stack(batch).to(device, non_blocking=True))
        probs = torch.softmax(logits, dim=1)
        confs, idxs = probs.max(dim=1)
        confs_l = confs.cpu().tolist()
        idxs_l = idxs.cpu().tolist()
    return [
        [(classes[idxs_l[r * 8 + c]], float(confs_l[r * 8 + c])) for c in range(8)]
        for r in range(8)
    ]


def classify_occupancy_grid(warped_bgr: np.ndarray) -> list[list[str]] | None:
    """Return 8x8 grid of 'empty' / 'white' / 'black' (row 0 = rank 8, col 0 = file a)."""
    bundle = load_occupancy_model()
    if bundle is None:
        return None
    import torch
    from PIL import Image

    model, classes, tf, device = bundle
    batch = []
    for r in range(8):
        for c in range(8):
            cell = warped_bgr[r * CELL_PX : (r + 1) * CELL_PX, c * CELL_PX : (c + 1) * CELL_PX]
            rgb = cv2.cvtColor(cell, cv2.COLOR_BGR2RGB)
            batch.append(tf(Image.fromarray(rgb)))
    with torch.no_grad():
        preds = model(torch.stack(batch).to(device, non_blocking=True)).argmax(dim=1).cpu().tolist()
    return [[classes[preds[r * 8 + c]] for c in range(8)] for r in range(8)]


def _build_local_background_lab(
    lab: np.ndarray, occ_grid: list[list[str]] | None
) -> np.ndarray:
    """Estimate per-square background Lab color compensated for lighting/vignetting."""
    samples: dict[int, list[tuple[int, int, np.ndarray]]] = {0: [], 1: []}

    if occ_grid is not None:
        for r in range(8):
            for c in range(8):
                if occ_grid[r][c] == "empty":
                    patch = lab[
                        r * CELL_PX + 15 : (r + 1) * CELL_PX - 15,
                        c * CELL_PX + 15 : (c + 1) * CELL_PX - 15,
                    ].reshape(-1, 3)
                    samples[(r + c) % 2].append((r, c, np.median(patch, axis=0)))

    # Fallback if board is crowded or no ResNet model: sample outer border rings
    for par in (0, 1):
        if len(samples[par]) < 2:
            for r in range(8):
                for c in range(8):
                    if (r + c) % 2 != par:
                        continue
                    patch = lab[r * CELL_PX : (r + 1) * CELL_PX, c * CELL_PX : (c + 1) * CELL_PX]
                    border = np.concatenate([
                        patch[:8, :, :].reshape(-1, 3),
                        patch[-8:, :, :].reshape(-1, 3),
                        patch[:, :8, :].reshape(-1, 3),
                        patch[:, -8:, :].reshape(-1, 3),
                    ], axis=0)
                    samples[par].append((r, c, np.median(border, axis=0)))

    bg_map = np.zeros_like(lab)
    for r in range(8):
        for c in range(8):
            par = (r + c) % 2
            cands = sorted(samples[par], key=lambda t: (t[0] - r) ** 2 + (t[1] - c) ** 2)[:4]
            ws = [1.0 / (0.5 + (t[0] - r) ** 2 + (t[1] - c) ** 2) for t in cands]
            bg_col = sum(w * t[2] for w, t in zip(ws, cands)) / sum(ws)
            bg_map[r * CELL_PX : (r + 1) * CELL_PX, c * CELL_PX : (c + 1) * CELL_PX] = bg_col
    return bg_map


def locate_piece_in_square(
    warped_bgr: np.ndarray,
    row_img: int,
    col_img: int,
    cam_nadir_uv: tuple[float, float] = (400.0, 400.0),
    occ_grid: list[list[str]] | None = None,
    piece_color: str | None = None,
    lab_cache: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict | None:
    """
    Find the parallax-free base center of the piece in square (row_img, col_img),
    where row_img=0 is rank 8 and col_img=0 is file a.
    Returns dict with dx_mm, dy_mm (Board Frame: +X right, +Y up toward rank 8),
    base_uv, raw_uv, radius_px, color.
    """
    H, W = warped_bgr.shape[:2]
    if lab_cache is not None:
        lab, bg_map = lab_cache
    else:
        lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_map = _build_local_background_lab(lab, occ_grid)

    if piece_color is None and occ_grid is not None:
        occ = occ_grid[row_img][col_img]
        if occ in ("white", "black"):
            piece_color = occ

    diff = lab - bg_map
    dist_map = np.sqrt(
        (0.85 * diff[:, :, 0]) ** 2
        + (1.5 * diff[:, :, 1]) ** 2
        + (1.5 * diff[:, :, 2]) ** 2
    )

    sq_cx = (col_img + 0.5) * CELL_PX
    sq_cy = (row_img + 0.5) * CELL_PX

    # Search window slightly wider than 1 cell (keeps tall heads), but clip base edge to square
    pad = 22
    x1 = max(0, col_img * CELL_PX - pad)
    y1 = max(0, row_img * CELL_PX - pad)
    x2 = min(W, (col_img + 1) * CELL_PX + pad)
    y2 = min(H, (row_img + 1) * CELL_PX + pad)

    crop_d = dist_map[y1:y2, x1:x2]
    crop_lab = lab[y1:y2, x1:x2]

    # Adaptive Otsu threshold above background
    d_u8 = np.clip(crop_d * 2.5, 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(d_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(18.0, otsu_t / 2.5)
    mask_bool = crop_d > thr

    # Color polarity filter: prevents merging an adjacent white piece with a black piece!
    if piece_color == "black":
        # Dark chocolate pieces always have low L (< 105 in OpenCV Lab 0..255)
        mask_bool &= crop_lab[:, :, 0] < 108.0
    elif piece_color == "white":
        # Light tan pieces have medium-high L (> 95) and warm yellowish b* (> 130)
        mask_bool &= (crop_lab[:, :, 0] > 92.0) & (crop_lab[:, :, 2] > 128.0)

    # Also mask out pixels belonging to neighboring OCCUPIED squares beyond a 6px overlap margin
    # ONLY on the camera-facing side (so a neighbor leaning into our square doesn't shift our base!)
    if occ_grid is not None:
        margin = 6
        c_x1 = col_img * CELL_PX - margin
        c_x2 = (col_img + 1) * CELL_PX + margin
        c_y1 = row_img * CELL_PX - margin
        c_y2 = (row_img + 1) * CELL_PX + margin
        yy, xx = np.mgrid[y1:y2, x1:x2]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row_img + dr, col_img + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and occ_grid[nr][nc] != "empty":
                if dr == -1:
                    mask_bool &= yy >= c_y1
                elif dr == 1:
                    mask_bool &= yy <= c_y2
                elif dc == -1:
                    mask_bool &= xx >= c_x1
                elif dc == 1:
                    mask_bool &= xx <= c_x2

    mask = mask_bool.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_lbl, lbls, stats, cents = cv2.connectedComponentsWithStats(mask)
    best_lbl = -1
    best_score = 1e9
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 450:
            continue
        gx = x1 + float(cents[lbl][0])
        gy = y1 + float(cents[lbl][1])
        d_center = float(np.hypot(gx - sq_cx, gy - sq_cy))
        if d_center < 52.0 and d_center < best_score:
            best_score = d_center
            best_lbl = lbl

    if best_lbl < 0:
        return None

    ys, xs = np.where(lbls == best_lbl)
    pts = np.stack([x1 + xs, y1 + ys], axis=1).astype(np.float64)
    raw_c = pts.mean(axis=0)

    # Height-independent circular base estimation:
    # Perpendicular to camera nadir ray -> zero parallax -> gives exact lateral center + base radius!
    # Along camera nadir ray -> inner (camera-facing) edge is Z=0 base -> inner_edge + radius!
    cam_uv = np.array(cam_nadir_uv, dtype=np.float64)
    v = np.array([sq_cx, sq_cy], dtype=np.float64) - cam_uv
    norm_v = float(np.linalg.norm(v))
    if norm_v < 15.0:
        base_c = raw_c
        r_est = float(np.sqrt(len(pts) / np.pi))
    else:
        u_rad = v / norm_v
        u_perp = np.array([-u_rad[1], u_rad[0]])
        proj_rad = pts @ u_rad
        proj_perp = pts @ u_perp

        p_perp_min, p_perp_max = np.percentile(proj_perp, [3, 97])
        c_perp = 0.5 * (p_perp_min + p_perp_max)
        r_est = 0.5 * (p_perp_max - p_perp_min)
        # Clamp base radius to realistic wooden chess piece range (9..16 mm = 28..50 px)
        r_est = float(np.clip(r_est, 24.0, 48.0))

        p_rad_min = float(np.percentile(proj_rad, 3))
        c_rad = min(p_rad_min + r_est, float(raw_c @ u_rad))
        base_c = c_rad * u_rad + c_perp * u_perp

    dx_mm = float(np.clip((base_c[0] - sq_cx) * MM_PER_PX, -MAX_OFFSET_MM, MAX_OFFSET_MM))
    dy_mm = float(np.clip(-(base_c[1] - sq_cy) * MM_PER_PX, -MAX_OFFSET_MM, MAX_OFFSET_MM))

    return {
        "dx_mm": dx_mm,
        "dy_mm": dy_mm,
        "base_uv": (float(base_c[0]), float(base_c[1])),
        "raw_uv": (float(raw_c[0]), float(raw_c[1])),
        "radius_px": float(r_est),
        "color": piece_color or "unknown",
    }


def locate_single_piece_fullboard(
    warped_bgr: np.ndarray,
    cam_nadir_uv: tuple[float, float] = (400.0, 400.0),
    rook_radius_mm: float = 9.85,
) -> dict | None:
    """Locate a single calibration piece anywhere on the 800x800 warped board WITHOUT ResNet-18
    and WITHOUT clipping at square boundaries (works even if the piece straddles a square border!).

    Returns dict with:
      - pt_b_mm: (Xb, Yb) continuous Board Frame coordinates in mm (no +-9mm clamp!)
      - sq_name: nearest chess square ('a1'..'h8')
      - dx_mm, dy_mm: offset from nearest square center in mm
      - color: 'black' or 'white'
      - base_uv, raw_uv, radius_px
    """
    H_img, W_img = warped_bgr.shape[:2]
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. Compute per-square median Lab color; since 63 of 64 squares are empty,
    #    the global median per parity (light/dark) is 100% immune to the single piece!
    sq_med = np.zeros((8, 8, 3), dtype=np.float32)
    par_vals: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for r in range(8):
        for c in range(8):
            patch = lab[
                r * CELL_PX + 14 : (r + 1) * CELL_PX - 14,
                c * CELL_PX + 14 : (c + 1) * CELL_PX - 14,
            ].reshape(-1, 3)
            m = np.median(patch, axis=0)
            sq_med[r, c] = m
            par_vals[(r + c) % 2].append(m)

    global_par = {par: np.median(np.array(vals), axis=0) for par, vals in par_vals.items()}
    # Identify clean empty squares (within Lab distance < 18 of their parity median) for local lighting fit
    clean_samples: dict[int, list[tuple[int, int, np.ndarray]]] = {0: [], 1: []}
    for r in range(8):
        for c in range(8):
            par = (r + c) % 2
            if float(np.linalg.norm(sq_med[r, c] - global_par[par])) < 20.0:
                clean_samples[par].append((r, c, sq_med[r, c]))

    bg_map = np.zeros_like(lab)
    for r in range(8):
        for c in range(8):
            par = (r + c) % 2
            pool = clean_samples[par]
            if len(pool) >= 2:
                cands = sorted(pool, key=lambda t: (t[0] - r) ** 2 + (t[1] - c) ** 2)[:6]
                ws = [1.0 / (0.5 + (t[0] - r) ** 2 + (t[1] - c) ** 2) for t in cands]
                bg_col = sum(w * t[2] for w, t in zip(ws, cands)) / sum(ws)
            else:
                bg_col = global_par[par]
            bg_map[r * CELL_PX : (r + 1) * CELL_PX, c * CELL_PX : (c + 1) * CELL_PX] = bg_col

    # 2. Full-board Lab color distance map (no cell-border clipping!)
    diff = lab - bg_map
    dist_map = np.sqrt(
        (0.95 * diff[:, :, 0]) ** 2
        + (1.40 * diff[:, :, 1]) ** 2
        + (1.40 * diff[:, :, 2]) ** 2
    )

    # Suppress thin 6px outer rim and tiny grid-line seams (1px wide -> removed by opening)
    dist_map[:6, :] = 0.0
    dist_map[-6:, :] = 0.0
    dist_map[:, :6] = 0.0
    dist_map[:, -6:] = 0.0

    p995 = float(np.percentile(dist_map, 99.5))
    if p995 < 18.0:
        return None

    thr = max(22.0, 0.48 * p995)
    mask = (dist_map > thr).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    # 3. Pick the strongest single piece blob across the whole board
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask)
    best_lbl = -1
    best_score = 0.0
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 600 or area > 14000:
            continue
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) / max(min(bw, bh), 1) > 2.8:
            continue  # reject long thin edge artifacts
        mean_d = float(dist_map[lbls == lbl].mean())
        score = area * mean_d
        if score > best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl < 0:
        return None

    ys, xs = np.where(lbls == best_lbl)
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    raw_c = pts.mean(axis=0)

    # Classify piece color adaptively using the filled convex hull of the piece
    # (so even a white piece on a white square includes its bright cream crown, not just its shaded flank!).
    hull_mask = np.zeros((H_img, W_img), dtype=np.uint8)
    hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
    cv2.drawContours(hull_mask, [hull], -1, 255, -1)
    piece_L_vals = lab[hull_mask > 0, 0]
    piece_L_p25 = float(np.percentile(piece_L_vals, 25))
    piece_L_med = float(np.median(piece_L_vals))
    piece_L_score = 0.5 * (piece_L_p25 + piece_L_med)

    L_dark = min(float(global_par[0][0]), float(global_par[1][0]))
    L_light = max(float(global_par[0][0]), float(global_par[1][0]))
    # Wooden/dark black pieces are darker than dark squares (score ~37..79);
    # Wooden/cream white pieces are brighter (score ~105..180).
    thr_L = float(np.clip(L_dark - 0.12 * (L_light - L_dark), 82.0, 108.0))
    piece_color = "black" if piece_L_score < thr_L else "white"

    # 4. Parallax-free base center using known Rook base radius (~9.85 mm = 31.0 px)
    r_nom_px = rook_radius_mm / MM_PER_PX
    cam_uv = np.array(cam_nadir_uv, dtype=np.float64)
    v = raw_c - cam_uv
    norm_v = float(np.linalg.norm(v))
    if norm_v < 15.0:
        base_c = raw_c
        r_est = r_nom_px
    else:
        u_rad = v / norm_v
        u_perp = np.array([-u_rad[1], u_rad[0]])
        proj_rad = pts @ u_rad
        proj_perp = pts @ u_perp

        p_perp_min, p_perp_max = np.percentile(proj_perp, [4, 96])
        c_perp = 0.5 * (p_perp_min + p_perp_max)
        r_meas = 0.5 * (p_perp_max - p_perp_min)
        # Keep radius tightly bounded around real Rook base so shadows/glare cannot shift base_c!
        r_est = float(np.clip(r_meas, r_nom_px * 0.82, r_nom_px * 1.12))

        p_rad_min = float(np.percentile(proj_rad, 4))
        c_rad = min(p_rad_min + r_est, float(raw_c @ u_rad))
        base_c = c_rad * u_rad + c_perp * u_perp

    # Convert continuous pixel base_c directly to Board Frame (mm)
    xb_mm = (float(base_c[0]) - W_img * 0.5) * MM_PER_PX
    yb_mm = -(float(base_c[1]) - H_img * 0.5) * MM_PER_PX

    col_idx = int(np.clip(base_c[0] // CELL_PX, 0, 7))
    row_img = int(np.clip(base_c[1] // CELL_PX, 0, 7))
    files = "abcdefgh"
    ranks = "87654321"
    sq_name = f"{files[col_idx]}{ranks[row_img]}"
    sq_cx_mm = (col_idx - 3.5) * (GRID_SIDE_MM / 8.0)
    sq_cy_mm = ((7 - row_img) - 3.5) * (GRID_SIDE_MM / 8.0)

    return {
        "pt_b_mm": np.array([xb_mm, yb_mm], dtype=np.float64),
        "sq_name": sq_name,
        "dx_mm": xb_mm - sq_cx_mm,
        "dy_mm": yb_mm - sq_cy_mm,
        "color": piece_color,
        "piece_L_score": float(piece_L_score),
        "thr_L": float(thr_L),
        "base_uv": (float(base_c[0]), float(base_c[1])),
        "raw_uv": (float(raw_c[0]), float(raw_c[1])),
        "radius_px": float(r_est),
    }


def locate_all_pieces(
    warped_bgr: np.ndarray,
    cam_nadir_uv: tuple[float, float] = (400.0, 400.0),
) -> tuple[dict[str, dict], np.ndarray]:
    """Locate & classify every occupied square on the 800x800 warped board and render an annotated debug image."""
    occ_grid = classify_occupancy_grid(warped_bgr)
    piece_grid = classify_pieces_grid(warped_bgr)
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_map = _build_local_background_lab(lab, occ_grid)
    lab_cache = (lab, bg_map)

    files = "abcdefgh"
    ranks = "87654321"
    results: dict[str, dict] = {}
    vis = warped_bgr.copy()

    # Draw subtle 8x8 grid lines
    for k in range(1, 8):
        cv2.line(vis, (k * CELL_PX, 0), (k * CELL_PX, IMG_SIDE_PX), (85, 85, 85), 1)
        cv2.line(vis, (0, k * CELL_PX), (IMG_SIDE_PX, k * CELL_PX), (85, 85, 85), 1)

    # Draw camera nadir marker
    cv2.drawMarker(
        vis,
        (int(round(cam_nadir_uv[0])), int(round(cam_nadir_uv[1]))),
        (255, 220, 0),
        cv2.MARKER_CROSS,
        16,
        2,
    )

    for r in range(8):
        for c in range(8):
            occ_label = occ_grid[r][c] if occ_grid is not None else None
            p_label, p_conf = piece_grid[r][c] if piece_grid is not None else (None, 0.0)

            # Determine occupancy (prefer 3-class occupancy model if loaded, otherwise 13-class model)
            if occ_label is not None:
                is_empty = (occ_label == "empty")
            elif p_label is not None:
                is_empty = (p_label == "empty")
            else:
                is_empty = False

            if is_empty:
                continue

            info = locate_piece_in_square(
                warped_bgr,
                r,
                c,
                cam_nadir_uv=cam_nadir_uv,
                occ_grid=occ_grid,
                lab_cache=lab_cache,
            )

            sq_cx, sq_cy = int((c + 0.5) * CELL_PX), int((r + 0.5) * CELL_PX)
            if info is None:
                # Piece classified by ResNet-18 even if blob mask was weak -> fall back to square center
                color_est = occ_label if occ_label in ("white", "black") else (
                    "white" if (p_label or "").startswith("white_") else "black"
                )
                info = {
                    "dx_mm": 0.0,
                    "dy_mm": 0.0,
                    "base_uv": (float(sq_cx), float(sq_cy)),
                    "raw_uv": (float(sq_cx), float(sq_cy)),
                    "radius_px": 28.0,
                    "color": color_est,
                }

            p_short = SHORT_PIECE_NAME.get(p_label, "?") if p_label else (
                "W?" if info["color"] == "white" else "B?"
            )
            info["piece_label"] = p_label or info["color"]
            info["piece_short"] = p_short
            info["piece_conf"] = float(p_conf)

            sq_name = f"{files[c]}{ranks[r]}"
            results[sq_name] = info

            x1, y1 = c * CELL_PX, r * CELL_PX
            x2, y2 = x1 + CELL_PX, y1 + CELL_PX
            bx, by = int(round(info["base_uv"][0])), int(round(info["base_uv"][1]))
            rx, ry = int(round(info["raw_uv"][0])), int(round(info["raw_uv"][1]))
            rad = int(round(info["radius_px"]))

            is_white = (p_label or "").startswith("white_") or (p_label is None and info["color"] == "white")
            box_col = (80, 235, 90) if is_white else (0, 200, 255)
            cv2.rectangle(vis, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), box_col, 2)

            # Blue dot = square center | Yellow dot = raw centroid | Green circle+cross = true base center
            cv2.circle(vis, (sq_cx, sq_cy), 4, (255, 110, 0), -1)
            cv2.circle(vis, (rx, ry), 3, (0, 220, 255), -1)
            cv2.circle(vis, (bx, by), rad, (0, 255, 0), 2)
            cv2.drawMarker(vis, (bx, by), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)

            # Top badge: piece type + confidence (e.g. "W-N 97%")
            top_txt = f"{p_short} {p_conf * 100:.0f}%" if p_label else p_short
            cv2.rectangle(vis, (x1 + 2, y1 + 2), (x2 - 2, y1 + 21), (18, 22, 28), -1)
            cv2.putText(
                vis,
                top_txt,
                (x1 + 5, y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                box_col,
                1,
                cv2.LINE_AA,
            )

            # Bottom badge: square + base center offset in mm
            bot_txt = f"{sq_name} {info['dx_mm']:+.1f},{info['dy_mm']:+.1f}"
            cv2.rectangle(vis, (x1 + 2, y2 - 17), (x2 - 2, y2 - 2), (18, 22, 28), -1)
            cv2.putText(
                vis,
                bot_txt,
                (x1 + 4, y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (140, 255, 150),
                1,
                cv2.LINE_AA,
            )

    return results, vis
