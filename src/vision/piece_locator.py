"""Physics-based 3D base center localization for ChessBot.

Fixes the shaded-rim & percentile bias of simple Lab thresholding by combining:
  1. 2-stage local hysteresis segmentation (core lock + low-threshold rim recovery)
  2. Per-piece physical base radius priors (from ChessBot.blend / real wooden set)
  3. Zero-parallax lateral centering + 1D radial half-maximum edge refinement on the
     camera-facing Z=0 base rim (central strip perpendicular to camera nadir ray).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.vision.center_net import get_default_center_predictor
from src.vision.piece_classifier import (
    CELL_PX,
    DEFAULT_CROP_PAD_PX,
    IMG_SIDE_PX,
    PIECE_SHORT,
    classify_pieces_grid,
    extract_cell_crop,
)

GRID_SIDE_MM = 254.0
MM_PER_PX = GRID_SIDE_MM / float(IMG_SIDE_PX)  # 0.3175 mm/px
MAX_OFFSET_MM = 11.5

# Physical base radii (mm) measured on ChessBot wooden chess set / ChessBot.blend
PIECE_BASE_RADIUS_MM = {
    "pawn": 8.6,
    "rook": 9.85,
    "knight": 10.4,
    "bishop": 10.4,
    "queen": 11.4,
    "king": 12.2,
}
DEFAULT_BASE_RADIUS_MM = 9.85


def _nominal_radius_px(piece_label: str | None, fallback_mm: float = DEFAULT_BASE_RADIUS_MM) -> float:
    if piece_label:
        parts = piece_label.split("_", 1)
        ptype = parts[-1].lower()
        if ptype in PIECE_BASE_RADIUS_MM:
            return PIECE_BASE_RADIUS_MM[ptype] / MM_PER_PX
    return fallback_mm / MM_PER_PX


def _build_local_background_lab(
    lab: np.ndarray,
    empty_mask_8x8: np.ndarray,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Estimate a spatially varying empty-square Lab background map to handle uneven lighting.

    For each square (r, c), we blend the median Lab color of up to 6 nearest empty squares of the
    SAME checkerboard parity `(r + c) % 2` using inverse-distance weighting (IDW).
    This removes lamp gradients across the board before foreground segmentation.
    """
    sq_med = np.zeros((8, 8, 3), dtype=np.float32)
    par_samples: dict[int, list[tuple[int, int, np.ndarray]]] = {0: [], 1: []}
    all_par: dict[int, list[np.ndarray]] = {0: [], 1: []}

    for r in range(8):
        for c in range(8):
            patch = lab[
                r * CELL_PX + 14 : (r + 1) * CELL_PX - 14,
                c * CELL_PX + 14 : (c + 1) * CELL_PX - 14,
            ].reshape(-1, 3)
            m = np.median(patch, axis=0)
            sq_med[r, c] = m
            par = (r + c) % 2
            all_par[par].append(m)
            if empty_mask_8x8[r, c]:
                par_samples[par].append((r, c, m))

    global_par = {}
    for par in (0, 1):
        pool = [t[2] for t in par_samples[par]] if par_samples[par] else all_par[par]
        global_par[par] = np.median(np.array(pool), axis=0)

    bg_map = np.zeros_like(lab)
    for r in range(8):
        for c in range(8):
            par = (r + c) % 2
            pool = par_samples[par]
            if len(pool) >= 2:
                cands = sorted(pool, key=lambda t: (t[0] - r) ** 2 + (t[1] - c) ** 2)[:6]
                ws = [1.0 / (0.5 + (t[0] - r) ** 2 + (t[1] - c) ** 2) for t in cands]
                bg_col = sum(w * t[2] for w, t in zip(ws, cands)) / sum(ws)
            else:
                bg_col = global_par[par]
            bg_map[r * CELL_PX : (r + 1) * CELL_PX, c * CELL_PX : (c + 1) * CELL_PX] = bg_col
    return bg_map, global_par


def _compute_lab_dist_map(lab: np.ndarray, bg_map: np.ndarray) -> np.ndarray:
    """Compute perceptual color distance from the local empty square in CIE Lab space.

    Chroma channels (a*, b*) are weighted slightly higher than luminance (L*) so shadows
    (which mostly darken L* without changing hue) produce weaker responses than real wooden pieces.
    """
    diff = lab - bg_map
    return np.sqrt(
        (0.95 * diff[:, :, 0]) ** 2
        + (1.45 * diff[:, :, 1]) ** 2
        + (1.45 * diff[:, :, 2]) ** 2
    )


def _refine_front_rim_radial(
    dist_map: np.ndarray,
    c_perp: float,
    s_front_init: float,
    u_rad: np.ndarray,
    u_perp: np.ndarray,
    r_est: float,
) -> float:
    """Sub-pixel refinement of the camera-facing Z=0 circular base rim using a 1D radial profile.

    Samples `dist_map` along a narrow central strip (|t| <= 0.35 * r_est) perpendicular to `u_rad`,
    where the circular arc is nearly flat, and locates the exact half-maximum / steepest-rise edge
    transition between background square and piece base.
    """
    H_img, W_img = dist_map.shape[:2]
    # Radial scan from 12 px outside (toward camera / background) to 14 px inside the base
    s_grid = np.linspace(s_front_init - 12.0, s_front_init + 14.0, 53)  # 0.5 px steps
    half_strip = max(4.0, 0.35 * r_est)
    t_grid = np.linspace(-half_strip, half_strip, 9)

    # Vectorized bilinear lookup via rounded indices (fast & smooth over 9 lateral lines)
    prof = np.zeros_like(s_grid)
    valid = np.zeros_like(s_grid, dtype=bool)
    for si, s in enumerate(s_grid):
        pts = s * u_rad[None, :] + (c_perp + t_grid)[:, None] * u_perp[None, :]
        xs = np.round(pts[:, 0]).astype(np.int32)
        ys = np.round(pts[:, 1]).astype(np.int32)
        in_b = (xs >= 0) & (xs < W_img) & (ys >= 0) & (ys < H_img)
        if np.any(in_b):
            prof[si] = float(np.median(dist_map[ys[in_b], xs[in_b]]))
            valid[si] = True

    if np.count_nonzero(valid) < 15:
        return s_front_init

    # Smooth profile gently (3-tap) to suppress pixel noise
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    prof_s = np.convolve(prof, kernel, mode="same")

    # Background baseline from outer side (first 10 samples), inner plateau from piece body
    d_bg = float(np.percentile(prof_s[:10], 25))
    d_in = float(np.percentile(prof_s[-16:], 70))
    if d_in - d_bg < 10.0:
        return s_front_init

    # Low-contrast rim crossing: catches even a shaded base rim (d~12) next to a bright crown (d~60)!
    rim_thr = d_bg + max(6.5, min(14.0, 0.24 * (d_in - d_bg)))
    peak_idx = int(np.argmax(prof_s))
    cross_s = s_front_init
    for idx in range(peak_idx, 0, -1):
        if prof_s[idx] >= rim_thr and prof_s[idx - 1] < rim_thr:
            frac = (rim_thr - prof_s[idx - 1]) / max(prof_s[idx] - prof_s[idx - 1], 1e-6)
            cross_s = float(s_grid[idx - 1] + frac * (s_grid[idx] - s_grid[idx - 1]))
            break

    # Sanity bound: never jump more than 10 px outside or 6 px inside the hysteresis mask rim
    return float(np.clip(cross_s, s_front_init - 10.0, s_front_init + 6.0))


def _estimate_base_center_dual_cue(
    dist_map: np.ndarray,
    core_ys: np.ndarray,
    core_xs: np.ndarray,
    cam_nadir_uv: tuple[float, float],
    r_nom_px: float,
    roi_bounds: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """2-stage hysteresis rim recovery + central-strip radial edge refinement for exact Z=0 base center.

    Returns (base_uv, raw_uv, radius_px, grown_ys, grown_xs).
    """
    H_img, W_img = dist_map.shape[:2]

    # Stage 1: Recover the full shaded base rim via gentle local hysteresis growth around the core blob
    pad = 24
    rx1 = max(0, int(core_xs.min()) - pad)
    ry1 = max(0, int(core_ys.min()) - pad)
    rx2 = min(W_img, int(core_xs.max()) + pad + 1)
    ry2 = min(H_img, int(core_ys.max()) + pad + 1)
    if roi_bounds is not None:
        bx1, by1, bx2, by2 = roi_bounds
        rx1, ry1 = max(rx1, bx1), max(ry1, by1)
        rx2, ry2 = min(rx2, bx2), min(ry2, by2)

    local_p95 = float(np.percentile(dist_map[core_ys, core_xs], 95))
    thr_lo = max(11.0, 0.22 * local_p95)

    roi_d = dist_map[ry1:ry2, rx1:rx2]
    soft = (roi_d > thr_lo).astype(np.uint8) * 255
    # Light morphology only (3x3 open, 5x5 close) so we do NOT shave off the real base rim!
    soft = cv2.morphologyEx(soft, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    soft = cv2.morphologyEx(soft, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Keep only connected component(s) overlapping core_mask
    core_roi = np.zeros_like(soft)
    core_roi[core_ys - ry1, core_xs - rx1] = 255
    n_lbl, lbls = cv2.connectedComponents(soft)
    keep = np.zeros_like(soft)
    for lbl in range(1, n_lbl):
        if np.any((lbls == lbl) & (core_roi > 0)):
            keep[lbls == lbl] = 255

    # If hysteresis grew absurdly wide (e.g. merged into noisy border), fall back to core
    if np.count_nonzero(keep) < int(0.5 * len(core_xs)) or np.count_nonzero(keep) > int(3.2 * len(core_xs)):
        grown_ys, grown_xs = core_ys, core_xs
    else:
        g_ys, g_xs = np.where(keep > 0)
        grown_ys, grown_xs = g_ys + ry1, g_xs + rx1

    pts = np.stack([grown_xs, grown_ys], axis=1).astype(np.float64)
    raw_c = pts.mean(axis=0)

    cam_uv = np.array(cam_nadir_uv, dtype=np.float64)
    v = raw_c - cam_uv
    norm_v = float(np.linalg.norm(v))

    if norm_v < 8.0:
        # Almost directly under camera nadir -> negligible parallax
        hull = cv2.convexHull(pts.astype(np.int32))
        m = cv2.moments(hull)
        if m["m00"] > 1.0:
            base_c = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float64)
        else:
            base_c = raw_c
        r_est = float(np.clip(math.sqrt(len(pts) / math.pi), r_nom_px * 0.88, r_nom_px * 1.12))
        return base_c, raw_c, r_est, grown_ys, grown_xs

    u_rad = v / norm_v
    u_perp = np.array([-u_rad[1], u_rad[0]], dtype=np.float64)
    proj_rad = pts @ u_rad
    proj_perp = pts @ u_perp

    # Zero-parallax lateral center & radius measured on the BASE half (avoids narrow waist shrinking r_est!)
    s_front_rough = float(np.percentile(proj_rad, 3))
    base_half = proj_rad <= (s_front_rough + 1.65 * r_nom_px)
    perp_pts = proj_perp[base_half] if np.count_nonzero(base_half) >= 20 else proj_perp
    p_perp_min, p_perp_max = np.percentile(perp_pts, [1.5, 98.5])
    c_perp = 0.5 * (p_perp_min + p_perp_max)
    r_meas = 0.5 * (p_perp_max - p_perp_min)
    r_est = float(np.clip(r_meas, r_nom_px * 0.94, r_nom_px * 1.08))

    # Central-strip front rim (avoids the +1.7 mm inward bias of full-blob 4th percentile!)
    strip_mask = np.abs(proj_perp - c_perp) <= (0.38 * r_est)
    if np.count_nonzero(strip_mask) >= 12:
        s_front_mask = float(np.percentile(proj_rad[strip_mask], 1.5))
    else:
        s_front_mask = float(np.percentile(proj_rad, 1.5))

    # Sub-pixel radial profile edge refinement on the Z=0 front rim
    s_front_rim = _refine_front_rim_radial(dist_map, c_perp, s_front_mask, u_rad, u_perp, r_est)
    c_rad_edge = min(s_front_rim + r_est, float(raw_c @ u_rad))

    # Smooth blend near camera nadir (8..24 px) so center-of-board transitions smoothly
    blend = float(np.clip((norm_v - 8.0) / 16.0, 0.0, 1.0))
    c_rad_raw = float(raw_c @ u_rad)
    c_rad = c_rad_raw * (1.0 - blend) + c_rad_edge * blend
    base_c = c_rad * u_rad + c_perp * u_perp

    return base_c, raw_c, r_est, grown_ys, grown_xs


def _classify_piece_color_from_hull(
    lab: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    global_par: dict[int, np.ndarray],
) -> tuple[str, float, float]:
    """Adaptive color classification inside the filled convex hull of the piece (immune to shaded flanks)."""
    H_img, W_img = lab.shape[:2]
    hull_mask = np.zeros((H_img, W_img), dtype=np.uint8)
    hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
    cv2.drawContours(hull_mask, [hull], -1, 255, -1)
    piece_L_vals = lab[hull_mask > 0, 0]
    piece_L_p25 = float(np.percentile(piece_L_vals, 25))
    piece_L_med = float(np.median(piece_L_vals))
    piece_L_score = 0.5 * (piece_L_p25 + piece_L_med)

    L_dark = min(float(global_par[0][0]), float(global_par[1][0]))
    L_light = max(float(global_par[0][0]), float(global_par[1][0]))
    thr_L = float(np.clip(L_dark - 0.12 * (L_light - L_dark), 82.0, 108.0))
    piece_color = "black" if piece_L_score < thr_L else "white"
    return piece_color, piece_L_score, thr_L


def _extract_arbitrary_crop(
    warped_bgr: np.ndarray,
    center_xy: tuple[float, float],
    crop_side: int,
    padded_board: np.ndarray | None = None,
    pad_px: int = DEFAULT_CROP_PAD_PX,
) -> tuple[np.ndarray, float, float]:
    """Extract a `crop_side x crop_side` patch centered at `center_xy` in 800x800 board coordinates.

    Uses real outer pixels from `padded_board` when available (falling back to BORDER_REPLICATE if
    extending even further past the margin). Returns (crop_bgr, x0_board_px, y0_board_px).
    """
    half = crop_side // 2
    cx_i = int(round(center_xy[0]))
    cy_i = int(round(center_xy[1]))
    x0 = cx_i - half
    y0 = cy_i - half

    if padded_board is not None and padded_board.shape[0] == IMG_SIDE_PX + 2 * pad_px:
        src = padded_board
        off = pad_px
    else:
        src = warped_bgr
        off = 0

    extra = crop_side
    big = cv2.copyMakeBorder(src, extra, extra, extra, extra, borderType=cv2.BORDER_REPLICATE)
    bx0 = x0 + off + extra
    by0 = y0 + off + extra
    crop = big[by0 : by0 + crop_side, bx0 : bx0 + crop_side].copy()
    return crop, float(x0), float(y0)


def locate_single_piece_fullboard(
    warped_bgr: np.ndarray,
    cam_nadir_uv: tuple[float, float] = (400.0, 400.0),
    rook_radius_mm: float = 9.85,
    padded_board: np.ndarray | None = None,
) -> dict | None:
    """Locate a single calibration piece anywhere on the 800x800 warped board (any square, any color).

    AI-first pipeline (handles same-color squares like white Rook on h1 or black Rook on h4/e8!):
      1. Run the 99.8% ConvNeXt-Tiny classifier across all 64 squares (with real 5.7 mm outer margin)
         to find the exact square AND exact color ('white'/'black') regardless of square color.
      2. Run the 0.57 mm DSNT neural base-center regressor (with 2nd-pass re-centering if the piece
         sits far off-center or straddles a border).
      3. Fallback to full-board Lab blob + DSNT/DualCue only if the neural classifier finds nothing.
    """
    H_img, W_img = warped_bgr.shape[:2]
    files = "abcdefgh"
    ranks = "87654321"
    r_nom_px = rook_radius_mm / MM_PER_PX
    center_pred = get_default_center_predictor()

    # --- Stage 1: AI-First detection (ConvNeXt-Tiny + DSNT) ---
    piece_grid = classify_pieces_grid(warped_bgr, padded_board=padded_board)
    ai_cands: list[tuple[float, int, int, str, float]] = []
    for r in range(8):
        for c in range(8):
            lbl, conf = piece_grid[r][c]
            if lbl == "empty" or conf < 0.35:
                continue
            # Prefer rooks slightly if a faint shadow also triggered, otherwise highest confidence
            prio = conf + (0.15 if lbl.endswith("rook") else 0.0)
            ai_cands.append((prio, r, c, lbl, conf))

    if ai_cands:
        ai_cands.sort(key=lambda t: t[0], reverse=True)
        _, best_r, best_c, best_lbl, best_conf = ai_cands[0]
        piece_color = "white" if best_lbl.startswith("white") else "black"
        sq_cx_f = (best_c + 0.5) * CELL_PX
        sq_cy_f = (best_r + 0.5) * CELL_PX

        base_c: np.ndarray | None = None
        raw_c: np.ndarray | None = None
        r_est = _nominal_radius_px(best_lbl, fallback_mm=rook_radius_mm)
        center_method = "ConvNeXt+DSNT"

        if center_pred.is_available():
            pad_px = max(0, (center_pred.crop_side_px - CELL_PX) // 2)
            crop_bgr = extract_cell_crop(warped_bgr, best_r, best_c, pad_px=pad_px, padded_board=padded_board)
            nv = (
                (sq_cx_f - cam_nadir_uv[0]) / (IMG_SIDE_PX * 0.5),
                (sq_cy_f - cam_nadir_uv[1]) / (IMG_SIDE_PX * 0.5),
            )
            preds = center_pred.predict_batch([crop_bgr], [nv])
            if preds:
                cx_c, cy_c, _ = preds[0]
                bx = best_c * CELL_PX - pad_px + cx_c
                by = best_r * CELL_PX - pad_px + cy_c
                # If the piece sits far off-center (or straddles a square border), re-center crop on (bx, by) and refine!
                half_c = center_pred.crop_side_px * 0.5
                if abs(cx_c - half_c) > 18.0 or abs(cy_c - half_c) > 18.0:
                    crop2, x0_2, y0_2 = _extract_arbitrary_crop(
                        warped_bgr, (bx, by), crop_side=center_pred.crop_side_px, padded_board=padded_board
                    )
                    nv2 = (
                        (bx - cam_nadir_uv[0]) / (IMG_SIDE_PX * 0.5),
                        (by - cam_nadir_uv[1]) / (IMG_SIDE_PX * 0.5),
                    )
                    preds2 = center_pred.predict_batch([crop2], [nv2])
                    if preds2:
                        bx = x0_2 + preds2[0][0]
                        by = y0_2 + preds2[0][1]
                base_c = np.array([bx, by], dtype=np.float64)
                raw_c = base_c.copy()
        else:
            # Fallback to DualCue geometric center inside the AI-identified square
            geo = locate_piece_center(
                warped_bgr, best_r, best_c, cam_nadir_uv=cam_nadir_uv, piece_label=best_lbl
            )
            center_method = "ConvNeXt+DualCue"
            if geo is not None:
                base_c = np.array(geo["base_uv"], dtype=np.float64)
                raw_c = np.array(geo["raw_uv"], dtype=np.float64)
                r_est = float(geo["radius_px"])
            else:
                base_c = np.array([sq_cx_f, sq_cy_f], dtype=np.float64)
                raw_c = base_c.copy()

        if base_c is not None and raw_c is not None:
            xb_mm = (float(base_c[0]) - W_img * 0.5) * MM_PER_PX
            yb_mm = -(float(base_c[1]) - H_img * 0.5) * MM_PER_PX
            col_idx = int(np.clip(base_c[0] // CELL_PX, 0, 7))
            row_img = int(np.clip(base_c[1] // CELL_PX, 0, 7))
            sq_name = f"{files[col_idx]}{ranks[row_img]}"
            sq_cx_mm = (col_idx - 3.5) * (GRID_SIDE_MM / 8.0)
            sq_cy_mm = ((7 - row_img) - 3.5) * (GRID_SIDE_MM / 8.0)
            cand_summary = [
                f"{files[cc]}{ranks[rr]}:{ll}({cf*100:.0f}%)"
                for _, rr, cc, ll, cf in ai_cands[:5]
            ]
            return {
                "pt_b_mm": np.array([xb_mm, yb_mm], dtype=np.float64),
                "sq_name": sq_name,
                "dx_mm": xb_mm - sq_cx_mm,
                "dy_mm": yb_mm - sq_cy_mm,
                "color": piece_color,
                "piece": best_lbl,
                "piece_conf": float(best_conf),
                "all_ai_candidates": cand_summary,
                "base_uv": (float(base_c[0]), float(base_c[1])),
                "raw_uv": (float(raw_c[0]), float(raw_c[1])),
                "radius_px": float(r_est),
                "center_method": center_method,
            }

    # --- Stage 2: Classical Lab full-board fallback (only if classifier unavailable or missed) ---
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. Identify clean empty squares (63 of 64 are empty -> median per parity is 100% immune to the single piece!)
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

    coarse_par = {par: np.median(np.array(vals), axis=0) for par, vals in par_vals.items()}
    empty_mask = np.zeros((8, 8), dtype=bool)
    for r in range(8):
        for c in range(8):
            par = (r + c) % 2
            empty_mask[r, c] = float(np.linalg.norm(sq_med[r, c] - coarse_par[par])) < 20.0

    bg_map, global_par = _build_local_background_lab(lab, empty_mask)
    dist_map = _compute_lab_dist_map(lab, bg_map)

    # Suppress thin 5px outer rim
    dist_map[:5, :] = 0.0
    dist_map[-5:, :] = 0.0
    dist_map[:, :5] = 0.0
    dist_map[:, -5:] = 0.0

    p995 = float(np.percentile(dist_map, 99.5))
    if p995 < 16.0:
        return None

    # Core lock mask (clean, no grid noise)
    thr_hi = max(20.0, 0.44 * p995)
    core_mask = (dist_map > thr_hi).astype(np.uint8) * 255
    core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(core_mask)
    best_lbl = -1
    best_score = 0.0
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 500 or area > 14000:
            continue
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) / max(min(bw, bh), 1) > 2.8:
            continue
        mean_d = float(dist_map[lbls == lbl].mean())
        score = area * mean_d
        if score > best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl < 0:
        return None

    core_ys, core_xs = np.where(lbls == best_lbl)
    r_nom_px = rook_radius_mm / MM_PER_PX
    base_c, raw_c, r_est, grown_ys, grown_xs = _estimate_base_center_dual_cue(
        dist_map, core_ys, core_xs, cam_nadir_uv, r_nom_px=r_nom_px
    )
    center_method = "DualCue"

    # If the trained DSNT neural base-center model is available, refine base_c to sub-mm precision!
    center_pred = get_default_center_predictor()
    if center_pred.is_available():
        crop_side = center_pred.crop_side_px
        crop_bgr, x0_b, y0_b = _extract_arbitrary_crop(
            warped_bgr, (float(raw_c[0]), float(raw_c[1])), crop_side=crop_side, padded_board=padded_board
        )
        nv = (
            (float(raw_c[0]) - cam_nadir_uv[0]) / (IMG_SIDE_PX * 0.5),
            (float(raw_c[1]) - cam_nadir_uv[1]) / (IMG_SIDE_PX * 0.5),
        )
        preds = center_pred.predict_batch([crop_bgr], [nv])
        if preds:
            cx_c, cy_c, _ = preds[0]
            base_c = np.array([x0_b + cx_c, y0_b + cy_c], dtype=np.float64)
            r_est = r_nom_px
            center_method = "DSNT"

    piece_color, piece_L_score, thr_L = _classify_piece_color_from_hull(lab, grown_ys, grown_xs, global_par)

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
        "center_method": center_method,
    }


def locate_piece_center(
    warped_bgr: np.ndarray,
    row_img: int,
    col_img: int,
    cam_nadir_uv: tuple[float, float] = (400.0, 400.0),
    piece_label: str | None = None,
    occ_grid: list[list[str]] | None = None,
    lab_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict | None:
    """Locate the physical Z=0 base center of an individual occupied square using Dual-Cue 3D estimation."""
    H_img, W_img = warped_bgr.shape[:2]
    if lab_cache is not None:
        lab, bg_map, dist_map = lab_cache
    else:
        lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        empty_mask = np.ones((8, 8), dtype=bool)
        if occ_grid is not None:
            for rr in range(8):
                for cc in range(8):
                    empty_mask[rr, cc] = (occ_grid[rr][cc] == "empty")
        else:
            empty_mask[row_img, col_img] = False
        bg_map, _ = _build_local_background_lab(lab, empty_mask)
        dist_map = _compute_lab_dist_map(lab, bg_map)

    piece_color = None
    if piece_label and piece_label != "empty":
        piece_color = "white" if piece_label.startswith("white") else "black"
    elif occ_grid is not None and occ_grid[row_img][col_img] in ("white", "black"):
        piece_color = occ_grid[row_img][col_img]

    sq_cx = (col_img + 0.5) * CELL_PX
    sq_cy = (row_img + 0.5) * CELL_PX

    pad = 22
    x1 = max(0, col_img * CELL_PX - pad)
    y1 = max(0, row_img * CELL_PX - pad)
    x2 = min(W_img, (col_img + 1) * CELL_PX + pad)
    y2 = min(H_img, (row_img + 1) * CELL_PX + pad)

    crop_d = dist_map[y1:y2, x1:x2]
    crop_lab = lab[y1:y2, x1:x2]

    d_u8 = np.clip(crop_d * 2.5, 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(d_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(16.0, otsu_t / 2.5)
    mask_bool = crop_d > thr

    if piece_color == "black":
        mask_bool &= crop_lab[:, :, 0] < 112.0
    elif piece_color == "white":
        mask_bool &= (crop_lab[:, :, 0] > 88.0) & (crop_lab[:, :, 2] > 125.0)

    # Clip neighboring occupied squares so adjacent leaning pieces never merge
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
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    num_lbl, lbls, stats, cents = cv2.connectedComponentsWithStats(mask)
    best_lbl = -1
    best_score = 1e9
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 400:
            continue
        gx = x1 + float(cents[lbl][0])
        gy = y1 + float(cents[lbl][1])
        d_center = float(math.hypot(gx - sq_cx, gy - sq_cy))
        if d_center < 52.0 and d_center < best_score:
            best_score = d_center
            best_lbl = lbl

    if best_lbl < 0:
        return None

    lys, lxs = np.where(lbls == best_lbl)
    core_ys, core_xs = lys + y1, lxs + x1
    r_nom_px = _nominal_radius_px(piece_label)

    # Keep hysteresis growth inside our square's padded ROI (and away from occupied neighbors)
    roi_bounds = (x1, y1, x2, y2)
    base_c, raw_c, r_est, _, _ = _estimate_base_center_dual_cue(
        dist_map, core_ys, core_xs, cam_nadir_uv, r_nom_px=r_nom_px, roi_bounds=roi_bounds
    )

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


def locate_all_pieces(
    warped_bgr: np.ndarray,
    cam_nadir_uv: tuple[float, float] = (400.0, 400.0),
    padded_board: np.ndarray | None = None,
) -> tuple[dict[str, dict], np.ndarray]:
    """Classify all 64 squares with the modern 13-class classifier and estimate each piece's 3D base center."""
    piece_grid = classify_pieces_grid(warped_bgr, padded_board=padded_board)
    occ_grid: list[list[str]] = []
    empty_mask = np.zeros((8, 8), dtype=bool)
    for r in range(8):
        row_occ = []
        for c in range(8):
            lbl = piece_grid[r][c][0]
            if lbl == "empty":
                row_occ.append("empty")
                empty_mask[r, c] = True
            elif lbl.startswith("white"):
                row_occ.append("white")
            else:
                row_occ.append("black")
        occ_grid.append(row_occ)

    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_map, _ = _build_local_background_lab(lab, empty_mask)
    dist_map = _compute_lab_dist_map(lab, bg_map)
    lab_cache = (lab, bg_map, dist_map)

    vis = warped_bgr.copy()
    cv2.drawMarker(
        vis,
        (int(round(cam_nadir_uv[0])), int(round(cam_nadir_uv[1]))),
        (255, 220, 0),
        cv2.MARKER_CROSS,
        16,
        2,
    )

    files = "abcdefgh"
    ranks = "87654321"
    results: dict[str, dict] = {}

    # Batch-predict Z=0 base centers for ALL occupied squares in one ~4 ms GPU forward pass if DSNT is trained!
    center_pred = get_default_center_predictor()
    dsnt_map: dict[tuple[int, int], tuple[float, float, float]] = {}
    if center_pred.is_available():
        pad_px = max(0, (center_pred.crop_side_px - CELL_PX) // 2)
        occ_rc: list[tuple[int, int]] = []
        occ_crops: list[np.ndarray] = []
        occ_nvs: list[tuple[float, float]] = []
        for r in range(8):
            for c in range(8):
                if piece_grid[r][c][0] == "empty":
                    continue
                occ_rc.append((r, c))
                occ_crops.append(extract_cell_crop(warped_bgr, r, c, pad_px=pad_px, padded_board=padded_board))
                sq_cx_f = (c + 0.5) * CELL_PX
                sq_cy_f = (r + 0.5) * CELL_PX
                occ_nvs.append((
                    (sq_cx_f - cam_nadir_uv[0]) / (IMG_SIDE_PX * 0.5),
                    (sq_cy_f - cam_nadir_uv[1]) / (IMG_SIDE_PX * 0.5),
                ))
        if occ_crops:
            preds = center_pred.predict_batch(occ_crops, occ_nvs)
            for (r, c), (cx_c, cy_c, conf) in zip(occ_rc, preds):
                bx_b = c * CELL_PX - pad_px + cx_c
                by_b = r * CELL_PX - pad_px + cy_c
                dsnt_map[(r, c)] = (bx_b, by_b, conf)

    for r in range(8):
        for c in range(8):
            x1, y1 = c * CELL_PX, r * CELL_PX
            cv2.rectangle(vis, (x1, y1), (x1 + CELL_PX, y1 + CELL_PX), (70, 70, 70), 1)

            piece_lbl, piece_conf = piece_grid[r][c]
            if piece_lbl == "empty":
                continue

            sq = f"{files[c]}{ranks[r]}"
            sq_cx_f = (c + 0.5) * CELL_PX
            sq_cy_f = (r + 0.5) * CELL_PX
            is_white = piece_lbl.startswith("white")

            if (r, c) in dsnt_map:
                bx_b, by_b, c_conf = dsnt_map[(r, c)]
                dx_mm = float(np.clip((bx_b - sq_cx_f) * MM_PER_PX, -MAX_OFFSET_MM, MAX_OFFSET_MM))
                dy_mm = float(np.clip(-(by_b - sq_cy_f) * MM_PER_PX, -MAX_OFFSET_MM, MAX_OFFSET_MM))
                info = {
                    "dx_mm": dx_mm,
                    "dy_mm": dy_mm,
                    "base_uv": (float(bx_b), float(by_b)),
                    "raw_uv": (float(bx_b), float(by_b)),
                    "radius_px": _nominal_radius_px(piece_lbl),
                    "color": "white" if is_white else "black",
                    "center_method": "DSNT",
                    "center_conf": float(c_conf),
                }
            else:
                info = locate_piece_center(
                    warped_bgr,
                    r,
                    c,
                    cam_nadir_uv=cam_nadir_uv,
                    piece_label=piece_lbl,
                    occ_grid=occ_grid,
                    lab_cache=lab_cache,
                )
            sq_cx = int(sq_cx_f)
            sq_cy = int(sq_cy_f)
            p_short = PIECE_SHORT.get(piece_lbl, "??")
            border_col = (80, 235, 110) if is_white else (255, 195, 70)
            cv2.rectangle(vis, (x1 + 2, y1 + 2), (x1 + CELL_PX - 2, y1 + CELL_PX - 2), border_col, 2)

            if info is None:
                info = {
                    "dx_mm": 0.0,
                    "dy_mm": 0.0,
                    "base_uv": (float(sq_cx), float(sq_cy)),
                    "raw_uv": (float(sq_cx), float(sq_cy)),
                    "radius_px": _nominal_radius_px(piece_lbl),
                    "color": "white" if is_white else "black",
                }
            info["piece"] = piece_lbl
            info["piece_short"] = p_short
            info["piece_conf"] = float(piece_conf)
            results[sq] = info

            bx, by = int(round(info["base_uv"][0])), int(round(info["base_uv"][1]))
            rx, ry = int(round(info["raw_uv"][0])), int(round(info["raw_uv"][1]))
            rad = int(round(info["radius_px"]))

            cv2.circle(vis, (sq_cx, sq_cy), 3, (255, 120, 0), -1)
            cv2.circle(vis, (rx, ry), 3, (0, 220, 255), -1)
            cv2.circle(vis, (bx, by), rad, (0, 255, 0), 2)
            cv2.circle(vis, (bx, by), 4, (0, 255, 0), -1)

            top_txt = f"{p_short} {int(round(piece_conf * 100))}%"
            cv2.rectangle(vis, (x1 + 3, y1 + 3), (x1 + CELL_PX - 3, y1 + 20), (15, 18, 24), -1)
            cv2.putText(vis, top_txt, (x1 + 6, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, border_col, 1, cv2.LINE_AA)

            bot_txt = f"{info['dx_mm']:+.1f},{info['dy_mm']:+.1f}"
            cv2.putText(vis, bot_txt, (x1 + 5, y1 + CELL_PX - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, bot_txt, (x1 + 5, y1 + CELL_PX - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)

    return results, vis
