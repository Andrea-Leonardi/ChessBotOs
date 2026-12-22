"""ArUco-free 8x8 chessboard detector (works both empty and with 32 pieces on the board).

Two-stage pipeline:
  1. Fast exact 7x7 saddle-point detection (cv2.findChessboardCornersSB + subpixel + RANSAC homography)
     when the board is empty or mostly empty.
  2. Robust Edge + Hough Line + 9x9 Lattice + Checkerboard Contrast + Huber Line Refit + RANSAC Homography
     when pieces occlude ranks 1, 2, 7, 8.

Orientation [a8, h8, h1, a1] is unambiguously locked using the two robot base ArUco markers (ID 4 & ID 5).
"""

from __future__ import annotations

import math
import cv2
import numpy as np


def _order_cyclic_cw(pts: np.ndarray) -> np.ndarray:
    """Sort 4 2D image points in clockwise cyclic order around their centroid.

    In image coordinates (+X right, +Y down), increasing atan2(dy, dx) walks clockwise.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


def order_quad_for_chessbot(
    corners_4: np.ndarray,
    p4_px: np.ndarray | None = None,
    p5_px: np.ndarray | None = None,
) -> np.ndarray:
    """Order 4 outer 8x8 grid corners as [a8, h8, h1, a1] (matching VisionRobotControl).

    When robot markers ID 4 (left / a1 side) and ID 5 (right / h1 side) are provided,
    orientation is locked unambiguously for any camera rotation.
    """
    c = _order_cyclic_cw(corners_4)

    if p4_px is not None and p5_px is not None:
        p4 = np.asarray(p4_px, dtype=np.float64).reshape(2)
        p5 = np.asarray(p5_px, dtype=np.float64).reshape(2)
        m45 = 0.5 * (p4 + p5)

        # Edge closest to midpoint(ID4, ID5) is Row 1 (a1 <-> h1)
        best_k = 0
        best_d = float("inf")
        for k in range(4):
            edge_mid = 0.5 * (c[k] + c[(k + 1) % 4])
            d = float(np.linalg.norm(edge_mid - m45))
            if d < best_d:
                best_d = d
                best_k = k

        u = c[best_k]
        v = c[(best_k + 1) % 4]
        cost_u_a1 = float(np.linalg.norm(u - p4) + np.linalg.norm(v - p5))
        cost_v_a1 = float(np.linalg.norm(v - p4) + np.linalg.norm(u - p5))

        if cost_u_a1 <= cost_v_a1:
            a1 = c[best_k]
            h1 = c[(best_k + 1) % 4]
            h8 = c[(best_k + 2) % 4]
            a8 = c[(best_k + 3) % 4]
        else:
            h1 = c[best_k]
            a1 = c[(best_k + 1) % 4]
            a8 = c[(best_k + 2) % 4]
            h8 = c[(best_k + 3) % 4]

        return np.array([a8, h8, h1, a1], dtype=np.float32)

    # Fallback without ID4/ID5: assume camera top=rank 8, bottom=rank 1, left=a, right=h
    s = c.sum(axis=1)
    d = c[:, 1] - c[:, 0]
    a8 = c[np.argmin(s)]
    h1 = c[np.argmax(s)]
    h8 = c[np.argmin(d)]
    a1 = c[np.argmax(d)]
    return np.array([a8, h8, h1, a1], dtype=np.float32)


def _quad_is_plausible(quad: np.ndarray, img_w: int, img_h: int) -> bool:
    """Geometric sanity filter that rejects collapsed, concave, tiny, or wildly skewed quads."""
    q = _order_cyclic_cw(quad).astype(np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    area = abs(cv2.contourArea(q))
    img_area = float(img_w * img_h)
    # Board must occupy a realistic fraction of the frame (6%..96%)
    if area < 0.06 * img_area or area > 0.96 * img_area:
        return False
    # Reject elongated rectangles or severely foreshortened false quads
    sides = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    if min(sides) < 0.20 * min(img_w, img_h):
        return False
    if max(sides) / max(min(sides), 1e-6) > 1.55:
        return False
    # Corners must lie inside (or just barely outside) the camera frame
    margin = 0.06 * max(img_w, img_h)
    if np.any(q[:, 0] < -margin) or np.any(q[:, 0] > img_w + margin):
        return False
    if np.any(q[:, 1] < -margin) or np.any(q[:, 1] > img_h + margin):
        return False
    return True


def _checkerboard_score(gray: np.ndarray, quad_4: np.ndarray) -> tuple[float, float]:
    """Warp quad to 160x160 and measure alternating 8x8 checkerboard contrast using square corners.

    Sampling the 4 outer corners of every 20x20 square (avoiding the center where pieces stand)
    preserves clear light/dark wood alternation even on ranks 1, 2, 7, 8 when all 32 pieces are
    present. Weighting all 4 outer borders (rows 0, 7 and cols 0, 7) strongly rejects shifted
    windows that accidentally include the wooden frame, ArUco markers, or robot arm.
    """
    q = _order_cyclic_cw(quad_4).astype(np.float32)
    dst = np.array([[0, 0], [160, 0], [160, 160], [0, 160]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(q, dst)
    warped = cv2.warpPerspective(gray, H, (160, 160), flags=cv2.INTER_LINEAR)

    # Measure each square from its 4 corner 4x4 patches (48 px/sq) — unobstructed even under tall pieces!
    vals = np.zeros((8, 8), dtype=np.float64)
    for r in range(8):
        y0 = r * 20
        for c in range(8):
            x0 = c * 20
            c1 = warped[y0 + 1 : y0 + 5, x0 + 1 : x0 + 5].ravel()
            c2 = warped[y0 + 1 : y0 + 5, x0 + 15 : x0 + 19].ravel()
            c3 = warped[y0 + 15 : y0 + 19, x0 + 1 : x0 + 5].ravel()
            c4 = warped[y0 + 15 : y0 + 19, x0 + 15 : x0 + 19].ravel()
            vals[r, c] = float(np.median(np.concatenate([c1, c2, c3, c4])))

    # Signed differences of all 112 adjacent pairs multiplied by parity (-1)^(r+c)
    h_diffs = np.zeros((8, 7), dtype=np.float64)
    for r in range(8):
        for c in range(7):
            sign = 1.0 if ((r + c) % 2 == 0) else -1.0
            h_diffs[r, c] = sign * (vals[r, c] - vals[r, c + 1])

    v_diffs = np.zeros((7, 8), dtype=np.float64)
    for r in range(7):
        for c in range(8):
            sign = 1.0 if ((r + c) % 2 == 0) else -1.0
            v_diffs[r, c] = sign * (vals[r, c] - vals[r + 1, c])

    all_diffs = np.concatenate([h_diffs.ravel(), v_diffs.ravel()])
    med_diff = float(np.median(all_diffs))
    pol = 1.0 if med_diff >= 0.0 else -1.0

    agree_all = float(np.mean((pol * all_diffs) > 8.0))

    # Check EVERY row (0..7) and EVERY col (0..7) individually so shifted quads with 1-2 fake rows fail hard
    row_agree = np.mean((pol * h_diffs) > 8.0, axis=1)  # shape (8,)
    col_agree = np.mean((pol * v_diffs) > 8.0, axis=0)  # shape (8,)

    # Crucial: outer border rows (rank 8 = row 0, rank 1 = row 7) & cols (file a = col 0, file h = col 7)
    min_border = float(min(row_agree[0], row_agree[7], col_agree[0], col_agree[7]))
    mean_border = float(0.25 * (row_agree[0] + row_agree[7] + col_agree[0] + col_agree[7]))
    min_inner_edge = float(min(row_agree[1], row_agree[6], col_agree[1], col_agree[6]))

    quality = agree_all * (0.20 + 0.35 * mean_border + 0.30 * min_border + 0.15 * min_inner_edge)
    return abs(med_diff), quality


def _detect_via_saddle_sb(gray: np.ndarray) -> np.ndarray | None:
    """Stage 1: Exact 7x7 inner chessboard corner detection (for empty / lightly occupied boards)."""
    h, w = gray.shape[:2]
    max_side = max(h, w)
    scale = 640.0 / max_side if max_side > 640 else 1.0
    small = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    ok, corners = cv2.findChessboardCornersSB(small, (7, 7), flags=flags)
    if not ok or corners is None or len(corners) != 49:
        return None

    pts_img = (corners.reshape(49, 2).astype(np.float32)) / scale
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray, pts_img.reshape(-1, 1, 2), (7, 7), (-1, -1), crit)

    obj_pts = np.array([(c + 1.0, r + 1.0) for r in range(7) for c in range(7)], dtype=np.float32)
    H, _ = cv2.findHomography(obj_pts, pts_img, cv2.RANSAC, 3.0)
    if H is None:
        return None

    outer = np.array([[[0.0, 0.0]], [[8.0, 0.0]], [[8.0, 8.0]], [[0.0, 8.0]]], dtype=np.float32)
    proj = cv2.perspectiveTransform(outer, H).reshape(4, 2)
    if not _quad_is_plausible(proj, w, h):
        return None
    return proj


def _intersect_lines_abc(l1: tuple[float, float, float], l2: tuple[float, float, float]) -> np.ndarray | None:
    """Intersect two 2D lines in implicit form a*x + b*y + c = 0 via Cramer's rule / cross product."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-8:
        return None  # Lines are nearly parallel
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float64)


def _find_top_lattices_1d(
    profile: np.ndarray,
    rho_min: float,
    step_min: int,
    step_max: int,
    top_k: int = 8,
) -> list[tuple[float, float, float]]:
    """Vectorized search for the best 9-line evenly spaced lattices u_k = u0 + k * step (k=0..8).

    Returns list of (score, u0_rho, step_px).
    """
    n = len(profile)
    weights = np.array([1.0, 1.25, 1.35, 1.4, 1.4, 1.4, 1.35, 1.25, 1.0], dtype=np.float64)
    ks = np.arange(9, dtype=np.int32)

    raw_cands: list[tuple[float, float, float]] = []
    for step in range(step_min, step_max + 1):
        span = 8 * step
        if span >= n - 4:
            break
        u0_arr = np.arange(0, n - span, 2, dtype=np.int32)
        idx = u0_arr[:, None] + ks[None, :] * step
        vals = profile[idx]  # shape (M, 9)
        # Require at least 5 of 9 lines to have real edge evidence
        active = np.sum(vals > 0.08 * np.max(profile), axis=1)
        scores = vals @ weights
        scores = np.where(active >= 5, scores, 0.0)
        best_i = int(np.argmax(scores))
        if scores[best_i] > 0:
            raw_cands.append((float(scores[best_i]), rho_min + float(u0_arr[best_i]), float(step)))
            # Also grab a second distinct peak at this step if strong
            mask = np.abs(u0_arr - u0_arr[best_i]) > max(4, step // 2)
            if np.any(mask):
                s2 = np.where(mask, scores, 0.0)
                j2 = int(np.argmax(s2))
                if s2[j2] > 0.65 * scores[best_i]:
                    raw_cands.append((float(s2[j2]), rho_min + float(u0_arr[j2]), float(step)))

    raw_cands.sort(key=lambda t: t[0], reverse=True)

    # Non-maximum suppression on (u0, step)
    selected: list[tuple[float, float, float]] = []
    for sc, u0, st in raw_cands:
        too_close = False
        for _, su0, sst in selected:
            if abs(u0 - su0) < 0.35 * st and abs(st - sst) < 0.12 * st:
                too_close = True
                break
        if not too_close:
            selected.append((sc, u0, st))
            if len(selected) >= top_k:
                break
    return selected


def _fit_family_lines_huber(
    segs_full: np.ndarray,
    theta: float,
    cx_f: float,
    cy_f: float,
    rhos_full: np.ndarray,
    board_center_f: np.ndarray,
    half_extent_f: float,
    sq_px_f: float,
) -> list[tuple[float, float, float]]:
    """Refine each of the 9 grid lines using Huber 2D line fitting on inlier Hough segments."""
    nx, ny = -math.sin(theta), math.cos(theta)
    tx, ty = math.cos(theta), math.sin(theta)

    # Default parallel lines: nx*(x - cx) + ny*(y - cy) = rho -> nx*x + ny*y - (nx*cx + ny*cy + rho) = 0
    base_c = nx * cx_f + ny * cy_f
    refined: list[tuple[float, float, float]] = []

    if len(segs_full) == 0:
        return [(nx, ny, -(base_c + float(r))) for r in rhos_full]

    mids = 0.5 * (segs_full[:, :2] + segs_full[:, 2:4])
    seg_rhos = (mids[:, 0] - cx_f) * nx + (mids[:, 1] - cy_f) * ny
    # Restrict segments roughly to the board span along the tangent direction
    seg_t = (mids[:, 0] - board_center_f[0]) * tx + (mids[:, 1] - board_center_f[1]) * ty
    in_span = np.abs(seg_t) <= (half_extent_f * 1.15)
    tol = max(4.0, 0.20 * sq_px_f)

    for r_pred in rhos_full:
        mask = in_span & (np.abs(seg_rhos - r_pred) <= tol)
        inliers = segs_full[mask]
        if len(inliers) >= 2:
            pts = np.vstack([inliers[:, :2], inliers[:, 2:4]]).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            # Ensure normal points consistently with (nx, ny)
            a, b = -float(vy), float(vx)
            if a * nx + b * ny < 0:
                a, b = -a, -b
            # Reject wild tilt (> 6 deg from family angle) caused by piece clutter
            if a * nx + b * ny > math.cos(math.radians(6.0)):
                c = -(a * float(x0) + b * float(y0))
                refined.append((a, b, c))
                continue
        refined.append((nx, ny, -(base_c + float(r_pred))))
    return refined


def _markers_valid_for_quad(
    quad_w: np.ndarray,
    p4_w: np.ndarray | None,
    p5_w: np.ndarray | None,
    avg_step: float,
) -> bool:
    """Ensure robot base markers ID 4 & ID 5 lie strictly OUTSIDE the 8x8 playing grid.

    Physically, ID 4 and ID 5 sit on the robot base just outside rank 1 (a1..h1).
    If a lattice candidate slides 1-2 squares down over the border/robot base, ID 4 & ID 5
    fall inside the quad and this check rejects it immediately.
    """
    if p4_w is None or p5_w is None:
        return True
    q_cw = _order_cyclic_cw(quad_w).astype(np.float32).reshape(-1, 1, 2)
    d4 = float(cv2.pointPolygonTest(q_cw, (float(p4_w[0]), float(p4_w[1])), True))
    d5 = float(cv2.pointPolygonTest(q_cw, (float(p5_w[0]), float(p5_w[1])), True))
    # pointPolygonTest > 0 means INSIDE the polygon -> forbidden!
    if d4 > 0.0 or d5 > 0.0:
        return False
    # Also reject quads shifted far away from the robot markers (> 3.5 squares away)
    if min(-d4, -d5) > 3.5 * max(avg_step, 10.0):
        return False
    return True


def _detect_via_edges_and_grid(
    gray: np.ndarray,
    p4_px: np.ndarray | None = None,
    p5_px: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float]:
    """Stage 2: Edge + Hough + 9x9 Lattice + Checkerboard Contrast + Integer-Shift + RANSAC Homography."""
    h, w = gray.shape[:2]
    max_side = max(h, w)
    work_scale = 512.0 / max_side if max_side > 512 else 1.0
    gw = (
        cv2.resize(gray, (int(round(w * work_scale)), int(round(h * work_scale))), interpolation=cv2.INTER_AREA)
        if work_scale < 1.0
        else gray
    )
    hw, ww = gw.shape[:2]
    S = min(hw, ww)

    # CLAHE equalizes local contrast (compensates for uneven lamp glare across the board)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gw)
    blur = cv2.GaussianBlur(clahe, (3, 3), 0)
    # Adaptive Canny thresholds anchored to the median image intensity
    med = float(np.median(blur))
    lo = max(18, int(0.45 * med))
    hi = max(lo + 35, min(210, int(1.35 * med)))
    edges = cv2.Canny(blur, lo, hi, apertureSize=3)

    # Probabilistic Hough transform extracts straight line segments (grid lines + board edges)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=28,
        minLineLength=max(16, int(0.042 * S)),
        maxLineGap=max(6, int(0.025 * S)),
    )
    if lines is None or len(lines) < 12:
        return None, 0.0

    segs = lines.reshape(-1, 4).astype(np.float64)
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lengths = np.hypot(dx, dy)
    angles_deg = (np.degrees(np.arctan2(dy, dx)) + 180.0) % 180.0

    # Weighted 180-bin angle histogram (circularly smoothed)
    hist, _ = np.histogram(angles_deg, bins=180, range=(0.0, 180.0), weights=lengths)
    kernel = np.array([0.08, 0.18, 0.48, 0.18, 0.08], dtype=np.float64)
    padded = np.concatenate([hist[-2:], hist, hist[:2]])
    smooth = np.convolve(padded, kernel, mode="valid")

    ang1_bin = int(np.argmax(smooth))
    # Second family must be roughly orthogonal (72..108 deg away)
    bins = np.arange(180)
    ang_diff = np.minimum((bins - ang1_bin) % 180, (ang1_bin - bins) % 180)
    ortho_mask = (ang_diff >= 72) & (ang_diff <= 108)
    ang2_bin = int(np.argmax(np.where(ortho_mask, smooth, -1.0)))
    if smooth[ang2_bin] <= 0:
        return None, 0.0

    def filter_family(center_deg: float, tol_deg: float = 11.0) -> tuple[np.ndarray, float]:
        """Keep segments within +-tol_deg of a dominant angle and compute their length-weighted circular mean.

        Because undirected lines wrap every 180 deg (0 deg == 180 deg), we double the angles (2*theta)
        before averaging via atan2(sum(w*sin(2*theta)), sum(w*cos(2*theta))) and halve the result.
        """
        diff = np.minimum((angles_deg - center_deg) % 180.0, (center_deg - angles_deg) % 180.0)
        mask = diff <= tol_deg
        fam = segs[mask]
        if len(fam) < 4:
            return np.empty((0, 4), dtype=np.float64), math.radians(center_deg)
        w_l = lengths[mask]
        rad2 = 2.0 * np.radians(angles_deg[mask])
        mean_rad = 0.5 * math.atan2(float(np.sum(w_l * np.sin(rad2))), float(np.sum(w_l * np.cos(rad2))))
        if mean_rad < 0:
            mean_rad += math.pi
        return fam, mean_rad

    fam1, th1 = filter_family(float(ang1_bin))
    fam2, th2 = filter_family(float(ang2_bin))
    if len(fam1) < 5 or len(fam2) < 5:
        return None, 0.0

    cx_w, cy_w = ww * 0.5, hw * 0.5
    diag = int(math.ceil(math.hypot(ww, hw)))
    rho_min = -diag * 0.5
    xs = np.arange(diag, dtype=np.float64)

    def build_profile(fam: np.ndarray, theta: float) -> np.ndarray:
        nx, ny = -math.sin(theta), math.cos(theta)
        mids = 0.5 * (fam[:, :2] + fam[:, 2:4])
        lens = np.hypot(fam[:, 2] - fam[:, 0], fam[:, 3] - fam[:, 1])
        rhos = (mids[:, 0] - cx_w) * nx + (mids[:, 1] - cy_w) * ny
        prof = np.zeros(diag, dtype=np.float64)
        for r_val, l_val in zip(rhos, lens):
            idx = int(round(r_val - rho_min))
            if 0 <= idx < diag:
                prof[idx] += l_val
        # Smooth with sigma ~ 2.0 px to merge slightly tilted/perspective lines
        k_r = 6
        kx = np.arange(-k_r, k_r + 1, dtype=np.float64)
        gk = np.exp(-0.5 * (kx / 2.0) ** 2)
        gk /= gk.sum()
        return np.convolve(prof, gk, mode="same")

    prof1 = build_profile(fam1, th1)
    prof2 = build_profile(fam2, th2)

    step_min = max(12, int(0.048 * S))
    step_max = min(int(0.125 * S), int((S - 10) / 8))
    if step_max <= step_min:
        return None, 0.0

    cands1 = _find_top_lattices_1d(prof1, rho_min, step_min, step_max, top_k=10)
    cands2 = _find_top_lattices_1d(prof2, rho_min, step_min, step_max, top_k=10)
    if not cands1 or not cands2:
        return None, 0.0

    nx1, ny1 = -math.sin(th1), math.cos(th1)
    nx2, ny2 = -math.sin(th2), math.cos(th2)
    base1 = nx1 * cx_w + ny1 * cy_w
    base2 = nx2 * cx_w + ny2 * cy_w

    p4_w = (np.asarray(p4_px, dtype=np.float64).reshape(2) * work_scale) if p4_px is not None else None
    p5_w = (np.asarray(p5_px, dtype=np.float64).reshape(2) * work_scale) if p5_px is not None else None

    best_score = -1.0
    best_contrast = 0.0
    best_pair = None
    best_quad_w = None

    def _build_quad_w(u0_val: float, st1_val: float, v0_val: float, st2_val: float) -> np.ndarray | None:
        l1_0 = (nx1, ny1, -(base1 + u0_val))
        l1_8 = (nx1, ny1, -(base1 + u0_val + 8.0 * st1_val))
        l2_0 = (nx2, ny2, -(base2 + v0_val))
        l2_8 = (nx2, ny2, -(base2 + v0_val + 8.0 * st2_val))
        pts = [
            _intersect_lines_abc(l1_0, l2_0),
            _intersect_lines_abc(l1_0, l2_8),
            _intersect_lines_abc(l1_8, l2_8),
            _intersect_lines_abc(l1_8, l2_0),
        ]
        if any(p is None for p in pts):
            return None
        return np.array(pts, dtype=np.float32)

    for sc1, u0, st1 in cands1:
        for sc2, v0, st2 in cands2:
            ratio = st1 / max(st2, 1e-6)
            if ratio < 0.80 or ratio > 1.25:
                continue
            avg_st = 0.5 * (st1 + st2)
            # Test integer square shifts around each lattice candidate so piece occlusion
            # on ranks 1-2 or 7-8 can NEVER lock the 8x8 window 1-2 rows off!
            for du in (-2, -1, 0, 1, 2):
                for dv in (-2, -1, 0, 1, 2):
                    u0_s = u0 + du * st1
                    v0_s = v0 + dv * st2
                    quad_w = _build_quad_w(u0_s, st1, v0_s, st2)
                    if quad_w is None or not _quad_is_plausible(quad_w, ww, hw):
                        continue
                    if not _markers_valid_for_quad(quad_w, p4_w, p5_w, avg_st):
                        continue

                    contrast, agree = _checkerboard_score(gw, quad_w)
                    if contrast < 10.0 or agree < 0.35:
                        continue

                    # Score primarily by unbiased corner-ring checkerboard quality (square of agree
                    # strongly favors 8/8 alternating rows & cols over any 7/8 or 6/8 shifted window),
                    # with a gentle geometric tie-breaker from the lattice pitch evidence.
                    combined = (contrast * (agree ** 2)) * (0.7 + 0.3 * math.sqrt(sc1 * sc2) / max(1.0, 8.0 * S))
                    if combined > best_score:
                        best_score = combined
                        best_contrast = contrast
                        best_pair = (u0_s, st1, v0_s, st2)
                        best_quad_w = quad_w

    if best_pair is None or best_quad_w is None:
        return None, 0.0

    # Refine on full-resolution image with Huber per-line fitting + RANSAC 9x9 homography
    u0_w, st1_w, v0_w, st2_w = best_pair
    inv_s = 1.0 / work_scale
    rhos1_f = (u0_w + np.arange(9, dtype=np.float64) * st1_w) * inv_s
    rhos2_f = (v0_w + np.arange(9, dtype=np.float64) * st2_w) * inv_s

    cx_f, cy_f = w * 0.5, h * 0.5
    board_center_f = best_quad_w.mean(axis=0).astype(np.float64) * inv_s
    fam1_f = fam1 * inv_s
    fam2_f = fam2 * inv_s

    lines1_f = _fit_family_lines_huber(fam1_f, th1, cx_f, cy_f, rhos1_f, board_center_f, 4.0 * st2_w * inv_s, st1_w * inv_s)
    lines2_f = _fit_family_lines_huber(fam2_f, th2, cx_f, cy_f, rhos2_f, board_center_f, 4.0 * st1_w * inv_s, st2_w * inv_s)

    grid_obj = []
    grid_img = []
    for i, l1 in enumerate(lines1_f):
        for j, l2 in enumerate(lines2_f):
            pt = _intersect_lines_abc(l1, l2)
            if pt is not None:
                grid_obj.append((float(j), float(i)))
                grid_img.append((float(pt[0]), float(pt[1])))

    if len(grid_obj) < 16:
        return best_quad_w * inv_s, best_contrast

    H_grid, _ = cv2.findHomography(
        np.array(grid_obj, dtype=np.float32),
        np.array(grid_img, dtype=np.float32),
        cv2.RANSAC,
        max(3.5, 0.05 * st1_w * inv_s),
    )
    if H_grid is None:
        return best_quad_w * inv_s, best_contrast

    outer = np.array([[[0.0, 0.0]], [[8.0, 0.0]], [[8.0, 8.0]], [[0.0, 8.0]]], dtype=np.float32)
    refined_quad = cv2.perspectiveTransform(outer, H_grid).reshape(4, 2)
    if not _quad_is_plausible(refined_quad, w, h):
        return best_quad_w * inv_s, best_contrast

    return refined_quad, best_contrast


def detect_chessboard_quad(
    frame_bgr: np.ndarray,
    p4_px: np.ndarray | None = None,
    p5_px: np.ndarray | None = None,
) -> dict | None:
    """Detect the 8x8 playable chessboard grid corners [a8, h8, h1, a1] without ArUco ID 0..3.

    Returns dict with:
      - corners: np.ndarray (4, 2) float32 ordered [a8, h8, h1, a1]
      - method:  'SB-7x7' or 'EDGE+RANSAC'
      - contrast: checkerboard contrast score (float)
    or None if no reliable 8x8 grid was found.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

    # Stage 1: Exact 7x7 saddle-point detector (fast & ultra-accurate on empty board)
    quad = _detect_via_saddle_sb(gray)
    if quad is not None:
        contrast, _ = _checkerboard_score(gray, quad)
        ordered = order_quad_for_chessbot(quad, p4_px=p4_px, p5_px=p5_px)
        return {"corners": ordered, "method": "SB-7x7", "contrast": contrast}

    # Stage 2: Edge + Hough + 9x9 Lattice + Checkerboard Contrast + RANSAC Homography (works with 32 pieces!)
    quad, contrast = _detect_via_edges_and_grid(gray, p4_px=p4_px, p5_px=p5_px)
    if quad is not None:
        ordered = order_quad_for_chessbot(quad, p4_px=p4_px, p5_px=p5_px)
        return {"corners": ordered, "method": "EDGE+RANSAC", "contrast": contrast}

    return None
