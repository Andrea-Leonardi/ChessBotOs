import argparse
import json
import math
import os
import threading
import time
import urllib.request

import cv2
import numpy as np
import serial

from board_detector import detect_chessboard_quad
from piece_locator import IMG_SIDE_PX, locate_all_pieces, locate_single_piece_fullboard

# ---------------- ArUco & Physical Constants ----------------
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR_PARAMS = cv2.aruco.DetectorParameters()
DETECTOR_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, DETECTOR_PARAMS)

GRID_SIDE_MM = 254.0   # 8 x 31.75 mm (matches chessbot_controller.ino)
SQUARE_MM = GRID_SIDE_MM / 8.0
HALF_GRID_MM = GRID_SIDE_MM / 2.0  # 127.0 mm (exact 8x8 playable grid)

# Exact 8x8 playable grid corners [a8, h8, h1, a1] detected via board_detector (no board ArUco!)
GRID_OBJ_PTS_3D = np.array([
    [-HALF_GRID_MM, +HALF_GRID_MM, 0.0],  # a8
    [+HALF_GRID_MM, +HALF_GRID_MM, 0.0],  # h8
    [+HALF_GRID_MM, -HALF_GRID_MM, 0.0],  # h1
    [-HALF_GRID_MM, -HALF_GRID_MM, 0.0],  # a1
], dtype=np.float64)
GRID_OBJ_PTS_2D = GRID_OBJ_PTS_3D[:, :2].astype(np.float32)

_PX_PER_MM_WARP = IMG_SIDE_PX / GRID_SIDE_MM
WARP_DST_GRID = np.array([
    [0.0, 0.0],
    [float(IMG_SIDE_PX), 0.0],
    [float(IMG_SIDE_PX), float(IMG_SIDE_PX)],
    [0.0, float(IMG_SIDE_PX)],
], dtype=np.float32)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(BASE_DIR, "robot_calibration.json")

DEFAULT_CALIB = {
    # Position of midpoint(ID4, ID5) in chessbot_controller.ino Robot Frame (mm) - used before 4-pt homography
    "marker_mid_robot_x": 0.0,
    "marker_mid_robot_y": -6.4,  # Aggiornato per nuova testa (era 20.7 -> -27.1 mm)
    # Residual angle (deg) between glued ID4->ID5 line and true Robot +X axis
    "theta_offset_deg": 0.0,
    # 3x3 Homography matrix mapping Robot Marker Frame (ID4-ID5) -> SCARA Robot Frame (mm)
    # Solved from 4+ calibration corners (a1, a8, h1, h8); absorbs scale, skew & SCARA distortion!
    "homography_m2r": None,
    # Measured Z heights (mm) relative to chessboard top surface
    "robot_markers_z_mm": 2.0,
    "cemetery_marker_z_mm": -37.0,
    "camera_height_mm": 515.0,
}

# Parametri fisici presa/posa Torre per autocalibrazione chiusa ('autocal')
AUTOCAL_Z_PICK_MM   = 20.0
AUTOCAL_Z_PLACE_MM  = 20.0
AUTOCAL_Z_SAFE_MM   = 80.0
AUTOCAL_SERVO_OPEN  = 0.0
AUTOCAL_SERVO_CLOSE = 110.0
AUTOCAL_SERVO_WAIT_S = 0.50

SHOW_WIN_NAME = "ChessBot Vision: Board 8x8 + ArUco (sx) | Pezzi & Calibrazione (dx)"


def load_calibration(path: str = CALIB_PATH) -> dict:
    cal = dict(DEFAULT_CALIB)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                cal.update(json.load(f))
        except Exception as exc:
            print(f"[WARN] Could not read {path}: {exc}. Using defaults.")
    return cal


def save_calibration(cal: dict, path: str = CALIB_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
    print(f"[CALIB] Saved to {path}")


from urllib.parse import urlparse


def extract_esp32_base_url(raw: str) -> str | None:
    s = raw.strip()
    if s.isdigit():
        return None
    if not s.startswith(("http://", "https://")):
        s = "http://" + s
    p = urlparse(s)
    if not p.hostname:
        return None
    return f"{p.scheme}://{p.hostname}"


def configure_esp32_square_resolution(raw_source: str, size: int = 1024, timeout: float = 3.0) -> None:
    """Configure OV5640 ESP32-CAM to 1:1 hardware-cropped square resolution before opening stream."""
    if size <= 0:
        return
    base = extract_esp32_base_url(raw_source)
    if not base:
        return
    url = (
        f"{base}/resolution?sx=324&sy=0&ex=2299&ey=1951"
        f"&offx=16&offy=4&tx=2844&ty=1968&ox={size}&oy={size}&scale=1&binning=0"
    )
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                print(f"[CAM] ESP32-CAM set to {size}x{size} (Square)")
            else:
                print(f"[WARN] ESP32-CAM resolution HTTP {resp.status}")
        time.sleep(0.4)
    except Exception as exc:
        print(f"[WARN] Could not set ESP32-CAM resolution ({url}): {exc}")


def parse_source(raw: str) -> tuple[int | str, bool]:
    s = raw.strip()
    if s.isdigit():
        return int(s), False
    if not s.startswith(("http://", "https://")):
        s = "http://" + s
    if ":81" in s or "/stream" in s:
        return s, False
    if "/capture" in s:
        return s, True
    # Default for ESP32-CAM IP/URL: use on-demand /capture (avoids FFmpeg MJPEG 30s freezes & stale frames)
    return f"{s.rstrip('/')}/capture", True


def square_to_board_mm(sq: str) -> np.ndarray | None:
    sq = sq.strip().lower()
    if len(sq) == 2 and "a" <= sq[0] <= "h" and "1" <= sq[1] <= "8":
        col = ord(sq[0]) - ord("a")
        row = ord(sq[1]) - ord("1")
        xb = (col - 3.5) * SQUARE_MM
        yb = (row - 3.5) * SQUARE_MM
        return np.array([xb, yb], dtype=np.float64)
    return None


def estimate_camera_center_board_mm(
    src_pts_px: np.ndarray,
    frame_w: int,
    frame_h: int,
    cam_height_mm: float,
) -> np.ndarray | None:
    side_px = float(np.mean([
        np.linalg.norm(src_pts_px[1] - src_pts_px[0]),
        np.linalg.norm(src_pts_px[2] - src_pts_px[1]),
        np.linalg.norm(src_pts_px[3] - src_pts_px[2]),
        np.linalg.norm(src_pts_px[0] - src_pts_px[3]),
    ]))
    if side_px < 10.0:
        return None
    focal_px = cam_height_mm * (side_px / GRID_SIDE_MM)
    K = np.array([
        [focal_px, 0.0, frame_w / 2.0],
        [0.0, focal_px, frame_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        GRID_OBJ_PTS_3D,
        src_pts_px.astype(np.float64),
        K,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    cam_center = (-R.T @ tvec).reshape(3)
    if cam_center[2] < 0:
        cam_center = -cam_center
    return cam_center


def project_and_correct(
    H_px_to_mm: np.ndarray,
    pt_px: np.ndarray,
    z_plane_mm: float,
    cam_center: np.ndarray | None,
) -> np.ndarray:
    p = np.array([pt_px[0], pt_px[1], 1.0], dtype=np.float64)
    q = H_px_to_mm @ p
    xy0 = np.array([q[0] / q[2], q[1] / q[2]], dtype=np.float64)
    if cam_center is None or abs(cam_center[2]) < 1e-3:
        return xy0
    scale = 1.0 - (z_plane_mm / cam_center[2])
    return np.array([
        cam_center[0] + scale * (xy0[0] - cam_center[0]),
        cam_center[1] + scale * (xy0[1] - cam_center[1]),
    ], dtype=np.float64)


def detect_board_pose(frame: np.ndarray, cal: dict) -> dict | None:
    """Detect 8x8 chessboard via Edge/Grid recognition + robot base ArUco ID 4,5 (+ optional cemetery ID 6)."""
    h, w = frame.shape[:2]
    corners, ids, _ = DETECTOR.detectMarkers(frame)
    if ids is None:
        return None

    marker_map = {int(i): c[0] for c, i in zip(corners, ids.flatten())}
    if not (4 in marker_map and 5 in marker_map):
        return None

    p4_px = marker_map[4].mean(axis=0)
    p5_px = marker_map[5].mean(axis=0)

    board_res = detect_chessboard_quad(frame, p4_px=p4_px, p5_px=p5_px)
    if board_res is None:
        return None

    src_pts = board_res["corners"]
    H = cv2.getPerspectiveTransform(src_pts, GRID_OBJ_PTS_2D)
    cam_center = estimate_camera_center_board_mm(src_pts, w, h, cal["camera_height_mm"])

    p4 = project_and_correct(H, p4_px, cal["robot_markers_z_mm"], cam_center)
    p5 = project_and_correct(H, p5_px, cal["robot_markers_z_mm"], cam_center)
    mid = (p4 + p5) / 2.0
    vec = p5 - p4
    theta_rad = math.atan2(vec[1], vec[0])
    dist_45 = float(np.linalg.norm(vec))

    p6 = None
    if 6 in marker_map:
        p6 = project_and_correct(H, marker_map[6].mean(axis=0), cal["cemetery_marker_z_mm"], cam_center)

    H_warp = cv2.getPerspectiveTransform(src_pts, WARP_DST_GRID)
    warped = cv2.warpPerspective(frame, H_warp, (IMG_SIDE_PX, IMG_SIDE_PX))

    return {
        "p4": p4,
        "p5": p5,
        "mid_b": mid,
        "theta_b_rad": theta_rad,
        "dist_45_mm": dist_45,
        "cemetery_b": p6,
        "cam_center": cam_center,
        "warped_board": warped,
        "detected_ids": sorted(marker_map.keys()),
        "board_method": board_res["method"],
        "board_corners": src_pts,
    }


def board_to_marker_mm(pt_b: np.ndarray, pose: dict) -> np.ndarray:
    """Rigid transform: Board Frame (Xb, Yb) -> Robot Marker Frame (Xm, Ym) using ID 4 & ID 5."""
    dx = pt_b[0] - pose["mid_b"][0]
    dy = pt_b[1] - pose["mid_b"][1]
    phi = -pose["theta_b_rad"]
    c, s = math.cos(phi), math.sin(phi)
    return np.array([dx * c - dy * s, dx * s + dy * c], dtype=np.float64)


def board_to_robot_mm(pt_b: np.ndarray, pose: dict, cal: dict) -> np.ndarray:
    """Transform a point (Xb, Yb) in Board Frame into chessbot_controller.ino Robot Frame (Xr, Yr)."""
    pt_m = board_to_marker_mm(pt_b, pose)
    H_list = cal.get("homography_m2r")
    if H_list is not None:
        H_mat = np.array(H_list, dtype=np.float64)
        p = np.array([pt_m[0], pt_m[1], 1.0], dtype=np.float64)
        q = H_mat @ p
        return np.array([q[0] / q[2], q[1] / q[2]], dtype=np.float64)

    off = -math.radians(cal["theta_offset_deg"])
    c, s = math.cos(off), math.sin(off)
    xr = cal["marker_mid_robot_x"] + pt_m[0] * c - pt_m[1] * s
    yr = cal["marker_mid_robot_y"] + pt_m[0] * s + pt_m[1] * c
    return np.array([xr, yr], dtype=np.float64)


def solve_affine_from_samples(
    samples: list[tuple[str, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, list[str], list[float]] | None:
    """Solve a stable 2D Affine Marker-Frame -> Robot-Frame transform (stored as 3x3 with H[2]=[0,0,1]).

    Uses cv2.estimateAffine2D (6 DoF: translation, rotation, scale, slight shear) instead of an 8-DoF
    projective homography so small measurement noise can NEVER create crazy trapezoid warps!
    """
    if len(samples) < 3:
        return None
    src = np.array([s[1] for s in samples], dtype=np.float64)
    dst = np.array([s[2] for s in samples], dtype=np.float64)

    if len(samples) >= 5:
        A, inliers = cv2.estimateAffine2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.5, maxIters=2000, confidence=0.995
        )
        # Refit OLS on inliers for lowest RMS
        if A is not None and inliers is not None and int(inliers.sum()) >= 3:
            mask = inliers.ravel().astype(bool)
            A_ref, _ = cv2.estimateAffine2D(src[mask], dst[mask], method=cv2.LMEDS) if int(mask.sum()) == 3 else (None, None)
            if int(mask.sum()) >= 4:
                # Exact linear least squares on inliers
                X = np.hstack([src[mask], np.ones((int(mask.sum()), 1), dtype=np.float64)])
                coef, _, _, _ = np.linalg.lstsq(X, dst[mask], rcond=None)
                A = coef.T
            elif A_ref is not None:
                A = A_ref
    else:
        # Exact linear least squares for 3 or 4 points
        X = np.hstack([src, np.ones((len(samples), 1), dtype=np.float64)])
        coef, _, _, _ = np.linalg.lstsq(X, dst, rcond=None)
        A = coef.T

    if A is None or A.shape != (2, 3):
        return None

    H = np.vstack([A, np.array([[0.0, 0.0, 1.0]], dtype=np.float64)])
    det = float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
    scale_x = float(math.hypot(A[0, 0], A[1, 0]))
    scale_y = float(math.hypot(A[0, 1], A[1, 1]))
    rot_deg = math.degrees(math.atan2(A[1, 0], A[0, 0]))

    if det < 0.78 or det > 1.25 or scale_x < 0.88 or scale_x > 1.12 or scale_y < 0.88 or scale_y > 1.12:
        print(
            f"[AUTOCAL WARN] Affine scartata (fuori range fisico): "
            f"sx={scale_x:.3f}, sy={scale_y:.3f}, det={det:.3f}, rot={rot_deg:+.1f} deg"
        )
        return None

    preds = (A[:, :2] @ src.T).T + A[:, 2]
    errs = [float(np.linalg.norm(p - r)) for p, r in zip(preds, dst)]
    rms = math.sqrt(sum(e * e for e in errs) / len(errs))
    report = [
        f"Affine2D: sx={scale_x:.4f}, sy={scale_y:.4f}, rot={rot_deg:+.2f} deg, det={det:.4f} | "
        f"RMS={rms:.2f} mm ({len(samples)} pts)"
    ]
    return H, report, errs


def _is_calibration_suspicious(cal: dict) -> bool:
    """Check if saved homography_m2r has wild projective distortion or unrealistic scale."""
    H_list = cal.get("homography_m2r")
    if H_list is None:
        return False
    H = np.array(H_list, dtype=np.float64)
    if H.shape != (3, 3):
        return True
    if abs(H[2, 0]) > 1.5e-4 or abs(H[2, 1]) > 1.5e-4:
        return True
    sx = float(math.hypot(H[0, 0], H[1, 0]))
    sy = float(math.hypot(H[0, 1], H[1, 1]))
    return (sx < 0.90 or sx > 1.10 or sy < 0.90 or sy > 1.10)


def _locate_sole_piece(
    grabber: "CameraGrabber",
    cal: dict,
    n_samples: int = 3,
) -> tuple[str, np.ndarray, dict, dict] | None:
    """Scan N fresh frames in HOME and locate the single calibration Rook WITHOUT ResNet-18
    and WITHOUT square-border clipping (median across N frames for sub-mm stability).

    Returns (sq_name, pt_b_real_mm, piece_info, pose) or None if no piece found.
    """
    p4_list, p5_list, p6_list, cam_list, pt_list = [], [], [], [], []
    last_info = None
    last_warped = None
    last_frame = None
    last_method = ""
    first_shot = True
    t0 = time.time()

    while len(pt_list) < n_samples and (time.time() - t0) < 12.0:
        frame = grabber.get_frame(fresh=first_shot)
        first_shot = False
        if frame is None:
            time.sleep(0.1)
            continue
        res = detect_board_pose(frame, cal)
        if res is None:
            time.sleep(0.05)
            continue

        cam = res["cam_center"]
        if cam is not None:
            nadir_uv = (
                IMG_SIDE_PX / 2.0 + float(cam[0]) * _PX_PER_MM_WARP,
                IMG_SIDE_PX / 2.0 - float(cam[1]) * _PX_PER_MM_WARP,
            )
        else:
            nadir_uv = (IMG_SIDE_PX / 2.0, IMG_SIDE_PX / 2.0)

        pinfo = locate_single_piece_fullboard(res["warped_board"], cam_nadir_uv=nadir_uv)
        if pinfo is None:
            time.sleep(0.05)
            continue

        p4_list.append(res["p4"])
        p5_list.append(res["p5"])
        if res["cemetery_b"] is not None:
            p6_list.append(res["cemetery_b"])
        if cam is not None:
            cam_list.append(cam)
        pt_list.append(pinfo["pt_b_mm"])
        last_info = pinfo
        last_warped = res["warped_board"]
        last_frame = frame
        last_method = res.get("board_method", "")
        time.sleep(0.03)

    if not pt_list or last_info is None:
        return None

    p4 = np.median(p4_list, axis=0)
    p5 = np.median(p5_list, axis=0)
    mid = (p4 + p5) / 2.0
    vec = p5 - p4
    theta_rad = math.atan2(vec[1], vec[0])
    p6 = np.median(p6_list, axis=0) if p6_list else None
    cam_med = np.median(cam_list, axis=0) if cam_list else None
    pt_real = np.median(pt_list, axis=0)
    spread = float(np.max(np.linalg.norm(np.array(pt_list) - pt_real, axis=1))) if len(pt_list) > 1 else 0.0

    # Derive nearest square & offset from median pt_real
    col_idx = int(np.clip(round(pt_real[0] / SQUARE_MM + 3.5), 0, 7))
    row_idx = int(np.clip(round(pt_real[1] / SQUARE_MM + 3.5), 0, 7))
    sq_name = f"{'abcdefgh'[col_idx]}{row_idx + 1}"
    pt_sq = square_to_board_mm(sq_name)
    last_info = dict(last_info)
    last_info["sq_name"] = sq_name
    last_info["pt_b_mm"] = pt_real
    last_info["dx_mm"] = float(pt_real[0] - pt_sq[0]) if pt_sq is not None else 0.0
    last_info["dy_mm"] = float(pt_real[1] - pt_sq[1]) if pt_sq is not None else 0.0
    last_info["spread_mm"] = spread
    last_info["warped_bgr"] = last_warped
    last_info["raw_frame"] = last_frame

    pose = {
        "p4": p4,
        "p5": p5,
        "mid_b": mid,
        "theta_b_rad": theta_rad,
        "dist_45_mm": float(np.linalg.norm(vec)),
        "cemetery_b": p6,
        "cam_center": cam_med,
        "cam_nadir_uv": (
            (IMG_SIDE_PX / 2.0 + float(cam_med[0]) * _PX_PER_MM_WARP,
             IMG_SIDE_PX / 2.0 - float(cam_med[1]) * _PX_PER_MM_WARP)
            if cam_med is not None else (IMG_SIDE_PX / 2.0, IMG_SIDE_PX / 2.0)
        ),
        "pieces": {sq_name: last_info},
        "pieces_vis": None,
        "raw_frame": last_frame,
        "warped_board": last_warped,
        "samples": len(pt_list),
        "board_method": last_method,
    }
    return sq_name, pt_real, last_info, pose


def _render_autocal_show_frame(
    raw_frame: np.ndarray | None,
    warped_bgr: np.ndarray | None,
    pose: dict,
    cal: dict,
    step_idx: int = 0,
    max_moves: int = 12,
    target_sq: str | None = None,
    sq_new: str | None = None,
    info_new: dict | None = None,
    err_vec: np.ndarray | None = None,
    err_mm: float | None = None,
    tol_mm: float = 1.5,
    cal_status: str = "",
) -> np.ndarray | None:
    """Build the same 2-panel 'show' window (Board 8x8 + ArUco left | Warped + Piece + Calib HUD right) live during autocal."""
    if raw_frame is None and warped_bgr is None:
        return None

    # Left panel: exact same camera + 8x8 perspective grid + Robot ArUco ID4/5/6 + badges as 'show'
    aruco_vis = None
    if raw_frame is not None:
        aruco_vis, _, _ = build_aruco_debug_view(raw_frame, pose=pose, target_size=IMG_SIDE_PX)

    # Right panel: 800x800 warped board with grid, piece base verification, target error & 3x zoom PiP
    if step_idx == 0 and pose.get("pieces_vis") is not None:
        pvis = pose["pieces_vis"].copy()
    elif warped_bgr is not None:
        pvis = warped_bgr.copy()
    else:
        pvis = np.full((IMG_SIDE_PX, IMG_SIDE_PX, 3), (30, 34, 42), dtype=np.uint8)

    cell_px = IMG_SIDE_PX // 8
    if step_idx > 0 or pose.get("pieces_vis") is None:
        for k in range(1, 8):
            cv2.line(pvis, (k * cell_px, 0), (k * cell_px, IMG_SIDE_PX), (80, 80, 80), 1)
            cv2.line(pvis, (0, k * cell_px), (IMG_SIDE_PX, k * cell_px), (80, 80, 80), 1)
        for c_i, f_ch in enumerate("abcdefgh"):
            cv2.putText(pvis, f_ch, (c_i * cell_px + 42, IMG_SIDE_PX - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        for r_i, r_ch in enumerate("87654321"):
            cv2.putText(pvis, r_ch, (4, r_i * cell_px + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

        cam_nadir_uv = pose.get("cam_nadir_uv", (IMG_SIDE_PX / 2.0, IMG_SIDE_PX / 2.0))
        cv2.drawMarker(
            pvis, (int(round(cam_nadir_uv[0])), int(round(cam_nadir_uv[1]))),
            (255, 220, 0), cv2.MARKER_CROSS, 14, 2,
        )

    if info_new is not None and sq_new:
        n_col = ord(sq_new[0]) - ord("a")
        n_row_img = 7 - (int(sq_new[1]) - 1)
        nx1, ny1 = n_col * cell_px, n_row_img * cell_px
        nx_c, ny_c = int(nx1 + cell_px * 0.5), int(ny1 + cell_px * 0.5)

        if step_idx > 0 and target_sq and err_vec is not None and err_mm is not None:
            # Target square & exact geometric center (blue)
            t_col = ord(target_sq[0]) - ord("a")
            t_row_img = 7 - (int(target_sq[1]) - 1)
            tx1, ty1 = t_col * cell_px, t_row_img * cell_px
            tx_c, ty_c = int(tx1 + cell_px * 0.5), int(ty1 + cell_px * 0.5)
            cv2.rectangle(pvis, (tx1 + 2, ty1 + 2), (tx1 + cell_px - 2, ty1 + cell_px - 2), (255, 160, 0), 2)
            cv2.drawMarker(pvis, (tx_c, ty_c), (255, 160, 0), cv2.MARKER_CROSS, 16, 2)

            if sq_new != target_sq:
                cv2.rectangle(pvis, (nx1 + 2, ny1 + 2), (nx1 + cell_px - 2, ny1 + cell_px - 2), (90, 220, 255), 1)
                cv2.circle(pvis, (nx_c, ny_c), 4, (255, 120, 0), -1)
        else:
            cv2.rectangle(pvis, (nx1 + 2, ny1 + 2), (nx1 + cell_px - 2, ny1 + cell_px - 2), (255, 160, 0), 2)
            cv2.drawMarker(pvis, (nx_c, ny_c), (255, 160, 0), cv2.MARKER_CROSS, 16, 2)

        # Detected piece base (green circle + cross) & raw centroid (yellow) + red error arrow
        bx, by = int(round(info_new["base_uv"][0])), int(round(info_new["base_uv"][1]))
        rx, ry = int(round(info_new["raw_uv"][0])), int(round(info_new["raw_uv"][1]))
        rad = int(round(info_new["radius_px"]))
        cv2.circle(pvis, (rx, ry), 4, (0, 220, 255), -1)
        cv2.circle(pvis, (bx, by), rad, (0, 255, 0), 2)
        cv2.drawMarker(pvis, (bx, by), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        if step_idx > 0 and target_sq and err_vec is not None and err_mm is not None:
            cv2.arrowedLine(pvis, (tx_c, ty_c), (bx, by), (60, 90, 255), 2, cv2.LINE_AA, tipLength=0.25)

        # Cell offset label right on the detected square (same style as 'show')
        off_txt = f"{info_new['dx_mm']:+.1f},{info_new['dy_mm']:+.1f}"
        cv2.putText(pvis, off_txt, (nx1 + 6, ny1 + cell_px - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(pvis, off_txt, (nx1 + 6, ny1 + cell_px - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 150), 1, cv2.LINE_AA)

        # 3x zoomed PiP tucked into the opposite top corner (never covers the piece!)
        zoom_half = 55
        zx1 = max(0, min(IMG_SIDE_PX - 2 * zoom_half, bx - zoom_half))
        zy1 = max(0, min(IMG_SIDE_PX - 2 * zoom_half, by - zoom_half))
        crop_z = pvis[zy1 : zy1 + 2 * zoom_half, zx1 : zx1 + 2 * zoom_half].copy()
        pip_side = 216
        pip_img = cv2.resize(crop_z, (pip_side, pip_side), interpolation=cv2.INTER_LINEAR)
        pip_x = 12 if bx >= IMG_SIDE_PX // 2 else (IMG_SIDE_PX - pip_side - 12)
        pip_y = 26 if by >= IMG_SIDE_PX // 2 else (IMG_SIDE_PX - pip_side - 12)
        cv2.rectangle(pvis, (pip_x - 2, pip_y - 22), (pip_x + pip_side + 2, pip_y + pip_side + 2), (20, 24, 32), -1)
        cv2.rectangle(pvis, (pip_x - 2, pip_y - 22), (pip_x + pip_side + 2, pip_y + pip_side + 2), (100, 220, 140), 1)
        cv2.putText(
            pvis, f"ZOOM 3x {sq_new} (r={info_new['radius_px']*0.3175:.1f}mm)",
            (pip_x + 4, pip_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1, cv2.LINE_AA,
        )
        pvis[pip_y : pip_y + pip_side, pip_x : pip_x + pip_side] = pip_img

    # Compose right panel with matching 66px top HUD (identical height to 'show'!)
    hud_h = 66
    if aruco_vis is not None:
        board_h = max(200, aruco_vis.shape[0] - hud_h)
        right_board = pvis if pvis.shape[0] == board_h else cv2.resize(pvis, (board_h, board_h), interpolation=cv2.INTER_AREA)
        right_panel = np.full((aruco_vis.shape[0], right_board.shape[1], 3), (24, 28, 36), dtype=np.uint8)
        right_panel[hud_h:, :] = right_board
    else:
        right_panel = np.full((IMG_SIDE_PX + hud_h, IMG_SIDE_PX, 3), (24, 28, 36), dtype=np.uint8)
        right_panel[hud_h:, :] = pvis

    if step_idx == 0:
        cal_mode = "Affine/Homography attiva" if cal.get("homography_m2r") is not None else "Rigid default"
        if info_new is not None and sq_new:
            col_lbl = "NERA" if info_new.get("color") == "black" else "BIANCA"
            cell_dist = float(math.hypot(info_new["dx_mm"], info_new["dy_mm"]))
            line1 = f"AutoCal AVVIATA | Pezzo: Torre {col_lbl} su {sq_new} (dist. cella {cell_dist:.1f}mm)"
            line2 = cal_status if cal_status else f"Calib iniziale: {cal_mode} | Avvio automatico..."
        else:
            line1 = "AutoCal LIVE | Carica Torre centrata nelle pinze su e4..."
            line2 = f"Calib iniziale: {cal_mode} | Verde=Base stimata, Giallo=Raw, Blu=Bersaglio"
        col1 = (90, 235, 255)
    else:
        cell_dist = float(math.hypot(info_new["dx_mm"], info_new["dy_mm"])) if info_new else 0.0
        col1 = (80, 240, 110) if (err_mm is not None and err_mm <= tol_mm) else (65, 175, 255)
        line1 = (
            f"AutoCal {step_idx}/{max_moves} | {target_sq}->{sq_new} | "
            f"Err:{err_mm:.2f}mm | Cella {sq_new}:{cell_dist:.2f}mm ({info_new['dx_mm']:+.1f},{info_new['dy_mm']:+.1f})"
        )
        line2 = cal_status if cal_status else (
            f"Err da {target_sq}: dX={err_vec[0]:+.1f}, dY={err_vec[1]:+.1f}mm | spread={info_new.get('spread_mm', 0):.2f}mm"
        )

    cv2.putText(right_panel, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col1, 1, cv2.LINE_AA)
    cv2.putText(right_panel, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (205, 220, 235), 1, cv2.LINE_AA)

    if aruco_vis is not None:
        return np.hstack([aruco_vis, right_panel])
    return right_panel


def _render_autocal_error_chart(
    history: list[dict],
    tol_mm: float,
    out_path: str,
) -> np.ndarray | None:
    """Render & save a crisp convergence chart of placement error across autocal steps."""
    if not history:
        return None

    W, H = 960, 540
    img = np.full((H, W, 3), (18, 22, 30), dtype=np.uint8)

    # Plot margins
    ml, mr, mt, mb = 78, 36, 102, 84
    pw, ph = W - ml - mr, H - mt - mb

    errs = [h["err_mm"] for h in history]
    dxs = [abs(h["dx_err"]) for h in history]
    dys = [abs(h["dy_err"]) for h in history]
    y_max = max(max(errs) * 1.18, tol_mm * 2.5, 4.0)
    # Round y_max nicely up to nearest 1 or 2 mm
    y_max = math.ceil(y_max)

    def x_px(i: int) -> int:
        if len(history) == 1:
            return ml + pw // 2
        return int(round(ml + (i / float(len(history) - 1)) * pw))

    def y_px(val: float) -> int:
        v = max(0.0, min(y_max, val))
        return int(round(mt + ph - (v / y_max) * ph))

    # Plot frame & horizontal gridlines
    cv2.rectangle(img, (ml, mt), (ml + pw, mt + ph), (30, 36, 48), -1)
    n_ticks = 5
    for t in range(n_ticks + 1):
        val = y_max * t / n_ticks
        yy = y_px(val)
        cv2.line(img, (ml, yy), (ml + pw, yy), (48, 56, 72), 1)
        cv2.putText(img, f"{val:.1f}", (ml - 54, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 185, 200), 1, cv2.LINE_AA)

    cv2.putText(img, "Errore (mm)", (12, mt - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 205, 220), 1, cv2.LINE_AA)

    # Tolerance threshold dashed green line
    yt = y_px(tol_mm)
    for x in range(ml, ml + pw, 14):
        cv2.line(img, (x, yt), (min(x + 8, ml + pw), yt), (70, 220, 100), 2)
    cv2.putText(img, f"Target <= {tol_mm:.1f} mm", (ml + pw - 165, max(mt + 18, yt - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 235, 120), 1, cv2.LINE_AA)

    # Secondary lines: |dX| (yellow) and |dY| (magenta)
    if len(history) >= 2:
        pts_dx = np.array([[x_px(i), y_px(dxs[i])] for i in range(len(history))], dtype=np.int32)
        pts_dy = np.array([[x_px(i), y_px(dys[i])] for i in range(len(history))], dtype=np.int32)
        cv2.polylines(img, [pts_dx], False, (0, 195, 220), 1, cv2.LINE_AA)
        cv2.polylines(img, [pts_dy], False, (205, 105, 235), 1, cv2.LINE_AA)

        # Main total error curve (bright cyan/orange)
        pts_err = np.array([[x_px(i), y_px(errs[i])] for i in range(len(history))], dtype=np.int32)
        cv2.polylines(img, [pts_err], False, (250, 195, 65), 3, cv2.LINE_AA)

    # Data points + labels
    for i, item in enumerate(history):
        px = x_px(i)
        py = y_px(item["err_mm"])
        dot_col = (80, 240, 110) if item["err_mm"] <= tol_mm else (60, 130, 255)
        cv2.circle(img, (px, py), 6, dot_col, -1)
        cv2.circle(img, (px, py), 7, (245, 245, 245), 1)

        lbl = f"{item['err_mm']:.1f}"
        cv2.putText(img, lbl, (px - 16, max(mt + 16, py - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, dot_col, 1, cv2.LINE_AA)

        # X-axis tick & square name
        cv2.line(img, (px, mt + ph), (px, mt + ph + 6), (130, 145, 165), 1)
        cv2.putText(img, f"#{item['step']}", (px - 10, mt + ph + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 200, 215), 1, cv2.LINE_AA)
        cv2.putText(img, item["target_sq"], (px - 10, mt + ph + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)

    cv2.rectangle(img, (ml, mt), (ml + pw, mt + ph), (90, 105, 130), 1)

    # Title & summary header
    first_e, last_e = errs[0], errs[-1]
    tail_avg = float(np.mean(errs[-min(3, len(errs)):]))
    improv = ((first_e - last_e) / max(first_e, 1e-6)) * 100.0
    cv2.putText(img, "ChessBot AutoCal - Andamento Errore di Posizionamento",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (245, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"Inizio: {first_e:.2f} mm -> Fine: {last_e:.2f} mm ({improv:+.0f}%) | "
        f"Media ultimi {min(3, len(errs))}: {tail_avg:.2f} mm | Min: {min(errs):.2f} mm",
        (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 235, 160) if last_e <= first_e else (80, 170, 255), 1, cv2.LINE_AA,
    )

    # Legend at bottom
    ly = H - 16
    cv2.line(img, (ml, ly - 4), (ml + 26, ly - 4), (250, 195, 65), 3)
    cv2.putText(img, "Errore totale (mm)", (ml + 34, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (250, 195, 65), 1, cv2.LINE_AA)
    cv2.line(img, (ml + 205, ly - 4), (ml + 231, ly - 4), (0, 195, 220), 2)
    cv2.putText(img, "|dX| (mm)", (ml + 239, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 195, 220), 1, cv2.LINE_AA)
    cv2.line(img, (ml + 345, ly - 4), (ml + 371, ly - 4), (205, 105, 235), 2)
    cv2.putText(img, "|dY| (mm)", (ml + 379, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (205, 105, 235), 1, cv2.LINE_AA)
    cv2.putText(img, "Premi un tasto qualsiasi per chiudere", (W - 300, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 165, 185), 1, cv2.LINE_AA)

    try:
        cv2.imwrite(out_path, img)
        print(f"[AUTOCAL] Grafico andamento errore salvato in: {out_path}")
    except Exception as exc:
        print(f"[AUTOCAL WARN] Impossibile salvare grafico PNG: {exc}")
    return img


def run_autocalibration(
    grabber: "CameraGrabber",
    robot: "RobotSerial",
    cal: dict,
    tol_mm: float = 1.5,
    max_moves: int = 12,
    required_consecutive: int = 3,
    hand_load: bool = False,
) -> dict | None:
    """Closed-loop visual self-calibration (Affine 2D, full-board single-piece locator, warm-up filtering)."""
    print("\n================ AUTOCALIBRAZIONE VISIVA (AFFINE 2D) ================")
    print(f"  Parametri: Z_pick/place={AUTOCAL_Z_PICK_MM:.0f} mm | Z_safe={AUTOCAL_Z_SAFE_MM:.0f} mm | "
          f"Servo open={AUTOCAL_SERVO_OPEN:.0f} deg / close={AUTOCAL_SERVO_CLOSE:.0f} deg")
    print(f"  Target convergenza: errore <= {tol_mm:.1f} mm per {required_consecutive} mosse consecutive (max {max_moves} mosse).")
    print("  Assicurati che sulla scacchiera ci sia SOLO 1 Torre (e premi Ctrl+C in qualsiasi momento per fermare).")

    # 0. Se la vecchia matrice salvata ha distorsioni assurde (es. scala < 0.90 o trapezio), resettala prima di partire!
    if _is_calibration_suspicious(cal):
        print("[AUTOCAL] Vecchia calibrazione distorta rilevata -> reset automatico ai default puliti 1:1.")
        cal["homography_m2r"] = None
        cal["marker_mid_robot_x"] = DEFAULT_CALIB["marker_mid_robot_x"]
        cal["marker_mid_robot_y"] = DEFAULT_CALIB["marker_mid_robot_y"]
        cal["theta_offset_deg"] = 0.0

    # 1. Controlla stato attuale: se HomeZ è già calibrato, si fida e fa solo homexy (evita di ritoccare G34!)
    print("\n[AUTOCAL] 1) Verifica homing XY/Z e posizionamento pinza in sicurezza...")
    robot.send(f"s{AUTOCAL_SERVO_OPEN:.0f}", timeout_s=5.0)
    time.sleep(AUTOCAL_SERVO_WAIT_S)
    status_lines = robot.send("pos", timeout_s=5.0)
    already_homed_z = any("[HomeZ:OK]" in l for l in status_lines)
    if already_homed_z:
        print("[AUTOCAL] Asse Z già calibrato ([HomeZ:OK]) -> mi fido della prima calibrazione, faccio solo homexy.")
        robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)
        resp_h = robot.send("homexy", timeout_s=45.0)
        if not any("HOME_XY_OK" in l for l in resp_h) and not robot.dry_run:
            print("[AUTOCAL ERR] Homing XY non completato! Annullo per sicurezza.")
            return None
    else:
        resp_h = robot.send("homing", timeout_s=45.0)
        if (not any("HOME_XY_OK" in l for l in resp_h) or not any("HOME_Z_OK" in l for l in resp_h)) and not robot.dry_run:
            print("[AUTOCAL ERR] Homing XY o Z non completato! Annullo per sicurezza.")
            return None
    robot.cur_x = 0.0
    robot.cur_y = 0.0
    robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)

    # 2. Rilevamento automatico (o caricamento a mano se richiesto con 'autocal hand')
    show_win_open = False
    if not hand_load:
        print("\n[AUTOCAL] 2) Ricerca automatica posizione e colore del pezzo sulla scacchiera...")
        found_init = _locate_sole_piece(grabber, cal, n_samples=3)
        if found_init is None:
            print("[AUTOCAL ERR] Nessun pezzo trovato sulla scacchiera (o griglia/ID4-ID5 non agganciati). Metti 1 Torre sulla scacchiera o usa 'show'.")
            return None
        sq_cur, pt_b_cur, info_init, pose = found_init
        piece_color = info_init.get("color", "black")
        is_black_piece = (piece_color == "black")
        col_ita = "NERO" if is_black_piece else "BIANCO"
        cell_dist_0 = float(math.hypot(info_init.get("dx_mm", 0.0), info_init.get("dy_mm", 0.0)))
        print(
            f"[AUTOCAL] Pezzo rilevato automaticamente: {col_ita} (L={info_init.get('piece_L_score', 0):.1f} vs soglia {info_init.get('thr_L', 0):.1f}) su {sq_cur} | "
            f"Posizione Board=({pt_b_cur[0]:+.1f}, {pt_b_cur[1]:+.1f}) mm | "
            f"Dist. centro {sq_cur}={cell_dist_0:.2f} mm (dx={info_init['dx_mm']:+.1f}, dy={info_init['dy_mm']:+.1f})"
        )
        init_show = _render_autocal_show_frame(
            info_init.get("raw_frame"), info_init.get("warped_bgr"), pose, cal,
            step_idx=0, max_moves=max_moves, sq_new=sq_cur, info_new=info_init,
        )
        if init_show is not None:
            cv2.imshow(SHOW_WIN_NAME, init_show)
            cv2.waitKey(1)
            show_win_open = True
        robot.ui_pump = lambda: cv2.waitKey(1)
        holding_piece = False
    else:
        print("\n[AUTOCAL] 2) Modalità 'hand': primo aggancio scacchiera e caricamento centrato nelle pinze...")
        pose = scan_average_pose(grabber, cal, n_samples=3, timeout_s=10.0)
        if pose is None:
            print("[AUTOCAL ERR] Impossibile agganciare griglia 8x8 + ID4/ID5. Usa 'show' per verificare.")
            return None

        init_show = _render_autocal_show_frame(
            pose.get("raw_frame"), pose.get("warped_board"), pose, cal, step_idx=0, max_moves=max_moves,
        )
        if init_show is not None:
            cv2.imshow(SHOW_WIN_NAME, init_show)
            cv2.waitKey(1)
            show_win_open = True
        robot.ui_pump = lambda: cv2.waitKey(1)

        e4_b = square_to_board_mm("e4")
        assert e4_b is not None
        load_r = board_to_robot_mm(e4_b, pose, cal)
        robot.send(f"s{AUTOCAL_SERVO_OPEN:.0f}", timeout_s=5.0)
        robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)
        resp_load = robot.send(f"{load_r[0]:.2f},{load_r[1]:.2f}", timeout_s=20.0)
        if any(l.startswith(("Errore", "[BLOCCATO]")) for l in resp_load):
            print("[AUTOCAL ERR] Impossibile raggiungere e4 per il caricamento iniziale.")
            robot.send("home", timeout_s=20.0)
            robot.ui_pump = None
            if show_win_open:
                try:
                    cv2.destroyWindow(SHOW_WIN_NAME)
                except Exception:
                    pass
            return None
        robot.cur_x, robot.cur_y = float(load_r[0]), float(load_r[1])
        robot.send(f"z{AUTOCAL_Z_PICK_MM:.0f}", timeout_s=15.0)

        print("\n  >>> POSIZIONA LA TORRE BEN CENTRATA AL CENTRO DELLE PINZE (non sulla punta!) <<<")
        col_ans = input("  Colore della Torre [Invio = NERA (caselle bianche) | b = BIANCA (caselle scure)]: ").strip().lower()
        is_white_piece = col_ans.startswith("b") or col_ans.startswith("w")
        is_black_piece = not is_white_piece

        robot.send(f"s{AUTOCAL_SERVO_CLOSE:.0f}", timeout_s=5.0)
        time.sleep(AUTOCAL_SERVO_WAIT_S)
        robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)
        holding_piece = True
        sq_cur = "e4"
        pt_b_cur = e4_b.copy()

    # Sceglie caselle ad alto contrasto: pezzo NERO -> solo caselle BIANCHE; pezzo BIANCO -> solo caselle SCURE!
    if is_black_piece:
        print("[AUTOCAL] Pezzo NERO -> uso SOLO caselle BIANCHE per massimo contrasto visivo.")
        candidate_squares = [
            "c2", "g2", "f7", "b7",
            "b1", "g8", "a8", "e4",
            "c6", "f3", "d7", "h1",
            "a4", "h5", "e2", "d5",
        ]
    else:
        print("[AUTOCAL] Pezzo BIANCO -> uso SOLO caselle SCURE per massimo contrasto visivo.")
        candidate_squares = [
            "b2", "f2", "g7", "c7",
            "a1", "g1", "h8", "b8",
            "d4", "e5", "c3", "f6",
            "a5", "h4", "d2", "e7",
        ]
    targets = list(candidate_squares)

    # Ogni campione salva (label, pt_m_real, cmd_r, is_clean)
    all_samples: list[tuple[str, np.ndarray, np.ndarray, bool]] = []
    err_history: list[dict] = []
    last_err_mm = 0.0
    consecutive_ok = 0

    try:
        for step_idx in range(1, max_moves + 1):
            target_sq = targets[(step_idx - 1) % len(targets)]
            if not holding_piece and target_sq == sq_cur:
                target_sq = targets[step_idx % len(targets)]
            pt_b_target = square_to_board_mm(target_sq)
            assert pt_b_target is not None

            place_r = board_to_robot_mm(pt_b_target, pose, cal)
            if holding_piece:
                print(f"\n[AUTOCAL {step_idx}/{max_moves}] Prima posa (Torre già centrata nelle pinze) -> {target_sq}")
                print(f"  Place Robot XY: ({place_r[0]:+.2f}, {place_r[1]:+.2f}) mm")
                pick_r = np.array([robot.cur_x, robot.cur_y], dtype=np.float64)
            else:
                pick_r = board_to_robot_mm(pt_b_cur, pose, cal)
                print(f"\n[AUTOCAL {step_idx}/{max_moves}] Sposto Torre: {sq_cur} -> {target_sq}")
                print(f"  Pick  Robot XY: ({pick_r[0]:+.2f}, {pick_r[1]:+.2f}) mm")
                print(f"  Place Robot XY: ({place_r[0]:+.2f}, {place_r[1]:+.2f}) mm")

                # --- PICK ---
                robot.send(f"s{AUTOCAL_SERVO_OPEN:.0f}", timeout_s=5.0)
                robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)
                resp_pick = robot.send(f"{pick_r[0]:.2f},{pick_r[1]:.2f}", timeout_s=20.0)
                if any(l.startswith(("Errore", "[BLOCCATO]")) for l in resp_pick):
                    print("[AUTOCAL ERR] Posizione di presa non raggiungibile -> torno in home e mi fermo.")
                    robot.send("home", timeout_s=20.0)
                    break
                robot.cur_x, robot.cur_y = float(pick_r[0]), float(pick_r[1])

                robot.send(f"z{AUTOCAL_Z_PICK_MM:.0f}", timeout_s=15.0)
                robot.send(f"s{AUTOCAL_SERVO_CLOSE:.0f}", timeout_s=5.0)
                time.sleep(AUTOCAL_SERVO_WAIT_S)
                robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)

            # --- PLACE ---
            resp_place = robot.send(f"{place_r[0]:.2f},{place_r[1]:.2f}", timeout_s=20.0)
            if any(l.startswith(("Errore", "[BLOCCATO]")) for l in resp_place):
                print(f"[AUTOCAL WARN] Bersaglio {target_sq} fuori portata: riporto il pezzo su {sq_cur} e salto.")
                robot.send(f"{pick_r[0]:.2f},{pick_r[1]:.2f}", timeout_s=20.0)
                robot.send(f"z{AUTOCAL_Z_PLACE_MM:.0f}", timeout_s=15.0)
                robot.send(f"s{AUTOCAL_SERVO_OPEN:.0f}", timeout_s=5.0)
                time.sleep(AUTOCAL_SERVO_WAIT_S)
                robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)
                holding_piece = False
                resp_h_err = robot.send("home", timeout_s=20.0)
                if any("[HOME_PERSO]" in l for l in resp_h_err):
                    robot.wait_for_home_xy()
                robot.cur_x, robot.cur_y = 0.0, 0.0
                continue
            robot.cur_x, robot.cur_y = float(place_r[0]), float(place_r[1])

            robot.send(f"z{AUTOCAL_Z_PLACE_MM:.0f}", timeout_s=15.0)
            robot.send(f"s{AUTOCAL_SERVO_OPEN:.0f}", timeout_s=5.0)
            time.sleep(AUTOCAL_SERVO_WAIT_S)
            robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)
            was_hand_loaded = holding_piece
            holding_piece = False

            # --- RETURN HOME & VERIFY ENDSTOP G35 ---
            resp_home = robot.send("home", timeout_s=20.0)
            home_lost = (
                not robot.dry_run
                and (
                    any("[HOME_PERSO]" in l for l in resp_home)
                    or not any(k in l for l in resp_home for k in ("confermato", "riallineato", "HOME_XY_OK"))
                )
            )
            if home_lost:
                print(
                    f"\n[AUTOCAL STOP] Home XY PERSO dopo {target_sq} (G35 non cliccato nemmeno dopo il creep)!"
                )
                print("  -> Scarto questo ultimo movimento, salvo la calibrazione sui punti buoni raccolti finora e interrompo la run.")
                clean_only = [(lbl, pm, pr) for lbl, pm, pr, ok in all_samples if ok]
                fit_samples = clean_only if len(clean_only) >= 3 else [(lbl, pm, pr) for lbl, pm, pr, _ in all_samples]
                if len(fit_samples) >= 3:
                    solved = solve_affine_from_samples(fit_samples)
                    if solved is not None:
                        H_new, report, _ = solved
                        cal["homography_m2r"] = H_new.tolist()
                        save_calibration(cal)
                        print("  [AUTOCAL] Calibrazione finale salvata -> " + report[0])
                elif len(all_samples) >= 1:
                    save_calibration(cal)
                    print(f"  [AUTOCAL] Salvato lo shift traslazionale dai {len(all_samples)} punti raccolti.")
                else:
                    print("  [AUTOCAL] Nessun punto valido ancora raccolto prima della perdita home.")
                print("  -> Rimetti con calma la testa su G35 e rilancia 'autocal' per ripartire da qui.")
                break

            robot.cur_x, robot.cur_y = 0.0, 0.0

            if robot.dry_run:
                print("  [DRY-RUN] Simulazione completata per questo passo.")
                sq_cur, pt_b_cur = target_sq, pt_b_target
                continue

            found_new = _locate_sole_piece(grabber, cal, n_samples=3)
            if found_new is None:
                print("[AUTOCAL ERR] Non vedo più la Torre dopo la posa (caduta o fuori scacchiera?) -> STOP di sicurezza.")
                break

            sq_new, pt_b_new, info_new, pose_new = found_new
            pose = pose_new
            if not was_hand_loaded:
                moved_mm = float(np.linalg.norm(pt_b_new - pt_b_cur))
                if moved_mm < 10.0:
                    print(f"[AUTOCAL ERR] Presa mancata! La Torre è rimasta su {sq_new} (spostamento {moved_mm:.1f} mm) -> STOP.")
                    break

            err_vec = pt_b_new - pt_b_target
            err_mm = float(np.linalg.norm(err_vec))
            spread_mm = float(info_new.get("spread_mm", 0.0))
            cell_dx = float(info_new.get("dx_mm", 0.0))
            cell_dy = float(info_new.get("dy_mm", 0.0))
            cell_dist = float(math.hypot(cell_dx, cell_dy))
            print(
                f"  -> Risultato su {target_sq}: rilevata in {sq_new} | "
                f"Dist. centro cella {sq_new} = {cell_dist:.2f} mm (dx={cell_dx:+.1f}, dy={cell_dy:+.1f}) | "
                f"ERRORE da {target_sq} = {err_mm:.2f} mm (dX={err_vec[0]:+.1f}, dY={err_vec[1]:+.1f}) | "
                f"spread={spread_mm:.2f} mm"
            )

            err_history.append({
                "step": step_idx,
                "target_sq": target_sq,
                "sq_new": sq_new,
                "err_mm": err_mm,
                "dx_err": float(err_vec[0]),
                "dy_err": float(err_vec[1]),
                "cell_dist": cell_dist,
            })

            # Il passo 1 (se caricato a mano) è pulito al 100%; in modalità automatica è pulito se l'errore è <= 3.5mm
            # o se la presa precedente era già ben centrata (last_err_mm <= 4.5 mm)
            pick_was_clean = was_hand_loaded or (step_idx > 1 and last_err_mm <= 4.5) or (err_mm <= 3.5)
            pt_m_real = board_to_marker_mm(pt_b_new, pose)
            cmd_r = np.array([place_r[0], place_r[1]], dtype=np.float64)
            all_samples.append((target_sq, pt_m_real, cmd_r, pick_was_clean))

            last_err_mm = err_mm
            sq_cur, pt_b_cur = sq_new, pt_b_new

            # Seleziona campioni per il fit: se abbiamo >= 4 campioni puliti, usa solo quelli puliti!
            clean_only = [(lbl, pm, pr) for lbl, pm, pr, ok in all_samples if ok]
            fit_samples = clean_only if len(clean_only) >= 4 else [(lbl, pm, pr) for lbl, pm, pr, _ in all_samples]

            cal_status_txt = ""
            if len(fit_samples) < 3:
                # Correzione traslazionale piena al 100% dopo la posa centrata a mano (elimina subito l'offset iniziale!)
                gain = 1.0 if was_hand_loaded else 0.85
                pred_real_r = board_to_robot_mm(pt_b_new, pose, cal)
                shift_x = gain * (cmd_r[0] - pred_real_r[0])
                shift_y = gain * (cmd_r[1] - pred_real_r[1])
                if cal.get("homography_m2r") is not None:
                    T = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float64)
                    cal["homography_m2r"] = (T @ np.array(cal["homography_m2r"], dtype=np.float64)).tolist()
                else:
                    cal["marker_mid_robot_x"] = round(cal["marker_mid_robot_x"] + shift_x, 3)
                    cal["marker_mid_robot_y"] = round(cal["marker_mid_robot_y"] + shift_y, 3)
                cal_status_txt = f"Calib Shift ({len(fit_samples)}/3): ({shift_x:+.1f},{shift_y:+.1f})mm | spread={spread_mm:.2f}mm"
                print(f"  [AUTOCAL] Correzione immediata ({len(fit_samples)}/3): shift ({shift_x:+.2f}, {shift_y:+.2f}) mm")
            else:
                solved = solve_affine_from_samples(fit_samples)
                if solved is not None:
                    H_new, report, _ = solved
                    cal["homography_m2r"] = H_new.tolist()
                    save_calibration(cal)
                    tag = "puliti" if len(clean_only) >= 4 else "tutti"
                    cal_status_txt = f"Calib ({tag}): {report[0]}"
                    print(f"  [AUTOCAL] Mappa aggiornata ({tag}) -> " + report[0])

            # Verifica convergenza (solo dopo che l'Affine 2D è attiva su >= 4 punti)
            converged = False
            if len(fit_samples) >= 4:
                if err_mm <= tol_mm:
                    consecutive_ok += 1
                    print(f"  [AUTOCAL] Precisione OK! ({consecutive_ok}/{required_consecutive} consecutive <= {tol_mm:.1f} mm)")
                    cal_status_txt += f" | OK {consecutive_ok}/{required_consecutive}"
                    if consecutive_ok >= required_consecutive:
                        converged = True
                else:
                    consecutive_ok = 0

            # Aggiorna live la finestra 'show' con foto fresca, ArUco, griglia, centro pezzo e calibrazione aggiornata!
            show_frame = _render_autocal_show_frame(
                info_new.get("raw_frame"),
                info_new.get("warped_bgr"),
                pose,
                cal,
                step_idx=step_idx,
                max_moves=max_moves,
                target_sq=target_sq,
                sq_new=sq_new,
                info_new=info_new,
                err_vec=err_vec,
                err_mm=err_mm,
                tol_mm=tol_mm,
                cal_status=cal_status_txt,
            )
            if show_frame is not None:
                cv2.imshow(SHOW_WIN_NAME, show_frame)
                cv2.waitKey(1)
                show_win_open = True

            if converged:
                print("\n=== AUTOCALIBRAZIONE CONVERGITA CON SUCCESSO! ===")
                break

    except KeyboardInterrupt:
        print("\n[AUTOCAL] Interrotta dall'utente (Ctrl+C): metto il braccio in sicurezza...")
        robot.send(f"s{AUTOCAL_SERVO_OPEN:.0f}", timeout_s=5.0)
        robot.send(f"z{AUTOCAL_Z_SAFE_MM:.0f}", timeout_s=15.0)
        robot.send("home", timeout_s=20.0)
        robot.cur_x, robot.cur_y = 0.0, 0.0
    finally:
        robot.ui_pump = None

    robot.send("soff", timeout_s=5.0)
    if len(all_samples) >= 3:
        save_calibration(cal)
        print_pose_summary(pose, cal)
    if err_history:
        chart_path = os.path.join(BASE_DIR, "autocal_error_history.png")
        chart_img = _render_autocal_error_chart(err_history, tol_mm, chart_path)
        if chart_img is not None:
            chart_win = "ChessBot AutoCal - Grafico Andamento Errore"
            print("[AUTOCAL] Mostro il grafico dell'andamento errore insieme a 'show' (premi un tasto sulle finestre per chiudere)...")
            cv2.imshow(chart_win, chart_img)
            cv2.waitKey(0)
            cv2.destroyWindow(chart_win)
    if show_win_open:
        try:
            cv2.destroyWindow(SHOW_WIN_NAME)
        except Exception:
            pass
    print("======================================================================\n")
    return pose


def solve_homography_calibration(cal_pts: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[str]] | None:
    """
    Solve 3x3 Marker-Frame -> Robot-Frame homography from >=4 recorded squares.
    cal_pts: square -> (pt_marker_mm, pt_robot_mm)
    """
    if len(cal_pts) < 4:
        return None
    names = sorted(cal_pts.keys())
    src = np.array([cal_pts[k][0] for k in names], dtype=np.float64)
    dst = np.array([cal_pts[k][1] for k in names], dtype=np.float64)

    if len(names) == 4:
        H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    else:
        H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        return None

    # Sanity check: Jacobian determinant at board center should be close to +1 (0.75..1.30)
    c_m = src.mean(axis=0)
    eps = 1.0
    def apply_h(pt: np.ndarray) -> np.ndarray:
        q = H @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
        return np.array([q[0] / q[2], q[1] / q[2]], dtype=np.float64)

    jx = apply_h(c_m + np.array([eps, 0.0])) - apply_h(c_m)
    jy = apply_h(c_m + np.array([0.0, eps])) - apply_h(c_m)
    det = float(jx[0] * jy[1] - jx[1] * jy[0])
    scale_x = float(np.linalg.norm(jx))
    scale_y = float(np.linalg.norm(jy))
    if det < 0.70 or det > 1.35:
        print(f"[ERR] Calibration geometry looks invalid (det={det:.3f}, sx={scale_x:.3f}, sy={scale_y:.3f}).")
        print("      Make sure you jogged to the RIGHT square for each 'set <sq>'! Use 'calreset' to retry.")
        return None

    report = [f"Scale X={scale_x:.4f}, Scale Y={scale_y:.4f}, det={det:.4f}"]
    errs = []
    for k, pm, pr in zip(names, src, dst):
        pred = apply_h(pm)
        err = float(np.linalg.norm(pred - pr))
        errs.append(err)
        report.append(f"  {k}: marker=({pm[0]:+6.1f},{pm[1]:+6.1f}) -> robot=({pr[0]:+6.1f},{pr[1]:+6.1f}) | fit err={err:.2f} mm")
    report.append(f"RMS fit error across {len(names)} points: {math.sqrt(sum(e*e for e in errs)/len(errs)):.2f} mm")
    return H, report


class CameraGrabber:
    """Fetches guaranteed-fresh camera frames (on-demand HTTP /capture or auto-reconnecting stream)."""

    def __init__(self, source_raw: str):
        self.source, self.is_capture = parse_source(source_raw)
        self.lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.running = False
        self.thread: threading.Thread | None = None
        self.cap = None

    def _fetch_capture_once(self, timeout: float = 4.0) -> np.ndarray | None:
        try:
            req = urllib.request.Request(
                str(self.source),
                headers={"Cache-Control": "no-cache", "Connection": "close"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = np.frombuffer(resp.read(), dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def start(self) -> bool:
        if self.is_capture:
            # Verify connectivity immediately with one test snapshot
            frame = self._fetch_capture_once(timeout=5.0)
            if frame is None:
                print(f"[ERR] Cannot fetch snapshot from ESP32-CAM: {self.source}")
                print("      Verify IP/Wi-Fi and close any browser tab streaming from ESP32-CAM.")
                return False
            with self.lock:
                self.latest_frame = frame
            print(f"[CAM] Connected in on-demand /capture mode ({frame.shape[1]}x{frame.shape[0]}): {self.source}")
            self.running = True
            return True

        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            print(f"[ERR] Cannot open camera source: {self.source}")
            print("      Close any open browser tab streaming from ESP32-CAM.")
            return False
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def _loop(self) -> None:
        fail_count = 0
        while self.running:
            ret, frame = self.cap.read() if self.cap is not None else (False, None)
            if not ret or frame is None:
                fail_count += 1
                if fail_count >= 10:
                    if self.cap is not None:
                        self.cap.release()
                    time.sleep(0.3)
                    self.cap = cv2.VideoCapture(self.source)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    fail_count = 0
                else:
                    time.sleep(0.05)
                continue
            fail_count = 0
            with self.lock:
                self.latest_frame = frame

    def get_frame(self, fresh: bool = False) -> np.ndarray | None:
        if self.is_capture:
            # Flush 1 buffered frame from ESP32-CAM double-buffer (fb_count=2) when fresh=True
            if fresh:
                self._fetch_capture_once(timeout=3.0)
            for attempt in range(3):
                frame = self._fetch_capture_once(timeout=4.0)
                if frame is not None:
                    with self.lock:
                        self.latest_frame = frame
                    return frame.copy()
                time.sleep(0.15 * (attempt + 1))
            return None

        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()


def scan_average_pose(
    grabber: CameraGrabber,
    cal: dict,
    n_samples: int = 5,
    timeout_s: float = 12.0,
) -> dict | None:
    """Average N clean detections of chessboard + robot ArUco ID 4,5 (+ optional ID 6) and locate all pieces."""
    p4_list, p5_list, p6_list, cam_list = [], [], [], []
    last_warped = None
    last_frame = None
    last_method = ""
    first_shot = True
    t0 = time.time()
    while len(p4_list) < n_samples and (time.time() - t0) < timeout_s:
        frame = grabber.get_frame(fresh=first_shot)
        first_shot = False
        if frame is None:
            time.sleep(0.1)
            continue
        res = detect_board_pose(frame, cal)
        if res is not None:
            p4_list.append(res["p4"])
            p5_list.append(res["p5"])
            last_warped = res["warped_board"]
            last_frame = frame
            last_method = res.get("board_method", "")
            if res["cemetery_b"] is not None:
                p6_list.append(res["cemetery_b"])
            if res["cam_center"] is not None:
                cam_list.append(res["cam_center"])
        time.sleep(0.03)

    if not p4_list:
        return None

    p4 = np.median(p4_list, axis=0)
    p5 = np.median(p5_list, axis=0)
    mid = (p4 + p5) / 2.0
    vec = p5 - p4
    theta_rad = math.atan2(vec[1], vec[0])
    p6 = np.median(p6_list, axis=0) if p6_list else None
    cam = np.median(cam_list, axis=0) if cam_list else None

    # Convert camera 3D nadir (Cx, Cy in Board mm) to warped 800x800 pixel coordinates
    if cam is not None:
        cam_nadir_uv = (
            IMG_SIDE_PX / 2.0 + float(cam[0]) * _PX_PER_MM_WARP,
            IMG_SIDE_PX / 2.0 - float(cam[1]) * _PX_PER_MM_WARP,
        )
    else:
        cam_nadir_uv = (IMG_SIDE_PX / 2.0, IMG_SIDE_PX / 2.0)

    pieces: dict[str, dict] = {}
    pieces_vis = None
    if last_warped is not None:
        pieces, pieces_vis = locate_all_pieces(last_warped, cam_nadir_uv=cam_nadir_uv)

    return {
        "p4": p4,
        "p5": p5,
        "mid_b": mid,
        "theta_b_rad": theta_rad,
        "dist_45_mm": float(np.linalg.norm(vec)),
        "cemetery_b": p6,
        "cam_center": cam,
        "cam_nadir_uv": cam_nadir_uv,
        "pieces": pieces,
        "pieces_vis": pieces_vis,
        "raw_frame": last_frame,
        "warped_board": last_warped,
        "samples": len(p4_list),
        "board_method": last_method,
    }


def _draw_8x8_grid_overlay(vis: np.ndarray, quad_a8_h8_h1_a1: np.ndarray) -> None:
    """Draw exact perspective 8x8 chessboard grid & corner labels on raw camera image."""
    src_grid = np.array([[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_grid, quad_a8_h8_h1_a1.astype(np.float32))

    # Draw 9 vertical + 9 horizontal perspective grid lines
    for k in range(9):
        thick = 3 if k in (0, 8) else 1
        col = (0, 255, 80) if k in (0, 8) else (0, 210, 110)
        pts_h = np.array([[[0.0, float(k)]], [[8.0, float(k)]]], dtype=np.float32)
        p_h = cv2.perspectiveTransform(pts_h, H).reshape(2, 2).astype(int)
        cv2.line(vis, tuple(p_h[0]), tuple(p_h[1]), col, thick, cv2.LINE_AA)

        pts_v = np.array([[[float(k), 0.0]], [[float(k), 8.0]]], dtype=np.float32)
        p_v = cv2.perspectiveTransform(pts_v, H).reshape(2, 2).astype(int)
        cv2.line(vis, tuple(p_v[0]), tuple(p_v[1]), col, thick, cv2.LINE_AA)

    for label, pt in zip(("a8", "h8", "h1", "a1"), quad_a8_h8_h1_a1):
        px, py = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(vis, (px, py), 6, (0, 255, 80), -1)
        cv2.putText(vis, label, (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, label, (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (90, 255, 130), 2, cv2.LINE_AA)


def build_aruco_debug_view(
    frame: np.ndarray,
    pose: dict | None = None,
    target_size: int = IMG_SIDE_PX,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict | None]:
    """Build an annotated camera view highlighting detected 8x8 board grid + robot ArUco ID 4,5 (+ ID 6)."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    corners, ids, _ = DETECTOR.detectMarkers(vis)

    marker_map: dict[int, np.ndarray] = {}
    if ids is not None:
        for c, mid in zip(corners, ids.flatten()):
            marker_map[int(mid)] = c[0]

    p4_px = marker_map[4].mean(axis=0) if 4 in marker_map else None
    p5_px = marker_map[5].mean(axis=0) if 5 in marker_map else None

    board_info = detect_chessboard_quad(frame, p4_px=p4_px, p5_px=p5_px)
    if board_info is not None:
        _draw_8x8_grid_overlay(vis, board_info["corners"])

    labels = {
        4: ("ID4 RobL", (255, 220, 0)),
        5: ("ID5 RobR", (255, 220, 0)),
        6: ("ID6 Cem",  (230, 80, 230)),
    }

    # Draw robot & cemetery ArUco markers (ID 4, 5, 6) directly on raw camera frame
    for mid, pts in marker_map.items():
        if mid not in labels:
            continue
        pts_i = pts.astype(np.int32).reshape((-1, 1, 2))
        tag, color = labels[mid]
        cv2.polylines(vis, [pts_i], True, color, 3, cv2.LINE_AA)
        ctr = pts.mean(axis=0).astype(int)
        cv2.circle(vis, (int(ctr[0]), int(ctr[1])), 5, color, -1)
        c0 = pts[0].astype(int)
        cv2.circle(vis, (int(c0[0]), int(c0[1])), 4, (0, 0, 255), -1)
        cv2.putText(
            vis, tag, (int(ctr[0]) - 36, max(24, int(ctr[1]) - 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4, cv2.LINE_AA,
        )
        cv2.putText(
            vis, tag, (int(ctr[0]) - 36, max(24, int(ctr[1]) - 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA,
        )

    # Connect ID4 <-> ID5 axis on robot base if both visible
    if 4 in marker_map and 5 in marker_map:
        c4 = marker_map[4].mean(axis=0).astype(int)
        c5 = marker_map[5].mean(axis=0).astype(int)
        cm = ((c4 + c5) // 2)
        cv2.line(vis, (int(c4[0]), int(c4[1])), (int(c5[0]), int(c5[1])), (255, 220, 0), 3, cv2.LINE_AA)
        cv2.circle(vis, (int(cm[0]), int(cm[1])), 7, (0, 140, 255), -1)

    # Resize to target_size preserving aspect ratio
    scale = target_size / float(max(h, w))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    vis_resized = cv2.resize(vis, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Add top HUD status bar
    hud_h = 66
    canvas = np.full((new_h + hud_h, new_w, 3), (24, 28, 36), dtype=np.uint8)
    canvas[hud_h:, :] = vis_resized

    robot_ok = (4 in marker_map and 5 in marker_map)
    board_ok = (board_info is not None)
    req_ok = board_ok and robot_ok
    if req_ok:
        m_txt = board_info["method"]
        status_txt = f"LOCK OK [{m_txt}] + ID4/ID5"
    else:
        status_txt = "LOCK INCOMPLETO! Controlla i badge ROSSI"
    status_col = (80, 235, 100) if req_ok else (70, 90, 255)
    if pose is not None and req_ok:
        ang_deg = math.degrees(pose["theta_b_rad"])
        status_txt += f" | ang={ang_deg:+.2f} deg | d45={pose['dist_45_mm']:.1f} mm"
    cv2.putText(canvas, status_txt, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_col, 2, cv2.LINE_AA)

    b_lbl = f"BOARD:{board_info['method']} OK" if board_ok else "BOARD:EDGE NO"
    pills = [
        (b_lbl, board_ok),
        (f"4:RobL {'OK' if 4 in marker_map else 'NO'}", 4 in marker_map),
        (f"5:RobR {'OK' if 5 in marker_map else 'NO'}", 5 in marker_map),
        (f"6:Cem {'OK' if 6 in marker_map else 'NO'}", 6 in marker_map),
    ]

    gap = 8
    pill_w = max(90, (new_w - 24 - gap * (len(pills) - 1)) // len(pills))
    x_cur = 12
    for pill_txt, found in pills:
        bg = (30, 120, 45) if found else (35, 35, 165)
        border = (90, 240, 110) if found else (90, 90, 255)
        cv2.rectangle(canvas, (x_cur, 32), (x_cur + pill_w, 58), bg, -1)
        cv2.rectangle(canvas, (x_cur, 32), (x_cur + pill_w, 58), border, 1)
        cv2.putText(canvas, pill_txt, (x_cur + 8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        x_cur += pill_w + gap

    return canvas, marker_map, board_info


class RobotSerial:
    def __init__(self, port: str, baud: int = 115200, dry_run: bool = False):
        self.dry_run = dry_run
        self.ser = None
        self.cur_x = 0.0
        self.cur_y = 0.0
        self.ui_pump = None
        if not dry_run:
            print(f"[SER] Opening {port} @ {baud} baud...")
            self.ser = serial.Serial(port, baud, timeout=0.2)
            time.sleep(2.0)  # allow ESP32 boot banner
            self._drain()

    def _drain(self) -> list[str]:
        lines = []
        if self.ser is None:
            return lines
        while self.ser.in_waiting > 0:
            line = self.ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                print(f"  [ESP32] {line}")
                lines.append(line)
        return lines

    def send(self, cmd: str, wait_done: bool = True, timeout_s: float = 15.0) -> list[str]:
        cmd = cmd.strip()
        if self.dry_run:
            print(f"  [DRY-RUN] >> {cmd}")
            return []
        self._drain()
        self.ser.write((cmd + "\n").encode("utf-8"))
        self.ser.flush()
        lines: list[str] = []
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.ui_pump is not None:
                self.ui_pump()
            line = self.ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                print(f"  [ESP32] {line}")
                lines.append(line)
                if not wait_done or line.startswith((
                    "Arrivato", "Errore", "Comando non valido", "Posizione",
                    "Servo", "Frequenza", "[BLOCCATO]", "[STOP]", "[HOME_PERSO]",
                    "Endstop XY", "Test motore completato",
                )):
                    time.sleep(0.05)
                    lines.extend(self._drain())
                    break
        return lines

    def wait_for_home_xy(self) -> None:
        """Block until the ESP32 detects the XY homing endstop (G35) and emits HOME_XY_OK."""
        if self.dry_run or self.ser is None:
            return
        print("  [ATTESA G35] Porta la testa a mano sull'endstop XY (G35) fino al click (Ctrl+C per uscire)...")
        while True:
            if self.ui_pump is not None:
                self.ui_pump()
            line = self.ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                print(f"  [ESP32] {line}")
                if "HOME_XY_OK" in line:
                    time.sleep(0.1)
                    self._drain()
                    print("  [ATTESA G35] Home XY confermato da G35!")
                    return

    def move_xy(self, x: float, y: float) -> None:
        resp = self.send(f"{x:.2f},{y:.2f}")
        if not any(l.startswith(("[BLOCCATO]", "Errore")) for l in resp):
            self.cur_x = x
            self.cur_y = y

    def close(self) -> None:
        if self.ser is not None and self.ser.is_open:
            self.ser.close()


def print_pose_summary(pose: dict, cal: dict) -> None:
    ang_deg = math.degrees(pose["theta_b_rad"])
    print("\n--- Vision Pose Lock ---")
    print(f"  Board detector   : {pose.get('board_method', 'EDGE')} ({pose.get('samples', 1)} samples)")
    print(f"  ID4->ID5 dist    : {pose['dist_45_mm']:.2f} mm | angle: {ang_deg:+.2f} deg")
    print(f"  ID4-ID5 midpoint : ({pose['mid_b'][0]:+.2f}, {pose['mid_b'][1]:+.2f}) mm (Board Frame)")
    if pose["cemetery_b"] is not None:
        cem_r = board_to_robot_mm(pose["cemetery_b"], pose, cal)
        print(f"  Cemetery ID6     : Board=({pose['cemetery_b'][0]:+.1f}, {pose['cemetery_b'][1]:+.1f}) -> Robot=({cem_r[0]:+.1f}, {cem_r[1]:+.1f}) mm")
    else:
        print("  Cemetery ID6     : not visible")
    if cal.get("homography_m2r") is not None:
        print("  Calibration mode : 4-POINT HOMOGRAPHY (Marker Frame -> SCARA Frame, active!)")
    else:
        print(f"  Calibration mode : Rigid fallback | mid_robot=({cal['marker_mid_robot_x']:+.2f}, {cal['marker_mid_robot_y']:+.2f}) mm | theta_offset={cal['theta_offset_deg']:+.2f} deg")
    # Preview 4 corners in Robot coordinates
    corners_str = []
    for sq in ("a1", "h1", "a8", "h8"):
        pr = board_to_robot_mm(square_to_board_mm(sq), pose, cal)
        corners_str.append(f"{sq}=({pr[0]:+.1f},{pr[1]:+.1f})")
    print("  Board corners    : " + " | ".join(corners_str))
    pieces = pose.get("pieces") or {}
    print(f"  Pieces located   : {len(pieces)}" + (f" ({', '.join(sorted(pieces.keys()))})" if pieces else ""))
    print("-----------------------\n")


def print_help() -> None:
    print("Comandi disponibili:")
    print("  a1..h8        -> vai al centro della casella (o centro pezzo se 'center on')")
    print("  pick <sq>     -> vai al CENTRO VISIVO del pezzo su <sq> (correzione parallasse 3D!)")
    print("  show          -> mostra camera live con griglia 8x8 + ArUco robot ID4/5/6 + pezzi & centri (r/SPAZIO aggiorna)")
    print("  center on/off -> attiva/disattiva auto-centratura pezzo anche sui comandi a1..h8")
    print("  cemetery      -> vai sul cimitero (calibrato via ArUco ID6)")
    print("  home          -> torna in home (0, 0)")
    print("  x,y           -> coordinate dirette robot in mm (es. 0,50)")
    print("  dx <mm> / dy <mm> / jog <dx> <dy> -> sposta relativo in mm (per centrare)")
    print("  z+10 / z-10 / z0 | zf <Hz> | s135 / soff | pos / ? -> comandi diretti Z / servo / stato")
    print("  homing / homexy / homez | endstop (e) | forcehome | ml+5 / mr-5 -> homing, endstop & test motori")
    print("  scan          -> riacquisisce griglia 8x8 + ArUco robot ID4/5 (+ ID6) + pezzi (braccio in home)")
    print("  set <sq>      -> CALIBRAZIONE 4 PUNTI: salva il centro reale di a1, a8, h8, h1 (anche e4!)")
    print("                   Appena raggiungi 4 punti calcola e salva automaticamente l'omografia!")
    print("  cal <sq>      -> correzione rapida 1-punto (solo traslazione XY, es. dopo riavvio)")
    print("  autocal [tol] [max] [hand] -> AUTOCALIBRAZIONE AUTOMATICA con 1 Torre (trova da sola cella e colore; 'hand' per carico manuale)")
    print("  calreset      -> azzera i punti raccolti con 'set' (o 'calreset all' resetta anche il file)")
    print("  info | help (h) | q -> mostra calibrazione / questo elenco / esci\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="ChessBot Edge-Grid + Robot-ArUco SCARA controller")
    parser.add_argument("--source", default="http://192.168.1.79/", help="ESP32-CAM IP/URL or webcam index")
    parser.add_argument("--res", type=int, default=1024, help="ESP32-CAM square resolution at startup (default 1024, 0 to skip)")
    parser.add_argument("--port", default="COM7", help="ESP32 motor controller serial port")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--dry-run", action="store_true", help="Compute coordinates without opening serial port")
    args = parser.parse_args()

    cal = load_calibration()
    configure_esp32_square_resolution(args.source, args.res)
    grabber = CameraGrabber(args.source)
    if not grabber.start():
        return

    try:
        robot = RobotSerial(args.port, args.baud, dry_run=args.dry_run)
    except Exception as exc:
        print(f"[ERR] Could not open {args.port}: {exc}")
        print("      Close Arduino IDE Serial Monitor and try again (or use --dry-run).")
        grabber.stop()
        return

    print("Waiting for camera & scanning (Edge/Grid 8x8 + Robot ArUco ID 4..5, keep arm in home)...")
    pose = scan_average_pose(grabber, cal, n_samples=5, timeout_s=12.0)
    if pose is not None:
        print_pose_summary(pose, cal)
    else:
        print("[WARN] Could not lock board 8x8 + robot markers (ID 4, 5). Type 'show' to inspect or 'scan' to retry.")

    cal_pts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    auto_center = False

    print_help()

    try:
        while True:
            raw = input("ChessBot> ").strip()
            if not raw:
                continue
            low = raw.lower()
            parts = low.split()

            if low in ("q", "quit", "exit"):
                break

            if low in ("help", "h"):
                print_help()
                continue

            if low == "info":
                if pose is not None:
                    print_pose_summary(pose, cal)
                else:
                    print("No ArUco pose locked yet. Run 'scan'.")
                print(f"Current robot XY: ({robot.cur_x:.2f}, {robot.cur_y:.2f}) mm")
                continue

            if low == "scan":
                print("Scanning 5 fresh frames...")
                new_pose = scan_average_pose(grabber, cal, n_samples=5, timeout_s=12.0)
                if new_pose is not None:
                    pose = new_pose
                    print_pose_summary(pose, cal)
                else:
                    print("[WARN] Board grid or Robot ArUco ID 4/5 not detected! Use 'show' to inspect, move arm to home and retry.")
                continue

            if low == "home":
                robot.send("home")
                robot.cur_x = 0.0
                robot.cur_y = 0.0
                continue

            if low == "cemetery":
                if pose is None or pose["cemetery_b"] is None:
                    print("[WARN] Cemetery ID6 not locked. Run 'scan' with ID6 visible.")
                    continue
                target_r = board_to_robot_mm(pose["cemetery_b"], pose, cal)
                print(f"-> Cemetery (ArUco ID6) => Robot XY: ({target_r[0]:.2f}, {target_r[1]:.2f}) mm")
                robot.move_xy(float(target_r[0]), float(target_r[1]))
                continue

            # Jog commands: dx 2, dy -1.5, jog 2 -1.5
            if parts[0] in ("dx", "dy") and len(parts) == 2:
                try:
                    val = float(parts[1])
                except ValueError:
                    print("Usa es: dx 2.0 oppure dy -1.5")
                    continue
                nx = robot.cur_x + (val if parts[0] == "dx" else 0.0)
                ny = robot.cur_y + (val if parts[0] == "dy" else 0.0)
                print(f"-> Jog => Robot XY: ({nx:.2f}, {ny:.2f}) mm")
                robot.move_xy(nx, ny)
                continue

            if parts[0] == "jog" and len(parts) == 3:
                try:
                    nx = robot.cur_x + float(parts[1])
                    ny = robot.cur_y + float(parts[2])
                except ValueError:
                    print("Usa es: jog 2.0 -1.5")
                    continue
                print(f"-> Jog => Robot XY: ({nx:.2f}, {ny:.2f}) mm")
                robot.move_xy(nx, ny)
                continue

            # Automatic closed-loop visual self-calibration with 1 Rook: autocal [tol_mm] [max_moves] [hand]
            if parts[0] == "autocal":
                tol_mm = 1.5
                max_moves = 12
                hand_load = False
                num_args: list[str] = []
                for tok in parts[1:]:
                    if tok in ("hand", "manual", "mano"):
                        hand_load = True
                    else:
                        num_args.append(tok)
                if len(num_args) >= 1:
                    try:
                        tol_mm = max(0.5, float(num_args[0]))
                    except ValueError:
                        print("Usa: autocal [tol_mm] [max_mosse] [hand]  (es. autocal 1.5 12)")
                        continue
                if len(num_args) >= 2:
                    try:
                        max_moves = max(4, int(num_args[1]))
                    except ValueError:
                        print("Usa: autocal [tol_mm] [max_mosse] [hand]  (es. autocal 1.5 12)")
                        continue
                new_pose = run_autocalibration(
                    grabber, robot, cal,
                    tol_mm=tol_mm,
                    max_moves=max_moves,
                    hand_load=hand_load,
                )
                if new_pose is not None:
                    pose = new_pose
                continue

            # 1-point quick translation shift: cal e4
            if parts[0] == "cal" and len(parts) == 2:
                if pose is None:
                    print("[WARN] Run 'scan' first before calibrating.")
                    continue
                pt_b = square_to_board_mm(parts[1])
                if pt_b is None:
                    print("Casella non valida. Usa es: cal e4")
                    continue
                pred_r = board_to_robot_mm(pt_b, pose, cal)
                err_x = robot.cur_x - pred_r[0]
                err_y = robot.cur_y - pred_r[1]
                if cal.get("homography_m2r") is not None:
                    T = np.array([[1.0, 0.0, err_x], [0.0, 1.0, err_y], [0.0, 0.0, 1.0]], dtype=np.float64)
                    H_new = T @ np.array(cal["homography_m2r"], dtype=np.float64)
                    cal["homography_m2r"] = H_new.tolist()
                else:
                    cal["marker_mid_robot_x"] = round(cal["marker_mid_robot_x"] + err_x, 3)
                    cal["marker_mid_robot_y"] = round(cal["marker_mid_robot_y"] + err_y, 3)
                print(f"[CALIB 1-PT] Square {parts[1]}: shifted map by ({err_x:+.2f}, {err_y:+.2f}) mm")
                save_calibration(cal)
                print_pose_summary(pose, cal)
                continue

            # Reset 4-point calibration buffer (or full saved homography with 'calreset all')
            if parts[0] == "calreset":
                cal_pts.clear()
                if len(parts) == 2 and parts[1] == "all":
                    cal["homography_m2r"] = None
                    cal["marker_mid_robot_x"] = DEFAULT_CALIB["marker_mid_robot_x"]
                    cal["marker_mid_robot_y"] = DEFAULT_CALIB["marker_mid_robot_y"]
                    cal["theta_offset_deg"] = 0.0
                    save_calibration(cal)
                    print("[CALIB] Full reset to defaults.")
                else:
                    print("[CALIB] Cleared temporary 'set' points buffer. Ready for 4 new points (a1, a8, h8, h1).")
                continue

            # 4+ point homography calibration: set a1 / set a8 / set h8 / set h1 (optional: set e4)
            if parts[0] == "set" and len(parts) == 2:
                if pose is None:
                    print("[WARN] Run 'scan' first (in home) before 'set <sq>'.")
                    continue
                sq = parts[1]
                pt_b = square_to_board_mm(sq)
                if pt_b is None:
                    print("Casella non valida. Usa es: set a1, set a8, set h8, set h1")
                    continue
                pt_m = board_to_marker_mm(pt_b, pose)
                pt_r = np.array([robot.cur_x, robot.cur_y], dtype=np.float64)
                cal_pts[sq] = (pt_m, pt_r)
                recorded = ", ".join(sorted(cal_pts.keys()))
                print(f"[CALIB 4-PT] Recorded {sq} -> Robot ({pt_r[0]:.2f}, {pt_r[1]:.2f}) mm [{len(cal_pts)}/4: {recorded}]")

                if len(cal_pts) < 4:
                    needed = [s for s in ("a1", "a8", "h8", "h1") if s not in cal_pts]
                    print(f"             Next recommended: {', '.join(needed)}")
                else:
                    solved = solve_homography_calibration(cal_pts)
                    if solved is not None:
                        H_m2r, report = solved
                        cal["homography_m2r"] = H_m2r.tolist()
                        print("[CALIB 4-PT] Homography solved & applied!")
                        for line in report:
                            print("  " + line)
                        save_calibration(cal)
                        print_pose_summary(pose, cal)
                continue

            if low == "show":
                win_name = SHOW_WIN_NAME
                print("Showing live Board 8x8 + Robot ArUco + ResNet-18 pieces & centers (premi 'r' o SPAZIO per aggiornare, altro tasto per chiudere)...")
                while True:
                    print("  [CAM] Acquisizione nuovo fotogramma...")
                    live_frame = grabber.get_frame(fresh=True)
                    if live_frame is None:
                        print("[WARN] Impossibile acquisire un nuovo frame dalla camera (riprova con 'r').")
                        break
                    aruco_vis, detected_map, board_info = build_aruco_debug_view(
                        live_frame, pose=pose, target_size=IMG_SIDE_PX
                    )
                    b_txt = f"{board_info['method']} (contrast={board_info['contrast']:.1f})" if board_info else "NON TROVATA"
                    rob_missing = [i for i in (4, 5) if i not in detected_map]
                    print(
                        f"  [VISION LIVE] Scacchiera: {b_txt} | "
                        f"Robot ArUco (4,5): {'OK' if not rob_missing else f'MANCANTI {rob_missing}'} | "
                        f"Cemetery (6): {'OK' if 6 in detected_map else 'NO'}"
                    )

                    # Run live 13-class piece recognition + base center estimation directly on this fresh frame!
                    pvis = None
                    live_pieces: dict[str, dict] = {}
                    if board_info is not None:
                        src_pts = board_info["corners"]
                        H_warp = cv2.getPerspectiveTransform(src_pts, WARP_DST_GRID)
                        live_warped = cv2.warpPerspective(live_frame, H_warp, (IMG_SIDE_PX, IMG_SIDE_PX))
                        fh, fw = live_frame.shape[:2]
                        cam_c = estimate_camera_center_board_mm(src_pts, fw, fh, cal["camera_height_mm"])
                        if cam_c is not None:
                            nadir_uv = (
                                IMG_SIDE_PX / 2.0 + float(cam_c[0]) * _PX_PER_MM_WARP,
                                IMG_SIDE_PX / 2.0 - float(cam_c[1]) * _PX_PER_MM_WARP,
                            )
                        else:
                            nadir_uv = pose["cam_nadir_uv"] if pose is not None else (IMG_SIDE_PX / 2.0, IMG_SIDE_PX / 2.0)
                        live_pieces, pvis = locate_all_pieces(live_warped, cam_nadir_uv=nadir_uv)
                        if live_pieces:
                            summary = " | ".join(
                                f"{sq}:{info['piece_short']}({info['piece_conf']*100:.0f}%,{info['dx_mm']:+.1f},{info['dy_mm']:+.1f})"
                                for sq, info in sorted(live_pieces.items())
                            )
                            print(f"  [PEZZI LIVE ({len(live_pieces)})] {summary}")
                        else:
                            print("  [PEZZI LIVE] Nessun pezzo rilevato (scacchiera vuota).")
                    elif pose is not None and pose.get("pieces_vis") is not None:
                        pvis = pose["pieces_vis"]
                        live_pieces = pose.get("pieces") or {}

                    if pvis is not None:
                        hud_pad = aruco_vis.shape[0] - pvis.shape[0]
                        if hud_pad > 0:
                            right_panel = np.full((aruco_vis.shape[0], pvis.shape[1], 3), (24, 28, 36), dtype=np.uint8)
                            right_panel[hud_pad:, :] = pvis
                            cv2.putText(
                                right_panel,
                                f"ResNet-18 Live: {len(live_pieces)} pezzi | Verde=Base stimata, Giallo=Raw, Blu=Casella",
                                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 245, 130), 1, cv2.LINE_AA,
                            )
                            cv2.putText(
                                right_panel,
                                "Bordo Verde=Bianchi | Bordo Giallo/Ciano=Neri | In basso: offset dx,dy (mm)",
                                (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 215, 230), 1, cv2.LINE_AA,
                            )
                        else:
                            right_panel = cv2.resize(pvis, (pvis.shape[1], aruco_vis.shape[0]))
                        combined = np.hstack([aruco_vis, right_panel])
                    else:
                        combined = aruco_vis

                    cv2.imshow(win_name, combined)
                    key = cv2.waitKey(0) & 0xFF
                    if key in (ord('r'), ord('R'), ord(' ')):
                        continue
                    break
                cv2.destroyWindow(win_name)
                continue

            if parts[0] == "center" and len(parts) == 2 and parts[1] in ("on", "off"):
                auto_center = (parts[1] == "on")
                print(f"[PIECE] Auto piece-centering on a1..h8: {'ON' if auto_center else 'OFF'}")
                continue

            if parts[0] == "pick" and len(parts) == 2:
                if pose is None:
                    print("[WARN] No ArUco pose locked! Run 'scan' first.")
                    continue
                sq = parts[1]
                pt_b = square_to_board_mm(sq)
                if pt_b is None:
                    print("Casella non valida. Usa es: pick e4")
                    continue
                pinfo = (pose.get("pieces") or {}).get(sq)
                if pinfo is not None:
                    pt_adj = pt_b + np.array([pinfo["dx_mm"], pinfo["dy_mm"]], dtype=np.float64)
                    target_r = board_to_robot_mm(pt_adj, pose, cal)
                    print(
                        f"-> PICK {sq} ({pinfo['color']}) | piece offset=({pinfo['dx_mm']:+.1f}, {pinfo['dy_mm']:+.1f}) mm "
                        f"=> Robot XY: ({target_r[0]:.2f}, {target_r[1]:.2f}) mm"
                    )
                else:
                    target_r = board_to_robot_mm(pt_b, pose, cal)
                    print(
                        f"[WARN] No piece detected on {sq} in last scan; using square center "
                        f"=> Robot XY: ({target_r[0]:.2f}, {target_r[1]:.2f}) mm"
                    )
                robot.move_xy(float(target_r[0]), float(target_r[1]))
                continue

            # Chess square a1..h8 (ArUco-calibrated, with optional auto piece-centering!)
            pt_b = square_to_board_mm(low)
            if pt_b is not None:
                if pose is None:
                    print("[WARN] No ArUco pose locked! Run 'scan' first.")
                    continue
                pinfo = (pose.get("pieces") or {}).get(low) if auto_center else None
                if pinfo is not None:
                    pt_adj = pt_b + np.array([pinfo["dx_mm"], pinfo["dy_mm"]], dtype=np.float64)
                    target_r = board_to_robot_mm(pt_adj, pose, cal)
                    print(
                        f"-> Square {low} (ArUco + piece offset {pinfo['dx_mm']:+.1f},{pinfo['dy_mm']:+.1f} mm) "
                        f"=> Robot XY: ({target_r[0]:.2f}, {target_r[1]:.2f}) mm"
                    )
                else:
                    target_r = board_to_robot_mm(pt_b, pose, cal)
                    print(f"-> Square {low} (ArUco) => Robot XY: ({target_r[0]:.2f}, {target_r[1]:.2f}) mm")
                robot.move_xy(float(target_r[0]), float(target_r[1]))
                continue

            # Direct coordinates "x,y"
            if "," in low:
                try:
                    xs, ys = low.split(",", 1)
                    tx, ty = float(xs.strip()), float(ys.strip())
                    robot.move_xy(tx, ty)
                    continue
                except ValueError:
                    pass

            # Pass-through homing & endstop commands directly to ESP32
            if low in ("homing", "homexy", "homez", "forcehome"):
                resp = robot.send(raw, timeout_s=45.0)
                if low in ("homing", "homexy", "forcehome") and any(
                    k in line for line in resp for k in ("HOME_XY_OK", "HOME_FORCED")
                ):
                    robot.cur_x = 0.0
                    robot.cur_y = 0.0
                continue

            if low in ("endstop", "endstops", "e"):
                robot.send(raw, timeout_s=3.0)
                continue

            # Pass-through Z, servo, single-motor test (ml/mr), pos, ? commands directly to ESP32
            if low in ("pos", "?") or low.startswith(("z", "s", "ml", "mr")):
                robot.send(raw)
                continue

            print(f"Comando non riconosciuto: '{raw}'")

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        robot.close()
        grabber.stop()


if __name__ == "__main__":
    main()
