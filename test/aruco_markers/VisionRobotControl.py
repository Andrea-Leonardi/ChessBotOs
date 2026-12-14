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

from piece_locator import IMG_SIDE_PX, locate_all_pieces

# ---------------- ArUco & Physical Constants ----------------
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR_PARAMS = cv2.aruco.DetectorParameters()
DETECTOR_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, DETECTOR_PARAMS)

GRID_SIDE_MM = 254.0   # 8 x 31.75 mm (matches chessbot_controller.ino)
SQUARE_MM = GRID_SIDE_MM / 8.0
OFFSET_MM = 2.0        # 2 mm white border around black ArUco square
HALF_OUTER_MM = GRID_SIDE_MM / 2.0 + OFFSET_MM  # 129.0 mm from board center

BOARD_OBJ_PTS_3D = np.array([
    [-HALF_OUTER_MM, +HALF_OUTER_MM, 0.0],  # ID 0 [2] -> a8
    [+HALF_OUTER_MM, +HALF_OUTER_MM, 0.0],  # ID 1 [3] -> h8
    [+HALF_OUTER_MM, -HALF_OUTER_MM, 0.0],  # ID 2 [0] -> h1
    [-HALF_OUTER_MM, -HALF_OUTER_MM, 0.0],  # ID 3 [1] -> a1
], dtype=np.float64)
BOARD_OBJ_PTS_2D = BOARD_OBJ_PTS_3D[:, :2].astype(np.float32)

_PX_PER_MM_WARP = IMG_SIDE_PX / GRID_SIDE_MM
_OFF_PX_WARP = OFFSET_MM * _PX_PER_MM_WARP
WARP_DST_PTS = np.array([
    [-_OFF_PX_WARP, -_OFF_PX_WARP],
    [IMG_SIDE_PX + _OFF_PX_WARP, -_OFF_PX_WARP],
    [IMG_SIDE_PX + _OFF_PX_WARP, IMG_SIDE_PX + _OFF_PX_WARP],
    [-_OFF_PX_WARP, IMG_SIDE_PX + _OFF_PX_WARP],
], dtype=np.float32)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(BASE_DIR, "robot_calibration.json")

DEFAULT_CALIB = {
    # Position of midpoint(ID4, ID5) in chessbot_controller.ino Robot Frame (mm) - used before 4-pt homography
    "marker_mid_robot_x": 0.0,
    "marker_mid_robot_y": 20.7,
    # Residual angle (deg) between glued ID4->ID5 line and true Robot +X axis
    "theta_offset_deg": 0.0,
    # 3x3 Homography matrix mapping Robot Marker Frame (ID4-ID5) -> SCARA Robot Frame (mm)
    # Solved from 4+ calibration corners (a1, a8, h1, h8); absorbs scale, skew & SCARA distortion!
    "homography_m2r": None,
    # Measured Z heights (mm) relative to chessboard top surface
    "robot_markers_z_mm": 2.0,
    "cemetery_marker_z_mm": -37.0,
    "camera_height_mm": 505.0,
}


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
    if "/capture" in s:
        return s, True
    if ":81" in s or "/stream" in s:
        return s, False
    return f"{s.rstrip('/')}:81/stream", False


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
    src_pts_px: np.ndarray, frame_w: int, frame_h: int, cam_height_mm: float
) -> np.ndarray | None:
    side_px = float(np.mean([
        np.linalg.norm(src_pts_px[1] - src_pts_px[0]),
        np.linalg.norm(src_pts_px[2] - src_pts_px[1]),
        np.linalg.norm(src_pts_px[3] - src_pts_px[2]),
        np.linalg.norm(src_pts_px[0] - src_pts_px[3]),
    ]))
    if side_px < 10.0:
        return None
    focal_px = cam_height_mm * (side_px / (2.0 * HALF_OUTER_MM))
    K = np.array([
        [focal_px, 0.0, frame_w / 2.0],
        [0.0, focal_px, frame_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        BOARD_OBJ_PTS_3D,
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
    """Detect ID 0..3 + ID 4,5 (+ optional ID 6) and return geometry in Board Frame (mm)."""
    h, w = frame.shape[:2]
    corners, ids, _ = DETECTOR.detectMarkers(frame)
    if ids is None:
        return None

    marker_map = {int(i): c[0] for c, i in zip(corners, ids.flatten())}
    if not all(k in marker_map for k in (0, 1, 2, 3, 4, 5)):
        return None

    src_pts = np.array([
        marker_map[0][2],
        marker_map[1][3],
        marker_map[2][0],
        marker_map[3][1],
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_pts, BOARD_OBJ_PTS_2D)
    cam_center = estimate_camera_center_board_mm(src_pts, w, h, cal["camera_height_mm"])

    p4 = project_and_correct(H, marker_map[4].mean(axis=0), cal["robot_markers_z_mm"], cam_center)
    p5 = project_and_correct(H, marker_map[5].mean(axis=0), cal["robot_markers_z_mm"], cam_center)
    mid = (p4 + p5) / 2.0
    vec = p5 - p4
    theta_rad = math.atan2(vec[1], vec[0])
    dist_45 = float(np.linalg.norm(vec))

    p6 = None
    if 6 in marker_map:
        p6 = project_and_correct(H, marker_map[6].mean(axis=0), cal["cemetery_marker_z_mm"], cam_center)

    H_warp = cv2.getPerspectiveTransform(src_pts, WARP_DST_PTS)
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
    """Continuously grabs the latest camera frame in a background thread."""

    def __init__(self, source_raw: str):
        self.source, self.is_capture = parse_source(source_raw)
        self.lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.running = False
        self.thread: threading.Thread | None = None
        self.cap = None

    def start(self) -> bool:
        if not self.is_capture:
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
        while self.running:
            frame = None
            if self.is_capture:
                try:
                    with urllib.request.urlopen(str(self.source), timeout=3.0) as resp:
                        data = np.frombuffer(resp.read(), dtype=np.uint8)
                    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
                except Exception:
                    time.sleep(0.2)
                    continue
            else:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue
            if frame is not None:
                with self.lock:
                    self.latest_frame = frame

    def get_frame(self) -> np.ndarray | None:
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()


def scan_average_pose(grabber: CameraGrabber, cal: dict, n_samples: int = 10, timeout_s: float = 8.0) -> dict | None:
    """Average N clean detections of ID 0..5 (+ optional ID 6) and locate all pieces."""
    p4_list, p5_list, p6_list, cam_list = [], [], [], []
    last_warped = None
    t0 = time.time()
    while len(p4_list) < n_samples and (time.time() - t0) < timeout_s:
        frame = grabber.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        res = detect_board_pose(frame, cal)
        if res is not None:
            p4_list.append(res["p4"])
            p5_list.append(res["p5"])
            last_warped = res["warped_board"]
            if res["cemetery_b"] is not None:
                p6_list.append(res["cemetery_b"])
            if res["cam_center"] is not None:
                cam_list.append(res["cam_center"])
        time.sleep(0.04)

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
        "samples": len(p4_list),
    }


class RobotSerial:
    def __init__(self, port: str, baud: int = 115200, dry_run: bool = False):
        self.dry_run = dry_run
        self.ser = None
        self.cur_x = 0.0
        self.cur_y = 0.0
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

    def send(self, cmd: str, wait_done: bool = True, timeout_s: float = 15.0) -> None:
        cmd = cmd.strip()
        if self.dry_run:
            print(f"  [DRY-RUN] >> {cmd}")
            return
        self._drain()
        self.ser.write((cmd + "\n").encode("utf-8"))
        self.ser.flush()
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            line = self.ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                print(f"  [ESP32] {line}")
                if not wait_done or line.startswith(("Arrivato", "Errore", "Comando non valido", "Posizione", "Servo", "Frequenza")):
                    break

    def move_xy(self, x: float, y: float) -> None:
        self.send(f"{x:.2f},{y:.2f}")
        self.cur_x = x
        self.cur_y = y

    def close(self) -> None:
        if self.ser is not None and self.ser.is_open:
            self.ser.close()


def print_pose_summary(pose: dict, cal: dict) -> None:
    ang_deg = math.degrees(pose["theta_b_rad"])
    print("\n--- ArUco Pose Lock ---")
    print(f"  Samples averaged : {pose.get('samples', 1)}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="ChessBot ArUco-calibrated SCARA controller")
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

    print("Waiting for camera & scanning ArUco markers ID 0..6 (keep arm in home)...")
    pose = scan_average_pose(grabber, cal, n_samples=10, timeout_s=10.0)
    if pose is not None:
        print_pose_summary(pose, cal)
    else:
        print("[WARN] Could not lock all markers (ID 0..5). Type 'scan' when markers are visible.")

    cal_pts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    auto_center = False

    print("Comandi disponibili:")
    print("  a1..h8        -> vai al centro della casella (o centro pezzo se 'center on')")
    print("  pick <sq>     -> vai al CENTRO VISIVO del pezzo su <sq> (correzione parallasse 3D!)")
    print("  show          -> mostra in finestra i cerchi verdi sui pezzi rilevati dall'ultimo scan")
    print("  center on/off -> attiva/disattiva auto-centratura pezzo anche sui comandi a1..h8")
    print("  cemetery      -> vai sul cimitero (calibrato via ArUco ID6)")
    print("  home          -> torna in home (0, 0)")
    print("  dx <mm> / dy <mm> / jog <dx> <dy> -> sposta relativo in mm (per centrare)")
    print("  z+10 / z-10 / z0 | zf <Hz> | s135 / soff | pos -> comandi diretti Z / servo / stato")
    print("  scan          -> riacquisisce ArUco ID0..6 + centri di tutti i pezzi (braccio in home)")
    print("  set <sq>      -> CALIBRAZIONE 4 PUNTI: salva il centro reale di a1, a8, h8, h1 (anche e4!)")
    print("                   Appena raggiungi 4 punti calcola e salva automaticamente l'omografia!")
    print("  cal <sq>      -> correzione rapida 1-punto (solo traslazione XY, es. dopo riavvio)")
    print("  calreset      -> azzera i punti raccolti con 'set' (o 'calreset all' resetta anche il file)")
    print("  info | q      -> mostra calibrazione / esci\n")

    try:
        while True:
            raw = input("ChessBot> ").strip()
            if not raw:
                continue
            low = raw.lower()
            parts = low.split()

            if low in ("q", "quit", "exit"):
                break

            if low == "info":
                if pose is not None:
                    print_pose_summary(pose, cal)
                else:
                    print("No ArUco pose locked yet. Run 'scan'.")
                print(f"Current robot XY: ({robot.cur_x:.2f}, {robot.cur_y:.2f}) mm")
                continue

            if low == "scan":
                print("Scanning 10 frames...")
                new_pose = scan_average_pose(grabber, cal, n_samples=10, timeout_s=8.0)
                if new_pose is not None:
                    pose = new_pose
                    print_pose_summary(pose, cal)
                else:
                    print("[WARN] Markers ID 0..5 not all visible! Move arm to home and retry.")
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
                if pose is None or pose.get("pieces_vis") is None:
                    print("[WARN] Run 'scan' first to capture the board.")
                    continue
                print("Showing detected piece centers (press any key on image window to close)...")
                cv2.imshow("Piece Centers (Blue=Square, Yellow=Raw, Green=True Base)", pose["pieces_vis"])
                cv2.waitKey(0)
                cv2.destroyWindow("Piece Centers (Blue=Square, Yellow=Raw, Green=True Base)")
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

            # Pass-through Z, servo, pos, ? commands directly to ESP32
            if low in ("pos", "?") or low.startswith(("z", "s")):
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
