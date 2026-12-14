import argparse
import math
import time
import urllib.request
from urllib.parse import urlparse

import cv2
import numpy as np

# ArUco detector with sub-pixel corner refinement for accurate angle/position
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR_PARAMS = cv2.aruco.DetectorParameters()
DETECTOR_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, DETECTOR_PARAMS)

# Chessboard physical geometry (mm) - real 8x8 grid is 254.0 mm (31.75 mm/square, matching chessbot_controller.ino)
GRID_SIDE_MM = 254.0   # 8 x 31.75 mm
OFFSET_MM = 2.0        # 2 mm white border around the black ArUco square
HALF_OUTER_MM = GRID_SIDE_MM / 2.0 + OFFSET_MM  # 129.0 mm from board center

# Marker metadata: id -> (name, z_height_mm relative to chessboard top surface)
MARKER_NAMES = {
    0: "a8 (Board TL)",
    1: "h8 (Board TR)",
    2: "h1 (Board BR)",
    3: "a1 (Board BL)",
    4: "ROBOT L",
    5: "ROBOT R",
    6: "CEMETERY",
}

# 3D coordinates of the 4 board inner corners in Board Frame (mm):
# Origin (0,0,0) = center of 8x8 chessboard on top surface
# +X = a -> h (right), +Y = rank 1 -> rank 8 (robot -> human), +Z = up toward camera
BOARD_OBJ_PTS_3D = np.array([
    [-HALF_OUTER_MM, +HALF_OUTER_MM, 0.0],  # ID 0 corner [2] (a8)
    [+HALF_OUTER_MM, +HALF_OUTER_MM, 0.0],  # ID 1 corner [3] (h8)
    [+HALF_OUTER_MM, -HALF_OUTER_MM, 0.0],  # ID 2 corner [0] (h1)
    [-HALF_OUTER_MM, -HALF_OUTER_MM, 0.0],  # ID 3 corner [1] (a1)
], dtype=np.float64)

BOARD_OBJ_PTS_2D = BOARD_OBJ_PTS_3D[:, :2].astype(np.float32)


def configure_esp32_square_resolution(raw_source: str, size: int = 1024, timeout: float = 3.0) -> None:
    if size <= 0 or raw_source.strip().isdigit():
        return
    s = raw_source.strip()
    if not s.startswith(("http://", "https://")):
        s = "http://" + s
    p = urlparse(s)
    if not p.hostname:
        return
    url = (
        f"{p.scheme}://{p.hostname}/resolution?sx=324&sy=0&ex=2299&ey=1951"
        f"&offx=16&offy=4&tx=2844&ty=1968&ox={size}&oy={size}&scale=1&binning=0"
    )
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                print(f"[CAM] ESP32-CAM set to {size}x{size} (Square)")
        time.sleep(0.4)
    except Exception as exc:
        print(f"[WARN] Could not set ESP32-CAM resolution: {exc}")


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


def read_capture_frame(url: str, timeout: float = 3.0) -> np.ndarray | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = np.frombuffer(resp.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        print(f"Capture error ({url}): {exc}")
        return None


def estimate_camera_center_board_mm(
    src_pts_px: np.ndarray,
    frame_w: int,
    frame_h: int,
    cam_height_mm: float | None,
) -> np.ndarray | None:
    """Estimate camera optical center (Cx, Cy, Cz) in Board Frame (mm) via solvePnP."""
    # Average pixel side length of the 260x260 mm outer square
    side_px = float(np.mean([
        np.linalg.norm(src_pts_px[1] - src_pts_px[0]),
        np.linalg.norm(src_pts_px[2] - src_pts_px[1]),
        np.linalg.norm(src_pts_px[3] - src_pts_px[2]),
        np.linalg.norm(src_pts_px[0] - src_pts_px[3]),
    ]))
    if side_px < 10.0:
        return None

    outer_side_mm = 2.0 * HALF_OUTER_MM  # 260 mm
    if cam_height_mm is not None and cam_height_mm > 50.0:
        # Calibrate effective focal length directly from the measured camera height
        focal_px = cam_height_mm * (side_px / outer_side_mm)
    else:
        # Approximate OV5640 focal length (~65 deg FOV across frame width)
        focal_px = 0.90 * max(frame_w, frame_h)

    K = np.array([
        [focal_px, 0.0, frame_w / 2.0],
        [0.0, focal_px, frame_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        BOARD_OBJ_PTS_3D,
        src_pts_px.astype(np.float64),
        K,
        dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    # Camera center in Board 3D coordinates: C = -R^T * t
    cam_center = (-R.T @ tvec).reshape(3)
    # Ensure Cz is positive (camera above board)
    if cam_center[2] < 0:
        cam_center = -cam_center
    return cam_center


def project_px_to_board_plane(H_px_to_mm: np.ndarray, pt_px: np.ndarray) -> np.ndarray:
    """Project image pixel (u, v) to Board Frame (X0, Y0) on plane Z = 0."""
    p = np.array([pt_px[0], pt_px[1], 1.0], dtype=np.float64)
    q = H_px_to_mm @ p
    return np.array([q[0] / q[2], q[1] / q[2]], dtype=np.float64)


def correct_parallax(
    xy_z0: np.ndarray,
    z_plane_mm: float,
    cam_center_mm: np.ndarray | None,
) -> np.ndarray:
    """Intersect ray from camera center through (X0, Y0, 0) with plane Z = z_plane_mm."""
    if cam_center_mm is None or abs(cam_center_mm[2]) < 1e-3:
        return xy_z0.copy()
    scale = 1.0 - (z_plane_mm / cam_center_mm[2])
    cx, cy = cam_center_mm[0], cam_center_mm[1]
    return np.array([
        cx + scale * (xy_z0[0] - cx),
        cy + scale * (xy_z0[1] - cy),
    ], dtype=np.float64)


def draw_topdown_map(
    robot_l: np.ndarray | None,
    robot_r: np.ndarray | None,
    cemetery_raw: np.ndarray | None,
    cemetery_corr: np.ndarray | None,
    cam_center: np.ndarray | None,
    info_lines: list[str],
) -> np.ndarray:
    """Draw a top-down millimeter map showing the 8x8 board, ID 4, ID 5, and ID 6."""
    canvas_sz = 820
    mm_span = 620.0  # covers -310..+310 mm in X and -340..+280 mm in Y
    px_per_mm = canvas_sz / mm_span
    origin_u = canvas_sz // 2
    origin_v = int(canvas_sz * 0.44)  # board center slightly above middle so robot base fits below

    def mm_to_uv(x_mm: float, y_mm: float) -> tuple[int, int]:
        u = int(round(origin_u + x_mm * px_per_mm))
        v = int(round(origin_v - y_mm * px_per_mm))
        return u, v

    img = np.full((canvas_sz, canvas_sz, 3), 26, dtype=np.uint8)

    # Light coordinate grid every 50 mm
    for g in range(-300, 350, 50):
        u1, v1 = mm_to_uv(g, -350)
        u2, v2 = mm_to_uv(g, 350)
        cv2.line(img, (u1, v1), (u2, v2), (45, 45, 45), 1)
        u1, v1 = mm_to_uv(-350, g)
        u2, v2 = mm_to_uv(350, g)
        cv2.line(img, (u1, v1), (u2, v2), (45, 45, 45), 1)

    # Draw 8x8 chessboard
    sq = GRID_SIDE_MM / 8.0
    half_b = GRID_SIDE_MM / 2.0
    for r in range(8):
        for c in range(8):
            x1 = -half_b + c * sq
            y1 = half_b - r * sq
            x2 = x1 + sq
            y2 = y1 - sq
            col = (210, 210, 200) if (r + c) % 2 == 0 else (95, 115, 95)
            cv2.rectangle(img, mm_to_uv(x1, y1), mm_to_uv(x2, y2), col, -1)

    cv2.rectangle(img, mm_to_uv(-half_b, half_b), mm_to_uv(half_b, -half_b), (0, 255, 0), 2)
    cv2.putText(img, "a8", mm_to_uv(-half_b + 4, half_b - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    cv2.putText(img, "h8", mm_to_uv(half_b - 24, half_b - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    cv2.putText(img, "a1", mm_to_uv(-half_b + 4, -half_b + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    cv2.putText(img, "h1", mm_to_uv(half_b - 24, -half_b + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)

    # Camera nadir point (Cx, Cy)
    if cam_center is not None:
        cu, cv_ = mm_to_uv(cam_center[0], cam_center[1])
        cv2.drawMarker(img, (cu, cv_), (255, 220, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, "CAM", (cu + 8, cv_ - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)

    # Robot markers ID 4 & ID 5
    if robot_l is not None:
        p4 = mm_to_uv(robot_l[0], robot_l[1])
        cv2.circle(img, p4, 7, (255, 140, 0), -1)
        cv2.putText(img, f"ID4 ({robot_l[0]:+.1f},{robot_l[1]:+.1f})", (p4[0] - 50, p4[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 60), 1)
    if robot_r is not None:
        p5 = mm_to_uv(robot_r[0], robot_r[1])
        cv2.circle(img, p5, 7, (255, 140, 0), -1)
        cv2.putText(img, f"ID5 ({robot_r[0]:+.1f},{robot_r[1]:+.1f})", (p5[0] - 30, p5[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 60), 1)
    if robot_l is not None and robot_r is not None:
        cv2.line(img, mm_to_uv(robot_l[0], robot_l[1]), mm_to_uv(robot_r[0], robot_r[1]), (255, 140, 0), 2)

    # Cemetery marker ID 6 (raw vs parallax-corrected)
    if cemetery_raw is not None and cemetery_corr is not None:
        p6_raw = mm_to_uv(cemetery_raw[0], cemetery_raw[1])
        p6_cor = mm_to_uv(cemetery_corr[0], cemetery_corr[1])
        cv2.circle(img, p6_raw, 5, (140, 140, 140), 1)
        cv2.line(img, p6_raw, p6_cor, (0, 200, 255), 1)
        cv2.circle(img, p6_cor, 7, (0, 200, 255), -1)
        cv2.putText(img, f"ID6 ({cemetery_corr[0]:+.1f},{cemetery_corr[1]:+.1f})", (p6_cor[0] - 60, p6_cor[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)

    # HUD text panel at bottom
    panel_h = 26 * len(info_lines) + 18
    cv2.rectangle(img, (0, canvas_sz - panel_h), (canvas_sz, canvas_sz), (15, 15, 15), -1)
    for i, line in enumerate(info_lines):
        cv2.putText(
            img,
            line,
            (12, canvas_sz - panel_h + 22 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
        )
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect all 7 ChessBot ArUco markers (0-6) with Z-parallax correction")
    parser.add_argument("--source", default="http://192.168.1.79/", help="Webcam index, ESP32-CAM IP/URL, or /capture URL")
    parser.add_argument("--res", type=int, default=1024, help="ESP32-CAM square resolution at startup (default 1024, 0 to skip)")
    parser.add_argument("--robot-z", type=float, default=2.0, help="Height of ID 4 & 5 above board surface (mm)")
    parser.add_argument("--cemetery-z", type=float, default=-37.0, help="Height of ID 6 relative to board surface (mm, negative = below)")
    parser.add_argument("--cam-height", type=float, default=505.0, help="Measured camera lens height above board surface (mm)")
    args = parser.parse_args()

    configure_esp32_square_resolution(args.source, args.res)
    source, is_capture = parse_source(args.source)
    print(f"Opening camera source: {source}")
    print(f"Z offsets -> Robot (ID 4,5): {args.robot_z:+.1f} mm | Cemetery (ID 6): {args.cemetery_z:+.1f} mm")
    if args.cam_height is not None:
        print(f"Using measured camera height: {args.cam_height:.1f} mm")
    print("Controls: [S] print snapshot to terminal | [Q / ESC] quit")

    cap = None
    if not is_capture:
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            print(f"Error: unable to open camera source '{source}'!")
            print("If using ESP32-CAM, make sure any browser stream tab is CLOSED.")
            return

    cv2.namedWindow("Original Camera - Markers 0..6", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Original Camera - Markers 0..6", 800, 800)

    printed_res = False
    last_snapshot = ""

    while True:
        if is_capture:
            frame = read_capture_frame(str(source))
            if frame is None:
                continue
        else:
            ret, frame = cap.read()
            if not ret:
                break

        h, w = frame.shape[:2]
        if not printed_res:
            print(f"Frame resolution: {w}x{h}")
            if w < 600 or h < 600:
                print("Warning: low resolution! Set 800x800 / 1024x1024 / 1500x1500 in the ESP32-CAM web UI.")
            printed_res = True

        corners, ids, _ = DETECTOR.detectMarkers(frame)
        marker_map: dict[int, np.ndarray] = {}
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for corner, id_val in zip(corners, ids.flatten()):
                marker_map[int(id_val)] = corner[0]

        # Status bar on Original Camera (all 7 IDs)
        cv2.rectangle(frame, (0, 0), (w, 42), (0, 0, 0), -1)
        x_cursor = 12
        for mid in range(7):
            found = mid in marker_map
            col = (0, 230, 0) if found else (60, 60, 255)
            txt = f"ID{mid}:OK" if found else f"ID{mid}:--"
            cv2.putText(frame, txt, (x_cursor, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
            x_cursor += max(95, w // 8)

        # If all 4 chessboard markers are detected, compute homography + 3D parallax correction
        if all(k in marker_map for k in (0, 1, 2, 3)):
            src_pts = np.array([
                marker_map[0][2],  # Bottom-Right of ID 0 -> a8
                marker_map[1][3],  # Bottom-Left  of ID 1 -> h8
                marker_map[2][0],  # Top-Left     of ID 2 -> h1
                marker_map[3][1],  # Top-Right    of ID 3 -> a1
            ], dtype=np.float32)

            H_px_to_mm = cv2.getPerspectiveTransform(src_pts, BOARD_OBJ_PTS_2D)
            cam_center = estimate_camera_center_board_mm(src_pts, w, h, args.cam_height)

            robot_l = None
            robot_r = None
            cemetery_raw = None
            cemetery_corr = None

            info_lines: list[str] = []
            if cam_center is not None:
                tag = "measured" if args.cam_height is not None else "est."
                info_lines.append(
                    f"Cam 3D ({tag}): Cx={cam_center[0]:+.1f} mm, Cy={cam_center[1]:+.1f} mm, Cz={cam_center[2]:.1f} mm"
                )

            if 4 in marker_map:
                c4_px = marker_map[4].mean(axis=0)
                raw4 = project_px_to_board_plane(H_px_to_mm, c4_px)
                robot_l = correct_parallax(raw4, args.robot_z, cam_center)

            if 5 in marker_map:
                c5_px = marker_map[5].mean(axis=0)
                raw5 = project_px_to_board_plane(H_px_to_mm, c5_px)
                robot_r = correct_parallax(raw5, args.robot_z, cam_center)

            if robot_l is not None and robot_r is not None:
                vec = robot_r - robot_l
                dist_45 = float(np.linalg.norm(vec))
                angle_deg = math.degrees(math.atan2(vec[1], vec[0]))
                mid_45 = (robot_l + robot_r) / 2.0
                info_lines.append(
                    f"Robot (Z={args.robot_z:+.1f}mm): ID4=({robot_l[0]:+.1f},{robot_l[1]:+.1f}) | "
                    f"ID5=({robot_r[0]:+.1f},{robot_r[1]:+.1f})"
                )
                info_lines.append(
                    f"Robot baseline: dist={dist_45:.1f} mm | angle={angle_deg:+.2f} deg | mid=({mid_45[0]:+.1f},{mid_45[1]:+.1f})"
                )
            else:
                missing_r = [f"ID{m}" for m in (4, 5) if m not in marker_map]
                info_lines.append(f"Robot markers missing: {', '.join(missing_r)}")

            if 6 in marker_map:
                c6_px = marker_map[6].mean(axis=0)
                cemetery_raw = project_px_to_board_plane(H_px_to_mm, c6_px)
                cemetery_corr = correct_parallax(cemetery_raw, args.cemetery_z, cam_center)
                shift = float(np.linalg.norm(cemetery_corr - cemetery_raw))
                info_lines.append(
                    f"Cemetery ID6 (Z={args.cemetery_z:+.1f}mm): corr=({cemetery_corr[0]:+.1f},{cemetery_corr[1]:+.1f}) "
                    f"[raw=({cemetery_raw[0]:+.1f},{cemetery_raw[1]:+.1f}), parallax={shift:.1f}mm]"
                )
            else:
                info_lines.append("Cemetery marker ID6: not detected")

            info_lines.append("Keys: [S] print snapshot | [Q / ESC] quit")
            last_snapshot = "\n".join(info_lines[:-1])

            topdown = draw_topdown_map(
                robot_l, robot_r, cemetery_raw, cemetery_corr, cam_center, info_lines
            )
            cv2.imshow("ChessBot Top-Down Map (Board + Robot + Cemetery)", topdown)

        cv2.imshow("Original Camera - Markers 0..6", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("s"), ord("S")) and last_snapshot:
            print("\n=== MARKER SNAPSHOT ===")
            print(last_snapshot)
            print("=======================\n")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
