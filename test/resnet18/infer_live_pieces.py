import argparse
import os
import time
import urllib.request
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_resnet18_pieces.pth")

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, cv2.aruco.DetectorParameters())

GRID_SIDE_MM = 256.0
IMG_SIDE_PX = 800
CELL_SIZE = IMG_SIDE_PX // 8
OFFSET_MM = 2.0

px_per_mm = IMG_SIDE_PX / GRID_SIDE_MM
off_px = OFFSET_MM * px_per_mm

DST_POINTS = np.array([
    [-off_px, -off_px],
    [IMG_SIDE_PX + off_px, -off_px],
    [IMG_SIDE_PX + off_px, IMG_SIDE_PX + off_px],
    [-off_px, IMG_SIDE_PX + off_px],
], dtype="float32")

SHORT_NAME = {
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


def load_model(model_path: str, device: torch.device) -> tuple[nn.Module, list[str]]:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Run train_resnet18_pieces.py first.")

    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    classes = ckpt["classes"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, classes


def draw_board_predictions(
    board_img: np.ndarray,
    preds: list[tuple[str, float]],
    fps: float,
) -> np.ndarray:
    vis = board_img.copy()

    for r in range(8):
        for c in range(8):
            label, conf = preds[r * 8 + c]
            x1, y1 = c * CELL_SIZE, r * CELL_SIZE
            x2, y2 = x1 + CELL_SIZE, y1 + CELL_SIZE

            if label == "empty":
                cv2.rectangle(vis, (x1, y1), (x2, y2), (90, 90, 90), 1)
                continue

            color = (0, 220, 0) if label.startswith("white_") else (0, 200, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            short = SHORT_NAME.get(label, label)
            cv2.putText(vis, short, (x1 + 8, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(vis, f"{conf * 100:.0f}%", (x1 + 8, y1 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cv2.rectangle(vis, (0, 0), (IMG_SIDE_PX, 32), (0, 0, 0), -1)
    cv2.putText(vis, f"ResNet18 (13 classes) | FPS: {fps:.1f} | Q: Quit", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return vis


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
    """Return (source, is_capture_url). Accepts webcam index, ESP32 IP/URL, or stream/capture URL."""
    s = raw.strip()
    if s.isdigit():
        return int(s), False
    if not s.startswith(("http://", "https://")):
        s = "http://" + s
    if "/capture" in s:
        return s, True
    if ":81" in s or "/stream" in s:
        return s, False
    # Base ESP32-CAM URL like http://192.168.1.79/ -> stream on port 81
    base = s.rstrip("/")
    return f"{base}:81/stream", False


def read_capture_frame(url: str, timeout: float = 3.0) -> np.ndarray | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = np.frombuffer(resp.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        print(f"Capture error ({url}): {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 13-class ResNet-18 chess piece inference")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0), ESP32-CAM IP/URL (e.g. http://192.168.1.79/), or /capture URL",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=1024,
        help="ESP32-CAM square resolution at startup (default 1024, 0 to skip)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Live inference (13 classes) on: {device}")

    model, classes = load_model(MODEL_PATH, device)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    configure_esp32_square_resolution(args.source, args.res)
    source, is_capture = parse_source(args.source)
    print(f"Opening camera source: {source}")

    cap = None
    if not is_capture:
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            print(f"Error: unable to open camera source '{source}'!")
            print("If using ESP32-CAM, make sure any browser stream tab is CLOSED.")
            return

    cv2.namedWindow("Original Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Original Camera", 800, 800)

    printed_res = False
    prev_t = time.time()
    while True:
        if is_capture:
            frame = read_capture_frame(str(source))
            if frame is None:
                continue
        else:
            ret, frame = cap.read()
            if not ret:
                break

        if not printed_res:
            h, w = frame.shape[:2]
            print(f"Frame resolution: {w}x{h}")
            if w < 600 or h < 600:
                print("Warning: low resolution detected! Set a higher resolution (e.g. 800x800 / 1024x1024) on the ESP32-CAM web UI.")
            printed_res = True

        corners, ids, _ = DETECTOR.detectMarkers(frame)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            marker_map = {id_val: corner[0] for corner, id_val in zip(corners, ids.flatten())}

            if all(k in marker_map for k in (0, 1, 2, 3)):
                src_points = np.array([
                    marker_map[0][2],
                    marker_map[1][3],
                    marker_map[2][0],
                    marker_map[3][1],
                ], dtype="float32")

                M = cv2.getPerspectiveTransform(src_points, DST_POINTS)
                board_clean = cv2.warpPerspective(frame, M, (IMG_SIDE_PX, IMG_SIDE_PX))

                batch_tensors = []
                for r in range(8):
                    for c in range(8):
                        x1, y1 = c * CELL_SIZE, r * CELL_SIZE
                        cell_bgr = board_clean[y1:y1 + CELL_SIZE, x1:x1 + CELL_SIZE]
                        cell_rgb = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2RGB)
                        batch_tensors.append(tf(Image.fromarray(cell_rgb)))

                batch = torch.stack(batch_tensors).to(device, non_blocking=True)
                with torch.no_grad():
                    probs = torch.softmax(model(batch), dim=1)
                    confs, pred_idxs = probs.max(dim=1)

                preds = [(classes[i.item()], float(c.item())) for i, c in zip(pred_idxs, confs)]
                now = time.time()
                fps = 1.0 / max(1e-6, now - prev_t)
                prev_t = now

                cv2.imshow("Chessboard ResNet18 (13 classes)", draw_board_predictions(board_clean, preds, fps))

        cv2.imshow("Original Camera", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
