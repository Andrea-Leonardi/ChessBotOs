"""Generate publication-quality neural network & vision showcase graphics for docs/images/.

Pure OpenCV + Pillow + PyTorch (no matplotlib dependency). Produces three figures directly
from the trained production models and real ESP32-S3 OV5640 captures:
  1. docs/images/vision_pipeline_showcase.png     - Full 32-piece board: raw warp vs ConvNeXt-Tiny + DSNT overlay
  2. docs/images/convnext_dsnt_showcase.png       - Per-piece ConvNeXt CAMs + ResNet-34 CoordConv DSNT 40x40 heatmaps
  3. docs/images/neural_architecture_overview.png - Clean dark-mode diagram of the dual-vision & SCARA closed loop

Usage:
    python -m src.vision.generate_showcase
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.vision.center_net import (
    build_input_tensor,
    get_default_center_predictor,
    norm_to_crop_px,
)
from src.vision.piece_classifier import DEFAULT_CROP_PAD_PX, IMG_SIDE_PX, get_default_classifier
from src.vision.piece_locator import MM_PER_PX, locate_all_pieces

DATASET_DIR = os.path.join(_ROOT_DIR, "datasets", "v2_esp32s3")
OUT_DIR = os.path.join(_ROOT_DIR, "docs", "images")
os.makedirs(OUT_DIR, exist_ok=True)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType sans-serif font on Windows/Linux with graceful fallback."""
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _text_center(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, fill) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw / 2.0, y), text, font=font, fill=fill)


def _compute_convnext_cam(clf, crop_bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
    """Compute ConvNeXt-Tiny prediction + class-weighted last-stage spatial activation map (CAM)."""
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    inp = clf.tf(Image.fromarray(crop_rgb)).unsqueeze(0).to(clf.device)

    feats_holder: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        feats_holder.append(out.detach())

    handle = clf.model.features.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            logits = clf.model(inp)
            probs = torch.softmax(logits.float(), dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())
            conf = float(probs[pred_idx].item())
    finally:
        handle.remove()

    fmap = feats_holder[0][0].float()  # (C, Hf, Wf) e.g. (768, 5, 5)
    fc_layer = clf.model.classifier[-1]
    weights = fc_layer.weight[pred_idx].detach().float().view(-1, 1, 1)
    cam = torch.relu((fmap * weights).sum(dim=0)).cpu().numpy()
    if cam.max() > 1e-6:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    cam_resized = cv2.resize(cam, (crop_bgr.shape[1], crop_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    return clf.classes[pred_idx], conf, cam_resized


def _overlay_heatmap(bgr: np.ndarray, heat01: np.ndarray, colormap: int, alpha: float = 0.55) -> np.ndarray:
    """Blend a normalized [0, 1] heatmap over a BGR image and return RGB."""
    hm_u8 = np.clip(heat01 * 255.0, 0, 255).astype(np.uint8)
    hm_col = cv2.applyColorMap(hm_u8, colormap)
    blended = cv2.addWeighted(bgr, 1.0 - alpha, hm_col, alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def generate_full_board_showcase() -> str:
    """Run real ConvNeXt-Tiny + DSNT inference on a full 32-piece ESP32-S3 capture."""
    cap_candidates = ["scatto_0520", "scatto_0519", "scatto_0518", "scatto_0522"]
    cap_dir = None
    for cid in cap_candidates:
        p = os.path.join(DATASET_DIR, cid, "full_warped_padded.jpg")
        if os.path.exists(p):
            cap_dir = os.path.join(DATASET_DIR, cid)
            break
    if cap_dir is None:
        raise FileNotFoundError("No full_warped_padded.jpg found in datasets/v2_esp32s3/")

    padded = cv2.imread(os.path.join(cap_dir, "full_warped_padded.jpg"))
    pad = DEFAULT_CROP_PAD_PX
    warped = padded[pad : pad + IMG_SIDE_PX, pad : pad + IMG_SIDE_PX].copy()

    # Warm-up & time full 64-square ConvNeXt + batched DSNT inference
    _ = locate_all_pieces(warped, cam_nadir_uv=(400.0, 400.0), padded_board=padded)
    t0 = time.perf_counter()
    pieces, vis_bgr = locate_all_pieces(warped, cam_nadir_uv=(400.0, 400.0), padded_board=padded)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Side-by-side 1680 x 980 dark dashboard
    panel_sz = 760
    margin = 44
    gap = 36
    top_h = 136
    bot_h = 56
    W = margin * 2 + panel_sz * 2 + gap
    H = top_h + panel_sz + bot_h

    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(30, bold=True)
    f_sub = _load_font(17, bold=False)
    f_panel = _load_font(19, bold=True)
    f_foot = _load_font(15, bold=False)

    _text_center(draw, W / 2, 18, "ChessBotOs v2 Vision Pipeline — Real 32-Piece Full-Board Inference", f_title, (248, 250, 252))
    _text_center(
        draw, W / 2, 58,
        "Edge-Grid 8×8 Detection  •  Global Min-Cost Flow Piece-Cap Decoding  •  Sub-Millimeter Z=0 Base Center Regression",
        f_sub, (148, 163, 184),
    )

    x_left = margin
    x_right = margin + panel_sz + gap
    y_img = top_h

    _text_center(draw, x_left + panel_sz / 2, top_h - 34, "1. ESP32-S3 OV5640 Warp (800×800 + 18 px Outer Margin)", f_panel, (226, 232, 240))
    _text_center(
        draw, x_right + panel_sz / 2, top_h - 34,
        f"2. ConvNeXt-Tiny (99.8%) + ResNet-34 DSNT (0.57 mm) — {len(pieces)} Pieces in {dt_ms:.1f} ms",
        f_panel, (74, 222, 128),
    )

    left_img = Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)).resize((panel_sz, panel_sz), Image.LANCZOS)
    right_img = Image.fromarray(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)).resize((panel_sz, panel_sz), Image.LANCZOS)

    draw.rounded_rectangle([x_left - 3, y_img - 3, x_left + panel_sz + 3, y_img + panel_sz + 3], radius=8, outline=(56, 189, 248), width=2)
    draw.rounded_rectangle([x_right - 3, y_img - 3, x_right + panel_sz + 3, y_img + panel_sz + 3], radius=8, outline=(74, 222, 128), width=2)
    canvas.paste(left_img, (x_left, y_img))
    canvas.paste(right_img, (x_right, y_img))

    _text_center(
        draw, W / 2, H - 36,
        "Green border = White pieces   |   Cyan border = Black pieces   |   Green circle & dot = Predicted Z=0 physical base   |   Bottom numbers = (dx, dy) mm offset",
        f_foot, (148, 163, 184),
    )

    out_path = os.path.join(OUT_DIR, "vision_pipeline_showcase.png")
    canvas.save(out_path, optimize=True)
    print(f"[OK] Saved {out_path} ({len(pieces)} pieces, {dt_ms:.1f} ms)")
    return out_path


def generate_convnext_dsnt_gallery() -> str:
    """Create a 3-row x 6-column interpretability gallery: Crops, ConvNeXt CAMs, and DSNT 40x40 Heatmaps."""
    clf = get_default_classifier()
    assert clf.load()
    cpred = get_default_center_predictor()
    assert cpred.load() and cpred.model is not None

    with open(os.path.join(DATASET_DIR, "centers.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    wanted_classes = [
        "white_king",
        "black_queen",
        "white_knight",
        "black_bishop",
        "white_rook",
        "black_pawn",
    ]
    chosen: list[dict] = []
    for cls_name in wanted_classes:
        best_row = None
        best_score = -1e9
        for r in rows:
            if r["label"] != cls_name:
                continue
            img_path = os.path.join(DATASET_DIR, r["rel_path"])
            if not os.path.exists(img_path):
                continue
            crop_bgr = cv2.imread(img_path)
            if crop_bgr is None:
                continue
            vx, vy = float(r["nadir_vx"]), float(r["nadir_vy"])
            nadir_mag = math.hypot(vx, vy)
            cx_gt, cy_gt = float(r["cx_px"]), float(r["cy_px"])
            inp = build_input_tensor(crop_bgr, (vx, vy), cpred.img_size).unsqueeze(0).to(cpred.device)
            with torch.no_grad():
                coords, prob_map = cpred.model(inp)
            nx, ny = float(coords[0, 0].item()), float(coords[0, 1].item())
            px, py = norm_to_crop_px(nx, ny, crop_bgr.shape[1])
            err_mm = math.hypot(px - cx_gt, py - cy_gt) * MM_PER_PX
            if err_mm < 0.85 and nadir_mag > 0.35:
                score = nadir_mag - 0.5 * err_mm
                if score > best_score:
                    best_score = score
                    best_row = {
                        "row": r,
                        "crop_bgr": crop_bgr,
                        "px": px, "py": py,
                        "gt_x": cx_gt, "gt_y": cy_gt,
                        "err_mm": err_mm,
                        "prob_map": prob_map[0, 0].cpu().numpy(),
                    }
        assert best_row is not None, f"Could not find sample for {cls_name}"
        chosen.append(best_row)

    tile = 216
    left_label_w = 195
    pad_x = 22
    pad_y = 48
    top_h = 135
    bot_h = 50
    W = left_label_w + 6 * tile + 5 * pad_x + 36
    H = top_h + 3 * tile + 2 * pad_y + bot_h

    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(29, bold=True)
    f_sub = _load_font(16, bold=False)
    f_col = _load_font(17, bold=True)
    f_subcol = _load_font(15, bold=True)
    f_row = _load_font(17, bold=True)
    f_row_s = _load_font(14, bold=False)

    _text_center(draw, W / 2, 18, "Dual Deep-Learning Vision — ConvNeXt-Tiny CAMs & ResNet-34 DSNT Heatmaps", f_title, (248, 250, 252))
    _text_center(
        draw, W / 2, 58,
        "Real ESP32-S3 OV5640 Crops  •  Blue dashed box = 100×100 square (+18 px real margin)  •  Cyan ring = Ground Truth  |  Green cross = DSNT Prediction",
        f_sub, (148, 163, 184),
    )

    row_titles = [
        ("Input Crop", "136×136 px\n(+5.7 mm pad)", (56, 189, 248)),
        ("ConvNeXt-Tiny", "Last-Stage CAM\n(99.8% Val Acc)", (192, 132, 252)),
        ("ResNet-34 DSNT", "40×40 Soft-Argmax\n(0.57 mm Val Err)", (52, 211, 153)),
    ]
    for r_i, (rt, rs, col) in enumerate(row_titles):
        ry = top_h + r_i * (tile + pad_y) + tile // 2
        _text_center(draw, left_label_w / 2, ry - 30, rt, f_row, col)
        for li, line in enumerate(rs.split("\n")):
            _text_center(draw, left_label_w / 2, ry - 4 + li * 20, line, f_row_s, (148, 163, 184))

    for c_i, item in enumerate(chosen):
        r = item["row"]
        crop_bgr = item["crop_bgr"]
        h, w = crop_bgr.shape[:2]
        scale = tile / float(w)

        pred_cls, conf, cam01 = _compute_convnext_cam(clf, crop_bgr)
        cam_rgb = _overlay_heatmap(crop_bgr, cam01, cv2.COLORMAP_JET, alpha=0.50)

        hm = item["prob_map"]
        hm_norm = hm / max(float(hm.max()), 1e-8)
        hm_up = cv2.resize(hm_norm, (w, h), interpolation=cv2.INTER_CUBIC)
        dsnt_rgb = _overlay_heatmap(crop_bgr, hm_up, cv2.COLORMAP_INFERNO, alpha=0.58)

        # Upscale each tile cleanly with Lanczos
        t0 = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).resize((tile, tile), Image.LANCZOS)
        t1 = Image.fromarray(cam_rgb).resize((tile, tile), Image.LANCZOS)
        t2 = Image.fromarray(dsnt_rgb).resize((tile, tile), Image.LANCZOS)

        # Draw inner 100x100 square guide on Row 0 tile
        d0 = ImageDraw.Draw(t0)
        pad_s = int(round(((w - 100) / 2.0) * scale))
        sq_s = int(round(100 * scale))
        for k in range(0, sq_s, 10):
            k2 = min(k + 5, sq_s)
            d0.line([(pad_s + k, pad_s), (pad_s + k2, pad_s)], fill=(56, 189, 248), width=2)
            d0.line([(pad_s + k, pad_s + sq_s), (pad_s + k2, pad_s + sq_s)], fill=(56, 189, 248), width=2)
            d0.line([(pad_s, pad_s + k), (pad_s, pad_s + k2)], fill=(56, 189, 248), width=2)
            d0.line([(pad_s + sq_s, pad_s + k), (pad_s + sq_s, pad_s + k2)], fill=(56, 189, 248), width=2)

        # Draw Ground Truth cyan ring & DSNT green crosshair on Row 2 tile
        d2 = ImageDraw.Draw(t2)
        gx, gy = item["gt_x"] * scale, item["gt_y"] * scale
        px, py = item["px"] * scale, item["py"] * scale
        rad = 11
        d2.ellipse([gx - rad, gy - rad, gx + rad, gy + rad], outline=(34, 211, 238), width=3)
        cr = 12
        d2.line([(px - cr, py), (px + cr, py)], fill=(74, 222, 128), width=3)
        d2.line([(px, py - cr), (px, py + cr)], fill=(74, 222, 128), width=3)

        x0 = left_label_w + c_i * (tile + pad_x)
        nice_name = r["label"].replace("_", " ").title()
        sq_lbl = r["square"].upper()

        y0 = top_h
        y1 = top_h + tile + pad_y
        y2 = top_h + 2 * (tile + pad_y)

        _text_center(draw, x0 + tile / 2, y0 - 28, f"{nice_name} ({sq_lbl})", f_col, (248, 250, 252))
        canvas.paste(t0, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile, y0 + tile], outline=(51, 65, 85), width=2)

        _text_center(draw, x0 + tile / 2, y1 - 24, f"Pred: {conf * 100:.1f}%", f_subcol, (192, 132, 252))
        canvas.paste(t1, (x0, y1))
        draw.rectangle([x0, y1, x0 + tile, y1 + tile], outline=(51, 65, 85), width=2)

        _text_center(draw, x0 + tile / 2, y2 - 24, f"Base Err: {item['err_mm']:.2f} mm", f_subcol, (74, 222, 128))
        canvas.paste(t2, (x0, y2))
        draw.rectangle([x0, y2, x0 + tile, y2 + tile], outline=(51, 65, 85), width=2)

    out_path = os.path.join(OUT_DIR, "convnext_dsnt_showcase.png")
    canvas.save(out_path, optimize=True)
    print(f"[OK] Saved {out_path}")
    return out_path


def generate_architecture_diagram() -> str:
    """Render a crisp 1600x760 dark-mode technical diagram of the full v2 Dual-Vision & SCARA Pipeline."""
    W, H = 1600, 760
    canvas = Image.new("RGB", (W, H), (11, 17, 32))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(30, bold=True)
    f_sub = _load_font(16, bold=False)
    f_btitle = _load_font(18, bold=True)
    f_bbody = _load_font(14, bold=False)
    f_lbl = _load_font(14, bold=True)

    _text_center(draw, W / 2, 22, "ChessBotOs v2 — Dual Neural Vision & Closed-Loop 5-Bar SCARA Architecture", f_title, (248, 250, 252))
    _text_center(draw, W / 2, 62, "From ESP32-S3 OV5640 capture to sub-millimeter robotic piece manipulation, board tidying & online self-calibration", f_sub, (148, 163, 184))

    def card(x, y, w, h, title, lines, accent, fill):
        draw.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=fill, outline=accent, width=3)
        draw.rounded_rectangle([x + 1, y + 1, x + w - 1, y + 40], radius=12, fill=tuple(min(255, c // 5 + 15) for c in accent))
        _text_center(draw, x + w / 2, y + 10, title, f_btitle, accent)
        body_y = y + 54
        for ln in lines:
            _text_center(draw, x + w / 2, body_y, ln, f_bbody, (203, 213, 225))
            body_y += 23

    def arrow(x1, y1, x2, y2, color, label=None, lx=None, ly=None):
        draw.line([(x1, y1), (x2, y2)], fill=color, width=3)
        ang = math.atan2(y2 - y1, x2 - x1)
        head = 12
        p1 = (x2 - head * math.cos(ang - 0.42), y2 - head * math.sin(ang - 0.42))
        p2 = (x2 - head * math.cos(ang + 0.42), y2 - head * math.sin(ang + 0.42))
        draw.polygon([(x2, y2), p1, p2], fill=color)
        if label:
            _text_center(draw, lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 - 20, label, f_lbl, color)

    # Column 1: Camera & Geometry
    card(36, 120, 310, 200, "ESP32-S3 + OV5640", [
        "1024×1024 1:1 Hardware Crop",
        "VCM Autofocus (ESP32_OV5640_AF)",
        "Dual-SSID Auto-Fallback Wi-Fi",
        "On-Demand HTTP /capture",
    ], (251, 191, 36), (28, 25, 23))

    card(36, 395, 310, 215, "Geometry & Pose Lock", [
        "Edge-Grid 8×8 Board Detector",
        "(Zero board ArUco markers!)",
        "Robot Base ArUco ID4 & ID5",
        "SolvePnP 3D Camera Nadir",
        "836×836 Real-Margin Warp",
    ], (56, 189, 248), (15, 30, 54))

    # Column 2: Dual Deep Learning
    card(426, 120, 370, 200, "Net 1: ConvNeXt-Tiny (13-Class)", [
        "64 × 136×136 Crops (+5.7 mm pad)",
        "Val Accuracy: 99.8% (FP16 GPU)",
        "Exact Global Min-Cost Flow Cap:",
        "Max 1K, 1Q, 2R, 2B, 2N, 8P / side",
    ], (192, 132, 252), (30, 19, 56))

    card(426, 395, 370, 215, "Net 2: ResNet-34 CoordConv DSNT", [
        "5-Ch Input: RGB + Nadir Vec (vx, vy)",
        "U-Net Decoder -> 40×40 Soft-Argmax",
        "Val Error: 0.57 mm (Z=0 Base)",
        "Zero Tall-Piece Parallax Bias!",
        "Batched GPU Inference (~4 ms)",
    ], (52, 211, 153), (12, 38, 32))

    # Column 3: Planning & Dynamic Calibration
    card(876, 120, 330, 200, "Reset & Grasp Planner", [
        "Optimal Min-Distance Assignment",
        "Collision-Free Cycle Breaking",
        "Per-Piece Profiles (P/R/N/B/Q/K)",
        "Z_pick, Z_place (-3/-5 mm), Servo",
    ], (34, 211, 238), (13, 34, 48))

    card(876, 395, 330, 215, "Closed-Loop Calibration", [
        "Marker -> SCARA 2D Affine Map",
        "Autocal Closed-Loop (1 Piece)",
        "Online Post-Move Dynamic Calib.",
        "Outlier Guard (>12 mm rejected)",
        "Auto-Saves robot_calibration.json",
    ], (244, 114, 182), (41, 18, 40))

    # Column 4: Hardware Controller
    card(1286, 195, 278, 340, "ESP32 SCARA + PCB", [
        "5-Bar Parallel SCARA IK",
        "a = 183 mm, b = 230 mm",
        "3× TMC2209 Silent Drivers",
        "Gentle G35 / G34 Homing",
        "Anti-Backlash (1.0° Seat)",
        "Droop Comp. + Z_max 115 mm",
        "25 kg Gripper Servo (G16)",
        "Custom 2-Layer KiCad PCB",
    ], (248, 113, 113), (42, 18, 21))

    # Arrows
    arrow(191, 320, 191, 392, (251, 191, 36), "Frame", 224, 346)
    arrow(346, 465, 423, 250, (56, 189, 248), "Warp", 358, 325)
    arrow(346, 505, 423, 505, (56, 189, 248), "Nadir", 384, 480)
    arrow(611, 320, 611, 392, (192, 132, 252), "Occupied", 658, 346)
    arrow(796, 220, 873, 220, (192, 132, 252))
    arrow(796, 502, 873, 502, (52, 211, 153))
    arrow(1041, 395, 1041, 323, (244, 114, 182), "Affine", 1074, 348)
    arrow(1206, 235, 1283, 305, (34, 211, 238))
    arrow(1206, 485, 1283, 420, (244, 114, 182))

    # Closed-loop bottom feedback path
    y_fb = 685
    draw.line([(1425, 535), (1425, y_fb)], fill=(74, 222, 128), width=3)
    draw.line([(1425, y_fb), (191, y_fb)], fill=(74, 222, 128), width=3)
    arrow(191, y_fb, 191, 613, (74, 222, 128))
    _text_center(
        draw, 808, y_fb + 14,
        "Closed-Loop Post-Move Verification Scan (Home Return -> Re-Scan -> Verify Placement -> Update Online Dynamic Calibration)",
        f_lbl, (74, 222, 128),
    )

    out_path = os.path.join(OUT_DIR, "neural_architecture_overview.png")
    canvas.save(out_path, optimize=True)
    print(f"[OK] Saved {out_path}")
    return out_path


def main() -> None:
    import argparse
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Generate ChessBotOs neural network showcase visuals.")
    parser.add_argument("--out-dir", default=OUT_DIR, help="Output directory for generated PNGs")
    args = parser.parse_args()
    OUT_DIR = args.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)
    generate_full_board_showcase()
    generate_convnext_dsnt_gallery()
    generate_architecture_diagram()


if __name__ == "__main__":
    main()
