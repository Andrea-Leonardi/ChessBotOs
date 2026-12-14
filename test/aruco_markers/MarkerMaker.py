import os
import cv2
import numpy as np
from PIL import Image

# 1. Physical settings (300 DPI on A4 sheet: 210 x 297 mm)
DPI = 300
mm_to_px = DPI / 25.4  # ~11.811 pixels per millimeter

a4_width = int(round(210 * mm_to_px))   # 2480 px
a4_height = int(round(297 * mm_to_px))  # 3508 px

# Create a blank white A4 sheet
a4_sheet = np.ones((a4_height, a4_width), dtype=np.uint8) * 255

# 2. Physical dimensions of the marker (15x15 mm black + 2 mm white border = 19x19 mm)
black_side_mm = 15.0
white_border_mm = 2.0

side_px = int(round(black_side_mm * mm_to_px))      # 177 px
border_px = int(round(white_border_mm * mm_to_px))  # 24 px

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Marker layout on the A4 sheet: (id, short_label, sub_label, row, col)
# IMPORTANT: Keep ALL markers upright (label at bottom, facing the Robot / rank 1 side)
MARKERS = [
    # Row 0: 4 chessboard corners (clockwise from a8)
    (0, "ID 0 - a8",      "Top-Left (Human L)",     0, 0),
    (1, "ID 1 - h8",      "Top-Right (Human R)",    0, 1),
    (2, "ID 2 - h1",      "Bot-Right (Robot R)",    0, 2),
    (3, "ID 3 - a1",      "Bot-Left (Robot L)",     0, 3),
    # Row 1: 2 robot base calibration markers + 1 discard tray marker
    (4, "ID 4 - ROBOT L", "Base Left (Z=board)",    1, 0),
    (5, "ID 5 - ROBOT R", "Base Right (Z=board)",   1, 1),
    (6, "ID 6 - DISCARD", "Discard Tray (optional)", 1, 2),
]

# Title
cv2.putText(
    a4_sheet,
    "ChessBot ArUco Markers (DICT_4X4_50 | 15x15 mm black + 2 mm white border = 19x19 mm)",
    (160, 130),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.15,
    0,
    3,
)
cv2.putText(
    a4_sheet,
    "Print at 100% / Actual Size (no scaling). Keep ALL markers upright with label at the BOTTOM.",
    (160, 185),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.85,
    60,
    2,
)

# 3. Draw markers in 2 clean rows
x_origin = 200
y_origin = 280
col_pitch = 560
row_pitch = 430

for marker_id, label, sub_label, row, col in MARKERS:
    marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, side_px)

    x_start = x_origin + col * col_pitch
    y_start = y_origin + row * row_pitch

    # Paste the black square onto the A4 sheet
    a4_sheet[y_start : y_start + side_px, x_start : x_start + side_px] = marker

    # Thin gray cutting guide (exact 19x19 mm outer border)
    cv2.rectangle(
        a4_sheet,
        (x_start - border_px, y_start - border_px),
        (x_start + side_px + border_px, y_start + side_px + border_px),
        160,
        2,
    )

    # Labels below the cutting box (cut them off when sticking, use them to orient!)
    cv2.putText(
        a4_sheet,
        label,
        (x_start - border_px, y_start + side_px + border_px + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        0,
        2,
    )
    cv2.putText(
        a4_sheet,
        sub_label,
        (x_start - border_px, y_start + side_px + border_px + 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        80,
        2,
    )

# 4. Scale verification ruler (100 mm)
ruler_x = 200
ruler_y = 1230
ruler_len_px = int(round(100.0 * mm_to_px))
cv2.line(a4_sheet, (ruler_x, ruler_y), (ruler_x + ruler_len_px, ruler_y), 0, 3)
for mm in range(0, 101, 10):
    tx = ruler_x + int(round(mm * mm_to_px))
    tick_h = 26 if mm % 50 == 0 else 15
    cv2.line(a4_sheet, (tx, ruler_y - tick_h), (tx, ruler_y + tick_h), 0, 2)
cv2.putText(
    a4_sheet,
    "Scale check: 100.0 mm (verify with ruler after printing!)",
    (ruler_x, ruler_y + 62),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.85,
    0,
    2,
)

# 5. Placement diagram (top-down view, Robot at bottom / rank 1, Human at top / rank 8)
diag_top = 1480
board_sz = 920
bx1 = (a4_width - board_sz) // 2
by1 = diag_top + 210
bx2 = bx1 + board_sz
by2 = by1 + board_sz

cv2.putText(
    a4_sheet,
    "PLACEMENT MAP (Top-Down View - ALL markers upright as printed above)",
    (240, diag_top),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.05,
    0,
    3,
)
cv2.putText(
    a4_sheet,
    "HUMAN SIDE (Rank 8 - far from robot)",
    (bx1 + 110, by1 - 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.95,
    0,
    2,
)

# Draw 8x8 schematic board
cell = board_sz // 8
for r in range(8):
    for c in range(8):
        if (r + c) % 2 == 1:
            cv2.rectangle(
                a4_sheet,
                (bx1 + c * cell, by1 + r * cell),
                (bx1 + (c + 1) * cell, by1 + (r + 1) * cell),
                230,
                -1,
            )
cv2.rectangle(a4_sheet, (bx1, by1), (bx2, by2), 0, 4)

# Corner labels inside the schematic board
cv2.putText(a4_sheet, "a8", (bx1 + 18, by1 + 65), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
cv2.putText(a4_sheet, "h8", (bx2 - 80, by1 + 65), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
cv2.putText(a4_sheet, "a1", (bx1 + 18, by2 - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
cv2.putText(a4_sheet, "h1", (bx2 - 80, by2 - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)

# Corner marker boxes (touching outer corners of 8x8 grid with 2 mm white border)
box = 140
corner_boxes = [
    (bx1 - box, by1 - box, "ID 0", "corner [2] -> a8"),
    (bx2,       by1 - box, "ID 1", "corner [3] -> h8"),
    (bx2,       by2,       "ID 2", "corner [0] -> h1"),
    (bx1 - box, by2,       "ID 3", "corner [1] -> a1"),
]
for cx, cy, title, hint in corner_boxes:
    cv2.rectangle(a4_sheet, (cx, cy), (cx + box, cy + box), 0, 3)
    cv2.putText(a4_sheet, title, (cx + 22, cy + 78), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)
    hint_x = cx - 190 if cx < bx1 else cx + box + 20
    cv2.putText(a4_sheet, hint, (hint_x, cy + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 40, 2)

# Robot base markers below rank 1
rob_y = by2 + 230
cv2.rectangle(a4_sheet, (bx1 + 80, rob_y - 30), (bx2 - 80, rob_y + 210), 120, 3)
cv2.putText(
    a4_sheet,
    "ROBOT BASE (Rank 1 side - markers at SAME Z height as board!)",
    (bx1 - 95, rob_y + 275),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    0,
    2,
)
for rx, rlabel in [(bx1 + 180, "ID 4"), (bx2 - 180 - box, "ID 5")]:
    cv2.rectangle(a4_sheet, (rx, rob_y + 20), (rx + box, rob_y + 20 + box), 0, 3)
    cv2.putText(a4_sheet, rlabel, (rx + 22, rob_y + 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)

# Save both PNG (with 300 DPI metadata) and exact A4 1:1 PDF next to this script
out_dir = os.path.dirname(os.path.abspath(__file__))
png_path = os.path.join(out_dir, "stampa_A4_markers_15mm.png")
pdf_path = os.path.join(out_dir, "stampa_A4_markers_15mm.pdf")

pil_img = Image.fromarray(a4_sheet, mode="L")
pil_img.save(png_path, dpi=(DPI, DPI))
pil_img.convert("RGB").save(pdf_path, "PDF", resolution=float(DPI))

print(f"Created {png_path}")
print(f"Created {pdf_path}")
