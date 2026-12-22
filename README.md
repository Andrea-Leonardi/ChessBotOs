# ChessBotOs

**End-to-end autonomous physical chess-playing robot** combining a custom 3D-printed **5-bar parallel SCARA manipulator**, a **dual deep-learning computer vision pipeline (`ConvNeXt-Tiny` 99.8% + `ResNet-34 CoordConv DSNT` 0.57 mm)**, **closed-loop dynamic self-calibration**, **collision-free automatic board tidying**, **distributed ESP32 firmware**, and a **custom 2-layer KiCad mainboard PCB**.

![Status](https://img.shields.io/badge/Status-Active%20Development-10B981?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/ConvNeXt--Tiny-99.8%25%20Val%20Acc-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![DSNT](https://img.shields.io/badge/ResNet--34%20DSNT-0.57%20mm%20Base%20Err-10B981?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Edge--Grid%20%2B%20ArUco-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![ESP32](https://img.shields.io/badge/ESP32--S3%20%2F%20ESP32-C%2B%2B%20Arduino-E7352C?style=flat-square&logo=espressif&logoColor=white)
![KiCad](https://img.shields.io/badge/KiCad-10.0%20PCB%20v1.5-314CB0?style=flat-square&logo=kicad&logoColor=white)
![Blender](https://img.shields.io/badge/Blender-3D%20CAD-F5792A?style=flat-square&logo=blender&logoColor=white)

> **v2 Production Pipeline Live:** The full production stack now lives in `src/` — featuring markerless 8×8 edge-grid board detection, dual GPU neural networks (`ConvNeXt-Tiny` + `ResNet-34 DSNT`), exact global max-piece-count decoding, closed-loop visual auto-calibration + online post-move dynamic calibration, per-piece grasp profiles, and an automatic collision-free board reset planner.

---

## Visual Showcase

### Real 32-Piece Full-Board AI Inference (`ConvNeXt-Tiny` + `ResNet-34 DSNT`)
<p align="center">
  <img src="docs/images/vision_pipeline_showcase.png" alt="ChessBotOs v2 Full 32-Piece Vision Inference Showcase" width="100%" />
</p>

### Neural Network Interpretability — Semantic CAMs vs. Sub-Millimeter Z=0 Base Heatmaps
Notice how **ConvNeXt-Tiny** focuses on each piece's distinctive crown/head (preserved even on board edges thanks to the `+18 px` / `+5.7 mm` real outer pixel margin), while **ResNet-34 + CoordConv + DSNT** ignores perspective lean and locks onto the physical `Z = 0` wooden base within **0.10–0.57 mm**:
<p align="center">
  <img src="docs/images/convnext_dsnt_showcase.png" alt="ConvNeXt-Tiny CAMs and ResNet-34 DSNT 40x40 Base Heatmaps" width="100%" />
</p>

### System Architecture & Custom Mainboard PCB v1.5
<table>
  <tr>
    <td align="center" width="58%">
      <img src="docs/images/neural_architecture_overview.png" alt="ChessBotOs v2 Dual Neural Vision and Closed-Loop SCARA Architecture" />
      <br />
      <sub><b>ChessBotOs v2 Architecture</b> — End-to-end dual-network vision, global piece-cap decoding, dynamic calibration & SCARA control loop</sub>
    </td>
    <td align="center" width="42%">
      <img src="docs/images/pcb_mainboard_3d.png" alt="ChessBot Mainboard v1.5 PCB 3D Render" />
      <br />
      <sub><b>Custom 2-Layer Mainboard PCB v1.5</b> (100×100 mm, KiCad 10.0 — 3× TMC2209, ESP32, 3× MP1584EN, Wrist-Cam 5V, E-Stop)</sub>
    </td>
  </tr>
</table>

---

## Highlights & Engineering Breakthroughs

- **Markerless 8×8 Board Detection + Robot ArUco Pose Lock:** Eliminates both board-corner and cemetery ArUcos completely using an edge/grid detector (`src/vision/board_detector.py`) with 4-corner-per-square checkerboard parity, `±2` square integer-shift search, and a hard `ID4/ID5` outside-grid guard so 32-piece occlusion never shifts the lattice. ArUco markers are used strictly on the robot base (`ID 4`, `ID 5`) plus `SolvePnP` 3D camera nadir estimation (`515 mm` height), while the cemetery is placed automatically **5 cm to the right of `h4`** (`Board (+161.1, -15.9) mm`).
- **ESP32-S3 4.0" IPS Touch Clock Console (`src/firmware/clock_console`):** Full standalone HMI on the diymore/Guition `ES3C40P` (ST7796S 480×320 + FT6336U touch + ES8311/FM8002E I2S audio + optional MX top switch on `GPIO 21`), communicating over **dual USB Serial & Wi-Fi HTTP** (`WIFI_PS_NONE`, ~20 ms latency). Features **Fair Clock** (pauses during SCARA motion), **New Game**, **Continue Game** (reconstructs any interrupted board directly from live camera scan), **Pre-Game Board Check** (`Sistema il Robot` vs `Li sistemo io` + `Controlla Scacchiera`), **Live In-Game Calibration Trim (`CAL`)** for `±0.5 / ±2 mm` Y/X nudges, and a **Bambu-Lab-style Concentric XY/Z/Home Jog Wheel** with individual `L/R` motor direction tests.
- **Full Stockfish Game Orchestrator & LAN Auto-Discovery (`src/robot/game_orchestrator.py`, `console_bridge.py`, `network_discovery.py`):** Zero-config `--source auto --console auto` discovery, ELO 600–3000 Stockfish control, vision-inferred human moves, captures, castling, en passant, promotions, hints, and automatic flipped-board support so the robot always plays from its own side (ranks `1–2`).
- **Net 1 — `ConvNeXt-Tiny` 13-Class Piece Classifier (`99.8%` Val Accuracy):** Trained in PyTorch FP16 on context-padded `136×136` crops (`836×836` direct warp with `+5.7 mm` of real outer camera pixels so edge pieces never get clipped). Paired with an **exact global Minimum-Cost Flow decoder** (`decode_board_with_piece_limits`) that enforces physical chess piece-count caps (`≤ 1 K, 1 Q, 2 R, 2 B, 2 N, 8 P` per side) in `< 0.1 ms`.
- **Net 2 — `ResNet-34 + CoordConv + DSNT` Base-Center Regressor (`0.57 mm` Mean Error):** Takes a 5-channel input (`RGB` + camera nadir parallax vector `(vx, vy)`) through a U-Net skip decoder into a `40×40` **Differentiable Spatial to Numerical Transform (Soft-Argmax)** trained with Smooth-L1 + Jensen-Shannon Divergence on 504 ground-truth labeled pieces. Eliminates tall-piece parallax error across the entire board.
- **Closed-Loop Auto-Calibration & Online Dynamic Calibration (`autocal` + `dyncal`):**
  - `autocal` automatically detects a single piece's square, type, and color, moves it across high-contrast squares, fits a 6-DoF **2D Affine** transform (`Marker Frame → SCARA Frame`), and plots convergence live.
  - `dyncal` (enabled by default) runs an automatic post-move verification scan after every `move` / `reset` step and conservatively refines the calibration online (damped XY shift on moves 1–5, smooth 2D Affine blend once `≥ 6` spread moves accumulate), with strict outlier (`> 12 mm`), type-mismatch, and home-loss guards.
- **Collision-Free Automatic Board Reset (`reset` / `riordina`):** Detects all pieces on the board, computes the exact minimum-distance assignment to the 32 starting squares (bitmask DP), schedules direct moves & chains first, automatically breaks swap/permutation cycles via central temporary parking squares, and verifies every move in closed loop.
- **5-Bar Parallel SCARA Firmware (`src/firmware/chessbot_controller`):** Real-time ESP32 C++ inverse kinematics (`a = 183 mm`, `b = 230 mm`, `16T:100T` calibrated `6.51:1`), compact gentle anti-backlash (`1.0°` tooth seating at `2200 Hz`), gentle `G35` home docking (`2800 Hz` instant endstop stop), `a1→a8` `+3.0 mm` Z-droop compensation, and a hard `Z_SOFT_MAX_MM = 115.0 mm` safety ceiling.
- **Custom 2-Layer Mainboard PCB v1.5 (`hardware/mainboard_pcb`):** `100 × 100 mm` KiCad 10.0 board (**0 ERC / 0 DRC errors**), ESP32 38-pin, 3× **TMC2209** drivers, triple side-by-side **MP1584EN** buck rails (`5V` logic/overhead cam/wrist cam `J20`/clock, `6V` 25 kg gripper servo + cam fan `J19`, `12V` main fan `J17`), and NC E-Stop cutting `VMOT_24V` only.

---

## Neural Network Models & Performance

Trained checkpoints are versioned in `src/vision/models/` via **Git LFS** (run `git lfs pull` after cloning if needed).

| Model | Architecture | Input | Dataset | Metric | GPU Latency | Checkpoint |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Piece Classifier (v2)** | `ConvNeXt-Tiny` + Min-Cost Flow Cap | `64 × 160×160` (`136 px` padded crop) | `datasets/v2_esp32s3` (OV5640) | **99.8% Val Acc** (13 classes) | ~10 ms (FP16) | [`best_pieces_classifier.pth`](src/vision/models/best_pieces_classifier.pth) |
| **3D Base Regressor (v2)** | `ResNet-34` 5-ch (`RGB+CoordConv`) + U-Net + `DSNT` | `N × 160×160 × 5` | 504 exact-radius labeled bases | **0.57 mm Mean Err** (`Z = 0`) | ~4 ms (batched) | [`best_base_center_dsnt.pth`](src/vision/models/best_base_center_dsnt.pth) |
| Legacy Classifier (v1) | `ResNet-18` (archived in `test/`) | `224×224` unpadded | v1 webcam dataset | Legacy baseline | — | `test/resnet18/models/` |

---

## Per-Piece Robotic Grasp Profiles & Z Safety

Physically calibrated in [`src/robot/controller.py`](src/robot/controller.py) with a dual Python + ESP32 firmware ceiling at **`Z_MAX = 115 mm`** and lower release heights (`-3 mm` for short pawns, `-5 mm` for taller pieces) so every piece rests flat on the board before the jaws open (`s0`):

| Piece | Pick Height (`Z_pick`) | Release Height (`Z_place`) | Gripper Close (`Servo`) | Transit Clearance (`Z_move`) |
| :--- | :---: | :---: | :---: | :---: |
| **Pawn** | `17 mm` | `14 mm` (`-3 mm`) | `s120` | `90 mm` |
| **Rook** | `20 mm` | `15 mm` (`-5 mm`) | `s110` | `80 mm` |
| **Knight** | `35 mm` | `30 mm` (`-5 mm`) | `s130` | `105 mm` |
| **Bishop** | `22 mm` | `17 mm` (`-5 mm`) | `s120` | `90 mm` |
| **Queen** | `30 mm` | `25 mm` (`-5 mm`) | `s110` | `105 mm` |
| **King** | `30 mm` | `25 mm` (`-5 mm`) | `s110` | `105 mm` |

---

## Repository Structure

```text
ChessBotOs/
├── README.md
├── .gitignore
├── .gitattributes                              # Git LFS tracking for src/vision/models/*.pth
├── src/                                        # Production ChessBotOs v2 codebase
│   ├── run_chessbot.py                         # Main CLI launcher
│   ├── config/
│   │   ├── robot_calibration.json              # Active Marker -> SCARA 2D Affine calibration
│   │   └── autocal_error_history.png           # Latest closed-loop autocal convergence plot
│   ├── vision/
│   │   ├── board_detector.py                   # Markerless 8x8 chessboard edge/grid detector
│   │   ├── piece_classifier.py                 # ConvNeXt-Tiny 13-class + exact Min-Cost Flow cap decoder
│   │   ├── center_net.py                       # ResNet-34 + CoordConv + U-Net + DSNT 40x40 Soft-Argmax
│   │   ├── piece_locator.py                    # Unified full-board & single-piece AI + DSNT locator
│   │   ├── collect_dataset.py                  # Fast targeted & AI-assisted supervised dataset collector
│   │   ├── label_centers.py                    # 4x-zoom CLAHE/contrast exact-radius base center annotator
│   │   ├── train_classifier.py                 # Stratified ConvNeXt-Tiny / EfficientNetV2 trainer (AMP FP16)
│   │   ├── train_center_net.py                 # Physics-preserving 360° DSNT base-center trainer
│   │   ├── generate_showcase.py                # Reproduces all neural network & architecture PNGs in docs/images/
│   │   └── models/                             # Trained v2 checkpoints (Git LFS)
│   │       ├── best_pieces_classifier.pth      # ConvNeXt-Tiny (99.8% val acc)
│   │       └── best_base_center_dsnt.pth       # ResNet-34 DSNT (0.57 mm val err)
│   ├── robot/
│   │   ├── controller.py                       # Live vision-robot controller, autocal, dyncal & move verifier
│   │   ├── game_orchestrator.py                # Full Stockfish + Vision + Console chess orchestrator (New/Continue/Trim/Jog)
│   │   ├── console_bridge.py                   # Thread-safe dual USB Serial + Wi-Fi HTTP Clock Console bridge
│   │   ├── network_discovery.py                # Fast parallel LAN auto-discovery for ESP32-CAM & Clock Console
│   │   └── board_reset.py                      # Optimal min-distance & cycle-breaking board tidying planner (standard & 180° flipped)
│   └── firmware/
│       ├── chessbot_controller/
│       │   └── chessbot_controller.ino         # ESP32 SCARA IK, gentle homing, anti-backlash, Z<=115 mm
│       ├── clock_console/
│       │   ├── clock_console.ino               # ESP32-S3 4.0" IPS Touch HMI, Fair Clock, Bambu Jog, Live Trim & Wi-Fi HTTP API
│       │   └── credentials.example.h           # Dual-SSID Wi-Fi template (copy to git-ignored credentials.h)
│       └── esp32_cam_stream/                   # ESP32-S3 OV5640 1:1 square stream + autofocus + dual Wi-Fi
├── hardware/
│   └── mainboard_pcb/                          # Custom 2-layer KiCad 10.0 Mainboard v1.5 (100x100 mm, Gerbers)
├── 3Dmodel/                                    # Blender CAD (5-bar SCARA robot + 4.0" IPS touch Clock Console)
├── docs/                                       # Engineering specs, BOM, PCB guides & showcase renders
│   └── images/
│       ├── vision_pipeline_showcase.png
│       ├── convnext_dsnt_showcase.png
│       ├── neural_architecture_overview.png
│       └── pcb_mainboard_3d.png
└── test/                                       # Archived v1 prototypes, IK tests, ResNet-18 & Stockfish demos
```

---

## Quick Start

### 1. Run Full Autonomous Game Mode (Clock Console + Camera + SCARA)
```powershell
conda activate chess_bot

# Zero-config LAN auto-discovery for both ESP32-S3-CAM and ESP32-S3 Clock Console:
python -m src.run_chessbot --port COM3 --console auto

# Or connect the Clock Console directly over USB Serial (zero Wi-Fi latency):
python -m src.run_chessbot --port COM3 --console COM8

# Interactive CLI-only mode (without Clock Console):
python -m src.run_chessbot --port COM3 --source auto
```

Key interactive commands inside `ChessBot>` (CLI mode):
- `show` — Live dual-panel monitor: 8×8 grid + Robot ArUco `ID4/5` (left) & `ConvNeXt-Tiny` + `DSNT` base centers (right)
- `scan` — Acquire 5 averaged frames & lock board/robot pose + all pieces
- `move e2 e4` (or `move d1 cemetery`) — Full pick-and-place using the detected piece's exact profile (`Z_pick`, `Z_place`, `servo`, `Z_move`) + automatic post-move verification scan + dynamic calibration update (`cemetery` = `h4 + 5 cm`)
- `reset dry` / `reset` (or `riordina`) — Preview or execute collision-free automatic chessboard reset to starting position
- `autocal [tol] [max] [hand]` — Closed-loop 2D Affine self-calibration using a single piece
- `dyncal on/off/status/reset` — Control online post-move dynamic calibration (default: `ON`)
- `profiles` — Print per-piece heights, servo grip angles, and `Z_MAX = 115 mm` ceiling
- `homing` / `homexy` / `homez` / `endstop` / `pos` / `help` — Direct ESP32 motion & diagnostics

### 2. Flash ESP32 Firmwares (`src/firmware/`)
- **SCARA Motor Controller (`COM3`, ESP32 38-pin):**
  ```powershell
  $cli = "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
  & $cli compile --upload -p COM3 --fqbn esp32:esp32:esp32 "src\firmware\chessbot_controller"
  ```
- **ESP32-S3 4.0" IPS Clock Console (`COM8`, ES3C40P):** copy `src/firmware/clock_console/credentials.example.h` → `credentials.h` (git-ignored) and flash with:
  ```powershell
  $cli = "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
  & $cli compile --upload -p COM8 --fqbn "esp32:esp32:esp32s3:PSRAM=opi,FlashSize=16M,PartitionScheme=huge_app,CDCOnBoot=cdc" --libraries "$HOME\Documents\Arduino\libraries" "src\firmware\clock_console"
  ```
- **ESP32-S3 OV5640 Camera (`COM11`):** copy `src/firmware/esp32_cam_stream/credentials.example.h` → `credentials.h` (git-ignored) and flash with `--fqbn esp32:esp32:esp32s3:PSRAM=opi,FlashSize=16M,PartitionScheme=huge_app,CDCOnBoot=default`.

### 3. Dataset Collection, Training & Showcase Regeneration (`src/vision/`)
```powershell
# Collect targeted or AI-assisted (--ai) padded board dataset
python -m src.vision.collect_dataset --source http://<ESP32_CAM_IP>/ --ai

# Train ConvNeXt-Tiny 13-class classifier (AMP FP16 on CUDA)
python -m src.vision.train_classifier --arch convnext_tiny --epochs 35

# Annotate exact Z=0 piece base centers (4x zoom + CLAHE) and train ResNet-34 DSNT
python -m src.vision.label_centers --target 500
python -m src.vision.train_center_net --epochs 80

# Regenerate neural network & architecture showcase PNGs in docs/images/
python -m src.vision.generate_showcase
```

---

## Project Status & Roadmap

- [x] 3D-printed 5-bar parallel SCARA mechanical design & working physical robot
- [x] Real-time ESP32 SCARA IK firmware with gentle `G35`/`G34` homing, compact anti-backlash (`1.0°`), droop compensation & `Z_max = 115 mm` ceiling
- [x] Markerless 8×8 edge-grid board detection + Robot ArUco `ID4/ID5` pose lock + `SolvePnP` 3D nadir
- [x] Dual v2 deep-learning pipeline: `ConvNeXt-Tiny` (`99.8%` val acc) + global Min-Cost Flow piece-cap decoder + `ResNet-34 CoordConv DSNT` (`0.57 mm` val err)
- [x] Closed-loop visual `autocal`, online post-move `dyncal`, per-piece grasp profiles, and collision-free `reset` board tidying
- [x] Custom 2-layer KiCad 10.0 Mainboard PCB v1.5 (0 ERC/DRC errors, J20 Wrist-Cam 5V, production Gerbers ready)
- [x] Full Stockfish game loop orchestration (human move detection, robot replies, captures/castling/en-passant, pre-game color check & mid-game Continue from live vision)
- [x] ESP32-S3 4.0" IPS Touch Clock Console (LovyanGFX UI, Fair Clock, Bambu-style XY/Z/L-R Jog Wheel, Live Calibration Trim, dual USB Serial + Wi-Fi HTTP & LAN auto-discovery)
- [ ] Final PCB v1.5 assembly & wiring migration
- [ ] Wrist-mounted XIAO ESP32-S3 Sense gripper camera & fine visual centering net

---

## Excluded from Git (`.gitignore`)

- `credentials.h` and local Wi-Fi/API secrets
- `datasets/` (raw captured board images and CSV labels)
- `stockfish-windows-x86-64-universal/` (local Stockfish engine binary)
- `__pycache__/`, build artifacts, and KiCad / Blender lockfiles & backups
