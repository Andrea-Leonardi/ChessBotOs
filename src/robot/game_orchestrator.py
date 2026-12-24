"""End-to-end ChessBot Game & Console Orchestrator.

Connects the ESP32-S3 Clock Console (Node 3) with:
  - Overhead ESP32-S3-CAM vision (ConvNeXt-Tiny 99.8% + ResNet-34 DSNT 0.57 mm)
  - ESP32 5-bar SCARA motor controller (COM3) + DynamicCalibrator
  - Stockfish UCI chess engine + python-chess rules validation

Handles every button on the Clock Console in real time:
  - Calibration menu : Homing XY+Z, Gripper Test, Vision Check, Autocal
  - Auto-Setup Lv.2  : Collision-free 32-piece board reset with live screen progress & abort
  - New Game / Puzzle: Full Human vs ChessBot loop with Fair Clock, Hint, Captures, Castling,
                       En Passant, Promotions, 180° logical rotation when Human plays Black,
                       and illegal-move recovery.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

import chess
import chess.engine

from src.robot.board_reset import SHORT_LABELS, plan_board_reset
from src.robot.console_bridge import ConsoleBridge

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_STOCKFISH_PATH = os.path.join(
    _ROOT_DIR,
    "stockfish-windows-x86-64-universal",
    "stockfish",
    "stockfish-windows-x86-64-universal.exe",
)

# Map python-chess (piece_type, color) -> ConvNeXt classifier label
_CHESS_TO_LABEL: dict[tuple[int, bool], str] = {
    (chess.PAWN,   chess.WHITE): "white_pawn",
    (chess.ROOK,   chess.WHITE): "white_rook",
    (chess.KNIGHT, chess.WHITE): "white_knight",
    (chess.BISHOP, chess.WHITE): "white_bishop",
    (chess.QUEEN,  chess.WHITE): "white_queen",
    (chess.KING,   chess.WHITE): "white_king",
    (chess.PAWN,   chess.BLACK): "black_pawn",
    (chess.ROOK,   chess.BLACK): "black_rook",
    (chess.KNIGHT, chess.BLACK): "black_knight",
    (chess.BISHOP, chess.BLACK): "black_bishop",
    (chess.QUEEN,  chess.BLACK): "black_queen",
    (chess.KING,   chess.BLACK): "black_king",
}
_LABEL_TO_CHESS: dict[str, tuple[int, bool]] = {lbl: k for k, lbl in _CHESS_TO_LABEL.items()}


def flip_square_180(sq: str) -> str:
    """Rotate an algebraic square by 180 degrees (a1 <-> h8)."""
    f = ord("h") - (ord(sq[0]) - ord("a"))
    r = ord("8") - (ord(sq[1]) - ord("1"))
    return f"{chr(f)}{chr(r)}"


def detect_board_flipped(detected_phys_pieces: dict[str, dict]) -> bool:
    """Auto-detect whether physical White pieces sit on ranks 7-8 (flipped=True) vs standard ranks 1-2 (False)."""
    score_normal = 0
    score_flipped = 0
    for sq, info in (detected_phys_pieces or {}).items():
        lbl = str(info.get("piece", ""))
        if not lbl or lbl == "empty" or len(sq) != 2:
            continue
        rank = sq[1]
        if lbl.startswith("white_"):
            if rank in ("1", "2"):
                score_normal += 1
            elif rank in ("7", "8"):
                score_flipped += 1
        elif lbl.startswith("black_"):
            if rank in ("7", "8"):
                score_normal += 1
            elif rank in ("1", "2"):
                score_flipped += 1
    return score_flipped > score_normal


def chess_to_phys_sq(sq: str, board_flipped: bool = False) -> str:
    """Convert logical chess square to physical board square."""
    return flip_square_180(sq) if board_flipped else sq


def phys_to_chess_sq(sq: str, board_flipped: bool = False) -> str:
    """Convert physical camera square to logical chess square."""
    return flip_square_180(sq) if board_flipped else sq


def board_to_label_map(board: chess.Board) -> dict[str, str]:
    """Convert a python-chess Board into {logical_square: classifier_label}."""
    out: dict[str, str] = {}
    for sq_idx, piece in board.piece_map().items():
        out[chess.square_name(sq_idx)] = _CHESS_TO_LABEL[(piece.piece_type, piece.color)]
    return out


def check_pregame_board(
    detected_phys_pieces: dict[str, dict],
    expected_phys_map: dict[str, str],
    human_white: bool,
) -> tuple[bool, str, str, dict]:
    """Verify that the physical board matches the expected starting position and robot-side color.

    Physical convention:
      - Robot sits at ranks 1-2 (a1..h2) and MUST have its own color there.
      - Human sits at ranks 7-8 (a7..h8) and has the human's color there.
    """
    obs: dict[str, str] = {}
    for sq, info in (detected_phys_pieces or {}).items():
        lbl = str(info.get("piece", ""))
        if lbl and lbl != "empty":
            obs[sq.lower()] = lbl

    robot_prefix = "black_" if human_white else "white_"
    human_prefix = "white_" if human_white else "black_"
    robot_need_it = "NERI" if human_white else "BIANCHI"
    robot_wrong_it = "BIANCHI" if human_white else "NERI"

    robot_side_right = 0
    robot_side_wrong = 0
    human_side_right = 0
    human_side_wrong = 0
    for sq, lbl in obs.items():
        if len(sq) != 2:
            continue
        r = sq[1]
        if r in ("1", "2"):
            if lbl.startswith(robot_prefix):
                robot_side_right += 1
            else:
                robot_side_wrong += 1
        elif r in ("7", "8"):
            if lbl.startswith(human_prefix):
                human_side_right += 1
            else:
                human_side_wrong += 1

    wrong_occ = 0
    wrong_color = 0
    wrong_type = 0
    for sq_idx in chess.SQUARES:
        sq = chess.square_name(sq_idx)
        e_lbl = expected_phys_map.get(sq)
        o_lbl = obs.get(sq)
        if (e_lbl is None) != (o_lbl is None):
            wrong_occ += 1
        elif e_lbl is not None and o_lbl is not None and e_lbl != o_lbl:
            if e_lbl.split("_")[0] != o_lbl.split("_")[0]:
                wrong_color += 1
            else:
                wrong_type += 1

    inverted = (
        (robot_side_wrong > robot_side_right and robot_side_wrong >= 4)
        or (human_side_wrong > human_side_right and human_side_wrong >= 4)
        or wrong_color >= 6
    )

    stats = {
        "wrong_occ": wrong_occ,
        "wrong_color": wrong_color,
        "wrong_type": wrong_type,
        "inverted": inverted,
        "n_detected": len(obs),
    }

    if inverted:
        return (
            False,
            "COLORI INVERTITI!",
            f"Lato robot (1-2): trovati {robot_wrong_it}, servono {robot_need_it}",
            stats,
        )

    if wrong_occ <= 1 and wrong_color == 0 and wrong_type <= 3:
        return True, "OK", "Scacchiera pronta!", stats

    total_bad = wrong_occ + wrong_color + wrong_type
    return (
        False,
        "SCACCHIERA DA SISTEMARE",
        f"{total_bad} caselle errate (manc/extra:{wrong_occ}, col:{wrong_color})",
        stats,
    )


def reconstruct_board_from_vision(
    detected_phys_pieces: dict[str, dict],
    human_white: bool,
    human_turn: bool,
) -> tuple[chess.Board | None, str | None]:
    """Reconstruct a valid python-chess Board from a live camera scan to resume an interrupted game.

    Uses the physical robot convention (`board_flipped = human_white`, so Robot's color sits on
    ranks 1-2 and Human's color sits on ranks 7-8), infers plausible castling rights from King/Rook
    home squares, and validates legality (both Kings present, no pawns on rank 1/8, valid side-to-move).
    """
    board_flipped = human_white
    board = chess.Board(None)
    board.clear_board()

    n_placed = 0
    for phys_sq, info in (detected_phys_pieces or {}).items():
        lbl = str(info.get("piece", ""))
        if lbl not in _LABEL_TO_CHESS:
            continue
        chess_sq = phys_to_chess_sq(phys_sq.lower(), board_flipped)
        try:
            sq_idx = chess.parse_square(chess_sq)
        except ValueError:
            continue
        ptype, pcolor = _LABEL_TO_CHESS[lbl]
        board.set_piece_at(sq_idx, chess.Piece(ptype, pcolor))
        n_placed += 1

    if n_placed < 2:
        return None, f"Troppo pochi pezzi rilevati ({n_placed})! Riprova."

    # Set side to move based on who the user said is next
    human_color = chess.WHITE if human_white else chess.BLACK
    board.turn = human_color if human_turn else (not human_color)

    # Infer standard castling rights when King + Rook are still on their starting squares
    castling_mask = 0
    if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            castling_mask |= chess.BB_H1
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            castling_mask |= chess.BB_A1
    if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            castling_mask |= chess.BB_H8
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            castling_mask |= chess.BB_A8
    board.castling_rights = castling_mask

    # Friendly validation checks with clear Italian diagnostics for the Console screen
    w_kings = board.pieces(chess.KING, chess.WHITE)
    b_kings = board.pieces(chess.KING, chess.BLACK)
    if len(w_kings) != 1:
        return None, f"Re Bianco non chiaro ({len(w_kings)} trovati)! Controlla e riprova."
    if len(b_kings) != 1:
        return None, f"Re Nero non chiaro ({len(b_kings)} trovati)! Controlla e riprova."

    pawns_bad = (board.pawns & (chess.BB_RANK_1 | chess.BB_RANK_8)) != 0
    if pawns_bad:
        return None, "Pedone visto in 1a/8a traversa! Controlla i pezzi."

    if board.was_into_check():
        return None, "Avversario gia' sotto scacco! Hai scelto il turno giusto?"

    if not board.is_valid():
        return None, f"Posizione non valida ({board.status()}). Controlla e riprova."

    return board, None


def infer_human_move_from_vision(
    board: chess.Board,
    detected_phys_pieces: dict[str, dict],
    board_flipped: bool = False,
) -> tuple[chess.Move | None, bool, int]:
    """Identify which legal chess move matches the fresh camera scan.

    Scores every legal move by comparing the post-move expected 64-square piece layout
    against the vision-detected board (weighting exact occupancy changes higher than piece-class
    mismatches so even a single misclassified piece rarely blocks move detection).

    Returns:
        (best_move_or_None, needs_promo_choice, mismatch_score)
    """
    obs: dict[str, str] = {}
    for phys_sq, info in detected_phys_pieces.items():
        lbl = info.get("piece")
        if lbl and lbl != "empty":
            obs[phys_to_chess_sq(phys_sq, board_flipped)] = lbl

    scored: list[tuple[int, int, chess.Move]] = []
    for mv in board.legal_moves:
        b_next = board.copy(stack=False)
        b_next.push(mv)
        exp = board_to_label_map(b_next)

        occ_diff = 0
        cls_diff = 0
        for sq_idx in chess.SQUARES:
            sq = chess.square_name(sq_idx)
            e_lbl = exp.get(sq)
            o_lbl = obs.get(sq)
            if (e_lbl is None) != (o_lbl is None):
                occ_diff += 1
            elif e_lbl != o_lbl:
                cls_diff += 1
        total_pen = occ_diff * 3 + cls_diff
        scored.append((total_pen, occ_diff, mv))

    if not scored:
        return None, False, 999

    scored.sort(key=lambda t: (t[0], t[1]))
    best_pen, best_occ, best_mv = scored[0]

    # Reject if board doesn't match ANY legal move cleanly (e.g. hand in frame or illegal move)
    if best_occ > 2 or best_pen > 7:
        return None, False, best_pen

    # Check if two different non-promotion moves tie closely (ambiguous scan)
    if len(scored) > 1:
        sec_pen, _, sec_mv = scored[1]
        if sec_mv.from_square == best_mv.from_square and sec_mv.to_square == best_mv.to_square and best_mv.promotion:
            # Promotion move: if classifier didn't clearly separate Q/R/B/N, ask user via touch fallback
            if sec_pen - best_pen <= 1:
                return best_mv, True, best_pen
        elif sec_pen - best_pen < 2:
            return None, False, best_pen

    return best_mv, False, best_pen


class ChessBotOrchestrator:
    """Central event loop bridging Clock Console, Camera Vision, Stockfish, and SCARA Robot."""

    def __init__(
        self,
        console: ConsoleBridge,
        grabber: Any,
        robot: Any,
        cal: dict,
        dyncal: Any,
        controller_mod: Any,
        initial_pose: dict | None = None,
        stockfish_path: str = DEFAULT_STOCKFISH_PATH,
    ):
        self.console = console
        self.grabber = grabber
        self.robot = robot
        self.cal = cal
        self.dyncal = dyncal
        self.C = controller_mod
        self.pose = initial_pose
        self.stockfish_path = stockfish_path

        self.board: chess.Board | None = None
        self.engine: chess.engine.SimpleEngine | None = None
        self.human_white: bool = True
        self.board_flipped: bool = False
        self.awaiting_board_setup: bool = False
        self.pending_resume: dict | None = None
        self.elo: int = 1500
        self.pending_promo_base: tuple[int, int] | None = None
        self._sync_trim_to_console()

    def _sync_trim_to_console(self) -> None:
        """Push persisted manual_trim_x_mm / manual_trim_y_mm from robot_calibration.json to Console."""
        tx = float(self.cal.get("manual_trim_x_mm", 0.0))
        ty = float(self.cal.get("manual_trim_y_mm", 0.0))
        self.console.send_cmd(f"TRIM_SYNC:{tx:.1f}|{ty:.1f}")
        if abs(tx) > 1e-6 or abs(ty) > 1e-6:
            print(f"[CALIB TRIM] Ripristinato trim salvato: X={tx:+.1f} mm, Y={ty:+.1f} mm")

    def _ensure_engine(self) -> chess.engine.SimpleEngine | None:
        if self.engine is not None:
            return self.engine
        if not os.path.exists(self.stockfish_path):
            print(f"[ENGINE ERR] Stockfish binary not found at: {self.stockfish_path}")
            return None
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
            print(f"[ENGINE] Stockfish loaded: {self.stockfish_path}")
            return self.engine
        except Exception as exc:
            print(f"[ENGINE ERR] Could not launch Stockfish: {exc}")
            return None

    def _configure_engine_elo(self, elo: int) -> chess.engine.Limit:
        """Configure Stockfish strength for ELO 600..3000 per specifiche_funzionali_chessbot.md."""
        self.elo = int(elo)
        eng = self._ensure_engine()
        if eng is None:
            return chess.engine.Limit(time=0.5)
        try:
            if self.elo >= 2950:
                eng.configure({"UCI_LimitStrength": False, "Skill Level": 20})
                return chess.engine.Limit(time=1.0)
            if self.elo >= 1350:
                eng.configure({"UCI_LimitStrength": True, "UCI_Elo": min(self.elo, 3190)})
                return chess.engine.Limit(time=0.8)
            # Below Stockfish native UCI_Elo floor (~1320): map cleanly to Skill Level + shallow depth
            skill = max(0, min(6, (self.elo - 600) // 120))
            depth = max(1, min(5, 1 + (self.elo - 600) // 180))
            eng.configure({"UCI_LimitStrength": False, "Skill Level": skill})
            return chess.engine.Limit(depth=depth, time=0.4)
        except Exception as exc:
            print(f"[ENGINE WARN] Strength config fallback: {exc}")
            return chess.engine.Limit(time=0.5)

    def close(self) -> None:
        if self.engine is not None:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None

    # ---------------- Hardware Helpers ----------------
    def _ensure_homed(self) -> bool:
        if self.robot.dry_run:
            return True
        self.robot.send(f"s{self.C.SERVO_OPEN_DEG:.0f}", timeout_s=5.0)
        time.sleep(0.35)
        status = self.robot.send("pos", timeout_s=5.0)
        already_z = any("[HomeZ:OK]" in l for l in status)
        already_xy = any("[HomeXY:OK]" in l for l in status)
        if already_z and already_xy:
            return True
        if already_z:
            self.robot.move_z(105.0, timeout_s=15.0)
            resp = self.robot.send("homexy", timeout_s=45.0)
            ok = any("HOME_XY_OK" in l for l in resp)
        else:
            resp = self.robot.send("homing", timeout_s=45.0)
            ok = any("HOME_XY_OK" in l for l in resp) and any("HOME_Z_OK" in l for l in resp)
        if ok:
            self.robot.cur_x = 0.0
            self.robot.cur_y = 0.0
        return ok

    def _refresh_pose(self, n_samples: int = 3) -> dict | None:
        if self.grabber is None:
            print("[VISION WARN] Camera non configurata (--source none).")
            return None
        new_pose = self.C.scan_average_pose(self.grabber, self.cal, n_samples=n_samples, timeout_s=10.0)
        if new_pose is not None:
            self.pose = new_pose
        return new_pose

    # ---------------- Event Dispatch ----------------
    def handle_event(self, ev: dict) -> None:
        kind = str(ev.get("evt", ""))
        print(f"\n[CONSOLE -> PC] Event: {ev}")

        if kind == "calib":
            self._handle_calib(str(ev.get("action", "")))
        elif kind == "jog":
            self._handle_jog(ev)
        elif kind == "cal_trim":
            self._handle_cal_trim(ev)
        elif kind == "auto_setup":
            self._handle_auto_setup()
        elif kind == "pregame_fix":
            self._handle_pregame_fix(str(ev.get("mode", "")))
        elif kind == "game_start":
            self._handle_game_start(
                human_white=bool(ev.get("human_white", True)),
                elo=int(ev.get("elo", 1500)),
                fen=None,
            )
        elif kind == "resume_game":
            self._handle_resume_game(
                human_white=bool(ev.get("human_white", True)),
                human_turn=bool(ev.get("human_turn", True)),
                elo=int(ev.get("elo", 1500)),
            )
        elif kind == "puzzle":
            self._handle_game_start(
                human_white=True,
                elo=2300,
                fen=str(ev.get("fen", "")),
            )
        elif kind == "retry_scan":
            if self.pending_resume is not None:
                self._handle_resume_game(**self.pending_resume)
            else:
                self._handle_human_turn_done()
        elif kind == "turn_done":
            self._handle_human_turn_done()
        elif kind == "promo":
            self._handle_promo_choice(str(ev.get("piece", "q")))
        elif kind == "hint_req":
            self._handle_hint()
        elif kind in ("resign", "draw_offer"):
            print(f"[GAME] Ended via console ({kind}).")
            self.board = None

    # ---------------- 1. CALIBRATION & TESTS ----------------
    def _handle_calib(self, action: str) -> None:
        if action == "homing":
            self.console.send_cmd("CALIB:Homing XY+Z in corso...")
            resp = self.robot.send("homing", timeout_s=45.0)
            ok = self.robot.dry_run or (any("HOME_XY_OK" in l for l in resp) and any("HOME_Z_OK" in l for l in resp))
            if ok:
                self.robot.cur_x, self.robot.cur_y = 0.0, 0.0
                self.console.send_cmd("CALIB:Homing XY+Z OK! (0, 0)")
            else:
                self.console.send_cmd("CALIB:Errore Homing! Controlla G34/G35")
        elif action == "gripper":
            self.console.send_cmd("CALIB:Test Pinza in corso...")
            self.robot.send("s0", timeout_s=5.0)
            time.sleep(0.45)
            self.robot.send("s110", timeout_s=5.0)
            time.sleep(0.65)
            self.robot.send("s0", timeout_s=5.0)
            self.console.send_cmd("CALIB:Test Pinza OK! (s0->s110->s0)")
        elif action == "vision":
            self.console.send_cmd("CALIB:Scansione Visione...")
            p = self._refresh_pose(n_samples=3)
            if p is not None:
                n_pcs = len(p.get("pieces") or {})
                ang = math.degrees(p["theta_b_rad"])
                self.console.send_cmd(f"CALIB:OK! {n_pcs} pezzi | ang={ang:+.1f}d | Cem:h4+8cm")
            else:
                self.console.send_cmd("CALIB:ERR Griglia 8x8 o ID4/5 non visti!")
        elif action == "autocal":
            self.console.send_cmd("CALIB:Avvio Autocal (guarda PC)...")
            new_p = self.C.run_autocalibration(self.grabber, self.robot, self.cal, tol_mm=1.5, max_moves=12)
            if new_p is not None:
                self.pose = new_p
                self.dyncal.reset()
                self.console.send_cmd("CALIB:Autocal completata e salvata!")
            else:
                self.console.send_cmd("CALIB:Autocal annullata o fallita.")

    # ---------------- 1b. MOTOR & JOG CONTROL (BAMBU-STYLE + L/R CHECK) ----------------
    def _handle_jog(self, ev: dict) -> None:
        jkind = str(ev.get("kind", "")).lower()

        if jkind == "home":
            resp = self.robot.send("home", timeout_s=20.0)
            if any(l.startswith("[BLOCCATO]") for l in resp):
                self.console.send_cmd("JOG:BLOCCATO! Fai Homing prima")
            elif any(l.startswith("Errore") for l in resp):
                self.console.send_cmd("JOG:Errore ritorno Home!")
            elif any("[HOME_PERSO]" in l for l in resp):
                self.console.send_cmd("JOG:Home perso! Tocca G35")
            else:
                self.robot.cur_x = 0.0
                self.robot.cur_y = 0.0
                self.console.send_cmd("JOG:Home (0, 0) OK")

        elif jkind == "xy":
            dx = float(ev.get("dx", 0.0))
            dy = float(ev.get("dy", 0.0))
            nx = self.robot.cur_x + dx
            ny = self.robot.cur_y + dy
            resp = self.robot.move_xy(nx, ny)
            if any(l.startswith("[BLOCCATO]") for l in resp):
                self.console.send_cmd("JOG:BLOCCATO! Fai Homing prima")
            elif any(l.startswith("Errore") for l in resp):
                self.console.send_cmd("JOG:Fuori portata IK!")
            else:
                self.console.send_cmd(f"JOG:XY ({self.robot.cur_x:+.0f}, {self.robot.cur_y:+.0f}) mm")

        elif jkind == "z":
            dz = int(round(float(ev.get("dz", 0))))
            if dz == 0:
                return
            cmd = f"z{dz:+d}"
            resp = self.robot.send(cmd, timeout_s=15.0)
            if any("[LIMITE Z]" in l for l in resp):
                self.console.send_cmd("JOG:Limite Z raggiunto (0..115)")
            elif any(l.startswith(("[BLOCCATO]", "Errore")) for l in resp):
                self.console.send_cmd("JOG:Errore movimento Z!")
            else:
                self.console.send_cmd(f"JOG:Z {dz:+d} mm OK")

        elif jkind == "motor":
            side = str(ev.get("side", "L")).strip().upper()
            if side not in ("L", "R"):
                return
            deg = max(-45, min(45, int(round(float(ev.get("deg", 5))))))
            if deg == 0:
                return
            cmd = f"m{'l' if side == 'L' else 'r'}{deg:+d}"
            resp = self.robot.send(cmd, timeout_s=10.0)
            if any(l.startswith("Errore") for l in resp):
                self.console.send_cmd(f"JOG:Errore Mot {side}!")
            else:
                dir_lbl = "ORARIO" if deg > 0 else "ANTIOR."
                self.console.send_cmd(f"JOG:Mot {side} {deg:+d}d ({dir_lbl}) OK")

    # ---------------- 1c. LIVE PERSISTENT CALIBRATION TRIM (XY OFFSET) ----------------
    def _handle_cal_trim(self, ev: dict) -> None:
        dx = max(-10.0, min(10.0, float(ev.get("dx", 0.0))))
        dy = max(-10.0, min(10.0, float(ev.get("dy", 0.0))))
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return

        new_tx = round(float(self.cal.get("manual_trim_x_mm", 0.0)) + dx, 2)
        new_ty = round(float(self.cal.get("manual_trim_y_mm", 0.0)) + dy, 2)
        self.cal["manual_trim_x_mm"] = new_tx
        self.cal["manual_trim_y_mm"] = new_ty
        if self.dyncal is not None:
            # Clear pre-trim dynamic samples so future affine fits don't fight the manual trim
            self.dyncal.samples.clear()

        if self.C is not None and hasattr(self.C, "save_calibration"):
            self.C.save_calibration(self.cal)

        print(
            f"[CALIB TRIM] Applied dX={dx:+.1f}, dY={dy:+.1f} mm -> "
            f"Persistent trim X={new_tx:+.1f} mm, Y={new_ty:+.1f} mm (saved to robot_calibration.json!)"
        )
        self.console.send_cmd(f"TRIM_SYNC:{new_tx:.1f}|{new_ty:.1f}")
        if abs(dy) >= abs(dx):
            dir_txt = "AVANTI" if dy > 0 else "INDIETRO"
            self.console.send_cmd(f"TRIM:Salvato! Y {dy:+.1f}mm ({dir_txt})")
        else:
            dir_txt = "DESTRA" if dx > 0 else "SINISTRA"
            self.console.send_cmd(f"TRIM:Salvato! X {dx:+.1f}mm ({dir_txt})")

    # ---------------- 2. AUTO-SETUP LEVEL 2 ----------------
    def _run_board_arrange(
        self,
        target_position: dict[str, str] | None = None,
        on_complete_start_game: bool = False,
    ) -> bool:
        self.console.send_cmd("SETUP:8|Scansione pezzi (ConvNeXt+DSNT)...")
        p = self._refresh_pose(n_samples=5)
        if p is None:
            self.console.send_cmd("ALERT:Impossibile agganciare griglia 8x8 o ArUco ID4/5!")
            return False

        detected = {sq: info["piece"] for sq, info in (p.get("pieces") or {}).items() if info.get("piece")}
        if not detected:
            self.console.send_cmd("SETUP:100|Nessun pezzo rilevato!")
            return False

        plan = plan_board_reset(
            detected,
            move_surplus_to_cemetery=False,
            target_position=target_position,
        )
        moves = plan["moves"]
        if not moves:
            if on_complete_start_game:
                self._verify_pregame_board_and_launch()
            else:
                self.console.send_cmd("SETUP:100|Tutti i pezzi gia' in posizione!")
            return True

        self.console.send_cmd(f"SETUP:15|Piano: {len(moves)} mosse ({plan['cycles_broken']} cicli)")
        if not self._ensure_homed():
            self.console.send_cmd("ALERT:Homing XY/Z fallito! Controlla endstop.")
            return False

        total = len(moves)
        for idx, mv in enumerate(moves, 1):
            # Handle touchscreen events between moves: abort, live CAL trim, or pause while trimming
            paused = False
            for pending_ev in self.console.drain_events():
                ev_type = pending_ev.get("evt")
                if ev_type == "auto_setup_abort":
                    print("[AUTO-SETUP] Aborted by Console touchscreen!")
                    self.awaiting_board_setup = False
                    if on_complete_start_game:
                        self.board = None
                    self.robot.send("home", timeout_s=20.0)
                    return False
                elif ev_type == "cal_trim":
                    self._handle_cal_trim(pending_ev)
                elif ev_type == "auto_setup_pause":
                    paused = True

            if paused:
                print("[AUTO-SETUP] In pausa per Trim Calibrazione Live...")
                while paused:
                    ev_p = self.console.get_event(timeout=0.15)
                    if ev_p is None:
                        continue
                    ev_type = ev_p.get("evt")
                    if ev_type == "cal_trim":
                        self._handle_cal_trim(ev_p)
                    elif ev_type == "auto_setup_resume":
                        print("[AUTO-SETUP] Riprendo il riordino con il nuovo trim!")
                        paused = False
                    elif ev_type == "auto_setup_abort":
                        print("[AUTO-SETUP] Aborted while paused!")
                        self.awaiting_board_setup = False
                        if on_complete_start_game:
                            self.board = None
                        self.robot.send("home", timeout_s=20.0)
                        return False

            short = SHORT_LABELS.get(mv["piece"], mv["piece"])
            pct = 15 + int(80 * (idx - 1) / max(1, total))
            self.console.send_cmd(f"SETUP:{pct}|Mossa {idx}/{total}: {short} {mv['src']}->{mv['dst']}")

            move_ok, verify_ok, new_p = self.C.execute_piece_move(
                self.robot, self.pose, self.cal,
                mv["src"], mv["dst"],
                piece_override=mv["piece"],
                return_home=True,
                grabber=self.grabber,
                verify=True,
                dyncal=self.dyncal,
            )
            if new_p is not None:
                self.pose = new_p
            if not move_ok:
                self.console.send_cmd(f"ALERT:Mossa {mv['src']}->{mv['dst']} fuori portata o bloccata!")
                return False
            if not verify_ok:
                print(f"[AUTO-SETUP WARN] Verification warning on {mv['src']}->{mv['dst']} (continuing carefully).")

        if on_complete_start_game:
            self.console.send_cmd("SETUP:98|Verifica finale disposizione...")
            self._verify_pregame_board_and_launch()
        else:
            self.console.send_cmd("SETUP:100|Scacchiera pronta per giocare!")
        return True

    def _handle_auto_setup(self) -> None:
        self._run_board_arrange(target_position=None, on_complete_start_game=False)

    # ---------------- 3. FULL CHESS GAME LOOP ----------------
    def _expected_phys_map(self) -> dict[str, str]:
        assert self.board is not None
        return {
            chess_to_phys_sq(sq, self.board_flipped): lbl
            for sq, lbl in board_to_label_map(self.board).items()
        }

    def _begin_active_game(self) -> None:
        assert self.board is not None
        self.awaiting_board_setup = False
        self.console.send_cmd("BOARDCHECK_OK")
        human_color = chess.WHITE if self.human_white else chess.BLACK
        if self.board.turn != human_color:
            self._play_bot_turn()
        else:
            self.console.send_cmd("STATE:HUMAN")

    def _verify_pregame_board_and_launch(self) -> None:
        if self.board is None:
            return
        if self.grabber is None:
            self._begin_active_game()
            return

        p = self._refresh_pose(n_samples=3)
        if p is None:
            self.awaiting_board_setup = True
            self.console.send_cmd("BOARDCHECK:CAMERA NON AGGANCIATA|Controlla griglia 8x8 e ArUco ID4/5")
            return

        exp_map = self._expected_phys_map()
        ok, title, detail, stats = check_pregame_board(
            p.get("pieces") or {}, exp_map, human_white=self.human_white
        )
        print(f"[GAME CHECK] ok={ok} | {title}: {detail} | stats={stats}")
        if ok:
            self._begin_active_game()
        else:
            self.awaiting_board_setup = True
            self.console.send_cmd(f"BOARDCHECK:{title}|{detail}")

    def _handle_pregame_fix(self, mode: str) -> None:
        mode = mode.strip().lower()
        if mode == "abort":
            print("[GAME] Pre-game board check aborted by user.")
            self.awaiting_board_setup = False
            self.board = None
            return
        if self.board is None:
            return
        if mode == "check":
            self._verify_pregame_board_and_launch()
        elif mode == "robot":
            self._run_board_arrange(
                target_position=self._expected_phys_map(),
                on_complete_start_game=True,
            )

    def _handle_game_start(self, human_white: bool, elo: int, fen: str | None) -> None:
        self.human_white = human_white
        # Physical convention: Robot sits at ranks 1-2 (a1..h2) and MUST have its own color there!
        #   - Human=White (Robot=Black) -> board_flipped=True  (Black on 1-2, White on 7-8)
        #   - Human=Black (Robot=White) -> board_flipped=False (White on 1-2, Black on 7-8)
        self.board_flipped = human_white
        self.awaiting_board_setup = False
        self.pending_resume = None
        self.pending_promo_base = None
        self.board = chess.Board(fen) if fen else chess.Board()
        self._limit = self._configure_engine_elo(elo)

        robot_col = "Black" if human_white else "White"
        print(
            f"[GAME] New game requested! Human={'White' if human_white else 'Black'} | "
            f"Robot={robot_col} (ranks 1-2) | ELO={elo}"
        )
        if not self._ensure_homed():
            self.console.send_cmd("ALERT:Homing XY/Z fallito prima della partita!")
            return
        self._verify_pregame_board_and_launch()

    def _handle_resume_game(self, human_white: bool, human_turn: bool, elo: int) -> None:
        self.human_white = human_white
        self.board_flipped = human_white
        self.awaiting_board_setup = False
        self.pending_promo_base = None
        self.pending_resume = {
            "human_white": human_white,
            "human_turn": human_turn,
            "elo": elo,
        }
        self._limit = self._configure_engine_elo(elo)

        turn_txt = "Human" if human_turn else "ChessBot"
        print(
            f"[RESUME] Scanning live board to resume! Human={'White' if human_white else 'Black'} | "
            f"Next turn={turn_txt} | ELO={elo}"
        )
        if not self._ensure_homed():
            self.console.send_cmd("ALERT:Homing XY/Z fallito prima di riprendere!")
            return

        p = self._refresh_pose(n_samples=5)
        if p is None:
            self.console.send_cmd("ALERT:Camera non aggancia la scacchiera! Riprova.")
            return

        board, err_msg = reconstruct_board_from_vision(
            p.get("pieces") or {},
            human_white=human_white,
            human_turn=human_turn,
        )
        if board is None:
            print(f"[RESUME WARN] {err_msg}")
            self.console.send_cmd(f"ALERT:{err_msg}")
            return

        self.pending_resume = None
        self.board = board
        n_pcs = len(board.piece_map())
        print(f"[RESUME OK] Reconstructed {n_pcs} pieces | FEN: {board.fen()}")
        print(board)
        self.console.send_cmd(f"RESUME_OK:{1 if human_turn else 0}|Ripresa ({n_pcs} pezzi)")

        if self._check_game_over():
            return

        if human_turn:
            if self.board.is_check():
                self.console.send_cmd("STATE:CHECK")
            else:
                self.console.send_cmd("STATE:HUMAN")
        else:
            self._play_bot_turn()

    def _handle_human_turn_done(self) -> None:
        if self.board is None:
            return
        self.console.send_cmd("STATE:SCAN")
        p = self._refresh_pose(n_samples=3)
        if p is None:
            self.console.send_cmd("ALERT:Camera non vede la scacchiera! Riprova.")
            return

        mv, needs_promo, pen = infer_human_move_from_vision(
            self.board, p.get("pieces") or {}, board_flipped=self.board_flipped
        )
        if mv is None:
            print(f"[GAME WARN] No clean legal move matched vision scan (min penalty={pen}).")
            self.console.send_cmd("ALERT:Mossa illegale o mano/pezzo spostato!")
            return

        if needs_promo:
            self.pending_promo_base = (mv.from_square, mv.to_square)
            self.console.send_cmd("PROMO")
            return

        self._commit_human_move_and_reply(mv)

    def _handle_promo_choice(self, piece_char: str) -> None:
        if self.board is None or self.pending_promo_base is None:
            return
        promo_map = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
        f_sq, t_sq = self.pending_promo_base
        self.pending_promo_base = None
        mv = chess.Move(f_sq, t_sq, promotion=promo_map.get(piece_char.lower(), chess.QUEEN))
        if mv not in self.board.legal_moves:
            self.console.send_cmd("ALERT:Promozione non valida!")
            return
        self._commit_human_move_and_reply(mv)

    def _commit_human_move_and_reply(self, mv: chess.Move) -> None:
        assert self.board is not None
        san = self.board.san(mv)
        full_n = self.board.fullmove_number
        self.board.push(mv)
        print(f"[GAME] Human played: {full_n}. {san} ({mv.uci()})")
        self.console.send_cmd(f"MOVE:{full_n}. {san}")

        if self._check_game_over():
            return
        self._play_bot_turn()

    def _play_bot_turn(self) -> None:
        assert self.board is not None
        eng = self._ensure_engine()
        if eng is None:
            self.console.send_cmd("ALERT:Stockfish non trovato sul PC!")
            return

        # 1. Bot thinking -> bot clock runs (Fair Clock!)
        self.console.send_cmd("STATE:THINK")
        res = eng.play(self.board, self._limit)
        bot_mv = res.move
        if bot_mv is None:
            self._check_game_over()
            return

        san = self.board.san(bot_mv)
        full_n = self.board.fullmove_number
        print(f"[GAME] ChessBot plays: {full_n}... {san} ({bot_mv.uci()})")

        # 2. Bot physically moving -> BOTH clocks paused (Fair Clock!)
        self.console.send_cmd("STATE:MOVE")
        self._execute_chess_move_physically(bot_mv)

        self.board.push(bot_mv)
        self.console.send_cmd(f"MOVE:{full_n}... {san}")

        if self._check_game_over():
            return

        # 3. Back in Park Pose -> mini-bip + Human clock resumes!
        if self.board.is_check():
            self.console.send_cmd("STATE:CHECK")
        else:
            self.console.send_cmd("STATE:HUMAN")

    def _execute_chess_move_physically(self, mv: chess.Move) -> None:
        assert self.board is not None
        if self.pose is None:
            self._refresh_pose(n_samples=3)
        if self.pose is None:
            print("[GAME WARN] No vision pose locked; skipping physical execution.")
            return

        src_phys = chess_to_phys_sq(chess.square_name(mv.from_square), self.board_flipped)
        dst_phys = chess_to_phys_sq(chess.square_name(mv.to_square), self.board_flipped)
        mover_piece = self.board.piece_at(mv.from_square)
        mover_lbl = _CHESS_TO_LABEL[(mover_piece.piece_type, mover_piece.color)] if mover_piece else "rook"

        # A) Capture handling (normal capture or en passant) -> ALWAYS clear victim to cemetery first!
        #    (controller.execute_piece_move uses live ID6 -> cached last_cemetery_b -> firmware default)
        if self.board.is_en_passant(mv):
            ep_file = chess.square_file(mv.to_square)
            ep_rank = chess.square_rank(mv.from_square)
            cap_phys = chess_to_phys_sq(chess.square_name(chess.square(ep_file, ep_rank)), self.board_flipped)
            print(f"[CAPTURE] En passant: rimuovo pedone da {cap_phys.upper()} -> cimitero")
            _, _, npose = self.C.execute_piece_move(
                self.robot, self.pose, self.cal, cap_phys, "cemetery",
                piece_override="pawn", return_home=True, grabber=self.grabber, verify=True, dyncal=self.dyncal,
            )
            if npose is not None:
                self.pose = npose
        elif self.board.is_capture(mv):
            victim = self.board.piece_at(mv.to_square)
            v_lbl = _CHESS_TO_LABEL[(victim.piece_type, victim.color)] if victim else "pawn"
            print(f"[CAPTURE] Rimuovo pezzo catturato {v_lbl} da {dst_phys.upper()} -> cimitero")
            _, _, npose = self.C.execute_piece_move(
                self.robot, self.pose, self.cal, dst_phys, "cemetery",
                piece_override=v_lbl, return_home=True, grabber=self.grabber, verify=True, dyncal=self.dyncal,
            )
            if npose is not None:
                self.pose = npose

        # B) Primary piece move
        _, _, npose = self.C.execute_piece_move(
            self.robot, self.pose, self.cal, src_phys, dst_phys,
            piece_override=mover_lbl, return_home=True, grabber=self.grabber, verify=True, dyncal=self.dyncal,
        )
        if npose is not None:
            self.pose = npose

        # C) Castling rook follow-up move
        if self.board.is_castling(mv):
            rank = chess.square_rank(mv.from_square)
            if chess.square_file(mv.to_square) == 6:  # Kingside O-O
                r_from = chess_to_phys_sq(chess.square_name(chess.square(7, rank)), self.board_flipped)
                r_to   = chess_to_phys_sq(chess.square_name(chess.square(5, rank)), self.board_flipped)
            else:  # Queenside O-O-O
                r_from = chess_to_phys_sq(chess.square_name(chess.square(0, rank)), self.board_flipped)
                r_to   = chess_to_phys_sq(chess.square_name(chess.square(3, rank)), self.board_flipped)
            _, _, npose = self.C.execute_piece_move(
                self.robot, self.pose, self.cal, r_from, r_to,
                piece_override="rook", return_home=True, grabber=self.grabber, verify=True, dyncal=self.dyncal,
            )
            if npose is not None:
                self.pose = npose

    def _handle_hint(self) -> None:
        if self.board is None:
            return
        eng = self._ensure_engine()
        if eng is None:
            self.console.send_cmd("HINT:Stockfish non disp.")
            return
        res = eng.play(self.board, chess.engine.Limit(time=0.35))
        if res.move is not None:
            san = self.board.san(res.move)
            f_s = chess.square_name(res.move.from_square)
            t_s = chess.square_name(res.move.to_square)
            self.console.send_cmd(f"HINT:{f_s}->{t_s} ({san})")

    def _check_game_over(self) -> bool:
        assert self.board is not None
        if not self.board.is_game_over():
            return False
        human_color = chess.WHITE if self.human_white else chess.BLACK
        if self.board.is_checkmate():
            winner = "Hai Vinto!" if self.board.turn != human_color else "Vince ChessBot"
            self.console.send_cmd(f"GAMEOVER:SCACCO MATTO|{winner}")
        elif self.board.is_stalemate():
            self.console.send_cmd("GAMEOVER:STALLO|Patta 1/2 - 1/2")
        elif self.board.is_insufficient_material():
            self.console.send_cmd("GAMEOVER:MATERIALE INSUFF.|Patta 1/2 - 1/2")
        else:
            self.console.send_cmd("GAMEOVER:PATTA|1/2 - 1/2")
        self.board = None
        return True
