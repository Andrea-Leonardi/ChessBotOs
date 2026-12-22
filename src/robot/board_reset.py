"""Automatic chessboard reset / tidying planner for ChessBot.

Given the current board occupancy detected by vision (square -> piece label),
this module computes a collision-free, minimum-move sequence of physical robot
pick-and-place operations to restore the standard chess starting position:
  - Rank 1 (White): R N B Q K B N R   | Rank 2: 8x White Pawns
  - Rank 8 (Black): R N B Q K B N R   | Rank 7: 8x Black Pawns

Algorithm overview:
  1. Optimal per-class assignment:
     - Any piece already standing on one of its valid starting squares stays put (0 moves).
     - Remaining pieces of each class are matched to remaining starting squares of that
       class using exact minimum-distance bipartite matching (bitmask DP, exact for N <= 8).
     - If more pieces of a class are detected than exist in a standard set (e.g., extra
       promoted Queen or misclassification), the closest ones fill starting slots and
       extras are reported as surplus (never silently overwritten).
  2. Collision-free move scheduling with cycle breaking:
     - Direct moves whose destination is currently empty are scheduled first, prioritizing
       moves whose source square unblocks another waiting piece (chain unwinding).
     - When only permutation cycles remain (e.g. King on d1 and Queen on e1 needing to swap),
       a cycle is broken by moving one piece to the nearest safe empty parking square
       (preferring central ranks 3..6 for optimal SCARA reachability), unwinding the cycle,
       and then moving the parked piece into its final square.
"""

from __future__ import annotations

import math

FILES = "abcdefgh"
RANKS = "12345678"
ALL_SQUARES: list[str] = [f"{f}{r}" for r in RANKS for f in FILES]

# Standard chess starting position (64-square map for the 32 starting squares)
STANDARD_START_POSITION: dict[str, str] = {
    "a1": "white_rook",   "b1": "white_knight", "c1": "white_bishop", "d1": "white_queen",
    "e1": "white_king",   "f1": "white_bishop", "g1": "white_knight", "h1": "white_rook",
    "a2": "white_pawn",   "b2": "white_pawn",   "c2": "white_pawn",   "d2": "white_pawn",
    "e2": "white_pawn",   "f2": "white_pawn",   "g2": "white_pawn",   "h2": "white_pawn",
    "a7": "black_pawn",   "b7": "black_pawn",   "c7": "black_pawn",   "d7": "black_pawn",
    "e7": "black_pawn",   "f7": "black_pawn",   "g7": "black_pawn",   "h7": "black_pawn",
    "a8": "black_rook",   "b8": "black_knight", "c8": "black_bishop", "d8": "black_queen",
    "e8": "black_king",   "f8": "black_bishop", "g8": "black_knight", "h8": "black_rook",
}

SHORT_LABELS: dict[str, str] = {
    "white_pawn": "wP", "white_rook": "wR", "white_knight": "wN",
    "white_bishop": "wB", "white_queen": "wQ", "white_king": "wK",
    "black_pawn": "bP", "black_rook": "bR", "black_knight": "bN",
    "black_bishop": "bB", "black_queen": "bQ", "black_king": "bK",
}

# Group starting target squares by piece class
TARGETS_BY_PIECE: dict[str, list[str]] = {}
for _sq, _lbl in STANDARD_START_POSITION.items():
    TARGETS_BY_PIECE.setdefault(_lbl, []).append(_sq)


def square_coords(sq: str) -> tuple[int, int]:
    """Return (col 0..7, row 0..7) where a1 = (0, 0) and h8 = (7, 7)."""
    return ord(sq[0]) - ord("a"), ord(sq[1]) - ord("1")


def square_dist(sq_a: str, sq_b: str) -> float:
    """Euclidean distance between two squares in square units."""
    ca, ra = square_coords(sq_a)
    cb, rb = square_coords(sq_b)
    return math.hypot(ca - cb, ra - rb)


def _optimal_min_cost_matching(sources: list[str], targets: list[str]) -> list[tuple[str, str]]:
    """Exact minimum-Euclidean-distance matching between len(sources) <= len(targets) <= 8 squares.

    Uses bitmask dynamic programming over target subsets: at most 8 * 2^8 = 2048 states,
    which runs in < 0.1 ms with zero external dependencies.
    """
    n_src = len(sources)
    n_tgt = len(targets)
    if n_src == 0 or n_tgt == 0:
        return []

    # If more sources than targets (e.g. surplus promoted piece), match targets to closest sources
    if n_src > n_tgt:
        swapped = _optimal_min_cost_matching(targets, sources)
        return [(s, t) for t, s in swapped]

    cost = [[square_dist(sources[i], targets[j]) for j in range(n_tgt)] for i in range(n_src)]
    full_masks = 1 << n_tgt
    dp: dict[int, float] = {0: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    for i in range(n_src):
        next_dp: dict[int, float] = {}
        for mask, cur_cost in dp.items():
            for j in range(n_tgt):
                bit = 1 << j
                if mask & bit:
                    continue
                nmask = mask | bit
                nc = cur_cost + cost[i][j]
                if nmask not in next_dp or nc < next_dp[nmask]:
                    next_dp[nmask] = nc
                    parent[(i, nmask)] = (mask, j)
        dp = next_dp

    best_mask = min(dp, key=dp.__getitem__)
    pairs: list[tuple[str, str]] = []
    cur_mask = best_mask
    for i in range(n_src - 1, -1, -1):
        prev_mask, j = parent[(i, cur_mask)]
        pairs.append((sources[i], targets[j]))
        cur_mask = prev_mask
    pairs.reverse()
    return pairs


def _pick_temp_parking_square(
    occupied: set[str],
    near_sq: str,
    avoid_targets: set[str],
) -> str | None:
    """Choose the best currently empty square to break a permutation cycle.

    Strongly prefers central ranks 3..6 (easy SCARA reachability & low chance of blocking
    ranks 1/2/7/8), non-target squares, and proximity to `near_sq`.
    """
    empty_squares = [sq for sq in ALL_SQUARES if sq not in occupied]
    if not empty_squares:
        return None

    def _score(sq: str) -> tuple[int, int, float, float]:
        col, row = square_coords(sq)
        in_middle = 0 if 2 <= row <= 5 else 1
        not_target = 0 if sq not in avoid_targets else 1
        edge_pen = abs(col - 3.5) + abs(row - 3.5)
        return (in_middle, not_target, square_dist(sq, near_sq), edge_pen)

    return min(empty_squares, key=_score)


def plan_board_reset(
    detected_board: dict[str, str],
    move_surplus_to_cemetery: bool = False,
    target_position: dict[str, str] | None = None,
) -> dict:
    """Compute a complete, collision-free move plan to restore a target board layout.

    Args:
        detected_board: dict mapping square ('a1'..'h8') -> piece label ('white_pawn', ...).
        move_surplus_to_cemetery: if True, schedule extra pieces beyond target counts
                                  (e.g. a 2nd queen) to be moved to 'cemetery'.
        target_position: optional dict mapping square -> piece label. Defaults to
                         STANDARD_START_POSITION (White on ranks 1-2, Black on ranks 7-8).
                         Pass a 180-degree rotated map when Robot plays Black on ranks 1-2.

    Returns:
        dict with keys:
          - 'moves': list of step dicts:
                {'src': sq, 'dst': sq_or_cemetery, 'piece': label, 'reason': str}
          - 'already_placed': list of (sq, label)
          - 'missing': dict[label, int]  (pieces not currently on the board vs target)
          - 'surplus': list of (sq, label) (extra pieces beyond target counts)
          - 'cycles_broken': int
    """
    tgt_pos = target_position if target_position is not None else STANDARD_START_POSITION
    targets_by_piece: dict[str, list[str]] = {}
    for _sq, _lbl in tgt_pos.items():
        targets_by_piece.setdefault(_lbl, []).append(_sq.lower())

    valid_labels = set(TARGETS_BY_PIECE.keys()) | set(targets_by_piece.keys())

    # Normalize input and ignore unknown/empty labels
    board: dict[str, str] = {
        sq.lower(): lbl
        for sq, lbl in detected_board.items()
        if sq.lower() in ALL_SQUARES and lbl in valid_labels
    }

    # 1. Assign every detected piece to its optimal target square (or mark as already placed / surplus)
    already_placed: list[tuple[str, str]] = []
    desired_target: dict[str, str] = {}  # current_sq -> final_target_sq
    surplus: list[tuple[str, str]] = []
    missing: dict[str, int] = {}

    for piece_lbl in sorted(valid_labels):
        target_slots = targets_by_piece.get(piece_lbl, [])
        present_sqs = sorted(sq for sq, lbl in board.items() if lbl == piece_lbl)
        target_set = set(target_slots)

        # Keep pieces that are already sitting on one of their own valid target squares
        fixed_sqs = [sq for sq in present_sqs if sq in target_set]
        for sq in fixed_sqs:
            already_placed.append((sq, piece_lbl))

        unplaced_sqs = [sq for sq in present_sqs if sq not in target_set]
        free_targets = [sq for sq in target_slots if sq not in fixed_sqs]

        matched = _optimal_min_cost_matching(unplaced_sqs, free_targets)
        matched_srcs = set()
        for src, dst in matched:
            desired_target[src] = dst
            matched_srcs.add(src)

        for sq in unplaced_sqs:
            if sq not in matched_srcs:
                surplus.append((sq, piece_lbl))

        shortage = len(target_slots) - len(present_sqs)
        if shortage > 0:
            missing[piece_lbl] = shortage

    # 2. Simulate board state step-by-step to generate an ordered, collision-free move sequence
    sim_board: dict[str, str] = dict(board)       # sq -> piece label currently occupying sq
    pending: dict[str, str] = dict(desired_target) # current_sq -> final_target_sq (or 'cemetery')
    if move_surplus_to_cemetery:
        for sq, _ in surplus:
            pending[sq] = "cemetery"

    moves: list[dict] = []
    cycles_broken = 0
    max_iters = 200  # Safety guard against impossible states

    for _ in range(max_iters):
        if not pending:
            break

        # A) Find all direct moves whose destination is empty (or 'cemetery')
        direct = [
            (src, dst)
            for src, dst in pending.items()
            if dst == "cemetery" or dst not in sim_board
        ]

        if direct:
            # Prefer moves whose source square is WANTED as a destination by another pending piece
            # (unblocks chains first), then shortest physical travel distance.
            wanted_srcs = set(pending.values())
            direct.sort(key=lambda pair: (
                0 if pair[0] in wanted_srcs else 1,
                0 if pair[1] == "cemetery" else 1,
                square_dist(pair[0], pair[1]) if pair[1] != "cemetery" else 99.0,
            ))
            src, dst = direct[0]
            piece_lbl = sim_board.pop(src)
            del pending[src]
            if dst != "cemetery":
                sim_board[dst] = piece_lbl
            moves.append({
                "src": src,
                "dst": dst,
                "piece": piece_lbl,
                "reason": "cemetery" if dst == "cemetery" else "direct",
            })
            continue

        # B) No direct moves left -> every remaining pending piece is blocked by another piece!
        #    Check if a blocking piece is a surplus piece still sitting on a needed target square.
        surplus_blockers = [
            sq for sq, _ in surplus
            if sq in sim_board and sq in pending.values() and sq not in pending
        ]
        if surplus_blockers:
            blk = surplus_blockers[0]
            tmp = _pick_temp_parking_square(set(sim_board.keys()), blk, set(pending.values()))
            if tmp is None:
                break
            piece_lbl = sim_board.pop(blk)
            sim_board[tmp] = piece_lbl
            moves.append({
                "src": blk,
                "dst": tmp,
                "piece": piece_lbl,
                "reason": "clear_surplus",
            })
            continue

        # C) Pure permutation cycle (e.g. d1 <-> e1 swap): park one piece temporarily on an empty square
        #    Pick a piece whose destination is closest, break the cycle via a central empty square.
        cycle_src = min(pending.keys(), key=lambda s: square_dist(s, pending[s]))
        final_dst = pending[cycle_src]
        tmp_sq = _pick_temp_parking_square(set(sim_board.keys()), cycle_src, set(pending.values()))
        if tmp_sq is None:
            break

        piece_lbl = sim_board.pop(cycle_src)
        del pending[cycle_src]
        sim_board[tmp_sq] = piece_lbl
        pending[tmp_sq] = final_dst
        cycles_broken += 1
        moves.append({
            "src": cycle_src,
            "dst": tmp_sq,
            "piece": piece_lbl,
            "reason": f"park_cycle (dest {final_dst})",
        })

    return {
        "moves": moves,
        "already_placed": sorted(already_placed),
        "missing": missing,
        "surplus": sorted(surplus),
        "cycles_broken": cycles_broken,
    }


def format_ascii_board(detected_board: dict[str, str]) -> str:
    """Render an 8x8 compact ASCII diagram of the detected board for terminal inspection."""
    lines = ["     a   b   c   d   e   f   g   h", "   +---+---+---+---+---+---+---+---+"]
    for r in reversed(RANKS):
        cells = []
        for f in FILES:
            sq = f"{f}{r}"
            lbl = detected_board.get(sq)
            cells.append(f" {SHORT_LABELS[lbl]}" if lbl in SHORT_LABELS else " . ")
        lines.append(f" {r} |" + "|".join(cells) + f"| {r}")
        lines.append("   +---+---+---+---+---+---+---+---+")
    lines.append("     a   b   c   d   e   f   g   h")
    return "\n".join(lines)
