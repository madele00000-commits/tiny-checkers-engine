#!/usr/bin/env python3
"""Tiny checkers (English draughts) engine.

Alpha-beta negamax with iterative deepening, transposition table,
capture-only quiescence and a hard node budget. Standard library only.

Board: bytes of length 32 over the dark squares. Square index =
rank*4 + halffile, rank 0..7 (rank 1..8), halffile 0..3, real file =
2*halffile + (rank & 1). Pieces: 0 empty, 1 black man, 2 black king,
5 white man, 6 white king. Colour = piece >> 2 (0 black, 1 white),
type = piece & 3 (1 man, 2 king).
"""

import json
import os
import urllib.request

# ---------------------------------------------------------------- geometry

DIR_RANK = (1, 1, -1, -1)
DIR_FILE = (-1, 1, -1, 1)
FILES = "abcdefgh"


def _file(sq):
    return (sq & 3) << 1 | (sq >> 2) & 1


STEP = [[-1] * 4 for _ in range(32)]   # one diagonal step per direction
JUMP = [[-1] * 4 for _ in range(32)]   # landing square of a jump per direction

for _sq in range(32):
    _r, _f = _sq >> 2, _file(_sq)
    for _d in range(4):
        _r1, _f1 = _r + DIR_RANK[_d], _f + DIR_FILE[_d]
        if 0 <= _r1 < 8 and 0 <= _f1 < 8:
            STEP[_sq][_d] = _r1 * 4 + (_f1 >> 1)
            _r2, _f2 = _r1 + DIR_RANK[_d], _f1 + DIR_FILE[_d]
            if 0 <= _r2 < 8 and 0 <= _f2 < 8:
                JUMP[_sq][_d] = _r2 * 4 + (_f2 >> 1)


def _dirs(piece, col):
    """Directions a piece may move/capture: kings all four, men forward."""
    if piece & 3 == 2:
        return (0, 1, 2, 3)
    return (0, 1) if col == 0 else (2, 3)


def _crowns(col, sq):
    return sq >= 28 if col == 0 else sq < 4


# ------------------------------------------------------------- move generation
# A move is (path, taken): path = tuple of squares the piece stands on
# (start plus each landing), taken = tuple of captured square indices.

_GEN_CACHE = {}


def _has_jump(b, sq, p, col):
    for d in _dirs(p, col):
        land = JUMP[sq][d]
        if land < 0 or b[land] != 0:
            continue
        mid = STEP[sq][d]
        m = b[mid]
        if m and (m >> 2) != col:
            return True
    return False


def _dfs_jumps(b, sq, p, col, path, taken, out):
    """Every continuation of the jump sequence of p on sq (p already lifted)."""
    any_jump = False
    for d in _dirs(p, col):
        land = JUMP[sq][d]
        if land < 0 or b[land] != 0:
            continue
        mid = STEP[sq][d]
        m = b[mid]
        if m == 0 or (m >> 2) == col:
            continue
        any_jump = True
        b[mid] = 0
        path.append(land)
        taken.append(mid)
        if (p & 3) == 1 and _crowns(col, land):
            # A man crowned mid-jump ends the move at once.
            out.append((tuple(path), tuple(taken)))
        else:
            _dfs_jumps(b, land, p, col, path, taken, out)
        taken.pop()
        path.pop()
        b[mid] = m
    if not any_jump and taken:
        out.append((tuple(path), tuple(taken)))


def gen_all(board, black):
    """(captures, quiets) for the side to move; quiets empty when captures exist."""
    key = (board, black)
    hit = _GEN_CACHE.get(key)
    if hit is not None:
        return hit
    col = 0 if black else 1
    b = bytearray(board)
    caps = []
    any_cap = False
    for sq in range(32):
        p = board[sq]
        if p and (p >> 2) == col and _has_jump(b, sq, p, col):
            any_cap = True
            break
    if any_cap:
        for sq in range(32):
            p = board[sq]
            if not p or (p >> 2) != col or not _has_jump(b, sq, p, col):
                continue
            b[sq] = 0
            path = [sq]
            taken = []
            _dfs_jumps(b, sq, p, col, path, taken, caps)
            path.pop()
            b[sq] = p
        quiets = []
    else:
        quiets = []
        for sq in range(32):
            p = board[sq]
            if not p or (p >> 2) != col:
                continue
            for d in _dirs(p, col):
                to = STEP[sq][d]
                if to >= 0 and b[to] == 0:
                    quiets.append(((sq, to), ()))
        caps = []
    if len(_GEN_CACHE) > 150000:
        _GEN_CACHE.clear()
    _GEN_CACHE[key] = (caps, quiets)
    return caps, quiets


def gen_moves(board, black):
    caps, quiets = gen_all(board, black)
    return caps if caps else quiets


def apply_move(board, move, black):
    path, taken = move
    b = bytearray(board)
    frm, to = path[0], path[-1]
    p = b[frm]
    b[frm] = 0
    for s in taken:
        b[s] = 0
    if (p & 3) == 1 and _crowns(0 if black else 1, to):
        p = 2 if black else 6
    b[to] = p
    return bytes(b)


# ------------------------------------------------------------------ evaluation

ADV = (0, 8, 16, 26, 38, 54, 76, 0)  # advancement bonus by rank for men


def evaluate(board, black):
    """Score in centipawns from the side-to-move perspective."""
    s = 0
    total = 0
    diff = 0  # black material minus white material, man=100 king=158
    for i, p in enumerate(board):
        if p == 0:
            continue
        total += 1
        col = p >> 2
        r = i >> 2
        f = _file(i)
        if p & 3 == 1:  # man
            v = 100 + ADV[r if col == 0 else 7 - r]
            if col == 0:
                if r == 0:
                    v += 8
                elif r == 1:
                    v += 3
            else:
                if r == 7:
                    v += 8
                elif r == 6:
                    v += 3
            diff += 100 if col == 0 else -100
        else:  # king
            v = 158
            cd = min(abs(f - 3), abs(f - 4))
            v += 4 * (3 - cd) + (4 if 2 <= r <= 5 else -2)
            diff += 158 if col == 0 else -158
        v += 6 - 2 * min(abs(f - 3), abs(f - 4))  # centre-file bonus
        s += v if col == 0 else -v
    if total <= 14 and diff:
        bonus = (14 - total) * 4 + (8 if abs(diff) >= 100 else 0)
        s += bonus if diff > 0 else -bonus
    return s if black else -s


# ------------------------------------------------------------------ search

MATE = 100000
CAP = int(os.environ.get("CK_NODE_CAP", "20000"))
_nodes = 0
_TT = {}
_HIST = [[0] * 1024, [0] * 1024]


class _Abort(Exception):
    pass


def _bump():
    global _nodes
    _nodes += 1
    if _nodes > CAP + CAP // 2:
        raise _Abort


def _order(moves, ttmove, col):
    """TT move first, then captures by length, history heuristic last."""
    def key(m):
        if m == ttmove:
            return (0, 0, 0)
        if m[1]:
            return (1, -len(m[1]), -_HIST[col][m[0][0] * 32 + m[0][1]])
        return (2, 0, -_HIST[col][m[0][0] * 32 + m[0][1]])
    return sorted(moves, key=key)


def _qsearch(board, black, alpha, beta, ply):
    _bump()
    caps, _ = gen_all(board, black)
    if not caps:
        return evaluate(board, black)
    col = 0 if black else 1
    best = -MATE * 2
    for m in _order(caps, None, col):
        v = -_qsearch(apply_move(board, m, black), not black, -beta, -alpha, ply + 1)
        if v > best:
            best = v
        if v > alpha:
            alpha = v
        if alpha >= beta:
            break
    return best


def _search(board, black, depth, alpha, beta, ply):
    _bump()
    if depth == 0:
        return _qsearch(board, black, alpha, beta, ply)
    caps, quiets = gen_all(board, black)
    moves = caps if caps else quiets
    if not moves:
        return -MATE + ply
    col = 0 if black else 1
    a0 = alpha
    ent = _TT.get((board, black))
    ttmove = None
    if ent is not None and ent[0] >= depth:
        d, v, flag, bm = ent
        if flag == 0:
            return v
        if flag == 1:
            if v > alpha:
                alpha = v
        elif v < beta:
            beta = v
        if alpha >= beta:
            return v
        ttmove = bm
    best = -MATE * 2
    bestm = None
    for m in _order(moves, ttmove, col):
        v = -_search(apply_move(board, m, black), not black, depth - 1,
                     -beta, -alpha, ply + 1)
        if v > best:
            best, bestm = v, m
        if v > alpha:
            alpha = v
        if alpha >= beta:
            _HIST[col][m[0][0] * 32 + m[0][1]] += depth * depth
            break
    if bestm is not None:
        if best <= a0:
            flag = 2
        elif best >= beta:
            flag = 1
        else:
            flag = 0
        _TT[(board, black)] = (depth, best, flag, bestm)
    return best


def _root(board, black, depth):
    """One iterative-deepening iteration; returns (value, best_move)."""
    _bump()
    caps, quiets = gen_all(board, black)
    moves = caps if caps else quiets
    col = 0 if black else 1
    ent = _TT.get((board, black))
    ttmove = ent[3] if ent is not None else None
    alpha = -MATE
    beta = MATE
    best = -MATE * 2
    bestm = moves[0]
    for m in _order(moves, ttmove, col):
        v = -_search(apply_move(board, m, black), not black, depth - 1,
                     -beta, -alpha, 1)
        if v > best:
            best, bestm = v, m
        if v > alpha:
            alpha = v
    _TT[(board, black)] = (depth, best, 0 if alpha < beta else 1, bestm)
    return best, bestm


def choose_move(board, black):
    """Iterative deepening under the node cap; last completed depth wins."""
    global _nodes
    _nodes = 0
    _TT.clear()
    _GEN_CACHE.clear()
    for h in _HIST:
        h[:] = [0] * 1024
    caps, quiets = gen_all(board, black)
    moves = caps if caps else quiets
    if not moves:
        return None
    fallback = _order(moves, None, 0 if black else 1)[0]
    best = fallback
    depth = 2
    while depth <= 64:
        try:
            _, bm = _root(board, black, depth)
        except _Abort:
            break
        best = bm
        depth += 1
    return best


# ------------------------------------------------------------------ driver

_PIECES = ".bB..wW"


def parse_position(text):
    parts = text.split()
    board = bytes(_PIECES.index(c) for c in parts[0])
    return board, parts[1] == "b"


def move_text(move):
    out = []
    for sq in move[0]:
        out.append(FILES[_file(sq)] + str((sq >> 2) + 1))
    return "".join(out)


def _post(base, path, obj):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(obj).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    base = os.environ.get("MAKEFUN_ENV_URL", "http://127.0.0.1:18431")
    while True:
        st = _post(base, "/game", {})
        if st.get("status") == "done":
            return
        while st.get("status") == "your_move":
            board, black = parse_position(st["position"])
            move = choose_move(board, black)
            text = move_text(move)
            legal = set(st.get("legal_moves") or [])
            if legal and text not in legal:
                text = sorted(legal)[0]
            st = _post(base, "/move", {"game": st["game"], "move": text})


if __name__ == "__main__":
    main()
