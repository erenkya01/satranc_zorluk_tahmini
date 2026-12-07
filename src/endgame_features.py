"""Deterministic structural extension for v4. Input: Lichess raw FEN + UCI moves.
Moves[0] is the opponent's setup move. No labels, themes, RD or engines used.
"""
import chess

SIDE_COLS = (
    'knights', 'bishops', 'passed_pawns', 'passed_min_promotion_steps',
    'isolated_pawns', 'doubled_pawn_excess', 'king_to_own_passed_min',
    'king_to_enemy_passed_min', 'king_to_enemy_promotion_min', 'king_center_dist',
)
NEW_COLS = [f'eg_{side}_{name}' for side in ('solver', 'opp') for name in SIDE_COLS] + [
    'eg_king_distance', 'eg_solver_king_legal_moves_start',
    'eg_solver_pawn_moves', 'eg_solver_king_moves',
    'eg_later_solver_legal_min', 'eg_later_solver_legal_mean', 'eg_later_solver_legal_max',
    'eg_later_opp_legal_min', 'eg_later_opp_legal_mean', 'eg_later_opp_legal_max',
    'eg_solver_passed_change', 'eg_opp_passed_change',
]
CENTER = (chess.D4, chess.D5, chess.E4, chess.E5)
# A passed pawn has no opposing pawn ahead on its own or adjacent files.
PASSED_MASK = {}
for color in (chess.WHITE, chess.BLACK):
    for sq in chess.SQUARES:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        ranks = range(r+1, 8) if color else range(r)
        PASSED_MASK[color, sq] = sum(1 << chess.square(ff, rr)
                                    for ff in range(max(0,f-1), min(8,f+2)) for rr in ranks)


def passed_pawns(board, color):
    enemies = board.pieces_mask(chess.PAWN, not color)
    return [sq for sq in board.pieces(chess.PAWN, color)
            if not (PASSED_MASK[color, sq] & enemies)]


def promotion_square(sq, color):
    return chess.square(chess.square_file(sq), 7 if color else 0)


def min_dist(king, squares):
    # 8 is outside the range of Chebyshev distance on a chessboard (0..7).
    return min((chess.square_distance(king, sq) for sq in squares), default=8)


def side_features(board, color, own_passed, enemy_passed):
    pawns = board.pieces_mask(chess.PAWN, color)
    counts = [chess.popcount(pawns & mask) for mask in chess.BB_FILES]
    isolated = sum(n for f,n in enumerate(counts) if n and
                   (f == 0 or counts[f-1] == 0) and (f == 7 or counts[f+1] == 0))
    doubled = sum(max(0, n-1) for n in counts)
    king = board.king(color)
    if king is None:
        raise ValueError('Missing king')
    return [len(board.pieces(chess.KNIGHT, color)), len(board.pieces(chess.BISHOP, color)),
            len(own_passed), min((abs(chess.square_rank(promotion_square(sq,color))-
                                     chess.square_rank(sq)) for sq in own_passed), default=8),
            isolated, doubled, min_dist(king,own_passed), min_dist(king,enemy_passed),
            min_dist(king,[promotion_square(sq,not color) for sq in enemy_passed]),
            min_dist(king,CENTER)]


def summary(values):
    # -1 means no later turn exists. Existing solution length disambiguates absence.
    return [min(values), sum(values)/len(values), max(values)] if values else [-1.,-1.,-1.]


def extract(fen, moves):
    tokens = moves.split()
    if len(tokens) < 2:
        raise ValueError('Expected setup and at least one solver move')
    b = chess.Board(fen)
    if not b.is_valid():
        raise ValueError('Invalid raw FEN')
    setup = b.parse_uci(tokens[0])
    if not setup:
        raise ValueError('Null setup move')
    b.push(setup)
    solver = b.turn
    opp = not solver
    sp, op = passed_pawns(b,solver), passed_pawns(b,opp)
    out = side_features(b,solver,sp,op) + side_features(b,opp,op,sp)
    out.extend([chess.square_distance(b.king(solver),b.king(opp)),
                sum(1 for _ in b.generate_legal_moves(from_mask=b.pieces_mask(chess.KING,solver)))])
    pawn_moves = king_moves = 0
    later_solver, later_opp = [], []
    for i, token in enumerate(tokens[1:]):
        move = b.parse_uci(token)
        if not move:
            raise ValueError('Null solution move')
        if b.turn == solver:
            pt = b.piece_type_at(move.from_square)
            pawn_moves += int(pt == chess.PAWN)
            king_moves += int(pt == chess.KING)
            if i >= 2:
                later_solver.append(b.legal_moves.count())
        elif i >= 3:
            later_opp.append(b.legal_moves.count())
        b.push(move)
    out.extend([pawn_moves,king_moves] + summary(later_solver) + summary(later_opp) +
               [len(passed_pawns(b,solver))-len(sp), len(passed_pawns(b,opp))-len(op)])
    if len(out) != len(NEW_COLS):
        raise RuntimeError('Feature count mismatch')
    return out


def extract_row(row):
    pid, fen, moves = row
    try:
        return extract(fen,moves)
    except Exception as exc:
        raise ValueError(f'New feature extraction failed for puzzle {pid}: {exc}') from exc


def self_test():
    # Test the board after the setup move: white e-pawn passed, black h-pawn passed.
    b = chess.Board('7k/7p/8/4P3/8/8/8/K7 w - - 0 1')
    assert passed_pawns(b,chess.WHITE)==[chess.E5]
    assert passed_pawns(b,chess.BLACK)==[chess.H7]
    assert side_features(b,chess.WHITE,[chess.E5],[chess.H7])[3]==3
    assert side_features(b,chess.BLACK,[chess.H7],[chess.E5])[3]==6
    b = chess.Board('7k/8/3p4/4P3/8/8/8/K7 w - - 0 1')
    assert passed_pawns(b,chess.WHITE)==[]
    assert passed_pawns(b,chess.BLACK)==[]
    # Legal opening moves: black is solver after e2e4, two solver turns.
    fen = chess.STARTING_FEN
    v = dict(zip(NEW_COLS,extract(fen,'e2e4 e7e5 g1f3 b8c6')))
    assert v['eg_solver_knights']==2 and v['eg_solver_bishops']==2
    assert v['eg_solver_pawn_moves']==1 and v['eg_solver_king_moves']==0
    assert v['eg_later_solver_legal_min']>0 and v['eg_later_opp_legal_min']==-1
    assert v['eg_king_distance']==7
    v = dict(zip(NEW_COLS,extract(fen,'e2e4 e7e5')))
    assert v['eg_later_solver_legal_min']==-1
    try:
        extract(fen,'e2e4 e2e5')
    except ValueError:
        pass
    else:
        raise AssertionError('Illegal move was not rejected')
    print(f'New feature self-test passed ({len(NEW_COLS)} columns).',flush=True)

if __name__=='__main__':
    self_test()
