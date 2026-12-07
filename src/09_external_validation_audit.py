"""Read-only external validation audit. No training or inference."""
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / 'data' / 'puzzles.db'
SOURCES = [ROOT / 'testing_data_cropped.csv', ROOT / 'data' / 'testing_data_cropped.csv']
PRED = ROOT / 'models_v4' / 'external_validation_v4.csv'
OUT = ROOT / 'reports' / 'external_validation_audit.json'
RAPID = [f'success_prob_rapid_{e}' for e in range(1050, 2150, 100)]

def norm(fen):
    parts = str(fen).split()
    if len(parts) != 6:
        raise ValueError(f'Invalid FEN field count: {fen!r}')
    return ' '.join(parts[:4])

def metrics(df, col):
    if len(df) < 2 or df.pred_rating.nunique() < 2 or df[col].nunique() < 2:
        return {'n': len(df), 'pearson_r': None, 'spearman_rho': None, 'pearson_p': None}
    r, p = pearsonr(df.pred_rating, df[col])
    rho, _ = spearmanr(df.pred_rating, df[col])
    return {'n': len(df), 'pearson_r': float(r), 'spearman_rho': float(rho), 'pearson_p': float(p)}

def main():
    source = next((p for p in SOURCES if p.is_file()), None)
    if source is None or not PRED.is_file():
        raise FileNotFoundError(f'Need testing_data_cropped.csv and {PRED}; do not retrain.')
    a = pd.read_csv(source, dtype={'PuzzleId': str})
    b = pd.read_csv(PRED, dtype={'PuzzleId': str})
    keys = ['PuzzleId', 'FEN', 'Moves']
    for label, frame, required in [('source', a, keys + RAPID), ('predictions', b, keys + ['pred_rating'])]:
        missing = set(required) - set(frame.columns)
        if missing: raise ValueError(f'{label}: missing columns {missing}')
        if frame[keys].isna().any().any() or frame.PuzzleId.duplicated().any():
            raise ValueError(f'{label}: null identity fields or duplicate PuzzleId')
    if set(a.PuzzleId) != set(b.PuzzleId):
        raise ValueError('Prediction and source PuzzleId sets differ')
    df = a.merge(b[keys + ['pred_rating']], on='PuzzleId', suffixes=('', '_pred'), validate='one_to_one')
    for c in ['FEN', 'Moves']:
        if not df[c].map(lambda v: ' '.join(str(v).split())).equals(df[c+'_pred'].map(lambda v: ' '.join(str(v).split()))):
            raise ValueError(f'Prediction/source {c} differs for at least one ID')
    cols = RAPID + (['success_prob_blitz_1550'] if 'success_prob_blitz_1550' in df else [])
    for c in cols + ['pred_rating']:
        df[c] = pd.to_numeric(df[c], errors='raise')
        if not np.isfinite(df[c]).all(): raise ValueError(f'Nonfinite values: {c}')
        if c in cols and not df[c].between(0, 1).all(): raise ValueError(f'Probability outside [0,1]: {c}')
    df['fen_norm'] = df.FEN.map(norm)
    id_hits = {x: set() for x in df.PuzzleId}
    fen_hits = {x: set() for x in df.fen_norm}
    with sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.execute('PRAGMA query_only=ON')
        for pid, fen, split in conn.execute('SELECT puzzle_id, fen, split FROM raw_puzzles'):
            split = str(split).lower().replace('validation', 'val')
            if split not in {'train','val','test'}: raise ValueError(f'Unexpected split: {split}')
            if pid in id_hits: id_hits[pid].add(split)
            f = norm(fen)
            if f in fen_hits: fen_hits[f].add(split)
    df['id_hits'] = df.PuzzleId.map(id_hits)
    df['fen_hits'] = df.fen_norm.map(fen_hits)
    df['hits'] = [x | y for x,y in zip(df.id_hits, df.fen_hits)]
    clean = df[df.hits.map(lambda x: not x)]
    groups = {}
    p = clean[RAPID]
    for name, mask in [('easy', p.min(axis=1)>0.5), ('middle', (p.min(axis=1)<=0.5)&(p.max(axis=1)>=0.5)), ('hard', p.max(axis=1)<0.5)]:
        s = clean[mask]
        groups[name] = {'n': len(s), 'mean_pred_rating': float(s.pred_rating.mean()) if len(s) else None, 'mean_rapid_1550': float(s.success_prob_rapid_1550.mean()) if len(s) else None}
    def distribution(series):
        return {str(k): int(v) for k,v in series.map(lambda x: '+'.join(sorted(x)) or 'unseen_db').value_counts().items()}
    result = {'source': str(source), 'prediction_file': str(PRED), 'n_full': len(df), 'n_unseen_db': len(clean), 'id_matches': distribution(df.id_hits), 'fen_matches': distribution(df.fen_hits), 'union_matches': distribution(df.hits), 'full': {c: metrics(df,c) for c in ['success_prob_rapid_1550','success_prob_blitz_1550'] if c in cols}, 'unseen_db': {c: metrics(clean,c) for c in ['success_prob_rapid_1550','success_prob_blitz_1550'] if c in cols}, 'groups_unseen_db': groups, 'excluded_ids': df.loc[df.hits.map(bool),'PuzzleId'].tolist(), 'limitations': ['Raw FEN first four fields and PuzzleId only; no solver-position or pretraining overlap audit.', 'Probability provenance not verified; correlation is not Elo calibration.', 'Saved predictions are checked by identity and input, not independently recomputed.']}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    print(f'Saved: {OUT}')

if __name__ == '__main__':
    main()
