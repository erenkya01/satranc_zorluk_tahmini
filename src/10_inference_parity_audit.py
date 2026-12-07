"""Compare training features with cached and live inference on sampled test puzzles.
Run from the project root. No database writes or model training.
"""
import argparse
import importlib
import json
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DB = ROOT / 'data' / 'puzzles.db'
TABLES = ['structural_features', 'maia2_features', 'maia2_ply3_features', 'maia2_v4_features']
SKIP = {'puzzle_id', 'rating', 'split', 'rating_deviation'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-group', type=int, default=5)
    args = parser.parse_args()
    if args.per_group < 1: parser.error('--per-group must be positive')
    from src.inference import PuzzleDifficultyPredictor
    train = importlib.import_module('src.03_train_v4_gbdt')
    predictor = PuzzleDifficultyPredictor(ROOT / 'models_v4')
    assert predictor.is_v4, 'v4 models required'
    cols = predictor.feature_cols
    if len(cols) != 107 or len(set(cols)) != 107: raise ValueError('Unexpected v4 feature schema')
    conn = sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA query_only=ON')
    rows = []
    # Deterministic sample from each combination of raw side and solution depth.
    for side in ['w', 'b']:
        for group, cond in [('one', 's.solver_moves_count = 1'), ('two', 's.solver_moves_count = 2'), ('three_plus', 's.solver_moves_count >= 3')]:
            samples = conn.execute(f'''SELECT r.puzzle_id,r.fen,r.moves,r.rating
                FROM raw_puzzles r JOIN structural_features s ON r.puzzle_id=s.puzzle_id
                WHERE r.split='test' AND r.fen LIKE ? AND {cond}
                ORDER BY r.puzzle_id LIMIT ?''', (f'% {side} %', args.per_group)).fetchall()
            rows.extend((side, group, r) for r in samples)
    if not rows: raise RuntimeError('No test puzzles selected')
    results=[]
    stats={mode:{c:{'mismatch_count':0,'max_abs_diff':0.0} for c in cols} for mode in ['cached','live']}
    for i,(side,group,row) in enumerate(rows,1):
        pid,fen,moves,rating = (row[c] for c in ['puzzle_id','fen','moves','rating'])
        result={'puzzle_id':pid,'raw_side':side,'depth_group':group,'rating':rating}
        try:
            raw={}
            for table in TABLES:
                rec=conn.execute(f'SELECT * FROM {table} WHERE puzzle_id=?',(pid,)).fetchone()
                if rec is None: raise ValueError(f'Missing {table}')
                for c in rec.keys():
                    if c not in SKIP:
                        if c in raw: raise ValueError(f'Duplicate feature: {c}')
                        raw[c]=rec[c]
            df=pd.DataFrame([raw]); train.add_v4_interactions(df)
            expected=df[cols].to_numpy(dtype=np.float32)[0]
            if not np.isfinite(expected).all(): raise ValueError('Nonfinite training features')
        except Exception as exc:
            result['reference_error']=repr(exc); results.append(result); continue
        for mode, key in [('cached',pid),('live',None)]:
            try:
                pred=predictor.predict(fen,moves,puzzle_id=key)
                actual=np.asarray([pred['features'][c] for c in cols],dtype=np.float32)
                if not np.isfinite(actual).all(): raise ValueError('Nonfinite inference features')
                diff=np.abs(actual.astype(float)-expected.astype(float))
                mismatches=~np.isclose(actual,expected,rtol=1e-4,atol=1e-5)
                details={}
                for j,c in enumerate(cols):
                    st=stats[mode][c]; st['max_abs_diff']=max(st['max_abs_diff'],float(diff[j])); st['mismatch_count']+=int(mismatches[j])
                    if mismatches[j]: details[c]={'training':float(expected[j]),'inference':float(actual[j]),'abs_diff':float(diff[j])}
                result[mode]={'predicted_rating':pred['predicted_rating'],'mismatch_count':int(mismatches.sum()),'mismatches':details}
            except Exception as exc: result[mode]={'error':repr(exc)}
        if all('predicted_rating' in result[m] for m in ['cached','live']):
            result['live_minus_cached_elo']=result['live']['predicted_rating']-result['cached']['predicted_rating']
        results.append(result)
        print(f'[{i}/{len(rows)}] {pid}: cached={result.get("cached",{}).get("mismatch_count","ERROR")}, live={result.get("live",{}).get("mismatch_count","ERROR")}',flush=True)
    conn.close()
    summary={}
    for mode in stats:
        good=[r[mode] for r in results if 'mismatch_count' in r.get(mode,{})]
        summary[mode]={'successful':len(good),'failed':len(results)-len(good),'exact_within_tolerance':sum(r['mismatch_count']==0 for r in good),'features_with_mismatch':{c:v for c,v in stats[mode].items() if v['mismatch_count']}}
    deltas=[abs(r['live_minus_cached_elo']) for r in results if 'live_minus_cached_elo' in r]
    out={'sample_n':len(results),'feature_n':len(cols),'tolerance':{'rtol':1e-4,'atol':1e-5},'summary':summary,'prediction_difference':{'n':len(deltas),'mean_abs_elo':float(np.mean(deltas)) if deltas else None,'max_abs_elo':max(deltas) if deltas else None},'rows':results,'limitations':['Small deterministic sample, not population estimates.','Live inference may initialize Maia-2 weights/cache.','Small numeric differences may reflect batch precision; default vectors can conceal failed extractions.','Cached and live predictions compared; no independent batch model reproduction.']}
    path=ROOT/'reports'/'inference_parity_audit.json'; path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2,ensure_ascii=False)); print(f'Saved: {path}')

if __name__=='__main__': main()
