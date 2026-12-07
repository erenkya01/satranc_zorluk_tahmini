"""Evaluate existing v4 predictions on raw-FEN-disjoint test subset; no training."""
import argparse, json, sqlite3
from pathlib import Path
import numpy as np
import joblib
from sklearn.metrics import r2_score


def norm(fen):
    p = fen.split() if fen else []
    return ' '.join(p[:4]) if len(p) == 6 else None


def metrics(y, p, m):
    yt, pt = y[m].astype(float), p[m].astype(float)
    if not len(yt): return {'n': 0}
    e = pt - yt
    return {'n': len(yt), 'rmse': float(np.sqrt(np.mean(e**2))), 'mae': float(np.mean(abs(e))), 'bias': float(np.mean(e)), 'r2': float(r2_score(yt, pt)) if len(yt)>1 else None}


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db', type=Path, default=root/'data/puzzles.db')
    ap.add_argument('--models', type=Path, default=root/'models_v4')
    ap.add_argument('--out', type=Path, default=root/'reports/v4_overlap_evaluation.json')
    a = ap.parse_args()
    if a.out.exists(): ap.error('Output exists; choose a new --out path.')
    print('1/3 Checking FEN overlap and reconstructing original test order...', flush=True)
    with sqlite3.connect(a.db.resolve().as_uri()+'?mode=ro', uri=True) as con:
        con.execute('PRAGMA query_only=ON')
        con.execute('PRAGMA temp_store=FILE')
        con.create_function('norm_fen',1,norm,deterministic=True)
        rows = con.execute('''WITH known AS (SELECT norm_fen(fen) AS f, MAX(split='train') AS tr, MAX(split='val') AS va FROM raw_puzzles WHERE split IN ('train','val') GROUP BY f)
        SELECT r.puzzle_id,r.rating,COALESCE(k.tr,0),COALESCE(k.va,0),norm_fen(r.fen) IS NULL
        FROM raw_puzzles r JOIN structural_features s ON s.puzzle_id=r.puzzle_id JOIN maia2_features m1 ON m1.puzzle_id=r.puzzle_id JOIN maia2_ply3_features m3 ON m3.puzzle_id=r.puzzle_id JOIN maia2_v4_features m4 ON m4.puzzle_id=r.puzzle_id
        LEFT JOIN known k ON k.f=norm_fen(r.fen) WHERE r.split='test' ORDER BY s.puzzle_id''').fetchall()
    y_db=np.array([r[1] for r in rows],dtype=np.float32)
    tr=np.array([r[2] for r in rows],dtype=bool); va=np.array([r[3] for r in rows],dtype=bool)
    invalid=np.array([r[4] for r in rows],dtype=bool)
    with np.load(a.models/'v4_oof_and_test.npz',allow_pickle=False) as z:
        y=z['y_test'].astype(np.float32)
        l,x,c,ens=[z[k].astype(np.float32) for k in ('test_lgb','test_xgb','test_cat','test_ens')]
        ctx=z['test_context'].astype(np.float32)
    if not np.array_equal(y,y_db) or len(set(r[0] for r in rows))!=len(rows): raise RuntimeError('Saved test ratings/order or unique IDs do not match current DB. Stop.')
    print('2/3 Reconstructing residual and calibrated predictions from saved models...',flush=True)
    stack=np.column_stack([l,x,c]); meta=np.column_stack([l,x,c,ens,stack.std(axis=1),np.ptp(stack,axis=1),l-x,l-c,x-c,ctx]).astype(np.float32)
    alpha=float(json.loads((a.models/'residual_meta.json').read_text(encoding='utf-8'))['alpha'])
    res=(ens+alpha*np.mean([m.predict(meta) for m in joblib.load(a.models/'residual_models.joblib')],axis=0).astype(np.float32)).astype(np.float32)
    final=np.mean([m.predict(res.reshape(-1,1)) for m in joblib.load(a.models/'calibrator.joblib')],axis=0).astype(np.float32)
    if not all(np.isfinite(p).all() for p in (y,ens,res,final)): raise RuntimeError('Nonfinite values detected.')
    masks={'full':np.ones(len(y),bool),'raw_fen_disjoint':~(tr|va|invalid),'raw_fen_overlap':(tr|va)&~invalid,'seen_train':tr&~invalid,'seen_val_only':va&~tr&~invalid}
    report={'alignment':'Original ORDER BY puzzle_id reconstructed; all saved ratings matched. NPZ has no IDs, so identity cannot be independently proven.', 'scope':'Raw FEN first four fields only; no retraining. Validation overlap with train remains.', 'invalid_fen':int(invalid.sum()), 'stages':{k:{n:metrics(y,p,m) for n,m in masks.items()} for k,p in [('ensemble',ens),('residual',res),('calibrated',final)]}}
    print('3/3 Writing report...',flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2)); print('Saved:',a.out)

if __name__=='__main__': main()
