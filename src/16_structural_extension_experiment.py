"""v4 + 32 structural features, matched full train/validation comparison.
No test access, original DB/model writes, or Maia/Stockfish inference.
Place this and endgame_features.py in src/. Run from the project root.
"""
import argparse
import importlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from endgame_features import NEW_COLS, extract_row, self_test

ROOT = Path(__file__).resolve().parent.parent
BANDS = ['<1100','1100-1499','1500-1899','1900-2299','2300+']
EDGES = [1100,1500,1900,2300]

def band(y):
    return np.searchsorted(EDGES, y, side='right')


def weights(y, rd, factors):
    if not np.isfinite(rd).all() or np.any(rd <= 0):
        raise ValueError('Invalid rating deviation')
    rd_w = np.clip((np.median(rd) / np.clip(rd, 40, 120)) ** 2, .35, 2.25)
    w = rd_w * np.asarray(factors, dtype=np.float32)[band(y)]
    return (w / w.mean()).astype(np.float32)


def basic(y, p):
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    if not len(y):
        return {'n': 0}
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite predictions or labels')
    e = p-y
    a = abs(e)
    mse = float(np.mean(e**2))
    var = float(np.var(y))
    return dict(n=len(y), rmse=float(np.sqrt(mse)), mae=float(a.mean()),
                r2=1-mse/var if var else None, bias=float(e.mean()),
                within_100=float(np.mean(a<=100)), within_200=float(np.mean(a<=200)),
                within_300=float(np.mean(a<=300)), over_500=float(np.mean(a>500)),
                under_500=float(np.mean(e < -500)), overestimate_500=float(np.mean(e > 500)))


def evaluate(y, p):
    a, b = band(y), band(p)
    cm = np.bincount(a*5+b, minlength=25).reshape(5,5)
    recall = np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(5), where=cm.sum(1)>0)
    precision = [float(cm[i,i]/cm[:,i].sum()) if cm[:,i].sum() else None for i in range(5)]
    return {'overall': basic(y,p), 'exact_class_accuracy': float(np.mean(a==b)),
            'within_one_class_accuracy': float(np.mean(abs(a-b)<=1)),
            'balanced_class_recall': float(recall.mean()), 'confusion_matrix': cm.tolist(),
            'actual_bands': {name: {**basic(y[a==i],p[a==i]), 'recall':float(recall[i]),
                                    'precision':precision[i], 'predicted_n':int(cm[:,i].sum())}
                             for i,name in enumerate(BANDS)},
            'predicted_bands': {name:basic(y[b==i],p[b==i]) for i,name in enumerate(BANDS)}}



def load_split(con, query, raw, cols, interaction_fn, split, n, pool, out):
    X = np.empty((n, len(cols)+len(NEW_COLS)), dtype=np.float32)
    y = np.empty(n,dtype=np.float32)
    rd = np.empty(n,dtype=np.float32)
    ids = np.empty(n,dtype='S16')
    pos = 0
    previous = None
    with tqdm(total=n,desc=f'{split}: features',unit='puzzle') as bar:
        for df in pd.read_sql_query(query,con,params=(split,),chunksize=20000):
            end = pos+len(df)
            if end > n:
                raise RuntimeError(f'Too many {split} rows')
            id_list = df.puzzle_id.tolist()
            if any(not isinstance(s,str) or not s.isascii() or not 0<len(s)<=16 for s in id_list):
                raise ValueError('Unexpected puzzle ID format')
            if (previous is not None and id_list[0]<=previous) or any(a>=b for a,b in zip(id_list,id_list[1:])):
                raise RuntimeError('Duplicate or unordered puzzle ID')
            previous=id_list[-1]
            rows = list(df[['puzzle_id','fen','moves']].itertuples(index=False,name=None))
            new = np.asarray(list(pool.map(extract_row, rows, chunksize=128)),dtype=np.float32)
            if new.shape!=(len(df),len(NEW_COLS)) or not np.isfinite(new).all():
                raise RuntimeError('New feature shape/nonfinite error')
            # Match original v4: interactions calculated before float32 conversion.
            interaction_fn(df)
            base=df[cols].to_numpy(dtype=np.float32)
            if not np.isfinite(base).all():
                raise RuntimeError('Nonfinite existing features')
            X[pos:end,:len(cols)] = base
            X[pos:end,len(cols):] = new
            y[pos:end] = df.rating
            rd[pos:end] = df.rating_deviation
            ids[pos:end] = id_list
            pos=end
            bar.update(len(df))
    if pos!=n or not np.isfinite(y).all() or not np.isfinite(rd).all() or np.any(rd<=0):
        raise RuntimeError(f'Invalid {split}: {pos} rows, expected {n}')
    # Save the new columns and explicit IDs for future experiments; not a replacement for production features.
    np.save(out/f'{split}_extra_features.npy', X[:,len(cols):],allow_pickle=False)
    np.save(out/f'{split}_puzzle_ids.npy',ids,allow_pickle=False)
    return X,y,rd,ids


def main():
    global np,pd,tqdm
    import numpy as np
    import pandas as pd
    import joblib
    import lightgbm as lgb
    from tqdm import tqdm
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=max(1,min(8,(os.cpu_count() or 4)-2)))
    ap.add_argument('--threads',type=int,default=-1)
    ap.add_argument('--out-dir',type=Path,default=ROOT/'models_v4_structural_experiment')
    ap.add_argument('--report',type=Path,default=ROOT/'reports/structural_extension_experiment.json')
    args=ap.parse_args()
    if args.workers<1: ap.error('--workers must be positive')
    if args.out_dir.exists() or args.report.exists(): ap.error('Output exists. Use new --out-dir AND --report paths; no overwrite.')
    self_test()
    sys.path.insert(0,str(ROOT))
    v4=importlib.import_module('src.03_train_v4_gbdt')
    m=ROOT/'models_v4'
    info=json.loads((m/'feature_cols.json').read_text(encoding='utf-8'))
    cols=info['feature_cols']
    pairs=[('sf','structural_features','struct_cols'),('m1','maia2_features','maia_p1_cols'),
           ('m3','maia2_ply3_features','maia_p3_cols'),('m4','maia2_v4_features','maia_v4_cols')]
    raw=[c for _,_,key in pairs for c in info[key]]
    if len(raw)!=94 or len(cols)!=107 or cols!=raw+v4.ENGINEERED_COLS_V4 or len(set(cols+NEW_COLS))!=len(cols)+len(NEW_COLS):
        raise RuntimeError('Unexpected or overlapping feature schema')
    select=', '.join(f'{alias}."{c}"' for alias,_,key in pairs for c in info[key])
    query=f'''SELECT r.puzzle_id,r.fen,r.moves,r.rating,r.rating_deviation,{select} FROM raw_puzzles r
        JOIN structural_features sf ON r.puzzle_id=sf.puzzle_id
        JOIN maia2_features m1 ON r.puzzle_id=m1.puzzle_id
        JOIN maia2_ply3_features m3 ON r.puzzle_id=m3.puzzle_id
        JOIN maia2_v4_features m4 ON r.puzzle_id=m4.puzzle_id
        WHERE r.split=? ORDER BY sf.puzzle_id'''
    db=ROOT/'data/puzzles.db'
    args.out_dir.mkdir(parents=True,exist_ok=False)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    (args.out_dir/'feature_cols.json').write_text(json.dumps({'feature_cols':cols+NEW_COLS,'base_feature_cols':cols,'extra_cols':NEW_COLS},indent=2),encoding='utf-8')
    t=time.perf_counter()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con, ProcessPoolExecutor(max_workers=args.workers) as pool:
        con.execute('PRAGMA query_only=ON')
        print('Loading validation and extracting new structural features first...',flush=True)
        Xv,yv,_,val_ids=load_split(con,query,raw,cols,v4.add_v4_interactions,'val',482400,pool,args.out_dir)
        # Same original LightGBM baseline; verify before expensive training extraction.
        base=joblib.load(m/'lgb_v4.joblib')
        if base.n_features_in_!=len(cols): raise RuntimeError('Baseline feature count mismatch')
        pb=base.predict(np.ascontiguousarray(Xv[:,:len(cols)])).astype(np.float32)
        baseline=evaluate(yv,pb)
        with np.load(m/'v4_oof_and_test.npz',allow_pickle=False) as z:
            if not np.array_equal(yv,z['y_val'].astype(np.float32)) or not np.allclose(pb,z['val_lgb'],rtol=0,atol=.05):
                raise RuntimeError('Saved validation labels or predictions mismatch')
        if abs(baseline['overall']['rmse']-232.49685029809308)>.05:
            raise RuntimeError('Unexpected baseline validation RMSE')
        del base
        print('Baseline verified. Loading train and extracting new structural features...',flush=True)
        X,y,rd,train_ids=load_split(con,query,raw,cols,v4.add_v4_interactions,'train',3858440,pool,args.out_dir)
    extraction_seconds=time.perf_counter()-t
    if np.intersect1d(train_ids,val_ids).size: raise RuntimeError('Train/validation ID overlap')
    del train_ids
    params=dict(n_estimators=9500,learning_rate=.042,num_leaves=319,min_child_samples=45,
                subsample=.8,subsample_freq=1,colsample_bytree=.70,reg_alpha=1.,reg_lambda=5.,
                n_jobs=args.threads,random_state=42,verbose=-1)
    w=weights(y,rd,[1.]*5)
    print(f'Training one LightGBM: {len(cols)} + {len(NEW_COLS)} = {X.shape[1]} columns',flush=True)
    t=time.perf_counter()
    model=lgb.LGBMRegressor(**params)
    model.fit(X,y,sample_weight=w,eval_set=[(Xv,yv)],callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(500)])
    pred=model.predict(Xv).astype(np.float32)
    result=evaluate(yv,pred)
    train_seconds=time.perf_counter()-t
    gains=model.booster_.feature_importance(importance_type='gain')
    total=float(gains.sum())
    report={'scope':'Original full train/validation, single LightGBM, RD weights only; no independent test. Validation reused for early stopping/development. Raw FEN overlap remains. Existing NPZ has no IDs; original validation ratings/predictions checked, new extra arrays have explicit IDs.',
            'params':params,'train_n':len(y),'val_n':len(yv),'base_feature_count':len(cols),'extra_feature_count':len(NEW_COLS),'extra_cols':NEW_COLS,
            'extraction_seconds':extraction_seconds,'training_seconds':train_seconds,'best_iteration':int(model.best_iteration_),
            'baseline_rd_only':baseline,'structural_extension':result,
            'delta_rmse':result['overall']['rmse']-baseline['overall']['rmse'],
            'extra_gain_pct':float(100*gains[len(cols):].sum()/total) if total else 0.,
            'extra_feature_gain_pct':{c:float(100*g/total) if total else 0. for c,g in sorted(zip(NEW_COLS,gains[len(cols):]),key=lambda pair:pair[1],reverse=True)},
            'limitations':['Gain importance is not causal; correlated features can substitute for one another.','No Stockfish/Maia inference; passed-pawn distances are geometric proxies, not exact tactical evaluation.','Experimental model not integrated into the app.']}
    joblib.dump(model,args.out_dir/'lgb_structural_extension.joblib')
    np.savez_compressed(args.out_dir/'validation_predictions.npz',puzzle_ids=val_ids,y_val=yv,baseline=pb,extension=pred)
    with args.report.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('Original:',baseline['overall'],flush=True)
    print('Extended:',result['overall'],flush=True)
    print('2300+ original:',baseline['actual_bands']['2300+'],flush=True)
    print('2300+ extended:',result['actual_bands']['2300+'],flush=True)
    print('Saved:',args.report,flush=True)

if __name__=='__main__':
    main()
