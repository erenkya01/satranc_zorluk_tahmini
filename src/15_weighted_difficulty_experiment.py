"""Full-scale v4 LightGBM target-weighting experiment; validation only.
Run from the project root with Python 3.11+. No test split access, no DB writes.
"""
import argparse
import gc
import importlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BANDS = ['<1100', '1100-1499', '1500-1899', '1900-2299', '2300+']
EDGES = [1100, 1500, 1900, 2300]
CONFIGS = {'mild': [1., 1., 1., 1.25, 1.75], 'strong': [1., 1., 1., 1.5, 2.5]}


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


def load_split(con, query, raw, cols, interaction_fn, split, n):
    X = np.empty((n,len(cols)),dtype=np.float32)
    y = np.empty(n,dtype=np.float32)
    rd = np.empty(n,dtype=np.float32)
    pos = 0
    for df in pd.read_sql_query(query, con, params=(split,), chunksize=50000):
        df[raw] = df[raw].astype(np.float32)
        interaction_fn(df)
        end = pos + len(df)
        if end > n:
            raise RuntimeError(f'Unexpected {split} count > {n}')
        X[pos:end] = df[cols].to_numpy(dtype=np.float32)
        y[pos:end] = df.rating
        rd[pos:end] = df.rating_deviation
        pos = end
    if pos != n or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise RuntimeError(f'Invalid {split} data or row count: {pos}, expected {n}')
    return X,y,rd


def fit_model(X,y,w,Xv,yv,params):
    model = lgb.LGBMRegressor(**params)
    model.fit(X,y,sample_weight=w,eval_set=[(Xv,yv)],
              callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(500)])
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--groups',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    ap.add_argument('--threads',type=int,default=-1)
    ap.add_argument('--out-dir',type=Path,default=ROOT/'models_v4_weighted_experiment')
    ap.add_argument('--report',type=Path,default=ROOT/'reports/weighted_difficulty_experiment.json')
    args = ap.parse_args()
    if args.report.exists() or args.out_dir.exists():
        ap.error('Output already exists. Use new --out-dir AND --report paths; no overwrite.')
    sys.path.insert(0,str(ROOT))
    v4 = importlib.import_module('src.03_train_v4_gbdt')
    m = ROOT/'models_v4'
    info = json.loads((m/'feature_cols.json').read_text(encoding='utf-8'))
    cols = info['feature_cols']
    pairs = [('sf','structural_features','struct_cols'),('m1','maia2_features','maia_p1_cols'),
             ('m3','maia2_ply3_features','maia_p3_cols'),('m4','maia2_v4_features','maia_v4_cols')]
    raw = [c for _,_,key in pairs for c in info[key]]
    if len(raw)!=94 or len(cols)!=107 or len(set(cols))!=107 or cols!=raw+v4.ENGINEERED_COLS_V4:
        raise RuntimeError('Unexpected v4 feature schema/order')
    select=', '.join(f'{alias}."{c}"' for alias,_,key in pairs for c in info[key])
    query=f'''SELECT r.rating,r.rating_deviation,{select} FROM raw_puzzles r
        JOIN structural_features sf ON r.puzzle_id=sf.puzzle_id
        JOIN maia2_features m1 ON r.puzzle_id=m1.puzzle_id
        JOIN maia2_ply3_features m3 ON r.puzzle_id=m3.puzzle_id
        JOIN maia2_v4_features m4 ON r.puzzle_id=m4.puzzle_id
        WHERE r.split=? ORDER BY sf.puzzle_id'''
    db = ROOT/'data/puzzles.db'
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        con.execute('PRAGMA query_only=ON')
        print('Loading train (3,858,440)...',flush=True)
        X,y,rd=load_split(con,query,raw,cols,v4.add_v4_interactions,'train',3858440)
        print('Loading validation (482,400)...',flush=True)
        Xv,yv,_=load_split(con,query,raw,cols,v4.add_v4_interactions,'val',482400)
    params=dict(n_estimators=9500,learning_rate=.042,num_leaves=319,min_child_samples=45,
                subsample=.8,subsample_freq=1,colsample_bytree=.70,reg_alpha=1.,reg_lambda=5.,
                n_jobs=args.threads,random_state=42,verbose=-1)
    print('Reproducing original LightGBM validation baseline...',flush=True)
    base=joblib.load(m/'lgb_v4.joblib')
    if base.n_features_in_!=len(cols): raise RuntimeError('Baseline feature count mismatch')
    pb=base.predict(Xv).astype(np.float32)
    baseline=evaluate(yv,pb)
    # Original validation RMSE reproduced in corrected ablation F. Stop if mismatched.
    if abs(baseline['overall']['rmse']-232.49684137639375)>.05:
        raise RuntimeError(f'Original validation RMSE mismatch: {baseline["overall"]["rmse"]}; expected about 232.497')
    del base,pb
    gc.collect()
    args.out_dir.mkdir(parents=True,exist_ok=False)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    (args.out_dir/'feature_cols.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    report={'scope':'Full original train/validation only; existing validation reused for early stopping and development. No independent test result; raw FEN overlap remains. Single LightGBM, not the residual ensemble. Weights use training labels only; no true rating needed at inference.',
            'params':params,'bands':BANDS,'train_counts':np.bincount(band(y),minlength=5).tolist(),
            'val_counts':np.bincount(band(yv),minlength=5).tolist(),
            'baseline_rd_only':baseline,'experiments':{}}
    def save():
        tmp=args.report.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        os.replace(tmp,args.report)
    save()
    for name in dict.fromkeys(args.groups):
        t=time.time(); factors=CONFIGS[name]; w=weights(y,rd,factors)
        print(f'Training {name}: {factors}',flush=True)
        model=fit_model(X,y,w,Xv,yv,params)
        pred=model.predict(Xv).astype(np.float32)
        result=evaluate(yv,pred)
        result.update(factors=factors,best_iteration=int(model.best_iteration_),seconds=time.time()-t,
                      mean_training_weight_by_band={b:float(w[band(y)==i].mean()) for i,b in enumerate(BANDS)})
        joblib.dump(model,args.out_dir/f'lgb_{name}.joblib')
        report['experiments'][name]=result
        save()
        print(name, 'overall:',result['overall'], '2300+:',result['actual_bands']['2300+'],flush=True)
        del model,w,pred
        gc.collect()
    print('Saved:',args.report,flush=True)

if __name__=='__main__':
    main()
