"""Controlled feature ablation. Run from project root. Writes only new reports."""
import argparse, gc, importlib, json, os, sqlite3, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--groups', nargs='+', choices=list('ABCDEFG'), default=list('ABCDEFG'))
    p.add_argument('--threads',type=int,default=-1)
    args=p.parse_args()
    v3=importlib.import_module('src.03_train_v3_1_gbdt')
    v4=importlib.import_module('src.03_train_v4_gbdt')
    m3=json.loads((ROOT/'models_v3_1/feature_cols.json').read_text(encoding='utf-8'))
    m4=json.loads((ROOT/'models_v4/feature_cols.json').read_text(encoding='utf-8'))
    base=m3['feature_cols']; full=m4['feature_cols']; raw4=m4['maia_v4_cols']
    assert len(base)==len(set(base))==84 and len(full)==len(set(full))==107
    assert set(base)<=set(full)
    assert m3['engineered_cols']==v3.ENGINEERED_COLS
    assert m4['engineered_cols']==v4.ENGINEERED_COLS_V4
    raw_groups={'B':[c for c in raw4 if 'blitz' in c], 'D':[c for c in raw4 if c.startswith('opp_p2_')], 'E':[c for c in raw4 if c=='has_ply5' or '_p5_' in c]}
    raw_groups['C']=[c for c in raw4 if c not in sum(raw_groups.values(),[])]
    assert [len(raw_groups[k]) for k in 'BCDE']==[5,5,3,4]
    configs={'A':base, **{k:base+raw_groups[k] for k in 'BCDE'}, 'F':full, 'G':base}
    # G is a same-feature comparison with v3.1's actual LightGBM settings.
    common=dict(subsample=.8,subsample_freq=1,reg_alpha=1.,reg_lambda=5.,n_jobs=args.threads,random_state=42,verbose=-1)
    params4=dict(common,n_estimators=9500,learning_rate=.042,num_leaves=319,min_child_samples=45,colsample_bytree=.70)
    params3=dict(common,n_estimators=8000,learning_rate=.038,num_leaves=280,min_child_samples=50,colsample_bytree=.72)
    db=ROOT/'data/puzzles.db'
    conn=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    pairs=[('sf','structural_features','struct_cols'),('m1','maia2_features','maia_p1_cols'),('m3','maia2_ply3_features','maia_p3_cols'),('m4','maia2_v4_features','maia_v4_cols')]
    raw=[c for _,_,key in pairs for c in m4[key]]
    assert len(raw)==len(set(raw))==94
    sel=', '.join(f'{a}."{c}"' for a,_,key in pairs for c in m4[key])
    query=f'''SELECT r.rating,r.rating_deviation,{sel} FROM raw_puzzles r
    JOIN structural_features sf ON r.puzzle_id=sf.puzzle_id
    JOIN maia2_features m1 ON r.puzzle_id=m1.puzzle_id
    JOIN maia2_ply3_features m3 ON r.puzzle_id=m3.puzzle_id
    JOIN maia2_v4_features m4 ON r.puzzle_id=m4.puzzle_id
    WHERE r.split=? ORDER BY r.puzzle_id'''
    data={}
    for split,n in [('train',3858440),('val',482400),('test',482428)]:
        print('Loading',split,flush=True)
        X=np.empty((n,107),np.float32); y=np.empty(n,np.float32); rd=np.empty(n,np.float32); pos=0
        for df in pd.read_sql_query(query,conn,params=(split,),chunksize=50000):
            df[raw]=df[raw].astype(np.float32)
            v4.add_v4_interactions(df)
            end=pos+len(df)
            X[pos:end]=df[full].to_numpy(dtype=np.float32)
            y[pos:end]=df.rating; rd[pos:end]=df.rating_deviation; pos=end
        assert pos==n,(split,pos,n)
        if not np.isfinite(X).all(): raise ValueError('Nonfinite features')
        data[split]=(X,y,rd)
    conn.close()
    Xtr,ytr,rd=data['train']; Xva,yva,_=data['val']; Xte,yte,_=data['test']
    w=np.clip((np.median(rd)/np.clip(rd,40,120))**2,.35,2.25); w=(w/w.mean()).astype(np.float32)
    out=ROOT/'reports/tables'; out.mkdir(parents=True,exist_ok=True)
    path=out/'v4_controlled_ablation_corrected.json'
    if path.exists(): raise FileExistsError(f'Back up or rename existing report first: {path}')
    results=[]
    def save():
        tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps({'scope':'Original split; raw FEN overlap remains; single LightGBM only; validation early stopping','params_v4':params4,'params_v31':params3,'results':results},indent=2),encoding='utf-8'); os.replace(tmp,path)
    for key in dict.fromkeys(args.groups):
        cols=configs[key]; idx=[full.index(c) for c in cols]; t=time.time()
        print(f'{key}: {len(cols)} features',flush=True)
        model=lgb.LGBMRegressor(**(params3 if key=='G' else params4))
        tr=np.ascontiguousarray(Xtr[:,idx]); va=np.ascontiguousarray(Xva[:,idx]); te=np.ascontiguousarray(Xte[:,idx])
        model.fit(tr,ytr,sample_weight=w,eval_set=[(va,yva)],callbacks=[lgb.early_stopping(120 if key=='G' else 150,verbose=False),lgb.log_evaluation(500)])
        def metrics(y,p):
            p=p.astype(np.float32)
            return dict(rmse=float(np.sqrt(mean_squared_error(y,p))),mae=float(mean_absolute_error(y,p)),r2=float(r2_score(y,p)))
        row=dict(group=key,features=cols,k=len(cols),best_iteration=int(model.best_iteration_),val=metrics(yva,model.predict(va)),test=metrics(yte,model.predict(te)),seconds=time.time()-t)
        results.append(row); save(); print(key,row['test'],flush=True)
        del tr,va,te,model; gc.collect()
if __name__=='__main__': main()
