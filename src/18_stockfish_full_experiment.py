"""Full v4 Stockfish extension, original train/val only. Keep in src/ beside 17_stockfish_pilot.py.
Read-only source DB and prior caches; separate resumable cache and output directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from tqdm import tqdm

pilot = importlib.import_module('17_stockfish_pilot')
ROOT = Path(__file__).resolve().parent.parent
STRUCT = ROOT / 'models_v4_structural_experiment'
BASE = ROOT / 'models_v4'
SIZES = {'train': 3858440, 'val': 482400}
COLS = pilot.SF_COLS
PARAMS = dict(n_estimators=9500, learning_rate=.042, num_leaves=319,
              min_child_samples=45, subsample=.8, subsample_freq=1,
              colsample_bytree=.7, reg_alpha=1., reg_lambda=5.,
              n_jobs=-1, random_state=42, verbose=-1)


def readonly(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    con = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    con.execute('PRAGMA query_only=ON')
    return con


def init_cache(path):
    con = sqlite3.connect(str(path), uri=True, timeout=60)
    con.execute('CREATE TABLE IF NOT EXISTS features(config TEXT,input_hash TEXT,vector BLOB NOT NULL,PRIMARY KEY(config,input_hash))')
    con.commit()
    return con


def cache_count(con, config):
    return con.execute('SELECT count(*) FROM features WHERE config=?', (config,)).fetchone()[0]


def import_cache(con, source, config, destination_key):
    if not source.is_file():
        print('Cache not found, skipping:', source, flush=True)
        return {'source':str(source), 'available':False, 'imported':0}
    # Read-only URI: prior databases are never modified.
    con.execute('ATTACH DATABASE ? AS previous_cache', (source.resolve().as_uri()+'?mode=ro',))
    try:
        count = con.execute('SELECT count(*) FROM previous_cache.features WHERE config=?', (config,)).fetchone()[0]
        before = con.total_changes
        con.execute('INSERT OR IGNORE INTO main.features SELECT ?,input_hash,vector FROM previous_cache.features WHERE config=?', (destination_key,config))
        added = con.total_changes-before
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.execute('DETACH DATABASE previous_cache')
    print(f'Cache {source.name}: {count:,} compatible, {added:,} new', flush=True)
    return {'source':str(source), 'available':True, 'compatible':count, 'imported':added}


def read_vectors(con, config, keys):
    result = {}
    for start in range(0,len(keys),400):
        chunk=keys[start:start+400]
        q='SELECT input_hash,vector FROM features WHERE config=? AND input_hash IN ('+','.join('?' for _ in chunk)+')'
        for key, blob in con.execute(q, (config,*chunk)):
            v=np.frombuffer(blob,dtype='<f4')
            if v.shape!=(len(COLS),) or not np.isfinite(v).all():
                raise RuntimeError('Corrupt Stockfish cache vector: '+key)
            result[key]=v
    return result


def check_ids(rows, ids, start):
    values=[r[0] for r in rows]
    if any(not isinstance(s,str) or not s.isascii() or not 0<len(s)<=16 for s in values):
        raise RuntimeError('Unexpected puzzle ID format')
    if not np.array_equal(np.asarray(values,dtype='S16'),ids[start:start+len(rows)]):
        raise RuntimeError(f'Puzzle ID order mismatch at {start}')


def extract_split(db, cache, config, split, ids, path, pool):
    cur=db.execute('SELECT puzzle_id,fen,moves FROM raw_puzzles WHERE split=? ORDER BY puzzle_id',(split,))
    pos=hits=generated=0
    with tqdm(total=len(ids),desc=f'{split}: Stockfish',unit='puzzle') as bar:
        while True:
            rows=cur.fetchmany(256)
            if not rows: break
            check_ids(rows,ids,pos)
            keys=[pilot.cache_key(r) for r in rows]
            existing=read_vectors(cache,config,keys)
            missing=[(k,r) for k,r in zip(keys,rows) if k not in existing]
            # Same extractor as the two pilots, unchanged engine configuration.
            # Commit each completed chunk, even if an error interrupts a later chunk.
            for (k,_),v in zip(missing,pool.map(lambda item:pilot.extract(item[1],path,6000),missing)):
                cache.execute('INSERT OR IGNORE INTO features VALUES (?,?,?)',(config,k,v.astype('<f4').tobytes()))
            cache.commit()
            hits+=len(existing); generated+=len(missing); pos+=len(rows)
            bar.update(len(rows)); bar.set_postfix(cached=hits,new=generated,refresh=False)
    if pos!=len(ids): raise RuntimeError(f'{split}: unexpected raw row count {pos}')
    return {'n':pos,'cache_hits':hits,'new_analyses':generated}


def load_split(db,cache,config,split,ids,extras,info,interaction,out):
    pairs=[('sf','structural_features','struct_cols'),('m1','maia2_features','maia_p1_cols'),('m3','maia2_ply3_features','maia_p3_cols'),('m4','maia2_v4_features','maia_v4_cols')]
    select=', '.join(f'{a}."{c}"' for a,_,key in pairs for c in info[key])
    joins=' '.join(f'JOIN {table} {a} ON r.puzzle_id={a}.puzzle_id' for a,table,_ in pairs)
    query=f'SELECT r.puzzle_id,r.fen,r.moves,r.rating,r.rating_deviation,{select} FROM raw_puzzles r {joins} WHERE r.split=? ORDER BY r.puzzle_id'
    n=len(ids)
    X=np.lib.format.open_memmap(out/f'{split}_X.npy',mode='w+',dtype=np.float32,shape=(n,166))
    y=np.empty(n,np.float32); rd=np.empty(n,np.float32); pos=0
    with tqdm(total=n,desc=f'{split}: matrix',unit='puzzle') as bar:
        for df in pd.read_sql_query(query,db,params=(split,),chunksize=20000):
            rows=list(df[['puzzle_id','fen','moves']].itertuples(index=False,name=None))
            end=pos+len(rows)
            if end>n: raise RuntimeError('Too many rows')
            check_ids(rows,ids,pos)
            keys=[pilot.cache_key(r) for r in rows]
            vectors=read_vectors(cache,config,keys)
            if len(vectors)!=len(keys): raise RuntimeError('Missing Stockfish features; rerun extraction')
            interaction(df)
            a=df[info['feature_cols']].to_numpy(dtype=np.float32)
            b=extras[pos:end]
            c=np.stack([vectors[k] for k in keys])
            if not np.isfinite(a).all() or not np.isfinite(b).all(): raise RuntimeError('Nonfinite base/structural features')
            X[pos:end,:107]=a; X[pos:end,107:139]=b; X[pos:end,139:]=c
            y[pos:end]=df.rating; rd[pos:end]=df.rating_deviation
            pos=end; bar.update(len(rows))
    if pos!=n or not np.isfinite(y).all() or not np.isfinite(rd).all() or np.any(rd<=0):
        raise RuntimeError('Invalid split')
    X.flush()
    np.save(out/f'{split}_y.npy',y,allow_pickle=False)
    np.save(out/f'{split}_rd.npy',rd,allow_pickle=False)
    np.save(out/f'{split}_puzzle_ids.npy',ids,allow_pickle=False)
    return X,y,rd


def write_json(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--threads',type=int,default=-1)
    ap.add_argument('--extract-only',action='store_true')
    ap.add_argument('--allow-empty-cache',action='store_true',help='Explicitly allow starting without any compatible pilot cache')
    args=ap.parse_args()
    if args.workers<1 or args.threads==0 or args.threads<-1: ap.error('Invalid worker or thread count')
    path=args.engine.resolve()
    if not path.is_file(): ap.error(f'Engine not found: {path}')
    out=ROOT/'models_v4_stockfish_full'; report=ROOT/'reports/stockfish_full_experiment.json'
    if report.exists(): ap.error('Final report exists; refusing to overwrite completed experiment')
    info=json.loads((BASE/'feature_cols.json').read_text(encoding='utf-8'))
    struct=json.loads((STRUCT/'feature_cols.json').read_text(encoding='utf-8'))
    cols=struct['feature_cols']+COLS
    if len(info['feature_cols'])!=107 or len(struct['extra_cols'])!=32 or struct['feature_cols']!=info['feature_cols']+struct['extra_cols'] or len(cols)!=166 or len(set(cols))!=166:
        raise RuntimeError('Feature schema mismatch')
    ids={}; extras={}
    for split,n in SIZES.items():
        ids[split]=np.load(STRUCT/f'{split}_puzzle_ids.npy',mmap_mode='r',allow_pickle=False)
        extras[split]=np.load(STRUCT/f'{split}_extra_features.npy',mmap_mode='r',allow_pickle=False)
        if ids[split].shape!=(n,) or ids[split].dtype.kind!='S' or extras[split].shape!=(n,32): raise RuntimeError('Structural artifacts mismatch: '+split)
        if np.any(ids[split][1:]<=ids[split][:-1]): raise RuntimeError('Unordered or duplicate IDs: '+split)
    if np.intersect1d(ids['train'],ids['val']).size: raise RuntimeError('Split ID overlap')
    out.mkdir(exist_ok=True)
    if shutil.disk_usage(out).free < 6*1024**3: raise RuntimeError('At least 6 GiB free disk space required; 10 GiB recommended')
    engine=pilot.start_engine(path)
    try: ident=dict(engine.id)
    finally: engine.quit()
    config_obj=dict(schema='sf_pilot_1',binary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),engine=ident,nodes=6000,cols=COLS,threads=1,hash_mb=32)
    source_config=json.dumps(config_obj,sort_keys=True)
    # Hash the long config only in the NEW cache, saving duplicated SQLite storage.
    config=hashlib.sha256(source_config.encode()).hexdigest()
    # Refuse accidental engine/version changes during a resumed full run.
    manifest=out/'engine_config.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))!=config_obj:
        raise RuntimeError('Engine configuration differs from previous full run')
    sys.path.insert(0,str(ROOT))
    v4=importlib.import_module('src.03_train_v4_gbdt')
    db=readonly(ROOT/'data/puzzles.db'); cache=init_cache(out/'stockfish_cache.sqlite3')
    try:
        imports=[import_cache(cache,ROOT/folder/'stockfish_cache.sqlite3',source_config,config) for folder in ('models_v4_stockfish_extended','models_v4_stockfish_pilot')]
        before=cache_count(cache,config)
        print(f'Compatible cached analyses: {before:,}',flush=True)
        if not before and not args.allow_empty_cache: raise RuntimeError('No compatible cache found. Verify engine binary and pilot directories; use --allow-empty-cache only if intentional.')
        write_json(manifest,config_obj)
        t=time.perf_counter(); stats={}
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for split in ('val','train'):
                    stats[split]=extract_split(db,cache,config,split,ids[split],path,pool)
        finally:
            for e in pilot.ENGINES:
                try: e.quit()
                except Exception: e.close()
            pilot.ENGINES.clear()
        extraction_seconds=time.perf_counter()-t
        write_json(out/'extraction_status.json',dict(stats=stats,seconds_this_run=extraction_seconds,cache_count=cache_count(cache,config),imports=imports))
        if args.extract_only:
            print('Extraction completed. Rerun without --extract-only to train; cache will be reused.',flush=True)
            return
        t=time.perf_counter()
        Xv,yv,_=load_split(db,cache,config,'val',ids['val'],extras['val'],info,v4.add_v4_interactions,out)
        # Validate the reconstructed 139-column matrix against the saved full baseline.
        baseline=joblib.load(STRUCT/'lgb_structural_extension.joblib')
        pb=np.concatenate([baseline.predict(np.ascontiguousarray(Xv[i:i+20000,:139])) for i in range(0,len(yv),20000)]).astype(np.float32)
        with np.load(STRUCT/'validation_predictions.npz',allow_pickle=False) as z:
            if not np.array_equal(z['puzzle_ids'],ids['val']) or not np.array_equal(z['y_val'],yv) or not np.allclose(z['extension'],pb,rtol=0,atol=.05): raise RuntimeError('139-column validation alignment failed')
        bm=pilot.metrics(yv,pb)
        if abs(bm['rmse']-228.93839826442445)>.05: raise RuntimeError('Unexpected structural baseline RMSE')
        del baseline
        print('139-column baseline verified:',bm['rmse'],flush=True)
        X,y,rd=load_split(db,cache,config,'train',ids['train'],extras['train'],info,v4.add_v4_interactions,out)
        matrix_seconds=time.perf_counter()-t
        write_json(out/'feature_cols.json',dict(feature_cols=cols,base_cols=struct['feature_cols'],stockfish_cols=COLS))
    finally:
        db.close(); cache.close()
    params={**PARAMS,'n_jobs':args.threads}; w=pilot.rd_weights(rd)
    t=time.perf_counter(); model=lgb.LGBMRegressor(**params)
    print('Training full 166-column LightGBM...',flush=True)
    model.fit(X,y,sample_weight=w,eval_set=[(Xv,yv)],callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(500)])
    pred=model.predict(Xv).astype(np.float32)
    if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite predictions')
    result=pilot.metrics(yv,pred); training_seconds=time.perf_counter()-t
    joblib.dump(model,out/'lgb_stockfish_full.joblib')
    np.savez_compressed(out/'validation_predictions.npz',puzzle_ids=ids['val'],y_val=yv,baseline=pb,extension=pred)
    gain=model.booster_.feature_importance(importance_type='gain'); total=float(gain.sum())
    report.parent.mkdir(exist_ok=True)
    write_json(report,dict(scope='Full original train/validation only, same RD weights and LightGBM parameters as 139-column experiment; reused validation, no independent test; raw FEN overlap remains. Original NPZ lacked IDs; structural experiment IDs reused.',engine=ident,config=config_obj,params=params,train_n=len(y),val_n=len(yv),feature_count=len(cols),cache_imports=imports,extraction=stats,extraction_seconds_this_run=extraction_seconds,matrix_seconds=matrix_seconds,training_seconds=training_seconds,best_iteration=int(model.best_iteration_),structural_139=bm,stockfish_166=result,delta_rmse=result['rmse']-bm['rmse'],stockfish_gain_pct=float(100*gain[139:].sum()/total) if total else 0.,limitations=['Finite node budget; capped rank 4 means absent from top three. Engine scores are not measured human difficulty.','Known solution required; only Ply1 and Ply3.','Validation used for development; not integrated into production.','Extraction time excludes analyses already cached. Matrices are kept separately for further experiments.']))
    print('139:',json.dumps(bm,indent=2),flush=True)
    print('166:',json.dumps(result,indent=2),flush=True)
    print('Saved:',report,flush=True)

if __name__=='__main__':
    main()
