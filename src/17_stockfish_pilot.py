"""Matched Stockfish pilot, original train/val only. Run in src/ from project root.
Uses existing 139-column experiment artifacts; production files and DB are read-only.
"""
import argparse
import hashlib
import importlib
import json
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
STRUCT = ROOT / 'models_v4_structural_experiment'
BASE = ROOT / 'models_v4'
NAMES = ['best_score', 'has_second', 'best_second_gap', 'top3_near100',
         'solution_rank_capped4', 'solution_in_top3', 'solution_gap_if_top3',
         'best_mate_flag', 'best_mate_distance_signed', 'shallow_best_agrees',
         'shallow_solution_best', 'score_change', 'search_depth']
SF_COLS = ['sf_has_ply3'] + [f'sf_p{p}_{n}' for p in (1, 3) for n in NAMES]
LOCAL = threading.local()
ENGINES = []
LOCK = threading.Lock()


def score(info, color):
    s = info['score'].pov(color)
    return float(s.score(mate_score=10000))


def analyse_position(engine, board, solution, nodes):
    import chess.engine
    # New game token each analysis: reset engine search state; same one-thread budget.
    shallow = engine.analyse(board, chess.engine.Limit(nodes=max(100, nodes//6)),
                             game=object(), info=chess.engine.INFO_ALL)
    lines = engine.analyse(board, chess.engine.Limit(nodes=nodes),
                           multipv=min(3, board.legal_moves.count()), game=object(),
                           info=chess.engine.INFO_ALL)
    if not lines or any(not x.get('pv') or 'score' not in x for x in lines) or not shallow.get('pv'):
        raise RuntimeError('Incomplete engine output')
    # MultiPV order is the engine's reported order; scores approximate at finite budget.
    lines = sorted(lines, key=lambda x: x.get('multipv', 1))
    moves = [x['pv'][0] for x in lines]
    scores = [score(x, board.turn) for x in lines]
    found = solution in moves
    rank = moves.index(solution)+1 if found else 4
    best = scores[0]
    mate = lines[0]['score'].pov(board.turn).mate()
    return [best, int(len(lines)>1), best-scores[1] if len(lines)>1 else 0,
            sum(abs(best-s)<=100 for s in scores), rank, int(found),
            best-scores[rank-1] if found else 0, int(mate is not None),
            mate if mate is not None else 0, int(shallow['pv'][0]==moves[0]),
            int(shallow['pv'][0]==solution), best-score(shallow,board.turn),
            int(lines[0].get('depth',0))]


def start_engine(path):
    import chess.engine
    e = chess.engine.SimpleEngine.popen_uci(str(path), timeout=60)
    try:
        e.configure({'Threads':1, 'Hash':32})
    except BaseException:
        e.quit()
        raise
    return e


def extract(row, path, nodes):
    import chess
    pid, fen, moves = row
    try:
        if not hasattr(LOCAL,'engine'):
            LOCAL.engine = start_engine(path)
            with LOCK: ENGINES.append(LOCAL.engine)
        b = chess.Board(fen)
        tokens = moves.split()
        if len(tokens)<2 or not b.is_valid(): raise ValueError('Invalid input')
        b.push(b.parse_uci(tokens[0]))
        move1 = b.parse_uci(tokens[1])
        if not move1: raise ValueError('Null solution move')
        p1 = analyse_position(LOCAL.engine,b,move1,nodes)
        has3 = len(tokens)>=4
        if has3:
            b.push(move1)
            b.push(b.parse_uci(tokens[2]))
            move3=b.parse_uci(tokens[3])
            if not move3: raise ValueError('Null solution move')
            p3=analyse_position(LOCAL.engine,b,move3,nodes)
        else: p3=[0]*len(NAMES)
        result=np.asarray([int(has3)]+p1+p3,dtype=np.float32)
        if result.shape!=(len(SF_COLS),) or not np.isfinite(result).all(): raise ValueError('Invalid features')
        return result
    except Exception as exc:
        raise RuntimeError(f'Stockfish failed for {pid}: {exc}') from exc


def select_indices(n, count, seed):
    if not 0<count<=n: raise ValueError('Invalid sample size')
    return np.sort(np.random.default_rng(seed).choice(n,count,replace=False))


def load_sample(con, split, count, info, structural, interaction):
    ids=np.load(STRUCT/f'{split}_puzzle_ids.npy',mmap_mode='r',allow_pickle=False)
    extras=np.load(STRUCT/f'{split}_extra_features.npy',mmap_mode='r',allow_pickle=False)
    expected={'train':3858440,'val':482400}[split]
    if ids.shape!=(expected,) or extras.shape!=(expected,32): raise ValueError(f'{split} artifact shape mismatch')
    ix=select_indices(len(ids),count,42 if split=='train' else 43)
    selected=[bytes(i).decode('ascii') for i in ids[ix]]
    if len(set(selected))!=count: raise ValueError('Duplicate sample IDs')
    cols=info['feature_cols']; pairs=[('sf','structural_features','struct_cols'),('m1','maia2_features','maia_p1_cols'),('m3','maia2_ply3_features','maia_p3_cols'),('m4','maia2_v4_features','maia_v4_cols')]
    projection=', '.join(f'{a}."{c}"' for a,_,k in pairs for c in info[k])
    joins=' '.join(f'JOIN {table} {a} ON r.puzzle_id={a}.puzzle_id' for a,table,_ in pairs)
    X=np.empty((count,139),np.float32); y=np.empty(count,np.float32); rd=np.empty(count,np.float32); rows=[]
    for start in tqdm(range(0,count,400),desc=f'{split} load'):
        chunk=selected[start:start+400]
        query=f'SELECT r.puzzle_id,r.fen,r.moves,r.rating,r.rating_deviation,{projection} FROM raw_puzzles r {joins} WHERE r.split=? AND r.puzzle_id IN ({",".join("?" for _ in chunk)})'
        df=pd.read_sql_query(query,con,params=[split,*chunk])
        if len(df)!=len(chunk) or set(df.puzzle_id)!=set(chunk): raise ValueError('Missing or duplicate DB IDs')
        df=df.set_index('puzzle_id').loc[chunk].reset_index()
        interaction(df)
        end=start+len(chunk)
        X[start:end,:107]=df[cols].to_numpy(dtype=np.float32)
        X[start:end,107:]=extras[ix[start:end]]
        y[start:end]=df.rating; rd[start:end]=df.rating_deviation
        rows.extend(df[['puzzle_id','fen','moves']].itertuples(index=False,name=None))
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(rd).all() or np.any(rd<=0): raise ValueError('Invalid sample values')
    # Verify known val labels AND stored 139-feature predictions for sampled IDs.
    if split=='val':
        with np.load(STRUCT/'validation_predictions.npz',allow_pickle=False) as z:
            if not np.array_equal(z['puzzle_ids'][ix],ids[ix]) or not np.array_equal(z['y_val'][ix],y): raise ValueError('Validation alignment failed')
            old=joblib.load(STRUCT/'lgb_structural_extension.joblib')
            if not np.allclose(old.predict(X),z['extension'][ix],rtol=0,atol=.05): raise ValueError('139 feature predictions do not match saved validation')
    return X,y,rd,rows


def cache_key(row):
    return hashlib.sha256(json.dumps(row,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()


def extract_all(rows, path, nodes, workers, cache, config):
    result=np.empty((len(rows),len(SF_COLS)),np.float32)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(total=len(rows),desc='Stockfish',unit='puzzle') as bar:
            for start in range(0,len(rows),128):
                chunk=rows[start:start+128]; pending=[]
                for i,row in enumerate(chunk,start):
                    k=cache_key(row)
                    hit=cache.execute('SELECT vector FROM features WHERE config=? AND input_hash=?',(config,k)).fetchone()
                    if hit:
                        v=np.frombuffer(hit[0],dtype='<f4')
                        if v.shape!=(len(SF_COLS),) or not np.isfinite(v).all(): raise ValueError('Invalid cache vector')
                        result[i]=v
                    else: pending.append((i,k,row))
                for (i,k,_),vec in zip(pending,pool.map(lambda item:extract(item[2],path,nodes),pending)):
                    result[i]=vec
                    cache.execute('INSERT OR REPLACE INTO features VALUES (?,?,?)',(config,k,vec.astype('<f4').tobytes()))
                cache.commit(); bar.update(len(chunk))
    finally:
        for e in ENGINES:
            try: e.quit()
            except Exception: e.close()
        ENGINES.clear()
    return result


def rd_weights(rd):
    w=np.clip((np.median(rd)/np.clip(rd,40,120))**2,.35,2.25)
    return (w/w.mean()).astype(np.float32)


def metrics(y,p):
    e=np.asarray(p,dtype=np.float64)-y; a=np.abs(e)
    def group(mask):
        if not mask.any(): return {'n':0}
        return dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e[mask]**2))),mae=float(a[mask].mean()),bias=float(e[mask].mean()),over_500=float(np.mean(a[mask]>500)),within_300=float(np.mean(a[mask]<=300)))
    out=group(np.ones(len(y),bool)); out['r2']=1-float(np.mean(e**2)/np.var(y.astype(float))) if np.var(y)>0 else None
    actual=y>=2300; pred=p>=2300
    out['actual_2300_plus']={**group(actual),'recall':float(np.mean(pred[actual])) if actual.any() else None,'precision':float(np.mean(actual[pred])) if pred.any() else None}
    out['actual_bands']={label:group((y>=lo)&(y<hi)) for label,lo,hi in zip(['<1100','1100-1499','1500-1899','1900-2299','2300+'],[-np.inf,1100,1500,1900,2300],[1100,1500,1900,2300,np.inf])}
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine',type=Path,required=True)
    ap.add_argument('--benchmark',action='store_true',help='100 train puzzles, no training')
    ap.add_argument('--train-size',type=int,default=75000)
    ap.add_argument('--val-size',type=int,default=15000)
    ap.add_argument('--nodes',type=int,default=6000)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--out-dir',type=Path,default=ROOT/'models_v4_stockfish_pilot')
    ap.add_argument('--report',type=Path,default=ROOT/'reports/stockfish_pilot.json')
    args=ap.parse_args()
    if min(args.train_size,args.val_size,args.workers)<1 or args.nodes<600: ap.error('Invalid sizes, nodes or workers')
    path=args.engine.resolve()
    if not path.is_file(): ap.error(f'Engine executable not found: {path}')
    if not args.benchmark and args.report.exists(): ap.error('Report exists; use a different --report and --out-dir for a new experiment.')
    engine=start_engine(path)
    try: ident=dict(engine.id)
    finally: engine.quit()
    print('Engine:',ident,flush=True)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    config=json.dumps(dict(schema='sf_pilot_1',binary_sha256=digest,engine=ident,nodes=args.nodes,cols=SF_COLS,threads=1,hash_mb=32),sort_keys=True)
    info=json.loads((BASE/'feature_cols.json').read_text(encoding='utf-8'))
    structural=json.loads((STRUCT/'feature_cols.json').read_text(encoding='utf-8'))
    if len(info['feature_cols'])!=107 or structural['feature_cols']!=info['feature_cols']+structural['extra_cols'] or len(structural['extra_cols'])!=32 or set(structural['feature_cols'])&set(SF_COLS): raise ValueError('Feature schema mismatch')
    sys.path.insert(0,str(ROOT)); v4=importlib.import_module('src.03_train_v4_gbdt')
    db=ROOT/'data/puzzles.db'
    args.out_dir.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        con.execute('PRAGMA query_only=ON')
        X,y,rd,rows=load_sample(con,'train',100 if args.benchmark else args.train_size,info,structural,v4.add_v4_interactions)
        if not args.benchmark: Xv,yv,rdv,rowsv=load_sample(con,'val',args.val_size,info,structural,v4.add_v4_interactions)
    load_seconds=time.perf_counter()-t
    # Benchmark intentionally uses a separate ephemeral cache, measures fresh extraction.
    cache=sqlite3.connect(':memory:' if args.benchmark else str(args.out_dir/'stockfish_cache.sqlite3'))
    try:
        cache.execute('CREATE TABLE IF NOT EXISTS features(config TEXT,input_hash TEXT,vector BLOB NOT NULL,PRIMARY KEY(config,input_hash))'); cache.commit()
        t=time.perf_counter(); S=extract_all(rows,path,args.nodes,args.workers,cache,config)
        if args.benchmark:
            seconds=time.perf_counter()-t
            print(f'Benchmark: 100 puzzles / {seconds:.2f} seconds. Rough extraction-only projection for {args.train_size+args.val_size:,}: {seconds*(args.train_size+args.val_size)/100/3600:.2f} hours (not a guarantee).',flush=True)
            return
        Sv=extract_all(rowsv,path,args.nodes,args.workers,cache,config)
        extraction_seconds=time.perf_counter()-t
    finally: cache.close()
    if set(r[0] for r in rows)&set(r[0] for r in rowsv): raise ValueError('Sample ID overlap')
    params=dict(n_estimators=3000,learning_rate=.042,num_leaves=63,min_child_samples=45,subsample=.8,subsample_freq=1,colsample_bytree=.7,reg_alpha=1.,reg_lambda=5.,n_jobs=-1,random_state=42,verbose=-1)
    w=rd_weights(rd); results={}; predictions={}
    for name,A,B in [('structural_139',X,Xv),('stockfish_166',np.column_stack([X,S]),np.column_stack([Xv,Sv]))]:
        print('Training',name,flush=True); t=time.perf_counter()
        model=lgb.LGBMRegressor(**params)
        model.fit(A,y,sample_weight=w,eval_set=[(B,yv)],callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(250)])
        p=model.predict(B); predictions[name]=p
        results[name]={**metrics(yv,p),'best_iteration':int(model.best_iteration_),'seconds':time.perf_counter()-t}
        joblib.dump(model,args.out_dir/f'{name}.joblib')
    args.report.parent.mkdir(parents=True,exist_ok=True)
    report=dict(scope='Matched random original train/validation subsets; reused validation for early stopping and development. No test access. No new independent evaluation. Raw FEN overlap remains possible. Pilot results not directly comparable to full-data RMSE.',engine=ident,config=json.loads(config),params=params,train_n=len(y),val_n=len(yv),load_seconds=load_seconds,extraction_seconds=extraction_seconds,results=results,delta_rmse=results['stockfish_166']['rmse']-results['structural_139']['rmse'],limitations=['Finite node budgets, top-three alternatives only; rank 4 means absent from top three, not exact rank. Scores are solver-perspective engine estimates, mate scores mapped using 10000; not human difficulty.', 'Only Ply1 and Ply3, known solution required. Existing NPZ lacked original IDs; structural experiment IDs reused.', 'Cache keyed by engine binary, parameters and FEN/moves/ID; resumed extraction time may exclude earlier work.'])
    np.savez_compressed(args.out_dir/'pilot_features.npz',train_ids=np.array([r[0] for r in rows]),val_ids=np.array([r[0] for r in rowsv]),train_sf=S,val_sf=Sv,y_val=yv,**predictions)
    (args.out_dir/'feature_cols.json').write_text(json.dumps({'base_cols':structural['feature_cols'],'stockfish_cols':SF_COLS,'feature_cols':structural['feature_cols']+SF_COLS},indent=2),encoding='utf-8')
    with args.report.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(results,indent=2),flush=True); print('Saved',args.report,flush=True)

if __name__=='__main__': main()
