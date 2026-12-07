"""Full original train/val 151-feature cache and matched LightGBM experiment.
Place in src/ alongside 19_maia_late_ply_pilot.py. Run from project root.
Default prepares a resumable disk cache; --train fits from completed cache.
No Stockfish calls, no test split, no changes to production DB/models.
"""
import argparse
import hashlib
import importlib
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'models_v4'
STRUCT = ROOT / 'models_v4_structural_experiment'
OUT = ROOT / 'models_v4_maia_late_full'
REPORT = ROOT / 'reports/maia_late_full.json'
DB = ROOT / 'data/puzzles.db'
SIZES = {'val': 482400, 'train': 3858440}
PARAMS = dict(n_estimators=9500, learning_rate=.042, num_leaves=319,
              min_child_samples=45, subsample=.8, subsample_freq=1,
              colsample_bytree=.7, reg_alpha=1., reg_lambda=5.,
              random_state=42, verbose=-1)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stamp(path):
    s = path.stat()
    return {'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def source_stamp():
    paths = [DB, BASE/'feature_cols.json', STRUCT/'feature_cols.json',
             STRUCT/'validation_predictions.npz', STRUCT/'lgb_structural_extension.joblib']
    for split in SIZES:
        paths += [STRUCT/f'{split}_puzzle_ids.npy', STRUCT/f'{split}_extra_features.npy']
    if Path(str(DB)+'-wal').exists() and Path(str(DB)+'-wal').stat().st_size:
        raise RuntimeError('Nonempty DB WAL: close DB writers and checkpoint normally before starting. Do not delete WAL.')
    return {str(p.relative_to(ROOT)):stamp(p) for p in paths}


def schema(late, v4):
    info = read_json(BASE/'feature_cols.json')
    struct = read_json(STRUCT/'feature_cols.json')
    pairs = [('sf','structural_features','struct_cols'), ('m1','maia2_features','maia_p1_cols'),
             ('m3','maia2_ply3_features','maia_p3_cols'), ('m4','maia2_v4_features','maia_v4_cols')]
    raw = [c for _,_,key in pairs for c in info[key]]
    base = info['feature_cols']
    cols = struct['feature_cols'] + late.COLS
    if len(raw)!=94 or base!=raw+v4.ENGINEERED_COLS_V4 or len(base)!=107 or len(struct['extra_cols'])!=32 or struct['feature_cols']!=base+struct['extra_cols'] or len(cols)!=151 or len(set(cols))!=151:
        raise RuntimeError('Feature schema mismatch')
    proj = ', '.join(f'{alias}."{col}"' for alias,_,key in pairs for col in info[key])
    # CROSS JOIN keeps raw_puzzles as outer loop. Primary-key lookups in each feature table.
    joins = ' '.join(f'CROSS JOIN {table} {alias} ON {alias}.puzzle_id=r.puzzle_id' for alias,table,_ in pairs)
    query = f'SELECT r.puzzle_id,r.fen,r.moves,r.rating,r.rating_deviation,{proj} FROM raw_puzzles r INDEXED BY sqlite_autoindex_raw_puzzles_1 {joins} WHERE r.split=? AND r.puzzle_id>? ORDER BY r.puzzle_id'
    return base,cols,query


def arrays(out, split, n, fresh):
    result=[]
    for name,shape in [('X',(n,151)),('y',(n,)),('rd',(n,))]:
        p=out/f'{split}_{name}.npy'
        if fresh:
            a=np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=shape)
        else:
            a=np.load(p,mmap_mode='r+',allow_pickle=False)
        if a.shape!=shape or a.dtype!=np.float32:
            raise RuntimeError('Invalid array: '+str(p))
        result.append(a)
    return result


def build_split(con, split, ids, extras, base, query, interaction, extract, out, chunk):
    n=len(ids)
    progress=out/f'{split}_progress.json'
    state=read_json(progress) if progress.exists() else {'completed':0,'active':[0,0],'seconds':0.0}
    pos=int(state['completed'])
    if not 0<=pos<=n: raise RuntimeError('Invalid checkpoint')
    if pos==n:
        for a in arrays(out,split,n,False): del a
        return state
    X,y,rd=arrays(out,split,n,not progress.exists())
    active=list(state['active']); elapsed=float(state['seconds']); t=time.perf_counter()
    last=bytes(ids[pos-1]).decode('ascii') if pos else ''
    print(f'{split}: starting at {pos:,}/{n:,}',flush=True)
    with tqdm(total=n,initial=pos,desc=f'{split} cache',unit='puzzle') as bar:
        for df in pd.read_sql_query(query,con,params=(split,last),chunksize=chunk):
            end=pos+len(df)
            row_ids=df.puzzle_id.tolist()
            if end>n or any(not isinstance(s,str) or not s.isascii() or not 0<len(s)<=16 for s in row_ids) or not np.array_equal(np.asarray(row_ids,dtype='S16'),ids[pos:end]):
                raise RuntimeError(f'{split}: ID mismatch at {pos}')
            rows=list(df[['puzzle_id','fen','moves']].itertuples(index=False,name=None))
            interaction(df)
            b=df[base].to_numpy(dtype=np.float32)
            e=extras[pos:end]
            lengths=np.asarray([len(r[2].split())-1 for r in rows])
            if not np.array_equal(b[:,base.index('solution_ply')],lengths): raise RuntimeError('Solution length mismatch')
            a=extract(rows)
            yy=df.rating.to_numpy(dtype=np.float32); rr=df.rating_deviation.to_numpy(dtype=np.float32)
            if a.shape!=(len(df),12) or not all(np.isfinite(v).all() for v in (a,b,e,yy,rr)) or np.any(rr<=0): raise RuntimeError('Invalid feature batch')
            if not np.array_equal(a[:,0]>0,lengths>=7) or not np.array_equal(a[:,6]>0,lengths>=9): raise RuntimeError('Late-ply flag mismatch')
            X[pos:end,:107]=b; X[pos:end,107:139]=e; X[pos:end,139:]=a
            y[pos:end]=yy; rd[pos:end]=rr
            # Flush before advancing the checkpoint; a partial batch is overwritten on resume.
            for v in (X,y,rd): v.flush()
            active[0]+=int(a[:,0].sum()); active[1]+=int(a[:,6].sum())
            state={'completed':end,'active':active,'seconds':elapsed+time.perf_counter()-t}
            write_json(progress,state)
            bar.update(len(df)); pos=end
    if pos!=n: raise RuntimeError(f'{split}: incomplete {pos}/{n}')
    return state


def validate_baseline(out, ids, pilot):
    import joblib
    X=np.load(out/'val_X.npy',mmap_mode='r',allow_pickle=False)
    y=np.load(out/'val_y.npy',mmap_mode='r',allow_pickle=False)
    with np.load(STRUCT/'validation_predictions.npz',allow_pickle=False) as z:
        if not np.array_equal(ids,z['puzzle_ids']) or not np.array_equal(y,z['y_val']): raise RuntimeError('Saved validation IDs/labels mismatch')
        expected=z['extension']
    model=joblib.load(STRUCT/'lgb_structural_extension.joblib')
    if model.n_features_in_!=139: raise RuntimeError('Baseline feature count mismatch')
    pred=np.concatenate([model.predict(np.ascontiguousarray(X[i:i+20000,:139])).astype(np.float32) for i in range(0,len(y),20000)])
    if not np.allclose(pred,expected,rtol=0,atol=.05): raise RuntimeError('Saved 139-feature predictions mismatch')
    return pred


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',action='store_true',help='Fit 151-feature model from prepared arrays; no DB load')
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--chunk-size',type=int,default=20000)
    ap.add_argument('--threads',type=int,default=-1)
    args=ap.parse_args()
    if not 1<=args.batch_size<=1024 or args.chunk_size<1000 or args.threads==0 or args.threads<-1: ap.error('Invalid parameters')
    sys.path.insert(0,str(ROOT))
    late=importlib.import_module('src.19_maia_late_ply_pilot')
    pilot=importlib.import_module('src.17_stockfish_pilot')
    v4=importlib.import_module('src.03_train_v4_gbdt')
    base,cols,query=schema(late,v4)
    ids={}; extras={}
    for split,n in SIZES.items():
        ids[split]=np.load(STRUCT/f'{split}_puzzle_ids.npy',mmap_mode='r',allow_pickle=False)
        extras[split]=np.load(STRUCT/f'{split}_extra_features.npy',mmap_mode='r',allow_pickle=False)
        if ids[split].shape!=(n,) or ids[split].dtype.kind!='S' or extras[split].shape!=(n,32) or np.any(ids[split][1:]<=ids[split][:-1]): raise RuntimeError('Structural array mismatch: '+split)
    OUT.mkdir(exist_ok=True)
    manifest=OUT/'manifest.json'
    src=source_stamp()
    code_paths=[Path(__file__),ROOT/'src/19_maia_late_ply_pilot.py',ROOT/'src/02d_maia2_v4_features.py',ROOT/'src/03_train_v4_gbdt.py']
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths}
    if args.train:
        if not manifest.exists() or not (OUT/'cache_complete.json').exists(): ap.error('Prepare the cache first')
        m=read_json(manifest)
        if m['sources']!=src or m['code']!=code or m['feature_cols']!=cols: raise RuntimeError('Cache inputs changed')
        if REPORT.exists(): ap.error('Report already exists; refusing to overwrite')
        for split,n in SIZES.items():
            if read_json(OUT/f'{split}_progress.json')['completed']!=n: raise RuntimeError('Incomplete cache')
        import joblib
        import lightgbm as lgb
        X=np.load(OUT/'train_X.npy',mmap_mode='r',allow_pickle=False); Xv=np.load(OUT/'val_X.npy',mmap_mode='r',allow_pickle=False)
        y=np.load(OUT/'train_y.npy',mmap_mode='r',allow_pickle=False); yv=np.load(OUT/'val_y.npy',mmap_mode='r',allow_pickle=False)
        rd=np.load(OUT/'train_rd.npy',mmap_mode='r',allow_pickle=False)
        for a,shape in [(X,(SIZES['train'],151)),(Xv,(SIZES['val'],151)),(y,(SIZES['train'],)),(yv,(SIZES['val'],)),(rd,(SIZES['train'],))]:
            if a.shape!=shape or a.dtype!=np.float32: raise RuntimeError('Cache array mismatch')
        baseline=validate_baseline(OUT,ids['val'],pilot)
        params={**PARAMS,'n_jobs':args.threads}
        w=pilot.rd_weights(rd)
        print('Training full 151-feature LightGBM (no Stockfish)',flush=True)
        t=time.perf_counter(); model=lgb.LGBMRegressor(**params)
        model.fit(X,y,sample_weight=w,eval_set=[(Xv,yv)],callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(500)])
        pred=model.predict(Xv).astype(np.float32); sec=time.perf_counter()-t
        if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite prediction')
        p7=Xv[:,139]>0; p9=Xv[:,145]>0
        results={k:{**pilot.metrics(yv,p),'late_ply_groups':late.subgroup_metrics(pilot,yv,p,p7,p9)} for k,p in [('structural_139',baseline),('maia_late_151',pred)]}
        report={'scope':'Full original train/val; validation reused for development and early stopping; no independent test, raw FEN overlap possible.', 'train_n':len(y),'val_n':len(yv),'params':params,'best_iteration':int(model.best_iteration_),'training_seconds':sec,'cache':read_json(OUT/'cache_complete.json'),'results':results,'delta_rmse':results['maia_late_151']['rmse']-results['structural_139']['rmse']}
        joblib.dump(model,OUT/'lgb_maia_late_151.joblib')
        np.savez_compressed(OUT/'validation_predictions.npz',puzzle_ids=ids['val'],y_val=yv,structural_139=baseline,maia_late_151=pred)
        REPORT.parent.mkdir(exist_ok=True); write_json(REPORT,report)
        print('RMSE:',results['structural_139']['rmse'],'->',results['maia_late_151']['rmse'],flush=True)
        print('Saved:',REPORT,flush=True); return
    if not manifest.exists() and shutil.disk_usage(OUT).free<5*1024**3: raise RuntimeError('At least 5 GiB free disk space required')
    import torch
    from maia2 import inference, model
    source=importlib.import_module('src.02d_maia2_v4_features')
    if not torch.cuda.is_available(): ap.error('CUDA unavailable; use existing working Maia-2 environment')
    device=torch.device('cuda')
    print('Loading Maia-2 Rapid on CUDA',flush=True)
    raw=inference.get_all_possible_moves(); all_moves={m:i for i,m in enumerate(raw)} if isinstance(raw,list) else raw
    elo=inference.create_elo_dict(); source._init_worker(all_moves,elo)
    cats=[inference.map_to_category(r,elo) for r in (1500,1900)]
    net=model.from_pretrained(type='rapid',device=str(device),save_root=str(ROOT/'maia2_models')); net.eval()
    # Hash loaded weights, not just the checkpoint filename. Stable across runs with same model.
    h=hashlib.sha256()
    for k,v in sorted(net.state_dict().items()):
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode()); h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    m={'schema':1,'sources':src,'code':code,'feature_cols':cols,'batch_size':args.batch_size,'device':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'model_state_sha256':h.hexdigest()}
    if manifest.exists():
        if read_json(manifest)!=m: raise RuntimeError('Cache configuration changed; keep old cache and use same settings to resume')
    else:
        write_json(manifest,m); write_json(OUT/'feature_cols.json',{'feature_cols':cols,'base_feature_cols':cols[:139],'late_cols':late.COLS})
    def extract(rows):
        # Same exact feature implementation as successful pilots.
        return late.extract(rows,net,device,cats,source,args.batch_size,'Late plies')
    states={}
    with sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True) as con:
        con.execute('PRAGMA query_only=ON')
        con.execute('PRAGMA cache_size=-131072')
        print('SQLite query plan:',con.execute('EXPLAIN QUERY PLAN '+query,('val','')).fetchall(),flush=True)
        for split in SIZES:
            states[split]=build_split(con,split,ids[split],extras[split],base,query,v4.add_v4_interactions,extract,OUT,args.chunk_size)
            if split=='val':
                validate_baseline(OUT,ids['val'],pilot)
                print('139-feature validation parity OK',flush=True)
            np.save(OUT/f'{split}_puzzle_ids.npy',ids[split],allow_pickle=False)
    if source_stamp()!=src: raise RuntimeError('Source DB/artifacts changed during extraction')
    write_json(OUT/'cache_complete.json',states)
    print('Cache ready:',OUT,flush=True)
    print('Next: python src/20_maia_late_full.py --train',flush=True)

if __name__=='__main__': main()
