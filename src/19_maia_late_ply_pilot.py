"""Matched v4 pilot: Maia-2 Rapid Ply 7/9, optionally reuse existing Stockfish pilot.
Place in src/ next to 17_stockfish_pilot.py and 02d_maia2_v4_features.py.
Original DB, weights and artifacts are read-only; no test split access.
"""
import argparse
import importlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = ['has', 'prob_1500', 'prob_1900', 'rank_1900', 'entropy_1900', 'top1_gap_1900']
COLS = [f'maia_late_p{p}_{name}' for p in (7, 9) for name in NAMES]


def presence(rows):
    counts = np.asarray([len(r[2].split()) for r in rows])
    if np.any(counts < 2):
        raise ValueError('Invalid move sequence')
    return counts >= 8, counts >= 10


def prepare(row, encoder):
    import chess
    pid, fen, moves = row
    tokens = moves.split()
    if len(tokens) < 8:
        return []
    try:
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError('Invalid board')
        out = []
        # Index 0 = opponent setup; indices 7 and 9 = solver moves 4 and 5.
        for i, token in enumerate(tokens[:10]):
            move = board.parse_uci(token)
            if not move:
                raise ValueError('Null move')
            if i in (7, 9):
                b, mask, idx = encoder(board, token)
                if not 0 <= idx < len(mask) or mask[idx] <= .5:
                    raise ValueError('Solution missing from legal mask')
                out.append((i, b, mask, idx))
            board.push(move)
        return out
    except Exception as exc:
        raise RuntimeError(f'Late-ply preprocessing failed: {pid}: {exc}') from exc


def evaluate_batch(items, net, device, cats, forward):
    import torch
    b = torch.from_numpy(np.stack([x[2] for x in items])).to(device)
    mask = torch.from_numpy(np.stack([x[3] for x in items])).to(device)
    idx = torch.tensor([x[4] for x in items], dtype=torch.long, device=device).unsqueeze(1)
    with torch.inference_mode():
        neg = torch.tensor(-1e4, device=device, dtype=torch.float32)
        p15 = forward(net, device, b, mask, cats[0], neg)
        p19 = forward(net, device, b, mask, cats[1], neg)
        q15 = p15.gather(1, idx).squeeze(1)
        q19 = p19.gather(1, idx).squeeze(1)
        rank = (p19 > q19.unsqueeze(1)).sum(-1).float() + 1
        ent = -(torch.where(mask > .5, p19 * p19.clamp_min(1e-12).log(), torch.zeros_like(p19))).sum(-1)
        top = p19.topk(2, dim=-1).values
        result = torch.stack([torch.ones_like(q19), q15, q19, rank, ent, top[:,0]-top[:,1]], dim=1).cpu().numpy()
    if not np.isfinite(result).all() or np.any(result[:,1:3] < 0) or np.any(result[:,1:3] > 1.00001):
        raise ValueError('Invalid Maia-2 output')
    return result


def extract(rows, net, device, cats, source, batch_size, label):
    from tqdm import tqdm
    p7, p9 = presence(rows)
    # All-zero absent slots, with explicit presence flags; no invented probabilities.
    out = np.zeros((len(rows), len(COLS)), np.float32)
    pending = []
    def flush():
        if not pending:
            return
        vals = evaluate_batch(pending, net, device, cats, source._forward_probs)
        for (j, ply, *_), v in zip(pending, vals):
            start = 0 if ply == 7 else len(NAMES)
            out[j, start:start+len(NAMES)] = v
        pending.clear()
    with tqdm(total=int(p7.sum()), desc=label, unit='long puzzle') as bar:
        for j in np.flatnonzero(p7):
            for ply, b, mask, idx in prepare(rows[j], source._encode_board_and_move):
                pending.append((j, ply, b, mask, idx))
                if len(pending) >= batch_size:
                    flush()
            bar.update(1)
        flush()
    if not np.array_equal(out[:,0]>0, p7) or not np.array_equal(out[:,len(NAMES)]>0,p9):
        raise RuntimeError('Ply presence mismatch')
    return out


def subgroup_metrics(pilot, y, pred, p7, p9):
    masks = {'no_ply7': ~p7, 'has_ply7': p7, 'ply7_without_ply9': p7 & ~p9, 'has_ply9': p9}
    return {k: pilot.metrics(y[m],pred[m]) if m.any() else {'n':0} for k,m in masks.items()}


def fit_models(pilot, X, Xv, y, yv, rd, A, Av, rowsv, sf=None, threads=-1):
    import lightgbm as lgb
    params = dict(n_estimators=3000,learning_rate=.042,num_leaves=63,min_child_samples=45,
                  subsample=.8,subsample_freq=1,colsample_bytree=.7,reg_alpha=1.,reg_lambda=5.,
                  n_jobs=threads,random_state=42,verbose=-1)
    pairs = [('structural_139', X, Xv), ('maia_late_151', np.column_stack([X,A]), np.column_stack([Xv,Av]))]
    if sf is not None:
        S,Sv = sf
        pairs += [('stockfish_166',np.column_stack([X,S]),np.column_stack([Xv,Sv])),
                  ('stockfish_maia_late_178',np.column_stack([X,S,A]),np.column_stack([Xv,Sv,Av]))]
    p7,p9 = presence(rowsv)
    w = pilot.rd_weights(rd)
    results, predictions, models = {}, {}, {}
    for name, a,b in pairs:
        print('Training:',name,flush=True)
        t=time.perf_counter()
        model=lgb.LGBMRegressor(**params)
        model.fit(a,y,sample_weight=w,eval_set=[(b,yv)],callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(250)])
        pred=model.predict(b)
        if not np.isfinite(pred).all(): raise ValueError('Invalid predictions')
        results[name]={**pilot.metrics(yv,pred),'late_ply_groups':subgroup_metrics(pilot,yv,pred,p7,p9),
                       'best_iteration':int(model.best_iteration_),'seconds':time.perf_counter()-t}
        predictions[name]=pred
        models[name]=model
    return params,results,predictions,models


def load_sf(path, rows, rowsv, yv, pilot):
    with np.load(path,allow_pickle=False) as z:
        for key, rr in [('train_ids',rows),('val_ids',rowsv)]:
            if not np.array_equal(z[key],np.asarray([r[0] for r in rr])):
                raise ValueError(f'Stockfish {key} mismatch; run without --with-stockfish or use matching pilot')
        if not np.array_equal(z['y_val'],yv): raise ValueError('Stockfish validation label mismatch')
        S,Sv=z['train_sf'],z['val_sf']
    if S.shape!=(len(rows),len(pilot.SF_COLS)) or Sv.shape!=(len(rowsv),len(pilot.SF_COLS)) or not np.isfinite(S).all() or not np.isfinite(Sv).all():
        raise ValueError('Invalid Stockfish arrays')
    return S,Sv


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-size',type=int,default=75000)
    ap.add_argument('--val-size',type=int,default=15000)
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--threads',type=int,default=-1)
    ap.add_argument('--with-stockfish',action='store_true')
    ap.add_argument('--sf-artifacts',type=Path,default=ROOT/'models_v4_stockfish_pilot/pilot_features.npz')
    ap.add_argument('--out-dir',type=Path,default=ROOT/'models_v4_maia_late_pilot')
    ap.add_argument('--report',type=Path,default=ROOT/'reports/maia_late_ply_pilot.json')
    ap.add_argument('--benchmark',action='store_true',help='100 long train puzzles, no fitting or output files')
    args=ap.parse_args()
    if not 1<=args.train_size<=3858440 or not 1<=args.val_size<=482400 or not 1<=args.batch_size<=1024 or (args.threads!=-1 and args.threads<1): ap.error('Invalid size/threads')
    if not args.benchmark and (args.report.exists() or args.out_dir.exists()): ap.error('Output already exists; choose new --out-dir and --report')
    if args.with_stockfish and not args.benchmark and not args.sf_artifacts.is_file(): ap.error('Missing Stockfish pilot_features.npz; omit --with-stockfish')
    import torch
    from maia2 import inference, model
    import joblib
    if args.device=='cuda' and not torch.cuda.is_available(): ap.error('CUDA unavailable; check existing Maia-2 environment or explicitly use --device cpu')
    device=torch.device(args.device)
    sys.path.insert(0,str(ROOT))
    source=importlib.import_module('src.02d_maia2_v4_features')
    pilot=importlib.import_module('src.17_stockfish_pilot')
    db=ROOT/'data/puzzles.db'
    if not db.is_file(): raise FileNotFoundError(db)
    print('Loading Maia-2 Rapid on',device,flush=True)
    raw=inference.get_all_possible_moves()
    all_moves={m:i for i,m in enumerate(raw)} if isinstance(raw,list) else raw
    elo=inference.create_elo_dict()
    source._init_worker(all_moves,elo)
    cats=[inference.map_to_category(r,elo) for r in (1500,1900)]
    net=model.from_pretrained(type='rapid',device=str(device),save_root=str(ROOT/'maia2_models'))
    net.eval()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        con.execute('PRAGMA query_only=ON')
        if args.benchmark:
            rows=con.execute('SELECT r.puzzle_id,r.fen,r.moves FROM raw_puzzles r JOIN structural_features s ON r.puzzle_id=s.puzzle_id WHERE r.split=? AND s.solution_ply>=7 LIMIT 100',('train',)).fetchall()
            if not rows: raise ValueError('No long train puzzles')
            t=time.perf_counter(); A=extract(rows,net,device,cats,source,args.batch_size,'Benchmark')
            elapsed=time.perf_counter()-t
            print(f'Benchmark: {len(rows)} long puzzles, {int(A[:,0].sum()+A[:,6].sum())} positions, {elapsed:.2f}s (extraction only).',flush=True)
            return
        info=json.loads((pilot.BASE/'feature_cols.json').read_text(encoding='utf-8'))
        struct=json.loads((pilot.STRUCT/'feature_cols.json').read_text(encoding='utf-8'))
        if len(info['feature_cols'])!=107 or len(struct['feature_cols'])!=139 or struct['feature_cols']!=info['feature_cols']+struct['extra_cols'] or set(COLS)&set(struct['feature_cols']+pilot.SF_COLS): raise ValueError('Feature schema mismatch')
        v4=importlib.import_module('src.03_train_v4_gbdt')
        t=time.perf_counter()
        X,y,rd,rows=pilot.load_sample(con,'train',args.train_size,info,struct,v4.add_v4_interactions)
        Xv,yv,_,rowsv=pilot.load_sample(con,'val',args.val_size,info,struct,v4.add_v4_interactions)
        load_seconds=time.perf_counter()-t
    if set(r[0] for r in rows)&set(r[0] for r in rowsv): raise ValueError('ID overlap')
    for data, rr in [(X,rows),(Xv,rowsv)]:
        if not np.array_equal(data[:,info['feature_cols'].index('solution_ply')],np.asarray([len(r[2].split())-1 for r in rr])): raise ValueError('Solution ply mismatch')
    sf=load_sf(args.sf_artifacts,rows,rowsv,yv,pilot) if args.with_stockfish else None
    args.out_dir.mkdir(parents=True,exist_ok=False)
    print('Late-ply active train/val:',[int(m.sum()) for m in presence(rows)],[int(m.sum()) for m in presence(rowsv)],flush=True)
    t=time.perf_counter()
    A=extract(rows,net,device,cats,source,args.batch_size,'Train Maia-2')
    Av=extract(rowsv,net,device,cats,source,args.batch_size,'Validation Maia-2')
    extraction_seconds=time.perf_counter()-t
    ids=np.asarray([r[0] for r in rows]); idsv=np.asarray([r[0] for r in rowsv])
    np.savez_compressed(args.out_dir/'late_features.npz',train_ids=ids,val_ids=idsv,train_late=A,val_late=Av,y_val=yv)
    del net
    if device.type=='cuda': torch.cuda.empty_cache()
    params,results,predictions,models=fit_models(pilot,X,Xv,y,yv,rd,A,Av,rowsv,sf,args.threads)
    for name,m in models.items(): joblib.dump(m,args.out_dir/f'{name}.joblib')
    names={'structural_139':struct['feature_cols'],'maia_late_151':struct['feature_cols']+COLS}
    if sf is not None: names.update(stockfish_166=struct['feature_cols']+pilot.SF_COLS,stockfish_maia_late_178=struct['feature_cols']+pilot.SF_COLS+COLS)
    (args.out_dir/'feature_cols.json').write_text(json.dumps(names,indent=2),encoding='utf-8')
    np.savez_compressed(args.out_dir/'validation_predictions.npz',puzzle_ids=idsv,y_val=yv,**predictions)
    comparisons={}
    for base,new in [('structural_139','maia_late_151'),('stockfish_166','stockfish_maia_late_178')]:
        if new not in results: continue
        a,b=results[base],results[new]
        comparisons[new]={'baseline':base,'delta_rmse':b['rmse']-a['rmse'],
            'delta_rmse_by_late_ply':{k:b['late_ply_groups'][k]['rmse']-v['rmse'] for k,v in a['late_ply_groups'].items() if v['n']}}
    report=dict(scope='Matched random original train/validation subsets; reused validation for early stopping/development; no test access; raw FEN overlap possible. Not independent evaluation.',train_n=len(y),val_n=len(yv),late_cols=COLS,device=str(device),torch_version=str(torch.__version__),batch_size=args.batch_size,train_active=[int(m.sum()) for m in presence(rows)],val_active=[int(m.sum()) for m in presence(rowsv)],active_count_order=['ply7','ply9'],stockfish_artifacts=str(args.sf_artifacts) if sf is not None else None,params=params,load_seconds=load_seconds,extraction_seconds=extraction_seconds,results=results,comparisons=comparisons,limitations=['Only known solution moves; Rapid policy probabilities are not human solve rates. Absent late plies encoded as zeros with flags. Long-puzzle subgroups are smaller; no causal conclusions or independent test. Existing original NPZ lacked IDs; reconstructed structural IDs checked against saved validation predictions. Stockfish optional comparison reuses prior cached feature arrays, checks sample IDs and validation labels.'])
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(comparisons,indent=2),flush=True)
    print('Saved:',args.report,flush=True)

if __name__=='__main__': main()
