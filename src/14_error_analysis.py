"""Read-only retrospective v4 residual error analysis. No model fitting or Maia inference."""
import argparse
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

TABLES = {'sf':'structural_features','m1':'maia2_features','m3':'maia2_ply3_features','m4':'maia2_v4_features'}
BANDS = ['<1100','1100-1499','1500-1899','1900-2299','2300+']


def stats(d):
    n=len(d)
    if not n: return {'n':0}
    e=d['error'].to_numpy(dtype=float); a=np.abs(e)
    return {'n':n,'rmse':float(np.sqrt(np.mean(e*e))),'mae':float(a.mean()),'bias':float(e.mean()),
            'over_500_n':int((a>500).sum()),'over_500_rate':float((a>500).mean()),
            'under_by_over_500_n':int((e< -500).sum()),'over_by_over_500_n':int((e>500).sum()),
            'mean_actual':float(d.rating.mean()),'mean_predicted':float(d.predicted.mean())}


def groups(d, key, min_n=1):
    return {str(k):stats(g) for k,g in d.groupby(key,observed=True,dropna=False,sort=False) if len(g)>=min_n}


def analyze(d, min_n):
    d=d.copy()
    d['rating_band']=pd.cut(d.rating,[-np.inf,1100,1500,1900,2300,np.inf],labels=BANDS,right=False)
    d['depth']=pd.cut(d.solver_moves_count,[0,1,2,3,4,5,np.inf],labels=['1','2','3','4','5','6+'])
    d['p1_probability']=pd.cut(d.maia_prob_1900,[-np.inf,.01,.1,.3,.5,.8,.95,np.inf],right=False)
    d['p5_probability']=pd.cut(d.maia_p5_prob_1900,[-np.inf,.01,.1,.3,.5,.8,.95,np.inf],right=False)
    d['chain_min']=np.minimum(np.minimum(d.maia_prob_1900,d.maia_p3_prob_1900),d.maia_p5_prob_1900)
    d['min_probability']=pd.cut(d.chain_min,[-np.inf,.01,.1,.3,.5,.8,.95,np.inf],right=False)
    d['rd_band']=pd.cut(d.rating_deviation,[-np.inf,70,80,85,np.inf],right=False)
    d['plays_band']=pd.cut(d.nb_plays,[-np.inf,100,1000,10000,np.inf],right=False)
    # Source 02d: exact fallback tuple, not proof of a failed extraction.
    fallback_cols=['maia_top1_prob_1900','maia_top2_prob_1900','maia_top1_top2_gap_1900','maia_move_rank_1900','maia_prob_ratio_1900','maia_blitz_prob_1500','maia_blitz_prob_1900','maia_rapid_minus_blitz_1900','maia_blitz_trap_gap_1900','maia_blitz_rapid_top1_agree','opp_p2_entropy_1900','opp_p2_top1_prob_1900','opp_p2_sol_prob_1900','has_ply5','maia_p5_prob_1500','maia_p5_prob_1900','maia_p5_rank_1900']
    fallback=[.5,0,.5,1,1,.5,.5,0,0,1,0,1,1,0,1,1,1]
    d['v4_fallback_signature']=np.all(d[fallback_cols].to_numpy()==np.array(fallback),axis=1)
    d['p3_presence_mismatch']=(d.has_ply3>=.5)!=(d.solution_ply>=3)
    d['p5_presence_mismatch']=(d.has_ply5>=.5)!=(d.solution_ply>=5)
    keys=['rating_band','depth','is_endgame','ends_in_mate','is_sacrifice','first_move_is_quiet','rd_band','plays_band','p1_probability','min_probability','v4_fallback_signature','p3_presence_mismatch','p5_presence_mismatch']
    out={'overall':stats(d),'groups':{k:groups(d,k) for k in keys},'ply5_probability_when_present':groups(d[d.has_ply5>=.5],'p5_probability')}
    # Themes overlap; deduplicate within each puzzle. Rates use all puzzles carrying theme.
    theme=d[['rating','predicted','error','rating_band','themes']].copy()
    theme['theme']=theme.pop('themes').fillna('').map(lambda s:list(dict.fromkeys(str(s).split())))
    theme=theme.explode('theme').dropna(subset=['theme'])
    out['themes']=dict(sorted(groups(theme,'theme',min_n).items(),key=lambda kv:kv[1]['over_500_rate'],reverse=True))
    out['themes_within_actual_rating_band']={str(k):groups(g,'theme',min_n) for k,g in theme.groupby('rating_band',observed=True)}
    out['depth_within_actual_rating_band']={str(k):groups(g,'depth') for k,g in d.groupby('rating_band',observed=True)}
    cols=['puzzle_id','rating','predicted','error','themes','fen','moves','solver_moves_count','maia_prob_1900','maia_p3_prob_1900','maia_p5_prob_1900','has_ply3','has_ply5','v4_fallback_signature']
    out['worst_examples']=json.loads(d.loc[d.error.abs().nlargest(30).index,cols].to_json(orient='records'))
    return out


def main():
    root=Path(__file__).resolve().parent.parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db',type=Path,default=root/'data/puzzles.db'); ap.add_argument('--models',type=Path,default=root/'models_v4')
    ap.add_argument('--out',type=Path,default=root/'reports/error_analysis_v4.json'); ap.add_argument('--min-theme-n',type=int,default=100)
    a=ap.parse_args()
    if a.out.exists(): ap.error('Output already exists; use --out for a new report.')
    m=a.models
    print('1/4 Loading saved test predictions...',flush=True)
    with np.load(m/'v4_oof_and_test.npz',allow_pickle=False) as z:
        y,l,x,c,ens,ctx=[z[k].astype(np.float32) for k in ('y_test','test_lgb','test_xgb','test_cat','test_ens','test_context')]
    stack=np.column_stack([l,x,c]); meta=np.column_stack([l,x,c,ens,stack.std(axis=1),np.ptp(stack,axis=1),l-x,l-c,x-c,ctx]).astype(np.float32)
    alpha=float(json.loads((m/'residual_meta.json').read_text(encoding='utf-8'))['alpha'])
    p=(ens+alpha*np.mean([model.predict(meta) for model in joblib.load(m/'residual_models.joblib')],axis=0).astype(np.float32)).astype(np.float32)
    del meta,stack
    if not np.isfinite(p).all() or not np.isfinite(y).all(): raise RuntimeError('Nonfinite predictions/ratings.')
    context_cols=json.loads((m/'feature_cols.json').read_text(encoding='utf-8'))['context_cols']
    if ctx.shape!=(len(y),len(context_cols)): raise RuntimeError('Unexpected context shape.')
    print('2/4 Reading test features and verifying order/context...',flush=True)
    with sqlite3.connect(a.db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        con.execute('PRAGMA query_only=ON'); con.execute('PRAGMA temp_store=FILE')
        skip={'puzzle_id','rating','split','rating_deviation'}
        raw={col:alias for alias,t in TABLES.items() for _,col,*_ in con.execute(f'PRAGMA table_info({t})') if col not in skip}
        # Select only diagnostic features plus all saved raw context columns.
        wanted=set(context_cols)&set(raw)
        wanted.update(['solver_moves_count','solution_ply','is_endgame','ends_in_mate','is_sacrifice','first_move_is_quiet','maia_prob_1900','maia_p3_prob_1900','has_ply3'])
        wanted.update(col for col,alias in raw.items() if alias=='m4')
        select=', '.join(f'{raw[col]}."{col}" AS "{col}"' for col in sorted(wanted))
        query=f'''SELECT sf.puzzle_id,r.rating,r.rating_deviation,r.nb_plays,r.themes,r.fen,r.moves,{select}
        FROM structural_features sf JOIN maia2_features m1 ON sf.puzzle_id=m1.puzzle_id
        JOIN maia2_ply3_features m3 ON sf.puzzle_id=m3.puzzle_id JOIN maia2_v4_features m4 ON sf.puzzle_id=m4.puzzle_id
        JOIN raw_puzzles r ON sf.puzzle_id=r.puzzle_id WHERE r.split='test' ORDER BY sf.puzzle_id'''
        d=pd.read_sql_query(query,con)
    if len(d)!=len(y) or not d.puzzle_id.is_unique or not np.array_equal(d.rating.to_numpy(dtype=np.float32),y): raise RuntimeError('Rating/order/unique ID check failed; no report generated.')
    checked=[]
    for i,col in enumerate(context_cols):
        if col not in raw: continue
        v=d[col].to_numpy(dtype=np.float32,copy=True); np.nan_to_num(v,copy=False,nan=0,posinf=0,neginf=0)
        if not np.array_equal(v,ctx[:,i]): raise RuntimeError(f'Saved context mismatch: {col}; stop.')
        checked.append(col)
    if not checked: raise RuntimeError('No raw context columns verified.')
    d['predicted']=p; d['error']=p.astype(float)-y.astype(float)
    print('3/4 Computing group error statistics...',flush=True)
    report={'scope':'Retrospective original test set; no fitting. Raw FEN overlap remains. Associations are not causal. Themes overlap. Actual rating bands are diagnostic only, not available at inference.','alignment':{'all_ratings_match':True,'unique_ids':True,'raw_context_columns_exactly_matched':checked,'limitation':'NPZ has no puzzle IDs; reconstructed identity is not independently proven.'},'min_theme_n':a.min_theme_n,'analysis':analyze(d,a.min_theme_n),'limitations':['Fallback signature is suggestive only; default values can be legitimate. Presence mismatches are diagnostic flags, not proof of failure.','No independent fresh test; do not optimize using these test groups.','No new feature extraction or causal attribution.']}
    print('4/4 Writing report...',flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(report['analysis']['overall'],indent=2)); print('Saved:',a.out)

if __name__=='__main__': main()
