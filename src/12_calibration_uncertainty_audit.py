"""Descriptive audit of saved v4 test predictions; no training or DB writes."""
import argparse, json
from pathlib import Path
import numpy as np
import joblib


def metrics(y,p):
    if not len(y): return {'n':0}
    e=p-y
    return {'n':len(y),'rmse':float(np.sqrt(np.mean(e**2))), 'mae':float(np.mean(abs(e))), 'bias':float(np.mean(e)), 'mean_actual':float(y.mean()), 'mean_pred':float(p.mean())}


def evaluate(y, stages, sigma):
    edges=[-np.inf,1100,1500,1900,2300,np.inf]
    report={}
    for name,p in stages.items():
        bins={}
        for basis,values in [('actual',y),('predicted',p)]:
            bins[basis]=[{'band':str(lo)+' to '+str(hi), **metrics(y[m],p[m])} for lo,hi in zip(edges[:-1],edges[1:]) for m in [(values>=lo)&(values<hi)]]
        report[name]={'full':metrics(y,p),'bands':bins}
    p=stages['calibrated']; e=abs(y-p); margin=np.clip(sigma,85,460)
    order=np.argsort(sigma,kind='stable'); oracle=np.argsort(e,kind='stable')
    risk=[]
    for cov in [1,.95,.9,.8,.7,.5]:
        n=max(1,int(round(len(y)*cov))); ix=order[:n]; oi=oracle[:n]
        mse=float(np.mean(e[ix]**2)); best=float(np.mean(e[oi]**2))
        risk.append({'coverage':n/len(y),'n':n,'rmse':float(np.sqrt(mse)), 'oracle_rmse':float(np.sqrt(best)), 'np_ratio':mse/best if best else None})
    return {'stages':report,'risk_coverage':risk,'displayed_interval_unrounded':{'empirical_coverage':float(np.mean(e<=margin)), 'mean_half_width':float(margin.mean()),'mean_width':float(2*margin.mean())}}


def main():
    root=Path(__file__).resolve().parent.parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',type=Path,default=root/'models_v4')
    ap.add_argument('--out',type=Path,default=root/'reports/calibration_uncertainty_audit.json')
    a=ap.parse_args(); m=a.models
    if a.out.exists(): ap.error('Output already exists; choose a new --out.')
    with np.load(m/'v4_oof_and_test.npz',allow_pickle=False) as z:
        y,l,x,c,ens,ctx=[z[k].astype(np.float32) for k in ('y_test','test_lgb','test_xgb','test_cat','test_ens','test_context')]
    stack=np.column_stack([l,x,c]); meta=np.column_stack([l,x,c,ens,stack.std(axis=1),np.ptp(stack,axis=1),l-x,l-c,x-c,ctx]).astype(np.float32)
    alpha=float(json.loads((m/'residual_meta.json').read_text(encoding='utf-8'))['alpha'])
    print('Reconstructing saved model predictions...',flush=True)
    res=(ens+alpha*np.mean([model.predict(meta) for model in joblib.load(m/'residual_models.joblib')],axis=0).astype(np.float32)).astype(np.float32)
    final=np.mean([model.predict(res.reshape(-1,1)) for model in joblib.load(m/'calibrator.joblib')],axis=0).astype(np.float32)
    logvar=np.mean([model.predict(meta).astype(np.float32) for model in joblib.load(m/'uncertainty_models.joblib')],axis=0)
    sigma=np.sqrt(np.maximum(np.exp(logvar)-2500,6400)).astype(np.float32)
    if not all(np.isfinite(v).all() for v in [y,ens,res,final,sigma]): raise ValueError('Nonfinite inputs or predictions')
    report={'scope':'Descriptive original test audit; raw FEN overlap remains. No fitting or model selection on test. Interval coverage uses unrounded outputs, not UI clipping/rounding. Exact-count risk coverage may differ from quantile threshold when tied.',**evaluate(y.astype(float),{'ensemble':ens.astype(float),'residual':res.astype(float),'calibrated':final.astype(float)},sigma.astype(float))}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2)); print('Saved:',a.out)

if __name__=='__main__': main()
