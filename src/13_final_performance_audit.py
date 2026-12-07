"""Describe existing test predictions; no fitting, no database access."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np


def evaluate(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Invalid prediction arrays')
    e = p-y
    ae = abs(e)
    edges = [1100,1500,1900,2300]
    a,b = np.digitize(y,edges),np.digitize(p,edges)
    cm = np.zeros((5,5),dtype=int)
    np.add.at(cm,(a,b),1)
    labels = ['<1100','1100-1499','1500-1899','1900-2299','2300+']
    per_class = []
    for i,label in enumerate(labels):
        n, k, tp = int(cm[i].sum()),int(cm[:,i].sum()),int(cm[i,i])
        per_class.append({'class':label,'actual_n':n,'predicted_n':k,'recall':tp/n if n else None,'precision':tp/k if k else None})
    order = np.argsort(ae,kind='stable')
    def examples(ix):
        return [{'test_array_index':int(i),'actual':float(y[i]),'predicted':float(p[i]),'absolute_error':float(ae[i])} for i in ix]
    denom = np.sum((y-y.mean())**2)
    return {'n':len(y),'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(ae.mean()),'bias':float(e.mean()),'r2':float(1-np.sum(e**2)/denom) if denom else None,
        'within_elo':{str(t):{'n':int(np.sum(ae<=t)),'fraction':float(np.mean(ae<=t))} for t in [50,100,150,200,300,400,500]},
        'absolute_error_quantiles':{str(q):float(np.quantile(ae,q)) for q in [.5,.75,.9,.95,.99]},
        'class_labels':labels,'confusion_matrix_actual_rows_predicted_columns':cm.tolist(),'exact_class_accuracy':float(np.mean(a==b)), 'within_one_class_accuracy':float(np.mean(abs(a-b)<=1)), 'per_class':per_class,
        'rating_distribution':{name:{'mean':float(v.mean()),'std':float(v.std()),'quantiles':{str(q):float(np.quantile(v,q)) for q in [.01,.1,.25,.5,.75,.9,.99]}} for name,v in [('actual',y),('predicted',p)]},
        'best_examples':examples(order[:10]),'worst_examples':examples(order[-10:][::-1])}


def main():
    root=Path(__file__).resolve().parent.parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',type=Path,default=root/'models_v4')
    ap.add_argument('--out',type=Path,default=root/'reports/final_performance_audit.json')
    args=ap.parse_args(); m=args.models
    if args.out.exists(): ap.error('Output exists; choose another --out path.')
    with np.load(m/'v4_oof_and_test.npz',allow_pickle=False) as z:
        y,l,x,c,ens,ctx=[z[k].astype(np.float32) for k in ('y_test','test_lgb','test_xgb','test_cat','test_ens','test_context')]
    stack=np.column_stack([l,x,c])
    meta=np.column_stack([l,x,c,ens,stack.std(axis=1),np.ptp(stack,axis=1),l-x,l-c,x-c,ctx]).astype(np.float32)
    alpha=float(json.loads((m/'residual_meta.json').read_text(encoding='utf-8'))['alpha'])
    print('Reconstructing residual predictions...',flush=True)
    res=(ens+alpha*np.mean([model.predict(meta) for model in joblib.load(m/'residual_models.joblib')],axis=0).astype(np.float32)).astype(np.float32)
    report={'scope':'Descriptive original test split; raw FEN overlap remains; unrounded predictions; no fitting. NPZ lacks puzzle IDs; examples use array indices only. Classes are project-defined rating bands, not an external standard.','stages':{'baseline_1500_fixed':evaluate(y,np.full(y.shape,1500.0)), 'ensemble':evaluate(y,ens),'residual':evaluate(y,res)}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('Residual RMSE:',report['stages']['residual']['rmse']);print('Saved:',args.out)

if __name__=='__main__': main()
