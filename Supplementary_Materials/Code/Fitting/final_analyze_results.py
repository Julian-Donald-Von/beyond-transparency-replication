"""Recompute performance uncertainty and descriptive explanation comparisons."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import csv,itertools,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from run_experiments import ROOT,ALPHAS,SEEDS,save,sha,emit

def bootstrap_metrics(y,p,n_boot=5000):
    """Paired ordinary bootstrap; weighted AUC handles exact prediction ties."""
    n=len(y);rng=np.random.default_rng(1007);ans={k:np.empty((n_boot,len(p))) for k in ['auc','logloss','brier','r2']}
    clipped=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
    losses=-(y[None,:]*np.log(clipped)+(1-y[None,:])*np.log1p(-clipped))
    squared=(p-y[None,:])**2
    orders=[np.argsort(v,kind='stable') for v in p]
    starts=[np.r_[0,np.flatnonzero(np.diff(p[k,order])!=0)+1] for k,order in enumerate(orders)]
    for start in range(0,n_boot,50):
        stop=min(start+50,n_boot);idx=rng.integers(0,n,size=(stop-start,n))
        counts=np.array([np.bincount(v,minlength=n) for v in idx],dtype=float)
        pos=counts@y;neg=n-pos;den=pos*neg;variance=pos/n*(1-pos/n)
        ans['logloss'][start:stop]=counts@losses.T/n
        mse=counts@squared.T/n;ans['brier'][start:stop]=mse
        ans['r2'][start:stop]=1-mse/variance[:,None]
        for k,order in enumerate(orders):
            c=counts[:,order];yp=y[order]
            pc=np.add.reduceat(c*yp[None,:],starts[k],axis=1)
            nc=np.add.reduceat(c*(1-yp[None,:]),starts[k],axis=1)
            score=(pc*(np.cumsum(nc,axis=1)-nc*.5)).sum(axis=1)/den
            ans['auc'][start:stop,k]=score
    return ans

def performance(domain):
    out=ROOT/'final_analysis'/domain;out.mkdir(parents=True,exist_ok=True)
    records=[json.loads((ROOT/'stable_models'/domain/f'alpha_{a:g}'/'RESULT.json').read_text()) for a in ALPHAS]
    p=np.array([np.load(ROOT/'stable_models'/domain/f'alpha_{a:g}'/'arrays.npz')['validation_prediction'] for a in ALPHAS])
    y=np.load(ROOT/'design'/domain/'splits.npz')['validation_target']
    bp=out/'bootstrap_arrays.npz'
    if bp.exists(): draws=dict(np.load(bp))
    else:
        draws=bootstrap_metrics(y,p);np.savez_compressed(bp,**draws)
    rows=[]
    for i,j in itertools.combinations(range(len(ALPHAS)),2):
        rec=dict(alpha1=ALPHAS[i],alpha2=ALPHAS[j],both_native_converged=bool(records[i]['converged'] and records[j]['converged']),metrics={})
        for k,v in draws.items():
            diff=v[:,i]-v[:,j];lo,hi=np.quantile(diff,[.025,.975])
            rec['metrics'][k]=dict(difference=records[i]['metrics'][k]-records[j]['metrics'][k],ci95=[float(lo),float(hi)],contains_zero=bool(lo<=0<=hi))
        rec['all_four_ci_include_zero']=all(v['contains_zero'] for v in rec['metrics'].values())
        rows.append(rec)
    save(out/'PERFORMANCE.json',dict(domain=domain,models=records,pairs=rows,bootstrap_replicates=5000,
        warning='CI containing zero is not proof of practical equivalence; single split, single initialization.'))
    emit(stage='performance_analysis_complete',domain=domain)

def alpha_results(domain):
    folder=ROOT/'final_explanations'/domain/'alpha'
    if not all((folder/f'alpha_{a:g}_seed_{s}.npz').exists() for a in ALPHAS for s in SEEDS):return
    design=json.loads((folder/'DESIGN.json').read_text());names=list(design['groups']);q=np.load(folder/'design.npz')['query_positions']
    arrays={a:np.array([np.load(folder/f'alpha_{a:g}_seed_{s}.npz')['grouped'] for s in SEEDS]) for a in ALPHAS}
    records=[];cases=[]
    noise={a:np.max(np.array([np.abs(arrays[a][i]-arrays[a][j]) for i,j in itertools.combinations(range(len(SEEDS)),2)]),axis=0) for a in ALPHAS}
    for a,b in itertools.combinations(ALPHAS,2):
        x,y=arrays[a],arrays[b];meanx,meany=x.mean(0),y.mean(0)
        flip0=(x[0]*y[0]<0)&(np.abs(x[0])>1e-6)&(np.abs(y[0])>1e-6)
        stable=(np.all(x>1e-6,axis=0)&np.all(y< -1e-6,axis=0))|(np.all(x< -1e-6,axis=0)&np.all(y>1e-6,axis=0))
        maxnoise=np.maximum(noise[a],noise[b]);delta=np.abs(meanx-meany);passed=stable&(delta>maxnoise)
        records.append(dict(alpha1=a,alpha2=b,seed111_flip_cells=int(flip0.sum()),seed111_flip_people=int(flip0.any(1).sum()),
            stable_sign_cells=int(stable.sum()),stable_separated_cells=int(passed.sum()),stable_separated_people=int(passed.any(1).sum()),
            n_queries=len(q),n_raw_features=len(names),n_cells=int(flip0.size)))
        for qi,j in np.argwhere(flip0|stable):
            cases.append(dict(alpha1=a,alpha2=b,query_position=int(q[qi]),query_batch_index=int(qi),raw_feature=names[j],
                seed111_flip=bool(flip0[qi,j]),stable_sign=bool(stable[qi,j]),stable_separated=bool(passed[qi,j]),
                endpoint1_mean=float(meanx[qi,j]),endpoint2_mean=float(meany[qi,j]),mean_difference=float(delta[qi,j]),max_repeat_difference=float(maxnoise[qi,j]),
                endpoint1_repeats=x[:,qi,j].tolist(),endpoint2_repeats=y[:,qi,j].tolist()))
    save(ROOT/'final_analysis'/domain/'ALPHA_ATTRIBUTIONS.json',dict(pairs=records,cases=cases,
        definition='opposite signs and abs>1e-6 at both endpoints; stable separation uses every saved repeat, same-case maximum repeat difference'))

def ref_results(domain,method):
    folder=ROOT/'final_explanations'/domain/'references';design=json.loads((folder/'DESIGN.json').read_text())
    refs=list(design['references']);names=list(design['groups']);legacy=design['legacy_groups']
    if not all((folder/f'{method}_{r}_seed_{s}.npz').exists() for r in refs for s in SEEDS):return
    arrays={r:np.array([np.load(folder/f'{method}_{r}_seed_{s}.npz')['grouped'] for s in SEEDS]) for r in refs}
    scopes={}
    for scope,indices in [('all_raw_features',list(range(len(names)))),('legacy_categorical_only',[names.index(k) for k in legacy])]:
        tops={r:np.argmax(np.abs(arrays[r][:,:,indices]),axis=2) for r in refs}
        within={r:[float(np.mean(tops[r][i]!=tops[r][j])) for i,j in itertools.combinations(range(3),2)] for r in refs}
        between={a+'_vs_'+b:[float(np.mean(tops[a][i]!=tops[b][i])) for i in range(3)] for a,b in itertools.combinations(refs,2)}
        w=float(np.mean(list(within.values())));b=float(np.mean(list(between.values())))
        scopes[scope]=dict(n_features=len(indices),within_rate=w,between_rate=b,gap_pp=100*(b-w),within_by_reference=within,between_by_pair=between)
    save(ROOT/'final_analysis'/domain/f'REFERENCES_{method}.json',dict(domain=domain,method=method,n_queries=100,n_repeats=3,
        scopes=scopes,references=design['references'],note='New deterministic shared query/reference protocol; descriptive rates, not an estimate of a population rate.'))

def main():
    for domain in ['nij','credit','adult']:
        performance(domain);alpha_results(domain)
        for method in ['kernelshap','lime']:
            if (ROOT/'final_explanations'/domain/'references'/'DESIGN.json').exists():ref_results(domain,method)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
