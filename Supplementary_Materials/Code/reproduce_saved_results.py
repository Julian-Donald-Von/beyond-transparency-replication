"""Recompute the supplementary comparisons from supplied arrays. Requires NumPy.

Run this file after extracting the archive, from any working directory.
It reads only archive-relative files and writes a new verification receipt.
"""
from pathlib import Path
import csv,itertools,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'Evidence'
ALPHAS=[.01,.1,1.,10.,100.]
SEEDS=[111,222,333]
def rows(name):
    with (ROOT/'Tables'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def close(a,b,tol=1e-11):
    assert np.max(np.abs(np.asarray(a)-np.asarray(b)))<=tol,(a,b)
def loadjson(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def predict(v,x):
    d=x.shape[1];k=d*32;j=k+32
    w0=v[:k].reshape(d,32);w1=v[k:j].reshape(32,1);b0=v[j:j+32];b1=v[j+32:j+33]
    z=(np.maximum(x@w0+b0,0)@w1+b1).ravel()
    return 1/(1+np.exp(np.clip(-z,-709,709)))
def metrics(y,p):
    order=np.argsort(p,kind='stable');yp=y[order]
    starts=np.r_[0,np.flatnonzero(np.diff(p[order])!=0)+1]
    pos=np.add.reduceat(yp,starts);neg=np.diff(np.r_[starts,len(y)])-pos
    auc=np.sum(pos*(np.cumsum(neg)-neg*.5))/(np.sum(pos)*np.sum(neg))
    pp=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
    mse=np.mean((p-y)**2)
    return dict(auc=auc,logloss=-np.mean(y*np.log(pp)+(1-y)*np.log1p(-pp)),
                brier=mse,r2=1-mse/np.var(y),accuracy=np.mean((p>=.5)==y))

def main():
    performance=rows('S1_model_performance.csv')
    intervals=rows('S2_performance_pair_intervals.csv')
    reference=rows('S3_reference_dependence.csv')
    reversals=rows('S4_alpha_sign_reversals.csv')
    checks=0;svd=0;max_wls=0.;n_runs=0
    for domain in ['credit','adult','nij']:
        y=np.load(E/'design'/domain/'splits.npz')['validation_target']
        models={a:np.load(E/'stable_models'/domain/f'alpha_{a:g}/arrays.npz') for a in ALPHAS}
        scores={a:metrics(y,z['validation_prediction']) for a,z in models.items()}
        for r in [r for r in performance if r['domain']==domain]:
            a=float(r['alpha'])
            for k,v in scores[a].items():close(v,float(r['new_'+k]));checks+=1
            m=loadjson(E/'stable_models'/domain/f'alpha_{a:g}/RESULT.json')
            assert m['converged'] and all(m['checks'].values())
            chunk=np.load(E/'stable_models'/domain/f"alpha_{a:g}/chunk_{m['continuation']['chunk']:02d}.npz")
            for tag in ['training','validation']:
                assert np.max(np.abs(chunk[tag+'_prediction_after']-chunk[tag+'_prediction_before']))<=.001+1e-12
            assert abs(m['continuation']['objective_change'])<=1e-6+1e-12
        draws=dict(np.load(E/'final_analysis'/domain/'bootstrap_arrays.npz'))
        for r in [r for r in intervals if r['domain']==domain]:
            a,b=float(r['alpha1']),float(r['alpha2']);k=r['metric']
            close(scores[a][k]-scores[b][k],float(r['difference']))
            lo,hi=np.quantile(draws[k][:,ALPHAS.index(a)]-draws[k][:,ALPHAS.index(b)],[.025,.975])
            close([lo,hi],[float(r['ci95_low']),float(r['ci95_high'])])
            assert (lo<=0<=hi)==(r['contains_zero']=='True');checks+=1
        folder=E/'final_explanations'/domain/'alpha'
        meta=loadjson(folder/'DESIGN.json');names=list(meta['groups'])
        values={a:np.array([np.load(folder/f'alpha_{a:g}_seed_{sd}.npz')['grouped'] for sd in SEEDS]) for a in ALPHAS}
        noise={a:np.max([np.abs(v[i]-v[j]) for i,j in itertools.combinations(range(3),2)],axis=0) for a,v in values.items()}
        for r in [r for r in reversals if r['domain']==domain]:
            a,b=float(r['alpha1']),float(r['alpha2']);x,z=values[a],values[b]
            flip=(x[0]*z[0]<0)&(np.abs(x[0])>1e-6)&(np.abs(z[0])>1e-6)
            stable=(np.all(x>1e-6,axis=0)&np.all(z< -1e-6,axis=0))|(np.all(x< -1e-6,axis=0)&np.all(z>1e-6,axis=0))
            separated=stable&(np.abs(x.mean(0)-z.mean(0))>np.maximum(noise[a],noise[b]))
            for key,actual in [('seed111_flip_cells',flip.sum()),('seed111_flip_people',flip.any(1).sum()),
                               ('stable_sign_cells',stable.sum()),('stable_separated_cells',separated.sum()),
                               ('stable_separated_people',separated.any(1).sum())]:
                assert int(r[key])==actual,(domain,a,b,key);checks+=1
        folder=E/'final_explanations'/domain/'references';meta=loadjson(folder/'DESIGN.json')
        refs=list(meta['references']);names=list(meta['groups'])
        for method in ['kernelshap','lime']:
            arr={ref:np.array([np.load(folder/f'{method}_{ref}_seed_{sd}.npz')['grouped'] for sd in SEEDS]) for ref in refs}
            for r in [r for r in reference if r['domain']==domain and r['method']==method]:
                ids=list(range(len(names))) if r['feature_scope']=='all_raw_features' else [names.index(k) for k in meta['legacy_groups']]
                tops={ref:np.argmax(np.abs(v[:,:,ids]),axis=2) for ref,v in arr.items()}
                w=np.mean([np.mean(tops[ref][i]!=tops[ref][j]) for ref in refs for i,j in itertools.combinations(range(3),2)])
                b=np.mean([np.mean(tops[ra][i]!=tops[rb][i]) for ra,rb in itertools.combinations(refs,2) for i in range(3)])
                close([w,b,100*(b-w)],[float(r['within_rate']),float(r['between_rate']),float(r['gap_pp'])]);checks+=1
        for axis in ['alpha','references']:
            folder=E/'final_explanations'/domain/axis;meta=loadjson(folder/'DESIGN.json');design=np.load(folder/'design.npz');x=design['queries']
            for f in folder.glob('*.npz'):
                if f.name=='design.npz' or f.stem.endswith('_wls'):continue
                z=np.load(f);n_runs+=1
                grouped=np.column_stack([z['phi'][:,idx].sum(1) for idx in meta['groups'].values()])
                close(grouped,z['grouped'])
                if 'expected' not in z.files:continue
                a=float(f.stem.split('_')[1]) if axis=='alpha' else 1.
                prediction=predict(models[a]['weights'],x)
                close(prediction,z['prediction']);close(z['phi'].sum(1)+float(z['expected']),prediction)
                wd=np.load(f.with_name(f.stem+'_wls.npz'));m=wd['masks'];w=wd['weights'];delta=float((wd['fx']-wd['fnull'])[0])
                design_matrix=m[:,:-1]-m[:,-1,None]
                target=wd['conditional_outputs']-float(wd['fnull'][0])-m[:,-1]*delta
                coef=np.linalg.lstsq(np.sqrt(w)[:,None]*design_matrix,np.sqrt(w)*target,rcond=None)[0]
                full=np.zeros(x.shape[1]);full[wd['varying_indices']]=np.r_[coef,delta-coef.sum()]
                err=float(np.max(np.abs(full-wd['library_phi'])));assert err<1e-8
                max_wls=max(max_wls,err);svd+=1;checks+=1
    assert n_runs==117 and svd==81
    result=dict(passed=True,n_models=15,n_runs=n_runs,svd_problems=svd,comparison_checks=checks,max_svd_error=max_wls,
                scope='Saved-array reconstruction; no refitting. Training-objective reconstruction from source data is recorded in the accompanying fresh verification receipt.')
    (ROOT/'RECOMPUTED_VERIFICATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
