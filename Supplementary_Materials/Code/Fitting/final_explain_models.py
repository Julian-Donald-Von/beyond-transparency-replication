"""Complete arrays for model and reference comparisons; resumable per run."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[_k]='1'
import argparse, itertools, json, time, warnings
from pathlib import Path
import joblib
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
from threadpoolctl import threadpool_limits
from run_experiments import ROOT, ALPHAS, SEEDS, load_design, save, sha, emit

class SavedWeightsClassifier:
    """Portable inference from NPZ weights; no executable pickle object required."""
    def __init__(self,weights,n_inputs):
        from run_experiments import unpack
        w0,w1,b0,b1=unpack(weights,n_inputs)
        self.coefs_=[w0,w1];self.intercepts_=[b0,b1]
    def predict_proba(self,x):
        from scipy.special import expit
        x=np.asarray(x,dtype=np.float64)
        p=expit((np.maximum(x@self.coefs_[0]+self.intercepts_[0],0)@self.coefs_[1]+self.intercepts_[1]).ravel())
        return np.column_stack((1-p,p))

def gpu_inference(model,check):
    """Same fixed weights, double precision; validate before replacing CPU oracle."""
    if os.environ.get('BT_GPU_EXPLAIN')!='1':return model
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.use_deterministic_algorithms(True)
    w0,w1,b0,b1=[torch.as_tensor(v.copy(),dtype=torch.float64,device='cuda') for v in model.coefs_+model.intercepts_]
    @torch.no_grad()
    def predictor(x):
        # Chunk large synthetic neighborhoods to bound GPU memory use.
        parts=[]
        for start in range(0,len(x),32768):
            tx=torch.as_tensor(np.asarray(x[start:start+32768]),dtype=torch.float64,device='cuda')
            p=torch.sigmoid(torch.relu(tx@w0+b0)@w1+b1).flatten().cpu().numpy()
            parts.append(np.column_stack((1-p,p)))
        return np.concatenate(parts,axis=0)
    err=float(np.max(np.abs(model.predict_proba(check)-predictor(check))))
    assert err<1e-10,err
    model.predict_proba=predictor
    emit(stage='gpu_inference_verified',probability_error=err)
    return model

def group_values(phi,groups): return np.column_stack([phi[:,list(ix)].sum(axis=1) for ix in groups.values()])

def make_references(ds):
    domain=ds['domain'];fr=ds['fit_rows'];vr=ds['valid_rows']
    key,majority={'credit':('gastarb','2'),'adult':('race','White'),'nij':('Race','WHITE')}[domain]
    minority=lambda r:r[key].strip()!=majority
    pools=[np.array([i for i,r in enumerate(fr) if minority(r)==v]) for v in [False,True]]
    qrng=np.random.default_rng(1001);mins=np.array([i for i,r in enumerate(vr) if minority(r)])
    q=qrng.choice(mins,min(10,len(mins)),replace=False).tolist()
    secondary={'credit':('famges',['1','2','3','4']),'adult':('sex',['Female']),'nij':('Gender',['F'])}[domain]
    for value in secondary[1]:
        pool=[i for i,r in enumerate(vr) if r[secondary[0]].strip()==value and i not in q]
        take=min(5 if len(secondary[1])==1 else 1,len(pool))
        q.extend(qrng.choice(pool,take,replace=False).tolist())
    rest=np.setdiff1d(np.arange(len(vr)),q);q.extend(qrng.choice(rest,100-len(q),replace=False).tolist())
    rng=np.random.default_rng(1011)
    idx={'uniform8':rng.choice(len(fr),8,replace=False),
        'balanced8':np.concatenate([rng.choice(p,4,replace=False) for p in pools]),
        'majority8':rng.choice(pools[0],8,replace=False),'minority8':rng.choice(pools[1],8,replace=False)}
    meta={k:dict(fit_positions=v.tolist(),source_row_indices=ds['fit_indices'][v].tolist(),
        primary_category=key,primary_counts={value:sum(fr[int(i)][key].strip()==value for i in v) for value in sorted(set(r[key].strip() for r in fr))}) for k,v in idx.items()}
    return np.array(q),idx,meta

def reconstructed_wls(ex,phi_last):
    # Independently solve the constrained weighted design using SVD, without normal equations.
    z=np.asarray(ex.maskMatrix);w=np.asarray(ex.kernelWeights);delta=float(ex.fx[0]-ex.fnull[0])
    a=z[:,:-1]-z[:,-1,None];b=np.asarray(ex.ey[:,0])-float(ex.fnull[0])-z[:,-1]*delta
    beta=np.linalg.lstsq(np.sqrt(w)[:,None]*a,np.sqrt(w)*b,rcond=None)[0]
    phi=np.zeros_like(phi_last);v=np.r_[beta,delta-beta.sum()]
    phi[np.asarray(ex.varyingInds)]=v
    err=float(np.max(np.abs(phi-phi_last)))
    return dict(max_abs_difference=err,passed=err<1e-8,scope='last query in this run; identical sampled design, independent SVD solve',varying_inputs=int(ex.M))

def explain_ks(model,xq,bg,out,seed,groups):
    if out.exists(): return
    tick=time.time();f=lambda x:model.predict_proba(x)[:,1]
    ex=shap.KernelExplainer(f,bg);np.random.seed(seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');phi=np.asarray(ex.shap_values(xq,nsamples=20000,silent=True,l1_reg=0))
    expected=float(np.asarray(ex.expected_value));pred=f(xq)
    err=float(np.max(np.abs(phi.sum(1)+expected-pred)))
    assert np.isfinite(phi).all() and err<1e-8
    cross=reconstructed_wls(ex,phi[-1])
    # Preserve the sampled design used in the independent reconstruction.
    design_path=out.with_name(out.stem+'_wls.npz')
    np.savez_compressed(design_path,masks=ex.maskMatrix,weights=ex.kernelWeights,
        conditional_outputs=ex.ey[:,0],fnull=ex.fnull,fx=ex.fx,varying_indices=ex.varyingInds,library_phi=phi[-1])
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,phi=phi,grouped=group_values(phi,groups),expected=np.array(expected),prediction=pred)
    save(out.with_suffix('.json'),dict(seed=seed,seconds=time.time()-tick,efficiency_max_abs=err,independent_svd=cross,
        warnings=[str(w.message) for w in caught],file_sha256=sha(out)))
    emit(stage='explanation_complete',method='KernelSHAP',file=str(out.relative_to(ROOT)),seconds=time.time()-tick)

def explain_lime(model,xq,bg,out,seed,ds):
    if out.exists(): return
    tick=time.time();nc=sum(len(ds['groups'][k]) for k in ds['legacy_groups']);d=xq.shape[1]
    # Every NIJ input is categorical. Other domains have numeric columns after indicators.
    phis=[];scores=[];local_predictions=[]
    for qi,x in enumerate(xq):
        ex=LimeTabularExplainer(bg,mode='classification',categorical_features=list(range(nc)),
            discretize_continuous=False,random_state=seed+100000*qi,feature_selection='none')
        e=ex.explain_instance(x,model.predict_proba,labels=(1,),num_features=d,num_samples=5000)
        v=np.zeros(d)
        for j,coef in e.local_exp[1]: v[j]=coef
        phis.append(v);scores.append(e.score);local_predictions.append(float(e.local_pred[0]))
    phi=np.array(phis);assert np.isfinite(phi).all()
    np.savez_compressed(out,phi=phi,grouped=group_values(phi,ds['groups']),local_r2=np.array(scores),local_prediction=local_predictions)
    save(out.with_suffix('.json'),dict(seed=seed,seconds=time.time()-tick,mean_surrogate_r2=float(np.mean(scores)),
        minimum_surrogate_r2=float(np.min(scores)),file_sha256=sha(out)))
    emit(stage='explanation_complete',method='LIME',file=str(out.relative_to(ROOT)),seconds=time.time()-tick)

def load_certified(domain,alpha,*,prefer_npz=False):
    folder=ROOT/'stable_models'/domain/f'alpha_{alpha:g}'
    r=json.loads((folder/'RESULT.json').read_text())
    if not r['converged']: raise RuntimeError(f'{domain} alpha={alpha:g} has not passed convergence checks; not primary evidence')
    if (folder/'model.joblib').exists() and not prefer_npz:return joblib.load(folder/'model.joblib')
    return SavedWeightsClassifier(np.load(folder/'arrays.npz')['weights'],r['encoded_inputs'])

def model_comparisons(domain):
    ds=load_design(domain);folder=ROOT/'final_explanations'/domain/'alpha';folder.mkdir(parents=True,exist_ok=True)
    # NIJ exactly repeats the historical query/background construction.
    rng=np.random.default_rng(1001);q=rng.choice(len(ds['xv']),20,replace=False);bi=rng.choice(len(ds['xf']),8,replace=False)
    np.savez_compressed(folder/'design.npz',query_positions=q,background_positions=bi,queries=ds['xv'][q],background=ds['xf'][bi])
    save(folder/'DESIGN.json',dict(groups=ds['groups'],legacy_groups=ds['legacy_groups'],query_source_indices=ds['valid_indices'][q].tolist(),background_source_indices=ds['fit_indices'][bi].tolist(),source_hashes=ds['source_hashes']))
    for alpha in ALPHAS:
        model=gpu_inference(load_certified(domain,alpha),np.r_[ds['xv'][q],ds['xf'][bi]])
        for seed in SEEDS:
            explain_ks(model,ds['xv'][q],ds['xf'][bi],folder/f'alpha_{alpha:g}_seed_{seed}.npz',seed,ds['groups'])

def reference_comparisons(domain,method):
    ds=load_design(domain);model=load_certified(domain,1.)
    folder=ROOT/'final_explanations'/domain/'references';folder.mkdir(parents=True,exist_ok=True)
    q,bgs,meta=make_references(ds)
    model=gpu_inference(model,np.r_[ds['xv'][q],ds['xf'][np.concatenate(list(bgs.values()))]])
    np.savez_compressed(folder/'design.npz',query_positions=q,query_source_indices=ds['valid_indices'][q],queries=ds['xv'][q],
        **{k+'_fit_positions':v for k,v in bgs.items()})
    save(folder/'DESIGN.json',dict(groups=ds['groups'],legacy_groups=ds['legacy_groups'],references=meta,source_hashes=ds['source_hashes'],
        query_selection='deterministic stratified set, 100 validation rows; newly declared protocol'))
    for name,idx in bgs.items():
        for seed in SEEDS:
            out=folder/f'{method}_{name}_seed_{seed}.npz'
            if method=='kernelshap': explain_ks(model,ds['xv'][q],ds['xf'][idx],out,seed,ds['groups'])
            else: explain_lime(model,ds['xv'][q],ds['xf'][idx],out,seed,ds)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=['nij','credit','adult'],required=True)
    p.add_argument('--axis',choices=['alpha','kernelshap','lime'],required=True);a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.axis=='alpha': model_comparisons(a.domain)
        else: reference_comparisons(a.domain,a.axis)
