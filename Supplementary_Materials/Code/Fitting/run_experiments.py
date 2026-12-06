"""Reproducible convergence repair. No historical artifacts are overwritten."""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import ast, csv, hashlib, importlib.metadata, itertools, json, sys, time, warnings
from pathlib import Path
import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, r2_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'Source_Data'
OLD=BASE/'20261023/legal_domain_kernelshap_credit_employment_v1'
NIJ_LOADER=BASE/'20261005/u63_nij_closed_protocol_development_v2/nij_train_io.py'
NIJ_CSV=BASE/'20261005/u62_nij_empirical_layer_v1/nij-challenge2021_full_dataset.csv'
ALPHAS=[0.01,0.1,1.,10.,100.]
SEEDS=[111,222,333]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def emit(**d): print(json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
def original_encoder():
    # Import ONLY the historical encoder class; never execute the old experiment.
    p=OLD/'run_v2.py'; tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Enc']
    ns={'np':np};exec(compile(tree,str(p),'exec'),ns);return ns['Enc']

def load_design(domain):
    src=[]
    if domain=='nij':
        sys.path.insert(0,str(NIJ_LOADER.parent))
        from nij_train_io import load_official_train, CategoryEncoder
        tr=load_official_train(NIJ_CSV); rows=list(tr.rows); y=tr.target.astype(int)
        enc=CategoryEncoder(); nf,nv=12620,5408;src=[NIJ_CSV,NIJ_LOADER]
    else:
        Enc=original_encoder()
        if domain=='credit':
            p=OLD/'data/SouthGermanCredit.asc'; lines=p.read_text().splitlines();cols=lines[0].split()
            rows=[dict(zip(cols,x.split())) for x in lines[1:] if x.strip()]
            nums=['laufzeit','hoehe','wohnzeit','alter','weitkred','bishkred','pers']
            cats=['laufkont','moral','verw','sparkont','beszeit','rate','famges','buerge','verm','wohn','beruf','telef','gastarb']
            y=np.array([int(r['kredit']=='1') for r in rows]);nf,nv=700,300
        else:
            p=OLD/'data/adult.data.csv'
            with p.open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
            nums=['age','fnlwgt','education-num','capital-gain','capital-loss','hours-per-week']
            cats=['workclass','education','marital-status','occupation','relationship','race','sex','native-country']
            y=np.array([int(r['income'].strip().startswith('>50K')) for r in rows]);nf,nv=30000,18000
        enc=Enc(cats,nums);src=[p,OLD/'run_v2.py']
    perm=np.random.default_rng(1000).permutation(len(rows));fi,vi=perm[:nf],perm[nf:nf+nv]
    fr=[rows[i] for i in fi];vr=[rows[i] for i in vi];enc.fit(fr)
    xf,xv=enc.transform(fr),enc.transform(vr)
    groups=dict(enc.feature_groups) if domain=='nij' else dict(enc.groups)
    legacy=list(groups)
    if domain!='nij':
        for i,c in enumerate(enc.num_cols): groups[c]=(len(enc.names)+i,)
    return dict(domain=domain,xf=xf,xv=xv,yf=y[fi],yv=y[vi],fit_rows=fr,valid_rows=vr,
        groups=groups,legacy_groups=legacy,fit_indices=fi,valid_indices=vi,encoder=enc,
        source_hashes={str(p):sha(p) for p in src})

def pack(m): return np.concatenate([v.ravel() for v in m.coefs_+m.intercepts_])
def unpack(v,d):
    k=d*32;j=k+32
    return v[:k].reshape(d,32),v[k:j].reshape(32,1),v[j:j+32],v[j+32:j+33]
def objective(v,x,y,alpha):
    w0,w1,b0,b1=unpack(v,x.shape[1]);z=x@w0+b0;h=np.maximum(z,0);s=(h@w1+b1).ravel()
    n=len(y);loss=np.mean(np.logaddexp(0,s)-y*s)+alpha/(2*n)*(np.sum(w0*w0)+np.sum(w1*w1))
    e=(expit(s)-y)[:,None]/n; dh=(e@w1.T)*(z>0)
    grads=[x.T@dh+alpha/n*w0,h.T@e+alpha/n*w1,dh.sum(0),e.sum(0)]
    return float(loss),np.concatenate([g.ravel() for g in grads])
def set_weights(m,v,d):
    w0,w1,b0,b1=unpack(v,d);m.coefs_=[w0.copy(),w1.copy()];m.intercepts_=[b0.copy(),b1.copy()]
def metrics(y,p):
    return dict(auc=float(roc_auc_score(y,p)),logloss=float(log_loss(y,p,labels=[0,1])),
        brier=float(brier_score_loss(y,p)),r2=float(r2_score(y,p)),accuracy=float(np.mean((p>=.5)==y)),
        prediction_std=float(p.std()),prediction_min=float(p.min()),prediction_max=float(p.max()))
def gradient_selfcheck():
    r=np.random.default_rng(392);x=r.normal(size=(19,4));y=r.integers(0,2,19)
    v=r.normal(scale=.2,size=4*32+32+32+1);loss,g=objective(v,x,y,1.3)
    errs=[]
    for j in r.choice(len(v),40,replace=False):
        up=v.copy();dn=v.copy();up[j]+=1e-6;dn[j]-=1e-6
        numerical=(objective(up,x,y,1.3)[0]-objective(dn,x,y,1.3)[0])/2e-6
        errs.append(abs(numerical-g[j]))
    assert max(errs)<1e-7,max(errs)
    save(ROOT/'GRADIENT_CHECK.json',dict(max_absolute_error=max(errs),coordinates_checked=40,passed=True))

def fit_one(ds,alpha):
    domain=ds['domain'];out=ROOT/'models'/domain/f'alpha_{alpha:g}';out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists(): return json.loads((out/'RESULT.json').read_text())
    x,y=ds['xf'],ds['yf'];t=time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        m=MLPClassifier(hidden_layer_sizes=(32,),activation='relu',solver='adam',alpha=alpha,
            batch_size=len(x),max_iter=300,random_state=1000,early_stopping=False,n_iter_no_change=10**6).fit(x,y)
    initial=pack(m);oldp=m.predict_proba(ds['xv'])[:,1]
    oldloss,oldgrad=objective(initial,x,y,alpha)
    assert abs(oldloss-objective(pack(m),x,y,alpha)[0])<1e-12
    joblib.dump(m,out/'historical_300.joblib')
    np.savez_compressed(out/'historical_300.npz',weights=initial,validation_prediction=oldp,loss_curve=np.array(m.loss_curve_))
    history=[];iterations=[0]
    def cb(v):
        iterations[0]+=1
        if iterations[0]%100==0:
            loss,g=objective(v,x,y,alpha);history.append([iterations[0],loss,float(np.max(np.abs(g)))])
            if iterations[0]%1000==0: emit(stage='training',domain=domain,alpha=alpha,iteration=iterations[0],loss=loss,gradient_inf=history[-1][2])
    opts=dict(gtol=1e-6,ftol=1e-13,maxiter=20000,maxfun=50000,maxls=100,maxcor=20)
    first=minimize(objective,initial,args=(x,y,alpha),jac=True,method='L-BFGS-B',callback=cb,options=opts)
    set_weights(m,first.x,x.shape[1]);firstp=m.predict_proba(x)[:,1]
    joblib.dump(m,out/'before_continuation.joblib')
    second=minimize(objective,first.x,args=(x,y,alpha),jac=True,method='L-BFGS-B',callback=cb,
        options=dict(gtol=1e-7,ftol=1e-15,maxiter=5000,maxfun=15000,maxls=100,maxcor=20))
    set_weights(m,second.x,x.shape[1]);p=m.predict_proba(ds['xv'])[:,1];trainp=m.predict_proba(x)[:,1]
    loss,g=objective(second.x,x,y,alpha);grad=float(np.max(np.abs(g)))
    drift=float(np.max(np.abs(trainp-firstp)));lossdelta=abs(float(second.fun-first.fun))
    checks=dict(optimizer_success=bool(second.success),gradient_inf_le_1e_5=grad<=1e-5,
        continuation_prediction_max_le_0_001=drift<=.001,continuation_loss_change_le_1e_6=lossdelta<=1e-6)
    result=dict(domain=domain,alpha=alpha,n_fit=len(y),n_valid=len(ds['yv']),encoded_inputs=x.shape[1],
        historical_300=dict(metrics=metrics(ds['yv'],oldp),objective=oldloss,gradient_inf=float(np.max(np.abs(oldgrad))),warnings=[str(w.message) for w in caught]),
        objective=loss,gradient_inf=grad,checks=checks,converged=all(checks.values()),
        continuation_training_probability_max_change=drift,continuation_objective_change=lossdelta,
        first_optimizer=dict(success=bool(first.success),message=str(first.message),nit=int(first.nit),nfev=int(first.nfev),objective=float(first.fun),gradient_inf=float(np.max(np.abs(first.jac)))),
        continuation_optimizer=dict(success=bool(second.success),message=str(second.message),nit=int(second.nit),nfev=int(second.nfev)),
        metrics=metrics(ds['yv'],p),training_accuracy=float(np.mean((trainp>=.5)==y)),seconds=time.time()-t,
        source_hashes=ds['source_hashes'],protocol_sha256=sha(ROOT/'PROTOCOL.md'),script_sha256=sha(__file__))
    joblib.dump(m,out/'model.joblib')
    np.savez_compressed(out/'arrays.npz',weights=second.x,validation_prediction=p,training_prediction=trainp,training_trace=np.array(history))
    save(out/'RESULT.json',result);emit(stage='fit_complete',domain=domain,alpha=alpha,converged=result['converged'],gradient_inf=grad,drift=drift,seconds=result['seconds'])
    return result

def train():
    gradient_selfcheck();results=[]
    save(ROOT/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,versions={p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','shap','lime','joblib','threadpoolctl']}))
    for domain in ['nij','credit','adult']:
        ds=load_design(domain)
        od=ROOT/'design'/domain;od.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(od/'splits.npz',fit_indices=ds['fit_indices'],valid_indices=ds['valid_indices'],validation_target=ds['yv'])
        save(od/'ENCODING.json',dict(groups=ds['groups'],legacy_groups=ds['legacy_groups'],source_hashes=ds['source_hashes'],n_fit=len(ds['yf']),n_valid=len(ds['yv']),encoded_inputs=ds['xf'].shape[1]))
        for alpha in ALPHAS:
            results.append(fit_one(ds,alpha));save(ROOT/'TRAINING_RESULTS.json',results)
    save(ROOT/'TRAINING_STATUS.json',dict(state='COMPLETE',n_models=len(results),n_converged=sum(r['converged'] for r in results)))

if __name__=='__main__':
    with threadpool_limits(limits=1): train()
