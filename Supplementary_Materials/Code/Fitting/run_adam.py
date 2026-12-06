"""Primary experiment: extend the original Adam training, preserve optimizer state."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import copy, json, time, warnings
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
from run_experiments import ROOT,ALPHAS,load_design,save,sha,emit,objective,pack,metrics,gradient_selfcheck

def continuation_selfcheck():
    rng=np.random.default_rng(19);x=rng.normal(size=(90,7));y=rng.integers(0,2,90)
    kw=dict(hidden_layer_sizes=(32,),activation='relu',solver='adam',alpha=1.,batch_size=90,
        random_state=1000,early_stopping=False,n_iter_no_change=10**6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');m=MLPClassifier(max_iter=300,**kw).fit(x,y);direct=MLPClassifier(max_iter=320,**kw).fit(x,y)
    t=int(m._optimizer.t)
    for _ in range(20):m.partial_fit(x,y)
    err=float(np.max(np.abs(m.predict_proba(x)-direct.predict_proba(x))))
    assert err<1e-10 and int(m._optimizer.t)==t+20
    save(ROOT/'CONTINUATION_CHECK.json',dict(passed=True,max_probability_error=err,adam_t_before=t,adam_t_after=int(m._optimizer.t)))

def fit(ds,alpha):
    d=ds['domain'];out=ROOT/'adam_models'/d/f'alpha_{alpha:g}';out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists():return json.loads((out/'RESULT.json').read_text())
    x,y=ds['xf'],ds['yf'];tick=time.time();old=ROOT/'models'/d/f'alpha_{alpha:g}'
    if (out/'checkpoint.joblib').exists():
        m=joblib.load(out/'checkpoint.joblib');oldp=np.load(out/'historical_300.npz')['validation_prediction']
    else:
        if (old/'historical_300.joblib').exists(): m=joblib.load(old/'historical_300.joblib')
        else:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always');m=MLPClassifier(hidden_layer_sizes=(32,),activation='relu',solver='adam',alpha=alpha,
                    batch_size=len(x),max_iter=300,random_state=1000,early_stopping=False,n_iter_no_change=10**6).fit(x,y)
        oldp=m.predict_proba(ds['xv'])[:,1]
        np.savez_compressed(out/'historical_300.npz',weights=pack(m),validation_prediction=oldp,loss_curve=np.array(m.loss_curve_))
        m.set_params(tol=1e-5,n_iter_no_change=100,max_iter=50000)
        # The loss history and best loss are retained; only stopping patience begins anew.
        m._no_improvement_count=0
    use_cuda=os.environ.get('BT_USE_CUDA')=='1'
    if use_cuda:
        from cuda_adam import CudaAdam,selfcheck
        selfcheck(ds,m,ROOT/'checks'/f'cuda_{d}_alpha_{alpha:g}.json')
        engine=CudaAdam(m,x,y)
        while len(engine.losses)<50000 and engine.count<=100:
            value=engine.step();epoch=len(engine.losses)
            if epoch%500==0:
                joblib.dump(engine.to_sklearn(),out/'checkpoint.joblib')
                save(out/'STATUS.json',dict(state='TRAINING',total_epochs=epoch,loss=value,adam_t=engine.t,backend='CUDA_float64',seconds_this_attempt=time.time()-tick))
                emit(stage='adam_training',domain=d,alpha=alpha,total_epochs=epoch,loss=value)
        m=engine.to_sklearn()
    else:
        while len(m.loss_curve_)<50000 and m._no_improvement_count<=100:
            m.partial_fit(x,y)
            epoch=len(m.loss_curve_)
            if epoch%500==0:
                joblib.dump(m,out/'checkpoint.joblib');save(out/'STATUS.json',dict(state='TRAINING',total_epochs=epoch,loss=float(m.loss_),adam_t=int(m._optimizer.t),seconds_this_attempt=time.time()-tick))
                emit(stage='adam_training',domain=d,alpha=alpha,total_epochs=epoch,loss=float(m.loss_))
    epochs=len(m.loss_curve_);native=bool(m._no_improvement_count>100)
    p=m.predict_proba(ds['xv'])[:,1];trainp=m.predict_proba(x)[:,1];loss,g=objective(pack(m),x,y,alpha)
    joblib.dump(m,out/'model.joblib')
    np.savez_compressed(out/'arrays.npz',weights=pack(m),validation_prediction=p,training_prediction=trainp,loss_curve=np.array(m.loss_curve_))
    # Diagnose a fixed 500 further updates on a copy; no checkpoint selection.
    more=copy.deepcopy(m);more.n_iter_no_change=10**6
    if use_cuda:
        continuation=CudaAdam(more,x,y)
        for _ in range(500):continuation.step()
        more=continuation.to_sklearn()
    else:
        for _ in range(500):more.partial_fit(x,y)
    extrap=more.predict_proba(ds['xv'])[:,1];extratrain=more.predict_proba(x)[:,1]
    extraloss,extrag=objective(pack(more),x,y,alpha)
    joblib.dump(more,out/'continuation_500.joblib')
    np.savez_compressed(out/'continuation_500.npz',validation_prediction=extrap,training_prediction=extratrain,loss_curve=np.array(more.loss_curve_))
    diag=dict(extra_epochs=500,objective_before=loss,objective_after=extraloss,objective_change=extraloss-loss,
        training_probability_max_change=float(np.max(np.abs(extratrain-trainp))),
        training_probability_mean_change=float(np.mean(np.abs(extratrain-trainp))),
        validation_probability_max_change=float(np.max(np.abs(extrap-p))),
        validation_probability_mean_change=float(np.mean(np.abs(extrap-p))),gradient_inf_after=float(np.max(np.abs(extrag))))
    result=dict(domain=d,alpha=alpha,n_fit=len(y),n_valid=len(ds['yv']),encoded_inputs=x.shape[1],total_epochs=epochs,
        converged=native,convergence_definition='sklearn Adam training-loss criterion tol=1e-5, n_iter_no_change=100',
        budget_exhausted=epochs>=50000 and not native,adam_t=int(m._optimizer.t),no_improvement_count=int(m._no_improvement_count),
        objective=loss,gradient_inf=float(np.max(np.abs(g))),metrics=metrics(ds['yv'],p),backend='CUDA_float64' if use_cuda else 'CPU_float64',
        historical_300=dict(metrics=metrics(ds['yv'],oldp)),continuation_500=diag,
        seconds_this_attempt=time.time()-tick,source_hashes=ds['source_hashes'],protocol_sha256=sha(ROOT/'ADAM_PROTOCOL.md'),script_sha256=sha(__file__))
    save(out/'RESULT.json',result);save(out/'STATUS.json',dict(state='COMPLETE',converged=native,total_epochs=epochs))
    emit(stage='adam_fit_complete',domain=d,alpha=alpha,converged=native,total_epochs=epochs,seconds=time.time()-tick)
    return result

def main():
    gradient_selfcheck();continuation_selfcheck();results=[]
    for domain in ['nij','credit','adult']:
        ds=load_design(domain);od=ROOT/'design'/domain;od.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(od/'splits.npz',fit_indices=ds['fit_indices'],valid_indices=ds['valid_indices'],validation_target=ds['yv'])
        save(od/'ENCODING.json',dict(groups=ds['groups'],legacy_groups=ds['legacy_groups'],source_hashes=ds['source_hashes']))
        # The representative fixed-reference model is trained first for each domain.
        for alpha in [1.,.01,.1,10.,100.]:
            results.append(fit(ds,alpha));save(ROOT/'ADAM_TRAINING_RESULTS.json',results)
    save(ROOT/'ADAM_TRAINING_STATUS.json',dict(state='COMPLETE',n_models=len(results),n_converged=sum(r['converged'] for r in results)))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
