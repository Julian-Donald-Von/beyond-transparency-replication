"""Same objective, GPU float64 L-BFGS with independent continuation stability checks."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,json,time
import joblib,numpy as np,torch
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from run_experiments import ROOT,ALPHAS,load_design,objective,pack,unpack,set_weights,metrics,save,sha,emit
torch.use_deterministic_algorithms(True)

class Objective:
    def __init__(self,ds,alpha):
        self.x=torch.as_tensor(ds['xf'],dtype=torch.float64,device='cuda');self.y=torch.as_tensor(ds['yf'][:,None],dtype=torch.float64,device='cuda')
        self.n=len(self.x);self.d=self.x.shape[1];self.alpha=alpha
    @torch.no_grad()
    def __call__(self,vector):
        v=torch.as_tensor(vector,dtype=torch.float64,device='cuda');k=self.d*32;j=k+32
        w0=v[:k].reshape(self.d,32);w1=v[k:j].reshape(32,1);b0=v[j:j+32];b1=v[j+32:j+33]
        z=self.x@w0+b0;h=torch.relu(z);s=h@w1+b1
        loss=(torch.nn.functional.softplus(s)-self.y*s).mean()+self.alpha/(2*self.n)*(w0.square().sum()+w1.square().sum())
        e=(torch.sigmoid(s)-self.y)/self.n;dh=(e@w1.T)*(z>0)
        grads=[self.x.T@dh+self.alpha/self.n*w0,h.T@e+self.alpha/self.n*w1,dh.sum(0),e.sum(0)]
        return float(loss.item()),torch.cat([g.flatten() for g in grads]).cpu().numpy()
    @torch.no_grad()
    def predict(self,vector,x):
        w0,w1,b0,b1=[torch.as_tensor(v,dtype=torch.float64,device='cuda') for v in unpack(vector,self.d)]
        tx=torch.as_tensor(x,dtype=torch.float64,device='cuda');return torch.sigmoid(torch.relu(tx@w0+b0)@w1+b1).flatten().cpu().numpy()

def refine(domain,alpha):
    ds=load_design(domain);out=ROOT/'stable_models'/domain/f'alpha_{alpha:g}';out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists():
        existing=json.loads((out/'RESULT.json').read_text())
        if existing['converged']:return existing
        attempt_count=len(existing.get('attempts',[]))
        (out/'RESULT.json').rename(out/f'FAILED_budget_{attempt_count}.json')
    prior=ROOT/'adam_models'/domain/f'alpha_{alpha:g}';m=joblib.load(prior/'model.joblib');v=pack(m);fn=Objective(ds,alpha)
    cpu_l,cpu_g=objective(v,ds['xf'],ds['yf'],alpha);gpu_l,gpu_g=fn(v)
    warm=ROOT/'converged_models'/domain/f'alpha_{alpha:g}'/'progress.npz'
    warm_source='native_adam'
    if warm.exists():
        v=np.load(warm)['weights'];warm_source=str(warm)
    initialcheck=dict(loss_error=abs(cpu_l-gpu_l),gradient_max_error=float(np.max(np.abs(cpu_g-gpu_g))))
    assert initialcheck['loss_error']<1e-10 and initialcheck['gradient_max_error']<1e-10
    attempts=[];tick=time.time()
    # Resume a completed non-accepted chunk without discarding its expensive optimization.
    if (out/'progress.npz').exists():
        v=np.load(out/'progress.npz')['weights'];attempts=json.loads((out/'ATTEMPTS.json').read_text())
    accepted=False
    for chunk in range(len(attempts),30):
        first=minimize(fn,v,jac=True,method='L-BFGS-B',options=dict(gtol=1e-6,ftol=1e-9,maxiter=5000,maxfun=20000,maxls=100,maxcor=20))
        fp=fn.predict(first.x,ds['xf']);vp=fn.predict(first.x,ds['xv'])
        second=minimize(fn,first.x,jac=True,method='L-BFGS-B',options=dict(gtol=1e-7,ftol=1e-10,maxiter=1000,maxfun=5000,maxls=100,maxcor=20))
        ft=fn.predict(second.x,ds['xf']);vt=fn.predict(second.x,ds['xv'])
        checks=dict(first_success=bool(first.success),continuation_success=bool(second.success),
            objective_change_le_1e_6=abs(float(second.fun-first.fun))<=1e-6,
            training_probability_max_le_0_001=float(np.max(np.abs(ft-fp)))<=.001,
            validation_probability_max_le_0_001=float(np.max(np.abs(vt-vp)))<=.001)
        accepted=all(checks.values());v=second.x.copy()
        rec=dict(chunk=chunk+1,accepted=accepted,checks=checks,first_message=str(first.message),continuation_message=str(second.message),
            first_iterations=int(first.nit),continuation_iterations=int(second.nit),first_nfev=int(first.nfev),continuation_nfev=int(second.nfev),
            objective_before_continuation=float(first.fun),objective=float(second.fun),objective_change=float(second.fun-first.fun),
            training_probability_max_change=float(np.max(np.abs(ft-fp))),validation_probability_max_change=float(np.max(np.abs(vt-vp))),
            gradient_inf=float(np.max(np.abs(second.jac))),seconds_this_attempt=time.time()-tick)
        attempts.append(rec);np.savez_compressed(out/'progress.npz',weights=v);save(out/'ATTEMPTS.json',attempts)
        np.savez_compressed(out/f'chunk_{chunk+1:02d}.npz',weights_before_continuation=first.x,weights_after_continuation=second.x,
            training_prediction_before=fp,training_prediction_after=ft,validation_prediction_before=vp,validation_prediction_after=vt)
        emit(stage='refinement_chunk',domain=domain,alpha=alpha,**rec)
        if accepted:break
    set_weights(m,v,ds['xf'].shape[1]);pv=m.predict_proba(ds['xv'])[:,1];pf=m.predict_proba(ds['xf'])[:,1]
    old=json.loads((prior/'RESULT.json').read_text())
    result=dict(domain=domain,alpha=alpha,converged=accepted,convergence_definition='same-objective L-BFGS termination plus tighter-restart objective/probability stability',
        objective=float(fn(v)[0]),gradient_inf=float(np.max(np.abs(fn(v)[1]))),checks=attempts[-1]['checks'],continuation=attempts[-1],attempts=attempts,
        metrics=metrics(ds['yv'],pv),historical_300=old['historical_300'],native_adam=old,n_fit=len(ds['yf']),n_valid=len(ds['yv']),encoded_inputs=ds['xf'].shape[1],
        adam_epochs=old['total_epochs'],lbfgs_iterations=sum(a['first_iterations']+a['continuation_iterations'] for a in attempts),
        warm_start_source=warm_source,source_hashes=ds['source_hashes'],protocol_sha256=sha(ROOT/'PRACTICAL_CONVERGENCE_PROTOCOL.md'),script_sha256=sha(__file__),initial_cpu_cuda_check=initialcheck)
    np.savez_compressed(out/'arrays.npz',weights=v,validation_prediction=pv,training_prediction=pf)
    joblib.dump(m,out/'model.joblib');save(out/'RESULT.json',result)
    if not accepted:raise RuntimeError(f'Convergence unresolved: {domain} alpha={alpha:g}; all attempts retained')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.pilot:refine('nij',.1);return
    results=[];failures=[]
    for domain in ['nij','credit','adult']:
        for alpha in [1.,.01,.1,10.,100.]:
            try:results.append(refine(domain,alpha))
            except RuntimeError as exc:
                failures.append(dict(domain=domain,alpha=alpha,error=str(exc)))
                emit(stage='refinement_unresolved',domain=domain,alpha=alpha,error=str(exc))
            save(ROOT/'STABLE_TRAINING_RESULTS.json',results)
            save(ROOT/'STABLE_TRAINING_STATUS.json',dict(state='RUNNING',n_models=len(results),n_converged=sum(r['converged'] for r in results),failures=failures))
    save(ROOT/'STABLE_TRAINING_STATUS.json',dict(state='COMPLETE' if not failures else 'COMPLETE_WITH_UNRESOLVED_FITS',n_models=len(results),n_converged=sum(r['converged'] for r in results),failures=failures))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
