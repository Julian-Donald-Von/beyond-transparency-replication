"""Float64 CUDA implementation of sklearn's full-batch Adam update equations."""
from __future__ import annotations
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import math,time,copy
import numpy as np
import torch
from run_experiments import ROOT,save,emit
torch.use_deterministic_algorithms(True)

class CudaAdam:
    def __init__(self,model,x,y):
        self.model=model;self.x=torch.as_tensor(x,dtype=torch.float64,device='cuda');self.y=torch.as_tensor(y[:,None],dtype=torch.float64,device='cuda')
        self.params=[torch.as_tensor(v.copy(),dtype=torch.float64,device='cuda') for v in model.coefs_+model.intercepts_]
        self.ms=[torch.as_tensor(v.copy(),dtype=torch.float64,device='cuda') for v in model._optimizer.ms]
        self.vs=[torch.as_tensor(v.copy(),dtype=torch.float64,device='cuda') for v in model._optimizer.vs]
        self.t=int(model._optimizer.t);self.n=len(y);self.alpha=model.alpha
        self.losses=list(model.loss_curve_);self.best=float(model.best_loss_);self.count=int(model._no_improvement_count)
        self.tol=float(model.tol)
    @torch.no_grad()
    def step(self):
        w0,w1,b0,b1=self.params;x,y=self.x,self.y
        h=torch.relu(x@w0+b0);p=torch.sigmoid(h@w1+b1)
        c=torch.clamp(p,min=np.finfo(float).eps,max=1-np.finfo(float).eps)
        loss=(-(y*torch.log(c)+(1-y)*torch.log1p(-c))).mean()+self.alpha/(2*self.n)*(w0.square().sum()+w1.square().sum())
        e=(p-y)/self.n;dh=(e@w1.T)*(h>0)
        grads=[x.T@dh+self.alpha/self.n*w0,h.T@e+self.alpha/self.n*w1,dh.sum(0),e.sum(0)]
        self.t+=1;lr=self.model.learning_rate_init*math.sqrt(1-self.model.beta_2**self.t)/(1-self.model.beta_1**self.t)
        for i,g in enumerate(grads):
            self.ms[i].mul_(self.model.beta_1).add_(g,alpha=1-self.model.beta_1)
            self.vs[i].mul_(self.model.beta_2).addcmul_(g,g,value=1-self.model.beta_2)
            self.params[i].addcdiv_(self.ms[i],self.vs[i].sqrt().add_(self.model.epsilon),value=-lr)
        value=float(loss.item());self.losses.append(value)
        self.count=self.count+1 if value>self.best-self.tol else 0
        self.best=min(self.best,value)
        return value
    def to_sklearn(self):
        m=copy.deepcopy(self.model)
        m.coefs_=[p.cpu().numpy().copy() for p in self.params[:2]];m.intercepts_=[p.cpu().numpy().copy() for p in self.params[2:]]
        m._optimizer.ms=[p.cpu().numpy().copy() for p in self.ms];m._optimizer.vs=[p.cpu().numpy().copy() for p in self.vs]
        m._optimizer.t=self.t;m._optimizer.learning_rate=m.learning_rate_init*math.sqrt(1-m.beta_2**self.t)/(1-m.beta_1**self.t)
        m.loss_curve_=list(self.losses);m.best_loss_=self.best;m.loss_=self.losses[-1];m._no_improvement_count=self.count
        m.t_=len(self.x)*len(self.losses);m.n_iter_=1
        return m

def selfcheck(ds,model,report_path=None):
    cpu=copy.deepcopy(model);gpu=CudaAdam(model,ds['xf'],ds['yf']);t=time.time()
    for _ in range(20):cpu.partial_fit(ds['xf'],ds['yf']);gpu.step()
    restored=gpu.to_sklearn()
    err=float(np.max(np.abs(cpu.predict_proba(ds['xv'])-restored.predict_proba(ds['xv']))))
    loss_err=float(np.max(np.abs(np.array(cpu.loss_curve_[-20:])-np.array(restored.loss_curve_[-20:]))))
    assert err<1e-10 and loss_err<1e-10,(err,loss_err)
    torch.cuda.synchronize();t=time.time()
    for _ in range(100):gpu.step()
    torch.cuda.synchronize();seconds=time.time()-t
    r=dict(passed=True,device=torch.cuda.get_device_name(0),dtype='float64',probability_error_20_steps=err,
        loss_error_20_steps=loss_err,seconds_100_cuda_steps=seconds,torch_version=torch.__version__,free_gpu_bytes=torch.cuda.mem_get_info()[0])
    save(report_path or ROOT/'CUDA_CONTINUATION_CHECK.json',r);emit(stage='cuda_selfcheck',domain=ds['domain'],alpha=model.alpha,**r)

if __name__=='__main__':
    import joblib
    from run_experiments import load_design
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        ds=load_design('nij');model=joblib.load(ROOT/'adam_models/nij/alpha_1/checkpoint.joblib');selfcheck(ds,model)
