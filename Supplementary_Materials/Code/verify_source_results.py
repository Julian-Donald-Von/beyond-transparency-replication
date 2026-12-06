"""Independent checks on persisted numeric results; no model refitting."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import itertools,json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss,r2_score
from threadpoolctl import threadpool_limits
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"Fitting"))
from run_experiments import ALPHAS,SEEDS,save,sha,unpack
ROOT=Path(__file__).resolve().parents[1]/"Evidence"

def predict(weights,x):
    w0,w1,b0,b1=unpack(weights,x.shape[1]);return expit((np.maximum(x@w0+b0,0)@w1+b1).ravel())

def exact_control():
    src=ROOT.parent/'Controls/finite_domain_control.json'
    if (ROOT/'controls/exact_domain_RESULT.json').exists():src=ROOT/'controls/exact_domain_RESULT.json'
    e=json.loads(src.read_text(encoding='utf-8'));domain=np.asarray(e['domain'])
    tables={(t['family'],t['lambda']):t for t in e['truth_tables']};maxerr=0.;changes=flips=blockchanges=0
    for record in e['raw_results']:
        t=tables[record['family'],record['lambda']];x=np.array(record['query'])
        for m,label in enumerate(['cube_predictions_baseline','cube_predictions_extension']):
            vals=np.array(t[label])
            for isblock,players in enumerate([[[0],[1],[2],[3]],[[0,1],[2,3]]]):
                n=len(players);v=[]
                for mask in range(2**n):
                    hybrid=domain.copy()
                    for j,cols in enumerate(players):
                        if mask&(1<<j):hybrid[:,cols]=x[cols]
                    v.append(float(np.mean(vals[(hybrid@np.array([8,4,2,1])).astype(int)])))
                phi=np.zeros(n);orders=list(itertools.permutations(range(n)))
                for order in orders:
                    mask=0
                    for j in order:
                        nxt=mask|(1<<j);phi[j]+=(v[nxt]-v[mask])/len(orders);mask=nxt
                target=record['block_player_values'][m] if isblock else record['coordinate_values'][m]
                maxerr=max(maxerr,float(np.max(np.abs(phi-target))))
        a,b=np.array(record['coordinate_values']);changes+=int((np.abs(a-b)>1e-12).sum())
        flips+=int(((a*b<0)&(np.abs(a)>1e-12)&(np.abs(b)>1e-12)).sum())
        blockchanges+=int((np.abs(a.reshape(2,2).sum(1)-b.reshape(2,2).sum(1))>1e-12).sum())
    assert maxerr<1e-12 and (changes,flips,blockchanges)==(192,32,64)
    return dict(passed=True,max_absolute_error=maxerr,coordinate_changes=changes,opposite_nonzero_signs=flips,block_sum_changes=blockchanges,
        source_sha256=sha(src),note='Exact finite-domain construction, independent of training convergence; old fitted-model results are not thereby verified.')

def main():
    report=dict(exact_control=exact_control(),models=[],explanation_runs=[],complete=False)
    allmodels=True;maxmetric=0.;maxpred=0.;maxeff=0.;maxwls=0.
    for domain in ['nij','credit','adult']:
        ypath=ROOT/'design'/domain/'splits.npz'
        if not ypath.exists():allmodels=False;continue
        y=np.load(ypath)['validation_target']
        for a in ALPHAS:
            folder=ROOT/'stable_models'/domain/f'alpha_{a:g}'
            if not (folder/'RESULT.json').exists():allmodels=False;continue
            r=json.loads((folder/'RESULT.json').read_text());z=np.load(folder/'arrays.npz');p=z['validation_prediction']
            vals=dict(auc=roc_auc_score(y,p),logloss=log_loss(y,p),brier=brier_score_loss(y,p),r2=r2_score(y,p),accuracy=np.mean((p>=.5)==y))
            err=max(abs(float(v)-r['metrics'][k]) for k,v in vals.items());maxmetric=max(maxmetric,err)
            assert err<1e-12
            assert r['converged'] and all(r['checks'].values())
            from run_experiments import load_design,objective
            ds=load_design(domain)
            last=np.load(folder/f"chunk_{r['continuation']['chunk']:02d}.npz")
            before=last['weights_before_continuation'];after=last['weights_after_continuation']
            for tag,xx in [('training',ds['xf']),('validation',ds['xv'])]:
                p_before=predict(before,xx);p_after=predict(after,xx)
                assert np.max(np.abs(p_before-last[tag+'_prediction_before']))<1e-12
                assert np.max(np.abs(p_after-last[tag+'_prediction_after']))<1e-12
                assert np.max(np.abs(p_before-p_after))<=.001+1e-12
            lb=objective(before,ds['xf'],ds['yf'],r['alpha'])[0];la=objective(after,ds['xf'],ds['yf'],r['alpha'])[0]
            assert abs(la-lb)<=1e-6+1e-12
            assert abs(la-r['objective'])<1e-10
            # Final metrics are independently recomputed; the historical budget baseline is separate.
            report['models'].append(dict(domain=domain,alpha=a,passed=True,adam_epochs=r['adam_epochs'],lbfgs_iterations=r['lbfgs_iterations'],source_result_sha256=sha(folder/'RESULT.json')))
        for axis in ['alpha','references']:
            folder=ROOT/'final_explanations'/domain/axis;design_path=folder/'design.npz'
            if not design_path.exists():continue
            design=np.load(design_path);x=design['queries']
            design_meta=json.loads((folder/'DESIGN.json').read_text())
            assert np.array_equal(x,ds['xv'][design['query_positions']])
            assert sorted(design_meta['source_hashes'].values())==sorted(ds['source_hashes'].values())
            for pfile in folder.glob('*.npz'):
                if pfile.name=='design.npz' or pfile.stem.endswith('_wls'):continue
                z=np.load(pfile);meta=json.loads(pfile.with_suffix('.json').read_text())
                assert sha(pfile)==meta['file_sha256'] and np.isfinite(z['phi']).all()
                regrouped=np.column_stack([z['phi'][:,indices].sum(axis=1) for indices in design_meta['groups'].values()])
                assert np.max(np.abs(regrouped-z['grouped']))<1e-12
                if 'expected' in z.files:
                    a=float(pfile.name.split('_')[1]) if axis=='alpha' else 1.
                    weights=np.load(ROOT/'stable_models'/domain/f'alpha_{a:g}'/'arrays.npz')['weights']
                    pred=predict(weights,x);err=float(np.max(np.abs(pred-z['prediction'])));maxpred=max(maxpred,err)
                    if axis=='alpha':background=design['background']
                    else:
                        name=pfile.name.split('_')[1]
                        positions=np.array(design_meta['references'][name]['fit_positions'])
                        assert np.array_equal(positions,design[name+'_fit_positions'])
                        background=ds['xf'][positions]
                    assert abs(float(z['expected'])-float(predict(weights,background).mean()))<1e-12
                    efficiency=float(np.max(np.abs(z['phi'].sum(1)+z['expected']-pred)));maxeff=max(maxeff,efficiency)
                    assert err<1e-12 and efficiency<1e-8
                    # Independently rebuild last-query constrained WLS from saved coalition data.
                    wd=np.load(pfile.with_name(pfile.stem+'_wls.npz'));m=wd['masks'];w=wd['weights'];delta=float((wd['fx']-wd['fnull'])[0])
                    aa=m[:,:-1]-m[:,-1,None];bb=wd['conditional_outputs']-float(wd['fnull'][0])-m[:,-1]*delta
                    coef=np.linalg.lstsq(np.sqrt(w)[:,None]*aa,np.sqrt(w)*bb,rcond=None)[0]
                    full=np.zeros(x.shape[1]);full[wd['varying_indices']]=np.r_[coef,delta-coef.sum()]
                    error=float(np.max(np.abs(full-wd['library_phi'])));maxwls=max(maxwls,error);assert error<1e-8
                report['explanation_runs'].append(dict(file=str(pfile.relative_to(ROOT)),passed=True,sha256=sha(pfile)))
    report.update(max_metric_error=maxmetric,max_prediction_reconstruction_error=maxpred,max_shap_efficiency_error=maxeff,
        max_independent_wls_error=maxwls,n_models=len(report['models']),n_explanation_runs=len(report['explanation_runs']),
        complete=allmodels and len(report['models'])==15 and len(report['explanation_runs'])==117,
        expected_explanation_runs=117,script_sha256=sha(__file__))
    # 3 domains * (5 alphas*3 seeds + 4 references*3 seeds*2 methods) = 117.
    save(ROOT.parent/'RECONSTRUCTED_SOURCE_VERIFICATION.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['models','explanation_runs']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
