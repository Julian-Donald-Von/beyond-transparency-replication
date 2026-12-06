"""Final function-stable model explanations; independent domain jobs."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import argparse,time,traceback
from threadpoolctl import threadpool_limits
from run_experiments import ROOT,ALPHAS,save,emit
from final_explain_models import reference_comparisons,model_comparisons
from final_analyze_results import performance,alpha_results,ref_results

def wait(paths):
    while not all(p.exists() for p in paths):time.sleep(3)
def main(domain):
    done=[];path=ROOT/f'FINAL_QUEUE_{domain}.json'
    wait([ROOT/'stable_models'/domain/'alpha_1'/'RESULT.json'])
    for method in ['lime','kernelshap']:
        emit(stage='final_domain_started',domain=domain,axis=method)
        reference_comparisons(domain,method);ref_results(domain,method)
        done.append(method);save(path,dict(state='RUNNING',completed=done))
    wait([ROOT/'stable_models'/domain/f'alpha_{a:g}'/'RESULT.json' for a in ALPHAS])
    performance(domain);model_comparisons(domain);alpha_results(domain)
    done.append('alpha');save(path,dict(state='COMPLETE',completed=done))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=['nij','credit','adult']);a=p.parse_args()
    try:
        with threadpool_limits(limits=1):main(a.domain)
    except BaseException:
        save(ROOT/f'FINAL_QUEUE_{a.domain}_FAILURE.json',dict(traceback=traceback.format_exc()));raise
