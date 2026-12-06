"""Compute an independent axis while reference jobs run; atomic directory handoff."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from run_experiments import ROOT,ALPHAS,SEEDS,load_design,save
from final_explain_models import load_certified,explain_ks

def main(domain):
    dest=ROOT/'final_explanations'/domain/'alpha'
    if dest.exists():return
    folder=ROOT/'alpha_staging'/domain;folder.mkdir(parents=True,exist_ok=True)
    ds=load_design(domain);rng=np.random.default_rng(1001)
    q=rng.choice(len(ds['xv']),20,replace=False);bi=rng.choice(len(ds['xf']),8,replace=False)
    np.savez_compressed(folder/'design.npz',query_positions=q,background_positions=bi,queries=ds['xv'][q],background=ds['xf'][bi])
    save(folder/'DESIGN.json',dict(groups=ds['groups'],legacy_groups=ds['legacy_groups'],query_source_indices=ds['valid_indices'][q].tolist(),background_source_indices=ds['fit_indices'][bi].tolist(),source_hashes=ds['source_hashes']))
    for alpha in ALPHAS:
        model=load_certified(domain,alpha)
        for seed in SEEDS:explain_ks(model,ds['xv'][q],ds['xf'][bi],folder/f'alpha_{alpha:g}_seed_{seed}.npz',seed,ds['groups'])
    if not dest.exists():
        folder.rename(dest);save(ROOT/f'ALPHA_PRECOMPUTE_{domain}.json',dict(state='HANDED_OFF',n_runs=15))
    else:
        # Never write over a concurrently started final worker.
        save(ROOT/f'ALPHA_PRECOMPUTE_{domain}.json',dict(state='STAGING_RETAINED',reason='Final alpha worker started before handoff',n_runs=15))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',required=True);a=p.parse_args()
    with threadpool_limits(limits=1):main(a.domain)
