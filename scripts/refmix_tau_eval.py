"""Reference evidence of lp_refmix (lam 0.9 - lam 0 log-likelihood gain) down-weighted by tau, into the
LP z-term or as a separate term (28 Nov). MRR@25, higher better.

    python scripts/refmix_tau_eval.py
"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
from unified_lib_eval import final_rank, lib_scores
from lp_refmix_eval import zt
from casmi.candidates.learned import combine_scores
s=pd.read_parquet('artifacts/cache/lp_refmix.parquet')
w=pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid","ik14"])
w=w[w.qid.isin(set(w[w.is_answer].qid)&set(s.qid))]
w=w.merge(lib_scores(),on=["qid","ik14"],how="left").merge(s,on=["qid","ik14"],how="left")
w["gain"]=(w["lam0.9"]-w["lam0.0"]).fillna(0.0)
rows=[]
for cond in ("c1","c2-sim"):
  for q,g in w.groupby("qid"):
    ans=g.is_answer.to_numpy(); ik=g.ik14.to_numpy(); L=g.L.to_numpy(float).copy()
    s0=combine_scores(g.sim1.to_numpy(float),g.sim2.to_numpy(float))
    ph,fw=g.phys.to_numpy(float),g.fw.to_numpy(float); gain=g.gain.to_numpy().copy()
    top=np.flatnonzero(np.isfinite(ph)|np.isfinite(fw))
    if cond=="c2-sim": L[ans]=np.nan; gain[ans]=0.0
    for mode in ("into LP z","separate term"):
      for tau in (0.0,0.1,0.25,0.5):
        f=s0.copy()
        if len(top)>=2:
          sd=s0[top].std()
          if mode=="into LP z":
            f[top]=s0[top]+sd*zt(ph[top]+tau*gain[top])+sd*zt(fw[top])
          else:  # gain in log units, scaled by LP's within-query sd
            lsd=np.nanstd(ph[top]) or 1.0
            f[top]=s0[top]+sd*zt(ph[top])+sd*zt(fw[top])+sd*tau*gain[top]/lsd
        rk=final_rank(ik,f,L,ans)
        rows.append((cond,g.split.iloc[0],f"{mode} tau {tau}",1/rk if rk<=25 else 0.0))
r=pd.DataFrame(rows,columns=["cond","split","v","mrr"])
t=r.pivot_table(index="v",columns=["cond","split"],values="mrr",aggfunc="mean")
for n,p in (("mix 0.29",.29),("mix 0.15",.15)):
  for sp in ("np_holdout","nplib_holdout"): t[(n,sp)]=p*t[("c1",sp)]+(1-p)*t[("c2-sim",sp)]
print("MRR@25, higher better"); print(t.round(3).to_string())
