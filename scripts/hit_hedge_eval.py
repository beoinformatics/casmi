"""Library hits interleaved with the model list (28 Nov): today every hit >= 0.7 comes before the
window; variants give the window's top picks slots between the hits. c1 / c2-sim and mixes as
scripts/interleave_eval.py. MRR@25, higher better.

    python scripts/hit_hedge_eval.py
"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
from unified_lib_eval import lib_scores
w = pd.read_parquet("artifacts/cache/c1_026r_windows.parquet").drop_duplicates(["qid","ik14"])
w = w[w.qid.isin(set(w[w.is_answer].qid))]
L = lib_scores(); ans_of = w[w.is_answer].groupby("qid").ik14.apply(set).to_dict()
rows=[]
for cond in ("c1","c2-sim"):
  for q,g in w.groupby("qid"):
    ans=ans_of[q]; lq=L[L.qid==q].sort_values("L",ascending=False,kind="stable")
    if cond=="c2-sim": lq=lq[~lq.ik14.isin(ans)]
    hits=lq[lq.L>=0.7]; hk=hits.ik14.tolist()
    a=[k for k in g.sort_values("final",ascending=False,kind="stable").ik14 if k not in set(hk)]
    top=float(hits.L.iloc[0]) if len(hk) else np.nan
    V={"today":hk+a}
    if hk:
      V["hit1 then window (other hits dropped below)"]=hk[:1]+a[:5]+hk[1:]+a[5:]
      V["hit1, A1, hit2, A2 ..."]=[v for p in zip(hk,a) for v in p]+hk[len(a):]+a[len(hk):]
      V["hit1, A1, A2, rest hits"]=hk[:1]+a[:2]+hk[1:]+a[2:]
      for t in (0.8,0.9):
        V[f"A1 first if top hit < {t}, then hits"]=(a[:1]+hk+a[1:]) if top<t else hk+a
    else:
      for k in ["hit1 then window (other hits dropped below)","hit1, A1, hit2, A2 ...","hit1, A1, A2, rest hits","A1 first if top hit < 0.8, then hits","A1 first if top hit < 0.9, then hits"]: V[k]=hk+a
    for v,lst in V.items():
      seen=[];[seen.append(k) for k in lst if k not in seen]
      rk=next((i+1 for i,k in enumerate(seen[:25]) if k in ans),0)
      rows.append((cond,g.split.iloc[0],v,1/rk if rk else 0.0))
r=pd.DataFrame(rows,columns=["cond","split","v","mrr"])
t=r.pivot_table(index="v",columns=["cond","split"],values="mrr",aggfunc="mean")
for n,p in (("mix 0.29",.29),("mix 0.15",.15)):
  for sp in ("np_holdout","nplib_holdout"): t[(n,sp)]=p*t[("c1",sp)]+(1-p)*t[("c2-sim",sp)]
print(t.round(3).to_string())
