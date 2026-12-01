"""np-h LB fit (29 Nov): max-entropy weights over (query x condition) cells so the np-h versions reproduce their LB scores; leave-one-version-out check. Edit LB as versions land.

    python scripts/np_h_lb_fit.py
"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd, glob
from lb_query_weights import fit
LB={"023":0.315,"025":0.330,"026c":0.351,"026k":0.361}
cols={}
for v in LB:
    for f in glob.glob(f"build/np_h_out/{v}/nph_{v}_*.rr.csv"):
        cond=f.split(f"nph_{v}_")[1].replace(".rr.csv","")
        d=pd.read_csv(f).set_index("molecule_id").rr
        cols.setdefault(v,[]).append(d.rename(lambda q: f"{q}|{cond}"))
R=pd.DataFrame({v:pd.concat(c) for v,c in cols.items()}).fillna(0.0)
X=R.to_numpy(); lb=np.array(list(LB.values()))
print(f"{len(R)} cells (query x c1/c2/c2-far) x {len(LB)} versions; MRR@25 higher better")
for sub,name in ((slice(None),"all conditions"),(R.index.str.endswith("|c2-far"),"c2-far only"),(R.index.str.endswith("|c2"),"c2 only")):
    Xs=X[sub] if not isinstance(sub,slice) else X
    w=fit(Xs,lb,1.0,False); 
    print(f"\n{name}: effective cells {1/np.sum(w**2):.0f} of {len(Xs)}")
    print(pd.DataFrame({"LB":lb,"uniform":Xs.mean(0),"fitted":w@Xs},index=list(LB)).round(3).to_string())
print("\nleave-one-version-out (all conditions):")
vs=list(LB)
for j,v in enumerate(vs):
    keep=[k for k in range(len(vs)) if k!=j]
    w=fit(X,lb[keep] if False else lb[keep],1.0,False) if False else fit(X[:,keep],lb[keep],1.0,False)
    print(f"  {v}: LB {lb[j]:.3f}  predicted {w@X[:,j]:.3f}  uniform {X[:,j].mean():.3f}")
