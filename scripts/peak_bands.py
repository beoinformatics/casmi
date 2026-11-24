"""Where does the truth-vs-best-isomer log-likelihood gap come from? Per measured peak, by
intensity band (share of the spectrum's measured intensity). w256 gate pairs."""
import glob, pickle, numpy as np, pandas as pd
EPS = 1e-3
ans = pd.read_parquet("artifacts/cmp/count_var.parquet", columns=["qid","split","ik14","is_answer"])
g = pd.read_parquet("build/gate_w256s.parquet", columns=["qid","ik14","skipped","curve_ll"])
g = g[~g.skipped.astype(bool)].merge(ans, on=["qid","ik14"])
BANDS = [(0.10, 1.01, "large  >10%"), (0.01, 0.10, "mid   1-10%"), (0.001, 0.01, "small 0.1-1%"), (0, 0.001, "noise <0.1%")]
rows = []
for f in sorted(glob.glob("artifacts/cmp/pairs_w256/*.pkl")):
    qid = f.split("/")[-1][:-4]
    q = g[g.qid == qid]
    if not q.is_answer.any() or (~q.is_answer).sum() == 0: continue
    t = q[q.is_answer].ik14.iloc[0]
    rank = 1 + (q.curve_ll > q[q.is_answer].curve_ll.max()).sum()
    d = q[~q.is_answer].sort_values("curve_ll").ik14.iloc[-1]
    P = pickle.load(open(f, "rb"))["pairs"]
    if t not in P or d not in P: continue
    for st, sd in zip(P[t], P[d]):
        ot, pt = st; od, pd_ = sd
        m = ot > 0; md = od > 0
        if m.sum() == 0 or m.sum() != md.sum(): continue
        o = ot[m]; q_ = o / o.sum()
        lt = np.log(np.maximum(pt[m] / pt.sum(), EPS)); ld = np.log(np.maximum(pd_[md] / pd_.sum(), EPS))
        for lo, hi, name in BANDS:
            b = (q_ >= lo) & (q_ < hi)
            rows.append(dict(qid=qid, split=q.split.iloc[0], rank=rank, band=name, n=int(b.sum()), share=q_[b].sum(),
                             ll_t=(q_[b]*lt[b]).sum(), gap=(q_[b]*(lt[b]-ld[b])).sum(),
                             floored_t=(q_[b]*(lt[b] <= np.log(EPS)+1e-9)).sum(),
                             floored_d=(q_[b]*(ld[b] <= np.log(EPS)+1e-9)).sum()))
r = pd.DataFrame(rows)
s = r.groupby(["qid","band"]).mean(numeric_only=True).reset_index()  # mean over spectra
s = s.merge(r[["qid","split"]].drop_duplicates(), on="qid")
def tab(x, title):
    a = x.groupby("band").agg(peaks=("n","mean"), share=("share","mean"), ll_truth=("ll_t","mean"),
        gap=("gap","mean"), gap_pos=("gap", lambda v: (v > 0).mean()), floored_truth=("floored_t","mean"), floored_iso=("floored_d","mean"))
    a = a.reindex([b[2] for b in BANDS])
    print(f"\n{title}  (n={x.qid.nunique()} queries)"); print(a.to_string(float_format="%.3f"))
    print("total gap %.3f, total truth log-lik %.3f" % (x.groupby("qid").gap.sum().mean(), x.groupby("qid").ll_t.sum().mean()))
tab(s, "all")
for sp in ["np_holdout","nplib_holdout"]: tab(s[s.split==sp], sp)
tab(s[s["rank"]==1], "truth ranked 1"); tab(s[s["rank"]>1], "truth not ranked 1")
