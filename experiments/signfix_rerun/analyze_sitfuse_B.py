"""Round B analysis (exploratory): temporal-neighbour IIC pairs + supervised calibration. Writes notes/RESULTS_sitfuse_roundB.txt"""
import json, glob, os, numpy as np
from scipy import stats
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
ENCS=["canon","w0","canon_wp1","gated","pca_frame","pca_win","mlp_ae","gru_ae","rawmean"]
RB={e:{json.load(open(f))["seed"]:json.load(open(f)) for f in glob.glob(f"experiments/signfix_rerun/sitfuse_temporal/{e}_s*/result.json")} for e in ENCS}
RA={e:{json.load(open(f))["seed"]:json.load(open(f)) for f in glob.glob(f"experiments/signfix_rerun/sitfuse/{e}_s*/result.json")} for e in ENCS}
rng=np.random.default_rng(0); out=[]; P=out.append
def holm(ps):
    o=np.argsort(ps); m=len(ps); a=np.empty(m); run=0
    for k,i in enumerate(o): run=max(run,(m-k)*ps[i]); a[i]=min(1,run)
    return a
def contr(key,src):
    rows=[]
    for e in ENCS[1:]:
        ss=sorted(set(src["canon"])&set(src[e])); a=np.array([src["canon"][s][key] for s in ss]); b=np.array([src[e][s][key] for s in ss]); d=a-b
        bs=np.percentile(rng.choice(d,(20000,len(d))).mean(1),[2.5,97.5]); rows.append((e,len(ss),d.mean(),bs[0],bs[1],stats.ttest_rel(a,b).pvalue,d.mean()/(d.std(ddof=1)+1e-12)))
    adj=holm([r[5] for r in rows])
    for r,pa in zip(rows,adj): P(f"  canon - {r[0]:10} n={r[1]} d={r[2]:+.4f} CI[{r[3]:+.4f},{r[4]:+.4f}] p_t={r[5]:.4g} dz={r[6]:+.2f} holm={pa:.4g}")
P("ROUND B (EXPLORATORY): IIC head with temporal-neighbour pairs (K=5 frames), z-scored input, + supervised linear calibration on the same embeddings. 10 seeds; mean±sd.")
P(f"{'encoder':28}{'IIC-temporal NMI(phase)':>26}{'IIC-noise NMI(phase)':>24}{'sup. logistic acc':>20}{'sup. NMI':>12}{'stab ARI(T)':>14}{'usage':>8}")
for e in ENCS:
    f=lambda R,k:(np.mean([r[k] for r in R[e].values()]),np.std([r[k] for r in R[e].values()],ddof=1))
    a,b,c,d,s,u=f(RB,"z_nmi_phase"),f(RA,"z_nmi_phase"),f(RB,"sup_acc_phase"),f(RB,"sup_nmi_phase"),f(RB,"z_stability_ari"),f(RB,"z_usage_te")
    P(f"{e:28}{a[0]:>17.3f}±{a[1]:<6.3f}{b[0]:>15.3f}±{b[1]:<6.3f}{c[0]:>12.3f}±{c[1]:<5.3f}{d[0]:>6.3f}±{d[1]:<5.3f}{s[0]:>9.3f}{u[0]:>8.1f}")
for key,src,t in (("z_nmi_phase",RB,"IIC-temporal NMI vs phase"),("z_nmi_speed",RB,"IIC-temporal NMI vs speed"),("z_nmi_reach_trend",RB,"IIC-temporal NMI vs reach-trend"),("sup_nmi_phase",RB,"supervised calibration NMI vs phase")):
    P(f"\nPaired contrasts canonical minus X, {t} (Holm over 8)"); contr(key,src)
open("notes/RESULTS_sitfuse_roundB.txt","w").write("\n".join(out)); print("\n".join(out))
