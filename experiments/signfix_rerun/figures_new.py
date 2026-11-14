"""Figures + cluster-kinematics tables from the FINAL protocol (canon, seed FIG_SEED=1, fixed in advance; not chosen by outcome).
Uses saved trainval embeddings (float16) -> KMeans(k=10,n_init=20,random_state=seed). Outputs to experiments/signfix_rerun/final_figures/."""
import os, sys, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
REPO="/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO)
SEED=int(os.environ.get("FIG_SEED","1")); MODEL=os.environ.get("FIG_MODEL","canon"); T=20
OUT="experiments/signfix_rerun/final_figures"+("" if MODEL=="canon" else "_"+MODEL); os.makedirs(OUT,exist_ok=True)
etv=np.load(f"experiments/signfix_rerun/seeds/{MODEL}_s{SEED}/etv.npy").astype(np.float32)
files=sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(SEED); idx=np.random.permutation(len(files))
ntr=int(.7*len(files)); nv=int(.85*len(files)); trf=[files[i] for i in idx[:ntr]]; vaf=[files[i] for i in idx[ntr:nv]]
def win(d):
    n=d.shape[0]-T+1; return np.stack([d[i:i+T] for i in range(n)]).astype(np.float32)
raw=np.concatenate([win(np.load(f).astype(np.float32)) for f in trf+vaf])  # unscaled windows, same order as embeddings
assert len(raw)==len(etv),(len(raw),len(etv))
km=KMeans(10,n_init=20,random_state=SEED).fit(etv); lab=km.labels_
sil=silhouette_score(etv,lab,sample_size=5000,random_state=SEED)
# Fig 2: PCA
pca=PCA(2).fit(etv); z=pca.transform(etv)
fig,ax=plt.subplots(figsize=(5.5,4.5)); sc=ax.scatter(z[:,0],z[:,1],c=lab,cmap="tab10",s=3,alpha=.6)
ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)"); ax.set_title(f"Window embeddings, k-means k=10 (seed {SEED})")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_pca.png",dpi=200); plt.close(fig)
# Fig 4: k sweep
ks=list(range(2,21)); sils=[]; ine=[]
for k in ks:
    kk=KMeans(k,n_init=10,random_state=SEED).fit(etv); sils.append(float(silhouette_score(etv,kk.labels_,sample_size=5000,random_state=SEED))); ine.append(float(kk.inertia_))
fig,ax=plt.subplots(1,2,figsize=(9,3.4)); ax[0].plot(ks,sils,"o-"); ax[0].axvline(10,color="r",lw=1); ax[1].axvline(10,color="r",lw=1); ax[0].set_xlabel("k"); ax[0].set_ylabel("silhouette"); ax[1].plot(ks,ine,"o-"); ax[1].set_xlabel("k"); ax[1].set_ylabel("inertia")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_ksweep.png",dpi=200); plt.close(fig)
# kinematics per cluster (raw units): reach err norm, joint speed, muscle effort, tip displacement
ch=dict(reach=slice(43,46),qvel=slice(20,40),act=slice(46,80),tip=slice(40,43))
rn=np.linalg.norm(raw[:,:,ch["reach"]],axis=2); sp=np.linalg.norm(raw[:,:,ch["qvel"]],axis=2); ef=np.linalg.norm(raw[:,:,ch["act"]],axis=2); td=np.linalg.norm(raw[:,:,ch["tip"]]-raw[:,:1,ch["tip"]],axis=2)
rows=[]
for c in range(10):
    m=lab==c
    rows.append(dict(cluster=c,n=int(m.sum()),reach_err=float(rn[m].mean()),trend=float((rn[m,-1]-rn[m,0]).mean()),joint_speed=float(sp[m].mean()),muscle_effort=float(ef[m].mean()),tip_disp=float(td[m,-1].mean())))
rows.sort(key=lambda r:-r["n"])
json.dump(dict(seed=SEED,model=MODEL,tv_silhouette=float(sil),pca_var=pca.explained_variance_ratio_.tolist(),k=ks,silhouette=sils,inertia=ine,clusters=rows),open(f"{OUT}/summary.json","w"),indent=1)
# Fig 3: three largest clusters x 4 channels
top=[r["cluster"] for r in rows[:3]]; series=[rn,sp,ef,td]; names=["reach-error norm","joint-speed norm","muscle-activation norm","tip displacement"]
fig,axs=plt.subplots(3,4,figsize=(12,6.5),sharex=True); rng=np.random.RandomState(0)
for i,c in enumerate(top):
    ii=np.where(lab==c)[0]
    for j in range(4):
        for s in rng.choice(ii,8,replace=False): axs[i,j].plot(series[j][s],color="gray",alpha=.4,lw=.8)
        axs[i,j].plot(series[j][ii].mean(0),color="C3",lw=2)
        if i==0: axs[i,j].set_title(names[j],fontsize=9)
    axs[i,0].set_ylabel(f"cluster {c} (n={len(ii)})")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_examples.png",dpi=200); plt.close(fig)
# Supplement: all 10 clusters, reach-error mean trace
fig,axs=plt.subplots(2,5,figsize=(14,5),sharey=True)
for a,r in zip(axs.ravel(),rows):
    ii=np.where(lab==r["cluster"])[0]
    for s in rng.choice(ii,min(8,len(ii)),replace=False): a.plot(rn[s],color="gray",alpha=.35,lw=.7)
    a.plot(rn[ii].mean(0),color="C3",lw=2); a.set_title(f"cluster {r['cluster']} (n={r['n']})",fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/supp_all_clusters.png",dpi=200); plt.close(fig)
print("silhouette",sil,"pc",pca.explained_variance_ratio_); print(json.dumps(rows,indent=0)[:1500])
