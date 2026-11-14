"""W' diagnostics under the final protocol, on kept models (seeds 1-3, canon vs w0 _keep dirs).
Reports ||W'||/||W||, h_prev-swap sensitivity of hidden probs, ARI/NMI between canon and w0 k-means partitions (same seed),
and the share of hidden pre-activation variance attributable to the recurrent term."""
import os,sys,json,glob,numpy as np,torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
REPO="/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0,REPO)
import logging; logging.disable(logging.CRITICAL)
T=20; out=[]
for s in (1,2,3):
    d=f"experiments/signfix_rerun/seeds/"
    can=torch.load(d+f"canon_s{s}_keep/m.pt",weights_only=False); w0=torch.load(d+f"w0_s{s}_keep/m.pt",weights_only=False)
    ec=np.load(d+f"canon_s{s}_keep/etv.npy").astype(np.float32); ew=np.load(d+f"w0_s{s}_keep/etv.npy").astype(np.float32)
    lc=KMeans(10,n_init=10,random_state=s).fit_predict(ec); lw=KMeans(10,n_init=10,random_state=s).fit_predict(ew)
    # rebuild standardized test-free train windows
    from sklearn.preprocessing import StandardScaler
    files=sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(s); idx=np.random.permutation(len(files))
    trf=[files[i] for i in idx[:70]]; sc=StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in trf]
    W=np.concatenate([np.stack([x[i:i+T] for i in range(len(x)-T+1)]) for x in (sc.transform(np.load(f).astype(np.float32)) for f in trf[:20])]).astype(np.float32)
    x=torch.as_tensor(W[::5]); rng=np.random.RandomState(0)
    with torch.no_grad():
        h=can.h0.unsqueeze(0).expand(len(x),-1); dsw=[]; rec_share=[]
        for t in range(T):
            v=x[:,t,:]; p,_=can.hidden_sampling(v,h)
            perm=torch.as_tensor(rng.permutation(len(x))); p2,_=can.hidden_sampling(v,h[perm]); dsw.append((p-p2).norm(dim=1).mean().item())
            sig2=can.sigma**2+1e-6; ff=(v/sig2)@can.W; rb=h@can.W_prime.t()
            rec_share.append((rb.var()/(ff.var()+rb.var())).item()); h=p
    out.append(dict(seed=s,Wp_norm=float(can.W_prime.norm()),W_norm=float(can.W.norm()),w0_Wp_norm=float(w0.W_prime.norm()),
        swap_l2=float(np.mean(dsw)),recurrent_var_share=float(np.mean(rec_share)),ARI=float(ARI(lc,lw)),NMI=float(NMI(lc,lw))))
    print(out[-1])
json.dump(out,open("experiments/signfix_rerun/wprime_diag_final.json","w"),indent=1)
