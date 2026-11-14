"""W' diagnostics (norms, h_prev sensitivity, ARI/NMI recurrent vs W'=0, linear R^2) for the corrected (sampled-negative) models.
Recreates scratch numbers previously reported in the paper (script was not saved)."""
import os, sys, json, glob
import numpy as np, torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from sklearn.linear_model import LinearRegression
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO)
sys.argv=["x"]
src = open("experiments/signfix_rerun/ablation_wprime_lastreadout_B.py").read().split("def embed_last_hidden")[0]
exec(src)
D="experiments/signfix_rerun/"
can = load_model(D+"dev_repo_100_B/encoder_final_state.pt", False)
w0 = load_model(D+"ablation_wprime0_B/_model.pt", False)
print("||W'||_F", float(can.W_prime.norm()), "||W||_F", float(can.W.norm()), "sigma mean", float(can.sigma.mean()))
x = torch.as_tensor(trainval_windows)
# sensitivity: same frame, h_prev actual vs h_prev from a randomly paired other sample
rng = np.random.RandomState(0)
with torch.no_grad():
    hs=[]; h = can.h0.unsqueeze(0).expand(x.size(0),-1)
    d=[]
    for t in range(x.size(1)):
        v=x[:,t,:]; p,_=can.hidden_sampling(v,h)
        perm=torch.as_tensor(rng.permutation(x.size(0)))
        p2,_=can.hidden_sampling(v,h[perm])
        d.append((p-p2).norm(dim=1).mean().item()); h=p
print("mean l2 diff (h_prev swapped w/ other sample's):", float(np.mean(d)))
npz = {k:np.load(D+f"{k}/trainval_embeddings.npy") if os.path.exists(D+f"{k}/trainval_embeddings.npy") else None for k in ["dev_repo_100_B","ablation_wprime0_B"]}
e1=npz["dev_repo_100_B"]; e2=npz["ablation_wprime0_B"]
print("w0 emb present:", e2 is not None)
if e2 is None:
    with torch.no_grad():
        def emb(m):
            out=[]
            for s in range(0,x.size(0),1024):
                xb=x[s:s+1024]; h=m.h0.unsqueeze(0).expand(xb.size(0),-1); acc=0
                for t in range(xb.size(1)):
                    p,_=m.hidden_sampling(xb[:,t,:],h); acc=acc+p; h=p
                out.append(acc/xb.size(1))
            return torch.cat(out).numpy()
        e2=emb(w0); e1c=emb(can); print("emb check vs saved canonical max abs diff", float(np.abs(e1c-e1).max()))
a=KMeans(10,n_init=20,random_state=42).fit_predict(e1); b=KMeans(10,n_init=20,random_state=42).fit_predict(e2)
c=KMeans(10,n_init=20,random_state=7).fit_predict(e1)
print("ARI",ARI(a,b),"NMI",NMI(a,b),"ceiling ARI",ARI(a,c),"NMI",NMI(a,c))
print("linear R2 (W'=0 emb -> canonical emb):", LinearRegression().fit(e2,e1).score(e2,e1))
