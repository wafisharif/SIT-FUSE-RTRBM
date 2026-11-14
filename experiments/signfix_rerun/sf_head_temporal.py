"""Round B (exploratory; see PREREGISTRATION_sitfuse_pipeline.md Addendum B): same IIC head and metrics as sf_head.py, but the positive pair is the embedding of the window
shifted by K=5 frames within the same episode (no additive noise). Also a supervised logistic calibration probe (phase deciles) on the same embeddings.
env: ENC, SEED. Output: sitfuse_temporal/{ENC}_s{SEED}/result.json"""
import os, sys, json, time
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
src = open("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/experiments/signfix_rerun/sf_head.py").read().replace("\nmain()\n", "\n")
src = src.replace('OUT = f"experiments/signfix_rerun/sitfuse/{ENC}_s{SEED}"', 'OUT = f"experiments/signfix_rerun/sitfuse_temporal/{ENC}_s{SEED}"')
g = {}; exec(compile(src, "sf_head", "exec"), g)
K, NW = 5, 132  # windows per episode: 151 frames - 20 + 1
IID_loss, MultiPrototypes, NC, LAMB, LR, BS, EPOCHS = g["IID_loss"], g["MultiPrototypes"], g["NC"], g["LAMB"], g["LR"], g["BS"], g["EPOCHS"]


def train_head_t(xtr, xte, head_seed):
    torch.manual_seed(head_seed)
    head = MultiPrototypes(xtr.shape[1], NC, 1); opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0)
    valid = np.array([i for i in range(len(xtr)) if (i % NW) + K < NW]); n = len(valid); steps = EPOCHS * int(np.ceil(n / BS))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps); X = torch.as_tensor(xtr); gen = torch.Generator().manual_seed(head_seed); losses = []
    for ep in range(EPOCHS):
        perm = torch.as_tensor(valid)[torch.randperm(n, generator=gen)]; tot = 0.0
        for i in range(0, n, BS):
            idx = perm[i:i + BS]; y, y2 = X[idx], X[idx + K]
            loss = IID_loss(head(y)[0], head(y2)[0], lamb=LAMB)[0]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step(); tot += float(loss.detach())
        losses.append(tot / int(np.ceil(n / BS)))
    head.eval()
    with torch.no_grad(): pte = head(torch.as_tensor(xte))[0]; ptr = head(X)[0]
    return head, ptr.argmax(1).numpy(), pte.argmax(1).numpy(), losses


L = g["labels_and_raw"](g["SEED"]); xtr0, xte0 = g["load_emb"](g["ENC"], g["SEED"]); st = time.time()
assert len(xtr0) % NW == 0 and len(xte0) % NW == 0
mu, sd = xtr0.mean(0), xtr0.std(0) + 1e-8; xtr, xte = ((xtr0 - mu) / sd).astype(np.float32), ((xte0 - mu) / sd).astype(np.float32)
tgt = {"phase": np.digitize(L["phase_te"], np.linspace(0, 1, 11)[1:-1]), "speed": g["terc"](L["speed_tr"], L["speed_te"]), "reach_trend": g["terc"](L["reach_trend_tr"], L["reach_trend_te"])}
r = {"enc": g["ENC"], "seed": g["SEED"], "K": K}
runs = [train_head_t(xtr, xte, hs)[1:] for hs in (0, 1)]
for k, v in tgt.items(): r[f"z_nmi_{k}"] = float(np.mean([NMI(v, a[1]) for a in runs]))
r["z_usage_te"] = float(np.mean([len(np.unique(a[1])) for a in runs])); r["z_stability_ari"] = float(ARI(runs[0][1], runs[1][1])); r["z_final_loss"] = float(np.mean([a[2][-1] for a in runs]))
ptr = np.digitize(L["phase_tr"], np.linspace(0, 1, 11)[1:-1])
clf = LogisticRegression(max_iter=3000, C=1.0).fit(xtr, ptr); pr = clf.predict(xte)
r["sup_acc_phase"] = float((pr == tgt["phase"]).mean()); r["sup_nmi_phase"] = float(NMI(tgt["phase"], pr)); r["seconds"] = time.time() - st
json.dump(r, open(g["RES"] + ".tmp", "w"), indent=1); os.replace(g["RES"] + ".tmp", g["RES"])
print(f"[T {g['ENC']} s{g['SEED']}] nmi_phase={r['z_nmi_phase']:.3f} usage={r['z_usage_te']:.1f} stab={r['z_stability_ari']:.2f} sup_acc={r['sup_acc_phase']:.2f} sup_nmi={r['sup_nmi_phase']:.2f} t={r['seconds']:.0f}s", flush=True)
