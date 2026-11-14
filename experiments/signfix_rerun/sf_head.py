"""SIT-FUSE pipeline study (see notes/PREREGISTRATION_sitfuse_pipeline.md). One (ENCODER, SEED) run: frozen saved window embeddings ->
SIT-FUSE IIC head (identical to RTDBN_DC: MultiPrototypes + IID_loss, AdamW, OneCycleLR, grad-clip 1.0, 30 epochs, batch 32, lambda 3, noise sd 0.01)
-> hard clusters on held-out test windows -> NMI vs labels, usage, stability (two head seeds). Resumable-free (fast).
env: ENC (canon|w0|canon_wp1|gated|pca_frame|pca_win|mlp_ae|gru_ae|rawmean), SEED (encoder seed 1-10), [EPOCHS=30]
Both input variants are run: 'z' (embeddings z-scored with train statistics; primary) and 'raw' (as SIT-FUSE feeds them)."""
import os, sys, json, glob, time
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0, REPO)
sys.path.insert(0, "/sessions/gracious-tender-keller/mnt/SIT_FUSE/src")
from sit_fuse.models.deep_cluster.multi_prototypes import MultiPrototypes
from sit_fuse.losses.iid import IID_loss

ENC = os.environ["ENC"]; SEED = int(os.environ["SEED"]); EPOCHS = int(os.environ.get("EPOCHS", "30"))
NC, LAMB, NOISE, LR, BS, T = 10, 3.0, 0.01, 1e-3, 32, 20
OUT = f"experiments/signfix_rerun/sitfuse/{ENC}_s{SEED}"; os.makedirs(OUT, exist_ok=True); RES = f"{OUT}/result.json"
if os.path.exists(RES): print("ALREADY_DONE", ENC, SEED); sys.exit(0)
torch.set_num_threads(1)


def split(seed):
    files = sorted(glob.glob("data/reach_fixed_biased_100/episode_*.npy")); np.random.seed(seed); idx = np.random.permutation(len(files))
    ntr, nv = int(.7 * len(files)), int(.85 * len(files))
    return [files[i] for i in idx[:ntr]], [files[i] for i in idx[ntr:nv]], [files[i] for i in idx[nv:]]


def labels_and_raw(seed):
    cache = f"experiments/signfix_rerun/sitfuse/_labels_s{seed}.npz"
    if os.path.exists(cache): z = np.load(cache); return {k: z[k] for k in z.files}
    trf, vaf, tef = split(seed); sc = StandardScaler(); [sc.partial_fit(np.load(f).astype(np.float32)) for f in trf]
    def win(d):
        n = d.shape[0] - T + 1; return np.stack([d[i:i + T] for i in range(n)]).astype(np.float32)
    def build(fs):
        ws = [win(sc.transform(np.load(f).astype(np.float32))) for f in fs]
        return np.concatenate(ws), np.concatenate([np.linspace(0, 1, len(w)) for w in ws])
    w_tr, p_tr = build(trf); w_va, p_va = build(vaf); w_te, p_te = build(tef)
    def lab(w, p): return dict(phase=p, speed=np.abs(w[:, :, 20:40]).mean((1, 2)),
                               reach_trend=w[:, -5:, 43:46].mean((1, 2)) - w[:, :5, 43:46].mean((1, 2)))
    ltr, lva, lte = lab(w_tr, p_tr), lab(w_va, p_va), lab(w_te, p_te)
    d = {"n_tr": np.array(len(w_tr)), "n_va": np.array(len(w_va)), "rawmean_tr": w_tr.mean(1), "rawmean_va": w_va.mean(1), "rawmean_te": w_te.mean(1)}
    for k in ltr: d[f"{k}_tr"] = ltr[k]; d[f"{k}_va"] = lva[k]; d[f"{k}_te"] = lte[k]
    np.savez(cache, **d); return d


def load_emb(enc, seed):
    L = labels_and_raw(seed); ntr = int(L["n_tr"])
    if enc == "rawmean": return L["rawmean_tr"], L["rawmean_te"]
    base = {"canon": "seeds/canon_s", "w0": "seeds/w0_s", "canon_wp1": "seeds/canon_wp1_s", "gated": "seeds/gated_s"}.get(enc)
    d = f"experiments/signfix_rerun/{base}{seed}" if base else f"experiments/signfix_rerun/baselines/real/{enc}_s{seed}"
    etv = np.load(f"{d}/etv.npy").astype(np.float32); ete = np.load(f"{d}/ete.npy").astype(np.float32)
    assert len(etv) == ntr + int(L["n_va"]) and len(ete) == len(L["phase_te"]), (enc, seed, etv.shape, ete.shape)
    return etv[:ntr], ete


def train_head(xtr, xte, head_seed):
    torch.manual_seed(head_seed); rng = np.random.default_rng(head_seed)
    head = MultiPrototypes(xtr.shape[1], NC, 1); opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0)
    n = len(xtr); steps = EPOCHS * int(np.ceil(n / BS))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps); X = torch.as_tensor(xtr)
    g = torch.Generator().manual_seed(head_seed); losses = []
    for ep in range(EPOCHS):
        perm = torch.randperm(n, generator=g); tot = 0.0
        for i in range(0, n, BS):
            y = X[perm[i:i + BS]]; y2 = y + torch.from_numpy(rng.normal(0.0, NOISE, y.shape)).type(y.dtype)
            loss = IID_loss(head(y)[0], head(y2)[0], lamb=LAMB)[0]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step(); tot += float(loss)
        losses.append(tot / int(np.ceil(n / BS)))
    head.eval()
    with torch.no_grad():
        pte = head(torch.as_tensor(xte))[0]; ptr = head(X)[0]
    return head, ptr.argmax(1).numpy(), pte.argmax(1).numpy(), losses


def terc(v_tr, v):
    q = np.quantile(v_tr, [1 / 3, 2 / 3]); return np.digitize(v, q)


def main():
    L = labels_and_raw(SEED); xtr0, xte0 = load_emb(ENC, SEED); st = time.time()
    tgt = {"phase": np.digitize(L["phase_te"], np.linspace(0, 1, 11)[1:-1]), "speed": terc(L["speed_tr"], L["speed_te"]),
           "reach_trend": terc(L["reach_trend_tr"], L["reach_trend_te"])}
    r = {"enc": ENC, "seed": SEED, "epochs": EPOCHS, "n_train": len(xtr0), "n_test": len(xte0)}
    for var in ("z", "raw"):
        if var == "z": mu, sd = xtr0.mean(0), xtr0.std(0) + 1e-8; xtr, xte = ((xtr0 - mu) / sd).astype(np.float32), ((xte0 - mu) / sd).astype(np.float32)
        else: xtr, xte = xtr0.astype(np.float32), xte0.astype(np.float32)
        runs = []
        for hs in (0, 1):
            _, atr, ate, losses = train_head(xtr, xte, hs); runs.append((atr, ate, losses))
        for k, v in tgt.items(): r[f"{var}_nmi_{k}"] = float(np.mean([NMI(v, a[1]) for a in runs]))
        r[f"{var}_usage_te"] = float(np.mean([len(np.unique(a[1])) for a in runs])); r[f"{var}_usage_tr"] = float(np.mean([len(np.unique(a[0])) for a in runs]))
        r[f"{var}_stability_ari"] = float(ARI(runs[0][1], runs[1][1])); r[f"{var}_final_loss"] = float(np.mean([a[2][-1] for a in runs]))
        r[f"{var}_nmi_phase_per_head"] = [float(NMI(tgt["phase"], a[1])) for a in runs]
        km = KMeans(NC, n_init=20, random_state=SEED).fit(xtr); kt = km.predict(xte)  # reference: k-means on the same inputs
        for k, v in tgt.items(): r[f"{var}_km_nmi_{k}"] = float(NMI(v, kt))
    r["seconds"] = time.time() - st
    json.dump(r, open(RES + ".tmp", "w"), indent=1); os.replace(RES + ".tmp", RES)
    print(f"[{ENC} s{SEED}] z_nmi_phase={r['z_nmi_phase']:.3f} raw={r['raw_nmi_phase']:.3f} usage={r['z_usage_te']:.1f}/{r['raw_usage_te']:.1f} stab={r['z_stability_ari']:.2f} t={r['seconds']:.0f}s", flush=True)


main()
