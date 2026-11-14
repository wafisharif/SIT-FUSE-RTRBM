"""AUDIT T3: can the RTRBM *model class* use recurrence on the order-sensitive synthetic task when trained by EXACT maximum likelihood,
and does the repo's CD-1 training reach the same place?

Usage: python t3_exact_ml_vs_cd.py ML  <NH> <STEPS>          exact-ML BPTT (enumerates 2^NH hidden configs; closed-form Gaussian integral over v)
       python t3_exact_ml_vs_cd.py CD  <NH> <LR> [WPM]       the repo's fit() path (RTVarianceGaussianRBM, 30 epochs, sigma frozen 15, clip 1.0, batch 32)
Data: experiments/signfix_rerun/synth_data.py, noise 0.2, seed 1, T=20 windows, StandardScaler on train. Same split recipe as synth_run.py.
Outputs: one-step prediction skill (prior prediction made WITHOUT looking at v_t; both the repo's approximation and the exact RBM marginal mean),
direction (+1/-1 rotation) accuracy from the LAST hidden state and from the TIME-MEAN hidden state (what the repo's embedding uses), train and test.
"""
import sys, os, math, itertools, time, json
import numpy as np, torch, torch.nn.functional as F
REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
sys.path.insert(0, REPO + "/src"); sys.path.insert(0, REPO + "/experiments/signfix_rerun")
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from synth_data import make_dataset, NV
import round2_common as R2

MODE = sys.argv[1]; NH = int(sys.argv[2]); T = 20; NOISE = 0.2; SEED = 1
eps, dirs, theta = make_dataset(SEED, NOISE)
np.random.seed(SEED); idx = np.random.permutation(len(eps)); ntr = int(.7 * len(eps)); nva = int(.85 * len(eps))
sets = {"tr": idx[:ntr], "te": idx[nva:]}
sc = StandardScaler(); [sc.partial_fit(eps[i]) for i in sets["tr"]]
win = lambda d: np.stack([d[i:i + T] for i in range(d.shape[0] - T + 1)]).astype(np.float32)
def build(ids):
    ws = [win(sc.transform(eps[i])) for i in ids]
    return np.concatenate(ws), np.concatenate([np.full(len(w), dirs[i]) for w, i in zip(ws, ids)])
Xtr, ytr = build(sets["tr"]); Xte, yte = build(sets["te"])


def evaluate(h_seq_fn, prior_fn, tag):
    """h_seq_fn(x)-> (N,T,NH) posterior mean-field hidden; prior_fn(x)-> (N,T,NV) prior mean predictions."""
    out = {"tag": tag}
    for nm, fn in (("pred_repo_approx", prior_fn[0]), ("pred_exact_marginal", prior_fn[1])):
        if fn is None: continue
        out[nm] = R2.pred_metrics(Xte, fn(torch.as_tensor(Xte)).numpy())["pred_skill"]
    htr, hte = h_seq_fn(torch.as_tensor(Xtr)).numpy(), h_seq_fn(torch.as_tensor(Xte)).numpy()
    for nm, f in (("last", lambda h: h[:, -1]), ("mean", lambda h: h.mean(1))):
        a, b = f(htr), f(hte); mu, sd = a.mean(0), a.std(0) + 1e-8
        clf = LogisticRegression(C=1.0, max_iter=3000).fit((a - mu) / sd, ytr > 0)
        out[f"dir_{nm}_test"] = float(clf.score((b - mu) / sd, yte > 0)); out[f"dir_{nm}_train"] = float(clf.score((a - mu) / sd, ytr > 0))
    refs = R2.reference_predictors(Xtr, Xte)
    out["ref_persistence"] = R2.pred_metrics(Xte, refs["persistence"])["pred_skill"]; out["ref_ar1"] = R2.pred_metrics(Xte, refs["ar1_ridge"])["pred_skill"]
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}), flush=True)


if MODE == "ML":
    torch.manual_seed(0); torch.set_default_dtype(torch.float32)
    STEPS = int(sys.argv[3]); BS = 64
    H = torch.tensor(list(itertools.product([0., 1.], repeat=NH)))
    W = torch.nn.Parameter(torch.randn(NV, NH) * 0.05); a = torch.nn.Parameter(torch.zeros(NV)); b = torch.nn.Parameter(torch.zeros(NH))
    Wp = torch.nn.Parameter(torch.randn(NH, NH) * 0.05); h0 = torch.nn.Parameter(torch.zeros(NH)); ls = torch.nn.Parameter(torch.zeros(NV))  # log sigma
    P = [W, a, b, Wp, h0, ls]; opt = torch.optim.Adam(P, lr=0.01)
    def terms(hp):  # hp (B,NH) -> c (B,NH)
        return b + hp @ Wp.t()
    def hid(v, hp):  # exactly the repo's hidden_sampling probs (without clamp): sigmoid((v/s^2) W + c)
        s2 = torch.exp(2 * ls) + 1e-10
        return torch.sigmoid((v / s2) @ W + terms(hp))
    def nll_t(v, hp):  # -log p(v | hp), exact
        s2 = torch.exp(2 * ls) + 1e-10; c = terms(hp)
        Fv = (((v - a) ** 2) / (2 * s2)).sum(1) - F.softplus((v / s2) @ W + c).sum(1)
        Wh = H @ W.t(); quad = (((a + Wh) ** 2 - a ** 2) / (2 * s2)).sum(1)  # (2^nh,)
        logZ = torch.logsumexp(quad.unsqueeze(0) + c @ H.t(), 1) + 0.5 * torch.log(2 * math.pi * s2).sum()
        return Fv + logZ
    st = time.time()
    for it in range(STEPS):
        bidx = np.random.randint(0, len(Xtr), BS); x = torch.as_tensor(Xtr[bidx]); hp = h0.unsqueeze(0).expand(BS, -1); loss = 0.0
        for t in range(T):
            loss = loss + nll_t(x[:, t], hp).mean(); hp = hid(x[:, t], hp)
        opt.zero_grad(); (loss / T).backward(); opt.step()
        if it % 100 == 0 or it == STEPS - 1: print(f"it {it} nll/frame={loss.item() / T:.3f} t={time.time() - st:.0f}s", flush=True)
        if time.time() - st > 140: print("TIME BUDGET HIT at it", it, flush=True); break
    def hseq(x):
        with torch.no_grad():
            hp = h0.unsqueeze(0).expand(len(x), -1); out = []
            for t in range(T): hp = hid(x[:, t], hp); out.append(hp.unsqueeze(1))
            return torch.cat(out, 1)
    def prior_approx(x):
        with torch.no_grad():
            hp = h0.unsqueeze(0).expand(len(x), -1); out = []
            for t in range(T):
                out.append((torch.sigmoid(terms(hp)) @ W.t() + a).unsqueeze(1)); hp = hid(x[:, t], hp)
            return torch.cat(out, 1)
    def prior_exact(x):  # E[v_t | h_{t-1}] under the RBM marginal: a + W E[h], E[h] from the exact joint over h (v integrated out)
        with torch.no_grad():
            s2 = torch.exp(2 * ls) + 1e-10; Wh = H @ W.t(); quad = (((a + Wh) ** 2 - a ** 2) / (2 * s2)).sum(1)
            hp = h0.unsqueeze(0).expand(len(x), -1); out = []
            for t in range(T):
                p = torch.softmax(quad.unsqueeze(0) + terms(hp) @ H.t(), 1); out.append((p @ Wh + a).unsqueeze(1)); hp = hid(x[:, t], hp)
            return torch.cat(out, 1)
    print("sigma:", torch.exp(ls).mean().item(), "|W'|_F:", Wp.norm().item(), "|W|_F:", W.norm().item())
    evaluate(hseq, (prior_approx, prior_exact), f"EXACT-ML nh={NH}")
else:
    from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
    from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
    LR = float(sys.argv[3]); WPM = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    V.negative_particle = "sample"; V.grad_clip_norm = 1.0; torch.manual_seed(0)
    os.makedirs(REPO + "/experiments/audit/ckpt", exist_ok=True); CK = f"{REPO}/experiments/audit/ckpt/cd_{NH}_{LR}_{WPM}.pt"
    d = SFTemporalDataset(); p = np.random.RandomState(0).permutation(len(Xtr)); d.data_full, d.targets_full, d.seq_len, d.transform = np.ascontiguousarray(Xtr[p]), np.zeros(len(Xtr)), T, None
    if os.path.exists(CK): m, ep0 = torch.load(CK, weights_only=False)
    else:
        m = V(n_visible=NV, n_hidden=NH, learning_rate=LR); ep0 = 0
        for g in m.optimizer.param_groups:
            if any(p_ is m.W_prime for p_ in g["params"]): g["lr"] = LR * WPM
    st = time.time()
    for ep in range(ep0, 30):
        m.sigma.requires_grad_(ep >= 15); m.fit(d, batch_size=32, epochs=1); torch.save((m, ep + 1), CK + ".tmp"); os.replace(CK + ".tmp", CK)
        if time.time() - st > 135 and ep + 1 < 30: print(f"CKPT epoch {ep + 1}/30 -- rerun to continue", flush=True); sys.exit(3)
    print("sigma:", m.sigma.mean().item(), "|W'|_F:", m.W_prime.norm().item(), "|W|_F:", m.W.norm().item(), "last train mse:", m.history["mse"][-1])
    with torch.no_grad():
        x = torch.as_tensor(Xte[:500]); hp = m.h0.unsqueeze(0).expand(len(x), -1); vd, rd = [], []
        for t in range(T):
            s2 = m.sigma ** 2 + 1e-10; vd.append(F.linear(x[:, t] / s2, m.W.t())); rd.append(F.linear(hp, m.W_prime)); hp = m.hidden_sampling(x[:, t], hp)[0]
        vd, rd = torch.cat(vd), torch.cat(rd)
        print(f"drive diagnostics: std(visible drive W^T v/s^2)={vd.std().item():.3f}  std(recurrent drive W' h_prev)={rd.std().item():.3f}  ratio rec/vis={rd.std().item() / vd.std().item():.3f}", flush=True)
    evaluate(lambda x: m.forward(x).detach(), (lambda x: R2.pred_prior(m, "rnn", x), None), f"CD-1 nh={NH} lr={LR} wpm={WPM}")
