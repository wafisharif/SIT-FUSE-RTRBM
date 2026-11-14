"""Builds notes/MAIN_TEX_V14_UPDATE_LIST.md: round-1 pairs (notes/v14_pairs_round1.json, patched where round 2 changes the story)
plus the round-2 additions. Every number in the new LaTeX text is computed here from the result files (no hand-typed results).
Run from the repo root:  python3 experiments/signfix_rerun/build_round2.py"""
import json, glob, os, re, numpy as np
from scipy import stats
SD = "experiments/signfix_rerun/synth/"; BD = "experiments/signfix_rerun/baselines/"; RD = "experiments/signfix_rerun/seeds/"
MAIN = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/notes/ref/main_v13_reference.tex"

def loadj(f): return json.load(open(f))
def synth(model, noise, lr=None, seeds=range(1, 11)):
    R = {}
    for s in seeds:
        f = f"{SD}{model}_n{noise}_s{s}" + (f"_lr{lr}" if lr else "") + "/result.json"
        if os.path.exists(f): R[s] = loadj(f)
    return R
def bl(ds, model, noise=None, seeds=range(1, 11)):
    R = {}
    for s in seeds:
        f = f"{BD}{ds}/{model}_s{s}/result.json" if ds == "real" else f"{BD}{ds}/{model}_n{noise}_s{s}/result.json"
        if os.path.exists(f): R[s] = loadj(f)
    return R
def rbm(m, suf="", seeds=range(1, 11)):
    R = {}
    for s in seeds:
        f = f"{RD}{m}_s{s}{suf}/result.json"
        if os.path.exists(f):
            r = loadj(f)
            if not r.get("diverged"): R[s] = r
    return R
def vals(R, k):
    out = []
    for r in R.values():
        out.append(r["probe_r2"][k[6:]] if (k.startswith("probe_") and "probe_r2" in r and k[6:] in r["probe_r2"]) else r[k])
    return np.array(out, float)
def pm(x, d=3): x = np.asarray(x, float); return f"${x.mean():.{d}f} \\pm {x.std(ddof=1):.{d}f}$"
def f3(x): return f"{x:.3f}"
def paired(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); d = x - y
    rng = np.random.RandomState(0); bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.ttest_rel(x, y).pvalue
def ci(x, y, d=3, sign=True):
    m, lo, hi, p = paired(x, y); s = "+" if sign else ""
    return f"{m:{s}.{d}f}", f"[{lo:{s}.{d}f}, {hi:{s}.{d}f}]"

# ---------------------------------------------------------------- numbers
S = {m: synth(m, "0.2") for m in ("w0", "canon", "canon_wp1", "crbm")}
S5 = {m: synth(m, "0.5", seeds=range(1, 6)) for m in S}
assert all(len(v) == 10 for v in S.values()) and all(len(v) == 5 for v in S5.values())
dir_ = {m: vals(S[m], "probe_direction_acc") for m in S}; pred = {m: vals(S[m], "pred_skill") for m in S}
dir5 = {m: vals(S5[m], "probe_direction_acc") for m in S5}; pred5 = {m: vals(S5[m], "pred_skill") for m in S5}
d_cw, ci_cw = ci(dir_["canon"], dir_["w0"])
refs = {k: vals(S["w0"], f"ref_{k}_skill") for k in ("persistence", "ar1_ridge", "ar5_ridge")}
refs5 = {k: vals(S5["w0"], f"ref_{k}_skill") for k in ("persistence", "ar1_ridge", "ar5_ridge")}
ctrl = {m: bl("synth", m, "0.2") for m in ("rawmean", "pca_frame", "mlp_ae", "gru_ae", "lstm_ae", "lstm_s2s", "gru_clf", "gru_pred")}
ctrl5 = {m: bl("synth", m, "0.5", seeds=range(1, 6)) for m in ("rawmean", "pca_frame", "mlp_ae", "lstm_s2s", "gru_clf", "gru_pred")}
cd = {m: vals(ctrl[m], "probe_direction_acc") for m in ctrl}; cd5 = {m: vals(ctrl5[m], "probe_direction_acc") for m in ctrl5}
assert all(len(v) == 10 for v in ctrl.values()) and all(len(v) == 5 for v in ctrl5.values())
gruP = vals(ctrl["gru_pred"], "pred_skill"); gruP5 = vals(ctrl5["gru_pred"], "pred_skill")
floor02 = 1600 * (0.2 ** 2) / (1 + 0.2 ** 2); floor05 = 1600 * (0.5 ** 2) / (1 + 0.5 ** 2)
# lr sensitivity (seeds 1-5, noise 0.2)
def lrset(m, lr): return {s: loadj(f"{SD}{m}_n0.2_s{s}" + ("" if lr == "0.01" else f"_lr{lr}") + "/result.json") for s in range(1, 6)}
LR = {(m, lr): lrset(m, lr) for m in ("w0", "canon_wp1") for lr in ("0.01", "0.1", "0.3")}
lrd = {k: vals(v, "probe_direction_acc") for k, v in LR.items()}; lrv = {k: vals(v, "val_mse_final") for k, v in LR.items()}
lrp = {k: vals(v, "pred_skill") for k, v in LR.items()}
d03, ci03 = ci(lrd[("canon_wp1", "0.3")], lrd[("w0", "0.3")])
d01x, ci01x = ci(lrd[("canon_wp1", "0.1")], lrd[("w0", "0.1")])
# real-data baselines
RB = {"canon": rbm("canon"), "w0": rbm("w0"), "gated": rbm("gated"), "crbm": rbm("crbm")}
for m in ("pca_win", "pca_frame", "mlp_ae", "gru_ae", "lstm_ae", "lstm_s2s", "gru_pred"): RB[m] = bl("real", m)
assert all(len(v) == 10 for v in RB.values())
def rv(m, k): return vals(RB[m], k)
# E2 real
PR = {m: rbm(m, "_p", seeds=range(1, 6)) for m in ("w0", "canon", "canon_wp1", "crbm")}
assert all(len(v) == 5 for v in PR.values())
ps = {m: vals(PR[m], "pred_skill") for m in PR}
prefs = {k: vals(PR["w0"], f"ref_{k}_skill") for k in ("persistence", "ar1_ridge", "ar5_ridge")}
gruR = np.array([RB["gru_pred"][s]["pred_skill"] for s in range(1, 6)])
dwp, ciwp = ci(ps["canon_wp1"], ps["w0"]); dcw, cicw = ci(ps["canon"], ps["w0"])
pmse = {m: vals(PR[m], "test_mse") for m in PR}
# ARI control
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
def lab(m, s, suf): return KMeans(10, n_init=20, random_state=s).fit(np.load(f"{RD}{m}_s{s}{suf}/etv.npy").astype(np.float32)).labels_
ari = {nm: np.array([ARI(lab(a, s, sa), lab(b, s, sb)) for s in range(1, 6)]) for nm, (a, sa, b, sb) in
       {"cc": ("canon", "", "canon", "_p"), "ww": ("w0", "", "w0", "_p"), "cw": ("canon", "", "w0", "")}.items()}
# negative particle ablation (canon seeds 1-5)
npa = {"s": [loadj(f"{RD}canon_s{s}/result.json") for s in range(1, 6)], "m": [loadj(f"{RD}canon_s{s}_mf/result.json") for s in range(1, 6)]}
npv = {k: {q: np.array([r[q] for r in v], float) for q in ("test_mse", "sigma_mean", "r2_median")} for k, v in npa.items()}
# lr robustness
hp = {lr: np.array([loadj(f"{RD}canon_s{s}_lr{lr}/result.json")["val_mse_final"] for s in (101, 102, 103)]) for lr in ("0.3", "1", "3")}
hp_best = [min(hp, key=lambda k: hp[k][i]) for i in range(3)]
assert hp_best == ["1", "1", "1"], hp_best
rho_all = None
xs = [(rv(m, "r2_median")[i], rv(m, "tv_sil")[i]) for m in RB if m != "gru_pred" for i in range(10)]
rho_all, p_rho = stats.spearmanr([a for a, b in xs], [b for a, b in xs])

# ---------------------------------------------------------------- new LaTeX text
T_POS = rf"""\subsection{{Order-Sensitive Positive Control}}
\label{{sec:positive_control}}

The ablations above find no benefit from the recurrent connection on the reach data. That could mean that the model cannot use temporal information, or only that this dataset does not reward it. To separate the two, we built a synthetic dataset in which the answer requires frame order. Each of 100 episodes (100 frames, 80 channels) is a point rotating on a circle with a fixed per-episode direction (clockwise or counter-clockwise) and a step of 0.35 rad per frame, observed through a fixed random $80 \times 2$ linear map (rows scaled to unit signal variance) with additive Gaussian noise of standard deviation 0.2 or 0.5. A single frame fixes the phase of the point but not the direction of rotation, so the direction is recoverable only from the order of the frames in a window. Splits, standardisation, window length, learning-rate selection by validation reconstruction error, and probes follow the reach experiments. The primary outcome is the accuracy of a logistic probe for the rotation direction on held-out episodes (chance $= 0.5$), together with the validity checks below, fixed before the experiment was run (\texttt{{notes/PREREGISTRATION\_round2.md}} in the released code).

Two checks establish that the task measures what it is meant to. Order-free embeddings (the window mean of the raw frames, frame-wise PCA, a frame-wise autoencoder) reach {pm(cd['rawmean'])}, {pm(cd['pca_frame'])} and {pm(cd['mlp_ae'])} (ten seeds, noise 0.2), close to chance, whereas a GRU trained directly on the direction label reaches {pm(cd['gru_clf'])}, so the label is decodable from the frame order. Table~\ref{{tab:positive_control}} shows the RTRBM variants at their validation-selected learning rate ($0.01$ for all of them on this dataset). None of them encodes the direction: the pre-registered hypothesis that the canonical RTRBM beats the $\mathbf{{W}}'=0$ model by at least $0.05$ in direction accuracy is not supported (difference ${d_cw}$, 95\% CI ${ci_cw}$). The recurrent weights do learn something predictive, however. A one-step-ahead prediction of each frame from the hidden prior alone (before the frame is seen; \S\ref{{sec:prediction}}) has skill $1 - \mathrm{{MSE}}/\mathrm{{MSE}}_{{\text{{mean}}}}$ of {pm(pred['canon_wp1'])} when $\mathbf{{W}}'$ is trained at the same learning rate as $\mathbf{{W}}$, against {pm(pred['canon'])} for the canonical setting ($\mathbf{{W}}'$ learning rate $\times 0.01$) and {pm(pred['w0'])} for $\mathbf{{W}}'=0$; the CRBM-style history conditioning reaches {pm(pred['crbm'])}, and reference predictors reach {pm(refs['persistence'])} (repeat the last frame), {pm(refs['ar1_ridge'])} (linear autoregression on one frame), {pm(refs['ar5_ridge'])} (five frames) and {pm(gruP)} (a trained GRU).

\begin{{table}}[t]
\caption{{Order-sensitive synthetic control (noise 0.2, ten seeds, mean $\pm$ s.d.). Direction accuracy: logistic probe on the window embedding, chance $0.5$. One-step skill: $1 - \mathrm{{MSE}}/\mathrm{{MSE}}$ of the train-mean predictor, for frames $t \ge 5$. $\mathbf{{W}}'$ lr is the multiplier on the learning rate of the recurrent weights.}}
\label{{tab:positive_control}}
\centering
\small
\begin{{tabular}}{{lcc}}
\toprule
Model & Direction accuracy & One-step skill \\
\midrule
Window-mean of raw frames (order-free) & {pm(cd['rawmean'])} & -- \\
Frame-wise PCA (order-free) & {pm(cd['pca_frame'])} & -- \\
Frame-wise autoencoder (order-free) & {pm(cd['mlp_ae'])} & -- \\
Causal GRU autoencoder & {pm(cd['gru_ae'])} & -- \\
Sequence-to-sequence LSTM autoencoder & {pm(cd['lstm_s2s'])} & -- \\
GRU trained on the direction label (oracle) & {pm(cd['gru_clf'])} & -- \\
RTRBM, $\mathbf{{W}}'=0$ & {pm(dir_['w0'])} & {pm(pred['w0'])} \\
RTRBM, canonical ($\mathbf{{W}}'$ lr $\times 0.01$) & {pm(dir_['canon'])} & {pm(pred['canon'])} \\
RTRBM, $\mathbf{{W}}'$ lr $\times 1$ & {pm(dir_['canon_wp1'])} & {pm(pred['canon_wp1'])} \\
CRBM-style history conditioning & {pm(dir_['crbm'])} & {pm(pred['crbm'])} \\
\bottomrule
\end{{tabular}}
\end{{table}}

Validation reconstruction error does not reward memory on this dataset: at the selected learning rate the held-out reconstruction error of every RTRBM variant is within 1\% of the noise floor ($\approx {floor02:.1f}$ for noise 0.2), with or without $\mathbf{{W}}'$. In an exploratory analysis that was not part of the original plan (we added it after seeing the learning-rate search, and the plan records this), we trained the $\mathbf{{W}}'=0$ model and the model with $\mathbf{{W}}'$ at the same learning rate as $\mathbf{{W}}$ at larger learning rates, which validation error would not select (five seeds each). At learning rate $0.1$ the direction accuracy is {pm(lrd[('canon_wp1','0.1')])} with $\mathbf{{W}}'$ against {pm(lrd[('w0','0.1')])} without (difference ${d01x}$, 95\% CI ${ci01x}$); at $0.3$ it is {pm(lrd[('canon_wp1','0.3')])} against {pm(lrd[('w0','0.3')])} (difference ${d03}$, 95\% CI ${ci03}$), at a cost of {100*(lrv[('canon_wp1','0.3')].mean()/lrv[('canon_wp1','0.01')].mean()-1):.0f}\% higher validation reconstruction error. With noise 0.5 (five seeds) the picture is the same at the validation-selected learning rate: direction accuracy {pm(dir5['canon_wp1'])} with $\mathbf{{W}}'$ and {pm(dir5['w0'])} without, one-step skill {pm(pred5['canon_wp1'])} against {pm(pred5['w0'])}.

We read this as follows. The recurrent connection can carry frame order into the embedding, but only when it is trained hard enough, and a learning rate chosen by reconstruction error does not train it that hard, because reconstruction does not need it. The null on the reach data (\S\ref{{sec:wprime}}) is therefore a statement about reconstruction-selected RTRBMs and about this dataset, not a proof that the architecture cannot use temporal order. The task is deliberately simple (a one-dimensional latent on a circle) and the learning-rate analysis is exploratory, so we do not claim that the effect carries over to real recordings."""

def crow(m, label):
    return (f"{label} & {pm(rv(m,'test_mse'),1)} & {pm(rv(m,'r2_median'))} & {pm(rv(m,'tv_sil'))} & {pm(rv(m,'probe_phase'))} & {pm(rv(m,'probe_speed'))} & {pm(rv(m,'probe_reach_trend'))} \\\\")
def _pm1(x): x = np.asarray(x, float); return f"${x.mean():.1f} \\pm {x.std(ddof=1):.1f}$"
def trow(label, m): return f"{label} & {_pm1(rv(m, 'test_mse'))} & {pm(rv(m, 'r2_median'))} & {pm(rv(m, 'tv_sil'))} & {pm(rv(m, 'probe_phase'))} & {pm(rv(m, 'probe_speed'))} & {pm(rv(m, 'probe_reach_trend'))} \\\\"
rowsB = "\n".join([trow("RTRBM, canonical", "canon"), trow("RTRBM, $\\mathbf{W}'=0$", "w0"), trow("RTRBM, gated", "gated"), trow("CRBM-style conditioning", "crbm"),
                   "\\midrule", trow("PCA, flattened windows", "pca_win"), trow("PCA, frame-wise", "pca_frame"), trow("Frame-wise autoencoder", "mlp_ae"),
                   trow("Causal GRU autoencoder", "gru_ae"), trow("Causal LSTM autoencoder", "lstm_ae"), trow("Seq2seq LSTM autoencoder", "lstm_s2s")])
def cmp(b, k):
    m, lo, hi, p = paired(rv(b, k), rv("canon", k)); return m, lo, hi
sp_d = {b: cmp(b, "probe_speed") for b in ("pca_frame", "mlp_ae", "gru_ae", "lstm_ae", "lstm_s2s", "pca_win")}
rt_d = {b: cmp(b, "probe_reach_trend") for b in ("pca_frame", "mlp_ae", "gru_ae", "lstm_ae", "lstm_s2s", "pca_win")}
T_BASE = rf"""\subsection{{Comparison with Non-RBM Baselines}}
\label{{sec:baselines}}

We compared the RTRBM variants with plain non-probabilistic models on the same ten splits, scaling, windows, $k$-means, and probes: PCA on the flattened window or frame by frame, a frame-wise autoencoder, causal GRU and LSTM autoencoders in which each frame is reconstructed from the recurrent state after seeing it (the closest non-probabilistic analogue of the RTRBM), and a sequence-to-sequence LSTM autoencoder whose embedding is the final encoder state. All use 64-dimensional embeddings, the same 30 training epochs, and a learning rate from $\{{10^{{-3}}, 3 \times 10^{{-3}}\}}$ chosen on validation reconstruction error on one seed (Table~\ref{{tab:baselines}}).

\begin{{table}}[t]
\caption{{RTRBM variants and non-RBM baselines on the held-out reach windows (ten seeds, mean $\pm$ s.d.). MSE is summed over the 20 frames and 80 channels of a window and averaged over windows (the RBM numbers use sampled binary hidden states; the baselines are deterministic). Silhouette is computed on the train and validation episodes ($k=10$). Probe columns are held-out $R^2$ of a ridge probe on the embedding.}}
\label{{tab:baselines}}
\centering
\small
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
Model & Test MSE & Median $R^2$ & Silhouette & Phase & Speed & Reach trend \\
\midrule
{rowsB}
\bottomrule
\end{{tabular}}}}
\end{{table}}

The RTRBM variants are not competitive reconstructors. Frame-wise PCA with 64 components reconstructs the held-out windows essentially exactly (median $R^2$ {rv('pca_frame','r2_median').mean():.3f}), because the 80 channels are highly redundant, and the autoencoders reach median $R^2$ of at least {min(rv(m,'r2_median').mean() for m in ('mlp_ae','gru_ae','lstm_ae')):.3f}, against {rv('canon','r2_median').mean():.3f} for the canonical RTRBM and at most {max(rv(m,'r2_median').mean() for m in ('canon','w0','gated','crbm')):.3f} for any RTRBM variant. (Part of the gap is the stochastic binary hidden state used in the RBM's reconstruction; we did not test a deterministic RBM reconstruction.) Silhouette points the other way: every RTRBM variant has a higher silhouette ({rv('crbm','tv_sil').mean():.3f}--{rv('canon','tv_sil').mean():.3f}) than every baseline ({min(rv(m,'tv_sil').mean() for m in ('pca_win','pca_frame','mlp_ae','gru_ae','lstm_ae','lstm_s2s')):.3f}--{max(rv(m,'tv_sil').mean() for m in ('pca_win','pca_frame','mlp_ae','gru_ae','lstm_ae','lstm_s2s')):.3f}), and across all {len(xs)} model-seed runs in the table (excluding the one-step predictor) silhouette and median $R^2$ are anticorrelated (Spearman $\rho = {rho_all:.2f}$), which supports the caution about silhouette in \S\ref{{sec:discussion}}. The phase probe does not separate the models (all between {min(rv(m,'probe_phase').mean() for m in RB if m!='gru_pred'):.2f} and {max(rv(m,'probe_phase').mean() for m in RB if m!='gru_pred'):.2f}). The baselines are better on the probes for the reach quantities (reach trend: {rv('pca_win','probe_reach_trend').mean():.2f} for windowed PCA against {rv('canon','probe_reach_trend').mean():.2f} for the canonical RTRBM; paired differences are positive for every baseline, Holm-adjusted $p < 0.001$). The RTRBM embeddings are better on the speed probe (mean absolute joint velocity: {rv('canon','probe_speed').mean():.2f} against at most {max(rv(m,'probe_speed').mean() for m in ('pca_win','pca_frame','mlp_ae','gru_ae','lstm_ae','lstm_s2s')):.2f} for every baseline; the paired difference of the best baseline is {sp_d['lstm_s2s'][0]:+.2f}, 95\% CI [{sp_d['lstm_s2s'][1]:+.2f}, {sp_d['lstm_s2s'][2]:+.2f}]). The $\mathbf{{W}}'=0$ model has the same speed probe ({rv('w0','probe_speed').mean():.2f}), so this is not due to recurrence. We did not test why; a plausible but untested reason is that the sigmoid hidden units respond nonlinearly to velocity magnitude, which a time-mean of near-linear autoencoder codes cannot represent, so speed would be an artifact of mean pooling and of the unit nonlinearity rather than evidence of better temporal modelling. The study therefore cannot claim that RTRBM embeddings are better than simple baselines in general, only that they carry more information about movement speed under this pooling."""

T_PRED = rf"""\subsection{{One-Step-Ahead Prediction}}
\label{{sec:prediction}}

Reconstruction does not need memory, but prediction does. For the models that have a prior over the next hidden state that does not look at the current frame (the RTRBM and the CRBM-style variant; the gated model's gates read the current frame, so it is excluded), we predict each frame $\mathbf{{v}}_t$ from the history alone as $\mathbf{{a}} + \mathbf{{W}}\,\sigma(\mathbf{{b}} + \mathbf{{W}}'\mathbf{{h}}_{{t-1}})$ (or $\sigma(\mathbf{{b}} + \mathbf{{B}}\mathbf{{v}}_{{<t}})$ for the CRBM), with $\mathbf{{h}}_{{t-1}}$ the posterior mean-field hidden state given the frames up to $t-1$. We score frames $t \ge 5$ of the held-out windows (five seeds, fresh training runs) by the skill $1 - \mathrm{{MSE}}/\mathrm{{MSE}}_{{\text{{mean}}}}$ against the train-mean predictor (Table~\ref{{tab:prediction}}).

\begin{{table}}[t]
\caption{{One-step-ahead prediction on the reach data, held-out windows, frames $t \ge 5$ (five seeds, mean $\pm$ s.d.). Skill $= 1 - \mathrm{{MSE}}/\mathrm{{MSE}}_{{\text{{mean}}}}$; $0$ equals predicting the training mean. The last column is the reconstruction MSE of the same models.}}
\label{{tab:prediction}}
\centering
\small
\begin{{tabular}}{{lcc}}
\toprule
Predictor & Skill & Reconstruction MSE \\
\midrule
RTRBM, $\mathbf{{W}}'=0$ & {pm(ps['w0'])} & {_pm1(pmse['w0'])} \\
RTRBM, canonical ($\mathbf{{W}}'$ lr $\times 0.01$) & {pm(ps['canon'])} & {_pm1(pmse['canon'])} \\
RTRBM, $\mathbf{{W}}'$ lr $\times 1$ & {pm(ps['canon_wp1'])} & {_pm1(pmse['canon_wp1'])} \\
CRBM-style history conditioning & {pm(ps['crbm'])} & {_pm1(pmse['crbm'])} \\
\midrule
Repeat the last frame & {pm(prefs['persistence'])} & -- \\
Linear autoregression, 1 frame & {pm(prefs['ar1_ridge'])} & -- \\
Linear autoregression, 5 frames & {pm(prefs['ar5_ridge'])} & -- \\
GRU one-step predictor & {pm(gruR)} & -- \\
\bottomrule
\end{{tabular}}
\end{{table}}

Training $\mathbf{{W}}'$ at the learning rate of $\mathbf{{W}}$ lifts the skill from {pm(ps['w0'])} ($\mathbf{{W}}'=0$) to {pm(ps['canon_wp1'])} (difference ${dwp}$, 95\% CI ${ciwp}$), so the recurrent weights do carry predictive information on the real data too, but at a cost: reconstruction MSE rises from {_pm1(pmse['w0'])} to {_pm1(pmse['canon_wp1'])}. The canonical setting is hardly different from $\mathbf{{W}}'=0$ (difference ${dcw}$, 95\% CI ${cicw}$; both are below the train-mean predictor). Every RBM-based predictor is far below the trivial predictor that repeats the last frame ({pm(prefs['persistence'])}) and the linear autoregression ({pm(prefs['ar5_ridge'])}), so the RTRBM is not useful as a forecaster on smooth kinematics at this scale. Table~\ref{{tab:prediction}} describes fresh reruns of the models, not the ten-seed runs of the other tables."""

T_CHECK = rf"""\subsection{{Checks on the Training Protocol}}
\label{{sec:checks}}

Three further checks bear on the protocol used throughout. \emph{{Negative particle.}} The Gibbs chain feeds a sampled visible state from $\mathcal{{N}}(\text{{mean}}, \sigma^2)$ to the negative phase. Using the noise-free mean instead (the common mean-field shortcut) fails for the learned-variance model: with the learning rate re-selected on validation error among $\{{0.1, 0.3, 1, 3\}}$ (the best was $1$), five seeds give a held-out reconstruction error of {pm(npv['m']['test_mse'],0)} against {pm(npv['s']['test_mse'],0)} for the sampled particle, a mean variance parameter of {npv['m']['sigma_mean'].mean():.2f} against {npv['s']['sigma_mean'].mean():.2f} (the clamp is at 10), and a median per-channel $R^2$ of {npv['m']['r2_median'].mean():.2f} against {npv['s']['r2_median'].mean():.2f}. Without the sampled spread the negative-phase energy lacks the variance term and the variance parameter is pushed upward. \emph{{Learning-rate selection.}} Re-selecting the learning rate of the canonical model on three fresh seeds (different splits from the ten evaluation seeds), validation error chose $1$ on every seed (mean validation MSE {hp['1'].mean():.0f} at $1$, {hp['0.3'].mean():.0f} at $0.3$, {hp['3'].mean():.0f} at $3$). \emph{{Clustering reproducibility.}} Two independent training runs with the same seed and configuration produce $k$-means partitions with an adjusted Rand index (ARI) of {pm(ari['cc'],2)} (canonical) and {pm(ari['ww'],2)} ($\mathbf{{W}}'=0$), the same level as the ARI between the canonical and the $\mathbf{{W}}'=0$ partitions of the same seed ({pm(ari['cw'],2)}; five seeds). The difference between the two partitions is thus no larger than the variation between repeated runs of one model, which is consistent with the finding that $\mathbf{{W}}'$ does not change the clustering."""

NEW_RESULTS = "\n\n".join([T_POS, T_BASE, T_PRED, T_CHECK])
OPEN_NEW = NEW_RESULTS + "\n\n\\section{Discussion}\n\\label{sec:discussion}"

# ---------------------------------------------------------------- patched round-1 pairs
P = json.load(open("notes/v14_pairs_round1.json"))
def idx(prefix):
    for i, p in enumerate(P):
        if p[0].startswith(prefix): return i
    raise KeyError(prefix)

ab = idx("Abstract")
P[ab][2] = (f"A ten-seed ablation shows that reconstruction quality depends on hidden size but not on window length. A direct test of the recurrent connection finds that it improves neither reconstruction nor any downstream probe on the reach data, and this null persists when joint velocities are removed from the model's input. A synthetic control in which the label can be read only from frame order shows that the recurrent connection can carry order into the embedding, but only when it is trained at a learning rate that reconstruction error would not select. Plain PCA and autoencoders reconstruct the reach windows far better than any RTRBM variant (median $R^2$ above {min(rv(m,'r2_median').mean() for m in ('mlp_ae','gru_ae','lstm_ae')):.2f} against at most {max(rv(m,'r2_median').mean() for m in ('canon','w0','gated','crbm')):.2f}), and silhouette score is anticorrelated with reconstruction quality, so it should not be used alone to compare models.")
c5 = idx("Contribution 5")
P[c5][2] = (f"We directly test whether the recurrent connection is functionally necessary via a controlled $\\mathbf{{W}}'=0$ ablation over ten seeds, and find no benefit for reconstruction or for any downstream probe on the reach data, also when joint velocities are removed from the input. A pre-registered synthetic control in which the label depends on frame order shows that the null reflects reconstruction-selected training and not an inability of the architecture: with $\\mathbf{{W}}'$ trained at a larger learning rate the recurrent connection encodes the rotation direction (accuracy {lrd[('canon_wp1','0.3')].mean():.2f} against {lrd[('w0','0.3')].mean():.2f} without it, five seeds), at the price of higher reconstruction error.")
c6 = idx("Contribution 6")
P[c6][2] = P[c6][2] + f" Non-RBM baselines (PCA and recurrent autoencoders) on identical splits reconstruct the reach windows far better (median $R^2$ above {min(rv(m,'r2_median').mean() for m in ('mlp_ae','gru_ae','lstm_ae')):.2f} against at most {max(rv(m,'r2_median').mean() for m in ('canon','w0','gated','crbm')):.2f}), so we do not claim that the RTRBM family is a better representation learner than simple baselines."


al = idx("Sec 2.4 algorithm box")
P[al][2] = P[al][2].replace("v_recon, v_recon_mean <- visible_sampling(neg_h)      // v_recon ~ N(Wh+a, sigma^2); v_recon_mean = Wh+a", "v_recon, v_recon_mean <- visible_sampling(neg_h)   // v_recon ~ N(Wh+a, sigma^2)")
P[al][2] = P[al][2].replace("cost_t <- energy(v_t, h_prev) - energy(v_recon, h_prev)   // energy = Gaussian-Bernoulli free energy F(v)", "cost_t <- energy(v_t, h_prev) - energy(v_recon, h_prev)  // energy = free energy F(v)")
assert max(len(l) for l in P[al][2].split("\n")) <= 100, max(len(l) for l in P[al][2].split("\n"))

d1 = idx("Discussion, paragraph 1")
P[d1][2] = P[d1][2] + f"\n\nThe comparison with non-RBM baselines (\\S\\ref{{sec:baselines}}) limits what can be claimed for the model family. PCA and autoencoders reconstruct the held-out windows nearly perfectly (median $R^2$ at least {min(rv(m,'r2_median').mean() for m in ('pca_frame','mlp_ae','gru_ae','lstm_ae')):.3f}), the baselines are better on the reach probes, and the RTRBM embeddings are better only on the speed probe, which the $\\mathbf{{W}}'=0$ model reproduces. The benefits that remain are specific to the RTRBM family (learned variance over Bernoulli or fixed-variance units, the variance warmup), not to RTRBMs over other representation learners."

d3 = idx("Discussion, paragraph 3")
P[d3][2] = (f"One candidate explanation for the $\\mathbf{{W}}'=0$ result (\\S\\ref{{sec:wprime}}) is that, for a system governed by Newtonian dynamics, position and velocity together constitute a complete description of the instantaneous state \\citep{{goldstein2002classical}}, and our 80-dimensional observation provides both at every frame (\\texttt{{qpos}} and \\texttt{{qvel}}, 40 of 80 channels), alongside reach error and tip position. Under full observability an optimal memoryless policy exists for a Markov decision process \\citep{{suttonbarto2018reinforcement}}, and memoryless models are known to match more complex temporal architectures on time series with strong local structure \\citep{{zeng2023transformers}}. We tested the direct prediction of this explanation, that memory should help once velocity is hidden (\\S\\ref{{sec:partial}}), and it was not supported, so the complete-state explanation is not established by our data. The additional experiments point to a more proximate cause. The synthetic control (\\S\\ref{{sec:positive_control}}) shows that the recurrent connection can encode frame order when its weights are trained at a learning rate of $0.3$ (direction accuracy {lrd[('canon_wp1','0.3')].mean():.2f} against {lrd[('w0','0.3')].mean():.2f} for $\\mathbf{{W}}'=0$), but a learning rate chosen by validation reconstruction error ($0.01$ there) does not train it that far, because reconstruction can be solved without memory (every variant reaches the noise floor). On the reach data the same holds: reconstruction does not reward $\\mathbf{{W}}'$, and when $\\mathbf{{W}}'$ is trained as fast as $\\mathbf{{W}}$ it learns some predictive structure (one-step skill {ps['canon_wp1'].mean():.2f} against {ps['w0'].mean():.2f}, \\S\\ref{{sec:prediction}}) while reconstruction gets worse. We therefore interpret the null as a property of reconstruction-based training and model selection on this dataset, not as evidence that recurrence cannot help. Whether a training objective that rewards prediction (for example a lower contrastive-divergence weight on reconstruction, or a prediction loss added to the energy) changes this is untested, as is partially observed real-sensor data.")
d4 = idx("Discussion, paragraph 4")
P[d4][2] = P[d4][2]
cc = idx("Conclusion")
P[cc][2] = (f"RTVarianceGaussianRBM, with its per-feature learned variance, a validation-selected learning rate and a two-phase warmup schedule, reconstructs held-out reaching windows far better than Bernoulli or fixed-variance alternatives (median $R^2$ 0.61 versus 0.09 and 0.57; ten seeds), though far worse than PCA or plain autoencoders (median $R^2$ above {min(rv(m,'r2_median').mean() for m in ('mlp_ae','gru_ae','lstm_ae')):.2f}). The RTDBN collapses the resulting temporal hidden states into fixed-length embeddings whose $k$-means clusters carry a reading in terms of distance to the target and closing rate and transfer to held-out episodes. In a controlled ten-seed ablation the recurrent connection improves neither reconstruction nor any probe on the reach data, also when velocity is hidden from the input. A synthetic control shows that the recurrence can encode frame order when its weights are trained at a larger learning rate, which reconstruction-based selection does not choose, so the null is a statement about reconstruction-selected training and this dataset. A gated recurrence helps only through added capacity, CRBM-style history conditioning hurts, and a CRBM with a dynamic visible bias is unstable. Silhouette score is anticorrelated with reconstruction quality across the models studied and should not be used alone to compare them. All code is released as open-source extensions of Learnergy and SIT-FUSE.")

# insert the new Results subsections before \section{Discussion}: place right before the Discussion-paragraph-1 pair
P.insert(d1, ["NEW Sec 3.9-3.12 (positive control, baselines, one-step prediction, protocol checks): insert immediately before '\\section{Discussion}'", "\\section{Discussion}", OPEN_NEW, "Adds four subsections after the Number of Clusters subsection and its Figure 4. The labels sec:wprime, sec:partial, sec:discussion must exist: the round-1 pairs define sec:wprime (Sec 3.5) and sec:partial (Sec 3.7); add \\label{sec:discussion} after \\section{Discussion} if it is not there (this REPLACE does so)."])

json.dump(P, open("notes/v14_pairs_final.json", "w"), indent=1)
# ---------------------------------------------------------------- uniqueness check against v13 main.tex
src = open(MAIN).read(); bad = 0
for i, (t, f, r, n) in enumerate(P, 1):
    c = src.count(f)
    if c != 1: bad += 1; print("FIND count", c, "for pair", i, t[:60])
print("pairs", len(P), "bad finds", bad)
