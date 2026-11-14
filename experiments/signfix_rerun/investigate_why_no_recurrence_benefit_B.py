"""Root-cause investigation: why does the W'=0 ablation show no difference
from the recurrent model? Hypothesis: the task's observation vector is
already a (near-)complete Markovian state at every single timestep -- joint
positions AND velocities are both directly observed (not just position, which
would require differentiating/integrating to recover velocity), and reach
error / tip position (the literal "progress toward target" signal the
clusters organize around, per Figure 3's kinematic reading) is ALSO handed
to the model directly at every frame. If the per-frame observation already
contains what the clustering task needs, a memoryless (non-recurrent)
function of the current frame should do just as well as a history-dependent
one -- which is exactly the classical result for fully-observed MDPs (see
notes for citations). This script tests that hypothesis directly and
empirically against the real, cached embeddings/clusters already used in
the paper: does a trivial, model-free, single-frame-derived feature already
predict cluster membership almost as well as the full trained encoder does?
No training involved -- everything here is either already-cached embeddings
or raw-data arithmetic.
"""
import glob
import os
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
os.chdir(REPO)

DATA_DIR = "data/reach_fixed_biased_100"
SEQ_LEN = 20
SEED = 42
N_CLUSTERS = 10

QPOS = slice(0, 20)
QVEL = slice(20, 40)
TIP_POS = slice(40, 43)
REACH_ERR = slice(43, 46)
ACT = slice(46, 80)

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
n_train = int(len(all_files) * 0.70)
n_val = int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
val_files = [all_files[i] for i in indices[n_train:n_val]]

scaler = StandardScaler()
for fpath in train_files:
    scaler.partial_fit(np.load(fpath).astype(np.float32))


def window(data, seq_len):
    n_t, n_f = data.shape
    n_seq = n_t - seq_len + 1
    out = np.zeros((n_seq, seq_len, n_f), dtype=np.float32)
    for i in range(n_seq):
        out[i] = data[i:i + seq_len]
    return out


def build_raw_windows(files):
    all_seq = []
    for fpath in files:
        ep = scaler.transform(np.load(fpath).astype(np.float32))
        all_seq.append(window(ep, SEQ_LEN))
    return np.concatenate(all_seq, axis=0)


raw_windows = build_raw_windows(train_files + val_files)  # (N, 20, 80), StandardScaler'd
print(f"raw windows: {raw_windows.shape}", flush=True)

# ── The REAL, trained-encoder-based clustering (same as fig2/fig3, primary pipeline) ──
embeddings = np.load("experiments/signfix_rerun/dev_repo_100_B/trainval_embeddings.npy")
assert len(embeddings) == len(raw_windows)
km_real = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
real_assign = km_real.fit_predict(embeddings)
real_sil = silhouette_score(embeddings, real_assign, sample_size=5000, random_state=SEED)
print(f"REAL (trained encoder) clustering: silhouette={real_sil:.4f}", flush=True)

# ── Trivial baseline 1: k-means directly on the RAW flattened window, ──
# no model, no encoder, no recurrence at all. This is Nick's "Row 2a" baseline.
raw_flat = raw_windows.reshape(len(raw_windows), -1)  # (N, 20*80=1600)
km_raw = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
raw_assign = km_raw.fit_predict(raw_flat)
raw_sil = silhouette_score(raw_flat, raw_assign, sample_size=5000, random_state=SEED)
print(f"\nTRIVIAL BASELINE (raw flattened window, zero model): silhouette={raw_sil:.4f}", flush=True)

ari_raw = adjusted_rand_score(real_assign, raw_assign)
nmi_raw = normalized_mutual_info_score(real_assign, raw_assign)
print(f"Agreement with REAL clustering -- ARI={ari_raw:.4f}  NMI={nmi_raw:.4f}", flush=True)

# ── Trivial baseline 2: k-means on a single scalar per window -- the ──
# window-mean reach-error norm (literally one number, derived from raw data,
# zero learning of any kind). This tests whether the exact signal the paper's
# own Figure 3 narrative uses to describe the clusters (reach-progress) is
# ALREADY sufficient on its own to reproduce most of the cluster structure.
def inv(w):
    return scaler.inverse_transform(w)

reach_err_mean = np.array([
    np.linalg.norm(inv(raw_windows[i])[:, REACH_ERR], axis=-1).mean()
    for i in range(len(raw_windows))
])
km_re = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
re_assign = km_re.fit_predict(reach_err_mean.reshape(-1, 1))
ari_re = adjusted_rand_score(real_assign, re_assign)
nmi_re = normalized_mutual_info_score(real_assign, re_assign)
print(f"\nTRIVIAL BASELINE (ONE scalar: window-mean reach-error norm only):", flush=True)
print(f"Agreement with REAL clustering -- ARI={ari_re:.4f}  NMI={nmi_re:.4f}", flush=True)

# ── Direct test: does a SINGLE FRAME (no window, no pooling, no model) ──
# already carry almost all the information the 10 real clusters use?
# Use just the LAST frame of each window's qpos+qvel+reach_err+tip_pos
# (46 raw dims, no muscle channels), zero temporal aggregation of any kind.
last_frame_state = np.array([
    np.concatenate([
        inv(raw_windows[i])[-1, QPOS], inv(raw_windows[i])[-1, QVEL],
        inv(raw_windows[i])[-1, TIP_POS], inv(raw_windows[i])[-1, REACH_ERR],
    ]) for i in range(len(raw_windows))
])
scaler2 = StandardScaler()
last_frame_scaled = scaler2.fit_transform(last_frame_state)
km_lf = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
lf_assign = km_lf.fit_predict(last_frame_scaled)
lf_sil = silhouette_score(last_frame_scaled, lf_assign, sample_size=5000, random_state=SEED)
ari_lf = adjusted_rand_score(real_assign, lf_assign)
nmi_lf = normalized_mutual_info_score(real_assign, lf_assign)
print(f"\nTRIVIAL BASELINE (single LAST FRAME's qpos+qvel+tip_pos+reach_err, "
      f"NO window, NO model, NO recurrence): silhouette={lf_sil:.4f}", flush=True)
print(f"Agreement with REAL clustering -- ARI={ari_lf:.4f}  NMI={nmi_lf:.4f}", flush=True)

# ── Reference: how much do TWO INDEPENDENT REAL clusterings (different ──
# random KMeans seeds, same real embeddings) agree with each other? This is
# the "upper bound" -- how much agreement can we even expect given k-means
# itself isn't perfectly stable.
km_real2 = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=7)
real_assign2 = km_real2.fit_predict(embeddings)
ari_self = adjusted_rand_score(real_assign, real_assign2)
nmi_self = normalized_mutual_info_score(real_assign, real_assign2)
print(f"\nREFERENCE (real embeddings, two different k-means seeds, same encoder): "
      f"ARI={ari_self:.4f}  NMI={nmi_self:.4f}  (this is the best-case agreement ceiling)", flush=True)

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"{'comparison':<55} {'ARI':>8} {'NMI':>8}")
print(f"{'real vs real (different kmeans seed, ceiling)':<55} {ari_self:>8.4f} {nmi_self:>8.4f}")
print(f"{'real vs raw-flattened-window (zero model)':<55} {ari_raw:>8.4f} {nmi_raw:>8.4f}")
print(f"{'real vs single-scalar (window-mean reach-err only)':<55} {ari_re:>8.4f} {nmi_re:>8.4f}")
print(f"{'real vs single LAST FRAME (no window, no model)':<55} {ari_lf:>8.4f} {nmi_lf:>8.4f}")
print("DONE")
