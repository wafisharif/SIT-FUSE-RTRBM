"""Follow-up to the W'=0 ablation: tests whether a DIFFERENT readout than
mean-pooling reveals a real difference between the recurrent (canonical) and
non-recurrent (W'=0) encoders. Motivation: the mean-pool readout was shown to
be almost perfectly invariant to within-window frame order (0.12% embedding
change under scrambling), so it may be discarding whatever order-sensitive
information the recurrent connection encodes. The last-hidden-state readout
(e = h_T, the standard alternative to mean-pooling for sequence encoders) is
the most natural test: h_T is the state AFTER the full recurrent chain has
processed the window, so if recurrence matters, this readout should be where
it shows up most clearly.

No retraining: both models (canonical W' free, and the already-trained W'=0
ablation) are loaded from their existing checkpoints. Only the readout
(how hidden states become one embedding per window) changes. Same full
metric suite as every other result in this project for a fair comparison:
k=10 KMeans (n_init=20, seed=42), silhouette (sample_size=5000, seed=42),
normalized entropy, PCA variance ratio, on both trainval and test splits.

This script reports whatever it finds. It does not search over readouts
until something favorable appears -- h_T is the one well-motivated
alternative to mean pooling, decided before running anything, and the
result is reported as-is either way.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import entropy as scipy_entropy
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REPO = "/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"
sys.path.insert(0, REPO)
os.chdir(REPO)

from sit_fuse_rtrbm.temporal.rtdbn import RTDBN

DATA_DIR = "data/reach_fixed_biased_100"
SEQ_LEN = 20
N_VISIBLE = 80
N_HIDDEN = 64
N_CLUSTERS = 10
SEED = 42

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "episode_*.npy")))
np.random.seed(SEED)
indices = np.random.permutation(len(all_files))
n_train = int(len(all_files) * 0.70)
n_val = int(len(all_files) * 0.85)
train_files = [all_files[i] for i in indices[:n_train]]
val_files = [all_files[i] for i in indices[n_train:n_val]]
test_files = [all_files[i] for i in indices[n_val:]]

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


def build_windows(files):
    all_seq = []
    for fpath in files:
        ep = scaler.transform(np.load(fpath).astype(np.float32))
        all_seq.append(window(ep, SEQ_LEN))
    return np.concatenate(all_seq, axis=0)


trainval_windows = build_windows(train_files + val_files)
test_windows = build_windows(test_files)
print(f"trainval windows: {trainval_windows.shape}  test windows: {test_windows.shape}", flush=True)


def load_model(state_path, zero_wprime):
    model = RTDBN(model=("variance_gaussian",), n_visible=N_VISIBLE, n_hidden=(N_HIDDEN,),
                   steps=(1,), learning_rate=(0.001,), momentum=(0.0,), decay=(0.0,),
                   temperature=(1.0,), use_gpu=False, n_clusters=N_CLUSTERS)
    sd = torch.load(state_path, map_location="cpu", weights_only=False)
    if isinstance(sd, torch.nn.Module):
        # W'=0 checkpoint was saved as the whole model object, not a state_dict
        model = sd
    else:
        model.models[0].load_state_dict(sd)
    if zero_wprime:
        with torch.no_grad():
            model.models[0].W_prime.zero_()
        assert torch.all(model.models[0].W_prime == 0).item()
    return model.models[0]


def embed_last_hidden(m, x, batch_size=1024):
    """e = h_T (last timestep's mean-field hidden probability), the
    standard alternative to mean-pooling."""
    all_last = []
    with torch.no_grad():
        for start in range(0, x.size(0), batch_size):
            xb = x[start:start + batch_size]
            h_prev = m.h0.unsqueeze(0).expand(xb.size(0), -1)
            for t in range(xb.size(1)):
                v_t = xb[:, t, :]
                probs, _ = m.hidden_sampling(v_t, h_prev)
                h_prev = probs
            all_last.append(h_prev)
    return torch.cat(all_last, dim=0).numpy()


def evaluate(name, m, trainval_np_raw, test_np_raw):
    trainval_x = torch.as_tensor(trainval_np_raw)
    test_x = torch.as_tensor(test_np_raw)

    trainval_emb = embed_last_hidden(m, trainval_x)
    test_emb = embed_last_hidden(m, test_x)

    km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED)
    trainval_assign = km.fit_predict(trainval_emb)
    unique, counts = np.unique(trainval_assign, return_counts=True)
    probs = counts / counts.sum()
    entropy_trainval = scipy_entropy(probs) / np.log(N_CLUSTERS)
    sil_trainval = silhouette_score(trainval_emb, trainval_assign,
                                     sample_size=min(5000, len(trainval_emb)), random_state=SEED)

    pca = PCA(n_components=2)
    pca.fit_transform(trainval_emb)
    var_ratio = pca.explained_variance_ratio_

    test_assign = km.predict(test_emb)
    unique_t, counts_t = np.unique(test_assign, return_counts=True)
    probs_t = counts_t / counts_t.sum()
    entropy_test = scipy_entropy(probs_t) / np.log(N_CLUSTERS)
    sil_test = silhouette_score(test_emb, test_assign, random_state=SEED) if len(unique_t) > 1 else -1.0

    result = {
        "name": name,
        "readout": "last_hidden_state (h_T)",
        "trainval_silhouette": float(sil_trainval),
        "trainval_entropy": float(entropy_trainval),
        "trainval_n_clusters_used": int(len(unique)),
        "trainval_min_cluster_size": int(counts.min()),
        "trainval_max_cluster_size": int(counts.max()),
        "pca_var_ratio": [float(v) for v in var_ratio],
        "test_silhouette": float(sil_test),
        "test_entropy": float(entropy_test),
        "test_n_clusters_used": int(len(unique_t)),
    }
    print(f"\n=== {name} (last-hidden-state readout) ===")
    print(json.dumps(result, indent=2))
    return result


canonical = load_model("experiments/signfix_rerun/dev_repo_100_B/encoder_final_state.pt", zero_wprime=False)
wprime0 = load_model("experiments/signfix_rerun/ablation_wprime0_B/_model.pt", zero_wprime=False)  # already zeroed+frozen from training
# Re-verify the loaded W'=0 model really has W_prime == 0 (it was trained that way, confirm on load too)
assert torch.all(wprime0.W_prime == 0).item(), "Loaded W'=0 checkpoint does not have W_prime==0!"
print("Confirmed: loaded W'=0 checkpoint has W_prime exactly zero.", flush=True)

r_canonical = evaluate("CANONICAL (W' free, recurrent)", canonical, trainval_windows, test_windows)
r_wprime0 = evaluate("W'=0 (non-recurrent)", wprime0, trainval_windows, test_windows)

print("\n" + "=" * 70)
print("SIDE-BY-SIDE: last-hidden-state readout, recurrent vs non-recurrent")
print("=" * 70)
print(f"{'metric':<28} {'canonical (W free)':>20} {'W=0':>12} {'diff':>10}")
for key in ["trainval_silhouette", "trainval_entropy", "test_silhouette", "test_entropy"]:
    a, b = r_canonical[key], r_wprime0[key]
    print(f"{key:<28} {a:>20.4f} {b:>12.4f} {a-b:>10.4f}")
print(f"{'PC1 variance':<28} {r_canonical['pca_var_ratio'][0]*100:>19.2f}% "
      f"{r_wprime0['pca_var_ratio'][0]*100:>11.2f}% "
      f"{(r_canonical['pca_var_ratio'][0]-r_wprime0['pca_var_ratio'][0])*100:>9.2f}pp")

with open("experiments/signfix_rerun/ablation_wprime0_B/last_hidden_readout_comparison.json", "w") as f:
    json.dump({"canonical": r_canonical, "wprime0": r_wprime0}, f, indent=2)
print("\nSaved: experiments/signfix_rerun/ablation_wprime0_B/last_hidden_readout_comparison.json")
print("DONE")
