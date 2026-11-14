"""Does training sigma jointly from epoch 1 (no freeze) still diverge under the corrected model? 12 epochs, sampled negative."""
import os, sys, json, glob
import numpy as np, torch
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V
V.negative_particle = os.environ.get("NEGP", "sample")
REPO="/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"; os.chdir(REPO); sys.path.insert(0,REPO)
src=open("experiments/signfix_rerun/ablation_wprime_lastreadout_B.py").read().split("def load_model")[0]
exec(src)
from sit_fuse_rtrbm.datasets.sf_temporal_dataset import SFTemporalDataset
torch.manual_seed(SEED); np.random.seed(SEED)
ds = SFTemporalDataset(torch.as_tensor(build_windows(train_files)), torch.zeros(1))  if False else None
