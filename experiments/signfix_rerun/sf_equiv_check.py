"""Equivalence check: my plain-torch IIC head (sf_head.py) vs the real SIT-FUSE RTDBN_DC LightningModule on identical z-scored embeddings (canon seed 1)."""
import os, sys, numpy as np, torch, pytorch_lightning as pl, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import normalized_mutual_info_score as NMI
os.environ.update(ENC="canon", SEED="1")
sys.argv=["x"]
src=open("experiments/signfix_rerun/sf_head.py").read().replace("\nmain()\n","\n").replace("if os.path.exists(RES): print(\"ALREADY_DONE\", ENC, SEED); sys.exit(0)","")
g={}; exec(compile(src,"sf_head","exec"),g)
from sit_fuse.models.deep_cluster.rtdbn_dc import RTDBN_DC
L=g["labels_and_raw"](1); xtr0,xte0=g["load_emb"]("canon",1); mu,sd=xtr0.mean(0),xtr0.std(0)+1e-8
xtr=((xtr0-mu)/sd).astype(np.float32); xte=((xte0-mu)/sd).astype(np.float32)
ph=np.digitize(L["phase_te"],np.linspace(0,1,11)[1:-1])
class Id(nn.Module):
    def forward(self,x): return x.unsqueeze(1)
class PM:  # minimal stand-in exposing what RTDBN_DC uses
    models=[Id()]; n_hidden=(64,)
res=[]
for hs in [int(os.environ.get('HS','0'))]:
    pl.seed_everything(hs)
    m=RTDBN_DC(PM(),num_classes=10,lr=1e-3,noise_stdev=0.01,lamb=3.0)
    dl=DataLoader(TensorDataset(torch.as_tensor(xtr),torch.zeros(len(xtr))),batch_size=32,shuffle=True)
    pl.Trainer(max_epochs=30,accelerator="cpu",devices=1,gradient_clip_val=1.0,logger=False,enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False).fit(m,dl,DataLoader(TensorDataset(torch.as_tensor(xtr[:64]),torch.zeros(64)),batch_size=64))
    m.eval()
    with torch.no_grad(): a=m.mlp_head(torch.as_tensor(xte))[0].argmax(1).numpy()
    res.append((NMI(ph,a),len(np.unique(a)))); print("lightning head seed",hs,res[-1],flush=True)
mine=[]
for hs in [int(os.environ.get('HS','0'))]:
    _,_,ate,_=g["train_head"](xtr,xte,hs); mine.append((NMI(ph,ate),len(np.unique(ate)))); print("mine head seed",hs,mine[-1],flush=True)
