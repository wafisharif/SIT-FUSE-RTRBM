"""Non-RBM baselines for E3 (see notes/PREREGISTRATION_round2.md). Every model exposes embed(w)->(N,d) numpy and recon(w)->(N,T,NV) numpy
on standardised windows w (N,T,NV). Reconstruction targets the input (autoencoders). 'gru_pred' is a one-step predictor, not an autoencoder."""
import numpy as np, torch, torch.nn as nn
from sklearn.decomposition import PCA

D = 64  # embedding / hidden size, equal to the RBM n_hidden


class PCAWin:
    """PCA on flattened windows; embedding = scores, recon = inverse transform."""
    def __init__(self, nv, T): self.nv, self.T = nv, T
    def fit(self, trw):
        self.p = PCA(D, random_state=0).fit(trw.reshape(len(trw), -1)); return self
    def embed(self, w): return self.p.transform(w.reshape(len(w), -1))
    def recon(self, w): return self.p.inverse_transform(self.embed(w)).reshape(w.shape).astype(np.float32)


class PCAFrame:
    """Frame-wise PCA (no temporal information); embedding = time-mean of per-frame scores."""
    def __init__(self, nv, T): self.nv, self.T = nv, T
    def fit(self, trw):
        self.p = PCA(min(D, trw.shape[-1]), random_state=0).fit(trw.reshape(-1, trw.shape[-1])); return self
    def embed(self, w): return self.p.transform(w.reshape(-1, w.shape[-1])).reshape(len(w), w.shape[1], -1).mean(1)
    def recon(self, w):
        z = self.p.transform(w.reshape(-1, w.shape[-1])); return self.p.inverse_transform(z).reshape(w.shape).astype(np.float32)


class MLPAE(nn.Module):
    """Frame-wise autoencoder 80-64-80 (tanh bottleneck); embedding = time-mean of per-frame code."""
    def __init__(self, nv, T):
        super().__init__(); self.enc = nn.Linear(nv, D); self.dec = nn.Linear(D, nv)
    def codes(self, x): return torch.tanh(self.enc(x))
    def forward(self, x): z = self.codes(x); return self.dec(z), z.mean(1)


class CausalRNNAE(nn.Module):
    """Causal recurrent AE: h_t = RNN(v_{<=t}); recon_t = Linear(h_t); embedding = time-mean of h_t (non-probabilistic analogue of the RTRBM)."""
    def __init__(self, nv, T, cell="gru"):
        super().__init__(); self.rnn = (nn.GRU if cell == "gru" else nn.LSTM)(nv, D, batch_first=True); self.dec = nn.Linear(D, nv)
    def forward(self, x): hs, _ = self.rnn(x); return self.dec(hs), hs.mean(1)


class LSTMSeq2Seq(nn.Module):
    """Sequence autoencoder: encoder LSTM final hidden state (64) is the embedding; decoder LSTM unrolled T steps from the repeated code."""
    def __init__(self, nv, T):
        super().__init__(); self.T = T; self.enc = nn.LSTM(nv, D, batch_first=True); self.dec = nn.LSTM(D, D, batch_first=True); self.out = nn.Linear(D, nv)
    def forward(self, x):
        _, (hn, _) = self.enc(x); z = hn[-1]
        y, _ = self.dec(z.unsqueeze(1).expand(-1, self.T, -1)); return self.out(y), z


class GRUPred(nn.Module):
    """One-step predictor: input frame v_{t-1} -> prediction of v_t (frame 0 gets a zero input)."""
    def __init__(self, nv, T):
        super().__init__(); self.rnn = nn.GRU(nv, D, batch_first=True); self.dec = nn.Linear(D, nv)
    def forward(self, x):
        inp = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        hs, _ = self.rnn(inp); return self.dec(hs), hs.mean(1)


TORCH = {"mlp_ae": lambda nv, T: MLPAE(nv, T), "gru_ae": lambda nv, T: CausalRNNAE(nv, T, "gru"), "lstm_ae": lambda nv, T: CausalRNNAE(nv, T, "lstm"),
         "lstm_s2s": lambda nv, T: LSTMSeq2Seq(nv, T), "gru_pred": lambda nv, T: GRUPred(nv, T)}
LINEAR = {"pca_win": PCAWin, "pca_frame": PCAFrame}


class TorchWrap:
    """Adds embed/recon (numpy in/out) to a torch module."""
    def __init__(self, net): self.net = net
    def _run(self, w):
        self.net.eval(); R, E = [], []
        with torch.no_grad():
            for s in range(0, len(w), 1024):
                r, e = self.net(torch.as_tensor(w[s:s + 1024])); R.append(r); E.append(e)
        return torch.cat(R).numpy(), torch.cat(E).numpy()
    def embed(self, w): return self._run(w)[1]
    def recon(self, w): return self._run(w)[0]


def window_sse(w, r):
    """Reconstruction MSE as in RTRBM.reconstruct(): sum over time and channels per window, mean over windows."""
    return float(((w - r) ** 2).sum((1, 2)).mean())
