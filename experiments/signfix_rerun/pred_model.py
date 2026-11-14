"""Study H model: RTVarianceGaussianRBM + one-step-ahead prediction loss (experiment-side subclass; library is NOT modified).
loss = CD cost_t + LAM * mean_batch sum_i (v_t,i - vhat_t,i)^2 ,  vhat_t = a + W sigmoid(b + W' h_{t-1})  (prior prediction, does not look at v_t; same as round2_common.pred_prior).
Gradient flows through h_{t-1} (BPTT) into W, a, b, W', h0, and (via h_{t-1}) W, sigma.
markov=True: the carried state is h_{t-1} = sigmoid(W^T v_{t-1}/s^2 + b) (NO W' h_{t-2} term), so the prior sees only the previous FRAME: the non-recurrent-state control
that is allowed to predict from the current observation (Nick's caveat). markov=False: full recurrent state (canonical RTRBM)."""
import torch, torch.nn.functional as F
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V


class PredV(V):
    lam = 1.0
    markov = False

    def _carry(self, v_t, h_prev):
        if self.markov:
            return self.hidden_sampling(v_t, torch.zeros_like(h_prev))[0]
        return torch.clamp(torch.nan_to_num(self.hidden_sampling(v_t, h_prev)[0], nan=0.5), 0.0, 1.0)

    def prior_mean(self, h_prev):
        return F.linear(torch.sigmoid(F.linear(h_prev, self.W_prime, self.b)), self.W, self.a)

    def fit_subseries(self, sequence):
        B, T, _ = sequence.shape
        h_prev = self.h0.unsqueeze(0).expand(B, -1)
        self.optimizer.zero_grad()
        total, tmse = torch.tensor(0.0), torch.tensor(0.0)
        for t in range(T):
            v_t = sequence[:, t, :]
            _, _, _, _, neg_v = self.gibbs_sampling(v_t, h_prev); neg_v = neg_v.detach()
            vis_mean = self._last_visible_mean
            cost = torch.mean(self.energy(v_t, h_prev)) - torch.mean(self.energy(neg_v, h_prev))
            if self.lam > 0:
                cost = cost + self.lam * ((v_t - self.prior_mean(h_prev)) ** 2).sum(1).mean()
            total = total + cost
            tmse = tmse + (torch.sum((v_t - vis_mean) ** 2) / B).detach()
            h_prev = self._carry(v_t, h_prev)
        total.backward(); self._clip_gradients(); self.optimizer.step()
        with torch.no_grad(): self.sigma.data.clamp_(min=0.1, max=10.0)
        return tmse

    def forward(self, x):
        h_prev = self.h0.unsqueeze(0).expand(x.shape[0], -1); out = []
        for t in range(x.shape[1]):
            h_prev = self._carry(x[:, t, :], h_prev); out.append(h_prev.unsqueeze(1))
        return torch.cat(out, 1)

    def reconstruct(self, dataset):
        from torch.utils.data import DataLoader
        mse = torch.tensor(0.0); recs = []; nb = 0
        for samples, _ in DataLoader(dataset, batch_size=len(dataset), shuffle=False):
            h_prev = self.h0.unsqueeze(0).expand(samples.size(0), -1); acts = []
            for t in range(samples.size(1)):
                v_t = samples[:, t, :]
                p, s = self.hidden_sampling(v_t, h_prev)
                acts.append(self.visible_sampling(s)[1].unsqueeze(1))
                h_prev = p if not self.markov else self.hidden_sampling(v_t, torch.zeros_like(h_prev))[0]
            rec = torch.cat(acts, 1); mse += (torch.sum((samples - rec) ** 2) / samples.size(0)).detach(); recs.append(rec); nb += 1
        return mse / nb, torch.cat(recs, 0)

    @torch.no_grad()
    def predict_seq(self, x):
        h_prev = self.h0.unsqueeze(0).expand(x.shape[0], -1); out = []
        for t in range(x.shape[1]):
            out.append(self.prior_mean(h_prev).unsqueeze(1)); h_prev = self._carry(x[:, t, :], h_prev)
        return torch.cat(out, 1)
