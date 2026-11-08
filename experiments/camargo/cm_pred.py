"""RTVarianceGaussianRBM + lambda * one-step-ahead prediction loss (PREREGISTRATION_9)."""
import torch
import torch.nn.functional as F
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM as V


class VPred(V):
    lam = 0.0

    def fit_subseries(self, sequence):
        batch_size, seq_len, n_visible = sequence.shape
        h_prev = self.h0.unsqueeze(0).expand(batch_size, -1)
        self.optimizer.zero_grad()
        total_cost = torch.tensor(0.0)
        total_mse = torch.tensor(0.0)
        pred = torch.tensor(0.0)
        for t in range(seq_len):
            v_t = sequence[:, t, :]
            _, _, _, _, neg_v = self.gibbs_sampling(v_t, h_prev)
            neg_v = neg_v.detach()
            vis = self._last_visible_mean
            cost_t = torch.mean(self.energy(v_t, h_prev)) - torch.mean(self.energy(neg_v, h_prev))
            total_cost = total_cost + cost_t
            if t >= 1 and self.lam > 0:
                prior = torch.sigmoid(F.linear(h_prev, self.W_prime, self.b))
                vhat = F.linear(prior, self.W, self.a)
                pred = pred + torch.mean(torch.sum((v_t - vhat) ** 2, dim=1))
            total_mse = total_mse + torch.div(torch.sum(torch.pow(v_t - vis, 2)), batch_size).detach()
            h_prev, _ = self.hidden_sampling(v_t, h_prev)
            h_prev = torch.nan_to_num(h_prev, nan=0.5)
            h_prev = torch.clamp(h_prev, 0.0, 1.0)
        loss = total_cost + self.lam * pred / max(seq_len - 1, 1)
        loss.backward()
        self._clip_gradients()
        self.optimizer.step()
        with torch.no_grad():
            self.sigma.data.clamp_(min=0.1, max=10.0)
        return total_mse
