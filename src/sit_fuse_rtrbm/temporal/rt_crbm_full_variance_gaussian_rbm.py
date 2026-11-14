"""Full Conditional-RBM-style variant (dynamic visible AND hidden bias), trained via Persistent Contrastive Divergence.

This restores the dynamic *visible* reconstruction bias
(a_hat_t = a + v_{<t} @ A, Taylor, Hinton & Roweis 2006, eq. 2.16) that
RTCRBMVarianceGaussianRBM (the hidden-bias-only variant) deliberately
dropped after it was found to diverge under plain CD-1 -- see that class's
module docstring for the full diagnosis. That diagnosis (now retracted, see
below) pointed at CD-1 itself as the problem: A feeds the Gaussian energy's
quadratic term and directly sets the mean the CD negative particle is
drawn from, and CD-1's negative particle is anchored to real data (one
Gibbs step away from it) every single training step, which is exactly the
setup the literature identifies as biased/unstable for models whose bias
depends on the data itself (e.g. Rentala 2026, "Investigating CRBMs in
Regime Detection", which trains its CRBMs with PCD, not CD-1, for this
reason; Tieleman 2008, "Training RBMs using Approximations to the
Likelihood Gradient", the original PCD paper, shows CD's negative particle
being restarted from data each step is what introduces this bias in the
first place).

Persistent Contrastive Divergence (PCD) fixes this by decoupling the
negative-phase particle from the data entirely: a small, fixed pool of
"fantasy particles" (here, `pcd_pool_size` independent (visible, history)
chains) persists across every training step -- initialized once, and never
reset to real data. Each training step runs exactly `steps` Gibbs
iterations starting from wherever the pool currently is (not from the
current minibatch), and the pool is left there for the next step. Because
the model's parameters change slowly relative to one Gibbs step, the pool
tracks the model's own (slowly-shifting) equilibrium distribution rather
than bouncing back to real data every step -- removing the feedback loop
that made plain CD-1 diverge here. The positive phase is untouched: it
still uses real (v_t, v_hist) pairs exactly as in RTCRBMVarianceGaussianRBM.

RETRACTED CONCLUSION: an earlier version of this docstring reported that A
diverged under both CD-1 and PCD and called this class a negative result.
That was observed while the Gaussian free energy had a sign error (the
optimizer was not minimizing the intended objective; see
tests/test_gaussian_free_energy.py). With the corrected energy, A grows
smoothly (norm ~0.24 -> ~2.0 over 30 epochs at lr=0.001) and training MSE
decreases monotonically under both CD-1 and PCD. Whether the dynamic visible
bias helps downstream is an empirical question; see
experiments/signfix_rerun/ for the current results. Not registered in
RTDBN.RT_MODELS.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import learnergy.utils.constants as c
from learnergy.utils import logging
from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM

logger = logging.get_logger(__name__)


class RTCRBMFullVarianceGaussianRBM(RTCRBMVarianceGaussianRBM):
    """RTCRBMVarianceGaussianRBM plus the dynamic visible bias, trained via PCD instead of CD-1."""

    def __init__(
        self,
        n_visible: int = 128,
        n_hidden: int = 128,
        steps: int = 1,
        learning_rate: float = 0.001,
        momentum: float = 0.0,
        decay: float = 0.0,
        temperature: float = 1.0,
        use_gpu: bool = False,
        order: int = 5,
        pcd_pool_size: int = 32,
    ) -> None:
        """pcd_pool_size: number of independent persistent fantasy chains maintained across training steps."""
        logger.info("Overriding class: RTCRBMVarianceGaussianRBM -> RTCRBMFullVarianceGaussianRBM.")

        super(RTCRBMFullVarianceGaussianRBM, self).__init__(
            n_visible,
            n_hidden,
            steps,
            learning_rate,
            momentum,
            decay,
            temperature,
            use_gpu,
            order,
        )

        fan_in = order * n_visible
        self.A = nn.Parameter(torch.randn(fan_in, n_visible) * (0.01 / (fan_in**0.5)))
        self.optimizer.add_param_group({"params": [self.A], "weight_decay": 1e-4})

        # Persistent fantasy pool for PCD: never reset to real data after
        # this initial (zero) state. Plain tensors, not nn.Parameters (not
        # learned), but real instance state -- persists across fit_subseries
        # calls, across epochs, and across torch.save/torch.load since this
        # whole object (not just a state_dict) is what the ablation scripts
        # checkpoint.
        self.pcd_pool_size = pcd_pool_size
        self._fantasy_hist = torch.zeros(pcd_pool_size, order, n_visible)
        self._fantasy_v = torch.zeros(pcd_pool_size, n_visible)

        if self.device == "cuda":
            self.cuda()
            self._fantasy_hist = self._fantasy_hist.cuda()
            self._fantasy_v = self._fantasy_v.cuda()

        logger.info("Class overrided.")

    def dynamic_biases(self, v_hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes (a_hat, b_hat) from a flattened history window (batch, order * n_visible)."""
        a_hat = self.a + torch.matmul(v_hist, self.A)
        b_hat = self.dynamic_hidden_bias(v_hist)
        return a_hat, b_hat

    def hidden_sampling(
        self, v: torch.Tensor, v_hist: torch.Tensor, scale: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hidden layer sampling, using the dynamic hidden bias (a_hat unused here, only b_hat)."""
        sigma_sq = torch.pow(self.sigma, 2) + c.EPSILON
        v_scaled = torch.div(v, sigma_sq)

        b_hat = self.dynamic_hidden_bias(v_hist)
        activations = F.linear(v_scaled, self.W.t()) + b_hat

        if scale:
            probs = torch.sigmoid(torch.div(activations, self.T))
        else:
            probs = torch.sigmoid(activations)

        probs = torch.clamp(probs, 1e-6, 1 - 1e-6)
        states = torch.bernoulli(probs)

        return probs, states

    def visible_sampling(
        self, h: torch.Tensor, v_hist: torch.Tensor, scale: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Visible sampling P(v|h, v_hist), using the dynamic visible bias a_hat."""
        a_hat, _ = self.dynamic_biases(v_hist)
        activations = F.linear(h, self.W) + a_hat

        if self.device == "cpu":
            sigma = self.sigma.unsqueeze(0).expand(activations.size(0), -1)
        else:
            sigma = self.sigma

        states = torch.normal(activations, sigma)

        return states, activations

    def energy(self, samples: torch.Tensor, v_hist: torch.Tensor) -> torch.Tensor:
        """System energy with learned variance and both CRBM dynamic biases."""
        sigma_sq = torch.pow(self.sigma, 2) + c.EPSILON
        v_scaled = torch.div(samples, sigma_sq)

        a_hat, b_hat = self.dynamic_biases(v_hist)
        activations = F.linear(v_scaled, self.W.t()) + b_hat

        s = nn.Softplus()
        h = torch.sum(s(activations), dim=1)

        v = torch.sum(torch.div(torch.pow(samples - a_hat, 2), 2 * sigma_sq), dim=1)

        energy = v - h

        return energy

    def _pcd_step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advances the persistent fantasy pool by one Gibbs step; returns (new_v, v_hist_used) for the negative phase.

        Both returned tensors are detached: per the standard CD/PCD gradient
        (Hinton, "A Practical Guide to Training RBMs"), the negative-phase
        *sample* is treated as a fixed point when computing dE/dtheta -- the
        sampling process itself (hidden_sampling/visible_sampling, which
        depends on the same parameters) must not also be differentiated
        through, or the gradient picks up spurious extra terms on top of the
        intended contrastive term. This mirrors `visible_activations.detach()`
        in every other class in this codebase's fit_subseries.
        """
        v_hist_flat = self._fantasy_hist.reshape(self.pcd_pool_size, self.order * self.n_visible)

        with torch.no_grad():
            _, h_state = self.hidden_sampling(self._fantasy_v, v_hist_flat)
            new_v, new_v_activations = self.visible_sampling(h_state, v_hist_flat)

            self._fantasy_hist = torch.cat([self._fantasy_hist[:, 1:, :], new_v.unsqueeze(1)], dim=1)
            self._fantasy_v = new_v

        return (new_v if self.negative_particle == "sample" else new_v_activations), v_hist_flat

    def fit_subseries(self, sequence: torch.Tensor) -> torch.Tensor:
        """Trains via PCD: positive phase on real data, negative phase on the persistent fantasy pool."""
        batch_size, seq_len, n_visible = sequence.shape

        if self._fantasy_hist.device != sequence.device:
            self._fantasy_hist = self._fantasy_hist.to(sequence.device)
            self._fantasy_v = self._fantasy_v.to(sequence.device)

        self.optimizer.zero_grad()

        total_cost = torch.tensor(0.0)
        total_mse = torch.tensor(0.0)
        n_scored = 0

        for t in range(self.order, seq_len):
            v_t = sequence[:, t, :]
            v_hist = self._history_window(sequence, t)

            fantasy_v, fantasy_hist = self._pcd_step()

            cost_t = torch.mean(self.energy(v_t, v_hist)) - torch.mean(self.energy(fantasy_v, fantasy_hist))
            total_cost = total_cost + cost_t

            # MSE is still measured against the model's own reconstruction of
            # real data (teacher-forced, one Gibbs step from data), not the
            # unrelated fantasy particles -- this uses this class's own
            # gibbs_sampling (data-anchored), purely for the reported metric;
            # it plays no role in the PCD gradient computed above, so it's
            # wrapped in no_grad() to avoid building an unused autograd graph.
            with torch.no_grad():
                self.gibbs_sampling(v_t, v_hist)
                visible_activations = self._last_visible_mean
            batch_mse = torch.div(torch.sum(torch.pow(v_t - visible_activations, 2)), batch_size)
            total_mse = total_mse + batch_mse
            n_scored += 1

        total_cost.backward()

        self._clip_gradients()

        self.optimizer.step()

        with torch.no_grad():
            self.sigma.data.clamp_(min=0.1, max=10.0)

        return total_mse * (seq_len / max(n_scored, 1))

    def reconstruct(self, dataset: torch.utils.data.Dataset) -> Tuple[float, torch.Tensor]:
        """Reconstructs batches of sequences using the dynamic visible bias; first `order` steps zero-padded."""
        from torch.utils.data import DataLoader
        from tqdm import tqdm

        logger.info("Reconstructing new samples ...")

        mse = torch.tensor(0.0, device=self.device)
        batch_size = len(dataset)
        batches = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        visible_probs_all = []

        for samples, _ in tqdm(batches):
            if self.device == "cuda":
                samples = samples.cuda()

            batch_size_actual, seq_len, n_visible = samples.shape
            recon_activations = []

            for t in range(seq_len):
                v_hist = self._history_window(samples, t)
                v_t = samples[:, t, :]
                pos_hidden_probs, pos_hidden_states = self.hidden_sampling(v_t, v_hist)
                _, visible_activations = self.visible_sampling(pos_hidden_states, v_hist)
                recon_activations.append(visible_activations.unsqueeze(1))

            recon_seq = torch.cat(recon_activations, dim=1)

            batch_mse = torch.div(torch.sum(torch.pow(samples - recon_seq, 2)), batch_size_actual).detach()
            mse += batch_mse
            visible_probs_all.append(recon_seq)

        mse /= len(batches)
        logger.info("MSE: %f", mse)

        return mse, torch.cat(visible_probs_all, dim=0)

    def sample(self, n_samples: int = 1, n_steps: int = 10, gibbs_steps: int = 100) -> torch.Tensor:
        """Generates sequences using the dynamic visible bias; history is the model's own generated frames."""
        with torch.no_grad():
            generated = torch.zeros(n_samples, self.order, self.n_visible, device=self.a.device)
            all_visible = []

            for t in range(n_steps):
                v_hist = generated[:, -self.order :, :].reshape(n_samples, self.order * self.n_visible)

                h = torch.bernoulli(torch.full((n_samples, self.n_hidden), 0.5, device=v_hist.device))
                for _ in range(gibbs_steps):
                    v, _ = self.visible_sampling(h, v_hist)
                    _, h = self.hidden_sampling(v, v_hist)
                v_t = v

                all_visible.append(v_t.unsqueeze(1))
                generated = torch.cat([generated, v_t.unsqueeze(1)], dim=1)

            return torch.cat(all_visible, dim=1)
