"""RTVarianceGaussianRBM variant using Conditional-RBM-style autoregressive memory instead of a recurrent hidden state.

Adapted from Taylor, Hinton & Roweis, "Modeling Human Motion Using Binary
Latent Variables" (NeurIPS 2006) -- the canonical CRBM, originally
developed and validated on human motion-capture data, making it at least
as relevant a precedent for this task (movement/kinematic sequences) as
gSCRBM. Unlike RTRBM/RTGatedVarianceGaussianRBM, memory here is NOT routed
through a recurrent hidden state at all: instead, the hidden bias becomes
*dynamic*, a linear function of a fixed window of the `order` most recent
ground-truth visible frames:

    b_hat_t = b + v_{<t} @ B      (dynamic hidden bias,  eq. 2.14)
    P(h_t | v_t, v_{<t})  = sigmoid(b_hat_t + v_t @ W)          (eq. 2.15)

where v_{<t} is the concatenation of the `order` visible frames immediately
preceding t, and B is a learned directed (autoregressive) weight matrix.

DEVIATION FROM THE PAPER: Taylor et al.'s full CRBM also gives the *visible*
(reconstruction) bias the same treatment (a_hat_t = a + v_{<t} @ A, eq. 2.16).
This class keeps only the dynamic hidden bias; the dynamic visible bias is
in RTCRBMFullVarianceGaussianRBM. An earlier version of this docstring
attributed the instability of A under CD-1 to the architecture. That
diagnosis is retracted: it was made while the Gaussian free-energy had a
sign error (see tests/test_gaussian_free_energy.py); with the corrected
energy, A trains without divergence (see RTCRBMFullVarianceGaussianRBM).

This removes the recurrent hidden-to-hidden connection (and the
BPTT-through-h_prev it requires) entirely -- history lives in directly
observed past data, not in the model's own recurrent state.

The first `order` timesteps of any sequence have no valid history and are
zero-padded (v_{<t} = 0) for shape consistency with the rest of the
pipeline (mean-pooling over the full seq_len); the fit_subseries loss
excludes them, since there is no real conditioning signal to learn from
at those steps.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import learnergy.utils.constants as c
from learnergy.utils import logging
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM

logger = logging.get_logger(__name__)


class RTCRBMVarianceGaussianRBM(RTVarianceGaussianRBM):
    """RTVarianceGaussianRBM with a CRBM-style dynamic hidden bias (history-conditioned) in place of the h_prev/W' recurrence."""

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
    ) -> None:
        """order: number of past visible frames the dynamic hidden bias conditions on (Taylor et al.'s N)."""
        logger.info("Overriding class: RTVarianceGaussianRBM -> RTCRBMVarianceGaussianRBM.")

        super(RTCRBMVarianceGaussianRBM, self).__init__(
            n_visible,
            n_hidden,
            steps,
            learning_rate,
            momentum,
            decay,
            temperature,
            use_gpu,
        )

        self.order = order

        # Autoregressive weight matrix: maps flattened history -> dynamic
        # hidden bias (eq. 2.14). Fan-in-scaled init so the aggregate
        # contribution to b_hat doesn't grow with order * n_visible.
        fan_in = order * n_visible
        self.B = nn.Parameter(torch.randn(fan_in, n_hidden) * (0.01 / (fan_in**0.5)))

        self.optimizer.add_param_group({"params": [self.B]})

        if self.device == "cuda":
            self.cuda()

        logger.info("Class overrided.")

    @property
    def order(self) -> int:
        """Autoregressive history window length."""
        return self._order

    @order.setter
    def order(self, order: int) -> None:
        self._order = order

    def dynamic_hidden_bias(self, v_hist: torch.Tensor) -> torch.Tensor:
        """Computes b_hat from a flattened history window (batch, order * n_visible)."""
        return self.b + torch.matmul(v_hist, self.B)

    def hidden_sampling(
        self, v: torch.Tensor, v_hist: torch.Tensor, scale: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hidden layer sampling, using the dynamic (history-conditioned) hidden bias in place of W'h_prev."""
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
        """Visible sampling P(v|h); static self.a bias (see module docstring for why not history-conditioned)."""
        return super(RTCRBMVarianceGaussianRBM, self).visible_sampling(h, scale)

    def energy(self, samples: torch.Tensor, v_hist: torch.Tensor) -> torch.Tensor:
        """System energy with learned variance and a CRBM-style dynamic hidden bias."""
        sigma_sq = torch.pow(self.sigma, 2) + c.EPSILON
        v_scaled = torch.div(samples, sigma_sq)

        b_hat = self.dynamic_hidden_bias(v_hist)
        activations = F.linear(v_scaled, self.W.t()) + b_hat

        s = nn.Softplus()
        h = torch.sum(s(activations), dim=1)

        v = torch.sum(torch.div(torch.pow(samples - self.a, 2), 2 * sigma_sq), dim=1)

        energy = v - h

        return energy

    def gibbs_sampling(self, v: torch.Tensor, v_hist: torch.Tensor):
        """Gibbs sampling for one timestep, conditioned on a fixed history window (v_hist held fixed throughout)."""
        pos_hidden_probs, pos_hidden_states = self.hidden_sampling(v, v_hist)
        neg_hidden_states = pos_hidden_states

        for _ in range(self.steps):
            visible_states, visible_activations = self.visible_sampling(neg_hidden_states, v_hist, True)
            neg_v = visible_states if self.negative_particle == "sample" else visible_activations
            neg_hidden_probs, neg_hidden_states = self.hidden_sampling(neg_v, v_hist, True)
        self._last_visible_mean = visible_activations.detach()

        return (
            pos_hidden_probs,
            pos_hidden_states,
            neg_hidden_probs,
            neg_hidden_states,
            neg_v,
        )

    def _history_window(self, sequence: torch.Tensor, t: int) -> torch.Tensor:
        """Flattened (batch, order * n_visible) window of the `order` frames before t; zero-padded if t < order."""
        batch_size, seq_len, n_visible = sequence.shape
        if t >= self.order:
            window = sequence[:, t - self.order : t, :]
        else:
            pad = torch.zeros(batch_size, self.order - t, n_visible, device=sequence.device, dtype=sequence.dtype)
            window = torch.cat([pad, sequence[:, :t, :]], dim=1) if t > 0 else pad
        return window.reshape(batch_size, self.order * n_visible)

    def fit_subseries(self, sequence: torch.Tensor) -> torch.Tensor:
        """Trains on one subseries; loss only over t >= order, since earlier steps have no real history."""
        batch_size, seq_len, n_visible = sequence.shape

        self.optimizer.zero_grad()

        total_cost = torch.tensor(0.0)
        total_mse = torch.tensor(0.0)
        n_scored = 0

        for t in range(self.order, seq_len):
            v_t = sequence[:, t, :]
            v_hist = self._history_window(sequence, t)

            _, _, _, _, neg_v = self.gibbs_sampling(v_t, v_hist)
            neg_v = neg_v.detach()
            visible_activations = self._last_visible_mean

            cost_t = torch.mean(self.energy(v_t, v_hist)) - torch.mean(self.energy(neg_v, v_hist))
            total_cost = total_cost + cost_t

            batch_mse = torch.div(torch.sum(torch.pow(v_t - visible_activations, 2)), batch_size).detach()
            total_mse = total_mse + batch_mse
            n_scored += 1

        total_cost.backward()

        self._clip_gradients()

        self.optimizer.step()

        with torch.no_grad():
            self.sigma.data.clamp_(min=0.1, max=10.0)

        # Rescale to a full-seq_len-equivalent sum (only seq_len - order steps
        # are actually scored here, vs. all seq_len steps for the h_prev-based
        # variants) so this MSE stays directly comparable to theirs.
        return total_mse * (seq_len / max(n_scored, 1))

    def reconstruct(self, dataset: torch.utils.data.Dataset) -> Tuple[float, torch.Tensor]:
        """Reconstructs batches of sequences; first `order` timesteps use zero-padded history."""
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass; each timestep conditions on the ground-truth history window (teacher-forced, as in training)."""
        batch_size, seq_len, n_visible = x.shape

        all_probs = []
        for t in range(seq_len):
            v_hist = self._history_window(x, t)
            v_t = x[:, t, :]
            probs, _ = self.hidden_sampling(v_t, v_hist)
            all_probs.append(probs.unsqueeze(1))

        return torch.cat(all_probs, dim=1)

    def sample(self, n_samples: int = 1, n_steps: int = 10, gibbs_steps: int = 100) -> torch.Tensor:
        """Generates sequences; history is the model's own previously generated frames (true generation, not teacher-forced)."""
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
