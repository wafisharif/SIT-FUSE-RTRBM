"""RTVarianceGaussianRBM whose hidden-to-hidden recurrence is an LSTM-style gated cell instead of a linear W' term.

Adapted from the gated units in gSCRBM (Tran, Garcez, Weyde, Yin, Zhang &
Karunanithi, "Sequence Classification Restricted Boltzmann Machines With
Gated Units", IEEE TNNLS 31(11), 2020, eqs. 15-23), stripped of the label
mean-field term (eq. 19-21's `U*y_hat_t`): that term is specific to
sequence *classification* and has no analogue here (RTVarianceGaussianRBM
is unsupervised -- there is no y_t at any timestep). What transfers is the
underlying generic LSTM cell-state mechanism itself, which is architecture,
not classification-specific. gSCRBM's own ablation (Section IV) found
single-gate variants (input-only or output-only) outperformed models with
more gates simultaneously wired to labels; this class follows that
precedent by using an output gate on the cell state, computed from
(v_t, h_prev), in place of the single linear recurrent_bias = W'h_prev
term used by the plain RTVarianceGaussianRBM.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import learnergy.utils.constants as c
from learnergy.utils import logging
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM

logger = logging.get_logger(__name__)


class RTGatedVarianceGaussianRBM(RTVarianceGaussianRBM):
    """RTVarianceGaussianRBM with an LSTM-style gated cell replacing the linear W' recurrence.

    ``memory = False`` is an ablation control: the gates see only the current frame
    (h_prev and c_prev are replaced by zeros), keeping the per-frame nonlinear
    hidden-bias capacity of the gates but removing all temporal memory.
    """

    memory = True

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
    ) -> None:
        """Args mirror RTVarianceGaussianRBM's __init__."""
        logger.info("Overriding class: RTVarianceGaussianRBM -> RTGatedVarianceGaussianRBM.")

        super(RTGatedVarianceGaussianRBM, self).__init__(
            n_visible,
            n_hidden,
            steps,
            learning_rate,
            momentum,
            decay,
            temperature,
            use_gpu,
        )

        # Gate linear layers: input/forget/output gates and candidate cell
        # state, each a function of (v_t, h_prev) -- gSCRBM eqs. 15-18,
        # 22-23, minus the label term.
        gate_in = n_visible + n_hidden
        self.W_ig = nn.Linear(gate_in, n_hidden)
        self.W_fg = nn.Linear(gate_in, n_hidden)
        self.W_og = nn.Linear(gate_in, n_hidden)
        self.W_cg = nn.Linear(gate_in, n_hidden)

        # Learnable initial cell state, used at t=0 (no c_{-1} exists),
        # mirroring RTRBM's h0 convention.
        self.c0 = nn.Parameter(torch.zeros(n_hidden))

        gate_params = (
            list(self.W_ig.parameters())
            + list(self.W_fg.parameters())
            + list(self.W_og.parameters())
            + list(self.W_cg.parameters())
            + [self.c0]
        )
        self.optimizer.add_param_group({"params": gate_params})

        if self.device == "cuda":
            self.cuda()

        logger.info("Class overrided.")

    @property
    def c0(self) -> torch.nn.Parameter:
        """Learnable initial cell state."""
        return self._c0

    @c0.setter
    def c0(self, c0: torch.nn.Parameter) -> None:
        self._c0 = c0

    def gate_step(
        self, v: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One LSTM-style gated update (gSCRBM eqs. 15-18, 22-23, label term dropped).

        Returns the recurrent hidden bias (replacing W'h_prev) and the new
        cell state c_t.
        """
        if not self.memory:
            h_prev = torch.zeros_like(h_prev)
            c_prev = torch.zeros_like(c_prev)
        gate_input = torch.cat([v, h_prev], dim=-1)
        i_t = torch.sigmoid(self.W_ig(gate_input))
        f_t = torch.sigmoid(self.W_fg(gate_input))
        o_t = torch.sigmoid(self.W_og(gate_input))
        c_tilde = torch.tanh(self.W_cg(gate_input))

        c_t = f_t * c_prev + i_t * c_tilde
        recurrent_bias = o_t * torch.tanh(c_t)

        return recurrent_bias, c_t

    def hidden_sampling(
        self,
        v: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
        scale: bool = False,
        gate_v: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hidden layer sampling, using the gated recurrent bias in place of W'h_prev.

        ``gate_v`` is the frame the gates are conditioned on (default: ``v``). For the
        negative phase it must be the *data* frame, so the dynamic bias is a fixed
        context (as W'h_prev is in the plain RTRBM) rather than a function of the
        negative particle being scored.
        """
        sigma_sq = torch.pow(self.sigma, 2) + c.EPSILON
        v_scaled = torch.div(v, sigma_sq)

        recurrent_bias, c_t = self.gate_step(v if gate_v is None else gate_v, h_prev, c_prev)
        activations = F.linear(v_scaled, self.W.t(), self.b) + recurrent_bias

        if scale:
            probs = torch.sigmoid(torch.div(activations, self.T))
        else:
            probs = torch.sigmoid(activations)

        probs = torch.clamp(probs, 1e-6, 1 - 1e-6)
        states = torch.bernoulli(probs)

        return probs, states, c_t

    def energy(
        self, samples: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor, gate_v: torch.Tensor = None
    ) -> torch.Tensor:
        """System energy with learned variance and the gated recurrent bias term.

        ``gate_v``: frame the gates are conditioned on (default: ``samples``); pass the
        data frame when scoring a negative particle.
        """
        sigma_sq = torch.pow(self.sigma, 2) + c.EPSILON
        v_scaled = torch.div(samples, sigma_sq)

        recurrent_bias, _ = self.gate_step(samples if gate_v is None else gate_v, h_prev, c_prev)
        activations = F.linear(v_scaled, self.W.t(), self.b) + recurrent_bias

        s = nn.Softplus()
        h = torch.sum(s(activations), dim=1)

        v = torch.sum(torch.div(torch.pow(samples - self.a, 2), 2 * sigma_sq), dim=1)

        energy = v - h

        return energy

    def gibbs_sampling(
        self, v: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gibbs sampling for one timestep, using mean-field activations, with the gated recurrence."""
        pos_hidden_probs, pos_hidden_states, c_t = self.hidden_sampling(v, h_prev, c_prev)
        neg_hidden_states = pos_hidden_states

        for _ in range(self.steps):
            visible_states, visible_activations = self.visible_sampling(neg_hidden_states, True)
            neg_v = visible_states if self.negative_particle == "sample" else visible_activations
            neg_hidden_probs, neg_hidden_states, _ = self.hidden_sampling(neg_v, h_prev, c_prev, True, gate_v=v)
        self._last_visible_mean = visible_activations.detach()

        return (
            pos_hidden_probs,
            pos_hidden_states,
            neg_hidden_probs,
            neg_hidden_states,
            neg_v,
            c_t,
        )

    def fit_subseries(self, sequence: torch.Tensor) -> torch.Tensor:
        """Trains on one subseries via BPTT, threading both h_prev and c_prev across timesteps."""
        batch_size, seq_len, n_visible = sequence.shape
        h_prev = self.h0.unsqueeze(0).expand(batch_size, -1)
        c_prev = self.c0.unsqueeze(0).expand(batch_size, -1)

        self.optimizer.zero_grad()

        total_cost = torch.tensor(0.0)
        total_mse = torch.tensor(0.0)

        for t in range(seq_len):
            v_t = sequence[:, t, :]
            pos_hidden_probs, _, _, _, neg_v, c_t = self.gibbs_sampling(v_t, h_prev, c_prev)
            neg_v = neg_v.detach()
            visible_activations = self._last_visible_mean

            cost_t = torch.mean(self.energy(v_t, h_prev, c_prev)) - torch.mean(
                self.energy(neg_v, h_prev, c_prev, gate_v=v_t)
            )
            total_cost = total_cost + cost_t

            batch_mse = torch.div(torch.sum(torch.pow(v_t - visible_activations, 2)), batch_size).detach()
            total_mse = total_mse + batch_mse

            # gibbs_sampling's positive phase already computed these from
            # (v_t, h_prev, c_prev) -- reuse rather than recomputing.
            # Not detached: gradients must flow back through h_prev/c_prev for BPTT.
            h_prev, c_prev = pos_hidden_probs, c_t
            h_prev = torch.nan_to_num(h_prev, nan=0.5)
            h_prev = torch.clamp(h_prev, 0.0, 1.0)

        total_cost.backward()

        self._clip_gradients()

        self.optimizer.step()

        with torch.no_grad():
            self.sigma.data.clamp_(min=0.1, max=10.0)

        return total_mse

    def reconstruct(self, dataset: torch.utils.data.Dataset) -> Tuple[float, torch.Tensor]:
        """Reconstructs batches of sequences, returning mean activations."""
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

            batch_size_actual = samples.size(0)
            seq_len = samples.size(1)
            h_prev = self.h0.unsqueeze(0).expand(batch_size_actual, -1)
            c_prev = self.c0.unsqueeze(0).expand(batch_size_actual, -1)

            recon_activations = []

            for t in range(seq_len):
                v_t = samples[:, t, :]
                pos_hidden_probs, pos_hidden_states, c_prev = self.hidden_sampling(v_t, h_prev, c_prev)
                _, visible_activations = self.visible_sampling(pos_hidden_states)
                recon_activations.append(visible_activations.unsqueeze(1))
                h_prev = pos_hidden_probs

            recon_seq = torch.cat(recon_activations, dim=1)

            batch_mse = torch.div(torch.sum(torch.pow(samples - recon_seq, 2)), batch_size_actual).detach()
            mse += batch_mse
            visible_probs_all.append(recon_seq)

        mse /= len(batches)
        logger.info("MSE: %f", mse)

        return mse, torch.cat(visible_probs_all, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass over temporal sequences, using the gated recurrence."""
        batch_size, seq_len, n_visible = x.shape
        h_prev = self.h0.unsqueeze(0).expand(batch_size, -1)
        c_prev = self.c0.unsqueeze(0).expand(batch_size, -1)

        all_probs = []
        for t in range(seq_len):
            v_t = x[:, t, :]
            probs, _, c_prev = self.hidden_sampling(v_t, h_prev, c_prev)
            all_probs.append(probs.unsqueeze(1))
            h_prev = probs

        return torch.cat(all_probs, dim=1)

    def sample(self, n_samples: int = 1, n_steps: int = 10, gibbs_steps: int = 100) -> torch.Tensor:
        """Generates new sequences (see RTVarianceGaussianRBM.sample() for the tuple-order rationale)."""
        with torch.no_grad():
            h_prev = self.h0.unsqueeze(0).expand(n_samples, -1)
            c_prev = self.c0.unsqueeze(0).expand(n_samples, -1)

            all_visible = []

            for t in range(n_steps):
                h = torch.bernoulli(torch.full((n_samples, self.n_hidden), 0.5, device=h_prev.device))
                for _ in range(gibbs_steps):
                    v, _ = self.visible_sampling(h)
                    _, h, _ = self.hidden_sampling(v, h_prev, c_prev)
                v_t = v

                all_visible.append(v_t.unsqueeze(1))

                h_prev, _, c_prev = self.hidden_sampling(v_t, h_prev, c_prev)

            return torch.cat(all_visible, dim=1)
