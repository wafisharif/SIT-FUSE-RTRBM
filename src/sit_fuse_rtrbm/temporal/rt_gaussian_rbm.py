"""Gaussian-Bernoulli Recurrent Temporal Restricted Boltzmann Machine."""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from learnergy.utils import logging
from sit_fuse_rtrbm.temporal.rtrbm import RTRBM

logger = logging.get_logger(__name__)


class RTGaussianRBM(RTRBM):
    """RTRBM with Gaussian (continuous) visible units instead of Bernoulli (fixed unit variance).

    ``negative_particle``: "mean" (default, legacy) uses the mean-field
    reconstruction as the CD negative particle; "sample" uses a draw from
    N(mean, 1), matching RTVarianceGaussianRBM's default. Training MSE is
    always computed on the mean reconstruction.
    """

    negative_particle = "mean"
    # Max gradient norm applied before each optimizer step; None disables clipping.
    grad_clip_norm = 1.0

    def _clip_gradients(self) -> None:
        """Clips the global gradient norm to ``grad_clip_norm`` (no-op if None)."""
        if self.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=self.grad_clip_norm)

    def __init__(
        self,
        n_visible: int = 128,
        n_hidden: int = 128,
        steps: int = 1,
        learning_rate: float = 0.1,
        momentum: float = 0.0,
        decay: float = 0.0,
        temperature: float = 1.0,
        use_gpu: bool = False,
        normalize: bool = True,
        input_normalize: bool = True,
    ) -> None:
        """Args mirror GaussianRBM.__init__ plus RTRBM's recurrent params."""
        # Set before super().__init__(), matching GaussianRBM's order.
        self._normalize = normalize
        self._input_normalize = input_normalize

        logger.info("Overriding class: RTRBM -> RTGaussianRBM.")

        super(RTGaussianRBM, self).__init__(
            n_visible,
            n_hidden,
            steps,
            learning_rate,
            momentum,
            decay,
            temperature,
            use_gpu,
        )

        logger.info("Class overrided.")

    @property
    def normalize(self) -> bool:
        """Whether to use batch normalization during fit()."""
        return self._normalize

    @normalize.setter
    def normalize(self, normalize: bool) -> None:
        self._normalize = normalize

    @property
    def input_normalize(self) -> bool:
        """Whether to normalize inputs during forward()."""
        return self._input_normalize

    @input_normalize.setter
    def input_normalize(self, input_normalize: bool) -> None:
        self._input_normalize = input_normalize

    def energy(self, samples: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """System energy with the Gaussian quadratic visible term."""
        recurrent_bias = F.linear(h_prev, self.W_prime, self.b)
        activations = F.linear(samples, self.W.t()) + recurrent_bias

        s = nn.Softplus()
        h = torch.sum(s(activations), dim=1)

        v = 0.5 * torch.sum((samples - self.a) ** 2, dim=1)

        energy = v - h

        return energy

    def gibbs_sampling(
        self, v: torch.Tensor, h_prev: torch.Tensor
    ):
        """Gibbs sampling using mean-field visible values (Hinton & Salakhutdinov, 2006).

        Uses visible_states (the raw linear activation -- the actual Gaussian
        mean-field reconstruction) as the CD negative particle, not
        visible_probs (sigmoid(activation)). sigmoid has no meaning for a
        continuous Gaussian visible unit; it's a Bernoulli-visible-unit
        artifact that was feeding the wrong quantity into both energy() (so
        gradients were computed against a squashed pseudo-reconstruction)
        and this method's own returned MSE. Confirmed via monkeypatch test on
        walk_1000: pre-fix, train-diagnostic MSE (~135) and reconstruct()
        MSE on held-out data (~59500) diverged 440x even when reconstruct()
        was run on training data itself -- proving it was a metric/gradient
        mismatch, not overfitting. Post-fix, both agree (~320-325), matching
        the already-correct pattern in the sibling RTVarianceGaussianRBM
        class (whose gibbs_sampling returns visible_activations, the
        analogous raw mean, not a squashed value). See
        notes/GAUSSIAN_RECONSTRUCT_METRIC.md for the full writeup.
        """
        pos_hidden_probs, pos_hidden_states = self.hidden_sampling(v, h_prev)
        neg_hidden_states = pos_hidden_states

        for _ in range(self.steps):
            visible_probs, visible_states = self.visible_sampling(
                neg_hidden_states, True
            )
            neg_v = (
                visible_states + torch.randn_like(visible_states)
                if self.negative_particle == "sample"
                else visible_states
            )

            neg_hidden_probs, neg_hidden_states = self.hidden_sampling(
                neg_v, h_prev, True
            )
        self._last_visible_mean = visible_states.detach()

        return (
            pos_hidden_probs,
            pos_hidden_states,
            neg_hidden_probs,
            neg_hidden_states,
            neg_v,
        )

    def hidden_sampling(
        self, v: torch.Tensor, h_prev: torch.Tensor, scale: bool = False
    ):
        """Hidden sampling with NaN/clamp guards for post-normalization stability."""
        h_prev = torch.nan_to_num(h_prev, nan=0.0)
        h_prev = torch.clamp(h_prev, 0.0, 1.0)

        recurrent_bias = F.linear(h_prev, self.W_prime, self.b)
        activations = F.linear(v, self.W.t()) + recurrent_bias

        if scale:
            probs = torch.sigmoid(torch.div(activations, self.T))
        else:
            probs = torch.sigmoid(activations)

        probs = torch.clamp(probs, 1e-6, 1 - 1e-6)
        states = torch.bernoulli(probs)

        return probs, states

    def fit_subseries(self, sequence: torch.Tensor) -> torch.Tensor:
        """Trains on one subseries with per-batch normalization (Cho, Ilin & Raiko, 2011)."""
        if self.normalize:
            batch_size, seq_len, n_visible = sequence.shape
            flat = sequence.reshape(-1, n_visible)
            flat = (
                (flat - torch.mean(flat, 0, True))
                / (torch.std(flat, 0, True) + 1e-6)
            ).detach()
            sequence = flat.reshape(batch_size, seq_len, n_visible)

        # Replicates RTRBM.fit_subseries's loop with gradient clipping added.
        batch_size, seq_len, n_visible = sequence.shape
        h_prev = self.h0.unsqueeze(0).expand(batch_size, -1)
        self.optimizer.zero_grad()

        total_cost = torch.tensor(0.0)
        total_mse = torch.tensor(0.0)

        for t in range(seq_len):
            v_t = sequence[:, t, :]
            _, _, _, _, neg_v = self.gibbs_sampling(v_t, h_prev)
            neg_v = neg_v.detach()
            visible_states = self._last_visible_mean

            cost_t = torch.mean(self.energy(v_t, h_prev)) - torch.mean(
                self.energy(neg_v, h_prev)
            )
            total_cost = total_cost + cost_t

            batch_mse = torch.div(
                torch.sum(torch.pow(v_t - visible_states, 2)), batch_size
            ).detach()
            total_mse = total_mse + batch_mse

            h_prev, _ = self.hidden_sampling(v_t, h_prev)
            h_prev = torch.nan_to_num(h_prev, nan=0.5)
            h_prev = torch.clamp(h_prev, 0.0, 1.0)

        total_cost.backward()

        self._clip_gradients()

        self.optimizer.step()

        return total_mse

    def visible_sampling(
        self, h: torch.Tensor, scale: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Visible layer sampling P(v|h): linear activation, no Bernoulli sampling."""
        activations = F.linear(h, self.W, self.a)

        if scale:
            states = torch.div(activations, self.T)
        else:
            states = activations

        probs = torch.sigmoid(states)

        return probs, states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with input normalization to match training-time scaling."""
        if self.input_normalize:
            batch_size, seq_len, n_visible = x.shape
            flat = x.reshape(-1, n_visible)
            flat = (
                (flat - torch.mean(flat, 0, True))
                / (torch.std(flat, 0, True) + 1e-6)
            ).detach()
            x = flat.reshape(batch_size, seq_len, n_visible)

        batch_size, seq_len, n_visible = x.shape
        h_prev = self.h0.unsqueeze(0).expand(batch_size, -1)
        all_probs = []
        for t in range(seq_len):
            v_t = x[:, t, :]
            probs, _ = self.hidden_sampling(v_t, h_prev)
            all_probs.append(probs.unsqueeze(1))
            h_prev = probs
        return torch.cat(all_probs, dim=1)

    def reconstruct(
        self, dataset: torch.utils.data.Dataset
    ) -> Tuple[float, torch.Tensor]:
        """Reconstructs batches, normalizing to match training-time scaling.

        Returns recon_states_seq (raw linear activation, the actual
        Gaussian mean-field reconstruction), not the sigmoid-squashed
        visible_prob -- same bug class already found and fixed in
        gibbs_sampling(): sigmoid has no meaning for a continuous visible
        unit. Found via the full-scale IMU sim-to-real run: MSE (computed
        internally against the correct recon_states_seq) looked fine and
        converged, but R^2 computed against the previously-*returned*
        recon_probs_seq was catastrophically negative (median -2.65) even
        though the model had converged -- because a sigmoid-bounded value
        is being compared against real, unbounded-scale targets. This
        method's return value was the only thing wrong; MSE itself, and
        training via gibbs_sampling, were unaffected.
        """
        from torch.utils.data import DataLoader
        from tqdm import tqdm

        logger.info("Reconstructing new samples ...")

        mse = torch.tensor(0.0, device=self.device)
        batch_size = len(dataset)
        batches = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        visible_states_all = []

        for samples, _ in tqdm(batches):
            if self.device == "cuda":
                samples = samples.cuda()

            if self.normalize:
                b, s, n = samples.shape
                flat = samples.reshape(-1, n)
                flat = (
                    (flat - torch.mean(flat, 0, True))
                    / (torch.std(flat, 0, True) + 1e-6)
                ).detach()
                samples = flat.reshape(b, s, n)

            batch_size_actual = samples.size(0)
            seq_len = samples.size(1)
            h_prev = self.h0.unsqueeze(0).expand(batch_size_actual, -1)
            recon_probs = []
            recon_states = []

            for t in range(seq_len):
                v_t = samples[:, t, :]
                pos_hidden_probs, pos_hidden_states = self.hidden_sampling(
                    v_t, h_prev
                )
                visible_prob, visible_state = self.visible_sampling(
                    pos_hidden_states
                )
                recon_probs.append(visible_prob.unsqueeze(1))
                recon_states.append(visible_state.unsqueeze(1))
                h_prev = pos_hidden_probs

            recon_probs_seq = torch.cat(recon_probs, dim=1)
            recon_states_seq = torch.cat(recon_states, dim=1)

            batch_mse = torch.div(
                torch.sum(torch.pow(samples - recon_states_seq, 2)),
                batch_size_actual
            ).detach()
            mse += batch_mse
            visible_states_all.append(recon_states_seq)

        mse /= len(batches)
        logger.info("MSE: %f", mse)
        return mse, torch.cat(visible_states_all, dim=0)

    def sample(
        self, n_samples: int = 1, n_steps: int = 10, gibbs_steps: int = 100
    ) -> torch.Tensor:
        """Generates new sequences (see RTRBM.sample() for the full algorithm).

        Overridden because this class's visible_sampling() deliberately
        returns the deterministic mean-field activation (no noise), not a
        stochastic draw -- correct for gibbs_sampling()'s use during CD
        training (mean-field CD reduces gradient variance, a standard,
        documented simplification for Gaussian-visible RBMs; see
        gibbs_sampling's docstring), but wrong for *generation*: using the
        bare mean at every step of the burn-in chain would systematically
        under-represent visible-unit variance and collapse the chain
        toward smoothed, unrealistic trajectories. This class assumes
        fixed unit variance for its visible units (P(v|h) = N(a+Wh, I),
        Sutskever/Hinton/Taylor 2008 eq. 2), so a proper sample adds
        standard-normal noise to the mean at every Gibbs iteration.

        Output is in the model's normalized training space (per-batch
        mean-0/std-1), matching what reconstruct()/forward() already
        return for this class.
        """
        with torch.no_grad():
            h_prev = self.h0.unsqueeze(0).expand(n_samples, -1)

            all_visible = []

            for t in range(n_steps):
                h = torch.bernoulli(
                    torch.full(
                        (n_samples, self.n_hidden), 0.5, device=h_prev.device
                    )
                )
                for _ in range(gibbs_steps):
                    _, mean = self.visible_sampling(h)
                    v = mean + torch.randn_like(mean)
                    _, h = self.hidden_sampling(v, h_prev)
                v_t = v

                all_visible.append(v_t.unsqueeze(1))

                h_prev, _ = self.hidden_sampling(v_t, h_prev)

            return torch.cat(all_visible, dim=1)
