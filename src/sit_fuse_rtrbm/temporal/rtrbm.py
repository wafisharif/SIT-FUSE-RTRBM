"""Recurrent Temporal Restricted Boltzmann Machine (Bernoulli-Bernoulli). Dev-package copy of the canonical learnergy fork version."""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import learnergy.utils.constants as c
import learnergy.utils.exception as e
from learnergy.models.bernoulli import RBM
from learnergy.utils import logging

logger = logging.get_logger(__name__)


class RTRBM(RBM):
    """Single-layer Bernoulli-Bernoulli RTRBM with a recurrent hidden-to-hidden weight."""

    # Max gradient norm applied before each fit_subseries optimizer step; None (default, legacy behaviour) disables clipping.
    grad_clip_norm = None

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
    ) -> None:
        """Args mirror RBM's __init__."""

        logger.info("Overriding class: RBM -> RTRBM.")

        super(RTRBM, self).__init__(
            n_visible, n_hidden, steps, learning_rate, momentum,
            decay, temperature, use_gpu,
        )

        # Recurrent hidden-to-hidden weights: W' in the paper.
        self.W_prime = nn.Parameter(torch.randn(n_hidden, n_hidden) * 0.01)

        # Learnable initial hidden state, used at t=0.
        self.h0 = nn.Parameter(torch.zeros(n_hidden))

        self.optimizer.add_param_group({"params": [self.W_prime, self.h0]})

        if self.device == "cuda":
            self.cuda()

        logger.info("Class overrided.")

    @property
    def W_prime(self) -> torch.nn.Parameter:
        """Recurrent hidden-to-hidden weights matrix."""
        return self._W_prime

    @W_prime.setter
    def W_prime(self, W_prime: torch.nn.Parameter) -> None:
        self._W_prime = W_prime

    @property
    def h0(self) -> torch.nn.Parameter:
        """Learnable initial hidden state."""
        return self._h0

    @h0.setter
    def h0(self, h0: torch.nn.Parameter) -> None:
        self._h0 = h0

    def hidden_sampling(
        self, v: torch.Tensor, h_prev: torch.Tensor, scale: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hidden layer sampling P(h_t | v_t, h_{t-1})."""
        recurrent_bias = F.linear(h_prev, self.W_prime, self.b)
        activations = F.linear(v, self.W.t()) + recurrent_bias

        if scale:
            probs = torch.sigmoid(torch.div(activations, self.T))
        else:
            probs = torch.sigmoid(activations)

        states = torch.bernoulli(probs)

        return probs, states

    def energy(self, samples: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """System energy, including the recurrent bias term."""
        recurrent_bias = F.linear(h_prev, self.W_prime, self.b)
        activations = F.linear(samples, self.W.t()) + recurrent_bias

        s = nn.Softplus()
        h = torch.sum(s(activations), dim=1)
        v = torch.mv(samples, self.a)

        energy = -v - h

        return energy

    def gibbs_sampling(
        self, v: torch.Tensor, h_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gibbs sampling for one timestep, with h_prev fixed for the duration."""
        pos_hidden_probs, pos_hidden_states = self.hidden_sampling(v, h_prev)
        neg_hidden_states = pos_hidden_states

        for _ in range(self.steps):
            _, visible_states = self.visible_sampling(neg_hidden_states, True)
            neg_hidden_probs, neg_hidden_states = self.hidden_sampling(
                visible_states, h_prev, True
            )

        return (
            pos_hidden_probs,
            pos_hidden_states,
            neg_hidden_probs,
            neg_hidden_states,
            visible_states,
        )

    def cd_step(self, v: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """One CD-k training step for a single timestep."""
        _, _, _, _, visible_states = self.gibbs_sampling(v, h_prev)
        visible_states = visible_states.detach()

        cost = torch.mean(self.energy(v, h_prev)) - torch.mean(
            self.energy(visible_states, h_prev)
        )

        self.optimizer.zero_grad()
        cost.backward()
        self.optimizer.step()

        batch_size = v.size(0)
        mse = torch.div(
            torch.sum(torch.pow(v - visible_states, 2)), batch_size
        ).detach()

        return mse

    def fit_subseries(self, sequence: torch.Tensor) -> torch.Tensor:
        """Trains on one subseries via BPTT (single backward pass across timesteps)."""
        batch_size, seq_len, n_visible = sequence.shape

        h_prev = self.h0.unsqueeze(0).expand(batch_size, -1)

        self.optimizer.zero_grad()

        total_cost = torch.tensor(0.0)
        total_mse = torch.tensor(0.0)

        for t in range(seq_len):
            v_t = sequence[:, t, :]

            _, _, _, _, visible_states = self.gibbs_sampling(v_t, h_prev)
            visible_states = visible_states.detach()

            cost_t = torch.mean(self.energy(v_t, h_prev)) - torch.mean(
                self.energy(visible_states, h_prev)
            )
            total_cost = total_cost + cost_t

            batch_mse = torch.div(
                torch.sum(torch.pow(v_t - visible_states, 2)), batch_size
            ).detach()
            total_mse = total_mse + batch_mse

            # Not detached: gradients must flow back through h_prev for BPTT.
            h_prev, _ = self.hidden_sampling(v_t, h_prev)

        total_cost.backward()
        self._clip_gradients()
        self.optimizer.step()

        return total_mse

    def fit(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int = 128,
        epochs: int = 10,
    ) -> torch.Tensor:
        """Trains the model on a dataset of subseries sequences."""
        import time
        from torch.utils.data import DataLoader
        from tqdm import tqdm

        batches = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )

        mse = torch.tensor(0.0, device=self.device)

        for epoch in range(epochs):
            logger.info("Epoch %d/%d", epoch + 1, epochs)

            start = time.time()
            mse = torch.tensor(0.0, device=self.device)

            for samples, _ in tqdm(batches):
                if self.device == "cuda":
                    samples = samples.cuda()

                batch_mse = self.fit_subseries(samples)
                mse += batch_mse

            mse /= len(batches)

            end = time.time()

            self.dump(mse=mse.item(), time=end - start)

            logger.info("MSE: %f", mse)

        return mse

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass over temporal sequences."""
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
        """Reconstructs batches of sequences."""
        from torch.utils.data import DataLoader
        from tqdm import tqdm
        logger.info("Reconstructing new samples ...")

        mse = torch.tensor(0.0, device=self.device)
        batch_size = len(dataset)

        batches = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )

        visible_probs_all = []

        for samples, _ in tqdm(batches):
            if self.device == "cuda":
                samples = samples.cuda()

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
            )
            mse += batch_mse
            visible_probs_all.append(recon_probs_seq)

        mse /= len(batches)

        logger.info("MSE: %f", mse)

        return mse, torch.cat(visible_probs_all, dim=0)

    def sample(
        self, n_samples: int = 1, n_steps: int = 10, gibbs_steps: int = 100
    ) -> torch.Tensor:
        """Generates new sequences via ancestral sampling through time.

        Implements Algorithm 3 of Sutskever, Hinton & Taylor (NeurIPS 2008,
        "The Recurrent Temporal Restricted Boltzmann Machine"):

            for 1 <= t <= T:
                1. sample v_t ~ P(V_t | h_{t-1})
                2. set h_t <- P(H_t | v_t, h_{t-1})   (mean-field, not sampled)

        Step 1 requires sampling from the RBM's *marginal* distribution
        over the visible units given the recurrent bias h_{t-1} -- since
        H_t is marginalized out, this has no closed form and is
        approximated the standard way (Hinton, "A Practical Guide to
        Training RBMs"): burn in an alternating Gibbs chain (h -> v -> h ->
        v -> ...) with h_{t-1} held fixed as the recurrent bias throughout,
        starting from a random hidden state since there is no real v to
        seed the chain with during unconditional generation. `gibbs_steps`
        controls the length of this per-timestep burn-in; more steps give
        higher-fidelity draws from the true marginal at the cost of
        compute (the paper's own training procedure used CD10-25; 100 is a
        conservative default for standalone generation, tunable by the
        caller).

        An earlier version of this method instead did a single downward
        pass through h_{t-1} itself (treating the continuous, real-valued
        recurrent state as if it were a literal binary hidden-unit sample
        and projecting it through W once). That is a different, incorrect
        operation: it samples from P(V | H = h_{t-1}), not the marginal
        P(V_t | h_{t-1}) the paper's Algorithm 3 actually calls for, and it
        additionally feeds W a continuous [0,1] vector when W was always
        trained against binary {0,1} hidden states elsewhere in this
        class (fit_subseries/gibbs_sampling always pass sampled, binary
        hidden states into visible_sampling, never raw probabilities).

        Step 2's mean-field (non-stochastic) update matches the h_prev =
        hidden_probs convention already used by fit_subseries, reconstruct,
        and forward elsewhere in this class.

        Args:
            n_samples: Number of independent sequences to generate.
            n_steps: Number of timesteps per generated sequence.
            gibbs_steps: Number of alternating Gibbs iterations used to
                burn in the visible sample at each timestep.

        Returns:
            A (n_samples, n_steps, n_visible) tensor of generated sequences.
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
                    _, v = self.visible_sampling(h)
                    _, h = self.hidden_sampling(v, h_prev)
                v_t = v

                all_visible.append(v_t.unsqueeze(1))

                h_prev, _ = self.hidden_sampling(v_t, h_prev)

            return torch.cat(all_visible, dim=1)
