"""Recurrent Temporal Deep Belief Network: stacked RTRBMs with an IIC clustering head."""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import learnergy.utils.exception as e
from learnergy.core import Dataset, Model
from learnergy.utils import logging

from sit_fuse_rtrbm.temporal.rt_crbm_variance_gaussian_rbm import RTCRBMVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_gated_variance_gaussian_rbm import RTGatedVarianceGaussianRBM
from sit_fuse_rtrbm.temporal.rt_variance_gaussian_rbm import RTVarianceGaussianRBM

logger = logging.get_logger(__name__)


# Registry of supported RTRBM types, mirroring DBN's MODELS dict.
RT_MODELS = {
    "variance_gaussian": RTVarianceGaussianRBM,
    "gated_variance_gaussian": RTGatedVarianceGaussianRBM,
    "crbm_variance_gaussian": RTCRBMVarianceGaussianRBM,
}


class IICClusteringHead(nn.Module):
    """IIC-compatible clustering head: FC layers trained with the IIC loss."""

    def __init__(
        self,
        n_input: int,
        n_clusters: int,
        n_hidden: int = 256,
        noise_std: float = 0.1,
    ) -> None:
        super(IICClusteringHead, self).__init__()

        self.noise_std = noise_std

        self.fc = nn.Sequential(
            nn.Linear(n_input, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_clusters),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns soft cluster assignments for input embeddings."""
        return self.fc(x)

    def perturb(self, x: torch.Tensor) -> torch.Tensor:
        """Adds Gaussian noise to encoder output for IIC perturbation."""
        return x + torch.randn_like(x) * self.noise_std

    @staticmethod
    def iic_loss(p: torch.Tensor, p_perturbed: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """IIC loss (negative mutual information, Ji et al. 2019)."""
        p_joint = torch.einsum("bi,bj->ij", p, p_perturbed) / p.shape[0]
        p_joint = (p_joint + p_joint.t()) / 2  # symmetrize
        p_joint = torch.clamp(p_joint, min=eps)

        p_i = p_joint.sum(dim=1, keepdim=True)
        p_j = p_joint.sum(dim=0, keepdim=True)

        mi = (p_joint * (torch.log(p_joint) -
              torch.log(p_i) - torch.log(p_j))).sum()

        return -mi


class RTDBN(Model):
    """Stacks RTRBMs into a deep model, adapted from learnergy's DBN for temporal sequences."""

    def __init__(
        self,
        model: Tuple[str, ...] = ("variance_gaussian",),
        n_visible: int = 78,
        n_hidden: Tuple[int, ...] = (64,),
        steps: Tuple[int, ...] = (1,),
        learning_rate: Tuple[float, ...] = (0.001,),
        momentum: Tuple[float, ...] = (0.0,),
        decay: Tuple[float, ...] = (0.0,),
        temperature: Tuple[float, ...] = (1.0,),
        use_gpu: bool = False,
        n_clusters: int = 10,
        cluster_hidden: int = 256,
        noise_std: float = 0.1,
    ) -> None:
        """Mirrors DBN.__init__, adapted for RTRBM layers plus the IIC clustering head."""
        logger.info("Overriding class: Model -> RTDBN.")

        super(RTDBN, self).__init__(use_gpu=use_gpu)

        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.n_layers = len(n_hidden)

        self.steps = steps
        self.lr = learning_rate
        self.momentum = momentum
        self.decay = decay
        self.T = temperature

        if not isinstance(model, tuple):
            model = (model,)

        self.models = nn.ModuleList([])
        for i in range(self.n_layers):
            n_input = self.n_visible if i == 0 else self.n_hidden[i - 1]

            if model[i] not in RT_MODELS:
                raise e.ValueError(
                    f"Model '{model[i]}' not supported. "
                    f"Choose from: {list(RT_MODELS.keys())}"
                )

            m = RT_MODELS[model[i]](
                n_visible=n_input,
                n_hidden=self.n_hidden[i],
                steps=self.steps[i],
                learning_rate=self.lr[i],
                momentum=self.momentum[i],
                decay=self.decay[i],
                temperature=self.T[i],
                use_gpu=use_gpu,
            )
            self.models.append(m)

        self.clustering_head = IICClusteringHead(
            n_input=self.n_hidden[-1],
            n_clusters=n_clusters,
            n_hidden=cluster_hidden,
            noise_std=noise_std,
        )

        if self.device == "cuda":
            self.cuda()

        logger.info("Class overrided.")
        logger.debug("Number of layers: %d.", self.n_layers)

    @property
    def n_visible(self) -> int:
        return self._n_visible

    @n_visible.setter
    def n_visible(self, n_visible: int) -> None:
        if n_visible <= 0:
            raise e.ValueError("`n_visible` should be > 0")
        self._n_visible = n_visible

    @property
    def n_hidden(self) -> Tuple[int, ...]:
        return self._n_hidden

    @n_hidden.setter
    def n_hidden(self, n_hidden: Tuple[int, ...]) -> None:
        self._n_hidden = n_hidden

    @property
    def n_layers(self) -> int:
        return self._n_layers

    @n_layers.setter
    def n_layers(self, n_layers: int) -> None:
        if n_layers <= 0:
            raise e.ValueError("`n_layers` should be > 0")
        self._n_layers = n_layers

    def sample(
        self, n_samples: int = 1, n_steps: int = 10, gibbs_steps: int = 100
    ) -> torch.Tensor:
        """Generates sequences via Gibbs sampling at the top layer, then a
        single top-down ancestral pass through the frozen lower layers
        (standard DBN generation, per-timestep since visible_sampling
        carries no recurrent state). Reduces to the old single-layer
        delegation when n_layers == 1.
        """
        if self.n_layers > 1 and any(isinstance(m, RTCRBMVarianceGaussianRBM) for m in self.models[:-1]):
            raise e.ValueError(
                "Multi-layer sampling is not supported when a lower layer is a CRBM variant "
                "(its visible_sampling requires a history window)."
            )

        with torch.no_grad():
            current = self.models[-1].sample(
                n_samples=n_samples, n_steps=n_steps, gibbs_steps=gibbs_steps
            )

            for i in range(self.n_layers - 2, -1, -1):
                current = self._decode_sequence(self.models[i], current)

        return current

    def _decode_sequence(
        self, model: torch.nn.Module, hidden_seq: torch.Tensor
    ) -> torch.Tensor:
        """Single ancestral pass: applies a frozen layer's visible_sampling
        per timestep to map its hidden-space sequence down to its visible space.
        """
        outputs = []
        for t in range(hidden_seq.shape[1]):
            states, _ = model.visible_sampling(hidden_seq[:, t, :])
            outputs.append(states.unsqueeze(1))

        return torch.cat(outputs, dim=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes a sequence through all RTRBM layers, mean-pooled over time."""
        h = x
        for model in self.models:
            h = model.forward(h)  # (batch, seq_len, n_hidden_i)

        embedding = h.mean(dim=1)

        return embedding

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes sequences and produces cluster assignments."""
        embeddings = self.encode(x)
        cluster_probs = self.clustering_head(embeddings)
        return embeddings, cluster_probs

    def fit(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int = 32,
        epochs: Tuple[int, ...] = (30,),
        warmup_epochs: Tuple[int, ...] = (15,),
    ) -> List[torch.Tensor]:
        """Trains each RTRBM layer via greedy layer-wise pre-training: each
        layer trains to convergence, freezes, then its hidden output becomes
        the next layer's training data.
        """
        if len(epochs) != self.n_layers:
            raise e.SizeError(
                f"`epochs` should have size equal to {self.n_layers}"
            )

        mse_per_layer = []
        current_dataset = dataset

        for i, model in enumerate(self.models):
            logger.info("Fitting RTDBN layer %d/%d ...", i + 1, self.n_layers)

            has_sigma = hasattr(model, "sigma")
            warmup = (warmup_epochs[i] if i < len(warmup_epochs) else 0) if has_sigma else 0
            full = epochs[i] - warmup

            if warmup > 0:
                model.sigma.requires_grad_(False)
                model.fit(current_dataset, batch_size=batch_size, epochs=warmup)
                model.sigma.requires_grad_(True)
            elif has_sigma:
                model.sigma.requires_grad_(True)

            model.fit(current_dataset, batch_size=batch_size, epochs=full)

            mse_per_layer.append(model.history["mse"][-1])

            if i < self.n_layers - 1:
                for param in model.parameters():
                    param.requires_grad_(False)
                current_dataset = self._encode_dataset(current_dataset, model, batch_size)

        for model in self.models:
            for param in model.parameters():
                param.requires_grad_(True)

        return mse_per_layer

    def _encode_dataset(
        self, dataset: torch.utils.data.Dataset, model: torch.nn.Module, batch_size: int
    ) -> Dataset:
        """Encodes a dataset once through a frozen layer to build the next
        layer's training data; torch.no_grad() avoids an autograd graph
        through the frozen params.
        """
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        model.eval()
        all_encoded = []
        all_targets = []
        with torch.no_grad():
            for samples, targets in loader:
                if self.device == "cuda":
                    samples = samples.cuda()
                encoded = model.forward(samples)  # (batch, seq_len, n_hidden_i)
                all_encoded.append(encoded.cpu())
                all_targets.append(targets)
        model.train()

        encoded_data = torch.cat(all_encoded, dim=0)
        targets_data = torch.cat(all_targets, dim=0)

        return Dataset(encoded_data, targets_data, None, show_log=False)

    def fit_clustering_head(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int = 32,
        epochs: int = 20,
        learning_rate: float = 0.001,
    ) -> List[float]:
        """Trains the IIC clustering head on the frozen RTRBM encoder."""
        for model in self.models:
            for param in model.parameters():
                param.requires_grad_(False)

        optimizer = torch.optim.Adam(
            self.clustering_head.parameters(), lr=learning_rate
        )

        batches = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )

        loss_history = []

        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0

            for samples, _ in tqdm(batches, desc=f"IIC epoch {epoch+1}/{epochs}"):
                if self.device == "cuda":
                    samples = samples.cuda()

                with torch.no_grad():
                    embeddings = self.encode(samples)

                # Noise scaled to 10% of per-batch embedding std.
                emb_std = embeddings.std().item()
                adaptive_noise = max(emb_std * 0.1, 1e-4)

                perturbed = embeddings + \
                    torch.randn_like(embeddings) * adaptive_noise

                p = self.clustering_head(embeddings.detach())
                p_perturbed = self.clustering_head(perturbed.detach())

                loss = IICClusteringHead.iic_loss(p, p_perturbed)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            loss_history.append(avg_loss)
            self.dump(iic_loss=avg_loss)

            logger.info("IIC Epoch %d/%d | Loss: %.4f",
                        epoch + 1, epochs, avg_loss)

        for model in self.models:
            for param in model.parameters():
                param.requires_grad_(True)

        return loss_history

    def fit_clustering_kmeans(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int = 32,
        n_init: int = 10,
    ) -> torch.Tensor:
        """Clusters temporal embeddings using k-means (a practical alternative to IIC)."""
        from sklearn.cluster import KMeans

        embeddings, _ = self.get_cluster_assignments(dataset, batch_size)
        emb_np = embeddings.numpy()

        km = KMeans(
            n_clusters=self.clustering_head.fc[-2].out_features,
            n_init=n_init,
            random_state=42,
        )
        assignments = km.fit_predict(emb_np)

        return torch.from_numpy(assignments)

    def get_cluster_assignments(
        self, dataset: torch.utils.data.Dataset, batch_size: int = 32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns cluster assignments and embeddings for a full dataset."""
        batches = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )

        all_embeddings = []
        all_assignments = []

        with torch.no_grad():
            for samples, _ in tqdm(batches):
                if self.device == "cuda":
                    samples = samples.cuda()

                embeddings, cluster_probs = self.forward(samples)
                assignments = torch.argmax(cluster_probs, dim=1)

                all_embeddings.append(embeddings)
                all_assignments.append(assignments)

        return (
            torch.cat(all_embeddings, dim=0),
            torch.cat(all_assignments, dim=0),
        )
