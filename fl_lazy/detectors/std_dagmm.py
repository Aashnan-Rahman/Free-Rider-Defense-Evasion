"""STD-DAGMM (Lin, Du, Liu 2019, arXiv:1911.12560), update-only adapter.

The network and objective are ported from the in-house SPARCFL reimplementation
(comparison/std_dagmm.py), which is paper-guided and not author code:
widths 128/64/32, K = 3 mixture components, energy weight 0.1, covariance weight
0.005 (settings reported by FRIDA, arXiv:2410.05020). The symmetric decoder,
estimation width 10, dropout 0.5 and Adam rate 0.001 are reproduction choices.

The default persistent detector trains on each round's updates for a fixed
number of full-batch steps. The median/MAD rule on the sample energy sets the
flag threshold. A fresh fit per round is also available.
"""

import math

import torch
from torch import nn

from .base import Detector, mad_flags


class StdDagmm(nn.Module):
    def __init__(self, input_dim, widths=(128, 64, 32), components=3, ridge=1e-6):
        super().__init__()
        self.ridge = ridge

        def network(sizes):
            layers = []
            for i, (left, right) in enumerate(zip(sizes, sizes[1:])):
                layers.append(nn.Linear(left, right))
                if i < len(sizes) - 2:
                    layers.append(nn.Tanh())
            return nn.Sequential(*layers)

        self.encoder = network((input_dim, *widths))
        self.decoder = network((*reversed(widths), input_dim))
        self.estimation = nn.Sequential(
            nn.Linear(widths[-1] + 3, 10), nn.Tanh(), nn.Dropout(0.5),
            nn.Linear(10, components), nn.Softmax(dim=1),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        relative = (x - reconstruction).norm(dim=1) / x.norm(dim=1).clamp_min(1e-12)
        cosine = nn.functional.cosine_similarity(x, reconstruction, dim=1, eps=1e-12)
        std = x.std(dim=1, correction=0)
        z = torch.cat((latent, relative[:, None], cosine[:, None], std[:, None]), dim=1)
        return reconstruction, z, self.estimation(z)

    def mixture(self, z, gamma):
        z, gamma = z.double(), gamma.double()
        mass = gamma.sum(0).clamp_min(1e-12)
        phi = mass / mass.sum()
        mu = gamma.T @ z / mass[:, None]
        difference = z[:, None, :] - mu[None, :, :]
        covariance = torch.einsum("nk,nkd,nke->kde", gamma, difference, difference) / mass[:, None, None]
        covariance = (covariance + covariance.transpose(-1, -2)) / 2
        covariance = covariance + self.ridge * torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
        return phi, mu, covariance

    @staticmethod
    def energy(z, mixture):
        phi, mu, covariance = mixture
        z = z.double()
        cholesky = torch.linalg.cholesky(covariance)
        difference = (z[:, None, :] - mu[None, :, :]).permute(1, 2, 0)
        whitened = torch.linalg.solve_triangular(cholesky, difference, upper=False)
        quadratic = whitened.square().sum(1).T
        logdet = 2 * cholesky.diagonal(dim1=-2, dim2=-1).log().sum(1)
        logp = phi.log()[None, :] - 0.5 * (quadratic + logdet[None, :] + z.shape[1] * math.log(2 * math.pi))
        return -torch.logsumexp(logp, dim=1)

    def objective(self, x, reconstruction, z, gamma):
        mixture = self.mixture(z, gamma)
        energy = self.energy(z, mixture)
        penalty = mixture[2].diagonal(dim1=-2, dim2=-1).reciprocal().sum()
        return nn.functional.mse_loss(reconstruction, x) + 0.1 * energy.mean() + 0.005 * penalty


class StdDagmmDetector(Detector):
    """fit "persistent" (default): one network, trained for `steps` full-batch steps on
    each round's updates before scoring them, so it accumulates evidence over rounds.
    fit "fresh": a new network per round; with 50 updates the 35-dimensional mixture
    overfits and the energy barely separates clients."""

    name = "std-dagmm"

    def __init__(self, steps=100, seed=0, fit="persistent"):
        self.steps, self.seed, self.fit = steps, seed, fit
        self.network = self.optimizer = None

    def describe(self):
        return {**super().describe(), "fit": self.fit, "steps_per_round": self.steps,
                "optimizer": "Adam lr 0.001, full batch", "threshold": "median + 3.5 * 1.4826 * MAD of energy"}

    def __call__(self, updates, round_id):
        devices = [updates.device] if updates.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed * 1_000_003 + round_id)
            if self.network is None or self.fit == "fresh":
                self.network = StdDagmm(updates.shape[1]).to(updates.device)
                self.optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-3)
            network, optimizer = self.network, self.optimizer
            network.train()
            x = updates.float()
            with torch.enable_grad():
                for _ in range(self.steps):
                    optimizer.zero_grad(set_to_none=True)
                    reconstruction, z, gamma = network(x)
                    loss = network.objective(x, reconstruction, z, gamma)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite STD-DAGMM objective")
                    loss.backward()
                    optimizer.step()
            network.eval()
            with torch.no_grad():
                _, z, gamma = network(x)
                energy = network.energy(z, network.mixture(z, gamma)).float()
        if not torch.isfinite(energy).all():
            raise FloatingPointError("Nonfinite STD-DAGMM energy")
        return mad_flags(energy)
