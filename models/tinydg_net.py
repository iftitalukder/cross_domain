# models/tinydg_net.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tinynet1d import TinyNet1DEncoder  # reuse your existing encoder


class TinyDGNet(nn.Module):
    """
    TinyDGNet: TinyML-friendly domain-generalization architecture.

    Components:
      - Shared TinyNet1D encoder: x -> h (B, F)
      - Domain embedding: d -> e_d (B, K)
      - FiLM-style modulation: (h, e_d) -> h_tilde (B, F)
      - Classifier head: h_tilde -> logits (B, C)

    Forward:
      logits = model(x, d)
      or
      logits, h_tilde = model(x, d, return_features=True)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_domains: int,
        feat_dim: int = 64,
        dom_emb_dim: int = 8,
    ):
        super().__init__()

        # Shared encoder (same as TinyNet1DClassifier encoder)
        self.encoder = TinyNet1DEncoder(in_channels=in_channels, feat_dim=feat_dim)

        # Feature normalization before modulation
        self.feat_norm = nn.LayerNorm(feat_dim)

        # Domain embedding table: D domains -> R^{dom_emb_dim}
        self.domain_emb = nn.Embedding(num_domains, dom_emb_dim)

        # FiLM generator: dom_emb_dim -> 2 * feat_dim (gamma + beta)
        self.film = nn.Linear(dom_emb_dim, 2 * feat_dim)

        # Classification head
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x, d, return_features: bool = False):
        """
        x: (B, C, T)   - input signal
        d: (B,)        - domain ids (LongTensor), e.g. 0, 1, 2
        return_features: if True, also return modulated features h_tilde
        """
        # 1) Shared encoder
        h = self.encoder(x)           # (B, F)

        # 2) Normalize features
        h_norm = self.feat_norm(h)    # (B, F)

        # 3) Domain embedding
        #    d must be LongTensor with values in [0, num_domains-1]
        e = self.domain_emb(d)        # (B, dom_emb_dim)

        # 4) FiLM parameters
        film_params = self.film(e)    # (B, 2F)
        gamma, beta = torch.chunk(film_params, chunks=2, dim=-1)  # each (B, F)

        # 5) Domain-conditioned modulation
        h_tilde = gamma * h_norm + beta  # (B, F)

        # 6) Classifier
        logits = self.head(h_tilde)   # (B, C)

        if return_features:
            return logits, h_tilde
        return logits
