import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------
#  Depthwise conv block
# ------------------------
class DWConv(nn.Module):
    """Depthwise + pointwise 1D conv block with BN + ReLU."""
    def __init__(self, in_ch, out_ch, k):
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, k, padding=k // 2, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return F.relu(x, inplace=True)


# ------------------------
#  Tiny Encoder
# ------------------------
class TinyEncoder(nn.Module):
    """
    Tiny 1D encoder.
    Input:  (B, C, T)
    Output: (B, feat_dim)
    """
    def __init__(self, in_ch: int = 3, feat_dim: int = 96):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.ds1 = DWConv(32, 64, k=7)
        self.pool1 = nn.AvgPool1d(kernel_size=4)
        self.ds2 = DWConv(64, feat_dim, k=5)
        self.pool2 = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = feat_dim

    def forward(self, x):
        """
        x: (B, C, T)
        returns: z (B, feat_dim)
        """
        x = self.conv1(x)
        x = self.ds1(x)
        x = self.pool1(x)
        x = self.ds2(x)
        x = self.pool2(x)      # (B, feat_dim, 1)
        x = x.squeeze(-1)      # (B, feat_dim)
        return x


# ------------------------
#  Domain Adapter
# ------------------------
class DomainAdapter(nn.Module):
    """
    Tiny domain-specific adapter:
      z_tilde = z + scale_d * z + bias_d
    scale_d, bias_d: vectors of length feat_dim (2 * feat_dim params).
    """
    def __init__(self, feat_dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(feat_dim))  # w_d
        self.bias = nn.Parameter(torch.zeros(feat_dim))   # b_d

    def forward(self, z):
        """
        z: (B, feat_dim)
        returns: z_tilde (B, feat_dim)
        """
        return z + self.scale * z + self.bias


# ------------------------
#  Classifier Head
# ------------------------
class ClassifierHead(nn.Module):
    """
    Minimal classifier: linear layer from feat_dim to num_classes.
    """
    def __init__(self, feat_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, z_tilde):
        return self.fc(z_tilde)  # logits (B, K)


# ------------------------
#  TinyDG wrapper
# ------------------------
class TinyDGModel(nn.Module):
    """
    TinyDG = shared encoder + per-domain adapters + shared classifier head.

    domain_ids must match keys in adapters (e.g., "half", "one", "low_speed", "high_speed").
    """
    def __init__(
        self,
        in_ch: int,
        num_classes: int,
        domain_ids,
        feat_dim: int = 96,
    ):
        super().__init__()
        self.encoder = TinyEncoder(in_ch=in_ch, feat_dim=feat_dim)
        self.adapters = nn.ModuleDict({
            d_id: DomainAdapter(feat_dim) for d_id in domain_ids
        })
        self.head = ClassifierHead(feat_dim, num_classes)

        # Optional: class prototypes (used only in loss if you want)
        self.prototypes = nn.Parameter(
            torch.zeros(num_classes, feat_dim), requires_grad=True
        )

    def forward(self, x, domain_id: str):
        """
        x: (B, C, T)
        domain_id: string key matching adapters (e.g. "half", "one")
        returns: logits, z, z_tilde
        """
        z = self.encoder(x)                  # (B, feat_dim)
        adapter = self.adapters[domain_id]   # pick adapter
        z_tilde = adapter(z)                 # (B, feat_dim)
        logits = self.head(z_tilde)          # (B, num_classes)
        return logits, z, z_tilde
