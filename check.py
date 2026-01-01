# scripts/compute_param_count.py
import importlib.util
import torch
import os
import sys

# adjust path if needed — this ensures project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if __file__ else os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# === Options: set these to match the config you used for experiments ===
IN_CHANNELS = 3        # usually 3 for tri-axial sensors
NUM_CLASSES = 4        # set to your dataset's number of classes
NUM_DOMAINS = 2        # e.g., pipe_half / pipe_one
FEAT_DIM = 64
DOM_EMB_DIM = 8

# === Import your model directly as used in training ===
# For example, if training used models.tinydg_net.TinyDGNet:
from models.tinydg_net import TinyDGNet

# Instantiate with same args used in training
model = TinyDGNet(
    in_channels=IN_CHANNELS,
    num_classes=NUM_CLASSES,
    num_domains=NUM_DOMAINS,
    feat_dim=FEAT_DIM,
    dom_emb_dim=DOM_EMB_DIM,
)

def count_params(m):
    return sum(p.numel() for p in m.parameters())

def bytes_fp32(n_params):
    return n_params * 4

n_params = count_params(model)
print("Model class:", model.__class__.__name__)
print("Configuration: in_ch={}, num_classes={}, num_domains={}, feat_dim={}, dom_emb_dim={}".format(
    IN_CHANNELS, NUM_CLASSES, NUM_DOMAINS, FEAT_DIM, DOM_EMB_DIM))
print(f"Total parameters: {n_params:,} ({n_params/1000:.2f}k)")
print(f"Estimated FP32 size: {bytes_fp32(n_params)/1024:.1f} KB")
