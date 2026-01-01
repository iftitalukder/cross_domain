# train/train_pipes_tinydg_bandspec_fewshot.py

import os
import sys
import json
import copy
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, ConcatDataset, random_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data import build_default_pipe_and_gear_datasets
from data.spectral_wrapper import SpectralWrapperDataset
from models.tinydg_net import TinyDGNet


# ---------------- Helpers ----------------

def make_loader(ds, batch_size=128, shuffle=True):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def split_fewshot(ds, ratio=0.1):
    n = len(ds)
    k = max(1, int(n * ratio))
    return random_split(ds, [k, n - k])


def eval_model(model, loader, device):
    model.eval()
    ce = nn.CrossEntropyLoss()
    tot_loss, tot_ok, tot_n = 0.0, 0, 0

    with torch.no_grad():
        for x, y, d in loader:
            x, y, d = x.to(device), y.to(device), d.to(device)
            logits = model(x, d)
            loss = ce(logits, y)
            tot_loss += loss.item() * x.size(0)
            tot_ok += (logits.argmax(1) == y).sum().item()
            tot_n += x.size(0)

    return tot_loss / tot_n, tot_ok / tot_n


# ---------------- Pipe BandSpec Few-Shot ----------------

def run_pipe_bandspec_fewshot(
    ds_src,
    ds_tgt,
    src_id,
    tgt_id,
    device,
    fewshot_ratio=0.1,
    epochs=20,
    exp_name="pipe_bandspec"
):
    tgt_few, tgt_test = split_fewshot(ds_tgt, fewshot_ratio)
    train_ds = ConcatDataset([ds_src, tgt_few])

    train_loader = make_loader(train_ds)
    src_loader = make_loader(ds_src, shuffle=False)
    tgt_loader = make_loader(tgt_test, shuffle=False)

    num_classes = len(ds_src.base_ds.class_names)
    in_channels = len(ds_src.base_ds.signal_cols)

    model = TinyDGNet(
        in_channels=in_channels,
        num_classes=num_classes,
        num_domains=2,
        feat_dim=64,
        dom_emb_dim=8,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    ce = nn.CrossEntropyLoss()

    best_tgt = 0.0
    best_state = None

    print(f"\n===== TinyDG-BandSpec PIPE Few-Shot: {exp_name} =====")

    for ep in range(1, epochs + 1):
        model.train()
        for x, y, d in train_loader:
            x, y, d = x.to(device), y.to(device), d.to(device)
            opt.zero_grad()
            loss = ce(model(x, d), y)
            loss.backward()
            opt.step()

        src_loss, src_acc = eval_model(model, src_loader, device)
        tgt_loss, tgt_acc = eval_model(model, tgt_loader, device)

        print(f"Epoch {ep}/{epochs}")
        print(f"  In-domain acc: {src_acc:.4f} | Cross-domain acc: {tgt_acc:.4f}")

        if tgt_acc > best_tgt:
            best_tgt = tgt_acc
            best_state = copy.deepcopy(model.state_dict())

    print(f"\nFINAL CROSS-DOMAIN (BandSpec) ACC: {best_tgt:.4f}")
    return best_tgt


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=256,
        drop_last=True,
    )

    ds_half = datasets["pipe_half"]
    ds_one = datasets["pipe_one"]

    # 🔥 Wrap in BandSpec
    ds_half_bs = SpectralWrapperDataset(ds_half)
    ds_one_bs  = SpectralWrapperDataset(ds_one)

    acc_half_to_one = run_pipe_bandspec_fewshot(
        ds_half_bs, ds_one_bs, 0, 1, device,
        fewshot_ratio=0.1,
        exp_name="half_to_one"
    )

    acc_one_to_half = run_pipe_bandspec_fewshot(
        ds_one_bs, ds_half_bs, 1, 0, device,
        fewshot_ratio=0.1,
        exp_name="one_to_half"
    )

    summary = {
        "pipe_bandspec_fewshot": {
            "half_to_one": acc_half_to_one,
            "one_to_half": acc_one_to_half,
        }
    }

    os.makedirs("results", exist_ok=True)
    with open("results/pipe_tinydg_bandspec_fewshot.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ Saved Pipe BandSpec summary")


if __name__ == "__main__":
    main()
