# train/train_pipes_joint.py

import os
import sys
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split, ConcatDataset

# Make sure root (.. from train/) is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data import build_default_pipe_and_gear_datasets
from models.tinynet1d import TinyNet1DClassifier


def split_dataset(ds, train_ratio: float = 0.8) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    n_total = len(ds)
    n_train = int(n_total * train_ratio)
    n_val = n_total - n_train
    return random_split(ds, [n_train, n_val])


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y, d in loader:
        x = x.to(device)      # (B, C, T)
        y = y.to(device)      # (B,)
        # d is domain id, currently unused

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_samples += x.size(0)

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def eval_one_epoch(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # Also track per-domain accuracy to see DG behavior a bit
    domain_correct = {}
    domain_total = {}

    with torch.no_grad():
        for x, y, d in loader:
            x = x.to(device)
            y = y.to(device)
            d = d.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

            for dom in d.unique().tolist():
                mask = (d == dom)
                dom_correct = (preds[mask] == y[mask]).sum().item()
                dom_total = mask.sum().item()
                domain_correct[dom] = domain_correct.get(dom, 0) + dom_correct
                domain_total[dom] = domain_total.get(dom, 0) + dom_total

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    per_domain_acc = {
        int(dom): domain_correct[dom] / domain_total[dom]
        for dom in domain_correct
    }

    return avg_loss, avg_acc, per_domain_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1) Load datasets (we only use pipe domains here)
    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=128,
        drop_last=True,
    )
    ds_half = datasets["pipe_half"]
    ds_one = datasets["pipe_one"]

    print(f"pipe_half: {len(ds_half)} windows")
    print(f"pipe_one:  {len(ds_one)} windows")

    num_classes = len(ds_half.class_names)  # 6
    in_channels = len(ds_half.signal_cols)  # 3 (x,y,z)

    # 2) Split each domain into train/val
    ds_half_train, ds_half_val = split_dataset(ds_half, train_ratio=0.8)
    ds_one_train, ds_one_val = split_dataset(ds_one, train_ratio=0.8)

    # 3) Build joint train/val
    train_dataset = ConcatDataset([ds_half_train, ds_one_train])
    val_dataset = ConcatDataset([ds_half_val, ds_one_val])

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=0)

    # 4) Model, optimizer
    model = TinyNet1DClassifier(in_channels=in_channels, num_classes=num_classes, feat_dim=64)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    num_epochs = 15
    best_val_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc, per_dom_acc = eval_one_epoch(model, val_loader, device)

        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train loss: {train_loss:.4f} | acc: {train_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f} | acc: {val_acc:.4f}")
        print(f"  Val per-domain acc: {per_dom_acc}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs("results", exist_ok=True)
            ckpt_path = os.path.join("results", "tinydg_pipes_joint_best.pt")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "num_classes": num_classes,
                    "in_channels": in_channels,
                },
                ckpt_path,
            )
            print(f"  ✅ Saved new best model to {ckpt_path}")


if __name__ == "__main__":
    main()
