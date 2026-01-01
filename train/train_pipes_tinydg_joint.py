# train/train_pipes_tinydg_joint.py

import os
import sys
import copy
import json

import torch
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset

# Make sure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data import build_default_pipe_and_gear_datasets
from models.tinydg_net import TinyDGNet


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y, d in loader:
        x = x.to(device)
        y = y.to(device)
        d = d.to(device)

        optimizer.zero_grad()
        logits = model(x, d)  # pass domain ids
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


def eval_model(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    dom_correct = {}
    dom_total = {}

    with torch.no_grad():
        for x, y, d in loader:
            x = x.to(device)
            y = y.to(device)
            d = d.to(device)

            logits = model(x, d)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

            # per-domain stats
            for dom_id in d.unique().tolist():
                mask = (d == dom_id)
                dom_correct[dom_id] = dom_correct.get(dom_id, 0) + (preds[mask] == y[mask]).sum().item()
                dom_total[dom_id] = dom_total.get(dom_id, 0) + mask.sum().item()

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    per_domain_acc = {int(k): dom_correct[k] / dom_total[k] for k in dom_correct}

    return avg_loss, avg_acc, per_domain_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Non-overlapping windows: stride = window_size
    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=256,
        drop_last=True,
    )
    ds_half = datasets["pipe_half"]   # domain 0
    ds_one = datasets["pipe_one"]     # domain 1

    print(f"pipe_half: {len(ds_half)} windows (domain 0)")
    print(f"pipe_one:  {len(ds_one)} windows (domain 1)")

    # Joint dataset with both domains
    joint_dataset = ConcatDataset([ds_half, ds_one])

    # Single train/val split on the joint dataset (simple but fine here)
    n_total = len(joint_dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train

    train_ds, val_ds = torch.utils.data.random_split(joint_dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    # Meta info (same for both pipe domains)
    base_ds = ds_half
    num_classes = len(base_ds.class_names)
    in_channels = len(base_ds.signal_cols)
    num_domains = 2  # half + one

    model = TinyDGNet(
        in_channels=in_channels,
        num_classes=num_classes,
        num_domains=num_domains,
        feat_dim=64,
        dom_emb_dim=8,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    num_epochs = 20
    best_val_acc = 0.0
    best_state = None
    history = []

    for epoch in range(1, num_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc, per_dom_acc = eval_model(model, val_loader, device)

        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train loss: {tr_loss:.4f} | acc: {tr_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f} | acc: {val_acc:.4f}")
        print(f"  Val per-domain acc: {per_dom_acc}")

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_per_domain_acc": {str(k): float(v) for k, v in per_dom_acc.items()},
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            os.makedirs("results", exist_ok=True)
            ckpt_path = os.path.join("results", "tinydg_pipes_joint_tinydgnet_best.pt")
            torch.save({
                "model_state": best_state,
                "num_classes": num_classes,
                "in_channels": in_channels,
                "num_domains": num_domains,
            }, ckpt_path)
            print(f"  ✅ Saved new best model to {ckpt_path}")

    # Save training history
    os.makedirs("results", exist_ok=True)
    hist_path = os.path.join("results", "pipes_joint_tinydgnet_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n✅ Saved training history to {hist_path}")


if __name__ == "__main__":
    main()
