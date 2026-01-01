# train/train_pipes_lodo.py

import os
import sys
import json
import copy
from typing import Tuple, Dict, Any

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

# Make sure project root (.. from train/) is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data import build_default_pipe_and_gear_datasets
from models.tinynet1d import TinyNet1DClassifier


# ------------------------------------------------------------
# Splitting utility (no overlap, so random is OK)
# ------------------------------------------------------------

def split_dataset(ds, train_ratio: float = 0.8) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
   
    n_total = len(ds)
    n_train = int(n_total * train_ratio)
    n_val = n_total - n_train
    return random_split(ds, [n_train, n_val])


# ------------------------------------------------------------
# Training / evaluation loops
# ------------------------------------------------------------

def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device):
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y, d in loader:
        x = x.to(device)
        y = y.to(device)
        # d (domain id) not used here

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


def eval_model(model: nn.Module,
               loader: DataLoader,
               device: torch.device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x, y, d in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


# ------------------------------------------------------------
# LODO experiment
# ------------------------------------------------------------

def run_lodo_experiment(
    train_ds,
    val_in_ds,
    test_out_ds,
    exp_name: str,
    device: torch.device,
    num_epochs: int = 15,
) -> Dict[str, Any]:
    """
    LODO-style experiment:
      - train on train_ds (one domain)
      - validate on val_in_ds (same domain, in-domain)
      - test on test_out_ds (different domain, out-of-domain)
    """

    # Handle Subset vs raw dataset to get meta info
    base_ds = train_ds.dataset if hasattr(train_ds, "dataset") else train_ds
    num_classes = len(base_ds.class_names)
    in_channels = len(base_ds.signal_cols)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_in_loader = DataLoader(val_in_ds, batch_size=128, shuffle=False, num_workers=0)
    test_out_loader = DataLoader(test_out_ds, batch_size=128, shuffle=False, num_workers=0)

    model = TinyNet1DClassifier(in_channels=in_channels, num_classes=num_classes, feat_dim=64)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best_val_acc = 0.0
    best_state = None

    print(f"\n===== LODO experiment: {exp_name} =====")

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_in_loss, val_in_acc = eval_model(model, val_in_loader, device)

        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train loss: {train_loss:.4f} | acc: {train_acc:.4f}")
        print(f"  In-domain val loss: {val_in_loss:.4f} | acc: {val_in_acc:.4f}")

        if val_in_acc > best_val_acc:
            best_val_acc = val_in_acc
            best_state = {
                "model_state": copy.deepcopy(model.state_dict()),
                "num_classes": num_classes,
                "in_channels": in_channels,
            }

    # Load best val-in model (by accuracy)
    if best_state is not None:
        model.load_state_dict(best_state["model_state"])

    # Final evaluation using the best checkpoint
    val_in_loss, val_in_acc = eval_model(model, val_in_loader, device)
    test_out_loss, test_out_acc = eval_model(model, test_out_loader, device)

    print(f"\n===== {exp_name} RESULTS =====")
    print(f"  Best in-domain val acc: {best_val_acc:.4f}")
    print(f"  Final in-domain val acc: {val_in_acc:.4f}")
    print(f"  Out-of-domain test acc: {test_out_acc:.4f}")

    # Save checkpoint
    os.makedirs("results", exist_ok=True)
    ckpt_path = os.path.join("results", f"tinydg_lodo_{exp_name.replace(' ', '_')}.pt")
    torch.save(best_state, ckpt_path)
    print(f"  ✅ Saved best checkpoint to {ckpt_path}")

    # Return metrics for JSON summary
    return {
        "exp_name": exp_name,
        "best_in_domain_acc": float(best_val_acc),
        "final_in_domain_acc": float(val_in_acc),
        "out_of_domain_acc": float(test_out_acc),
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # IMPORTANT: stride = window_size -> no overlap
    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=256,   # <-- changed from 128 to 256
        drop_last=True,
    )
    ds_half = datasets["pipe_half"]   # domain 0
    ds_one = datasets["pipe_one"]     # domain 1

    print(f"pipe_half: {len(ds_half)} windows (domain 0)")
    print(f"pipe_one:  {len(ds_one)} windows (domain 1)")

    # Random split is now safe because there is no overlap between windows
    ds_half_train, ds_half_val = split_dataset(ds_half, train_ratio=0.8)
    ds_one_train, ds_one_val = split_dataset(ds_one, train_ratio=0.8)

    # Experiment 1: train on half, test on one
    res_half_to_one = run_lodo_experiment(
        train_ds=ds_half_train,
        val_in_ds=ds_half_val,
        test_out_ds=ds_one_val,
        exp_name="train_half_test_one",
        device=device,
        num_epochs=15,
    )

    # Experiment 2: train on one, test on half
    res_one_to_half = run_lodo_experiment(
        train_ds=ds_one_train,
        val_in_ds=ds_one_val,
        test_out_ds=ds_half_val,
        exp_name="train_one_test_half",
        device=device,
        num_epochs=15,
    )

    # Save JSON summary for later analysis / tables
    summary = {
        "pipe_half_windows": len(ds_half),
        "pipe_one_windows": len(ds_one),
        "experiments": [
            res_half_to_one,
            res_one_to_half,
        ],
    }

    os.makedirs("results", exist_ok=True)
    json_path = os.path.join("results", "pipe_lodo_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ Saved LODO summary to {json_path}")


if __name__ == "__main__":
    main()
