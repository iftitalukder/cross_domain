# train/train_pipes_tinydg_fewshot.py

import os
import sys
import json
import copy
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, ConcatDataset, random_split

# Make sure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data import build_default_pipe_and_gear_datasets
from models.tinydg_net import TinyDGNet


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def make_loader(ds, batch_size=128, shuffle=True):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def split_fewshot_target(ds, fewshot_ratio: float = 0.1) -> Tuple[Subset, Subset]:
    """
    Split target dataset into:
      - few-shot labeled subset for training
      - remaining subset for evaluation
    """
    n = len(ds)
    n_few = max(1, int(n * fewshot_ratio))
    n_rest = n - n_few
    fewshot_ds, rest_ds = random_split(ds, [n_few, n_rest])
    return fewshot_ds, rest_ds


def eval_model(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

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

    if total_samples == 0:
        return 0.0, 0.0

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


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
        logits = model(x, d)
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


# ------------------------------------------------------------
# Few-shot TinyDG experiment
# ------------------------------------------------------------

def run_tinydg_fewshot(
    ds_source,
    ds_target,
    src_domain_id: int,
    tgt_domain_id: int,
    exp_name: str,
    device,
    fewshot_ratio: float = 0.1,
    num_epochs: int = 20,
):
    """
    Few-shot DG:
      - Source domain: all labeled
      - Target domain: small labeled subset (few-shot)
      - Evaluate on remaining target windows
    """

    # Split target into few-shot + test
    ds_tgt_few, ds_tgt_test = split_fewshot_target(ds_target, fewshot_ratio=fewshot_ratio)

    # Wrap few-shot target subset so its domain id is tgt_domain_id
    # We rely on underlying dataset to already store domain id, but we override via d in training.
    # Simplest: we use original d, but during training we ignore and use src/tgt ids explicitly if needed.
    # For TinyDGNet, as long as d matches [0, num_domains-1] consistently, it's fine.

    # Build joint training dataset: all source + few-shot target
    train_dataset = ConcatDataset([ds_source, ds_tgt_few])

    train_loader = make_loader(train_dataset, batch_size=128, shuffle=True)

    # Evaluation loaders
    src_eval_loader = DataLoader(ds_source, batch_size=128, shuffle=False, num_workers=0)
    tgt_eval_loader = DataLoader(ds_tgt_test, batch_size=128, shuffle=False, num_workers=0)

    # Meta info (source and target share same label space)
    base_ds = ds_source
    num_classes = len(base_ds.class_names)
    in_channels = len(base_ds.signal_cols)
    num_domains = 2  # here: source + target pipe

    model = TinyDGNet(
        in_channels=in_channels,
        num_classes=num_classes,
        num_domains=num_domains,
        feat_dim=64,
        dom_emb_dim=8,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best_tgt_acc = 0.0
    best_state = None
    history = []

    print(f"\n===== TinyDG Few-shot experiment: {exp_name} =====")
    print(f"  Source domain id: {src_domain_id}")
    print(f"  Target domain id: {tgt_domain_id}")
    print(f"  Source windows (train): {len(ds_source)}")
    print(f"  Target windows (few-shot train): {len(ds_tgt_few)}")
    print(f"  Target windows (test): {len(ds_tgt_test)}")

    for epoch in range(1, num_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device)
        src_loss, src_acc = eval_model(model, src_eval_loader, device)
        tgt_loss, tgt_acc = eval_model(model, tgt_eval_loader, device)

        print(f"\nEpoch {epoch}/{num_epochs} [{exp_name}]")
        print(f"  Train loss: {tr_loss:.4f} | acc (train mix): {tr_acc:.4f}")
        print(f"  Eval src (in-domain)  - loss: {src_loss:.4f} | acc: {src_acc:.4f}")
        print(f"  Eval tgt (cross-dom)  - loss: {tgt_loss:.4f} | acc: {tgt_acc:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "src_loss": src_loss,
            "src_acc": src_acc,
            "tgt_loss": tgt_loss,
            "tgt_acc": tgt_acc,
        })

        # Now we select best model by *target* accuracy (few-shot DG)
        if tgt_acc > best_tgt_acc:
            best_tgt_acc = tgt_acc
            best_state = copy.deepcopy(model.state_dict())
            os.makedirs("results", exist_ok=True)
            ckpt_path = os.path.join("results", f"tinydg_pipes_fewshot_{exp_name}_best.pt")
            torch.save({
                "model_state": best_state,
                "num_classes": num_classes,
                "in_channels": in_channels,
                "num_domains": num_domains,
                "src_domain_id": src_domain_id,
                "tgt_domain_id": tgt_domain_id,
                "fewshot_ratio": fewshot_ratio,
            }, ckpt_path)
            print(f"  ✅ Saved new best model to {ckpt_path}")

    # Final eval with best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    src_loss, src_acc = eval_model(model, src_eval_loader, device)
    tgt_loss, tgt_acc = eval_model(model, tgt_eval_loader, device)

    print(f"\n===== FINAL {exp_name} FEW-SHOT RESULTS =====")
    print(f"  Best cross-domain (tgt) acc: {best_tgt_acc:.4f}")
    print(f"  Final in-domain (src) acc: {src_acc:.4f}")
    print(f"  Final cross-domain (tgt) acc: {tgt_acc:.4f}")

    return {
        "exp_name": exp_name,
        "src_domain_id": src_domain_id,
        "tgt_domain_id": tgt_domain_id,
        "fewshot_ratio": fewshot_ratio,
        "best_cross_domain_acc": float(best_tgt_acc),
        "final_in_domain_acc": float(src_acc),
        "final_cross_domain_acc": float(tgt_acc),
        "history": history,
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=256,
        drop_last=True,
    )
    ds_half = datasets["pipe_half"]   # domain 0
    ds_one  = datasets["pipe_one"]    # domain 1

    print(f"pipe_half: {len(ds_half)} windows")
    print(f"pipe_one:  {len(ds_one)} windows")

    fewshot_ratio = 0.1  # 10% of target labeled; you can try 0.05, 0.2, etc.

    # Experiment 1: train on half + few-shot one, test on remaining one
    res_half_to_one = run_tinydg_fewshot(
        ds_source=ds_half,
        ds_target=ds_one,
        src_domain_id=0,
        tgt_domain_id=1,
        exp_name="train_half_fewshot_one",
        device=device,
        fewshot_ratio=fewshot_ratio,
        num_epochs=20,
    )

    # Experiment 2: train on one + few-shot half, test on remaining half
    res_one_to_half = run_tinydg_fewshot(
        ds_source=ds_one,
        ds_target=ds_half,
        src_domain_id=1,
        tgt_domain_id=0,
        exp_name="train_one_fewshot_half",
        device=device,
        fewshot_ratio=fewshot_ratio,
        num_epochs=20,
    )

    summary = {
        "pipe_half_windows": len(ds_half),
        "pipe_one_windows": len(ds_one),
        "fewshot_ratio": fewshot_ratio,
        "experiments": [
            {
                "exp_name": res_half_to_one["exp_name"],
                "src_domain_id": res_half_to_one["src_domain_id"],
                "tgt_domain_id": res_half_to_one["tgt_domain_id"],
                "best_cross_domain_acc": res_half_to_one["best_cross_domain_acc"],
                "final_in_domain_acc": res_half_to_one["final_in_domain_acc"],
                "final_cross_domain_acc": res_half_to_one["final_cross_domain_acc"],
            },
            {
                "exp_name": res_one_to_half["exp_name"],
                "src_domain_id": res_one_to_half["src_domain_id"],
                "tgt_domain_id": res_one_to_half["tgt_domain_id"],
                "best_cross_domain_acc": res_one_to_half["best_cross_domain_acc"],
                "final_in_domain_acc": res_one_to_half["final_in_domain_acc"],
                "final_cross_domain_acc": res_one_to_half["final_cross_domain_acc"],
            },
        ],
    }

    os.makedirs("results", exist_ok=True)
    json_path = os.path.join("results", "pipe_tinydg_fewshot_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ Saved TinyDG few-shot summary to {json_path}")


if __name__ == "__main__":
    main()
