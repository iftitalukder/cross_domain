# train/train_pipes_tinydg_lodo.py

import os
import sys
import json
import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

# Make sure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data import build_default_pipe_and_gear_datasets
from models.tinydg_net import TinyDGNet
from utils.dg_losses import coral_loss


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def make_loader(ds, batch_size=128, shuffle=True):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def cycle_loader(loader):
    """Simple infinite iterator over a DataLoader."""
    while True:
        for batch in loader:
            yield batch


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


# ------------------------------------------------------------
# DG training: labeled source + unlabeled target
# ------------------------------------------------------------

def run_tinydg_lodo(
    ds_source,
    ds_target,
    src_domain_id: int,
    tgt_domain_id: int,
    exp_name: str,
    device,
    num_epochs: int = 20,
    lambda_coral: float = 1.0,
):
    """
    DG setting:
      - Source domain: labeled (CE loss)
      - Target domain: unlabeled (only used for CORAL between domains)
      - Model: TinyDGNet with 2 domains (0 and 1)
    """

    # Build loaders
    src_loader = make_loader(ds_source, batch_size=128, shuffle=True)
    tgt_loader = make_loader(ds_target, batch_size=128, shuffle=True)

    src_iter = cycle_loader(src_loader)
    tgt_iter = cycle_loader(tgt_loader)

    # Meta info from source dataset
    base_ds = ds_source
    num_classes = len(base_ds.class_names)
    in_channels = len(base_ds.signal_cols)
    num_domains = 2  # we treat half & one as two domains

    model = TinyDGNet(
        in_channels=in_channels,
        num_classes=num_classes,
        num_domains=num_domains,
        feat_dim=64,
        dom_emb_dim=8,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    ce_criterion = nn.CrossEntropyLoss()

    best_val_acc_src = 0.0
    best_state = None

    history = []

    # For evaluation, we use separate loaders (no shuffling)
    src_eval_loader = DataLoader(ds_source, batch_size=128, shuffle=False, num_workers=0)
    tgt_eval_loader = DataLoader(ds_target, batch_size=128, shuffle=False, num_workers=0)

    steps_per_epoch = len(src_loader)  # drive by source size

    print(f"\n===== TinyDG LODO experiment: {exp_name} =====")
    print(f"  Source domain id: {src_domain_id}")
    print(f"  Target domain id: {tgt_domain_id}")
    print(f"  Source windows: {len(ds_source)}")
    print(f"  Target windows: {len(ds_target)}")

    for epoch in range(1, num_epochs + 1):
        model.train()

        total_loss = 0.0
        total_ce = 0.0
        total_coral = 0.0
        total_correct = 0
        total_samples = 0

        for _ in range(steps_per_epoch):
            # Get next batches from source and target
            x_s, y_s, _ = next(src_iter)
            x_t, _, _ = next(tgt_iter)

            x_s = x_s.to(device)
            y_s = y_s.to(device)

            # explicit domain ids based on batch sizes
            d_s = torch.full(
                (x_s.size(0),),
                src_domain_id,
                dtype=torch.long,
                device=device,
            )

            x_t = x_t.to(device)
            d_t = torch.full(
                (x_t.size(0),),
                tgt_domain_id,
                dtype=torch.long,
                device=device,
            )

            # Build combined batch for CORAL
            x = torch.cat([x_s, x_t], dim=0)
            d = torch.cat([d_s, d_t], dim=0)

            optimizer.zero_grad()

            logits, feat = model(x, d, return_features=True)

            # Split back: first part = source
            ns = x_s.size(0)
            logits_s = logits[:ns]
            d_batch = d  # for CORAL

            # CE on source only
            ce = ce_criterion(logits_s, y_s)

            # CORAL between domains (source vs target)
            coral = coral_loss(feat, d_batch)

            loss = ce + lambda_coral * coral
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * ns
            total_ce += ce.item() * ns
            total_coral += coral.item() * ns

            preds_s = logits_s.argmax(dim=1)
            total_correct += (preds_s == y_s).sum().item()
            total_samples += ns

        # In-domain eval (source) and cross-domain eval (target)
        src_loss, src_acc = eval_model(model, src_eval_loader, device)
        tgt_loss, tgt_acc = eval_model(model, tgt_eval_loader, device)

        avg_loss = total_loss / total_samples
        avg_ce = total_ce / total_samples
        avg_coral = total_coral / total_samples
        avg_acc = total_correct / total_samples

        print(f"\nEpoch {epoch}/{num_epochs} [{exp_name}]")
        print(f"  Train total loss: {avg_loss:.4f} | CE: {avg_ce:.4f} | CORAL: {avg_coral:.4f} | acc(src): {avg_acc:.4f}")
        print(f"  Eval src (in-domain)  - loss: {src_loss:.4f} | acc: {src_acc:.4f}")
        print(f"  Eval tgt (cross-dom)  - loss: {tgt_loss:.4f} | acc: {tgt_acc:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "train_ce": avg_ce,
            "train_coral": avg_coral,
            "train_src_acc": avg_acc,
            "src_loss": src_loss,
            "src_acc": src_acc,
            "tgt_loss": tgt_loss,
            "tgt_acc": tgt_acc,
        })

        if src_acc > best_val_acc_src:
            best_val_acc_src = src_acc
            best_state = copy.deepcopy(model.state_dict())
            os.makedirs("results", exist_ok=True)
            ckpt_path = os.path.join("results", f"tinydg_pipes_lodo_{exp_name}_best.pt")
            torch.save({
                "model_state": best_state,
                "num_classes": num_classes,
                "in_channels": in_channels,
                "num_domains": num_domains,
                "lambda_coral": lambda_coral,
                "src_domain_id": src_domain_id,
                "tgt_domain_id": tgt_domain_id,
            }, ckpt_path)
            print(f"  ✅ Saved best model to {ckpt_path}")

    # Final eval with best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    src_loss, src_acc = eval_model(model, src_eval_loader, device)
    tgt_loss, tgt_acc = eval_model(model, tgt_eval_loader, device)

    print(f"\n===== FINAL {exp_name} RESULTS =====")
    print(f"  Best in-domain (src) acc: {best_val_acc_src:.4f}")
    print(f"  Final in-domain (src) acc: {src_acc:.4f}")
    print(f"  Cross-domain (tgt) acc: {tgt_acc:.4f}")

    return {
        "exp_name": exp_name,
        "src_domain_id": src_domain_id,
        "tgt_domain_id": tgt_domain_id,
        "best_in_domain_acc": float(best_val_acc_src),
        "final_in_domain_acc": float(src_acc),
        "cross_domain_acc": float(tgt_acc),
        "lambda_coral": float(lambda_coral),
        "history": history,
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Non-overlapping windows (same as before)
    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=256,
        drop_last=True,
    )
    ds_half = datasets["pipe_half"]   # we'll treat this as domain 0
    ds_one  = datasets["pipe_one"]    # and this as domain 1

    print(f"pipe_half: {len(ds_half)} windows")
    print(f"pipe_one:  {len(ds_one)} windows")

    # Experiment 1: train on half, DG to one
    res_half_to_one = run_tinydg_lodo(
        ds_source=ds_half,
        ds_target=ds_one,
        src_domain_id=0,
        tgt_domain_id=1,
        exp_name="train_half_dg_to_one",
        device=device,
        num_epochs=20,
        lambda_coral=1.0,
    )

    # Experiment 2: train on one, DG to half
    res_one_to_half = run_tinydg_lodo(
        ds_source=ds_one,
        ds_target=ds_half,
        src_domain_id=1,
        tgt_domain_id=0,
        exp_name="train_one_dg_to_half",
        device=device,
        num_epochs=20,
        lambda_coral=1.0,
    )

    # Save JSON summary
    summary = {
        "pipe_half_windows": len(ds_half),
        "pipe_one_windows": len(ds_one),
        "experiments": [
            {
                "exp_name": res_half_to_one["exp_name"],
                "src_domain_id": res_half_to_one["src_domain_id"],
                "tgt_domain_id": res_half_to_one["tgt_domain_id"],
                "best_in_domain_acc": res_half_to_one["best_in_domain_acc"],
                "final_in_domain_acc": res_half_to_one["final_in_domain_acc"],
                "cross_domain_acc": res_half_to_one["cross_domain_acc"],
                "lambda_coral": res_half_to_one["lambda_coral"],
            },
            {
                "exp_name": res_one_to_half["exp_name"],
                "src_domain_id": res_one_to_half["src_domain_id"],
                "tgt_domain_id": res_one_to_half["tgt_domain_id"],
                "best_in_domain_acc": res_one_to_half["best_in_domain_acc"],
                "final_in_domain_acc": res_one_to_half["final_in_domain_acc"],
                "cross_domain_acc": res_one_to_half["cross_domain_acc"],
                "lambda_coral": res_one_to_half["lambda_coral"],
            },
        ],
    }

    os.makedirs("results", exist_ok=True)
    json_path = os.path.join("results", "pipe_lodo_tinydg_coral_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ Saved TinyDG LODO summary to {json_path}")


if __name__ == "__main__":
    main()
