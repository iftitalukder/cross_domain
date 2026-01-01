# train/train_pipes_tinydg_lodo.py

import os
import sys
import json
import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

# Make project root importable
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
    """Infinite iterator over DataLoader."""
    while True:
        for batch in loader:
            yield batch


def eval_model(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss, total_correct, total_samples = 0.0, 0, 0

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
# DG Training with CORAL Fix
# ------------------------------------------------------------

def run_tinydg_lodo(
    ds_source,
    ds_target,
    src_domain_id: int,
    tgt_domain_id: int,
    exp_name: str,
    device,
    num_epochs: int = 20,
    lambda_coral: float = 0.001,    # SAFER DEFAULT
):
    """
    Domain Generalization setting:
      - Source: labeled (CrossEntropy)
      - Target: unlabeled (CORAL alignment only)
      - Model: TinyDGNet with domain embedding
    """

    # Build loaders
    src_loader = make_loader(ds_source)
    tgt_loader = make_loader(ds_target)

    src_iter = cycle_loader(src_loader)
    tgt_iter = cycle_loader(tgt_loader)

    base_ds = ds_source
    num_classes = len(base_ds.class_names)
    in_channels = len(base_ds.signal_cols)
    num_domains = 2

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

    src_eval_loader = DataLoader(ds_source, batch_size=128, shuffle=False)
    tgt_eval_loader = DataLoader(ds_target, batch_size=128, shuffle=False)

    steps_per_epoch = len(src_loader)

    print(f"\n===== TinyDG LODO experiment: {exp_name} =====")
    print(f"Source: {src_domain_id}  Target: {tgt_domain_id}")
    print(f"Source windows: {len(ds_source)}  Target windows: {len(ds_target)}")

    for epoch in range(1, num_epochs + 1):
        model.train()

        total_loss, total_ce, total_coral = 0.0, 0.0, 0.0
        total_correct, total_samples = 0, 0

        for _ in range(steps_per_epoch):
            x_s, y_s, _ = next(src_iter)
            x_t, _, _ = next(tgt_iter)

            x_s = x_s.to(device)
            y_s = y_s.to(device)
            d_s = torch.full((x_s.size(0),), src_domain_id, dtype=torch.long, device=device)

            x_t = x_t.to(device)
            d_t = torch.full((x_t.size(0),), tgt_domain_id, dtype=torch.long, device=device)

            x = torch.cat([x_s, x_t], dim=0)
            d = torch.cat([d_s, d_t], dim=0)

            optimizer.zero_grad()

            logits, feat = model(x, d, return_features=True)

            # ------------------------------
            # FIX #1: Flatten features for CORAL
            # ------------------------------
            if feat.dim() > 2:
                feat = feat.view(feat.size(0), -1)

            ns = x_s.size(0)
            logits_s = logits[:ns]

            ce = ce_criterion(logits_s, y_s)

            # ------------------------------
            # CORAL loss (corrected)
            # ------------------------------
            coral = coral_loss(feat, d)

            loss = ce + lambda_coral * coral
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * ns
            total_ce += ce.item() * ns
            total_coral += coral.item() * ns

            preds_s = logits_s.argmax(dim=1)
            total_correct += (preds_s == y_s).sum().item()
            total_samples += ns

        # Evaluation
        src_loss, src_acc = eval_model(model, src_eval_loader, device)
        tgt_loss, tgt_acc = eval_model(model, tgt_eval_loader, device)

        print(f"\nEpoch {epoch}/{num_epochs} [{exp_name}]")
        print(f" Train: loss={total_loss/total_samples:.4f}, CE={total_ce/total_samples:.4f}, CORAL={total_coral/total_samples:.4f}, acc(src)={total_correct/total_samples:.4f}")
        print(f" Eval src: loss={src_loss:.4f} | acc={src_acc:.4f}")
        print(f" Eval tgt: loss={tgt_loss:.4f} | acc={tgt_acc:.4f}")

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
            print(f"  Saved best model → {ckpt_path}")

    # Load best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    src_loss, src_acc = eval_model(model, src_eval_loader, device)
    tgt_loss, tgt_acc = eval_model(model, tgt_eval_loader, device)

    print(f"\n===== FINAL {exp_name} RESULTS =====")
    print(f" Best in-domain src acc: {best_val_acc_src:.4f}")
    print(f" Final in-domain acc:    {src_acc:.4f}")
    print(f" Cross-domain acc:       {tgt_acc:.4f}")

    return {
        "exp_name": exp_name,
        "src_domain_id": src_domain_id,
        "tgt_domain_id": tgt_domain_id,
        "best_in_domain_acc": float(best_val_acc_src),
        "final_in_domain_acc": float(src_acc),
        "cross_domain_acc": float(tgt_acc),
        "lambda_coral": float(lambda_coral),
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

    ds_half = datasets["pipe_half"]
    ds_one  = datasets["pipe_one"]

    print(f"pipe_half: {len(ds_half)} windows")
    print(f"pipe_one:  {len(ds_one)} windows")

    # SAFE default lambda_coral
    lambda_val = 0.001

    res_half_to_one = run_tinydg_lodo(
        ds_source=ds_half,
        ds_target=ds_one,
        src_domain_id=0,
        tgt_domain_id=1,
        exp_name="train_half_dg_to_one",
        device=device,
        lambda_coral=lambda_val,
    )

    res_one_to_half = run_tinydg_lodo(
        ds_source=ds_one,
        ds_target=ds_half,
        src_domain_id=1,
        tgt_domain_id=0,
        exp_name="train_one_dg_to_half",
        device=device,
        lambda_coral=lambda_val,
    )

if __name__ == "__main__":
    main()
