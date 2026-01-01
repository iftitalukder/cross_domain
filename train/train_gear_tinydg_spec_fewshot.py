# train/train_gear_tinydg_spec_fewshot.py

import os
import sys
import json
import copy
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, ConcatDataset, random_split

# project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.vibration_dataset import VibrationCSVDataset  # adjust path if needed
from data.spectral_wrapper import SpectralWrapperDataset  # TinyDG-BandSpec wrapper
from models.tinydg_net import TinyDGNet


# ---------------- Helpers ----------------

def make_loader(ds, batch_size=128, shuffle=True):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def split_fewshot_target(ds, fewshot_ratio: float = 0.1) -> Tuple[Subset, Subset]:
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


# --------------- TinyDG-BandSpec few-shot on gear ---------------

def run_tinydg_spec_fewshot_gear(
    ds_source,
    ds_target,
    src_domain_id: int,
    tgt_domain_id: int,
    exp_name: str,
    device,
    fewshot_ratio: float = 0.1,
    num_epochs: int = 20,
):
    # Split target into few-shot + test
    ds_tgt_few, ds_tgt_test = split_fewshot_target(ds_target, fewshot_ratio=fewshot_ratio)

    # Joint training dataset: all source + few-shot target
    train_dataset = ConcatDataset([ds_source, ds_tgt_few])

    train_loader = make_loader(train_dataset, batch_size=128, shuffle=True)

    # Eval loaders
    src_eval_loader = DataLoader(ds_source, batch_size=128, shuffle=False, num_workers=0)
    tgt_eval_loader = DataLoader(ds_tgt_test, batch_size=128, shuffle=False, num_workers=0)

    # Meta
    base_ds = ds_source
    # base_ds is SpectralWrapperDataset -> access underlying base_ds for meta info
    num_classes = len(base_ds.base_ds.class_names)
    in_channels = len(base_ds.base_ds.signal_cols)
    num_domains = 2  # sensor1 vs sensor2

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

    print(f"\n===== TinyDG-BandSpec Few-shot GEAR: {exp_name} =====")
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
        print(f"  Eval src (sensor {src_domain_id}) - loss: {src_loss:.4f} | acc: {src_acc:.4f}")
        print(f"  Eval tgt (sensor {tgt_domain_id}) - loss: {tgt_loss:.4f} | acc: {tgt_acc:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "src_loss": src_loss,
            "src_acc": src_acc,
            "tgt_loss": tgt_loss,
            "tgt_acc": tgt_acc,
        })

        if tgt_acc > best_tgt_acc:
            best_tgt_acc = tgt_acc
            best_state = copy.deepcopy(model.state_dict())
            os.makedirs("results", exist_ok=True)
            ckpt_path = os.path.join("results", f"tinydg_bandspec_gear_fewshot_{exp_name}_best.pt")
            torch.save({
                "model_state": best_state,
                "num_classes": num_classes,
                "in_channels": in_channels,
                "num_domains": num_domains,
                "src_domain_id": src_domain_id,
                "tgt_domain_id": tgt_domain_id,
                "fewshot_ratio": fewshot_ratio,
                "spec": True,
                "bandspec": True,
            }, ckpt_path)
            print(f"  ✅ Saved new best model to {ckpt_path}")

    if best_state is not None:
        model.load_state_dict(best_state)

    src_loss, src_acc = eval_model(model, src_eval_loader, device)
    tgt_loss, tgt_acc = eval_model(model, tgt_eval_loader, device)

    print(f"\n===== FINAL {exp_name} FEW-SHOT GEAR (TinyDG-BandSpec) RESULTS =====")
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_root = "dataset"
    gear_csv = os.path.join(data_root, "gear_dataset_balanced.csv")

    # Time-domain gear datasets (1 channel each)
    ds_g1_time = VibrationCSVDataset(
        csv_path=gear_csv,
        signal_cols=["sensor1"],
        label_col="gear_fault_desc",
        window_size=256,
        stride=256,
        domain_id=0,   # sensor1 = domain 0
        drop_last=True,
    )

    ds_g2_time = VibrationCSVDataset(
        csv_path=gear_csv,
        signal_cols=["sensor2"],
        label_col="gear_fault_desc",
        window_size=256,
        stride=256,
        domain_id=1,   # sensor2 = domain 1
        drop_last=True,
    )

    # Wrap into TinyDG-BandSpec (spectral, band-limited, normalized)
    ds_g1_spec = SpectralWrapperDataset(
        ds_g1_time,
        use_log=True,
        max_bins=128,   # band-limit
        drop_dc=True,
        normalize=True,
    )
    ds_g2_spec = SpectralWrapperDataset(
        ds_g2_time,
        use_log=True,
        max_bins=128,
        drop_dc=True,
        normalize=True,
    )

    print(f"gear_sensor1 (bandspec): {len(ds_g1_spec)} windows")
    print(f"gear_sensor2 (bandspec): {len(ds_g2_spec)} windows")

    fewshot_ratio = 0.1  # start with 10% labeled target

    # Experiment 1: train on sensor1, few-shot sensor2
    res_1_to_2 = run_tinydg_spec_fewshot_gear(
        ds_source=ds_g1_spec,
        ds_target=ds_g2_spec,
        src_domain_id=0,
        tgt_domain_id=1,
        exp_name="sensor1_to_sensor2_bandspec",
        device=device,
        fewshot_ratio=fewshot_ratio,
        num_epochs=20,
    )

    # Experiment 2: train on sensor2, few-shot sensor1
    res_2_to_1 = run_tinydg_spec_fewshot_gear(
        ds_source=ds_g2_spec,
        ds_target=ds_g1_spec,
        src_domain_id=1,
        tgt_domain_id=0,
        exp_name="sensor2_to_sensor1_bandspec",
        device=device,
        fewshot_ratio=fewshot_ratio,
        num_epochs=20,
    )

    summary = {
        "gear_windows_sensor1_bandspec": len(ds_g1_spec),
        "gear_windows_sensor2_bandspec": len(ds_g2_spec),
        "fewshot_ratio": fewshot_ratio,
        "experiments": [
            {
                "exp_name": res_1_to_2["exp_name"],
                "src_domain_id": res_1_to_2["src_domain_id"],
                "tgt_domain_id": res_1_to_2["tgt_domain_id"],
                "best_cross_domain_acc": res_1_to_2["best_cross_domain_acc"],
                "final_in_domain_acc": res_1_to_2["final_in_domain_acc"],
                "final_cross_domain_acc": res_1_to_2["final_cross_domain_acc"],
            },
            {
                "exp_name": res_2_to_1["exp_name"],
                "src_domain_id": res_2_to_1["src_domain_id"],
                "tgt_domain_id": res_2_to_1["tgt_domain_id"],
                "best_cross_domain_acc": res_2_to_1["best_cross_domain_acc"],
                "final_in_domain_acc": res_2_to_1["final_in_domain_acc"],
                "final_cross_domain_acc": res_2_to_1["final_cross_domain_acc"],
            },
        ],
    }

    os.makedirs("results", exist_ok=True)
    json_path = os.path.join("results", "gear_tinydg_bandspec_fewshot_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ Saved TinyDG-BandSpec GEAR few-shot summary to {json_path}")


if __name__ == "__main__":
    main()
