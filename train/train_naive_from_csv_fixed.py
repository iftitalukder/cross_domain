#!/usr/bin/env python3

import argparse, json, time, os, sys, random
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

# Attempt to import torch; print friendly message if fails
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception as e:
    print("ERROR: PyTorch import failed. Install a working torch first. Exception:", e)
    sys.exit(1)

# ---------------------------
# TinyNet (minimal)
# ---------------------------
class TinyNet1D(nn.Module):
    def __init__(self, in_ch=1, n_classes=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.head = nn.Linear(64, n_classes)
    def forward(self, x):
        z = self.net(x).squeeze(-1)
        return self.head(z)

# ---------------------------
# Utilities: windowing and label handling
# ---------------------------
def windows_multich(df, sensor_cols, win=256, stride=128):
    arr = df[sensor_cols].values  # (T, C)
    n = arr.shape[0]
    ws = []
    for i in range(0, n - win + 1, stride):
        ws.append(arr[i:i+win].T.astype(np.float32))  # (C, win)
    if len(ws)==0:
        return np.zeros((0, len(sensor_cols), win), dtype=np.float32)
    return np.stack(ws, axis=0)

def windows_single(arr, win=256, stride=256):
    arr = np.asarray(arr)
    n = arr.shape[0]
    ws = []
    for i in range(0, n - win + 1, stride):
        ws.append(arr[i:i+win].astype(np.float32))
    if len(ws)==0:
        return np.zeros((0, win), dtype=np.float32)
    return np.stack(ws, axis=0)

def window_labels_from_series(labels, win=256, stride=128):
    labs = []
    for i in range(0, len(labels) - win + 1, stride):
        winlbl = labels[i:i+win]
        labs.append(Counter(winlbl).most_common(1)[0][0])
    return np.array(labs)

# canonicalize labels across two domains: ensure mapping same
def canonicalize_two_domains(lbls_src, lbls_tgt):
    
    src_unique = list(pd.Index(lbls_src).unique())
    tgt_unique = list(pd.Index(lbls_tgt).unique())
    union = list(pd.Index(src_unique + [x for x in tgt_unique if x not in src_unique]).unique())
    # maintain order: prefer src order then tgt new ones
    canonical = union
    mapping = {v:i for i,v in enumerate(canonical)}
    def map_arr(arr):
        return np.array([mapping[v] for v in arr], dtype=int)
    return map_arr, map_arr, canonical  # both map same mapping

# ---------------------------
# Simple Dataset wrapper
# ---------------------------
class NPDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, mu=None, sigma=None):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.mu = mu
        self.sigma = sigma
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        x = self.X[idx]
        if self.mu is not None:
            if x.ndim==1:
                x = (x - self.mu) / (self.sigma + 1e-9)
                x = x[np.newaxis,:]
            else:
                x = (x - self.mu[:,None]) / (self.sigma[:,None] + 1e-9)
        else:
            if x.ndim==1:
                x = x[np.newaxis,:]
        return torch.from_numpy(x), int(self.y[idx])

# ---------------------------
# Train / Eval
# ---------------------------
def train_one_epoch(model, loader, optim, device):
    model.train()
    tot=0; corr=0; loss_sum=0.0
    crit = nn.CrossEntropyLoss()
    for X,y in loader:
        X=X.to(device); y=y.to(device)
        optim.zero_grad(); out=model(X); loss=crit(out,y)
        loss.backward(); optim.step()
        loss_sum += loss.item()*X.size(0)
        _,pred = out.max(1); corr += (pred==y).sum().item(); tot += X.size(0)
    return loss_sum/tot, corr/tot

def eval_acc(model, loader, device):
    model.eval()
    tot=0; corr=0; loss_sum=0.0
    crit = nn.CrossEntropyLoss()
    with torch.no_grad():
        for X,y in loader:
            X=X.to(device); y=y.to(device)
            out=model(X); loss=crit(out,y)
            loss_sum += loss.item()*X.size(0)
            _,pred = out.max(1); corr += (pred==y).sum().item(); tot += X.size(0)
    return loss_sum/tot, corr/tot

# ---------------------------
# Orchestration for one exp
# ---------------------------
def run_one_experiment(Xs, ys, Xt, yt, in_ch, n_classes, seeds, epochs, batch_size, lr, out_prefix, out_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        # simple source split 80/20 by window indices
        N = len(ys)
        idx = np.arange(N); np.random.shuffle(idx)
        n_val = max(1, int(0.2 * N))
        val_idx = idx[:n_val]; train_idx = idx[n_val:]
        Xtr, ytr = Xs[train_idx], ys[train_idx]
        Xval, yval = Xs[val_idx], ys[val_idx]
        # compute source stats (scalar per channel)
        if Xtr.ndim==3:
            mu = Xtr.mean(axis=(0,2)); sigma = Xtr.std(axis=(0,2))+1e-9
        else:
            mu = float(Xtr.mean()); sigma = float(Xtr.std())+1e-9
        # dataset and dataloader
        tr_ds = NPDataset(Xtr, ytr, mu=mu, sigma=sigma)
        val_ds = NPDataset(Xval, yval, mu=mu, sigma=sigma)
        test_ds = NPDataset(Xt, yt, mu=mu, sigma=sigma)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        # model
        model = TinyNet1D(in_ch, n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        best_val = -1.0; best_state=None; patience=10; wait=0; best_ep=0
        for ep in range(1, epochs+1):
            tr_loss, tr_acc = train_one_epoch(model, tr_loader, opt, device)
            val_loss, val_acc = eval_acc(model, val_loader, device)
            if val_acc > best_val + 1e-9:
                best_val = val_acc; best_state = {k:v.cpu() for k,v in model.state_dict().items()}; wait=0; best_ep=ep
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        test_loss, test_acc = eval_acc(model, test_loader, device)
        print(f"{out_prefix} seed {seed}: test_acc {test_acc:.4f}")
        results.append(float(test_acc))
    arr = np.array(results)
    out = {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "per_run": results, "n_runs": len(results)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(out_dir)/f"{out_prefix}_agg.json","w"), indent=2)
    print(f"Saved {Path(out_dir)/f'{out_prefix}_agg.json'}")
    return out

# ---------------------------
# Main: read CSVs, prepare arrays, canonicalize labels, run experiments
# ---------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half-csv", required=True)
    p.add_argument("--one-csv", required=True)
    p.add_argument("--gear-csv", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1000,1001,1002,1003,1004])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-dir", type=str, default="./results/naive_fixed")
    args = p.parse_args()

    # Read pipe CSVs
    df_half = pd.read_csv(args.half_csv)
    df_one  = pd.read_csv(args.one_csv)
    # Auto-detect sensor cols (assume last col is label)
    pipe_sensor_cols = [c for c in df_half.columns if c not in ['timestamp','class']][:3]
    print("Pipe sensor cols:", pipe_sensor_cols)
    # windows
    X_half = windows_multich(df_half, pipe_sensor_cols, win=256, stride=128)
    y_half = window_labels_from_series(df_half['class'].values, win=256, stride=128)
    X_one = windows_multich(df_one, pipe_sensor_cols, win=256, stride=128)
    y_one = window_labels_from_series(df_one['class'].values, win=256, stride=128)

    # Sanity prints
    print("Pipe half windows:", X_half.shape, "unique labels:", np.unique(y_half, return_counts=True))
    print("Pipe one  windows:", X_one.shape, "unique labels:", np.unique(y_one, return_counts=True))

    # Canonicalize pipe labels (they already appear numeric 0..5 but ensure ordering)
    _, _, pipe_canon = canonicalize_two_domains(y_half, y_one)
    # Map arrays accordingly (mapping function uses same mapping for both)
    mapping = {v:i for i,v in enumerate(pipe_canon)}
    def map_arr(arr):
        return np.array([mapping[v] for v in arr], dtype=int)
    y_half_m = map_arr(y_half); y_one_m = map_arr(y_one)
    # Confirm mapping
    print("Pipe canonical labels:", pipe_canon)

    # Gear: read and detect sensor cols + label col
    df_gear = pd.read_csv(args.gear_csv)
    cols = df_gear.columns.tolist()
    sensor_candidates = [c for c in cols if 'sensor' in c.lower() or 'acc' in c.lower()]
    if len(sensor_candidates) < 2:
        numeric_cols = df_gear.select_dtypes(include=[float,int]).columns.tolist()
        sensor_candidates = numeric_cols[:2]
    label_candidates = [c for c in cols if 'fault' in c.lower() or 'label' in c.lower() or 'class' in c.lower()]
    label_col = label_candidates[0] if label_candidates else cols[-1]
    print("Gear sensor cols:", sensor_candidates[:2], "label_col:", label_col)

    gear_out = {}
    # create windows for two sensors separately
    for i, sname in enumerate(sensor_candidates[:2], start=1):
        arr = df_gear[sname].values
        labs = df_gear[label_col].values
        W = windows_single(arr, win=256, stride=256)  # (N,256)
        L = window_labels_from_series(labs, win=256, stride=256)
        gear_out[f"X_s{i}"] = W
        gear_out[f"y_s{i}"] = L
        print(f"Gear sensor {i} windows: {W.shape}, unique labels: {np.unique(L, return_counts=True)}")

    # canonicalize gear labels across sensors (strings -> ints)
    map_s, _, gear_canon = canonicalize_two_domains(gear_out["y_s1"], gear_out["y_s2"])
    # If labels are strings, mapping uses same mapping; if ints, it still maps consistently
    # apply mapping
    def apply_map(arr, canon):
        m = {v:i for i,v in enumerate(canon)}
        return np.array([m[v] for v in arr], dtype=int)
    y_s1_m = apply_map(gear_out["y_s1"], gear_canon)
    y_s2_m = apply_map(gear_out["y_s2"], gear_canon)
    X_s1 = gear_out["X_s1"]; X_s2 = gear_out["X_s2"]
    print("Gear canonical labels:", gear_canon)

    # Final sanity checks before training
    checks = [
        ("pipe_half_windows", X_half.shape[0]),
        ("pipe_one_windows", X_one.shape[0]),
        ("gear_s1_windows", X_s1.shape[0]),
        ("gear_s2_windows", X_s2.shape[0]),
    ]
    for name,cnt in checks:
        if cnt < 10:
            print(f"ERROR: {name} has very few windows ({cnt}). Aborting.")
            return

    # run experiments sequentially
    out_dir = args.out_dir
    # pipes
    n_pipe_classes = max(int(max(y_half_m)), int(max(y_one_m))) + 1
    run_one_experiment(X_half, y_half_m, X_one, y_one_m,
                       in_ch=X_half.shape[1], n_classes=n_pipe_classes,
                       seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                       out_prefix="pipe_1p27_to_2p54", out_dir=out_dir)
    run_one_experiment(X_one, y_one_m, X_half, y_half_m,
                       in_ch=X_one.shape[1], n_classes=n_pipe_classes,
                       seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                       out_prefix="pipe_2p54_to_1p27", out_dir=out_dir)
    # gear
    n_gear_classes = max(int(max(y_s1_m)), int(max(y_s2_m))) + 1
    run_one_experiment(X_s1, y_s1_m, X_s2, y_s2_m,
                       in_ch=1, n_classes=n_gear_classes,
                       seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                       out_prefix="gear_s1_to_s2", out_dir=out_dir)
    run_one_experiment(X_s2, y_s2_m, X_s1, y_s1_m,
                       in_ch=1, n_classes=n_gear_classes,
                       seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                       out_prefix="gear_s2_to_s1", out_dir=out_dir)
    print("All experiments complete.")

if __name__ == "__main__":
    main()
