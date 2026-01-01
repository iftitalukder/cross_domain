#!/usr/bin/env python3
import argparse, os, sys, random
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -------------------------
# Model (TinyNet1D small)
# -------------------------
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
        # expect x shape (B, C, L)
        z = self.net(x).squeeze(-1)
        return self.head(z)

# -------------------------
# Dataset wrappers
# -------------------------
class NPDataset(Dataset):
    def __init__(self, X, y, mu=None, sigma=None):
        # X: (N, C, L) or (N, L)
        self.X = X.astype(np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.mu = mu
        self.sigma = sigma
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = self.X[i]
        if self.mu is not None:
            if x.ndim == 1:
                x = (x - self.mu) / (self.sigma + 1e-9)
                x = x[np.newaxis,:]
            else:
                x = (x - self.mu[:,None]) / (self.sigma[:,None] + 1e-9)
        else:
            if x.ndim == 1:
                x = x[np.newaxis,:]
        return torch.from_numpy(x), int(self.y[i])

# -------------------------
# Windowing helpers
# -------------------------
def windows_multich_from_df(df, sensor_cols, win=256, stride=128):
    arr = df[sensor_cols].values
    n = arr.shape[0]
    ws = []
    for i in range(0, n - win + 1, stride):
        ws.append(arr[i:i+win].T.astype(np.float32))  # shape C x L
    if not ws:
        return np.zeros((0, len(sensor_cols), win), dtype=np.float32)
    return np.stack(ws, axis=0)

def windows_single_from_series(arr, win=256, stride=256):
    arr = np.asarray(arr)
    ws = []
    for i in range(0, len(arr) - win + 1, stride):
        ws.append(arr[i:i+win].astype(np.float32))
    if not ws:
        return np.zeros((0, win), dtype=np.float32)
    return np.stack(ws, axis=0)

def window_labels_series(labels, win=256, stride=256):
    out = []
    for i in range(0, len(labels) - win + 1, stride):
        out.append(Counter(labels[i:i+win]).most_common(1)[0][0])
    return np.array(out)

# -------------------------
# Utilities
# -------------------------
def compute_stats(X):
    # X: (N, C, L) or (N, L)
    if X.ndim == 3:
        mu = X.mean(axis=(0,2))
        sigma = X.std(axis=(0,2))
    else:
        mu = float(X.mean())
        sigma = float(X.std())
    return mu, sigma

def ensure_dir(d):
    Path(d).mkdir(parents=True, exist_ok=True)

def train_epoch(model, loader, optim, device):
    model.train()
    crit = nn.CrossEntropyLoss()
    total = 0; corr = 0; loss_sum = 0.0
    for X,y in loader:
        X = X.to(device); y = y.to(device)
        optim.zero_grad()
        out = model(X)
        loss = crit(out, y)
        loss.backward()
        optim.step()
        loss_sum += loss.item() * X.size(0)
        total += X.size(0)
        corr += (out.argmax(1) == y).sum().item()
    return loss_sum/total, corr/total

def eval_acc_and_preds(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss()
    total = 0; corr = 0; loss_sum = 0.0
    all_preds = []; all_trues = []
    with torch.no_grad():
        for X,y in loader:
            X = X.to(device); y = y.to(device)
            out = model(X)
            loss = crit(out,y)
            loss_sum += loss.item() * X.size(0)
            total += X.size(0)
            preds = out.argmax(1).cpu().numpy()
            trues = y.cpu().numpy()
            all_preds.extend(preds.tolist()); all_trues.extend(trues.tolist())
            corr += (preds == trues).sum()
    acc = corr/total if total>0 else 0.0
    return loss_sum/total, acc, np.array(all_preds), np.array(all_trues)

# -------------------------
# Main experiment runner
# -------------------------
def run_pipe_experiment(src_csv, tgt_csv, exp_name, seeds, epochs, fewshot_percent, out_dir):
    # read CSVs
    df_src = pd.read_csv(src_csv)
    df_tgt = pd.read_csv(tgt_csv)
    # drop timestamp if present
    for df in (df_src, df_tgt):
        if 'timestamp' in df.columns:
            df.drop(columns=['timestamp'], inplace=True)
    # heuristics: last col is label, first 3 numeric are sensors x,y,z
    src_cols = df_src.columns.tolist()
    label_col = src_cols[-1]
    sensor_cols = src_cols[:-1][:3]
    Xs = windows_multich_from_df(df_src, sensor_cols, win=256, stride=128)
    ys = window_labels_series(df_src[label_col].values, win=256, stride=128)
    Xt = windows_multich_from_df(df_tgt, sensor_cols, win=256, stride=128)
    yt = window_labels_series(df_tgt[label_col].values, win=256, stride=128)
    # canonical label mapping: create union order
    union = list(pd.Index(ys).unique()) + [x for x in list(pd.Index(yt).unique()) if x not in set(pd.Index(ys).unique())]
    map_union = {v:i for i,v in enumerate(union)}
    ys_int = np.array([map_union[v] for v in ys], dtype=int)
    yt_int = np.array([map_union[v] for v in yt], dtype=int)
    n_classes = len(union)
    print(f"[{exp_name}] windows: src {Xs.shape} tgt {Xt.shape} classes {n_classes}")
    return run_common(Xs, ys_int, Xt, yt_int, in_ch=Xs.shape[1], n_classes=n_classes,
                      exp_name=exp_name, seeds=seeds, epochs=epochs, fewshot_percent=fewshot_percent, out_dir=out_dir)

def run_gear_experiment(gear_csv, sensor_src, sensor_tgt, exp_name, seeds, epochs, fewshot_percent, out_dir):
    df = pd.read_csv(gear_csv)
    cols = df.columns.tolist()
    # find label col
    label_col = None
    for c in cols:
        if 'fault' in c.lower() or 'label' in c.lower() or 'class' in c.lower():
            label_col = c; break
    if label_col is None:
        label_col = cols[-1]
    # detect sensors
    if sensor_src not in cols or sensor_tgt not in cols:
        # fallback: take first two numeric columns
        numeric_cols = df.select_dtypes(include=[float,int]).columns.tolist()
        if len(numeric_cols) < 2:
            raise RuntimeError("Could not find sensors in gear CSV")
        sensor_src = sensor_src if sensor_src in cols else numeric_cols[0]
        sensor_tgt = sensor_tgt if sensor_tgt in cols else numeric_cols[1]
    arr_s = df[sensor_src].values
    arr_t = df[sensor_tgt].values
    labs = df[label_col].values
    Xs = windows_single_from_series(arr_s, win=256, stride=256)
    ys = window_labels_series(labs, win=256, stride=256)
    Xt = windows_single_from_series(arr_t, win=256, stride=256)
    yt = window_labels_series(labs, win=256, stride=256)
    union = list(pd.Index(ys).unique()) + [x for x in list(pd.Index(yt).unique()) if x not in set(pd.Index(ys).unique())]
    map_union = {v:i for i,v in enumerate(union)}
    ys_int = np.array([map_union[v] for v in ys], dtype=int)
    yt_int = np.array([map_union[v] for v in yt], dtype=int)
    n_classes = len(union)
    print(f"[{exp_name}] windows: src {Xs.shape} tgt {Xt.shape} classes {n_classes}")
    return run_common(Xs, ys_int, Xt, yt_int, in_ch=1, n_classes=n_classes,
                      exp_name=exp_name, seeds=seeds, epochs=epochs, fewshot_percent=fewshot_percent, out_dir=out_dir)

def run_common(Xs, ys, Xt, yt, in_ch, n_classes, exp_name, seeds, epochs, fewshot_percent, out_dir):
    ensure_dir(out_dir)
    confm_dir = os.path.join(out_dir, "confmats")
    ensure_dir(confm_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for seed in seeds:
        print(f"[{exp_name}] seed {seed} running")
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        # split source train/val (20% val)
        idx = np.arange(len(ys)); np.random.shuffle(idx)
        n_val = max(1, int(0.2 * len(idx)))
        val_idx = idx[:n_val]; tr_idx = idx[n_val:]
        Xtr, ytr = Xs[tr_idx], ys[tr_idx]
        Xval, yval = Xs[val_idx], ys[val_idx]
        # source stats for normalization; floor sigma
        if Xtr.ndim == 3:
            mu = Xtr.mean(axis=(0,2)); sigma = Xtr.std(axis=(0,2)); sigma = np.maximum(sigma, 1e-2)
        else:
            mu = float(Xtr.mean()); sigma = max(float(Xtr.std()), 1e-2)
        # datasets
        tr_ds = NPDataset(Xtr, ytr, mu=mu, sigma=sigma)
        val_ds = NPDataset(Xval, yval, mu=mu, sigma=sigma)
        test_ds = NPDataset(Xt, yt, mu=mu, sigma=sigma)
        tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
        # model
        model = TinyNet1D(in_ch=in_ch, n_classes=n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        best_val = -1.0; best_state = None; wait = 0; patience = 10; best_ep = 0
        for ep in range(1, epochs+1):
            tr_loss, tr_acc = train_epoch(model, tr_loader, opt, device)
            val_loss, val_acc, _, _ = eval_acc_and_preds(model, val_loader, device)
            if val_acc > best_val + 1e-9:
                best_val = val_acc; best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}; wait=0; best_ep=ep
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        # optional few-shot adaptation on small fraction of target labels
        if fewshot_percent and fewshot_percent > 0:
            # sample a small labeled subset from target (stratified approx)
            unique_labels = np.unique(yt)
            tgt_indices = np.arange(len(yt))
            selected_idx = []
            p = fewshot_percent / 100.0
            for lab in unique_labels:
                lab_idx = np.where(yt == lab)[0]
                k = max(1, int(math.ceil(len(lab_idx) * p)))
                # sample k indices from lab_idx
                sel = np.random.choice(lab_idx, size=k, replace=False)
                selected_idx.extend(sel.tolist())
            selected_idx = np.array(selected_idx, dtype=int)
            # create a small adapter training loader (use source normalization)
            X_fs = Xt[selected_idx]; y_fs = yt[selected_idx]
            fs_ds = NPDataset(X_fs, y_fs, mu=mu, sigma=sigma)
            fs_loader = DataLoader(fs_ds, batch_size=64, shuffle=True)
            # fine-tune model for few epochs
            model.train()
            opt_fs = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
            fs_epochs = 10
            for e in range(fs_epochs):
                for Xb, yb in fs_loader:
                    Xb = Xb.to(device); yb = yb.to(device)
                    opt_fs.zero_grad(); out = model(Xb); loss = nn.CrossEntropyLoss()(out, yb)
                    loss.backward(); opt_fs.step()
            # after adaptation, evaluate
        test_loss, test_acc, preds, trues = eval_acc_and_preds(model, test_loader, device)
        print(f"[{exp_name}] seed {seed} test_acc {test_acc:.4f} (best_val {best_val:.4f} ep {best_ep})")
        # save per-seed preds / trues
        seed_prefix = f"{exp_name}_seed{seed}"
        preds_npy = os.path.join(confm_dir, f"{seed_prefix}_preds.npy")
        trues_npy = os.path.join(confm_dir, f"{seed_prefix}_trues.npy")
        preds_csv = os.path.join(confm_dir, f"{seed_prefix}_preds.csv")
        trues_csv = os.path.join(confm_dir, f"{seed_prefix}_trues.csv")
        np.save(preds_npy, preds, allow_pickle=True)
        np.save(trues_npy, trues, allow_pickle=True)
        pd.DataFrame({'pred': preds}).to_csv(preds_csv, index=False)
        pd.DataFrame({'true': trues}).to_csv(trues_csv, index=False)
        # also save aggregated last-run summary per experiment (over seeds appended)
        results[seed] = float(test_acc)
    # after all seeds, save aggregated JSON
    agg = {"per_seed": results, "mean": float(np.mean(list(results.values()))), "std": float(np.std(list(results.values())))}
    json_path = os.path.join(out_dir, f"{exp_name}_agg.json")
    try:
        import json
        with open(json_path, 'w') as f:
            json.dump(agg, f, indent=2)
        print("Saved aggregate:", json_path)
    except Exception as e:
        print("Could not save aggregate JSON:", e)
    return agg

# -------------------------
# CLI
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['pipe','gear'], required=True)
    p.add_argument('--src-csv', type=str, help='source csv for pipe mode (half)') 
    p.add_argument('--tgt-csv', type=str, help='target csv for pipe mode (one)')
    p.add_argument('--gear-csv', type=str, help='gear csv (for gear mode)')
    p.add_argument('--sensor-src', type=str, default='sensor1')
    p.add_argument('--sensor-tgt', type=str, default='sensor2')
    p.add_argument('--exp-name', type=str, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[1000])
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--fewshot-percent', type=float, default=0.0, help='percent of target labeled data for adaptation (0-100)')
    p.add_argument('--out-dir', type=str, default='results/naive_and_confmats')
    return p.parse_args()

def main():
    args = parse_args()
    ensure_dir(args.out_dir)
    if args.mode == 'pipe':
        if not args.src_csv or not args.tgt_csv:
            raise RuntimeError("Provide --src-csv and --tgt-csv for pipe mode")
        agg = run_pipe_experiment(args.src_csv, args.tgt_csv, args.exp_name, args.seeds, args.epochs, args.fewshot_percent, args.out_dir)
    else:
        if not args.gear_csv:
            raise RuntimeError("Provide --gear-csv for gear mode")
        agg = run_gear_experiment(args.gear_csv, args.sensor_src, args.sensor_tgt, args.exp_name, args.seeds, args.epochs, args.fewshot_percent, args.out_dir)
    print("Aggregate results:", agg)

if __name__ == '__main__':
    main()
