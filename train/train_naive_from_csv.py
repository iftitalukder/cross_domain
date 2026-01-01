#!/usr/bin/env python3
import argparse, json, time, os, random
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -------------------
# Minimal model
# -------------------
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
        # x: (B,C,L)
        z = self.net(x).squeeze(-1)
        return self.head(z)

# -------------------
# helper: sliding windows
# -------------------
def windows_from_series(arr, win=256, stride=128):
    arr = np.asarray(arr)
    n = len(arr)
    windows = []
    for i in range(0, n - win + 1, stride):
        windows.append(arr[i:i+win])
    if len(windows)==0:
        return np.zeros((0,win), dtype=arr.dtype)
    return np.stack(windows, axis=0)

def windows_from_multichannel(df, cols, win=256, stride=128):
    data = df[cols].values  # (T, C)
    n = data.shape[0]
    ws = []
    for i in range(0, n - win + 1, stride):
        w = data[i:i+win].T  # (C, win)
        ws.append(w)
    if len(ws)==0:
        return np.zeros((0, len(cols), win))
    return np.stack(ws, axis=0)

def mode_label(labels):
    if len(labels)==0:
        return 0
    return Counter(labels).most_common(1)[0][0]

# -------------------
# Dataset wrapper
# -------------------
class NPDataset(Dataset):
    def __init__(self, X, y, mu=None, sigma=None):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.mu = mu
        self.sigma = sigma
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = self.X[i]
        if self.mu is not None:
            # x shape (C,L) or (L,)
            if x.ndim==1:
                x = (x - self.mu) / (self.sigma + 1e-9)
                x = x[np.newaxis,:]
            else:
                x = (x - self.mu[:,None]) / (self.sigma[:,None] + 1e-9)
        else:
            if x.ndim==1: x = x[np.newaxis,:]
        return torch.from_numpy(x), int(self.y[i])

# -------------------
# train/eval
# -------------------
def train_epoch(model, loader, optim, device):
    model.train()
    total=0; correct=0; loss_sum=0.0
    crit = nn.CrossEntropyLoss()
    for X,y in loader:
        X=X.to(device); y=y.to(device)
        optim.zero_grad()
        out = model(X)
        loss = crit(out,y)
        loss.backward(); optim.step()
        loss_sum += loss.item()*X.size(0)
        preds = out.argmax(1)
        correct += (preds==y).sum().item()
        total += X.size(0)
    return loss_sum/total, correct/total

def eval_acc(model, loader, device):
    model.eval()
    total=0; correct=0; loss_sum=0.0
    crit = nn.CrossEntropyLoss()
    with torch.no_grad():
        for X,y in loader:
            X=X.to(device); y=y.to(device)
            out = model(X)
            loss = crit(out,y)
            loss_sum += loss.item()*X.size(0)
            preds = out.argmax(1)
            correct += (preds==y).sum().item()
            total += X.size(0)
    return loss_sum/total, correct/total

# -------------------
# pipeline: prepare windows from CSVs
# -------------------
def prepare_pipes(csv_path, win=256, stride=128):
    df = pd.read_csv(csv_path)
    # assume columns: timestamp?, x,y,z,class  -> use last col as label, first 3 numeric as sensors
    cols = df.columns.tolist()
    # find sensor columns heuristically: numeric columns excluding last if last non-numeric
    if 'timestamp' in cols:
        df = df.drop(columns=['timestamp'])
        cols = df.columns.tolist()
    # assume last col is label
    label_col = cols[-1]
    sensor_cols = cols[:-1]
    X = windows_from_multichannel(df, sensor_cols, win=win, stride=stride)  # (N,C,win)
    # compute labels per-window
    labels = []
    for i in range(0, len(df) - win + 1, stride):
        lbl = mode_label(df[label_col].values[i:i+win])
        labels.append(lbl)
    labels = np.array(labels, dtype=int)
    return X, labels

def prepare_gear(csv_path, win=256, stride=256):
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    # find two sensor columns (heuristic)
    sensor_cols = [c for c in cols if 'sensor' in c.lower() or 'acc' in c.lower()]
    if len(sensor_cols) < 2:
        # fallback to first two numeric columns
        numeric = df.select_dtypes(include=[float,int]).columns.tolist()
        sensor_cols = numeric[:2]
    # find label col
    label_col = [c for c in cols if 'fault' in c.lower() or 'label' in c.lower() or 'class' in c.lower()]
    if label_col:
        label_col = label_col[0]
    else:
        label_col = cols[-1]
    # windows per sensor
    out = {}
    for i,sname in enumerate(sensor_cols[:2], start=1):
        arr = df[sname].values
        labs = df[label_col].values
        Ws=[]; Ys=[]
        for j in range(0, len(arr)-win+1, stride):
            w = arr[j:j+win].astype(np.float32)
            Ws.append(w)
            Ys.append(mode_label(labs[j:j+win]))
        if len(Ws)==0:
            out[f"sensor{i}_X"] = np.zeros((0,win))
            out[f"sensor{i}_y"] = np.zeros((0,),dtype=int)
        else:
            Ys = np.array(Ys)
            # map string labels to ints if necessary
            if Ys.dtype.kind not in 'iu':
                uniq = sorted(list(set(Ys)))
                m = {v:i for i,v in enumerate(uniq)}
                Yi = np.array([m[v] for v in Ys], dtype=int)
            else:
                Yi = Ys.astype(int)
            out[f"sensor{i}_X"] = np.stack(Ws,axis=0)
            out[f"sensor{i}_y"] = Yi
    return out

# -------------------
# compute source stats (scalar per-channel)
# -------------------
def compute_stats(X):
    # X: (N,C,L) or (N,L)
    if X.ndim==3:
        mu = X.mean(axis=(0,2))
        sigma = X.std(axis=(0,2)) + 1e-9
        return mu.astype(np.float32), sigma.astype(np.float32)
    elif X.ndim==2:
        mu = float(X.mean()); sigma = float(X.std()) + 1e-9
        return mu, sigma
    else:
        raise ValueError("bad shape")

# -------------------
# run one experiment (source arrays, target arrays)
# -------------------
def run_exp(Xs, ys, Xt, yt, in_ch, n_classes, seeds, epochs, batch_size, lr, out_prefix):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summaries=[]
    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        # simple 80/20 split of source for val
        N = len(ys)
        idx = np.arange(N); np.random.shuffle(idx)
        n_val = max(1, int(0.2*N))
        val_idx = idx[:n_val]; tr_idx = idx[n_val:]
        Xtr, ytr = Xs[tr_idx], ys[tr_idx]
        Xval, yval = Xs[val_idx], ys[val_idx]
        # compute source stats
        mu,sigma = compute_stats(Xtr)
        # datasets
        tr_ds = NPDataset(Xtr, ytr, mu=mu, sigma=sigma)
        val_ds = NPDataset(Xval, yval, mu=mu, sigma=sigma)
        test_ds = NPDataset(Xt, yt, mu=mu, sigma=sigma)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        # model
        model = TinyNet1D(in_ch, n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        best_val = -1.0; best_epoch=0; wait=0; patience=10
        for ep in range(1, epochs+1):
            tr_loss, tr_acc = train_epoch(model, tr_loader, opt, device)
            val_loss, val_acc = eval_acc(model, val_loader, device)
            # print minimal
            print(f"{out_prefix} seed{seed} ep{ep} tr_acc:{tr_acc:.3f} val_acc:{val_acc:.3f}")
            if val_acc > best_val + 1e-6:
                best_val = val_acc; best_epoch=ep; wait=0
                best_state = model.state_dict()
            else:
                wait += 1
                if wait >= patience:
                    break
        model.load_state_dict(best_state)
        test_loss, test_acc = eval_acc(model, test_loader, device)
        print(f"{out_prefix} seed{seed} TEST acc: {test_acc:.4f}")
        summaries.append(float(test_acc))
    summaries = np.array(summaries)
    mean = float(summaries.mean()); std = float(summaries.std(ddof=0))
    out = {"mean":mean, "std":std, "per_run": summaries.tolist(), "n_runs": len(summaries)}
    Path("results/naive_from_csv").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f"results/naive_from_csv/{out_prefix}_agg.json","w"), indent=2)
    print(f"Saved results/naive_from_csv/{out_prefix}_agg.json -> mean {mean:.4f} std {std:.4f}")
    return out

# -------------------
# main: run all four
# -------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half-csv", required=True)
    p.add_argument("--one-csv", required=True)
    p.add_argument("--gear-csv", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1000,1001,1002,1003,1004])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    # prepare pipes
    X_half, y_half = prepare_pipes(args.half_csv, win=256, stride=128)
    X_one, y_one = prepare_pipes(args.one_csv, win=256, stride=128)
    # prepare gear
    gear_dict = prepare_gear(args.gear_csv, win=256, stride=256)
    # sensor1 arrays
    X_s1 = gear_dict["sensor1_X"]; y_s1 = gear_dict["sensor1_y"]
    X_s2 = gear_dict["sensor2_X"]; y_s2 = gear_dict["sensor2_y"]

    # get number of classes (unify)
    pipe_classes = sorted(list(set(y_half.tolist()+y_one.tolist())))
    gear_classes = sorted(list(set(y_s1.tolist()+y_s2.tolist())))
    n_pipe = int(max(pipe_classes)+1) if len(pipe_classes)>0 else 2
    n_gear = int(max(gear_classes)+1) if len(gear_classes)>0 else 2

    # run experiments sequentially
    run_exp(X_half, y_half, X_one, y_one, in_ch=X_half.shape[1], n_classes=n_pipe,
            seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            out_prefix="pipe_1p27_to_2p54")
    run_exp(X_one, y_one, X_half, y_half, in_ch=X_one.shape[1], n_classes=n_pipe,
            seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            out_prefix="pipe_2p54_to_1p27")
    run_exp(X_s1, y_s1, X_s2, y_s2, in_ch=1, n_classes=n_gear,
            seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            out_prefix="gear_s1_to_s2")
    run_exp(X_s2, y_s2, X_s1, y_s1, in_ch=1, n_classes=n_gear,
            seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            out_prefix="gear_s2_to_s1")

if __name__ == "__main__":
    main()
