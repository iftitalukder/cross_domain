#!/usr/bin/env python3
import argparse, json, os, time, sys, random
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
try:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception as e:
    print("PyTorch import failed:", e); sys.exit(1)

# small TinyNet (same as before)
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

# dataset wrapper
class NPDataset(Dataset):
    def __init__(self, X,y,mu=None,sigma=None):
        self.X=X.astype(np.float32); self.y=y.astype(np.int64)
        self.mu=mu; self.sigma=sigma
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = self.X[i]
        if self.mu is not None:
            if x.ndim==1:
                x = (x - self.mu) / (self.sigma + 1e-9); x = x[np.newaxis,:]
            else:
                x = (x - self.mu[:,None]) / (self.sigma[:,None] + 1e-9)
        else:
            if x.ndim==1: x = x[np.newaxis,:]
        return torch.from_numpy(x), int(self.y[i])

# window helpers (same as before)
def windows_multich(df, sensor_cols, win=256, stride=128):
    arr = df[sensor_cols].values; n=arr.shape[0]; ws=[]
    for i in range(0, n-win+1, stride): ws.append(arr[i:i+win].T.astype(np.float32))
    return np.stack(ws, axis=0) if ws else np.zeros((0,len(sensor_cols),win), dtype=np.float32)
def windows_single(arr, win=256, stride=256):
    arr = np.asarray(arr); ws=[]
    for i in range(0, len(arr)-win+1, stride): ws.append(arr[i:i+win].astype(np.float32))
    return np.stack(ws, axis=0) if ws else np.zeros((0,win), dtype=np.float32)
def window_labels_series(labels, win, stride):
    out=[]
    for i in range(0, len(labels)-win+1, stride): out.append(Counter(labels[i:i+win]).most_common(1)[0][0])
    return np.array(out)

# centroid-based alignment + Hungarian assignment
def compute_centroids(X, y, n_classes):
    # X: (N, C, L) or (N, L)
    centroids = []
    for k in range(n_classes):
        idx = np.where(y==k)[0]
        if len(idx)==0:
            centroids.append(None)
        else:
            cent = X[idx].mean(axis=0)  # (C,L) or (L,)
            centroids.append(cent.flatten())
    return centroids

def pairwise_similarity_matrix(src_centroids, tgt_centroids):
    # use cosine similarity (safe for flattened vectors)
    K = len(src_centroids); M = len(tgt_centroids)
    sim = np.zeros((K,M), dtype=float)
    for i in range(K):
        for j in range(M):
            a = src_centroids[i]; b = tgt_centroids[j]
            if a is None or b is None:
                sim[i,j] = -1.0
            else:
                na = np.linalg.norm(a); nb = np.linalg.norm(b)
                if na==0 or nb==0: sim[i,j] = -1.0
                else: sim[i,j] = float(np.dot(a,b) / (na*nb))
    return sim

def hungarian_match(sim):
    # maximize similarity -> convert to cost
    from scipy.optimize import linear_sum_assignment
    cost = -sim
    r,c = linear_sum_assignment(cost)
    return r,c

# basic training/eval (identical to before)
def train_one_epoch(model, loader, optim, device):
    model.train(); crit=nn.CrossEntropyLoss(); tot=0; corr=0; ls=0.0
    for X,y in loader:
        X=X.to(device); y=y.to(device)
        optim.zero_grad(); out=model(X); loss=crit(out,y); loss.backward(); optim.step()
        ls += loss.item()*X.size(0); tot += X.size(0); corr += (out.argmax(1)==y).sum().item()
    return ls/tot, corr/tot

def eval_acc(model, loader, device):
    model.eval(); crit=nn.CrossEntropyLoss(); tot=0; corr=0; ls=0.0
    with torch.no_grad():
        for X,y in loader:
            X=X.to(device); y=y.to(device)
            out = model(X); ls += crit(out,y).item()*X.size(0)
            tot += X.size(0); corr += (out.argmax(1)==y).sum().item()
    return ls/tot, corr/tot

# run one experiment (with mapping)
def run_single(Xs, ys, Xt, yt, in_ch, seeds, epochs, out_prefix, out_dir):
    # ensure integer labels start at 0..K-1 for both; compute K = max union
    src_labels = np.unique(ys)
    tgt_labels = np.unique(yt)
    K = max(int(src_labels.max()), int(tgt_labels.max())) + 1
    # compute centroids and similarity
    src_cent = compute_centroids(Xs, ys, K)
    tgt_cent = compute_centroids(Xt, yt, K)
    sim = pairwise_similarity_matrix(src_cent, tgt_cent)
    # Hungarian match
    r,c = hungarian_match(sim)
    mapping_tgt_to_src = {int(cj): int(rj) for rj,cj in zip(r,c)}
    # if shapes differ or low similarity, warn
    avg_sim = sim[r,c].mean() if len(r)>0 else -1
    print(f"[{out_prefix}] Hungarian mapping (tgt_idx -> src_idx):", mapping_tgt_to_src, "avg_sim", float(avg_sim))
    # remap yt to src indices
    yt_mapped = np.array([mapping_tgt_to_src.get(int(v), 0) for v in yt], dtype=int)
    # training loop across seeds
    results=[]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        idx = np.arange(len(ys)); np.random.shuffle(idx)
        n_val = max(1, int(0.2*len(idx))); val_idx = idx[:n_val]; tr_idx = idx[n_val:]
        Xtr, ytr = Xs[tr_idx], ys[tr_idx]; Xval, yval = Xs[val_idx], ys[val_idx]
        # compute source stats (per-channel or scalar) and floor sigma
        if Xtr.ndim==3:
            mu = Xtr.mean(axis=(0,2)); sigma = Xtr.std(axis=(0,2))
            sigma = np.maximum(sigma, 1e-2)
        else:
            mu = float(Xtr.mean()); sigma = max(float(Xtr.std()), 1e-2)
        # datasets
        tr_ds = NPDataset(Xtr, ytr, mu=mu, sigma=sigma)
        val_ds = NPDataset(Xval, yval, mu=mu, sigma=sigma)
        test_ds = NPDataset(Xt, yt_mapped, mu=mu, sigma=sigma)
        tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=0)
        # model
        n_classes = int(max(np.unique(ytr).max(), np.unique(yt_mapped).max())) + 1
        model = TinyNet1D(in_ch, n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        best_val=-1.0; best_state=None; wait=0; patience=10; best_ep=0
        for ep in range(1, epochs+1):
            tr_loss, tr_acc = train_one_epoch(model, tr_loader, opt, device)
            val_loss, val_acc = eval_acc(model, val_loader, device)
            if val_acc > best_val + 1e-9:
                best_val = val_acc; best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}; wait=0; best_ep=ep
            else:
                wait += 1
                if wait >= patience: break
        if best_state is not None:
            model.load_state_dict(best_state)
        test_loss, test_acc = eval_acc(model, test_loader, device)
        print(f"{out_prefix} seed {seed} test_acc {test_acc:.4f} (best_val {best_val:.4f} ep {best_ep})")
        results.append(float(test_acc))
    arr = np.array(results)
    out = {"mean":float(arr.mean()), "std":float(arr.std(ddof=0)), "per_run":results}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(out_dir)/f"{out_prefix}_agg.json","w"), indent=2)
    print("Saved", Path(out_dir)/f"{out_prefix}_agg.json")
    return out

# main orchestration (prepare windows, canonicalize classes via centroids, run)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--half-csv", required=True)
    parser.add_argument("--one-csv", required=True)
    parser.add_argument("--gear-csv", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1000,1001,1002,1003,1004])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out-dir", default="./results/naive_hungarian")
    args = parser.parse_args()

    # pipes
    df_half = pd.read_csv(args.half_csv); df_one = pd.read_csv(args.one_csv)
    if 'timestamp' in df_half.columns: df_half = df_half.drop(columns=['timestamp'])
    if 'timestamp' in df_one.columns: df_one = df_one.drop(columns=['timestamp'])
    pipe_label_col = df_half.columns[-1]
    pipe_sensor_cols = df_half.columns[:-1][:3].tolist()
    X_half = windows_multich(df_half, pipe_sensor_cols, win=256, stride=128)
    y_half = window_labels_series(df_half[pipe_label_col].values, win=256, stride=128)
    X_one = windows_multich(df_one, pipe_sensor_cols, win=256, stride=128)
    y_one = window_labels_series(df_one[pipe_label_col].values, win=256, stride=128)
    print("Pipe windows:", X_half.shape, X_one.shape)

    # gear
    df_gear = pd.read_csv(args.gear_csv)
    cols = df_gear.columns.tolist()
    sensor_cols = [c for c in cols if 'sensor' in c.lower() or 'acc' in c.lower()]
    if len(sensor_cols) < 2:
        numeric_cols = df_gear.select_dtypes(include=[float,int]).columns.tolist()
        sensor_cols = numeric_cols[:2]
    label_col = [c for c in cols if 'fault' in c.lower() or 'label' in c.lower() or 'class' in c.lower()]
    label_col = label_col[0] if label_col else cols[-1]
    X_s1 = windows_single(df_gear[sensor_cols[0]].values, win=256, stride=256)
    y_s1 = window_labels_series(df_gear[label_col].values, win=256, stride=256)
    X_s2 = windows_single(df_gear[sensor_cols[1]].values, win=256, stride=256)
    y_s2 = window_labels_series(df_gear[label_col].values, win=256, stride=256)
    print("Gear windows:", X_s1.shape, X_s2.shape)

    out_dir = args.out_dir
    # Run four experiments
    run_single(X_half, y_half, X_one, y_one, in_ch=X_half.shape[1], seeds=args.seeds, epochs=args.epochs, out_prefix="pipe_1p27_to_2p54", out_dir=out_dir)
    run_single(X_one, y_one, X_half, y_half, in_ch=X_one.shape[1], seeds=args.seeds, epochs=args.epochs, out_prefix="pipe_2p54_to_1p27", out_dir=out_dir)
    run_single(X_s1, y_s1, X_s2, y_s2, in_ch=1, seeds=args.seeds, epochs=args.epochs, out_prefix="gear_s1_to_s2", out_dir=out_dir)
    run_single(X_s2, y_s2, X_s1, y_s1, in_ch=1, seeds=args.seeds, epochs=args.epochs, out_prefix="gear_s2_to_s1", out_dir=out_dir)
    print("Done.")

if __name__=='__main__':
    main()
