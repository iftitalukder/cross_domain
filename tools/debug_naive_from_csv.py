#!/usr/bin/env python3
import argparse, sys, random, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception as e:
    print("PyTorch import error:", e); sys.exit(1)

# small TinyNet copy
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
        return self.head(self.net(x).squeeze(-1))

class NPDataset(Dataset):
    def __init__(self, X, y, mu=None, sigma=None):
        self.X = X.astype(np.float32); self.y = y.astype(np.int64)
        self.mu = mu; self.sigma = sigma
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

# window helpers (same logic as fixed pipeline)
def windows_multich(df, sensor_cols, win=256, stride=128):
    arr = df[sensor_cols].values
    n = arr.shape[0]
    ws=[]
    for i in range(0, n - win + 1, stride):
        ws.append(arr[i:i+win].T.astype(np.float32))
    return np.stack(ws, axis=0) if len(ws) else np.zeros((0,len(sensor_cols),win), dtype=np.float32)

def windows_single(arr, win=256, stride=256):
    n = len(arr); ws=[]
    for i in range(0, n - win + 1, stride):
        ws.append(arr[i:i+win].astype(np.float32))
    return np.stack(ws, axis=0) if len(ws) else np.zeros((0,win), dtype=np.float32)

def window_labels_series(labels, win, stride):
    out=[]
    for i in range(0, len(labels)-win+1, stride):
        out.append(Counter(labels[i:i+win]).most_common(1)[0][0])
    return np.array(out)

def canonical_map(a,b):
    # produce canonical ordering: unique values from a then from b
    ua = list(pd.Index(a).unique())
    ub = [x for x in list(pd.Index(b).unique()) if x not in ua]
    canon = ua + ub
    mapd = {v:i for i,v in enumerate(canon)}
    return mapd, canon

def compute_stats(X):
    if X.ndim==3:
        mu = X.mean(axis=(0,2)); sigma = X.std(axis=(0,2))+1e-9
    else:
        mu = float(X.mean()); sigma = float(X.std())+1e-9
    return mu, sigma

def train_epoch(model, loader, optim, device):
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
            out=model(X); ls += crit(out,y).item()*X.size(0)
            tot += X.size(0); corr += (out.argmax(1)==y).sum().item()
    return ls/tot, corr/tot

def confusion(trues, preds, n):
    cm = np.zeros((n,n), dtype=int)
    for t,p in zip(trues,preds): cm[int(t),int(p)] += 1
    return cm

def run_pipe(src_csv, tgt_csv, seed, epochs, verbose=True):
    df1 = pd.read_csv(src_csv); df2 = pd.read_csv(tgt_csv)
    # heuristics: drop timestamp, last col is label, first 3 are x,y,z
    if 'timestamp' in df1.columns: df1 = df1.drop(columns=['timestamp'])
    if 'timestamp' in df2.columns: df2 = df2.drop(columns=['timestamp'])
    cols1 = df1.columns.tolist(); cols2 = df2.columns.tolist()
    label_col1 = cols1[-1]; sensor_cols = cols1[:-1][:3]
    Xs = windows_multich(df1, sensor_cols, win=256, stride=128)
    ys = window_labels_series(df1[label_col1].values, win=256, stride=128)
    Xt = windows_multich(df2, sensor_cols, win=256, stride=128)
    yt = window_labels_series(df2[label_col1].values, win=256, stride=128)
    if verbose:
        print("SRC windows", Xs.shape, "TGT windows", Xt.shape)
        print("SRC labels unique", np.unique(ys, return_counts=True))
        print("TGT labels unique", np.unique(yt, return_counts=True))
    # canonical map
    mapd, canon = canonical_map(ys, yt)
    ys_m = np.array([mapd[v] for v in ys], dtype=int)
    yt_m = np.array([mapd[v] if v in mapd else mapd[next(iter(mapd))] for v in yt], dtype=int)
    # run training debug for one seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(seed); idx = np.arange(len(ys_m)); rng.shuffle(idx)
    n_val = max(1, int(0.2 * len(idx))); val_idx = idx[:n_val]; tr_idx = idx[n_val:]
    Xtr, ytr = Xs[tr_idx], ys_m[tr_idx]; Xval, yval = Xs[val_idx], ys_m[val_idx]
    mu,sigma = compute_stats(Xtr)
    print("mu shape", np.shape(mu), "sigma min/max", (np.min(sigma), np.max(sigma)) if hasattr(sigma,'__len__') else (sigma,sigma))
    # show sample window stats pre/post norm
    print("Sample pre-norm (train[0]) min/mean/std:", Xtr[0].min(), Xtr[0].mean(), Xtr[0].std())
    if Xtr.ndim==3:
        s = (Xtr[0] - mu[:,None])/(sigma[:,None]+1e-9)
        print("Sample post-norm per-channel mean/std:", s.mean(axis=1), s.std(axis=1))
    # build loaders
    tr_ds = NPDataset(Xtr, ytr, mu=mu, sigma=sigma)
    val_ds = NPDataset(Xval, yval, mu=mu, sigma=sigma)
    test_ds = NPDataset(Xt, yt_m, mu=mu, sigma=sigma)
    tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    # model
    n_classes = max(np.max(ys_m), np.max(yt_m)) + 1
    model = TinyNet1D(in_ch=Xs.shape[1], n_classes=n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best_val=-1; best_state=None; wait=0; patience=5
    for ep in range(1, epochs+1):
        tr_l,tr_a = train_epoch(model, tr_loader, opt, device)
        v_l,v_a = eval_acc(model, val_loader, device)
        print(f"EP{ep} tr_acc {tr_a:.4f} val_acc {v_a:.4f}")
        if v_a > best_val + 1e-9:
            best_val = v_a; best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping at ep", ep); break
    if best_state is not None:
        model.load_state_dict(best_state)
    # test evaluation
    preds = []; trues = []
    with torch.no_grad():
        for X,y in test_loader:
            out = model(X.to(device)); p = out.argmax(1).cpu().numpy()
            preds.extend(p.tolist()); trues.extend(y.numpy().tolist())
    preds = np.array(preds); trues = np.array(trues)
    acc = (preds==trues).mean()
    print("TEST ACC:", acc)
    print("Confusion matrix:")
    cm = confusion(trues, preds, n_classes)
    print(cm)
    print("Sample mismatches (first 10):")
    mism = np.where(preds!=trues)[0]
    for i in mism[:10]:
        print("idx", i, "true", trues[i], "pred", preds[i])
    return

def run_gear(csv, sensor_src, sensor_tgt, seed, epochs, verbose=True):
    df = pd.read_csv(csv); cols=list(df.columns)
    if sensor_src not in cols or sensor_tgt not in cols:
        raise RuntimeError("sensor names not found in CSV columns:", cols)
    label_col = [c for c in cols if 'fault' in c.lower() or 'label' in c.lower() or 'class' in c.lower()]
    label_col = label_col[0] if label_col else cols[-1]
    arr_s = df[sensor_src].values; labs = df[label_col].values
    arr_t = df[sensor_tgt].values; labs2 = df[label_col].values
    Xs = windows_single(arr_s, win=256, stride=256)
    ys = window_labels_series(labs, win=256, stride=256)
    Xt = windows_single(arr_t, win=256, stride=256)
    yt = window_labels_series(labs2, win=256, stride=256)
    print("SRC windows", Xs.shape, "TGT windows", Xt.shape)
    print("SRC labels unique", np.unique(ys, return_counts=True))
    print("TGT labels unique", np.unique(yt, return_counts=True))
    # canonical mapping
    mapd, canon = canonical_map(ys, yt)
    ys_m = np.array([mapd[v] for v in ys], dtype=int)
    yt_m = np.array([mapd[v] for v in yt], dtype=int)
    # then same train debug flow as pipe
    # reuse run_pipe logic by saving arrays and calling same flows
    # small wrapper: save arrays to temp np and call run_pipe-like path
    # To keep code short, call run_pipe behavior directly with arrays
    # Build train/val split
    rng = np.random.RandomState(seed); idx = np.arange(len(ys_m)); rng.shuffle(idx)
    n_val = max(1, int(0.2*len(idx))); val_idx = idx[:n_val]; tr_idx = idx[n_val:]
    Xtr, ytr = Xs[tr_idx], ys_m[tr_idx]; Xval, yval = Xs[val_idx], ys_m[val_idx]
    mu,sigma = compute_stats(Xtr)
    print("mu shape", np.shape(mu), "sigma min/max", (np.min(sigma), np.max(sigma)))
    # loaders
    tr_ds = NPDataset(Xtr, ytr, mu=mu, sigma=sigma)
    val_ds = NPDataset(Xval, yval, mu=mu, sigma=sigma)
    test_ds = NPDataset(Xt, yt_m, mu=mu, sigma=sigma)
    tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = max(np.max(ys_m), np.max(yt_m)) + 1
    model = TinyNet1D(1, n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best_val=-1; best_state=None; wait=0; patience=5
    for ep in range(1, epochs+1):
        tr_l,tr_a = train_epoch(model, tr_loader, opt, device)
        v_l,v_a = eval_acc(model, val_loader, device)
        print(f"EP{ep} tr_acc {tr_a:.4f} val_acc {v_a:.4f}")
        if v_a > best_val + 1e-9:
            best_val=v_a; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else:
            wait += 1
            if wait>=patience:
                print("Early stop"); break
    if best_state is not None:
        model.load_state_dict(best_state)
    preds=[]; trues=[]
    with torch.no_grad():
        for X,y in test_loader:
            out = model(X.to(device)); p = out.argmax(1).cpu().numpy()
            preds.extend(p.tolist()); trues.extend(y.numpy().tolist())
    preds=np.array(preds); trues=np.array(trues)
    acc = (preds==trues).mean()
    print("TEST ACC:", acc)
    print("Confusion matrix:")
    cm = confusion(trues,preds, n_classes)
    print(cm)
    return

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['pipe','gear'], required=True)
    ap.add_argument('--src-csv', required=True)
    ap.add_argument('--tgt-csv', required=True)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--sensor-src', type=str, default='sensor1')
    ap.add_argument('--sensor-tgt', type=str, default='sensor2')
    args = ap.parse_args()
    if args.mode=='pipe':
        run_pipe(args.src_csv, args.tgt_csv, args.seed, args.epochs)
    else:
        run_gear(args.src_csv, args.sensor_src, args.sensor_tgt, args.seed, args.epochs)
