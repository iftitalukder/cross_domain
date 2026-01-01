#!/usr/bin/env python3
# tools/debug_naive_exp.py
import argparse, json, sys, numpy as np, pandas as pd, random, time
import torch, torch.nn as nn
from collections import Counter
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

# minimal model copy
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
    def __init__(self, X,y,mu=None,sigma=None):
        self.X=X.astype(np.float32); self.y=y.astype(np.int64)
        self.mu=mu; self.sigma=sigma
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = self.X[i]
        if self.mu is not None:
            if x.ndim==1:
                x = (x - self.mu) / (self.sigma + 1e-9)
                x = x[np.newaxis,:]
            else:
                x = (x - self.mu[:,None]) / (self.sigma[:,None] + 1e-9)
        else:
            if x.ndim==1: x = x[np.newaxis,:]
        return torch.from_numpy(x), int(self.y[i])

def compute_stats(X):
    if X.ndim==3:
        mu = X.mean(axis=(0,2)); sigma = X.std(axis=(0,2))+1e-9
        return mu, sigma
    else:
        mu = float(X.mean()); sigma=float(X.std())+1e-9
        return mu, sigma

def train_epoch(model, loader, optim, device):
    model.train(); crit=nn.CrossEntropyLoss(); tot=0; corr=0; ls=0.0
    for X,y in loader:
        X=X.to(device); y=y.to(device)
        optim.zero_grad(); out=model(X); loss=crit(out,y); loss.backward(); optim.step()
        ls += loss.item()*X.size(0); tot+=X.size(0); corr += (out.argmax(1)==y).sum().item()
    return ls/tot, corr/tot

def eval_acc(model, loader, device):
    model.eval(); crit=nn.CrossEntropyLoss(); tot=0; corr=0; ls=0.0
    with torch.no_grad():
        for X,y in loader:
            X=X.to(device); y=y.to(device)
            out=model(X); ls += crit(out,y).item()*X.size(0)
            tot+=X.size(0); corr += (out.argmax(1)==y).sum().item()
    return ls/tot, corr/tot

def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes,n_classes), dtype=int)
    for t,p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm

def run_debug(src_x, src_y, tgt_x, tgt_y, in_ch, n_classes, seed, epochs=20, batch_size=128, lr=1e-3):
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    Xs = np.load(src_x); ys = np.load(src_y)
    Xt = np.load(tgt_x); yt = np.load(tgt_y)
    print("Shapes: Xs", Xs.shape, "ys", ys.shape, "Xt", Xt.shape, "yt", yt.shape)
    # quick label distribution
    print("Source label counts:", np.unique(ys, return_counts=True))
    print("Target label counts:", np.unique(yt, return_counts=True))
    # split source 80/20 deterministic
    N = len(ys); idx = np.arange(N); np.random.shuffle(idx)
    n_val = max(1, int(0.2*N)); val_idx = idx[:n_val]; tr_idx = idx[n_val:]
    Xtr, ytr = Xs[tr_idx], ys[tr_idx]; Xval, yval = Xs[val_idx], ys[val_idx]
    mu,sigma = compute_stats(Xtr)
    print("Computed mu shape:", np.shape(mu), "sigma shape:", np.shape(sigma))
    # print some mu/sigma values, min/max
    if isinstance(mu, np.ndarray):
        print("mu sample:", mu[:min(5,len(mu))], "sigma sample:", sigma[:min(5,len(sigma))])
        print("sigma min/max:", float(sigma.min()), float(sigma.max()))
    else:
        print("mu scalar:", mu, "sigma scalar:", sigma)
    # quick check: random window stats pre/post norm
    print("Sample window stats (first train window): min,mean,std:", Xtr[0].min(), Xtr[0].mean(), Xtr[0].std())
    # apply normalization to a sample and show stats
    if Xtr.ndim==3:
        sample = (Xtr[0] - mu[:,None]) / (sigma[:,None]+1e-9)
        print("After norm: min,mean,std per-channel:", sample.min(axis=1), sample.mean(axis=1), sample.std(axis=1))
    else:
        sample = (Xtr[0] - mu) / (sigma+1e-9)
        print("After norm scalar: min,mean,std:", sample.min(), sample.mean(), sample.std())
    # prepare loaders
    tr_ds = NPDataset(Xtr, ytr, mu=mu, sigma=sigma)
    val_ds = NPDataset(Xval, yval, mu=mu, sigma=sigma)
    test_ds = NPDataset(Xt, yt, mu=mu, sigma=sigma)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    # model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyNet1D(in_ch, n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best_val=-1.0; best_state=None; wait=0; patience=5; best_ep=0
    for ep in range(1, epochs+1):
        tr_loss,tr_acc = train_epoch(model, tr_loader, opt, device)
        val_loss,val_acc = eval_acc(model, val_loader, device)
        print(f"EP{ep} tr_acc {tr_acc:.4f} val_acc {val_acc:.4f}")
        if val_acc > best_val + 1e-9:
            best_val=val_acc; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}; wait=0; best_ep=ep
        else:
            wait += 1
            if wait>=patience:
                print("Early stopping at ep", ep); break
    if best_state is not None:
        model.load_state_dict(best_state)
    # Evaluate test: collect preds and labels
    model.eval(); preds=[]; trues=[]
    with torch.no_grad():
        for X,y in test_loader:
            X=X.to(device)
            out = model(X)
            p = out.argmax(1).cpu().numpy()
            preds.extend(p.tolist()); trues.extend(y.numpy().tolist())
    preds = np.array(preds); trues = np.array(trues)
    acc = (preds==trues).mean()
    print("TEST ACC:", acc, "best_val", best_val, "best_ep", best_ep)
    print("Confusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(trues, preds, n_classes)
    print(cm)
    # print a few mismatches
    mism = np.where(preds!=trues)[0]
    print("Sample mismatches (first 10):")
    for i in mism[:10]:
        print("idx", i, "true", trues[i], "pred", preds[i])
    return

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src-x', required=True)
    p.add_argument('--src-y', required=True)
    p.add_argument('--tgt-x', required=True)
    p.add_argument('--tgt-y', required=True)
    p.add_argument('--in-ch', type=int, required=True)
    p.add_argument('--n-classes', type=int, required=True)
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--epochs', type=int, default=20)
    args = p.parse_args()
    run_debug(args.src_x, args.src_y, args.tgt_x, args.tgt_y, args.in_ch, args.n_classes, args.seed, epochs=args.epochs)
