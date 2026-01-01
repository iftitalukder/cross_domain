#!/usr/bin/env python3
import argparse, os, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

def ensure_dir(dirname):
    Path(dirname).mkdir(parents=True, exist_ok=True)

def load_array(path):
    a = np.load(path, allow_pickle=True)
    # convert bytes -> str when needed
    if a.dtype.type is np.bytes_:
        a = a.astype(str)
    return a

def compute_confusion(trues, preds, labels):
    label_to_idx = {lab:i for i,lab in enumerate(labels)}
    K = len(labels)
    cm = np.zeros((K,K), dtype=int)
    for t,p in zip(trues, preds):
        cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm

def plot_cm(cm, labels, outpath, cmap='Blues', figsize=(7,6), dpi=300):
    K = len(labels)
    # row-normalized for visualization (% of true-class samples)
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_norm = cm.astype(float) / (row_sums + 1e-12)
    # setup figure
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # ticks
    ax.set_xticks(np.arange(K))
    ax.set_yticks(np.arange(K))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title(Path(outpath).name.replace('_',' ').title())
    # annotate cells with counts and percentages
    max_val = cm.max() if cm.size else 1
    for i in range(K):
        for j in range(K):
            count = cm[i,j]
            pct = cm_norm[i,j]*100.0
            text = f"{count}\n({pct:0.1f}\%)"
            color = "white" if cm_norm[i,j] > 0.5 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)
    plt.tight_layout()
    # save high-res
    out_pdf = outpath + ".pdf"
    out_png = outpath + ".png"
    fig.savefig(out_pdf, dpi=dpi)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")

def write_csv(cm, labels, outpath):
    csv_path = outpath + "_matrix.csv"
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + list(labels))
        for i, lab in enumerate(labels):
            row = [lab] + cm[i].tolist()
            w.writerow(row)
    print("Saved matrix CSV:", csv_path)

def print_metrics(cm, labels):
    # per-class precision & recall
    tp = np.diag(cm)
    support = cm.sum(axis=1)            # true counts per class
    preds_sum = cm.sum(axis=0)          # predicted counts per class
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = tp / (support + 1e-12)
        precision = tp / (preds_sum + 1e-12)
    print("\nPer-class performance:")
    for i,lab in enumerate(labels):
        print(f"  {lab:20s}  support={support[i]:4d}  precision={precision[i]:.3f}  recall={recall[i]:.3f}")
    # overall accuracy
    acc = tp.sum() / cm.sum() if cm.sum()>0 else 0.0
    print(f"\nOverall accuracy: {acc:.4f}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--preds', type=str, help='.npy file with predictions (1D)')
    p.add_argument('--trues', type=str, help='.npy file with true labels (1D)')
    p.add_argument('--folder', type=str, help='folder with multiple preds/trues pairs (optional)')
    p.add_argument('--out', type=str, required=True, help='output base path or folder')
    args = p.parse_args()

    ensure_dir(Path(args.out).parent if args.out.endswith('.pdf') or args.out.endswith('.png') else args.out)

    pairs = []
    if args.folder:
        folder = Path(args.folder)
        # look for *_preds.npy / *_trues.npy pairs
        preds_files = list(folder.glob('*_preds.npy'))
        for pf in preds_files:
            stem = pf.stem.replace('_preds','')
            tf = folder / (stem + '_trues.npy')
            if tf.exists():
                outbase = Path(args.out) / stem if Path(args.out).is_dir() else Path(args.out) / stem
                pairs.append((str(pf), str(tf), str(outbase)))
    if args.preds and args.trues:
        outbase = args.out
        pairs.append((args.preds, args.trues, outbase))

    if not pairs:
        print("No input pairs found. Provide --preds and --trues or a --folder.")
        return

    for preds_path, trues_path, outbase in pairs:
        preds = load_array(preds_path)
        trues = load_array(trues_path)
        # ensure lengths match
        if preds.shape[0] != trues.shape[0]:
            raise RuntimeError(f"Length mismatch: preds {preds.shape} vs trues {trues.shape}")
        # canonical label list: use labels appearing in trues in the order of first occurrence
        unique_trues = []
        for v in trues:
            if v not in unique_trues:
                unique_trues.append(v)
        labels = unique_trues
        cm = compute_confusion(trues, preds, labels)
        outpath = outbase if outbase.endswith('.pdf')==False else outbase[:-4]
        # if user provided directory, join with stem
        if Path(args.out).is_dir():
            outpath = str(Path(args.out) / Path(outbase).name)
        ensure_dir(Path(outpath).parent)
        plot_cm(cm, labels, outpath)
        write_csv(cm, labels, outpath)
        print_metrics(cm, labels)

if __name__ == '__main__':
    main()
