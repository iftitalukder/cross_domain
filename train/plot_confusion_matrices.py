

import os
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# Project imports (assumes repo root is parent of this file)
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data import build_default_pipe_and_gear_datasets
from models.tinydg_net import TinyDGNet


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def plot_cm(cm, labels, outpath, cmap='cividis', figsize=(7,6), dpi=300):
    """
    Plot a readable confusion matrix:
      - cividis cmap (colorblind-safe, low-harshness)
      - auto text contrast based on luminance
      - row-normalized visualization
    """
    K = len(labels)

    # row-normalized matrix for display
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_norm = cm.astype(float) / (row_sums + 1e-12)

    # figure
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap, aspect='auto')

    # colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    # ticks
    ax.set_xticks(np.arange(K))
    ax.set_yticks(np.arange(K))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title(Path(outpath).name.replace('_',' ').title(), fontsize=12)

    # improved text contrast based on luminance
    # cmap returns (r,g,b,a) in [0,1]
    for i in range(K):
        for j in range(K):
            count = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            text = f"{count}\n({pct:0.1f}%)"

            # background RGB from color map
            r, g, b, _ = im.cmap(cm_norm[i, j])

            # relative luminance 
            luminance = 0.2126*r + 0.7152*g + 0.0722*b
            color = "black" if luminance > 0.6 else "white"

            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()

    # save high resolution
    out_pdf = outpath + ".pdf"
    out_png = outpath + ".png"
    fig.savefig(out_pdf, dpi=dpi, bbox_inches='tight')
    fig.savefig(out_png, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved {out_pdf} and {out_png}")



def eval_model_get_preds(model, loader, device):
    model.eval()
    all_preds = []
    all_trues = []
    with torch.no_grad():
        for x, y, d in loader:
            x = x.to(device)
            logits = model(x, d.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_trues.append(y.numpy())
    if len(all_preds) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    preds = np.concatenate(all_preds, axis=0)
    trues = np.concatenate(all_trues, axis=0)
    return preds, trues


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['eval', 'from_files'], default='from_files', help='How to obtain preds/trues')
    p.add_argument('--ckpt', type=str, help='Path to checkpoint (required for eval mode)')
    p.add_argument('--exp_name', type=str, default='exp', help='Experiment name to include in titles/filenames')
    p.add_argument('--preds', type=str, help='Path to numpy file with predicted labels (for from_files)')
    p.add_argument('--trues', type=str, help='Path to numpy file with true labels (for from_files)')
    p.add_argument('--labels', type=str, help='Path to json list of class label names (optional)')
    p.add_argument('--output_dir', type=str, default='results/figures', help='Where to save figures')
    p.add_argument('--data_root', type=str, default='dataset', help='Dataset root (used in eval mode)')
    p.add_argument('--window_size', type=int, default=256)
    p.add_argument('--stride', type=int, default=256)
    p.add_argument('--tgt', type=str, default='pipe_one', help='Target dataset key when using eval mode (e.g. pipe_one, pipe_half)')
    p.add_argument('--num_domains', type=int, default=2, help='Number of domain embeddings used in model')
    args = p.parse_args()

    ensure_dir(args.output_dir)

    if args.mode == 'from_files':
        if not args.preds or not args.trues:
            raise ValueError('For from_files mode, --preds and --trues must be provided')
        preds = np.load(args.preds)
        trues = np.load(args.trues)
        if args.labels and Path(args.labels).exists():
            with open(args.labels, 'r') as f:
                labels = json.load(f)
        else:
            # fallback to integer labels
            n_classes = max(preds.max(), trues.max()) + 1 if preds.size and trues.size else 0
            labels = [str(i) for i in range(n_classes)]
    else:
        # eval mode: build datasets, load model, run eval on target test split
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Using device: {device}')
        datasets = build_default_pipe_and_gear_datasets(
            data_root=args.data_root,
            window_size=args.window_size,
            stride=args.stride,
            drop_last=True,
        )
        if args.tgt not in datasets:
            raise KeyError(f"Target dataset key '{args.tgt}' not found in built datasets. Available: {list(datasets.keys())}")
        ds_tgt = datasets[args.tgt]

        # The helper expects that the dataset has attributes signal_cols and class_names
        base_ds = ds_tgt
        num_classes = len(base_ds.class_names)
        in_channels = len(base_ds.signal_cols)

        model = TinyDGNet(
            in_channels=in_channels,
            num_classes=num_classes,
            num_domains=args.num_domains,
            feat_dim=64,
            dom_emb_dim=8,
        ).to(device)

        if not args.ckpt:
            raise ValueError('Checkpoint (--ckpt) is required in eval mode')
        ckpt = torch.load(args.ckpt, map_location='cpu')
        # handle different checkpoint formats
        if 'model_state' in ckpt:
            model.load_state_dict(ckpt['model_state'])
        else:
            model.load_state_dict(ckpt)
        model.to(device)

        # Build test loader from target dataset (assumes dataset is already the "remaining" test split)
        test_loader = torch.utils.data.DataLoader(ds_tgt, batch_size=128, shuffle=False, num_workers=0)
        preds, trues = eval_model_get_preds(model, test_loader, device)
        labels = base_ds.class_names

    # Compute confusion matrix
    if preds.size == 0 or trues.size == 0:
        print('No predictions or ground-truths found; exiting')
        return

    cm = confusion_matrix(trues, preds, labels=range(len(labels)))

    # Save raw arrays for reproducibility
    np.save(os.path.join(args.output_dir, f'{args.exp_name}_preds.npy'), preds)
    np.save(os.path.join(args.output_dir, f'{args.exp_name}_trues.npy'), trues)
    with open(os.path.join(args.output_dir, f'{args.exp_name}_labels.json'), 'w') as f:
        json.dump(labels, f, indent=2)

    # Plot raw counts
    out_raw = os.path.join(args.output_dir, f'{args.exp_name}_cm_raw.png')
    plot_cm(cm, labels, f'{args.exp_name} Confusion Matrix (raw counts)', out_raw, normalize=False)
    print(f'Saved raw confusion matrix to {out_raw}')

    # Plot normalized
    out_norm = os.path.join(args.output_dir, f'{args.exp_name}_cm_norm.png')
    plot_cm(cm, labels, f'{args.exp_name} Confusion Matrix (row-normalized)', out_norm, normalize=True)
    print(f'Saved normalized confusion matrix to {out_norm}')


if __name__ == '__main__':
    main()
