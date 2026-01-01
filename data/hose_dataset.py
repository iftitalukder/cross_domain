import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class HosePipeWindowDataset(Dataset):
    """
    Creates windowed samples from a single pipe-diameter CSV.

    Each sample:
      x: (3, window_size) tensor
      y: class index (int)
      domain_id: string, e.g. "half" or "one"
    """

    def __init__(
        self,
        csv_path: str,
        domain_id: str,
        window_size: int = 256,
        stride: int = 128,
        normalize: bool = True,
    ):
        super().__init__()
        self.csv_path = csv_path
        self.domain_id = domain_id
        self.window_size = window_size
        self.stride = stride
        self.normalize = normalize

        df = pd.read_csv(csv_path)

        # Raw arrays
        self.x_arr = df["x"].values.astype(np.float32)
        self.y_arr = df["y"].values.astype(np.float32)
        self.z_arr = df["z"].values.astype(np.float32)

        # Map class column to integer indices starting at 0
        raw_labels = df["class"].values
        unique_labels = sorted(np.unique(raw_labels))
        self.label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
        self.idx_to_label = {i: lbl for lbl, i in self.label_to_idx.items()}
        self.labels = np.array(
            [self.label_to_idx[lbl] for lbl in raw_labels],
            dtype=np.int64,
        )

        # Precompute window start indices where label is constant
        self.samples = []  # list of (start_index, class_index)
        N = len(self.labels)
        W = self.window_size

        for start in range(0, N - W + 1, self.stride):
            window_labels = self.labels[start:start + W]
            if np.all(window_labels == window_labels[0]):
                self.samples.append((start, int(window_labels[0])))

        # Global normalization per domain
        if self.normalize:
            all_vals = np.stack(
                [self.x_arr, self.y_arr, self.z_arr], axis=0
            )  # (3, N)
            self.mean = all_vals.mean(axis=1, keepdims=True)  # (3, 1)
            self.std = all_vals.std(axis=1, keepdims=True) + 1e-8
        else:
            self.mean = np.zeros((3, 1), dtype=np.float32)
            self.std = np.ones((3, 1), dtype=np.float32)

        print(f"[HosePipeWindowDataset] {csv_path} | domain={domain_id} | "
              f"windows={len(self.samples)} | classes={self.label_to_idx}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        start, cls_idx = self.samples[idx]
        end = start + self.window_size

        x_win = self.x_arr[start:end]
        y_win = self.y_arr[start:end]
        z_win = self.z_arr[start:end]

        sig = np.stack([x_win, y_win, z_win], axis=0)  # (3, W)
        sig = (sig - self.mean) / self.std

        x_t = torch.from_numpy(sig).float()
        y_t = torch.tensor(cls_idx, dtype=torch.long)
        domain_id = self.domain_id

        return x_t, y_t, domain_id
