import os
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class VibrationCSVDataset(Dataset):
    """
    Generic windowed dataset for vibration CSV files.

    Each sample = (x, y, d):
      - x: Tensor [C, T]  (C = channels, T = time steps)
      - y: class index (LongTensor scalar)
      - d: domain id (LongTensor scalar)
    """

    def __init__(
        self,
        csv_path: str,
        signal_cols: List[str],
        label_col: str,
        domain_id: int,
        window_size: int = 256,
        stride: int = 128,
        drop_last: bool = True,
    ) -> None:
        super().__init__()

        self.csv_path = csv_path
        self.signal_cols = list(signal_cols)
        self.label_col = label_col
        self.domain_id = int(domain_id)
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.drop_last = bool(drop_last)

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        df = pd.read_csv(csv_path)

        needed_cols = self.signal_cols + [self.label_col]
        df = df.dropna(subset=needed_cols)

        signals = df[self.signal_cols].to_numpy(dtype=np.float32)  # (T, C)

        raw_labels = df[self.label_col]
        self.class_names = sorted(raw_labels.unique().tolist())
        self.label_to_idx: Dict = {c: i for i, c in enumerate(self.class_names)}
        self.idx_to_label: Dict[int, str] = {i: c for c, i in self.label_to_idx.items()}

        labels = raw_labels.map(self.label_to_idx).to_numpy(dtype=np.int64)  # (T,)

        self.signals = signals
        self.labels = labels

        self.indices: List[Tuple[int, int]] = []
        T = len(self.signals)

        if T < self.window_size:
            raise ValueError(
                f"Not enough samples ({T}) in {csv_path} for window_size={self.window_size}"
            )

        pos = 0
        while True:
            if pos + self.window_size > T:
                if self.drop_last:
                    break
                else:
                    pos = T - self.window_size
                    if pos < 0:
                        break

            window_labels = self.labels[pos : pos + self.window_size]
            values, counts = np.unique(window_labels, return_counts=True)
            majority_label = int(values[np.argmax(counts)])

            self.indices.append((pos, majority_label))
            pos += self.stride

            if pos + self.window_size > T and self.drop_last:
                break

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        start, label_idx = self.indices[idx]

        window = self.signals[start : start + self.window_size]  # (T, C)
        window = window.T  # (C, T)

        x = torch.from_numpy(window)
        y = torch.tensor(label_idx, dtype=torch.long)
        d = torch.tensor(self.domain_id, dtype=torch.long)
        return x, y, d


def build_default_pipe_and_gear_datasets(
    data_root: str = "dataset",
    window_size: int = 256,
    stride: int = 128,
    drop_last: bool = True,
):
    datasets = {}

    half_path = os.path.join(data_root, "half_inch_pipe.csv")
    datasets["pipe_half"] = VibrationCSVDataset(
        csv_path=half_path,
        signal_cols=["x", "y", "z"],
        label_col="class",
        domain_id=0,
        window_size=window_size,
        stride=stride,
        drop_last=drop_last,
    )

    one_path = os.path.join(data_root, "one_inch_pipe.csv")
    datasets["pipe_one"] = VibrationCSVDataset(
        csv_path=one_path,
        signal_cols=["x", "y", "z"],
        label_col="class",
        domain_id=1,
        window_size=window_size,
        stride=stride,
        drop_last=drop_last,
    )

    gear_path = os.path.join(data_root, "gear_dataset_balanced.csv")
    datasets["gear"] = VibrationCSVDataset(
        csv_path=gear_path,
        signal_cols=["sensor1", "sensor2"],
        label_col="gear_fault_desc",
        domain_id=2,
        window_size=window_size,
        stride=stride,
        drop_last=drop_last,
    )

    return datasets
