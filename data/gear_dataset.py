import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class GearWindowDataset(Dataset):
    """
    Windowed gear-vibration dataset from gear_dataset_balanced.csv.

    Each sample:
      x: (2, window_size) tensor   (sensor1, sensor2)
      y: class index (int)
      domain_id: string ("low_speed" / "high_speed" or similar)
    """

    def __init__(
        self,
        csv_path: str,
        window_size: int = 256,
        stride: int = 128,
        normalize: bool = True,
    ):
        super().__init__()
        self.csv_path = csv_path
        self.window_size = window_size
        self.stride = stride
        self.normalize = normalize

        df = pd.read_csv(csv_path)

        # Raw arrays
        s1 = df["sensor1"].values.astype(np.float32)
        s2 = df["sensor2"].values.astype(np.float32)
        self.speed = df["speedSet"].values.astype(np.float32)
        self.labels_str = df["gear_fault_desc"].values.astype(str)

        # Label mapping (keep "No fault" first if exists)
        unique_labels = list(dict.fromkeys(self.labels_str))  # preserves order
        if "No fault" in unique_labels:
            unique_labels.remove("No fault")
            unique_labels = ["No fault"] + unique_labels

        self.label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
        self.idx_to_label = {i: lbl for lbl, i in self.label_to_idx.items()}

        self.labels_idx = np.array(
            [self.label_to_idx[lbl] for lbl in self.labels_str],
            dtype=np.int64,
        )

        # Build 2-channel signal: (2, N)
        self.sig = np.stack([s1, s2], axis=0)

        # Normalize
        if self.normalize:
            mean = self.sig.mean(axis=1, keepdims=True)
            std = self.sig.std(axis=1, keepdims=True) + 1e-8
            self.sig = (self.sig - mean) / std

        # Domains based on speed
        self._init_domains()

        # Build window samples
        self.samples = []  # (start_idx, label_idx, domain_id)
        N = self.sig.shape[1]
        W = self.window_size

        for start in range(0, N - W + 1, self.stride):
            end = start + W
            window_labels = self.labels_idx[start:end]
            if not np.all(window_labels == window_labels[0]):
                continue

            window_speeds = self.speed[start:end]
            speed_val = float(window_speeds[W // 2])
            domain_id = self._speed_to_domain(speed_val)
            self.samples.append((start, int(window_labels[0]), domain_id))

        print(f"[GearWindowDataset] {csv_path} | windows={len(self.samples)}")
        print("  Label mapping:", self.label_to_idx)
        print("  Domain map:", self.domain_map)

    def _init_domains(self):
        """
        Create 2 domains based on speedSet:
          - low_speed
          - high_speed
        threshold = median of unique speeds.
        """
        unique_speeds = np.unique(self.speed)
        unique_speeds = np.sort(unique_speeds)
        if len(unique_speeds) == 1:
            self.domain_map = {float(unique_speeds[0]): "speed_0"}
        else:
            threshold = float(unique_speeds[len(unique_speeds) // 2])
            self.domain_map = {}
            for s in unique_speeds:
                if s <= threshold:
                    self.domain_map[float(s)] = "low_speed"
                else:
                    self.domain_map[float(s)] = "high_speed"

    def _speed_to_domain(self, s: float) -> str:
        if s in self.domain_map:
            return self.domain_map[s]
        speeds = np.array(sorted(self.domain_map.keys()), dtype=float)
        threshold = speeds[len(speeds) // 2]
        return "low_speed" if s <= threshold else "high_speed"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        start, label_idx, domain_id = self.samples[idx]
        end = start + self.window_size
        x_win = self.sig[:, start:end]  # (2, W)

        x_t = torch.from_numpy(x_win).float()
        y_t = torch.tensor(label_idx, dtype=torch.long)
        return x_t, y_t, domain_id
