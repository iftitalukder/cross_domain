# data/spectral_wrapper.py

import torch
from torch.utils.data import Dataset


class SpectralWrapperDataset(Dataset):
    """
    TinyDG-BandSpec wrapper.

    Wraps a time-domain vibration dataset and converts each window
    to a band-limited, normalized frequency-domain magnitude representation.

    Assumes base_ds[idx] -> (x, y, d)
      - x: (C, T) time-domain signal
      - y: label
      - d: domain id

    Output:
      - x_spec: (C, F_sel) spectral magnitude (log-compressed + normalized)
      - y: same label
      - d: same domain id
    """

    def __init__(
        self,
        base_ds,
        use_log: bool = True,
        max_bins: int | None = 128,  # band-limit: keep first N freq bins
        drop_dc: bool = True,        # drop DC component by default
        normalize: bool = True,      # per-window spectral normalization
    ):
        super().__init__()
        self.base_ds = base_ds
        self.use_log = use_log
        self.max_bins = max_bins
        self.drop_dc = drop_dc
        self.normalize = normalize

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y, d = self.base_ds[idx]  # x: (C, T)

        # Ensure tensor
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)

        # rFFT over time dimension: x: (C, T) -> X: (C, F_rfft)
        X = torch.fft.rfft(x, dim=-1)
        mag = torch.abs(X)  # (C, F_rfft)

        # Optionally drop DC component (bin 0)
        if self.drop_dc and mag.size(-1) > 1:
            mag = mag[..., 1:]

        # Optionally keep only first max_bins frequency bins
        if self.max_bins is not None and mag.size(-1) > self.max_bins:
            mag = mag[..., : self.max_bins]

        # Optional log compression: log(1 + |X|)
        if self.use_log:
            mag = torch.log1p(mag)

        # Per-window spectral normalization (TinyDG-BandSpec)
        # Normalize each channel's spectrum by its mean magnitude
        if self.normalize:
            mean_mag = mag.mean(dim=-1, keepdim=True)  # (C, 1)
            mag = mag / (mean_mag + 1e-6)

        return mag, y, d
