import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal

# =========================
# USER SETTINGS
# =========================
FS = 100.0                 # sampling frequency (Hz)
WIN_LEN = 256              # samples per analysis window
OUTDIR = Path("figures")
OUTDIR.mkdir(exist_ok=True)

gear_csv = "dataset/gear_dataset_balanced.csv"
channel = "sensor1"        # change to 'sensor2' if you prefer

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(gear_csv)
if channel not in df.columns:
    raise ValueError(f"Channel '{channel}' not found in {gear_csv}")

x_full = df[channel].values.astype(float)

if len(x_full) < WIN_LEN:
    raise ValueError(f"Not enough samples in file ({len(x_full)}) for WIN_LEN={WIN_LEN}")

# Take first window and demean
x = x_full[:WIN_LEN]
x = x - np.mean(x)
t = np.arange(WIN_LEN) / FS

# =========================
# SPECTROGRAM (TIME–FREQUENCY)
# =========================
# STFT / spectrogram parameters
nperseg = 128
noverlap = 64

f, tt, Sxx = signal.spectrogram(
    x,
    fs=FS,
    nperseg=nperseg,
    noverlap=noverlap,
    scaling="density",
    mode="magnitude",
)

# =========================
# BAND-LIMITED SPECTRAL REPRESENTATION (BandSpec-style)
# =========================
# Simple example: magnitude of rFFT, drop DC, keep low–mid band
X = np.fft.rfft(x)
freqs = np.fft.rfftfreq(len(x), d=1.0 / FS)
mag = np.abs(X)

# Remove DC component
freqs = freqs[1:]
mag = mag[1:]

# Keep band up to e.g. 40 Hz (low–mid frequency region)
band_max = 40.0
band_mask = freqs <= band_max
freqs_band = freqs[band_mask]
mag_band = mag[band_mask]

# Normalize for visualization
mag_band = mag_band / (mag_band.max() + 1e-12)

# =========================
# PLOT FIGURE 3 (1×3 GRID)
# =========================
fig, axes = plt.subplots(1, 3, figsize=(10, 3))

# (a) Time-domain signal
ax = axes[0]
ax.plot(t, x, linewidth=0.8)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Acceleration deviation (g)")
ax.set_title("(a) Time-domain signal")
ax.grid(True, alpha=0.3)

# (b) Spectrogram
ax = axes[1]
im = ax.pcolormesh(tt, f, Sxx, shading="gouraud")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
ax.set_title("(b) Spectrogram")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# (c) Band-limited spectral feature
ax = axes[2]
ax.plot(freqs_band, mag_band, linewidth=0.8)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Normalized magnitude")
ax.set_title("(c) Band-limited spectrum")
ax.grid(True, alpha=0.3)

plt.tight_layout()
outfile = OUTDIR / "fig3_gear_time_freq_bandspec.png"
plt.savefig(outfile, dpi=300)
plt.close()

print(f"✅ Figure 3 saved to {outfile}")
