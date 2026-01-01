import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# USER SETTINGS
# =========================
FS = 100.0               # sampling frequency (Hz)
DURATION = 3.0           # seconds to display
OUTDIR = Path("figures")
OUTDIR.mkdir(exist_ok=True)

# =========================
# HELPER FUNCTION
# =========================
def make_segment(x):
    """Return demeaned segment of length FS*DURATION."""
    n = int(FS * DURATION)
    if len(x) < n:
        raise ValueError(f"Signal shorter than {DURATION} seconds.")
    x = x[:n]
    x = x - np.mean(x)          # demean for visualization
    t = np.arange(n) / FS
    return t, x

def plot_signal_pair(x1, x2, outfile1, outfile2, title1, title2):
    """
    Plot two signals with the same y-limits (pairwise consistent).
    x1, x2 are full-length numpy arrays.
    """
    t1, s1 = make_segment(x1)
    t2, s2 = make_segment(x2)

    # Shared y-limits for the pair
    ymin = min(s1.min(), s2.min())
    ymax = max(s1.max(), s2.max())
    margin = 0.05 * (ymax - ymin + 1e-12)
    ylim = (ymin - margin, ymax + margin)

    # First plot
    plt.figure(figsize=(4.2, 2.2))
    plt.plot(t1, s1, linewidth=0.8)
    plt.xlabel("Time (s)")
    plt.ylabel("Acceleration deviation (g)")
    plt.title(title1)
    plt.ylim(ylim)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile1, dpi=300)
    plt.close()

    # Second plot
    plt.figure(figsize=(4.2, 2.2))
    plt.plot(t2, s2, linewidth=0.8)
    plt.xlabel("Time (s)")
    plt.ylabel("Acceleration deviation (g)")
    plt.title(title2)
    plt.ylim(ylim)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile2, dpi=300)
    plt.close()

# =========================
# PIPE DATASET
# =========================

df_pipe_small = pd.read_csv("dataset/half_inch_pipe.csv")
df_pipe_large = pd.read_csv("dataset/one_inch_pipe.csv")

if "x" not in df_pipe_small.columns or "x" not in df_pipe_large.columns:
    raise ValueError("Channel 'x' not found in pipe CSV files.")

pipe_small_x = df_pipe_small["x"].values
pipe_large_x = df_pipe_large["x"].values

plot_signal_pair(
    pipe_small_x,
    pipe_large_x,
    OUTDIR / "half_inch_pipe.png",
    OUTDIR / "one_inch_pipe.png",
    "Pipe vibration (1.27 cm diameter)",
    "Pipe vibration (2.54 cm diameter)",
)

# =========================
# GEAR DATASET
# =========================

gear_csv = "dataset/gear_dataset_balanced.csv"
df_gear = pd.read_csv(gear_csv)

if "sensor1" not in df_gear.columns or "sensor2" not in df_gear.columns:
    raise ValueError("Columns 'sensor1' and 'sensor2' not found in gear CSV.")

sensor1 = df_gear["sensor1"].values
sensor2 = df_gear["sensor2"].values

plot_signal_pair(
    sensor1,
    sensor2,
    OUTDIR / "fig_gear_sensor1_time.png",
    OUTDIR / "fig_gear_sensor2_time.png",
    "Gear vibration (Sensor 1)",
    "Gear vibration (Sensor 2)",
)

print("✅ Figure 2 signals generated successfully (demeaned, paired y-limits).")
