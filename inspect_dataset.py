# inspect_dataset.py
import argparse, os, json
import numpy as np
from collections import Counter
import torch

# try to import project loader; fallback to CSV logic like oracle.py
try:
    from dataset.vibration_dataset import VibrationDataset as VibrationDS
except Exception:
    VibrationDS = None
try:
    from dataset.gear_dataset import GearWindowDataset as GearDS
except Exception:
    GearDS = None

def csv_windows_info(csv_path, sensor_cols, label_col, window_len=256, stride=128):
    import pandas as pd
    df = pd.read_csv(csv_path)
    if label_col not in df.columns:
        raise RuntimeError(f"Label col {label_col} not in {csv_path}; cols: {list(df.columns)}")
    labels = df[label_col].astype(str).to_numpy()
    T = len(df)
    starts = list(range(0, T - window_len + 1, stride))
    win_labels = []
    for s in starts:
        w = labels[s:s+window_len]
        # mode
        vals, counts = np.unique(w, return_counts=True)
        lab = vals[counts.argmax()]
        win_labels.append(lab)
    cnt = Counter(win_labels)
    return {"n_windows": len(win_labels), "class_counts": dict(cnt), "n_raw_samples": T, "unique_raw_labels": list(sorted(set(labels)))}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--domain", required=True)
    args = p.parse_args()
    root = args.dataset_root
    d = args.domain

    # heuristics same as oracle.py
    csv_map = {
        "pipe_half": "half_inch_pipe.csv",
        "pipe_one":  "one_inch_pipe.csv",
        "gear":      "gear_dataset_balanced.csv",
        "gear_s1":   "gear_dataset_balanced.csv",
        "gear_s2":   "gear_dataset_balanced.csv",
    }
    sensors = {
        "pipe_half": ["x","y","z"],
        "pipe_one":  ["x","y","z"],
        "gear":      ["sensor1","sensor2"],
        "gear_s1":   ["sensor1"],
        "gear_s2":   ["sensor2"]
    }
    labels = {
        "pipe_half": "class",
        "pipe_one":  "class",
        "gear":      "gear_fault_desc",
        "gear_s1":   "gear_fault_desc",
        "gear_s2":   "gear_fault_desc"
    }

    # try project dataset classes first (if available)
    try:
        if VibrationDS and d in ["pipe_half","pipe_one"]:
            ds = VibrationDS(root, d, split="all")
            print("Using VibrationDataset class from dataset/ module.")
            print("Total windows:", len(ds))
            # try to access label array attributes if present
            for name in ("window_labels","labels","y"):
                if hasattr(ds, name):
                    arr = getattr(ds, name)
                    try:
                        import numpy as np
                        cc = dict(zip(*np.unique(arr, return_counts=True)))
                        print("Found label array", name, "counts:", cc)
                        break
                    except Exception:
                        pass
            return
        if GearDS and d.startswith("gear"):
            # try sensor argument if supported
            if d == "gear_s1":
                ds = GearDS(root, sensor="sensor1")
            elif d == "gear_s2":
                ds = GearDS(root, sensor="sensor2")
            else:
                ds = GearDS(root)
            print("Using GearWindowDataset class.")
            print("Total windows:", len(ds))
            for name in ("window_labels","labels","y"):
                if hasattr(ds, name):
                    arr = getattr(ds, name)
                    try:
                        import numpy as np
                        cc = dict(zip(*np.unique(arr, return_counts=True)))
                        print("Found label array", name, "counts:", cc)
                        break
                    except Exception:
                        pass
            return
    except Exception as e:
        print("Project dataset class inspection failed:", e)

    # fallback to CSV heuristics
    csvp = os.path.join(root, csv_map[d])
    print("Using CSV fallback on", csvp)
    info = csv_windows_info(csvp, sensors[d], labels[d])
    print(json.dumps(info, indent=2))

if __name__ == "__main__":
    main()
