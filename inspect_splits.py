# inspect_splits.py
import os, json, argparse
import numpy as np
from collections import Counter
import pandas as pd

# copy the CSV-mapping used by oracle.py (must match)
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

def make_windows_from_csv(csvp, sensor_cols, label_col, window_len=256, stride=128):
    df = pd.read_csv(csvp)
    # normalize labels exactly as oracle.py does
    lab_series = df[label_col].astype(str).str.strip().str.lower()
    labels_raw = lab_series.to_numpy()
    data = df[sensor_cols].astype(float).to_numpy()
    T = data.shape[0]
    starts = list(range(0, T - window_len + 1, stride))
    win_labels = []
    win_raw_label_strings = []
    for s in starts:
        w = labels_raw[s:s+window_len]
        vals, counts = np.unique(w, return_counts=True)
        lab = vals[counts.argmax()]
        win_labels.append(lab)
        win_raw_label_strings.append(lab)
    return np.array(win_labels), win_raw_label_strings

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--domain", required=True)
    args = p.parse_args()
    root = args.dataset_root
    d = args.domain
    if d not in csv_map:
        raise SystemExit(f"Domain {d} not in mapping")

    csvp = os.path.join(root, csv_map[d])
    print("CSV path:", csvp)
    win_labels, win_raw = make_windows_from_csv(csvp, sensors[d], labels[d])
    N = len(win_labels)
    split = int(0.8 * N)
    train = win_labels[:split]
    test = win_labels[split:]
    print("Total windows:", N)
    print("Train windows:", len(train), "Test windows:", len(test))
    print("Unique raw label strings (sorted):", sorted(list(set(win_labels))))
    # map sorted unique to integer indices (same mapping oracle used)
    uniq = sorted(list(set(win_labels)))
    label_to_idx = {lab:i for i,lab in enumerate(uniq)}
    print("Label -> index mapping (string -> int):")
    for k,v in label_to_idx.items():
        print(f"  '{k}' -> {v}")
    # counts
    ctr_train = Counter(train)
    ctr_test = Counter(test)
    print("\nPer-class counts (train):")
    for lab in uniq:
        print(f"  '{lab}': {ctr_train.get(lab,0)}")
    print("\nPer-class counts (test):")
    for lab in uniq:
        print(f"  '{lab}': {ctr_test.get(lab,0)}")

    # show first 40 window labels (train vs test) for quick eyeballing
    print("\nFirst 20 train window labels (strings):")
    for i in range(min(20, len(train))):
        print(i, train[i])
    print("\nFirst 20 test window labels (strings):")
    for i in range(min(20, len(test))):
        print(split + i, test[i])

    # show any labels that appear in test but not in train (set difference)
    train_set = set(train)
    test_set = set(test)
    only_in_test = sorted(list(test_set - train_set))
    only_in_train = sorted(list(train_set - test_set))
    print("\nLabels only in TEST (not in train):", only_in_test)
    print("Labels only in TRAIN (not in test):", only_in_train)

    # Frequency ratios and a simple sanity check: if any test class count is zero -> bad
    zeros = [lab for lab,c in ctr_test.items() if c == 0]
    if zeros:
        print("\n*** WARNING: test contains classes with 0 instances (in test counts):", zeros)

if __name__ == '__main__':
    main()
