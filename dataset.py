# dataset.py

from collections import Counter

from data import build_default_pipe_and_gear_datasets


def summarize_dataset(name, ds):
    print(f"\n=== Dataset: {name} ===")
    print(f"  CSV path: {ds.csv_path}")
    print(f"  Domain id: {ds.domain_id}")
    print(f"  Num windows: {len(ds)}")
    print(f"  Signal columns: {ds.signal_cols}")
    print(f"  Label column: {ds.label_col}")
    print(f"  Classes ({len(ds.class_names)}): {ds.class_names}")

    x, y, d = ds[0]
    print(f"  Sample[0] x.shape: {tuple(x.shape)} (C, T)")
    print(f"  Sample[0] y (idx): {int(y)} -> {ds.idx_to_label[int(y)]}")
    print(f"  Sample[0] d (domain id): {int(d)}")

    n = min(len(ds), 1000)
    labels = []
    for i in range(n):
        _, y_i, _ = ds[i]
        labels.append(int(y_i))
    dist = Counter(labels)
    print(f"  Label distribution on first {n} windows:")
    for label_idx, count in dist.items():
        label_name = ds.idx_to_label[label_idx]
        print(f"    {label_idx} ({label_name}): {count}")


def main():
    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=128,
        drop_last=True,
    )

    for name, ds in datasets.items():
        summarize_dataset(name, ds)


if __name__ == "__main__":
    main()
