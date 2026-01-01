# inspect_pipe_windows.py

from collections import Counter
from data import build_default_pipe_and_gear_datasets


def summarize(ds, name):
    print(f"\n=== {name} ===")
    print(f"Total windows: {len(ds)}")
    counts = Counter()
    for i in range(len(ds)):
        _, y, _ = ds[i]
        counts[int(y)] += 1
    for idx, c in sorted(counts.items()):
        print(f"  class {idx}: {c} windows (label = {ds.idx_to_label[idx]})")


def main():
    datasets = build_default_pipe_and_gear_datasets(
        data_root="dataset",
        window_size=256,
        stride=256,   # non-overlapping, same as LODO script
        drop_last=True,
    )

    summarize(datasets["pipe_half"], "pipe_half")
    summarize(datasets["pipe_one"], "pipe_one")


if __name__ == "__main__":
    main()
