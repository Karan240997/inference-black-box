"""Summarize benchmark.cpp CSV as medians per dataset, codec and worker count."""
import csv
import itertools
import statistics
import sys


def group_key(row):
    return row["dataset"], row["mode"], int(row["workers"])


def main():
    rows = sorted(csv.DictReader(sys.stdin), key=group_key)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "mode", "workers", "trials", "stored_bytes",
                     "raw_to_stored", "median_encode_MiB_s", "median_decode_MiB_s"])
    for (dataset, mode, workers), group in itertools.groupby(rows, key=group_key):
        trials = list(group)
        sizes = {(int(r["raw_bytes"]), int(r["stored_bytes"])) for r in trials}
        if len(sizes) != 1:
            raise ValueError(f"Encoded size changed across trials for {dataset}, {mode}")
        raw, stored = sizes.pop()
        rates = [statistics.median(float(r[k]) for r in trials)
                 for k in ("encode_MiB_s", "decode_MiB_s")]
        writer.writerow([dataset, mode, workers, len(trials), stored, f"{raw / stored:.4f}",
                         *(f"{rate:.1f}" for rate in rates)])


if __name__ == "__main__":
    main()
