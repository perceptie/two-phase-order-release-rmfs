"""Reconstruct the pre-slowdown events for every archived L2 pair.

With source matrices, --build-from and --output can create the compressed
archive. The ordinary check needs only the public NPZ, receipts and ledgers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_prefix import (DATA, RECEIPTS, START, KEY, F, N, ledgers, check, sha,
                          prefix, verify_matrix, verify_receipts)

ARCHIVE = DATA / "diagnostics/early_events.npz"


def pack(name, blocks):
    keys = sorted(blocks)
    offsets = np.cumsum([0]+[len(blocks[k]) for k in keys], dtype="<i8")
    return {name+"_key": np.asarray(keys, dtype="S64"),
            name+"_start": offsets,
            name+"_data": np.concatenate([blocks[k] for k in keys]).T.copy()}


def build(roots, path, f, n, receipts):
    """Each previously verified hash points to one block of simulated observations."""
    limits = {b: {r.Index: r for r in df.itertuples()} for b, df in [(F, f), (N, n)]}
    seen = set()
    streams, events = {}, {}
    for root in roots:
        check(root.is_dir(), "Missing source directory")
        for source in sorted(root.rglob("*L2-*.npz")):
            with np.load(source, allow_pickle=False) as z:
                rec = json.loads(str(z["receipt"]))
                a = z["raw"]
            b, key = rec["regime"], tuple(rec[c] for c in KEY)
            row = limits[b][key]
            check((b, key) not in seen and rec["layout"] == row.layout and
                  rec["fault_start"] == START, f"Duplicate or incorrect run {key}")
            seen.add((b, key))
            verify_matrix(a, row)
            if row.stream_sha256 not in streams:
                streams[row.stream_sha256] = a[:, :6].copy()
            masked = prefix(a)
            digest = sha(masked)
            check(digest == receipts.at[key, "f_prefix_sha256" if b == F else "n_prefix_sha256"],
                  f"Prefix mismatch at {key} {b}")
            if digest not in events:
                idx = np.flatnonzero((masked != -1).any(axis=1)).astype("<i4")
                events[digest] = np.column_stack((idx, masked[idx]))
    check(len(seen) == len(f) + len(n), "Incomplete source archive")
    with path.open("xb") as out:
        np.savez_compressed(out, **pack("streams", streams), **pack("events", events))


def unpack(z, name, width):
    ids, offset, data = (z[name+"_"+k] for k in ("key", "start", "data"))
    check(ids.dtype == np.dtype("S64") and ids.ndim == 1 and
          np.array_equal(ids, np.unique(ids)), f"Unsorted or duplicate {name} keys")
    check(offset.dtype == np.dtype("<i8") and offset.shape == (len(ids)+1,) and
          offset[0] == 0 and (np.diff(offset) >= 0).all(), f"Invalid {name} offsets")
    check(data.dtype == np.dtype("<i4") and data.shape == (width, offset[-1]),
          f"Wrong dimensions in {name}")
    return {key.decode("ascii"): data[:, a:b].T
            for key, a, b in zip(ids, offset[:-1], offset[1:])}


def restore(rows, size):
    idx = rows[:, 0]
    check(((idx >= 0) & (idx < size)).all() and (np.diff(idx) > 0).all(),
          "Invalid or repeated row index")
    check((rows[:, 1] >= 0).all(), "Row without a release")
    x = np.full((size, 6), -1, dtype="<i4")
    x[idx] = rows[:, 1:]
    t = x[:, :4]
    check(((t >= -1) & (t < START)).all() and (x[:, 4:] >= -1).all(),
          "Invalid event value or tick")
    check((np.diff(np.where(t < 0, START, t), axis=1) >= 0).all() and
          np.array_equal(x[:, 4:] >= 0, t[:, [1, 0]] >= 0), "Invalid event chronology")
    return x


def first_difference(x, y):
    """A robot is observed at assignment, a destination at release."""
    rows, fields = np.nonzero(x != y)
    if not rows.size:
        return -1
    clocks = np.array([0, 1, 2, 3, 1, 0])[fields]
    ticks = np.minimum(*[np.where(a[rows, clocks] < 0, START, a[rows, clocks]) for a in (x, y)])
    check((ticks < START).all(), "Difference without an observable event")
    return int(ticks.min())


def verify(path, f, receipts):
    with np.load(path, allow_pickle=False) as z:
        streams = unpack(z, "streams", 6)
        events = unpack(z, "events", 7)
    check(set(streams) == set(f.stream_sha256), "Incorrect external stream coverage")
    check(set(events) == set(receipts.f_prefix_sha256) | set(receipts.n_prefix_sha256),
          "Incorrect prefix coverage")
    for digest, a in streams.items():
        check(sha(a) == digest and np.array_equal(a[:, 0], np.arange(len(a))),
              "External stream or order identifiers do not match")
    restored, diff = {}, []
    for row in f[["orders", "stream_sha256", "fleet"]].join(receipts).itertuples():
        stream = streams[row.stream_sha256]
        check(len(stream) == row.orders, f"Wrong stream size at {row.Index}")
        pair = []
        for key in (row.f_prefix_sha256, row.n_prefix_sha256):
            if key not in restored:
                restored[key] = restore(events[key], row.orders)
                check(sha(restored[key]) == key, "Prefix does not match digest")
            x = restored[key]
            check(len(x) == len(stream) and (x[:, 4] < row.fleet).all() and
                  ((x[:, 0] < 0) | (x[:, 0] >= stream[:, 3])).all(),
                  f"Incorrect release or robot at {row.Index}")
            pair.append(x)
        tick = first_difference(*pair)
        check(tick == row.first_difference_tick, f"Disagreement at {row.Index}")
        diff.append(tick)
    print(f"Recovered {len(streams)} distinct input streams and {len(events)} distinct prefixes.")
    print(f"Reconstructed {len(diff)} pairs, {sum(t >= 0 for t in diff)} with differences before {START}.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build-from", type=Path, nargs="+", metavar="DIR")
    cli.add_argument("--output", type=Path, help="a new NPZ file for --build-from")
    args = cli.parse_args()
    if bool(args.build_from) != bool(args.output):
        cli.error("Use --build-from and --output together.")
    f, n = ledgers()
    receipts = pd.read_csv(RECEIPTS).set_index(KEY, verify_integrity=True).sort_index()
    verify_receipts(f, n, receipts)
    if args.build_from:
        build(args.build_from, args.output, f, n, receipts)
    verify(args.output or ARCHIVE, f, receipts)


if __name__ == "__main__":
    main()
