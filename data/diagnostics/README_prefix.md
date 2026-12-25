# Did paired L2 runs agree before the slowdown?

Run from the repository root with Python 3.12, NumPy 1.26.4 and pandas 2.2.3.

```sh
python -B scripts/audit_prefix.py
python -B scripts/audit_prefix.py --show-cells
python -B scripts/early_events.py
```

## Public checks

The script pairs the slowdown (F, `L2-StationDegradation`) and normal (N, `L2-HealthyCounterfactual`) runs in the [locked](../locked/per_run.csv.gz) and [sensitivity](../sensitivity/per_run.csv.gz) ledgers. It checks one-to-one coverage, common settings, order counts and matching external stream hashes for all 8,925 pairs. It also checks the two prefix digests against the recorded equality decision and validates a SHA-256 checksum over the sorted receipts joined to the run identities and ledger hashes. This detects a changed receipt or a broken link to the archived matrices.

The [early-event check](../../scripts/early_events.py) reconstructs **all 8,925 pairs** from [early_events.npz](early_events.npz). It verifies the external orders against both run ledgers, restores each event matrix, checks its chronology and digest, and calculates the first difference directly from the two histories. The [complete order matrices](../events/README.md) additionally allow the masking step itself to be repeated on 160 T3 pairs under ZoneCap, Static, Adaptive and Two. For the remaining runs, full histories after the cutoff stay in the source archive.

## Reading the compressed events

Load with `np.load("data/diagnostics/early_events.npz", allow_pickle=False)`. The file stores 135 distinct simulated arrival streams and 3,671 distinct early event histories. Equal blocks share storage, including identical prefixes in the two branches. Use the original run identities when aggregating observations.

For each of `streams` and `events`, the suffix `_key` gives sorted ASCII SHA-256 values, `_start` gives the cumulative row offsets and `_data` stores the transposed rows. For key position `i`, read `data[:, start[i]:start[i+1]].T`. The stream block is the six external columns in the [data dictionary](../events/README.md) and is keyed by the run ledger's `stream_sha256`. Each event block uses the prefix digest from the receipt. The first column is the zero-based order row. The six others are the fields below. Initialize the full matrix of shape `(orders, 6)` with −1, then fill the indexed rows. All restored values are little-endian signed 32-bit integers. The service change starts at 200, so the last eligible tick is 199.

## Receipt definition

Each row of [l2_prefix.csv.gz](l2_prefix.csv.gz) represents one pair. Its first eight fields are the joint key across both ledgers after selecting L2 and separating F from N. They are `planner`, `seed`, `method`, `model_seed`, `fleet_n`, `fault_dwell`, `fault_end` and `p_hot`. Each field is needed for uniqueness in this archive. The ledgers supply layout and suite membership. T3 includes runs shared with T2, counted once.

For each pair the source check requires identical order rows in columns 0–5 of the [order matrix](../events/README.md), including identifiers, arrival ticks and original demand attributes. Each branch then yields a six-column prefix in that same row order.

| Prefix field | Source column, zero-based | Retain when |
|---|---:|---|
| Release tick | 6 | 0 ≤ release < 200 |
| Assignment tick | 7 | 0 ≤ assignment < 200 |
| Pickup tick | 8 | 0 ≤ pickup < 200 |
| Delivery tick | 9 | 0 ≤ delivery < 200 |
| Assigned robot | 10 | 0 ≤ assignment < 200 |
| Committed destination | 11 | 0 ≤ release < 200 |

Replace each hidden entry with −1. An event at tick 200 is excluded. The fields `f_prefix_sha256` and `n_prefix_sha256` hash the respective matrices as C-order little-endian signed 32-bit integers, without a header. The field `first_difference_tick` is −1 for equal prefixes. Otherwise it gives the earliest observable difference over all orders and fields. For unequal event times use the earlier visible time, including when only one branch has the event. Robot differences become observable at assignment and destination differences at release.

| Different pairs / all pairs | Non-learning | ResMP | ResMP2 | v4 |
|---|---:|---:|---:|---:|
| Locked | 0/1,385 | 121/750 | 0/600 | 7/450 |
| Sensitivity | 0/1,540 | 263/2,100 | 34/2,100 | Unobserved |
| T3 subset of locked | 0/480 | 33/200 | 0/200 | 0/120 |

ResMP, ResMP2 and v4 correspond to `FlowGate-ResMP`, `Elastic2-ResMP` and `FlowGate-v4`. The 33 T3 ResMP differences comprise 4/100 for PIBT and 29/100 for TG-PIBT. These counts describe realized event histories. They do not identify the source of divergence or test equality of controller actions or robot paths.

## S2 baseline sensitivity from the public run ledger

For each planner, policy, model seed and demand seed, S2 repeats normal service across the twelve combinations of slowdown severity and duration. Of the 200 fitted-policy groups, 113 have two distinct normal `event_sha256` values. This digest covers the full run's event times and robot identifiers. It differs in scope from a prefix digest.

For each setting compute `healthy_o2d` (mean arrival-to-delivery time for orders originally assigned to other banks) in F minus its paired N value. Repeat with the same F and the mean of the twelve N values for that group. Average fits within each demand seed, then average the ten seeds equally. Both calculations include every paired run. Use `--show-cells` to print all 120 comparisons, with change measured as the second estimate minus the first.

All signs agree and 16 cells are negative under each baseline. The largest absolute shift is 0.935070 ticks for PIBT with ResMP at sixfold service time for 250 ticks. This post hoc calculation assesses the sensitivity of the S2 surface and leaves the prespecified tests unchanged.

## Reconstruction with the source episodes

With the complete source archive, set the two variables below to the corresponding episode directories. Alternatively pass one parent directory containing both sets of episodes.

```sh
python -B scripts/audit_prefix.py --raw-root "$LOCKED_EPISODES" "$SENSITIVITY_EPISODES"
python -B scripts/early_events.py --build-from "$LOCKED_EPISODES" "$SENSITIVITY_EPISODES" --output rebuilt.npz
```

The script recursively pairs the original NPZ files by replacing the F regime label with N in the filename. It checks the embedded JSON `receipt`, the four ledger hashes for each `raw` matrix, and the input rows before recomputing both prefixes. It compares every field with the released receipts when present. To export a separate gzip file, add `--write-rebuilt rebuilt.csv.gz`. The target must be new. The source episodes remain read-only. No simulator or model execution is involved.
