# Order histories for the service analysis

The two NPZ files contain the same 20 external demand streams, 80000–80019, on the six-zone layout. Each stream appears under four release rules and two service histories for each of the two priority planners. There are 30,531 distinct requests, 320 run matrices and 488,496 order rows. Each stream has its own order identifiers starting at zero. Use the stream and identifier together for matched comparisons.

The file name gives the planner. Each member key is `{seed}_{regime}_{method}`. Load with `numpy.load(path, allow_pickle=False)`. The regimes are `L2-HealthyCounterfactual` and `L2-StationDegradation`. Methods use the exact [run ledger](../locked/per_run.csv.gz) labels.

| Article | Ledger | Short output name |
|---|---|---|
| ZoneCap | `ZoneCap` | Zone |
| Static | `PhaseCap` | Static |
| Adaptive | `AdaptiveDwell-PhaseCap` | Adaptive |
| Two | `Elastic2-AdaptiveDwell` | Pair |

Each row has 12 little-endian signed 32-bit integers in C order.

| Column, zero-based | Meaning |
|---|---|
| 0 | Order identifier |
| 1, 2 | Pickup cell and primary unloading cell |
| 3 | External arrival tick |
| 4, 5 | Robot requirement and pickup zone |
| 6, 7 | Release and assignment ticks |
| 8, 9 | Pickup and unloading completion ticks |
| 10, 11 | Robot identifier and committed unloading cell |

The original order group follows column 2 even when column 11 changes. The receiving workload follows column 11. The [layout](../../figures/src/map_6z_geom.json) counts walkable cells in map order. [order_phases.py](../../scripts/order_phases.py) reconstructs the cell-to-bank mapping. For a matrix `a`, the run ledger's four SHA-256 inputs are the C-order bytes of `a`, `a[:, :6]`, `a[:, 6:11]` and `a[:, 11]`. The standard-library [archive check](../../scripts/verify_archive.py) reads the NPY payloads directly. The numerical replay independently checks these fields using NumPy.

[signals.csv.gz](signals.csv.gz) contains the observed unloading duration estimate at bank 0 before each review in the 40 disrupted Adaptive runs. Fields are `planner`, `seed`, `tick` and `dwell_seen`. For each path the first tick is zero and the last precedes the final delivery. The archived simulator may finish a block of ticks after this point with no work remaining. The 58,056 observations include ticks when a scan has no candidates. They are obtained by [native replay](../../scripts/replay_limits.py), which checks the resulting event matrices before comparing the signal. The [queue calculation](../../scripts/queue_floor.py) reconstructs the bank limit with binary32 service arithmetic, then checks strict admission in exact integer units of 1/20.

The separate [early-event archive](../diagnostics/README_prefix.md) covers the two hundred ticks preceding the service change in every L2 pair. The complete matrices here are a post hoc subset of T3. It adds no trials to the statistical families. The files contain simulated orders and robots only.
