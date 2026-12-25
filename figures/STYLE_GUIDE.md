# Reading and rebuilding the figures

[Article and supplement PDFs](pdf) are numbered separately: eight main figures (`fig01.pdf`–`fig08.pdf`) and seven supplementary figures (`figS1.pdf`–`figS7.pdf`). The distributed publication plates were produced with Blender Cycles (warehouse geometry and simulated robot placements in Fig. 1) and TikZ/PGFPlots (annotations and all data/architecture plots in Figs. 1–8 and S1–S7). See [LICENSE-warehouse.txt](LICENSE-warehouse.txt) for the warehouse scene license.

| Figure | What to read | Data & analysis source |
|---|---|---|
| [1](pdf/fig01.pdf) | Bank 0 slowdown on 6Z (PIBT, seed 80000) at tick 700, backlog until clearance, and matched-ID comparison of the 57 ZoneCap loads. | [Layout](src/map_6z_geom.json), [placements](src/scene.json), [scene](src/warehouse.blend), [recorded time series](../data/diagnostics/l2_tick_timeseries.csv) |
| [2](pdf/fig02.pdf) | Order time and robot use: two-phase reservations on a common clock and matched timeline for order 569. | [Editable PowerPoint reference](src/fig02.pptx), [order records](../data/events) |
| [3](pdf/fig03.pdf) | Release and dispatch on 6Z: 20-tick graph updates, per-tick admission scan, and order 240 reopening example. | [Editable PowerPoint reference](src/fig03.pptx), [policy](../src/rmfs_release/policy.py) |
| [4](pdf/fig04.pdf) | Reopening at bank 0 under Adaptive: committed/loaded trace and cumulative reopening delay across 20 streams per planner. | [Reopening trace](../scripts/reopening.py), [queue bounds](../scripts/queue_floor.py) |
| [5](pdf/fig05.pdf) | Mean phase durations and conditional matched-order savings across 20 T3 slowdown streams, grouped by primary bank. | [Paired order records](../data/events), [calculation](../scripts/order_phases.py) |
| [6](pdf/fig06.pdf) | Per-order savings decomposed by original bank group across 20 T3 slowdown streams. | [Cohort accounting](../scripts/paired_decisions.py) |
| [7](pdf/fig07.pdf) | Fee comparisons during the 6Z slowdown ($\gamma=0$, S3) across four Adaptive rules and strict preference intervals. | [S3 run data](../data/sensitivity/per_run.csv.gz), [costs](scripts/pricing.py) |
| [8](pdf/fig08.pdf) | Minimum-cost regions with tardiness premium beyond 600 ticks ($p_{\mathrm{hot}}=0.65$), fixed-fee slice ($\rho=400$), and per-stream wins at $\gamma=2$. | [Price regions](../scripts/penalty_regions.py), [standalone check](../replication/prices.py) |
| [S1](pdf/figS1.pdf) | Individual release-limit contrasts under common ranking (14 F2 comparisons, 15 paired streams each). | [Fourteen F2 contrasts](../data/locked/stats_tables.csv) |
| [S2](pdf/figS2.pdf) | Continuous waves on 6Z: unfinished orders by phase in six 300-tick windows and backlog area after arrivals stop. | [Window counts](../data/locked/phase_windows_per_run.csv), [integrals](../scripts/operating_checks.py) |
| [S3](pdf/figS3.pdf) | ResMP minus ZoneCap across layouts and planners (25 comparisons with 95% BCa intervals). | [Locked contrasts](../data/locked/stats_tables.csv) |
| [S4](pdf/figS4.pdf) | Fleet size sweep in waves (S1): active-window departures and complete-cohort delivery time. | [Fleet sweep](../data/sensitivity/s1_fleet_mfd.csv) |
| [S5](pdf/figS5.pdf) | Slowdown severity and duration surface (S2) for orders originally due outside bank 0, plus absolute delivery times. | [Disruption sweep](../data/sensitivity/s2_disruption_surface.csv) |
| [S6](pdf/figS6.pdf) | Review frequency (S4a) and 12Z bank-limit multiplier (S4b) sensitivity. | [Cadence](../data/sensitivity/s4a_wave_vs_waveless.csv) and [bank multiplier](../data/sensitivity/s4b_12z_scaling.csv) |
| [S7](pdf/figS7.pdf) | ResMP forward-pass timing on CPU/GPU and outer planner calls per tick across suites T3–T5. | [Inference](../data/locked/latency.csv) and [planning](../data/locked/planning_times.csv) |

## Programmatic diagnostic builder and scene reconstruction

The repository retains the earlier diagnostic plotting pipeline (`figures/scripts/*.py`, `src/fig02.pptx`, `src/fig03.pptx`, and `scripts/build_all_figures.py`), which reproduces programmatic data plots and color/grayscale proofs into `outputs/figures/` using the earlier 9-article / 6-supplement numbering (where former Fig. 5 became Fig. S1, shifting subsequent article figures by one). Running `python -B scripts/build_all_figures.py` never modifies the distributed publication plates in `figures/pdf/`.

To verify the simulated robot placements underlying Fig. 1 against the native replay engine:

```sh
make -C src/rmfs_release replay
python -B scripts/replay_scene.py
cmp outputs/figures/scene.json figures/src/scene.json
```

The optional scene script `figures/src/warehouse.py` reads the archived placements and geometry (`src/map_6z_geom.json`, `src/scene.json`) and saves a two-scene Blender project and RGBA renders in `outputs/figures/` when executed with Blender.
