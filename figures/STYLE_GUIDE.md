# Reading and rebuilding the figures

[Article and supplement PDFs](pdf) are numbered separately. All panels use a nominal width of 160 mm. The two PowerPoint files contain a single editable slide each. Both use native shapes, connectors and text. The Blender file contains the two warehouse scenes.

| Figure | What to read | Source |
|---|---|---|
| [1](pdf/fig01.pdf) | The same 160 robots on the same arrival stream at tick 700. White stripes on orange loads identify pods for bank 0. The third panel counts loaded robots bound for that bank. | [Layout](src/map_6z_geom.json), [placements](src/scene.json), [scene](src/warehouse.blend), [recorded time series](../data/diagnostics/l2_tick_timeseries.csv) |
| [2](pdf/fig02.pdf) | Five events on a common time axis, with separate intervals for the zone slot, bank reservation and robot. Interval widths are illustrative. | [Editable PowerPoint](src/fig02.pptx) |
| [3](pdf/fig03.pdf) | Optional graph decisions at 20-tick intervals and a release scan every tick. Incoming messages use the six-zone example. | [Editable PowerPoint](src/fig03.pptx), [policy](../src/rmfs_release/policy.py) |
| [4](pdf/fig04.pdf) | Committed and loaded work just before the scan, admissions and the observed pause across paired streams. | [Reopening trace](../scripts/reopening.py), [queue bounds](../scripts/queue_floor.py) |
| [5](pdf/fig05.pdf) | Candidate minus comparator. Negative effects favor the additional limit. Each column has its own scale. | [Fourteen F2 contrasts](../data/locked/stats_tables.csv) |
| [6](pdf/fig06.pdf) | Stream-weighted durations and order-weighted paired outcomes, grouped by primary bank. | [Paired order records](../data/events), [calculation](../scripts/order_phases.py) |
| [7](pdf/fig07.pdf) | Each coordinate is the stream's group share times the saving within that group. The dashed diagonal is zero total saving. | [Cohort accounting](../scripts/paired_decisions.py) |
| [8](pdf/fig08.pdf) | Four fixed operating rules with no tardiness premium. Heavy segments show the lower envelope. | [S3 run data](../data/sensitivity/per_run.csv.gz), [costs](scripts/pricing.py) |
| [9](pdf/fig09.pdf) | Minimum cost regions with per-order tardiness measured beyond 600 ticks. Polygon boundaries are linear cost equalities. | [Price regions](../scripts/penalty_regions.py) |
| [S1](pdf/figS1.pdf) | Backlog by phase in six windows. Diamond scales below each panel measure time after arrivals stop, per arrival. | [Window counts](../data/locked/phase_windows_per_run.csv), [integrals](../scripts/operating_checks.py) |
| [S2](pdf/figS2.pdf) | ResMP minus ZoneCap in 25 comparisons. The rolling-horizon short case is R5 only. | [Locked contrasts](../data/locked/stats_tables.csv) |
| [S3](pdf/figS3.pdf) | Fleet size under a common demand schedule, with active-window throughput and complete-cohort time. | [Fleet sweep](../data/sensitivity/s1_fleet_mfd.csv) |
| [S4](pdf/figS4.pdf) | Signed delay increments relative to each rule's normal replay. Cell labels use the original units. Color follows a cube-root scale. | [Disruption sweep](../data/sensitivity/s2_disruption_surface.csv) |
| [S5](pdf/figS5.pdf) | Wave interval and bank limit multiplier, each holding other parameters fixed. | [Cadence](../data/sensitivity/s4a_wave_vs_waveless.csv) and [bank multiplier](../data/sensitivity/s4b_12z_scaling.csv) |
| [S6](pdf/figS6.pdf) | Forward-pass median and 95th percentile in ms per update. Planning is a mean per tick. | [Inference](../data/locked/latency.csv) and [planning](../data/locked/planning_times.csv) |

## Plotting and export

From the repository root, run `python -B scripts/build_all_figures.py`. The driver first refreshes the post hoc calculations, produces 13 figures with Matplotlib and exports Figures 2 and 3 using LibreOffice with a temporary user profile. Poppler renders color and grayscale proofs at 300 dpi. The output directory is `outputs/figures/`. An optional `RMFS_FIG_OUT` points to a different build directory. Keep it separate from the distributed PDFs and sources.

The [shared plotting theme](scripts/theme.py) uses dark ink #203849, blue #296797, orange #C24C22, teal #057E78 and violet #735D99. Marker shapes distinguish planners, line styles distinguish price schedules and hatching distinguishes slower deliveries and price intervals. The heatmap uses black or white numerals according to fill contrast. The build records its contrast measurements.

The original labels use Arial. Matplotlib falls back to Liberation Sans or DejaVu Sans when needed. Install Arial locally or set `RMFS_FONT_DIR` to a directory of licensed TTFs for matching export. Font files are not distributed. Text size is generally 8–10 pt at design width, with smaller cell numerals. Font availability and LibreOffice versions can affect layout.

## Scene reconstruction

The plotting code uses the included [ZoneCap](src/zone.png) and [Adaptive](src/adaptive.png) renders. Their camera, equipment and materials are illustrative. The layout and robot positions are derived from simulation. Rebuilding the PDFs therefore requires no Blender installation. Optional commands recreate the recorded positions and scenes.

```sh
make -C src/rmfs_release replay
python -B scripts/replay_scene.py
cmp outputs/figures/scene.json figures/src/scene.json
blender --background --factory-startup --python figures/src/warehouse.py
```

The [scene script](src/warehouse.py) reads the archived placements and geometry. It saves a two-scene project and RGBA renders in the build directory. The original renders use Blender 5.2.2, Cycles and a 1,560-pixel square frame per policy. The replay command uses the default output directory. The figure builder always reads the archived sources so that a test render cannot silently change the published view.
