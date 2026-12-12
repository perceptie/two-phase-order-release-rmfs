# Figure sources and rendering

The seven article figures and five supplement figures use a common width of approximately 160 mm. They are numbered separately. The released PDFs in [pdf](pdf) are the typeset versions.

| Figure | Reading the display | Primary source |
|---|---|---|
| 1 | Six-zone layout and the time course of one slowdown. The positions of vehicles illustrate the setting. | [Blender scene](src/warehouse.blend), [geometry](src/map_6z_geom.json) and [paired traces](../data/diagnostics) |
| 2 | Order states and reservation durations share an event axis. Widths are schematic. | [Editable PowerPoint](src/fig02.pptx) |
| 3 | Matched changes in T2, with pointwise BCa intervals. | [Locked tests](../data/locked/stats_tables.csv) |
| 4 | Delivery time in the slowdown minus the corresponding normal replay by original destination. | [Suite means](../data/locked/suite_tables.csv) |
| 5 | Absolute backlog by phase in successive windows. Compare heights within planner. | [Phase counts](../data/locked/phase_windows_per_run.csv) |
| 6 | Cross-layout effects in ticks, with separate scales for each outcome. N/A means no registered comparison. | [Locked tests](../data/locked/stats_tables.csv) |
| 7 | Affine costs and exact changes of minimizing rule. Intersections above the minimum do not split the colored intervals. | [Concentration sweep](../data/sensitivity/s3_flexibility_concentration.csv) |
| S1 | Order review every tick and optional policy updates every 20 ticks. | [Editable PowerPoint](src/figS1.pptx) |
| S2 | Fleet size under fixed release settings. | [Fleet sweep](../data/sensitivity/s1_fleet_mfd.csv) |
| S3 | Signed delay increments with a common scale. Cells below zero use a warm fill. | [Service sweep](../data/sensitivity/s2_disruption_surface.csv) |
| S4 | Tested wave intervals and bank multipliers. Circles mark observed minima. | [Intervals](../data/sensitivity/s4a_wave_vs_waveless.csv) and [multipliers](../data/sensitivity/s4b_12z_scaling.csv) |
| S5 | Median and 95th percentile forward times, plus a separate mean planning time per tick. | [Inference](../data/locked/latency.csv) and [planning](../data/locked/planning_times.csv) |

## Regeneration

From the repository root run `python -B scripts/build_all_figures.py`. The [plotting code](scripts/plots.py) generates ten data figures. The driver exports the two native PowerPoint drawings using `soffice` with an isolated user profile. Poppler's `pdftoppm` renders the proofs. The default output is `outputs/figures/`. Set `RMFS_FIG_OUT` to change it.

* The statistical figures use Times New Roman at 8.5–10 pt with smaller numbers inside the heatmap. The code falls back to DejaVu Serif when Times New Roman is unavailable. Install Times New Roman locally for a matching PowerPoint export. Fonts are not redistributed.
* Ink is #182F41. Blue #245481, teal #00776D, rust #B44722, violet #734487 and grey #627180 distinguish series. Dashes, marker shapes, direct labels and lightness provide additional cues. The heatmap selects black or white numerals using the fill luminance.
* [PowerPoint sources](src) contain editable text and shapes. The JSON files record the CVPR-Figure layouts. They are optional design sources. After a fresh layout export of S1, apply `python figures/src/fit_titles.py path/to/figS1.pptx` to set the title boxes inside the slide. The released deck already contains this adjustment.
* To recreate the scene with Blender, run `blender --background --python figures/src/warehouse.py`. The script builds the warehouse from the released map and saves the scene and rendered image under the output directory. The plotting code reads the archived [render](src/warehouse.png) so ordinary figure builds do not need Blender.

Inspect every PDF in color and grayscale at print size before replacing an archived file. A different renderer can change glyph metrics and antialiasing.
