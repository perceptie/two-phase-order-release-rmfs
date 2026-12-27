# Order release under workstation slowdowns

The companion links the simulation register, six families of paired comparisons and additional analyses of the archived orders. The evaluation plan specified a uniform reassignment fee from 0 to 400 ticks and the break-even fee between fixed destinations and one backup. Pricing lies outside the six test families. Comparisons across larger menus, differentiated transfer charges, tardiness premiums, slowdown probabilities and service targets are post hoc. Repricing a trip leaves its release, assignment, pickup and unloading events unchanged.

## Reproduce the calculations

Extract the archive into an empty directory. Use Python 3.12, NumPy 1.26.4, pandas 2.2.3 and SciPy 1.15.3, with assertions enabled. Run the following commands in that directory.

```sh
shasum -a 256 -c SHA256SUMS
python -B paired_tests.py > inference.txt
diff -u tests.txt inference.txt
python -B prices.py > fees.txt
diff -u prices.txt fees.txt
python -B analysis.py > results.txt
diff -u expected.txt results.txt
python -B admission.py > scans.txt
diff -u admission.txt scans.txt
python -B selection.py > choices.txt
diff -u selection.txt choices.txt
python -B sensing_lag.py > sensing.txt
diff -u sensing_lag.txt sensing.txt
```

The scripts read local files only. The reference outputs use Python 3.12.14. Formatting may vary across software versions. Each script also accepts the path to the larger replication archive as an optional argument. Keep `sides.npz` beside `analysis.py`. No training environment, motion simulator, network access or GPU is needed.

## Prespecified results

The run register and hypotheses are in `data/calibration`. The script `paired_tests.py` matches the 14 fields of each run key against the two ledgers, reconstructs the seed contrasts from the benchmark and compares the results with `data/locked/paired_differences.csv` and `data/locked/stats_tables.csv`. The last two files are verification targets. To count the benchmark runs entering the comparisons, retain the original row index when a run belongs to multiple suites. For both sides of each contrast include all relevant seeds, fits and pooled scenarios. Include the matched normal run for each delay increment. Taking the union gives 17,885 of the 24,767 benchmark runs. Other runs support additional comparisons and diagnostics. Family F2 supplies the tests in Section 6.1. Table S4 gives the family totals and Table 4 the reversals. The register documents the design. These files alone cannot independently establish the timing of registration.

The bank 0 comparisons in Section 6.4 have IDs `F3_PIBT_l2b0_e2ad_ad` and `F3_TG_l2b0_e2ad_ad`. For each policy, subtract the bank 0 mean under normal service from its slowdown mean on the same stream. Then subtract Adaptive from Two. Negative differences favor Two. Both two-sided tests have a Holm-adjusted p-value of approximately 0.000126 for each contrast. Sampling units are streams. Fitted policies share streams with other policies. Tests condition on the fitted models and adjust within each family separately for each test.

The columns with suffixes `_sd`, `_minimum` and `_maximum` in `stats_tables.csv` describe the spread across fits of the mean within each fit over streams. A policy with one fit or no learned weights has one such mean. For variation across streams, use `paired_differences.csv`. The 164 questions share streams. Two pairs of questions have identical vectors of paired differences. We retain the full families for adjustment.

## Post hoc results

The script `prices.py` reconstructs the lowest-cost segments in Table S6, fee widths in Table S7 and entry penalties in Table S8, including the shorter-deadline calculation. It also checks the four- and six-policy choices under uncertainty and at a fixed quote. The segment boundaries are rounded for display. Directly evaluate the costs for a tie. Empty sets enter the empirical distribution of entry penalties at positive infinity. At the fixed quote in Section 7.4, `analysis.py` selects the least expensive of the four rules on nine shifts and evaluates that choice on the omitted shift. This is a sensitivity calculation using overlapping subsets.

The script `admission.py` reconstructs the admission scans in 160 runs with fixed destinations. In two offline constructions, it gives the orders scheduled for release priority at **each scan**, then checks that every other pending order fails at least one test. On stream 80009, bank 0 saves one order-tick. Restoring ordinary priority at tick 1072 would let order 1145 displace 1167, which needs a robot that tick. On stream 80006, bank 1 saves 14 order-ticks. Restoring ordinary priority at tick 1016 would let 1111 displace 1114. The recorded dispatches are held fixed. Each saving before release is offset by more time awaiting dispatch. Delivery times are unchanged. Running the matching algorithm again could change the assignments.

The script `selection.py` reconstructs the post-arrival saving in Section 6.1 from six demand windows. For the standard slowdown it compares all 15 policies, first averaging fits within each shift. The group target concerns orders originally due at bank 0. One requirement applies to the mean of the shift means, the other to their maximum. The script checks the full sample and each set of 19 retained shifts. For the joint sensitivity check, feasibility at 76 ticks implies feasibility up to 86. A rival excluded at 86 can never enter. Against each remaining rival a positive cost advantage at fees of 60 and 150 holds throughout because costs are affine. The ranges are descriptive choices based on these data. The script also compares individual and mean costs in the concentration study and reports physical checks by planner from recorded audit ledgers.

The script `sensing_lag.py` verifies the supplementary 160-trajectory completion-only sensing control (Section S8, Table S9) recorded in `sensing_lag.csv` (80 disrupted and 80 matched normal runs on the 20 six-zone T3 streams for Adaptive and Two under PIBT and TG-PIBT, outside the 41,387 base runs). It checks that all 80 normal-service runs match the locked archive `raw_sha256` digests bit-for-bit, and recomputes the detection lag, spillover retention, single-shift extremes, conditional-floor tightness, and bank 0 additional-delay contrasts.

### Results from `analysis.py`

| Part of the article | Function | Unit of comparison |
|---|---|---|
| 6.1 and S3.2 | compare_settings | Each of 15 matched streams, with common ranking in T2 |
| 6.2 and 7.5 | compare_settings | Each of 20 T3 shifts, including separate policy fits for the service target |
| 6.3 and S4.3 | history_checks | Order-ticks over the exposure window for Proposition 1 and through clearance for Theorem 3 |
| 6.4 and S4.2 | local_service, cohorts | Full shifts, arrivals during movement steps 200–699, primary bank, individual banks and subsets defined by the network |
| 7.2 and S6.1 | cross_side | Mean fraction for which the primary and receiving banks are on opposite sides, weighting the ten shifts equally |
| 7.3, 7.4 and S6 | resampling | Ten-stream repricing, leave-one-out averages, paired draws and comparisons by fit |
| S2.2 and S7 | precision, load_inputs | Pressure at a branch boundary, recorded timing components and simulated robot-ticks |

A tick is one simulation step. Delivery ends at unloading. Columns in the order matrices are zero based. Column 2 is the originally assigned unloading cell, 3 is arrival, 6 through 9 record release, assignment, pickup completion and unloading completion, and 11 is the receiving cell selected at release. Cell indices refer to traversable cells in the geometry file, skipping racks. Banks 0–2 lie on one side and 3–5 on the other.

The arrays in `sides.npz` supply column 11 for 140 slowdown runs at concentration 0.65 under PIBT. They cover ten common streams, four Adaptive rules and five fits each of ResMP and ResMP2. Each key consists of s followed by the stream seed, the index in the ordered list Fixed, Two, Three, All, ResMP, ResMP2 (starting at zero), and the fit seed, separated by underscores. A fit seed of zero denotes a rule without a fitted policy. The script validates these columns, the original inputs and the resulting transfer counts against the run ledger.

The handling charge applies when an order is directed away from its designated side, as when it must later be sorted back to that side. A sensitivity check charges instead for pickup and unloading on different sides of the midline between grid rows 16 and 17 (rows numbered from zero). Neither definition counts traversals of an aisle.

The 24,767 benchmark and 16,620 sensitivity rows are runs. The 320 full histories cover four policies under two service conditions and two priority planners. Additional early histories cover events strictly before tick 200. The separate CPU ledger covers 520 pairs with fitted policies, of which the script uses the relevant records to check the shift target. This companion contains selected outcomes, the registered comparisons and the order-level inputs for the analyses above. Simulation, training, figure production and the full hardware audit are outside its scope.
