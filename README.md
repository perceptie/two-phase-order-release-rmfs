# Two-phase order release and reassignment under workstation slowdowns in robotic mobile fulfillment systems

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920)\* · The State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University, Hangzhou 310027, China (`wmwu@iipc.zju.edu.cn`)

[Online supplement](supplementary/Online_Supplement.pdf) · [Figures and sources](figures/STYLE_GUIDE.md) · [Proofs](theory/PROOFS_DOSSIER.md) · [Order records](data/events) · [Standalone analyses](replication/README.md) · [Experimental design](data/calibration/PROTOCOL.md) · [Code](src/rmfs_release) · [Citation](CITATION.cff)

A robot waiting to unload at one workstation is unavailable for pickups elsewhere. Each release in the simulated warehouse reserves a pickup slot until collection and a destination slot until unloading ends. A second decision determines whether the pod can go to another bank of workstations. The scripts group orders by their original destination and track where unloading actually occurs.

Release tag for this paper: `paper-20261227`.

## Where to start

| Question | Evidence from the six-zone simulation | Files |
|---|---|---|
| When can admissions resume? | In a PIBT run, a bank inherits 40 commitments when its limit falls to 12. It takes 29 deliveries for the next release. The conditional minimum for waiting is attained at every review on 39 of 40 Adaptive slowdown paths. | [Reopening](figures/pdf/fig04.pdf) · [Queue calculation](scripts/queue_floor.py) |
| Where does waiting move? | Under PIBT, adjusting the limit saves 38.1 ticks of robot time per order originally due at the slow bank. The same orders take 19.3 ticks longer from arrival to unloading completion. Under TG-PIBT, the warehouse saves 0.35 ticks per arrival while that group loses time on all 20 streams. | [Order phases](figures/pdf/fig05.pdf) · [Group contributions](figures/pdf/fig06.pdf) |
| What changes with one backup? | Both group means improve on every standard slowdown stream for both priority planners. Among orders originally due elsewhere, 32.18% under PIBT and 40.09% under TG-PIBT still finish later. | [Matched orders](scripts/order_phases.py) · [Normal and disrupted replays](scripts/paired_decisions.py) |
| When is that rule least expensive? | Among four Adaptive rules under PIBT at hotspot probability 0.65, the rule with one backup has no interval of strict preference at zero tardiness premium. At a fee of 400 ticks per switch it wins only for premiums between about 1.432 and 3.154 per tick beyond 600. | [Fee comparisons](figures/pdf/fig07.pdf) · [Price regions](figures/pdf/fig08.pdf) · [Calculation](scripts/penalty_regions.py) |

The experiment holds external arrivals fixed within a comparison. One order represents one pod retrieval through unloading. Delivery time includes waiting before release and all time after arrivals stop. Separate pod return trips, multi-pod consolidation and inventory depletion are outside the model. All reported observations come from simulation.

## Verify the distribution

Run from the repository root with Python assertions enabled. The following commands use only the standard library.

```sh
python3 -B scripts/verify_archive.py
python3 -B -m unittest discover -s tests -v
python3 -B scripts/summarize_training.py models/flowgate_resmp \
  --episodes data/diagnostics/training_episodes.csv.gz \
  --check data/diagnostics/training_by_regime.csv
```

The [archive check](scripts/verify_archive.py) verifies [checksums](SHA256SUMS), run identities, completion and native assertion fields, robot-tick totals, paired test classifications, 200 light-load event matches, the order subset and the separate CPU measurements against the run ledger. Native assertions cover 14,602,060,360 robot-ticks. The separate trace audit covers 667,982,040. The [design record](data/calibration/PROTOCOL.md) explains the prespecified families and the limits of the registration evidence.

## Recompute estimates without simulation

Use Python 3.12. The version of SciPy matters for ties in signed-rank tests. Numerical outputs are written under `outputs/`. Run this sequence from a fresh checkout.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.2.3 scipy==1.15.3
python -B scripts/recompute_inference.py
python -B scripts/audit_prefix.py
python -B scripts/early_events.py
python -B scripts/reproduce_decisions.py
python -B scripts/paper_tables.py
```

* [Benchmark comparisons](data/locked/stats_tables.csv) use 24,767 distinct runs and one difference per paired demand seed. The inference replay checks all 3,120 paired differences and 164 prespecified contrasts, including pointwise BCa intervals and Holm adjustments by family for both the exact sign-flip and signed-rank tests. Both adjusted tests favor the candidate in 146 cases and the comparator in four. Fourteen are inconclusive.
* [Sensitivity runs](data/sensitivity/per_run.csv.gz) add 16,620 trajectories covering fleet size, disruption severity, concentration and operating settings. The paired order calculations, waiting diagnostics, clearance decomposition, expected-cost example and price resampling are supplementary mechanism and decision analyses outside the six prespecified families.
* [Table generation](scripts/paper_tables.py) verifies all 360 balanced calibration runs and writes 11 LaTeX table bodies for Tables 2–5, S1 and S3–S8. Tables 1 and S2 describe the design and training settings. All monetary comparisons use unrounded quantities.
* [Standalone companion analyses](replication/README.md) (`replication/paired_tests.py`, `prices.py`, `analysis.py`, `admission.py`, `selection.py`, together with `replication/sides.npz`) verify the prespecified families, cross-side transfer charges, leave-one-out shift targets, admission-scan witnesses and pricing intervals directly against this repository root (e.g., `python -B replication/analysis.py .`).
* [Completion-only sensing](replication/sensing_lag.py) uses [160 separate trajectories](replication/sensing_lag.csv), outside the 41,387 base runs. From the repository root run `python -B replication/sensing_lag.py`. The [reference output](replication/sensing_lag.txt) reports the detection lag, spillover reductions, waiting bounds and delivery times.

| Files under `outputs/decisions/` | Interpretation |
|---|---|
| `reopening.csv`, `queue_floor.csv`, `waiting_components.csv` | Opening trace, conditional minimum and its decomposition, including the feasibility check when thresholds from another policy are imposed |
| `drain.csv`, `phase_means.csv`, `commitments.csv` | Time after the cutoff per arrival, time in each phase and robots committed to bank 0 |
| `matched_orders.csv`, `cohort_savings.csv`, `normal_vs_fault.csv` | Individual gains and losses, weighted group effects and normal-service offset |
| `arrival_window.csv`, `scan_order.csv` | Orders arriving in the slowdown window and the comparison between the usual and ranked scans on common streams |
| `menu.csv`, `policy_menu.csv` | Fifteen complete policies in the standard T3 slowdown, including the distinction between an average service target and a target in every shift |
| `price_examples.csv`, `price_intervals.csv` | Four Adaptive rules in the S3 concentration experiment, with fees up to 400 for interval widths |
| `cost_coefficients.csv`, `penalty_regions.csv`, `fixed_price.csv` | Unrestricted nonnegative fees, entry penalties, empty or bounded intervals and a fixed fee of 400 |
| `cost_coefficients_450.csv`, `penalty_regions_450.csv` | Same slowdown paths with a 450-tick service deadline in place of 600 |
| `paired_deadlines.csv`, `controller_example.csv` | Joint resampling at two service deadlines and a six-policy example that distinguishes the controller from the number of backups |
| `expanded_menu.csv`, `cpu_contrasts.csv` | Four versus six available rules and sensitivity of the 22 T3 mean contrasts to numerical inference |

## Training and matched service runs

Each ResMP fit sampled 4,320 episodes in 120 updates. In the steady scenario, all six rollouts in each group earned the same score. The other five scenarios supplied 3,600 episodes per fit for optimization. The [training check](scripts/summarize_training.py) uses the [43,200 episode records](data/diagnostics/training_episodes.csv.gz) to recompute scores, within-group dispersion, inclusion decisions and decision counts. It checks the selected update against each curve and its validation records. The [breakdown](data/diagnostics/training_by_regime.csv) separates the full training period from the updates leading to each selected checkpoint.

The [pre-slowdown archive](data/diagnostics/README_prefix.md) covers all 8,925 L2 pairs. The order stream is identical within each pair. Events before tick 200 differ in 425 of 6,000 fitted-policy pairs and in none of 2,925 pairs for the other policies. All remain in the estimates. Replacing each normal baseline in the S2 grid by the mean of its twelve repeats preserves all 120 signs.

For T3, the [additional CPU runs](data/diagnostics/cpu_t3.csv.gz) evaluate both branches independently with one thread and one stream at a time. The early event and control digests agree in 520 of 520 pairs. In the archived T3 results the early events differ for 33 of these pairs. Replacing the fitted outcomes with the CPU results preserves the signs of all 22 relevant mean differences. The largest absolute change is 4.68 ticks. This calculation leaves the 164 original tests unchanged.

## Simulator and order replay

The [event data dictionary](data/events/README.md) describes the 320 arrays, the 30,531 distinct requests they represent and their 488,496 rows. To reproduce the event histories on a CPU with a C++17 compiler and Make, use the numerical environment above.

```sh
make -C src/rmfs_release all replay
python -B scripts/replay_scene.py
cmp outputs/figures/scene.json figures/src/scene.json
python -B scripts/replay_limits.py
python -B scripts/check_event_replay.py
```

The default library uses the platform's C++ shuffle. The optional [replay implementation](src/rmfs_release/replay_shuffle.hpp) reproduces the parking permutation draws for the original evaluation, with floating-point contraction enabled in the replay build. Replay scripts select that library before importing the simulator. They check every event field against the archived arrays. The service replay additionally compares 58,056 pre-scan observations from the 40 disrupted Adaptive runs. Small floating-point or toolchain differences may change a trajectory. An exact mismatch fails these checks.

The source tree includes training and evaluation code, ten selected ResMP checkpoints, six FlowGate-v4 checkpoints and validation records. The public workflow starts from the archived evaluations. The original batch training driver also expects training state, protocol files and frozen inputs outside the release. The complete order histories cover the four selected T3 policies. Other L2 runs include the input stream and events strictly before tick 200.

## Models, proofs and artwork

Install the [remaining dependencies](requirements.txt) in the same Python 3.12 environment. The proof and model checks require the default simulator built above. The [figure guide](figures/STYLE_GUIDE.md) lists the font, LibreOffice, Poppler and optional Blender requirements.

```sh
python -m pip install -r requirements.txt
python -B scripts/check_models.py
python -B scripts/replay_actions.py
python -B scripts/cpu_sensitivity.py --saved
python -B theory/verify_proofs.py --native
python -B theory/verify_extensions.py
python -B scripts/build_all_figures.py
```

The [action replay](scripts/replay_actions.py) uses both [recorded action sequences](data/diagnostics/action_example.npz) on both branches of PIBT demand stream 80003 with ResMP fit 1731. It checks equality of the first ten policy inputs and the resulting event digests. The [CPU script](scripts/cpu_sensitivity.py) summarizes the distributed runs with `--saved`. Use `--smoke` for twelve fresh runs, or omit the flag for all 1,040, writing to `outputs/cpu/`. The distributed replay used Python 3.12.14, NumPy 1.26.4 and PyTorch 2.15.0 on macOS arm64. Results can depend on the hardware and numerical libraries.

The model check loads all 16 checkpoints on five layouts. The first proof checker covers 20 symbolic identities, 31 SMT obligations, 508,788 binary32 examples and six native witnesses. The second adds 11 SMT checks and 525,288 guard states at fixed loaded counts. See the [proof dossier](theory/PROOFS_DOSSIER.md) for domains and assumptions. The `figures/pdf/` folder distributes the 8 article and 7 supplementary publication plates (Blender Cycles renders for Fig. 1 and TikZ/PGFPlots vector plates for Figs. 2–8 and S1–S7). The legacy script `scripts/build_all_figures.py` remains available to build diagnostic Matplotlib/PowerPoint proofs under `outputs/figures/` without modifying `figures/pdf/`.

To typeset the supplement with the distributed figures and tables, use a TeX installation with `elsarticle`.

```sh
make -B -C supplementary
```

## Attribution

Cite the research manuscript and the software revision using [CITATION.cff](CITATION.cff). See the [MIT license](LICENSE) and [warehouse scene license](figures/LICENSE-warehouse.txt).
