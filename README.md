# Who waits when a workstation slows down? Order release and reassignment in robotic mobile fulfillment systems

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · Zhejiang University

[Online supplement](supplementary/Online_Supplement.pdf) · [Figures](figures/pdf) · [Proofs](theory/PROOFS_DOSSIER.md) · [Run data](data) · [Code](src/rmfs_release) · [Citation](CITATION.cff)

A robot waiting at a slow workstation cannot serve a customer at another station. The simulation keeps the external arrival time and original destination of every order, even when the controller sends its pod elsewhere. A storage reservation ends at pickup. The workstation reservation lasts until unloading finishes.

## Three comparisons to reproduce

| Question | Result in the six-zone simulation | Follow the evidence |
|---|---|---|
| Who gains from tightening the workstation limit during a slowdown? | With TG-PIBT, AdaptiveDwell saves only 0.35 ticks per order relative to PhaseCap. The original customers of the slow bank wait longer on each of the 20 streams. | [Original groups](figures/pdf/fig04.pdf) and [cohort calculations](scripts/paired_decisions.py) |
| Does a backup protect both groups from the disruption? | Both groups finish faster with a backup in each of the 20 standard fault replays under both planners. With TG-PIBT at a higher hotspot probability of 0.65 the corresponding count is nine of ten. For the other banks under TG-PIBT, the saving is larger in normal service. Their extra delay due to the fault increases by 10.80 ticks. | [Paired replays](data/locked/per_run.csv.gz) and [one incident](figures/pdf/fig01.pdf) |
| When does one backup cost least? | For PIBT with hotspot probability 0.40, a charge of 180 ticks per reassignment favors fixed destinations in normal service and two choices during the fault. At 0.85 the fault case switches directly from all banks to fixed at 369.18. These comparisons use fixed routing rules with zero tardiness penalty. | [Policy prices](figures/pdf/fig07.pdf) and [sensitivity data](data/sensitivity/per_run.csv.gz) |

Times include the wait for release, travel and unloading. A customer order is one pod delivery. The model does not include multi-pod consolidation or the return of a rack. The study uses simulation and reports no field trial.

## Check the archive

Run from the repository root. Use Python with assertions enabled. These commands need only the standard library.

```sh
python3 -B scripts/verify_archive.py
python3 -B -m unittest discover -s tests -v
```

The verifier checks the files listed in [SHA256SUMS](SHA256SUMS), delivery and native assertion fields in each run, total robot-ticks, the [registered run identities](data/calibration/PROTOCOL.md), the reported Holm classifications and 200 paired event hashes in the steady six-zone test. It does not replay individual robot movements. The separate trajectory audit covers 667,982,040 of 14,602,060,360 evaluation robot-ticks.

## Recompute the results

For the numerical replay, use Python 3.12 with the versions below. Run the commands in a fresh environment. Other SciPy versions can handle ties differently.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.2.3 scipy==1.15.3
python -B scripts/recompute_inference.py
python -B scripts/paired_decisions.py
python -B scripts/paper_tables.py
```

* [Locked comparisons](data/locked/stats_tables.csv) use 24,767 distinct runs, averaging checkpoints within a demand seed. The replay checks 3,120 differences and 164 contrasts, including bootstrap bounds, sign-flip and Wilcoxon probabilities, and Holm adjustment within the [six families](data/calibration/statistical_families.json). Both adjusted tests must agree. There are 146 favorable comparisons, four reversals and 14 inconclusive results.
* The 16,620 sensitivity runs vary fleet size, service interruptions, demand concentration and release parameters. The cohort decomposition, matched replays, two-scenario cost example, penalty example and price-interval resampling are additional descriptive analyses. The latter resamples ten matched streams 10,000 times within each setting. Results go to `outputs/decisions/`.
* Table bodies go to `outputs/tables/`. The script checks the 360 balanced calibration runs against [calibration.json](data/calibration/calibration.json). It generates Tables 2 and 4 and Tables S1, S2, S4 and S5. Table S3 summarizes the locked inference. The supplement reports rounded numbers. Calculations use unrounded values.
* [Diagnostics](data/diagnostics) include arrival bins and a tick history for seed 80000. These traces illustrate timing. The estimates across streams come from run records.

## Inspect the models and proofs

For the optional checks, install [the dependencies](requirements.txt) in a separate environment. The model and native witness checks need a C++17 compiler and Make.

```sh
python3 -m venv .venv-full
. .venv-full/bin/activate
python -m pip install -r requirements.txt
make -C src/rmfs_release
python -B scripts/check_models.py
python -B theory/verify_proofs.py --native
```

The CPU check loads ten ResMP and six FlowGate-v4 checkpoints and evaluates zero inputs on five layouts each. The [proof verifier](theory/verify_proofs.py) exercises 20 symbolic checks, 31 SMT checks, 508,782 floating-point boundary and predecessor cases, six dwell rounding examples and six native witnesses.

The public workflow starts with archived run records. It includes the simulator, training and evaluation source, selected weights and summary traces. The original batch driver expects additional training state, protocol files and frozen inputs. Full per-order event archives and the distributed training environment are outside this release. The commands above neither retrain the policies nor launch the batch driver.

## Rebuild the figures and supplement

See the [figure guide](figures/STYLE_GUIDE.md) for source files, fonts and external tools. Plotting requires NumPy, pandas, Matplotlib and Pillow. The two editable diagrams use LibreOffice and Poppler for export.

```sh
python -B scripts/build_all_figures.py
mkdir -p outputs/supplement
cd supplementary
for pass in 1 2 3; do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../outputs/supplement -jobname=Online_Supplement online_supplement.tex || exit 1
done
```

The supplement reads the distributed figures and table bodies. Rebuilt files go under `outputs/`. PDF metadata and font substitution can affect byte identity.

## Attribution

Use [CITATION.cff](CITATION.cff) and the repository revision when citing the software. The accompanying work is a research manuscript. The authors used Codex and Antigravity for assistance with software, analysis, figures and drafting. See the [MIT license](LICENSE).
