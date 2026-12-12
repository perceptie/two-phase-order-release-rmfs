# Two-Phase Order Release and Flexible Workstation Binding for Congestion Containment in Robotic Mobile Fulfillment Systems

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920)

Zhejiang University · Research manuscript for *Transportation Research Part E: Logistics and Transportation Review*

[Online Technical Supplement](supplementary/Online_Supplement.pdf) · [Proofs & Verifier](theory/PROOFS_DOSSIER.md) · [Verification Script](scripts/verify_archive.py) · [Simulation Engine](src/rmfs_release) · [Figures](figures/pdf)

---

## Overview

When a pick workstation degrades or rotating order waves concentrate demand in a robotic mobile fulfillment system (RMFS), conventional single-resource order-release rules (global CONWIP, periodic wave batching, or origin-zone capping) allow stalled orders bound for the bottleneck station to absorb shared autonomous mobile robot (AMR) capacity, inflicting severe order-to-delivery (O2D) contagion on healthy workstations.

This repository provides the complete simulation engine, trained neural checkpoints, analytical verification suite, archived datasets across **41,387 zero-collision, zero-censoring evaluation runs** ($14.60 \times 10^9$ native-checked robot-ticks across 5 warehouse layouts, 80–360 AMRs, and 3 motion planners), editable figure sources, and Online Technical Supplement accompanying the manuscript.

### Headline Benchmark Comparisons

| Operational Question | Key Empirical Result | Primary Artifact |
|---|---|---|
| Continuous rotating waves (`W-RMFS-6Z L1`, 20 seeds) | Fixed-destination `FlowGate-ResMP` reduces mean O2D by **67.5% / 76.7%** vs. `CONWIP` (`842.77 -> 273.65` / `1,471.46 -> 342.65` ticks) and raises active workstation utilization to **1.67× / 2.25× CONWIP**. | [Locked Suite Tables](data/locked/suite_tables.csv) · [Fig. 4](figures/pdf/fig4_lifelong_anatomy_sla.pdf) |
| Severe workstation slowdown (`6× / 1,000` ticks, `S2`) | Fixed-destination two-phase admission cuts healthy-bank net contagion by **95.6%–99.7%** vs. `CONWIP` and `ZoneCap`; adding two-choice binding (`Elastic2-ResMP`) cuts bank-0 net delay by **90.8% / 92.8%** with **99.99% / 100.00% OTDR@450**. | [Disruption Surface](data/sensitivity/s2_disruption_surface.csv) · [Fig. 9](figures/pdf/fig9_disruption_surface.pdf) |
| Multi-layout transfer & cross-planner inference (`F1–F6`) | Across **164 pre-registered Holm-corrected contrasts**, **146 improve significantly**, **4 reverse** (mapped to explicit WCS fallback rules), and **14 are inconclusive** under simultaneous exact sign-flip and Wilcoxon tests. | [Holm Audit Table](data/locked/stats_tables.csv) · [Figs. 6–7](figures/pdf/fig6_five_topology_transfer.pdf) |
| Economic switching-cost phase transition (`S3`, Prop. 5) | Under `AdaptiveDwell` during station slowdowns, two-choice binding ($k=2$) minimizes total cost across wide intermediate switching-cost intervals at low-to-moderate skew ($p_{\mathrm{hot}} \in \{0.20, 0.40\}$), yet collapses directly to an `All`-bank vs. fixed-binding choice at high skew ($p_{\mathrm{hot}} \in \{0.65, 0.85\}$). | [Economic Frontier](data/sensitivity/s3_economic_frontier.csv) · [Fig. 11](figures/pdf/fig11_flexibility_frontier.pdf) |
| Two-clock WCS compute budget (`T7`) | Batch-1 FP32 2-thread CPU inference of `FlowGate-ResMP` achieves group P95 latency of **2.40–3.16 ms per 20-tick epoch** across all 5 layouts (up to 360 AMRs), eliminating dedicated GPU server requirements. | [Latency Records](data/locked/latency.csv) · [Fig. 12](figures/pdf/fig12_wcs_compute_budget.pdf) |

---

## Repository Structure

```text
two-phase-order-release-rmfs/
├── src/rmfs_release/          # C++17 collision-free RMFS engine (Makefile -> libwarehouse_rmfs.so)
│                              # + Python controllers, PPO+gSDE training, calibration & evaluation
├── models/
│   ├── flowgate_resmp/        # 10 trained FlowGate-ResMP checkpoints (5 seeds × PIBT / TG-PIBT)
│   └── flowgate_v4_baseline/  # 6 frozen single-phase baseline checkpoints (3 seeds × 2 planners)
├── data/
│   ├── calibration/           # 5-layout calibration JSON/CSV, registered runs, statistical families
│   ├── locked/                # All 24,767 locked runs (per_run.csv.gz), Holm stats, SLA, latency
│   ├── sensitivity/           # All 16,620 sensitivity runs (S1-S4) & economic frontiers
│   └── diagnostics/           # Paired counterfactual arrival-bin and tick-level contagion traces
├── theory/
│   ├── PROOFS_DOSSIER.md      # Complete analytical proofs & verification record
│   └── verify_proofs.py       # SymPy (20/20), Z3 SMT (31/31), binary32 (508,788/508,788), native (6/6)
├── figures/
│   ├── pdf/                   # All 12 publication-ready vector figures (Figs. 1-12)
│   ├── src/                   # Editable fig2_architecture.pptx & fig1_blender_scene.blend
│   ├── scripts/               # Reproducible Python plotting scripts & unified style module
│   └── STYLE_GUIDE.md         # Unified typography, colorblind-safe palette, and layout standard
├── supplementary/
│   ├── Online_Supplement.pdf  # Compiled Online Technical Supplement
│   └── online_supplement.tex  # LaTeX source for Online Technical Supplement
├── scripts/
│   ├── verify_archive.py      # Zero-dependency checksum, run-count, and Holm audit verifier
│   └── build_all_figures.py   # Regenerates all 12 figures into outputs/figures/
├── SHA256SUMS                 # SHA-256 digest manifest for distributed files
├── CITATION.cff               # Citation metadata
├── requirements.txt           # Python dependencies
└── LICENSE                    # MIT License
```

---

## Quick Start & Verification

### 1. Verify Archive Integrity & Headline Statistics (Python 3.11+, Standard Library Only)

```bash
python3 scripts/verify_archive.py
```

This checks every digest in `SHA256SUMS`, confirms `0` censored episodes and `0` collisions across all **41,387** archived evaluation runs (`14,602,060,360` evaluation robot-ticks), and verifies the exact **146 favorable / 4 reversals / 14 inconclusive** Holm counts across all 164 pre-registered contrasts.

### 2. Build the C++17 Simulation Engine

```bash
make -C src/rmfs_release
```

This builds `src/rmfs_release/libwarehouse_rmfs.so` (tested on Linux x86\_64 and macOS arm64 with `-O3 -std=c++17`).

### 3. Run the Executable Proof-Verification Suite

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -B theory/verify_proofs.py --native
```

Expected output: **20/20** SymPy symbolic checks, **31/31** Z3 SMT checks, **508,788/508,788** binary32 commitment-barrier and rounding checks, and **6/6** native C++17 simulator witnesses pass.

### 4. Regenerate All 12 Publication Figures

```bash
python3 scripts/build_all_figures.py
```

Outputs are written to `outputs/figures/` (configurable via `RMFS_FIG_OUT`), leaving archived PDFs in `figures/pdf/` untouched. Exporting `fig2_architecture.pptx` requires LibreOffice (`soffice`) and Poppler (`pdftoppm`); re-rendering `fig1_blender_scene.blend` requires Blender 5.2+ (`blender -b --python figures/src/render_fig1_blender.py`).

---

## Citation

If you use this codebase, trained checkpoints, datasets, or verification suite, please cite:

```bibtex
@article{wang2026twophase,
  title   = {Two-Phase Order Release and Flexible Workstation Binding for Congestion Containment in Robotic Mobile Fulfillment Systems},
  author  = {Wang, Zixi and Wu, Weimin},
  journal = {Transportation Research Part E: Logistics and Transportation Review},
  year    = {2026},
  note    = {Submitted manuscript; replication package available at https://github.com/perceptie/two-phase-order-release-rmfs}
}
```

## License & Disclosure

Released under the [MIT License](LICENSE). During the preparation of this codebase and accompanying manuscript, the authors used AI-assisted tools (Codex and Antigravity) to assist with software implementation, code debugging, and workflow/drafting support; all code, analytical proofs, datasets, and text were thoroughly reviewed, verified, and edited by the authors.
