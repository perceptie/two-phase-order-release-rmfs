# Unified Visual System and Figure Specifications

## 1. Figure Inventory

All 12 figures share a unified typographic scale, colorblind-safe method encoding, and 164 mm full-width layout aligned to the Elsevier `elsarticle` (`3p,times,10pt`) print text width:

| Fig. | Description | Medium | Target Width × Height (mm) |
|---|---|---|---|
| 1 | Orthographic 3D RMFS warehouse schematic + paired L2 contagion trace | Blender 5.2.2 LTS + Matplotlib vector | `164 × 82` |
| 2 | Three-tier two-timescale WCS control and `FlowGate-ResMP` architecture | Native editable PowerPoint (`.pptx`) → vector PDF | `164 × 100` |
| 3 | Matched-rank $2 \times 2$ mechanistic gate ablation (`T2`/`F2`) | Matplotlib vector PDF/SVG | `164 × 80` |
| 4 | Continuous-wave pipeline occupancy, fleet time split, and `OTDR@450` | Matplotlib vector PDF/SVG | `164 × 104` |
| 5 | Three-tier `L2` fault-containment resilience plane ($\Delta_0$ vs. $\Delta_{\mathrm{H}}$) | Matplotlib vector PDF/SVG | `164 × 102` |
| 6 | Five-topology floorplan strip and 20-seed zero-shot transfer forest plot | Matplotlib vector PDF/SVG | `164 × 94` |
| 7 | Cross-planner validation under rolling-horizon `RHCR-PP` (`T5`/`T6`) | Matplotlib vector PDF/SVG | `164 × 70` |
| 8 | Fleet-sizing macroscopic congestion curves (`S1`, $N \in [80, 240]$) | Matplotlib vector PDF/SVG | `164 × 82` |
| 9 | Workstation disruption severity × duration contagion heatmap (`S2`) | Matplotlib vector PDF/SVG (`TwoSlopeNorm`) | `164 × 82` |
| 10 | Regime-dependent tuning mismatch in wave release and 360-AMR bank caps (`S4`) | Matplotlib vector PDF/SVG | `164 × 86` |
| 11 | Flexibility spectrum ($k \in \{1,2,3,\mathrm{All}\}$) and switching-cost frontier (`S3`) | Matplotlib vector PDF/SVG | `164 × 104` |
| 12 | Five-layout two-clock WCS computational budget (`T7`) | Matplotlib vector PDF/SVG | `164 × 70` |

## 2. Cross-Figure Design Tokens

- **Typography:** Embedded `Times New Roman` TrueType subsets (`pdf.fonttype = 42`, `mathtext.fontset = 'stix'`), zero Type 3 fonts across all 12 figures.
- **Colorblind-Safe Method Grammar (with redundant marker and dash encoding for grayscale print legibility):**
  - `Immediate` (`Imm`): Slate `#566573`, marker `x`, dotted
  - `Wave-Batch` (`Wave`): Plum `#78578D`, marker `v`, long dash-dot
  - `CONWIP`: Deep Amber `#AF7300`, marker `D`, long-dash
  - `WLC-Norm` (`WLC`): Steel Blue `#577B95`, marker `p`, dash-dot-dot
  - `ZoneCap` (`Zone`): Vermilion `#D55E00`, marker `s`, short-dash
  - `AdaptiveDwell` (`AD` / `GeoBank-AD`): Editorial Teal `#007F70`, marker `^`, dash-dot
  - `FlowGate-ResMP` (`ResMP`): Ocean Blue `#0072B2`, marker `o`, solid
  - `Elastic2-ResMP` (`E2R`): Deep Navy `#193A56`, marker `h`, bold solid
- **Accessibility & Contrast:** Charcoal `#25323D` text on pure white `#FFFFFF`, open top/right spines (`0.65 pt`), subtle `#E2E8F0` grid (`0.4 pt`). All 120 heatmap cells and 5 panel titles in Fig. 9 satisfy WCAG 2.2 AA contrast ($\ge 4.5{:}1$) in both color and grayscale rendering (minimum measured cell contrast `5.15:1` color / `5.12:1` grayscale).
