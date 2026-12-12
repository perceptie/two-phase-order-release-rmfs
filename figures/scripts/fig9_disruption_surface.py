"""Fig. 9: Workstation disruption Severity (2x-6x) x Duration (250-1000) 2D healthy-contagion heatmap grid (S2) (164 x 78 mm).
2x5 annotated discrete 4x3 heatmaps with shared asymmetric TwoSlopeNorm(-6, 0, 560) colormap.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from style_rmfs import (
    EV, INK, METHOD_STYLE, apply_style, figsize_mm, save_figure,
)


def main():
    apply_style()
    df = pd.read_csv(EV / "sensitivity" / "s2_disruption_surface.csv")
    df = df[df["regime"] == "L2-StationDegradation"].copy()
    df["sev"] = (df["fault_dwell"] // 4).astype(int)
    df["dur"] = (df["fault_end"] - df["fault_start"]).astype(int)

    planners = ["PIBT", "TG-PIBT"]
    methods = ["CONWIP", "ZoneCap", "AdaptiveDwell-PhaseCap", "FlowGate-ResMP", "Elastic2-ResMP"]
    sevs = [2, 3, 4, 6]
    durs = [250, 500, 1000]

    # Asymmetric diverging colormap: teal negative -> near-white zero -> deep vermilion positive
    cmap = LinearSegmentedColormap.from_list(
        "tre_contagion",
        [(0.0, "#7EC7BE"), (0.5, "#F8FAFC"), (0.72, "#F6B48F"), (1.0, "#A53B1D")],
    )
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=560.0)

    fig, axes = plt.subplots(2, 5, figsize=figsize_mm(164.0, 82.0), sharex=True, sharey=True)
    plt.subplots_adjust(left=0.09, right=0.985, top=0.89, bottom=0.22, wspace=0.08, hspace=0.16)

    im = None
    for ri, pl in enumerate(planners):
        for ci, meth in enumerate(methods):
            ax = axes[ri, ci]
            sub = df[(df["planner"] == pl) & (df["method"] == meth)]
            mat = np.full((len(sevs), len(durs)), np.nan)
            for si, sv in enumerate(sevs):
                for di, du in enumerate(durs):
                    m = sub[(sub["sev"] == sv) & (sub["dur"] == du)]
                    if len(m):
                        mat[si, di] = float(m.iloc[0]["l2_healthy_contagion"])

            # Pure vector cells (pcolormesh -> 0 raster images in PDF!)
            im = ax.pcolormesh(np.arange(len(durs) + 1) - 0.5, np.arange(len(sevs) + 1) - 0.5,
                               mat, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.9, shading="flat")
            ax.set_xlim(-0.5, len(durs) - 0.5)
            ax.set_ylim(len(sevs) - 0.5, -0.5)

            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.55)

            # Exact cell value annotations with WCAG 2.2 contrast-maximizing ink selection
            def rel_lum(rgba):
                def lin(c):
                    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
                return 0.2126 * lin(rgba[0]) + 0.7152 * lin(rgba[1]) + 0.0722 * lin(rgba[2])

            def contrast_ratio(l1, l2):
                hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
                return (hi + 0.05) / (lo + 0.05)

            lum_dark = rel_lum((17 / 255.0, 24 / 255.0, 39 / 255.0, 1.0))
            for si in range(len(sevs)):
                for di in range(len(durs)):
                    v = mat[si, di]
                    lum = rel_lum(cmap(norm(v)))
                    use_white = contrast_ratio(1.0, lum) > contrast_ratio(lum, lum_dark)
                    txt_col = "white" if use_white else "#111827"
                    ax.text(di, si, f"{v:.1f}", ha="center", va="center",
                            fontsize=6.9, fontweight="bold" if (use_white or v < 0) else "normal",
                            color=txt_col)

            ax.set_xticks(range(len(durs)))
            ax.set_xticklabels(["250", "500", "1000"], fontsize=7.0)
            ax.set_yticks(range(len(sevs)))
            ax.set_yticklabels([f"{s}×" for s in sevs], fontsize=7.2)

            if ri == 0:
                st = METHOD_STYLE[meth]
                tag = chr(ord("a") + ci)
                ax.set_title(f"({tag}) {st['short']}", fontsize=8.3, fontweight="bold", color=INK, pad=4.0)
            if ci == 0:
                ax.set_ylabel(f"{pl}\nSlowdown", fontsize=7.8)
            if ri == 1 and ci == 2:
                ax.set_xlabel("Disruption duration $T_f$ (ticks)", fontsize=8.0, labelpad=3.5)

    # Shared bottom horizontal colorbar clearly showing asymmetric scale around 0
    cbar_ax = fig.add_axes([0.18, 0.065, 0.68, 0.032])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal", ticks=[-6, 0, 140, 280, 420, 560])
    cbar.ax.tick_params(labelsize=7.0, length=2.5)
    cbar.outline.set_linewidth(0.55)
    cbar.outline.set_edgecolor("#94A3B8")
    cbar.set_label("Healthy-bank net contagion $\\Delta_{\\mathrm{H}}$ (ticks; asymmetric scale centered at 0)", fontsize=7.6, labelpad=2.0)

    save_figure(fig, "fig9_disruption_surface", save_svg=True)


if __name__ == "__main__":
    main()
