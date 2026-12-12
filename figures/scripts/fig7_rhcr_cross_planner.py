"""Fig. 7: Rolling-horizon RHCR-PP cross-planner validation (T5/T6, 15 locked seeds) (164 x 70 mm).
Paired vertical dot-CI panels (6Z & Kiva vs ZoneCap) + independent-scale bottom strip for direct 6Z L1 ResMP - AD (+20.87).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style_rmfs import (
    EV, INK, ZERO, METHOD_STYLE, apply_style, figsize_mm, clean_axes, save_figure,
)


def main():
    apply_style()
    st_df = pd.read_csv(EV / "locked" / "stats_tables.csv")

    def get_row(layout, pool, metric, cand, base):
        r = st_df[(st_df["layout"] == layout) & (st_df["planner"] == "RHCR-PP") &
                  (st_df["scene_or_pool"] == pool) & (st_df["metric"] == metric) &
                  (st_df["candidate"] == cand) & (st_df["baseline"] == base)]
        return r.iloc[0]

    fig = plt.figure(figsize=figsize_mm(164.0, 76.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 0.88], hspace=0.66, wspace=0.22,
                          top=0.90, bottom=0.14, left=0.10, right=0.985)

    ax_l1 = fig.add_subplot(gs[0, 0])
    ax_l2 = fig.add_subplot(gs[0, 1])
    ax_dir = fig.add_subplot(gs[1, 0])
    ax_leg = fig.add_subplot(gs[1, 1])
    ax_leg.set_axis_off()

    def plot_vert(ax, pool, metric, ylabel, title, ylim):
        clean_axes(ax, grid_axis="y")
        ax.axhline(0, color=ZERO, lw=0.7, ls="--", zorder=1)
        configs = [
            (0, "W-RMFS-6Z", "AdaptiveDwell-PhaseCap", -0.16),
            (0, "W-RMFS-6Z", "FlowGate-ResMP", +0.16),
            (1, "W-Kiva-Asym", "GeoBank-AdaptiveDwell-PhaseCap", -0.16),
            (1, "W-Kiva-Asym", "FlowGate-ResMP", +0.16),
        ]
        for gx, lay, cand, dx in configs:
            row = get_row(lay, pool, metric, cand, "ZoneCap")
            md, lo, hi = float(row["mean_diff"]), float(row["bca_low"]), float(row["bca_high"])
            sig = (float(row["holm_wilcoxon_p"]) < 0.05) and (float(row["holm_perm_p"]) < 0.05)
            st = METHOD_STYLE[cand]
            x = gx + dx
            ax.plot([x, x], [lo, hi], color=st["color"], lw=1.25, zorder=2)
            ax.plot([x - 0.04, x + 0.04], [lo, lo], color=st["color"], lw=0.95, zorder=2)
            ax.plot([x - 0.04, x + 0.04], [hi, hi], color=st["color"], lw=0.95, zorder=2)
            ax.scatter([x], [md], color=st["color"], marker=st["marker"], s=34,
                       edgecolors="white", linewidths=0.5, zorder=4)
            ax.text(x, lo - 0.055 * (ylim[1] - ylim[0]), f"{md:.1f}{'*' if sig else ''}",
                    ha="center", va="top", fontsize=7.2, fontweight="bold", color=st["color"])

        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["W-RMFS-6Z\n(15 seeds)", "W-Kiva-Asym\n(15 seeds)"], fontsize=7.8)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=8.4, fontweight="bold")

    plot_vert(ax_l1, "L1-ContinuousWaves", "l1_o2d",
              "$\\Delta$ Mean O2D vs. ZoneCap (ticks)", "(a) Continuous waves (L1) · RHCR-PP", (-630, 45))
    plot_vert(ax_l2, "L2-StationDegradation", "l2_healthy_contagion",
              "$\\Delta$ Healthy contagion vs. ZoneCap (ticks)", "(b) Station fault (L2) · RHCR-PP", (-360, 30))

    # Dedicated independent-scale horizontal strip for direct 6Z L1 ResMP - AD (+20.87)
    clean_axes(ax_dir, grid_axis="x")
    r_dir = get_row("W-RMFS-6Z", "L1-ContinuousWaves", "l1_o2d", "FlowGate-ResMP", "AdaptiveDwell-PhaseCap")
    md, lo, hi = float(r_dir["mean_diff"]), float(r_dir["bca_low"]), float(r_dir["bca_high"])
    ax_dir.axvline(0, color=ZERO, lw=0.7, ls="--", zorder=1)
    ax_dir.plot([lo, hi], [0, 0], color="#D55E00", lw=1.4, zorder=2)
    ax_dir.scatter([md], [0], color="#D55E00", marker="o", s=34, edgecolors="white", linewidths=0.5, zorder=4)
    ax_dir.text(hi + 0.9, 0, f"+{md:.2f}* [{lo:.2f}, {hi:.2f}]", va="center", ha="left",
                fontsize=7.2, fontweight="bold", color="#D55E00")
    ax_dir.set_xlim(-4, 48)
    ax_dir.set_ylim(-0.6, 0.6)
    ax_dir.set_yticks([0])
    ax_dir.set_yticklabels(["ResMP − AD"], fontsize=7.6)
    ax_dir.set_xlabel("Direct paired $\\Delta$O2D on 6Z L1 (ticks, independent scale)", fontsize=7.6)
    ax_dir.set_title("(c) Direct comparison (baseline = AdaptiveDwell)", loc="left", fontsize=8.2, fontweight="bold")

    # Clean explanatory legend in bottom-right cell
    handles = [
        Line2D([0], [0], color=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], lw=1.25, marker="^", ms=5.5,
               mfc=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], mec="white", label="AD (6Z) / GeoBank-AD (Kiva) − ZoneCap"),
        Line2D([0], [0], color=METHOD_STYLE["FlowGate-ResMP"]["color"], lw=1.25, marker="o", ms=5.3,
               mfc=METHOD_STYLE["FlowGate-ResMP"]["color"], mec="white", label="FlowGate-ResMP − ZoneCap"),
        Line2D([0], [0], color="#D55E00", lw=1.35, marker="o", ms=5.3,
               mfc="#D55E00", mec="white", label="Direct ResMP − AD (slower on 15/15 seeds)"),
    ]
    ax_leg.legend(handles=handles, loc="center left", fontsize=7.2, frameon=False, labelspacing=0.45)
    ax_leg.text(0.02, -0.15, "All 8 plotted ZoneCap contrasts pass both Holm tests (* p < 0.05; n = 15, 95% BCa).",
                transform=ax_leg.transAxes, fontsize=6.9, color="#475569", style="italic")

    save_figure(fig, "fig7_rhcr_cross_planner", save_svg=True)


if __name__ == "__main__":
    main()
