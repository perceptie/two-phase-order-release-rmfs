"""Fig. 6: Five-topology native vector floorplans (a)-(e) + 20-seed Holm-verified transfer forest plots (f)-(g) (164 x 94 mm).
Top vector floorplan strip + bottom horizontal forest plots vs ZoneCap (with exact Narrow/PIBT +8.11 reversal & NR tags).
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from style_rmfs import (
    ROOT, EV, INK, MUTED, ZERO, GRID, METHOD_STYLE,
    apply_style, figsize_mm, clean_axes, save_figure,
)

sys.path.insert(0, str(ROOT / "src" / "rmfs_release"))
import warehouse as wh


def draw_floorplan(ax, layout_name, tag, subtitle):
    m = wh.map_info(layout_name)
    w, h = int(m["width"]), int(m["height"])
    grid = np.asarray(m["grid"]).reshape(h, w)
    rack = np.asarray(m["wall_owner"]).reshape(h, w)
    stations = set(int(x) for x in m["stations"])
    parking = set(int(x) for x in m["parking"])

    # Draw coalesced clean vector rectangles per row for small crisp PDFs
    ax.add_patch(mpatches.Rectangle((0, 0), w, h, facecolor="#FFFFFF", edgecolor="#475569", lw=0.65, zorder=1))

    # Highlight Narrow 1-cell cross-aisle cleanly (strong border for grayscale legibility)
    if layout_name == "W-RMFS-Narrow":
        ax.add_patch(mpatches.Rectangle((0, 16), w, 1, facecolor="#F59E0B", edgecolor="#1E293B", lw=0.45, alpha=0.85, zorder=2.5))

    for y in range(h):
        x = 0
        while x < w:
            c = int(grid[y, x])
            if c < 0:
                x0 = x
                while x < w and int(grid[y, x]) < 0:
                    x += 1
                ax.add_patch(mpatches.Rectangle((x0, y), x - x0, 1, facecolor="#64748B", edgecolor="none", zorder=2))
            elif c in stations:
                ax.add_patch(mpatches.Rectangle((x, y), 1, 1, facecolor="#007F70", edgecolor="#0F172A", lw=0.25, zorder=3))
                x += 1
            elif c in parking:
                x0 = x
                while x < w and int(grid[y, x]) in parking:
                    x += 1
                ax.add_patch(mpatches.Rectangle((x0, y), x - x0, 1, facecolor="#E2E8F0", edgecolor="none", zorder=1.2))
            else:
                x += 1

    ax.set_xlim(-0.5, w + 0.5)
    ax.set_ylim(h + 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"({tag}) {subtitle}", fontsize=7.6, fontweight="bold", pad=2.5, color=INK)


def main():
    apply_style()
    st_df = pd.read_csv(EV / "locked" / "stats_tables.csv")

    fig = plt.figure(figsize=figsize_mm(164.0, 100.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 2.05], hspace=0.24, top=0.94, bottom=0.195, left=0.115, right=0.985)

    # Top strip: 5 native vector floorplans (a)-(e)
    gs_top = gs[0].subgridspec(1, 5, wspace=0.14)
    topo_specs = [
        ("W-RMFS-6Z", "a", "6Z · 160"),
        ("W-RMFS-Narrow", "b", "Narrow · 160"),
        ("W-RMFS-8Z", "c", "8Z · 240"),
        ("W-RMFS-12Z", "d", "12Z · 360"),
        ("W-Kiva-Asym", "e", "Kiva · 160"),
    ]
    for i, (lay, tag, sub) in enumerate(topo_specs):
        draw_floorplan(fig.add_subplot(gs_top[0, i]), lay, tag, sub)

    # Bottom: (f) Short-shock paired O2D diff vs ZoneCap; (g) L1 paired O2D diff vs ZoneCap
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.28)
    ax_s = fig.add_subplot(gs_bot[0, 0])
    ax_l = fig.add_subplot(gs_bot[0, 1])

    def lookup(layout, planner, pool, metric, cand, base="ZoneCap"):
        m = st_df[(st_df["layout"] == layout) & (st_df["planner"] == planner) &
                  (st_df["scene_or_pool"] == pool) & (st_df["metric"] == metric) &
                  (st_df["candidate"] == cand) & (st_df["baseline"] == base)]
        if len(m) == 0:
            return None
        return m.iloc[0]

    def plot_forest(ax, row_specs, pool, metric, title, xlim):
        clean_axes(ax, grid_axis="x")
        ax.axvline(0, color=ZERO, lw=0.75, ls="--", zorder=1)
        n_rows = len(row_specs)
        ys = np.arange(n_rows)[::-1]
        ylabels = []
        for idx, (lay, pl, label, ad_cand) in enumerate(row_specs):
            y = ys[idx]
            ylabels.append(label)
            is_hollow = (pl == "TG-PIBT")
            # Subtle divider between layouts
            if idx > 0 and row_specs[idx][0] != row_specs[idx - 1][0]:
                ax.axhline(y + 0.5, color="#CBD5E1", lw=0.55, ls="-", zorder=0)

            for cand, dy in [("FlowGate-ResMP", 0.16), (ad_cand, -0.16)]:
                row = lookup(lay, pl, pool, metric, cand)
                st = METHOD_STYLE[cand]
                if row is None:
                    # Place NR cleanly in right margin away from x=0 so it is never mistaken for a zero effect
                    ax.text(xlim[1] - 0.04 * (xlim[1] - xlim[0]), y + dy, "NR", fontsize=6.6, color=MUTED,
                            ha="right", va="center",
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="#CBD5E1", lw=0.4))
                    continue
                md = float(row["mean_diff"])
                lo, hi = float(row["bca_low"]), float(row["bca_high"])
                sig_both = (float(row["holm_wilcoxon_p"]) < 0.05) and (float(row["holm_perm_p"]) < 0.05)
                mfc = "white" if is_hollow else st["color"]
                mec = st["color"] if is_hollow else "white"
                mew = 1.1 if is_hollow else 0.45
                ax.plot([lo, hi], [y + dy, y + dy], color=st["color"], lw=1.1, zorder=2)
                ax.scatter([md], [y + dy], facecolor=mfc, edgecolor=mec, marker=st["marker"],
                           s=26, linewidths=mew, zorder=4)
                if sig_both:
                    if md > 0:
                        ax.text(hi + 0.02 * (xlim[1] - xlim[0]), y + dy, f"+{md:.1f}*",
                                fontsize=6.8, fontweight="bold", color="#D55E00", va="center", ha="left")
                    else:
                        ax.text(lo - 0.015 * (xlim[1] - xlim[0]), y + dy, "*",
                                fontsize=8.0, fontweight="bold", color=st["color"], va="center", ha="right")

        ax.set_yticks(ys)
        ax.set_yticklabels(ylabels, fontsize=7.4)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, n_rows - 0.4)
        ax.set_xlabel("Paired $\\Delta$O2D vs. ZoneCap (ticks, 95% BCa)")
        ax.set_title(title, loc="left", fontsize=8.4, fontweight="bold")

    short_rows = [
        ("W-RMFS-6Z", "PIBT", "6Z (ref) · P", "AdaptiveDwell-PhaseCap"),
        ("W-RMFS-6Z", "TG-PIBT", "6Z (ref) · TG", "AdaptiveDwell-PhaseCap"),
        ("W-RMFS-Narrow", "PIBT", "Narrow · P", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-RMFS-Narrow", "TG-PIBT", "Narrow · TG", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-RMFS-8Z", "PIBT", "8Z · P", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-RMFS-8Z", "TG-PIBT", "8Z · TG", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-RMFS-12Z", "PIBT", "12Z · P", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-RMFS-12Z", "TG-PIBT", "12Z · TG", "GeoBank-AdaptiveDwell-PhaseCap"),
    ]
    l1_rows = [
        ("W-RMFS-6Z", "PIBT", "6Z (ref) · P", "AdaptiveDwell-PhaseCap"),
        ("W-RMFS-6Z", "TG-PIBT", "6Z (ref) · TG", "AdaptiveDwell-PhaseCap"),
        ("W-RMFS-12Z", "PIBT", "12Z · P", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-RMFS-12Z", "TG-PIBT", "12Z · TG", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-Kiva-Asym", "PIBT", "Kiva · P", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("W-Kiva-Asym", "TG-PIBT", "Kiva · TG", "GeoBank-AdaptiveDwell-PhaseCap"),
    ]

    plot_forest(ax_s, short_rows, "R1-R6", "mean_o2d", "(f) Short shocks (R1–R6, 20 seeds)", (-26.0, 17.5))
    plot_forest(ax_l, l1_rows, "L1-ContinuousWaves", "l1_o2d", "(g) Continuous waves (L1, 20 seeds)", (-960.0, 60.0))

    handles = [
        Line2D([0], [0], color=METHOD_STYLE["FlowGate-ResMP"]["color"], lw=1.1, marker="o", ms=4.8, mfc=METHOD_STYLE["FlowGate-ResMP"]["color"], mec="white", label="ResMP − ZoneCap"),
        Line2D([0], [0], color=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], lw=1.1, marker="^", ms=5.0, mfc=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], mec="white", label="AD / GeoBank-AD − ZoneCap"),
        Line2D([0], [0], color="none", marker="o", ms=4.6, mfc=INK, mec=INK, label="Filled: PIBT  |  Open: TG-PIBT"),
        mpatches.Patch(facecolor="#F59E0B", edgecolor="#1E293B", lw=0.45, label="Narrow 1-cell cross-aisle   |   * Holm p<0.05 (both tests)   |   NR: not registered"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.005),
               ncol=2, fontsize=7.0, columnspacing=1.2, frameon=False)

    save_figure(fig, "fig6_five_topology_transfer", save_svg=True)


if __name__ == "__main__":
    main()
