"""Fig. 8: Fleet-sizing macroscopic congestion / MFD phase curve (S1, 6Z L1, N in {80..240}) (164 x 86 mm).
2x2 shared-N dual-row line curves (top: Throughput, bottom: Mean O2D) with N=200 E2R-min guide band.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style_rmfs import (
    EV, INK, METHOD_STYLE, apply_style, figsize_mm, clean_axes, save_figure,
)


def main():
    apply_style()
    df = pd.read_csv(EV / "sensitivity" / "s1_fleet_mfd.csv")
    df = df[df["regime"] == "L1-ContinuousWaves"]

    planners = ["PIBT", "TG-PIBT"]
    methods = [
        "Imm+FlowTA", "CONWIP", "ZoneCap",
        "AdaptiveDwell-PhaseCap", "FlowGate-ResMP", "Elastic2-ResMP",
    ]
    fleets = [80, 120, 160, 200, 240]

    fig, axes = plt.subplots(2, 2, figsize=figsize_mm(164.0, 88.0), sharex=True)
    plt.subplots_adjust(left=0.095, right=0.985, top=0.90, bottom=0.19, wspace=0.16, hspace=0.18)

    for ci, pl in enumerate(planners):
        sub_p = df[df["planner"] == pl]
        ax_th = axes[0, ci]
        ax_od = axes[1, ci]
        clean_axes(ax_th, grid_axis="y")
        clean_axes(ax_od, grid_axis="y")

        # Soft highlight guide band at N=200 (E2R min O2D)
        for ax in (ax_th, ax_od):
            ax.axvspan(194, 206, color="#E2E8F0", alpha=0.75, zorder=0)
            ax.axvline(200, color="#94A3B8", lw=0.65, ls=":", zorder=1)

        for meth in methods:
            st = METHOD_STYLE[meth]
            s = sub_p[sub_p["method"] == meth].set_index("fleet_n").reindex(fleets)
            x = np.array(fleets, dtype=float)
            y_th = s["throughput"].to_numpy()
            y_od = s["mean_o2d"].to_numpy()
            for ax, y in [(ax_th, y_th), (ax_od, y_od)]:
                if st["marker"] == "x":
                    ax.plot(x, y, color=st["color"], ls=st["ls"], lw=st["lw"],
                            marker="x", ms=4.5, zorder=3)
                elif meth == "AdaptiveDwell-PhaseCap":
                    # Open triangle distinguishes AD from filled ResMP circle cleanly in grayscale
                    ax.plot(x, y, color=st["color"], ls=st["ls"], lw=st["lw"],
                            marker=st["marker"], ms=4.8, mfc="white", mec=st["color"], mew=1.0, zorder=3.5)
                else:
                    ax.plot(x, y, color=st["color"], ls=st["ls"], lw=st["lw"],
                            marker=st["marker"], ms=4.2, mfc=st["color"], mec="white", mew=0.4,
                            zorder=4 if meth == "Elastic2-ResMP" else 3)

        # Exact E2R 200->240 annotations placed in clear whitespace
        e2 = sub_p[sub_p["method"] == "Elastic2-ResMP"].set_index("fleet_n")
        d_th = float(e2.loc[240, "throughput"] - e2.loc[200, "throughput"])
        d_od = float(e2.loc[240, "mean_o2d"] - e2.loc[200, "mean_o2d"])
        ax_th.text(200, 1.54 if ci == 0 else 1.55, "N=200", fontsize=6.4, color="#475569",
                   ha="center", va="top", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#CBD5E1", lw=0.4))
        if ci == 0:
            ax_th.annotate(f"E2R 200→240: {d_th:+.4f}",
                           xy=(240, float(e2.loc[240, "throughput"])),
                           xytext=(138, 1.38),
                           fontsize=6.7, fontweight="bold", color=METHOD_STYLE["Elastic2-ResMP"]["color"],
                           arrowprops=dict(arrowstyle="-|>", lw=0.65, color=METHOD_STYLE["Elastic2-ResMP"]["color"]))
        else:
            ax_th.annotate(f"E2R 200→240: {d_th:+.4f}",
                           xy=(240, float(e2.loc[240, "throughput"])),
                           xytext=(138, 1.10),
                           fontsize=6.7, fontweight="bold", color=METHOD_STYLE["Elastic2-ResMP"]["color"],
                           arrowprops=dict(arrowstyle="-|>", lw=0.65, color=METHOD_STYLE["Elastic2-ResMP"]["color"]))
        ax_od.annotate(f"E2R: {float(e2.loc[200, 'mean_o2d']):.2f}→{float(e2.loc[240, 'mean_o2d']):.2f} ({d_od:+.2f})",
                       xy=(240, float(e2.loc[240, "mean_o2d"])),
                       xytext=(106, 48),
                       fontsize=6.7, fontweight="bold", color=METHOD_STYLE["Elastic2-ResMP"]["color"],
                       arrowprops=dict(arrowstyle="-|>", lw=0.65, color=METHOD_STYLE["Elastic2-ResMP"]["color"]))

        ax_th.set_ylim(0.50, 1.62)
        ax_od.set_ylim(0, 1750)
        ax_od.set_xlim(72, 250)
        ax_od.set_xticks(fleets)
        ax_od.set_xlabel("Configured robot fleet size $N$ (AMRs)")
        tag_t = "a" if ci == 0 else "b"
        tag_b = "c" if ci == 0 else "d"
        ax_th.set_title(f"({tag_t}) {pl} · Throughput (6Z L1)", loc="left", fontsize=8.4, fontweight="bold")
        ax_od.set_title(f"({tag_b}) {pl} · Mean O2D", loc="left", fontsize=8.4, fontweight="bold")
        if ci == 0:
            ax_th.set_ylabel("Throughput (orders/tick)")
            ax_od.set_ylabel("Mean O2D (ticks)")
        else:
            ax_th.tick_params(labelleft=False)
            ax_od.tick_params(labelleft=False)

    handles = []
    for meth in methods:
        st = METHOD_STYLE[meth]
        if st["marker"] == "x":
            handles.append(Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"], marker="x", ms=4.8, label=st["label"]))
        elif meth == "AdaptiveDwell-PhaseCap":
            handles.append(Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"],
                                  ms=5.0, mfc="white", mec=st["color"], mew=1.0, label=st["label"]))
        else:
            handles.append(Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"],
                                  ms=4.6, mfc=st["color"], mec="white", label=st["label"]))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005),
               ncol=6, fontsize=7.1, columnspacing=0.9, handlelength=1.9, frameon=False)

    save_figure(fig, "fig8_fleet_mfd", save_svg=True)


if __name__ == "__main__":
    main()
