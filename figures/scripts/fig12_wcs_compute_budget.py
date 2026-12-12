"""Fig. 12: Five-layout WCS two-clock compute budget (T7: 4,000 batch-1 inference + all 5 layouts planning) (164 x 72 mm).
Left linear median-to-P95 capped range plot (CPU vs RTX 4090 CUDA, ms/decision) + Right horizontal dot plot (ms/tick).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style_rmfs import (
    EV, INK, MUTED, METHOD_STYLE, apply_style, figsize_mm, clean_axes, save_figure,
)


def main():
    apply_style()
    lat = pd.read_csv(EV / "locked" / "latency.csv")
    pln = pd.read_csv(EV / "locked" / "planning_times.csv")

    layouts = [
        ("W-RMFS-6Z", "6Z (160)", "T3"),
        ("W-RMFS-Narrow", "Narrow (160)", "T4"),
        ("W-RMFS-8Z", "8Z (240)", "T4"),
        ("W-RMFS-12Z", "12Z (360)", "T4"),
        ("W-Kiva-Asym", "Kiva (160)", "T5"),
    ]

    fig = plt.figure(figsize=figsize_mm(164.0, 78.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.25], wspace=0.14,
                          top=0.88, bottom=0.275, left=0.115, right=0.985)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_pl = fig.add_subplot(gs[0, 2])

    ys = np.arange(len(layouts))[::-1]

    # --- Left two columns: Batch-1 FP32 inference (median -> P95 capped segment, ms / 20-tick decision) ---
    c_cpu = "#0072B2"
    c_gpu = "#007F70"

    for ax, pl, tag in [(ax_p, "PIBT", "a"), (ax_t, "TG-PIBT", "b")]:
        clean_axes(ax, grid_axis="x")
        for idx, (lay, lbl, _) in enumerate(layouts):
            y = ys[idx]
            if idx > 0:
                ax.axhline(y + 0.5, color="#E2E8F0", lw=0.45, zorder=0)
            for dev, dy, col, ls, mk in [
                ("cpu", +0.16, c_cpu, "-", "o"),
                ("cuda", -0.16, c_gpu, "--", "s"),
            ]:
                r = lat[(lat["layout"] == lay) & (lat["planner"] == pl) & (lat["device"] == dev)].iloc[0]
                med, p95 = float(r["median_ms"]), float(r["p95_ms"])
                ax.plot([med, p95], [y + dy, y + dy], color=col, lw=1.25, ls=ls, zorder=2)
                ax.plot([p95, p95], [y + dy - 0.08, y + dy + 0.08], color=col, lw=1.1, zorder=3)
                ax.scatter([med], [y + dy], color=col, marker=mk, s=24, edgecolors="white", linewidths=0.4, zorder=4)
                # Annotate only the global max P95 for CPU (3.162) and CUDA (2.508)
                if (dev == "cpu" and abs(p95 - 3.1616) < 0.005) or (dev == "cuda" and abs(p95 - 2.5085) < 0.005):
                    ax.text(p95 + 0.04, y + dy, f"{p95:.2f}", fontsize=6.5, va="center", ha="left",
                            fontweight="bold", color=col)

        ax.set_xlim(1.92, 3.42)
        ax.set_xticks([2.0, 2.4, 2.8, 3.2])
        ax.set_ylim(-0.55, len(layouts) - 0.45)
        ax.set_yticks(ys)
        if pl == "PIBT":
            ax.set_yticklabels([x[1] for x in layouts], fontsize=7.6)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Inference (ms / 20-tick epoch)", fontsize=7.5)
        ax.set_title(f"({tag}) {pl} inference", loc="left", fontsize=8.3, fontweight="bold")

    # --- Right column: Native C++ planning wall time (ms / tick, FlowGate-ResMP across all 5 layouts) ---
    clean_axes(ax_pl, grid_axis="x")
    pln_res = pln[pln["method"] == "FlowGate-ResMP"]
    for idx, (lay, lbl, suit) in enumerate(layouts):
        y = ys[idx]
        if idx > 0:
            ax_pl.axhline(y + 0.5, color="#E2E8F0", lw=0.45, zorder=0)

        # PIBT (filled circle), TG-PIBT (open circle), RHCR-PP (black cross on 6Z T6 & Kiva T5 only)
        r_p = pln_res[(pln_res["timing_suite"] == suit) & (pln_res["layout"] == lay) & (pln_res["planner"] == "PIBT")].iloc[0]
        r_t = pln_res[(pln_res["timing_suite"] == suit) & (pln_res["layout"] == lay) & (pln_res["planner"] == "TG-PIBT")].iloc[0]
        vp, vt = float(r_p["plan_wall_ms_tick"]), float(r_t["plan_wall_ms_tick"])

        ax_pl.scatter([vp], [y + 0.18], facecolor=INK, edgecolor="white", marker="o", s=26, linewidths=0.4, zorder=4)
        ax_pl.scatter([vt], [y], facecolor="white", edgecolor=INK, marker="o", s=26, linewidths=1.0, zorder=4)

        rh_suit = "T6" if lay == "W-RMFS-6Z" else ("T5" if lay == "W-Kiva-Asym" else None)
        if rh_suit is not None:
            r_rh = pln_res[(pln_res["timing_suite"] == rh_suit) & (pln_res["layout"] == lay) & (pln_res["planner"] == "RHCR-PP")].iloc[0]
            vr = float(r_rh["plan_wall_ms_tick"])
            ax_pl.scatter([vr], [y - 0.18], color="#D55E00", marker="P", s=28, edgecolors="white", linewidths=0.35, zorder=4)
            ax_pl.text(vr + 0.025, y - 0.18, f"{vr:.2f}", fontsize=6.4, va="center", ha="left", color="#D55E00", fontweight="bold")
        else:
            ax_pl.text(0.05, y - 0.18, "—", fontsize=7.8, fontweight="bold", va="center", ha="left", color="#475569")

        if lay == "W-RMFS-12Z":
            ax_pl.text(vt + 0.032, y, f"{vt:.2f}", fontsize=6.7, va="center", ha="left", fontweight="bold", color=INK)

    ax_pl.set_xlim(0.0, 0.90)
    ax_pl.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_pl.set_ylim(-0.55, len(layouts) - 0.45)
    ax_pl.set_yticks(ys)
    ax_pl.set_yticklabels([])
    ax_pl.set_xlabel("Native planning (ms / tick)", fontsize=7.5)
    ax_pl.set_title("(c) Native motion planning", loc="left", fontsize=8.3, fontweight="bold")

    handles = [
        Line2D([0], [0], color=c_cpu, lw=1.25, ls="-", marker="o", ms=4.5, mfc=c_cpu, mec="white", label="CPU (2 threads): median → P95"),
        Line2D([0], [0], color=c_gpu, lw=1.25, ls="--", marker="s", ms=4.3, mfc=c_gpu, mec="white", label="RTX 4090 CUDA: median → P95"),
        Line2D([0], [0], color="none", marker="o", ms=4.6, mfc=INK, mec="white", label="PIBT"),
        Line2D([0], [0], color="none", marker="o", ms=4.6, mfc="white", mec=INK, mew=1.0, label="TG-PIBT"),
        Line2D([0], [0], color="none", marker="P", ms=5.0, mfc="#D55E00", mec="white", label="RHCR-PP (6Z & Kiva only; — not timed)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005),
               ncol=3, fontsize=6.9, columnspacing=1.0, handlelength=1.8, frameon=False)

    save_figure(fig, "fig12_wcs_compute_budget", save_svg=True)


if __name__ == "__main__":
    main()
