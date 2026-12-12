"""Fig. 3: Matched-rank 2x2 mechanistic ablation (T2/F2, 15 locked seeds) — Option A Interaction Slope Plot (164 x 80 mm).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style_rmfs import (
    EV, INK, MUTED, apply_style, figsize_mm, clean_axes, save_figure,
)


def main():
    apply_style()
    df = pd.read_csv(EV / "locked" / "mechanistic_effects.csv")
    st_df = pd.read_csv(EV / "locked" / "stats_tables.csv")

    planners = ["PIBT", "TG-PIBT"]
    cols = [
        ("W-RMFS-6Z", "R1-R6", "6Z Short shocks (R1–R6)", "pick"),
        ("W-RMFS-6Z", "L1-ContinuousWaves", "6Z Continuous waves (L1)", "bank"),
        ("W-Kiva-Asym", "L1-ContinuousWaves", "Kiva Continuous waves (L1)", "bank"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=figsize_mm(164.0, 82.0), sharex=True)
    plt.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.22, wspace=0.25, hspace=0.26)

    c_off = "#64748B"  # Slate gray: Bank guard OFF
    c_on = "#007F70"   # Editorial teal: Bank guard ON

    # Compute shared y-limits per column so both planners compare directly
    col_ylims = []
    for layout, reg, _, _ in cols:
        vals = []
        for pl in planners:
            r = df[(df["layout"] == layout) & (df["planner"] == pl) & (df["regime"] == reg) & (df["metric"] == "mean_o2d")].iloc[0]
            vals.extend([r["imm"], r["pick_only"], r["bank_only"], r["both"]])
        lo, hi = min(vals), max(vals)
        pad = 0.16 * (hi - lo)
        col_ylims.append((max(0, lo - pad * 1.45), hi + pad * 1.15))

    panel_idx = 0
    for ri, pl in enumerate(planners):
        for ci, (layout, reg, col_title, focus) in enumerate(cols):
            ax = axes[ri, ci]
            clean_axes(ax, grid_axis="y")
            sub = df[(df["layout"] == layout) & (df["planner"] == pl) & (df["regime"] == reg) & (df["metric"] == "mean_o2d")].iloc[0]

            imm, pick_only, bank_only, both = float(sub["imm"]), float(sub["pick_only"]), float(sub["bank_only"]), float(sub["both"])

            # Bank OFF line: Imm -> Pick-Only
            ax.plot([0, 1], [imm, pick_only], color=c_off, ls="--", lw=1.15, zorder=2)
            ax.scatter([0], [imm], color=c_off, marker="x", s=28, linewidths=1.3, zorder=4)
            ax.scatter([1], [pick_only], color=c_off, marker="s", s=24, edgecolors="white", linewidths=0.45, zorder=4)

            # Bank ON line: Bank-Only -> Dual
            ax.plot([0, 1], [bank_only, both], color=c_on, ls="-", lw=1.45, zorder=3)
            ax.scatter([0], [bank_only], color=c_on, marker="^", s=30, edgecolors="white", linewidths=0.45, zorder=5)
            ax.scatter([1], [both], color=c_on, marker="o", s=28, edgecolors="white", linewidths=0.45, zorder=5)

            ax.set_xlim(-0.22, 1.32)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Off", "On"])
            ax.set_ylim(*col_ylims[ci])

            # Direct conditional delta annotations verified from F2 stats_tables.csv
            if focus == "pick":
                # Dual - Bank-Only (slope of Bank ON line, clean bracket inside plot area)
                row_f2 = st_df[(st_df["family_id"] == "F2") & (st_df["layout"] == layout) &
                               (st_df["planner"] == pl) & (st_df["scene_or_pool"] == "R1-R6") &
                               (st_df["candidate"] == "PhaseCap-ranked") & (st_df["baseline"] == "BankCap-Only")].iloc[0]
                d = float(row_f2["mean_diff"])
                star = "*" if bool(row_f2["significant_improvement_both"]) else ""
                y_span = col_ylims[ci][1] - col_ylims[ci][0]
                y_txt = max(col_ylims[ci][0] + 0.06 * y_span, min(bank_only, both) - 0.11 * y_span)
                ax.annotate(f"{d:+.1f}{star}", xy=(1.0, both),
                            xytext=(0.55, y_txt),
                            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=c_on,
                            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=c_on))
            else:
                # Dual - Pick-Only (vertical drop at Pickup = On)
                row_f2 = st_df[(st_df["family_id"] == "F2") & (st_df["layout"] == layout) &
                               (st_df["planner"] == pl) & (st_df["scene_or_pool"] == "L1-ContinuousWaves") &
                               (st_df["candidate"] == "PhaseCap-ranked") & (st_df["baseline"] == "PickCap-Only")].iloc[0]
                d = float(row_f2["mean_diff"])
                star = "*" if bool(row_f2["significant_improvement_both"]) else ""
                ax.annotate("", xy=(1.08, both), xytext=(1.08, pick_only),
                            arrowprops=dict(arrowstyle="<->", lw=0.85, color="#0072B2"))
                ax.text(1.12, 0.5 * (pick_only + both), f"{d:+.0f}{star}",
                        ha="left", va="center", fontsize=7.4, fontweight="bold", color="#0072B2")

            tag = chr(ord("a") + panel_idx)
            panel_idx += 1
            if ri == 0:
                ax.set_title(f"({tag}) {col_title}", loc="left", fontsize=8.5, fontweight="bold")
            else:
                ax.set_title(f"({tag})", loc="left", fontsize=8.5, fontweight="bold", pad=2.5)
            if ci == 0:
                ax.set_ylabel(f"{pl}\nMean O2D (ticks)")
            if ri == 1:
                ax.set_xlabel("Pickup guard")

    handles = [
        Line2D([0], [0], color=c_off, ls="--", lw=1.15, marker="x", ms=5.0, label="Bank off: Immediate → Pick-Only"),
        Line2D([0], [0], color=c_off, ls="None", marker="s", ms=4.5, mfc=c_off, mec="white", label="Pick-Only"),
        Line2D([0], [0], color=c_on, ls="-", lw=1.45, marker="^", ms=5.0, mfc=c_on, mec="white", label="Bank on: Bank-Only → Dual"),
        Line2D([0], [0], color=c_on, ls="None", marker="o", ms=4.8, mfc=c_on, mec="white", label="Dual (PhaseCap-ranked)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.01),
               ncol=4, fontsize=7.3, columnspacing=1.1, handlelength=2.0, frameon=False)

    save_figure(fig, "fig3_mechanistic_ablation", save_svg=True)


if __name__ == "__main__":
    main()
