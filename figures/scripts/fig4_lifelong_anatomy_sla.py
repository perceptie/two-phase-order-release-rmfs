"""Fig. 4: 6Z L1 lifelong pipeline occupancy (6x300-tick windows), fleet time decomposition & OTDR@450 (164 x 104 mm).
Row-aligned 6-window stacked bars + 100% 4-segment utilization bars + Cleveland OTDR dot rail.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from style_rmfs import (
    EV, INK, MUTED, GRID, METHOD_STYLE, apply_style, figsize_mm, save_figure,
)


def main():
    apply_style()
    pw = pd.read_csv(EV / "locked" / "phase_windows_per_run.csv")
    ut = pd.read_csv(EV / "locked" / "utilization_summary.csv")
    ot = pd.read_csv(EV / "locked" / "otdr_sla_summary.csv")

    methods = [
        "Imm+FlowTA", "Wave-Batch", "CONWIP", "WLC-Norm",
        "ZoneCap", "AdaptiveDwell-PhaseCap", "FlowGate-ResMP", "Elastic2-ResMP",
    ]
    planners = ["PIBT", "TG-PIBT"]

    # Aggregate 6Z L1 phase windows properly: average across checkpoints within seed first, then across 20 seeds
    pw6 = pw[(pw["layout"] == "W-RMFS-6Z") & (pw["regime"] == "L1-ContinuousWaves") & (pw["method"].isin(methods))]
    pw_seed = pw6.groupby(["planner", "method", "seed", "start"], as_index=False)[["pending", "pre_pick", "loaded"]].mean()
    pw_mean = pw_seed.groupby(["planner", "method", "start"], as_index=False)[["pending", "pre_pick", "loaded"]].mean()

    ut6 = ut[(ut["suite"] == "T3") & (ut["layout"] == "W-RMFS-6Z") & (ut["regime"] == "L1-ContinuousWaves")]
    ot6 = ot[(ot["suite"] == "T3") & (ot["layout"] == "W-RMFS-6Z") & (ot["regime"] == "L1-ContinuousWaves")]

    # Build crisp 2-row-group x 3-column layout
    fig = plt.figure(figsize=figsize_mm(164.0, 110.0))
    outer = fig.add_gridspec(2, 1, hspace=0.22, top=0.91, bottom=0.17, left=0.11, right=0.985)

    # Colors & hatches for grayscale survivability
    c_Q, c_P, c_L = "#CBD5E1", "#64748B", "#1E293B"
    util_cols = [
        ("robot_move_ratio", "Move", "#334155", None),
        ("robot_wait_ratio", "Wait (congest.)", "#D55E00", "///"),
        ("robot_service_ratio", "Service", "#007F70", None),
        ("robot_idle_ratio", "Idle", "#F1F5F9", None),
    ]

    starts = [0, 300, 600, 900, 1200, 1500]
    y_max_occ = 1750.0

    for pi, pl in enumerate(planners):
        sub_gs = outer[pi].subgridspec(1, 3, width_ratios=[2.35, 1.12, 0.98], wspace=0.16)
        ax_occ = fig.add_subplot(sub_gs[0, 0])
        ax_ut = fig.add_subplot(sub_gs[0, 1])
        ax_ot = fig.add_subplot(sub_gs[0, 2])

        n_m = len(methods)
        y_pos = np.arange(n_m)[::-1]  # top to bottom

        # --- Column 1: 6-window stacked mini-bars per method row ---
        # Allocate horizontal slot per window; each method gets a row strip of height 0.72 scaled to [0, y_max_occ]
        bar_h_scale = 0.78 / y_max_occ
        bar_w = 0.68
        for mi, meth in enumerate(methods):
            yb = y_pos[mi] - 0.38
            # Faint row baseline
            ax_occ.plot([-0.5, 5.5], [yb, yb], color="#CBD5E1", lw=0.45, zorder=1)
            sub_m = pw_mean[(pw_mean["planner"] == pl) & (pw_mean["method"] == meth)].set_index("start")
            for wi, s in enumerate(starts):
                q = float(sub_m.loc[s, "pending"])
                p = float(sub_m.loc[s, "pre_pick"])
                l = float(sub_m.loc[s, "loaded"])
                hq, hp, hl = q * bar_h_scale, p * bar_h_scale, l * bar_h_scale
                ax_occ.bar(wi, hq, width=bar_w, bottom=yb, color=c_Q, edgecolor="white", lw=0.2, zorder=2)
                ax_occ.bar(wi, hp, width=bar_w, bottom=yb + hq, color=c_P, edgecolor="white", lw=0.2, hatch="///", zorder=2)
                ax_occ.bar(wi, hl, width=bar_w, bottom=yb + hq + hp, color=c_L, edgecolor="white", lw=0.2, zorder=2)
            # Annotate two decisive final-window peaks (Immediate P & CONWIP Q)
            last = sub_m.loc[1500]
            if meth == "Imm+FlowTA":
                ax_occ.text(5.45, yb + 0.36, f"P={last['pre_pick']:.0f}", fontsize=6.6, va="center", ha="left", color=INK, fontweight="bold")
            elif meth == "CONWIP":
                ax_occ.text(5.45, yb + 0.36, f"Q={last['pending']:.0f}", fontsize=6.6, va="center", ha="left", color="#AF7300", fontweight="bold")

        ax_occ.set_xlim(-0.55, 6.75)
        ax_occ.set_ylim(-0.6, n_m - 0.35)
        ax_occ.set_yticks(y_pos)
        ax_occ.set_yticklabels([METHOD_STYLE[m]["short"] for m in methods], fontsize=7.6)
        ax_occ.set_xticks(range(6))
        ax_occ.set_xticklabels(["W1", "W2", "W3", "W4", "W5", "W6"] if pi == 1 else [""]*6, fontsize=7.2)
        ax_occ.spines["top"].set_visible(False)
        ax_occ.spines["right"].set_visible(False)
        ax_occ.spines["left"].set_visible(False)
        ax_occ.tick_params(axis="y", length=0)
        if pi == 0:
            ax_occ.set_title("(a) Pipeline occupancy (W1–W6, scale 0–1,750)", loc="left", fontsize=8.1, fontweight="bold")
        else:
            ax_occ.set_xlabel("300-tick window (W1: [0,300) ... W6: [1500,1800))", fontsize=7.4)
        # Planner group banner on far left
        ax_occ.text(-0.20, 0.50, pl, transform=ax_occ.transAxes, rotation=90,
                    ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)

        # --- Column 2: 100% 4-segment fleet utilization horizontal bars ---
        for mi, meth in enumerate(methods):
            row = ut6[(ut6["planner"] == pl) & (ut6["method"] == meth)].iloc[0]
            left_x = 0.0
            for col_k, _, col_hex, ht in util_cols:
                val = 100.0 * float(row[col_k])
                ax_ut.barh(y_pos[mi], val, left=left_x, height=0.58, color=col_hex,
                           edgecolor="#475569" if col_k == "robot_idle_ratio" else "white",
                           lw=0.4, hatch=ht, zorder=2)
                left_x += val
        ax_ut.set_xlim(0, 100)
        ax_ut.set_ylim(-0.6, n_m - 0.35)
        ax_ut.set_yticks([])
        ax_ut.set_xticks([0, 50, 100])
        ax_ut.set_xticklabels(["0%", "50%", "100%"] if pi == 1 else ["", "", ""], fontsize=7.0)
        ax_ut.spines["top"].set_visible(False)
        ax_ut.spines["right"].set_visible(False)
        ax_ut.spines["left"].set_visible(False)
        if pi == 0:
            ax_ut.set_title("(b) Fleet time split", loc="left", fontsize=8.2, fontweight="bold")
        else:
            ax_ut.set_xlabel("Fleet share (%)", fontsize=7.8)

        # --- Column 3: Cleveland OTDR@450 dot rail ---
        ax_ot.grid(True, axis="x", color=GRID, lw=0.4, zorder=0)
        ax_ot.set_axisbelow(True)
        for mi, meth in enumerate(methods):
            row = ot6[(ot6["planner"] == pl) & (ot6["method"] == meth)].iloc[0]
            val = 100.0 * float(row["otdr_450"])
            st = METHOD_STYLE[meth]
            ax_ot.plot([0, val], [y_pos[mi], y_pos[mi]], color="#CBD5E1", lw=1.0, zorder=1)
            if st["marker"] == "x":
                ax_ot.scatter([val], [y_pos[mi]], color=st["color"], marker="x", s=26, linewidths=1.2, zorder=3)
            else:
                ax_ot.scatter([val], [y_pos[mi]], color=st["color"], marker=st["marker"],
                              s=26, edgecolors="white", linewidths=0.4, zorder=3)
            ax_ot.text(val + 5.0, y_pos[mi], f"{val:.1f}%", fontsize=6.8,
                       va="center", ha="left", color=INK, fontweight="bold" if meth == "Elastic2-ResMP" else "normal")
        ax_ot.set_xlim(0, 134)
        ax_ot.set_ylim(-0.6, n_m - 0.35)
        ax_ot.set_yticks([])
        ax_ot.set_xticks([0, 50, 100])
        ax_ot.set_xticklabels(["0%", "50%", "100%"] if pi == 1 else ["", "", ""], fontsize=7.0)
        ax_ot.spines["top"].set_visible(False)
        ax_ot.spines["right"].set_visible(False)
        ax_ot.spines["left"].set_visible(False)
        if pi == 0:
            ax_ot.set_title("(c) OTDR @ 450", loc="left", fontsize=8.2, fontweight="bold")
        else:
            ax_ot.set_xlabel("On-time (%)", fontsize=7.8)

    # Compact dual legend at very bottom
    h_occ = [
        mpatches.Patch(facecolor=c_Q, edgecolor="#64748B", lw=0.4, label="Pending $Q$"),
        mpatches.Patch(facecolor=c_P, edgecolor="white", hatch="///", label="Pre-pick $P$"),
        mpatches.Patch(facecolor=c_L, edgecolor="white", label="Loaded $L$"),
    ]
    h_ut = [
        mpatches.Patch(facecolor=c, edgecolor="#475569" if k == "robot_idle_ratio" else "white",
                       lw=0.4, hatch=ht, label=lbl)
        for k, lbl, c, ht in util_cols
    ]
    fig.legend(handles=h_occ + h_ut, loc="lower center", bbox_to_anchor=(0.54, 0.005),
               ncol=7, fontsize=7.0, columnspacing=0.85, handlelength=1.15, frameon=False)

    save_figure(fig, "fig4_lifelong_anatomy_sla", save_svg=True)


if __name__ == "__main__":
    main()
