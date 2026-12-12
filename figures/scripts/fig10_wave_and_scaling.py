"""Fig. 10: Regime-dependent tuning mismatch — S4a Wave interval (6Z) & S4b 12Z bank-cap multiplier (360 AMRs) (164 x 88 mm).
2x4 regime-split small-multiples (Left 2x2: S4a Wave Short vs L1 + right-margin waveless references; Right 2x2: S4b 12Z Short vs L1).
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
    df_a = pd.read_csv(EV / "sensitivity" / "s4a_wave_vs_waveless.csv")
    df_b = pd.read_csv(EV / "sensitivity" / "s4b_12z_scaling.csv")

    planners = ["PIBT", "TG-PIBT"]
    short_regs = ["R1-Steady", "R2-SingleSurge", "R3-HotspotShift", "R4-RotatingWaves",
                  "R5-CorrelatedCorridor", "R6-HeteroSurge"]
    waves = [60, 120, 180, 300]
    mults = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    refs = ["CONWIP", "ZoneCap", "AdaptiveDwell-PhaseCap", "FlowGate-ResMP"]

    def get_s4a(pl, is_l1):
        sub = df_a[df_a["planner"] == pl]
        if is_l1:
            sub = sub[sub["regime"] == "L1-ContinuousWaves"]
            w_ser = sub[sub["method"] == "Wave-Batch"].set_index("wave")["mean_o2d"].reindex(waves)
            ref_vals = {m: float(sub[sub["method"] == m]["mean_o2d"].iloc[0]) for m in refs}
        else:
            sub = sub[sub["regime"].isin(short_regs)]
            w_ser = sub[sub["method"] == "Wave-Batch"].groupby("wave")["mean_o2d"].mean().reindex(waves)
            ref_vals = {m: float(sub[sub["method"] == m]["mean_o2d"].mean()) for m in refs}
        return w_ser, ref_vals

    def get_s4b(pl, is_l1):
        sub = df_b[df_b["planner"] == pl]
        if is_l1:
            sub = sub[sub["regime"] == "L1-ContinuousWaves"]
            return sub.set_index("cap_mult")["mean_o2d"].reindex(mults)
        sub = sub[sub["regime"].isin(short_regs)]
        return sub.groupby("cap_mult")["mean_o2d"].mean().reindex(mults)

    fig = plt.figure(figsize=figsize_mm(164.0, 90.0))
    outer = fig.add_gridspec(1, 2, wspace=0.22, top=0.87, bottom=0.19, left=0.085, right=0.985)
    gs_l = outer[0].subgridspec(2, 2, wspace=0.32, hspace=0.30)
    gs_r = outer[1].subgridspec(2, 2, wspace=0.32, hspace=0.30)

    # Panel group banners
    fig.text(0.28, 0.945, "(a) S4a: Wave-Batch interval vs. waveless (6Z)", ha="center", va="center", fontsize=8.6, fontweight="bold")
    fig.text(0.77, 0.945, "(b) S4b: Bank-cap multiplier (12Z · 360 AMRs)", ha="center", va="center", fontsize=8.6, fontweight="bold")

    for ri, pl in enumerate(planners):
        # --- Left 2x2: S4a Wave vs Waveless ---
        for ci, (is_l1, col_lbl) in enumerate([(False, "Short (R1–R6)"), (True, "L1 Waves")]):
            ax = fig.add_subplot(gs_l[ri, ci])
            clean_axes(ax, grid_axis="y")
            w_ser, ref_vals = get_s4a(pl, is_l1)
            xw = np.array(waves, dtype=float)
            yw = w_ser.to_numpy()
            st_w = METHOD_STYLE["Wave-Batch"]
            ax.plot(xw, yw, color=st_w["color"], ls=st_w["ls"], lw=1.25, marker=st_w["marker"],
                    ms=4.0, mfc=st_w["color"], mec="white", mew=0.4, zorder=3)
            # Highlight sampled minimum with crisp black open diamond and clean leader callout
            imin = int(np.argmin(yw))
            ax.scatter([xw[imin]], [yw[imin]], facecolor="none", edgecolor=INK, marker="D", s=46, linewidths=1.0, zorder=5)
            all_v = list(yw) + list(ref_vals.values())
            lo, hi = min(all_v), max(all_v)
            span_a = hi - lo
            ax.set_ylim(max(0, lo - 0.16 * span_a), hi + 0.24 * span_a)
            if imin == 0:
                tx, ty, va_t = xw[imin] + 55, yw[imin] - 0.06 * span_a, "top"
            else:
                tx, ty, va_t = xw[imin], yw[imin] + 0.14 * span_a, "bottom"
            ax.annotate(f"W={int(xw[imin])}", xy=(xw[imin], yw[imin]),
                        xytext=(tx, ty), ha="center", va=va_t, fontsize=6.6, fontweight="bold", color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.45, color=INK, shrinkA=1, shrinkB=3))

            # Right-margin waveless reference rail cleanly separated by vertical dashed divider
            ax.axvline(335, color="#CBD5E1", lw=0.6, ls="--", zorder=1)
            ref_x = [358, 376, 394, 412]
            for rx, m in zip(ref_x, refs):
                ms = METHOD_STYLE[m]
                ax.scatter([rx], [ref_vals[m]], color=ms["color"], marker=ms["marker"], s=24,
                           edgecolors="white", linewidths=0.4, zorder=4)

            ax.set_xlim(40, 428)
            ax.set_xticks([60, 120, 180, 300, 385])
            ax.set_xticklabels(["60", "120", "180", "300", "WL"], fontsize=6.4)
            if ri == 0:
                ax.set_title(col_lbl, fontsize=8.0, fontweight="bold", pad=3.0)
            if ci == 0:
                ax.set_ylabel(f"{pl}\nO2D (ticks)", fontsize=7.8)
            if ri == 1:
                ax.set_xlabel("Wave $W$ (ticks) / Waveless", fontsize=7.1)

        # --- Right 2x2: S4b 12Z Bank-Cap Multiplier ---
        for ci, (is_l1, col_lbl) in enumerate([(False, "Short (R1–R6)"), (True, "L1 Waves")]):
            ax = fig.add_subplot(gs_r[ri, ci])
            clean_axes(ax, grid_axis="y")
            m_ser = get_s4b(pl, is_l1)
            xm = np.array(mults, dtype=float)
            ym = m_ser.to_numpy()
            # Vertical reference guides at 1.0 (unscaled) and 1.5 (12/8 fan-in ratio)
            ax.axvline(1.0, color="#CBD5E1", lw=0.65, ls=":", zorder=1)
            ax.axvline(1.5, color="#94A3B8", lw=0.65, ls="--", zorder=1)
            st_a = METHOD_STYLE["AdaptiveDwell-PhaseCap"]
            ax.plot(xm, ym, color=st_a["color"], ls="-", lw=1.3, marker=st_a["marker"],
                    ms=4.0, mfc=st_a["color"], mec="white", mew=0.4, zorder=3)
            imin = int(np.argmin(ym))
            ax.scatter([xm[imin]], [ym[imin]], facecolor="none", edgecolor=INK, marker="D", s=46, linewidths=1.0, zorder=5)
            lo, hi = float(ym.min()), float(ym.max())
            span = max(hi - lo, 25.0)
            ax.set_ylim(lo - 0.30 * span, hi + 0.38 * span)
            tx_m = xm[imin] - (0.18 if xm[imin] > 1.8 else 0.0)
            ax.annotate(f"m={xm[imin]:.2f}", xy=(xm[imin], ym[imin]),
                        xytext=(tx_m, ym[imin] + 0.24 * span),
                        ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.45, color=INK, shrinkA=1, shrinkB=3))

            ax.set_xlim(0.65, 2.12)
            ax.set_xticks([0.75, 1.0, 1.25, 1.5, 2.0])
            ax.set_xticklabels(["0.75", "1.0", "1.25", "1.5", "2.0"], fontsize=6.3)
            if ri == 0:
                ax.set_title(col_lbl, fontsize=8.0, fontweight="bold", pad=3.0)
            if ri == 1:
                ax.set_xlabel("Multiplier $m$", fontsize=7.4)

    handles = [
        Line2D([0], [0], color=METHOD_STYLE["Wave-Batch"]["color"], ls=METHOD_STYLE["Wave-Batch"]["ls"], lw=1.2, marker="v", ms=4.5, mfc=METHOD_STYLE["Wave-Batch"]["color"], mec="white", label="Wave-Batch"),
        Line2D([0], [0], color="none", marker="D", ms=4.5, mfc=METHOD_STYLE["CONWIP"]["color"], mec="white", label="WL: CONWIP"),
        Line2D([0], [0], color="none", marker="s", ms=4.5, mfc=METHOD_STYLE["ZoneCap"]["color"], mec="white", label="WL: ZoneCap"),
        Line2D([0], [0], color=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], lw=1.2, marker="^", ms=4.8, mfc=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], mec="white", label="AD (WL & S4b)"),
        Line2D([0], [0], color="none", marker="o", ms=4.5, mfc=METHOD_STYLE["FlowGate-ResMP"]["color"], mec="white", label="WL: ResMP"),
        Line2D([0], [0], color="none", marker="D", ms=5.0, mfc="none", mec=INK, mew=1.0, label="Sampled min"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005),
               ncol=6, fontsize=6.9, columnspacing=0.8, handlelength=1.6, frameon=False)

    save_figure(fig, "fig10_wave_and_scaling", save_svg=True)


if __name__ == "__main__":
    main()
