"""Fig. 1: Blender 3D RMFS operational mechanism + paired L2 healthy-bank contagion trace (164 x 82 mm)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

from style_rmfs import (
    EV, FIG_DIR, FIG_SRC, INK, ZERO, METHOD_STYLE,
    apply_style, figsize_mm, clean_axes, save_figure,
)


def main():
    apply_style()

    # Load transparent-background Blender 3D render and composite onto pure white
    rgba = Image.open(FIG_SRC / "fig1_blender_render.png").convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    comp = Image.alpha_composite(white, rgba).convert("RGB")
    arr = np.asarray(comp)
    alpha = np.asarray(rgba)[:, :, 3]
    ys, xs = np.where(alpha > 10)
    pad = 28
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
    cropped = arr[y0:y1, x0:x1]

    # Load empirical L2 arrival-bin trace (6Z, PIBT, seed 80000, healthy5)
    df = pd.read_csv(EV / "diagnostics" / "l2_arrival_bins.csv")
    sub = df[(df["planner"] == "PIBT") & (df["origin_group"] == "healthy5") & (df["seed"] == 80000)]
    piv = sub.pivot_table(index=["method", "bin_start"], columns="regime", values="mean_o2d")
    piv["delta"] = piv["L2-StationDegradation"] - piv["L2-HealthyCounterfactual"]

    fig = plt.figure(figsize=figsize_mm(164.0, 82.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.22)

    # Panel (a): Blender 3D orthographic RMFS warehouse scene floating cleanly on white
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(cropped)
    ax0.set_axis_off()
    ax0.text(-0.02, 1.03, "(a)", transform=ax0.transAxes, fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    ax0.text(0.08, 1.03, "W-RMFS-6Z schematic (26 × 34; 77 shown / 160 AMRs)",
             transform=ax0.transAxes, fontsize=8.0, va="bottom", ha="left", color=INK)

    # Clean vector exterior callouts referencing exact visible 3D regions
    h_im, w_im = cropped.shape[:2]
    ax0.annotate("Slow bank 0 (4×)\n& apron queue",
                 xy=(0.35 * w_im, 0.85 * h_im), xytext=(0.00 * w_im, 0.91 * h_im),
                 fontsize=7.0, fontweight="bold", color="#D55E00", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#D55E00"))
    ax0.annotate("Backup bank 1\n($H_w$ guard)",
                 xy=(0.18 * w_im, 0.72 * h_im), xytext=(-0.03 * w_im, 0.33 * h_im),
                 fontsize=7.0, fontweight="bold", color="#0072B2", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#0072B2"))
    ax0.annotate("Pickup zone\n($X_z$ guard)",
                 xy=(0.55 * w_im, 0.73 * h_im), xytext=(0.74 * w_im, 0.88 * h_im),
                 fontsize=7.0, fontweight="bold", color="#007F70", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#007F70"))
    ax0.annotate("Healthy banks\n(north side)",
                 xy=(0.82 * w_im, 0.20 * h_im), xytext=(0.66 * w_im, 0.06 * h_im),
                 fontsize=6.9, color="#193A56", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.65, color="#193A56"))

    leg_patches = [
        mpatches.Patch(facecolor="#D55E00", edgecolor="#D55E00", alpha=0.85, label="Faulted bank 0 & queue"),
        mpatches.Patch(facecolor="#007F70", edgecolor="#007F70", alpha=0.80, label="Pickup reservation $X_z$"),
        mpatches.Patch(facecolor="#0072B2", edgecolor="#0072B2", alpha=0.80, label="Bank reservation $H_w$"),
    ]
    ax0.legend(handles=leg_patches, loc="upper center", bbox_to_anchor=(0.50, -0.02),
               ncol=2, fontsize=7.0, handlelength=1.1, handleheight=0.7,
               columnspacing=0.9, frameon=False, labelspacing=0.25)

    # Panel (b): Empirical contagion trace (ZoneCap vs AdaptiveDwell vs FlowGate-ResMP)
    ax1 = fig.add_subplot(gs[0, 1])
    clean_axes(ax1, grid_axis="y")
    ax1.text(-0.18, 1.03, "(b)", transform=ax1.transAxes, fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    ax1.text(-0.06, 1.03, "Healthy-bank extra delay (6Z, PIBT, seed 80000)",
             transform=ax1.transAxes, fontsize=8.4, va="bottom", ha="left", color=INK)

    # Gray shaded fault window [200, 700)
    ax1.axvspan(200, 700, color="#E2E8F0", alpha=0.65, zorder=0)
    ax1.text(450, 326, "Bank-0 slowdown\n[200, 700)", ha="center", va="top", fontsize=7.2, color="#475569")
    ax1.axhline(0, color=ZERO, lw=0.65, ls="--", zorder=1)

    for meth in ["ZoneCap", "AdaptiveDwell-PhaseCap", "FlowGate-ResMP"]:
        st = METHOD_STYLE[meth]
        s = piv.loc[meth, "delta"].sort_index()
        x = s.index.to_numpy() + 25.0
        y = s.to_numpy()
        ax1.plot(x, y, color=st["color"], ls=st["ls"], lw=st["lw"],
                 marker=st["marker"], ms=3.5, markevery=2, mfc=st["color"], mec="white", mew=0.4,
                 label=st["label"], zorder=3)

    # Non-overlapping exact peak callouts
    ax1.annotate("+285.5 [800, 850)", xy=(825, 285.45), xytext=(725, 314),
                 fontsize=7.2, color=METHOD_STYLE["ZoneCap"]["color"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", lw=0.65, color=METHOD_STYLE["ZoneCap"]["color"]))
    ax1.annotate("+106.0 [850, 900)", xy=(875, 105.98), xytext=(785, 146),
                 fontsize=7.2, color=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", lw=0.65, color=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"]))
    ax1.annotate("+51.9 [850, 900)", xy=(875, 51.94), xytext=(835, 6),
                 fontsize=7.0, color=METHOD_STYLE["FlowGate-ResMP"]["color"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", lw=0.65, color=METHOD_STYLE["FlowGate-ResMP"]["color"]))

    ax1.set_xlim(0, 1200)
    ax1.set_xticks([0, 200, 400, 600, 800, 1000, 1200])
    ax1.set_ylim(-15, 340)
    ax1.set_xlabel("Order arrival time (ticks, 50-tick bins)")
    ax1.set_ylabel("Extra O2D vs. healthy replay (ticks)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3,
               fontsize=7.1, columnspacing=0.8, handlelength=1.7, frameon=False)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.90, bottom=0.22)
    save_figure(fig, "fig1_problem_blender_trace", save_svg=True)


if __name__ == "__main__":
    main()
