"""Fig. 11: Power of Two Choices (S3) & Proposition 5 Economic Switching-Cost Regimes (6Z L2, AD family) (164 x 96 mm).
Row-aligned left dot panels (O2D & Rebind %) + right exact horizontal optimal-regime strips over rho_sw in [0, 400].
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from style_rmfs import (
    EV, INK, MUTED, GRID, apply_style, figsize_mm, clean_axes, save_figure,
)


def compute_exact_envelope(rows_df, rho_max=400.0):
    """Exact piecewise-linear lower envelope of J_j(rho) = A_j + rho * r_j on [0, rho_max]."""
    # Extract (k, A, r) sorted by descending r (so at rho=0 smallest A wins, as rho rises smaller r wins)
    lines = []
    for _, row in rows_df.iterrows():
        lines.append((str(row["k"]), float(row["mean_o2d"]), float(row["rebind_pct"]) / 100.0))

    # Candidate breakpoints: 0, rho_max, and all pairwise intersections inside (0, rho_max)
    pts = {0.0, rho_max}
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            ki, ai, ri = lines[i]
            kj, aj, rj = lines[j]
            if abs(ri - rj) > 1e-12:
                x = (aj - ai) / (ri - rj)
                if 0.0 < x < rho_max:
                    pts.add(x)
    xs = sorted(pts)
    segs = []
    for a, b in zip(xs[:-1], xs[1:]):
        mid = 0.5 * (a + b)
        best_k = min(lines, key=lambda t: t[1] + mid * t[2])[0]
        if segs and segs[-1][2] == best_k:
            segs[-1] = (segs[-1][0], b, best_k)
        else:
            segs.append((a, b, best_k))
    return segs


def main():
    apply_style()
    df = pd.read_csv(EV / "sensitivity" / "s3_flexibility_concentration.csv")
    df = df[(df["regime"] == "L2-StationDegradation") &
            (df["method"].isin([
                "AdaptiveDwell-PhaseCap", "Elastic2-AdaptiveDwell",
                "Elastic3-AdaptiveDwell", "ElasticAll-AdaptiveDwell",
            ]))].copy()
    k_map = {
        "AdaptiveDwell-PhaseCap": "1",
        "Elastic2-AdaptiveDwell": "2",
        "Elastic3-AdaptiveDwell": "3",
        "ElasticAll-AdaptiveDwell": "All",
    }
    df["k"] = df["method"].map(k_map)

    planners = ["PIBT", "TG-PIBT"]
    phots = [0.20, 0.40, 0.65, 0.85]
    k_order = ["1", "2", "3", "All"]

    # Local consistent encoding strictly matching STYLE_GUIDE.md
    k_style = {
        "1":   {"label": "Fixed (k=1)", "color": "#94A3B8", "seg_fc": "#E2E8F0", "hatch": None, "marker": "s", "txt": INK},
        "2":   {"label": "Two-choice (k=2)", "color": "#007F70", "seg_fc": "#007F70", "hatch": "///", "marker": "^", "txt": "white"},
        "3":   {"label": "Three-choice (k=3)", "color": "#577B95", "seg_fc": "#577B95", "hatch": None, "marker": "D", "txt": "white"},
        "All": {"label": "All-bank (k=All)", "color": "#193A56", "seg_fc": "#193A56", "hatch": None, "marker": "o", "txt": "white"},
    }

    fig = plt.figure(figsize=figsize_mm(164.0, 104.0))
    outer = fig.add_gridspec(2, 1, hspace=0.30, top=0.91, bottom=0.205, left=0.10, right=0.985)

    for pi, pl in enumerate(planners):
        sub_gs = outer[pi].subgridspec(1, 3, width_ratios=[1.05, 0.85, 2.25], wspace=0.15)
        ax_o2d = fig.add_subplot(sub_gs[0, 0])
        ax_reb = fig.add_subplot(sub_gs[0, 1])
        ax_reg = fig.add_subplot(sub_gs[0, 2])

        ys = np.arange(len(phots))[::-1]
        clean_axes(ax_o2d, grid_axis="x")
        clean_axes(ax_reb, grid_axis="x")
        clean_axes(ax_reg, grid_axis="x")

        offsets = {"1": 0.31, "2": 0.11, "3": -0.11, "All": -0.31}
        for yi, ph in enumerate(phots):
            y = ys[yi]
            sub = df[(df["planner"] == pl) & (np.isclose(df["p_hot"], ph))]

            # Left panel 1: O2D dots
            for k in k_order:
                r = sub[sub["k"] == k].iloc[0]
                ks = k_style[k]
                ax_o2d.scatter([float(r["mean_o2d"])], [y + offsets[k]], color=ks["color"],
                               marker=ks["marker"], s=20, edgecolors="white", linewidths=0.35, zorder=4)
                ax_reb.scatter([float(r["rebind_pct"])], [y + offsets[k]], color=ks["color"],
                               marker=ks["marker"], s=20, edgecolors="white", linewidths=0.35, zorder=4)

            if yi > 0:
                for ax in (ax_o2d, ax_reb, ax_reg):
                    ax.axhline(y + 0.5, color="#E2E8F0", lw=0.5, zorder=0)

            # Right panel: Exact horizontal optimal-regime strip over rho_sw in [0, 400]
            segs = compute_exact_envelope(sub, rho_max=400.0)
            bar_h = 0.50
            for a, b, bk in segs:
                ks = k_style[bk]
                w = b - a
                ax_reg.barh(y, w, left=a, height=bar_h, color=ks["seg_fc"],
                            edgecolor="white", lw=0.6, hatch=ks["hatch"], zorder=2)
                # Label segment cleanly inside with solid pill over hatching so hatching never cuts text
                seg_lbl = "All" if bk == "All" else ("$k{=}2$" if bk == "2" else "Fixed")
                if bk == "2":
                    bbox_kw = dict(boxstyle="round,pad=0.14", fc="white", ec="#007F70", lw=0.45)
                    txt_c = "#005E53"
                else:
                    bbox_kw = None
                    txt_c = ks["txt"]
                if w >= 42:
                    ax_reg.text(0.5 * (a + b), y, seg_lbl, ha="center", va="center",
                                fontsize=6.7, fontweight="bold", color=txt_c, bbox=bbox_kw, zorder=5)
                elif w >= 20:
                    ax_reg.text(0.5 * (a + b), y, seg_lbl, ha="center", va="center",
                                fontsize=5.9, fontweight="bold", color=txt_c, bbox=bbox_kw, zorder=5)
                elif bk == "All" and w < 20:
                    # Short All bar at TG p_hot=0.20 (width 10.5): crisp exterior callout below-left
                    ax_reg.annotate("All", xy=(0.5 * (a + b), y - 0.24), xytext=(18, y - 0.36),
                                    fontsize=5.8, fontweight="bold", color="#193A56", va="top", ha="left",
                                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#193A56"))

            # Exact switching-cost crossing callouts (only interior transitions!)
            crossings = [b for (a, b, _) in segs[:-1]]
            for ci_x, cx in enumerate(crossings):
                ax_reg.plot([cx, cx], [y - 0.30, y + 0.30], color=INK, lw=0.9, zorder=5)
                # Alternate slightly up/down if two crossings are close
                dy_txt = 0.33 if (ci_x % 2 == 0 or len(crossings) == 1) else 0.33
                ha_t = "left" if cx < 25 else ("right" if cx > 375 else "center")
                ax_reg.text(cx, y + dy_txt, f"{cx:.1f}", ha=ha_t, va="bottom",
                            fontsize=6.4, fontweight="bold", color=INK, zorder=6)

        for ax in (ax_o2d, ax_reb, ax_reg):
            ax.set_ylim(-0.55, len(phots) - 0.32)

        ax_o2d.set_yticks(ys)
        ax_o2d.set_yticklabels([f"$p_{{\\mathrm{{hot}}}}$={p:.2f}" for p in phots], fontsize=7.4)
        ax_o2d.set_xlim(50, 515)
        ax_o2d.set_xticks([100, 300, 500])

        ax_reb.set_yticks([])
        ax_reb.set_xlim(-5, 92)
        ax_reb.set_xticks([0, 40, 80])

        ax_reg.set_yticks([])
        ax_reg.set_xlim(0, 400)
        ax_reg.set_xticks([0, 100, 200, 300, 400])

        ax_o2d.text(-0.42, 0.50, pl, transform=ax_o2d.transAxes, rotation=90,
                    ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)

        if pi == 0:
            ax_o2d.set_title("(a) Mean O2D", loc="left", fontsize=8.2, fontweight="bold")
            ax_reb.set_title("(b) Reassignment %", loc="left", fontsize=8.2, fontweight="bold")
            ax_reg.set_title("(c) Cost-minimizing policy over $\\rho \\in [0, 400]$ (Prop. 5)",
                             loc="left", fontsize=8.2, fontweight="bold")
        else:
            ax_o2d.set_xlabel("O2D (ticks)", fontsize=7.6)
            ax_reb.set_xlabel("Reassignment rate (%)", fontsize=7.5)
            ax_reg.set_xlabel("Normalized reassignment cost $\\rho = c_{\\mathrm{sw}} / c_{\\mathrm{d}}$ (tick-equivalents / reassignment)", fontsize=7.4)

    handles = [
        Line2D([0], [0], color="none", marker="s", ms=5.0, mfc="#94A3B8", mec="white", label="Fixed ($k=1$)"),
        Line2D([0], [0], color="none", marker="^", ms=5.2, mfc="#007F70", mec="white", label="Two-choice ($k=2$)"),
        Line2D([0], [0], color="none", marker="D", ms=4.8, mfc="#577B95", mec="white", label="Three-choice ($k=3$, L2 dominated)"),
        Line2D([0], [0], color="none", marker="o", ms=5.0, mfc="#193A56", mec="white", label="All-bank ($k=\\mathrm{All}$)"),
        mpatches.Patch(facecolor="#007F70", edgecolor="white", hatch="///", label="$k=2$ optimal band"),
        mpatches.Patch(facecolor="#193A56", edgecolor="white", label="All-bank optimal"),
        mpatches.Patch(facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.4, label="Fixed optimal"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005),
               ncol=4, fontsize=6.9, columnspacing=0.9, handlelength=1.2, frameon=False)

    save_figure(fig, "fig11_flexibility_frontier", save_svg=True)


if __name__ == "__main__":
    main()
