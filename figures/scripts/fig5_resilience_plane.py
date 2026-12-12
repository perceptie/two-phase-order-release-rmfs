"""Fig. 5: Three-tier L2 fault-containment resilience plane across 6Z, 12Z, Kiva (164 x 98 mm).
2x3 directed scatter plane (Delta_0 vs Delta_H), ZoneCap -> ResMP -> E2R trajectory + CONWIP/WLC/AD + OTDR@450.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style_rmfs import (
    EV, INK, MUTED, ZERO, METHOD_STYLE, apply_style, figsize_mm, clean_axes, save_figure,
)


def main():
    apply_style()
    st_tab = pd.read_csv(EV / "locked" / "suite_tables.csv")
    ot_tab = pd.read_csv(EV / "locked" / "otdr_sla_summary.csv")

    planners = ["PIBT", "TG-PIBT"]
    layouts = [
        ("T3", "W-RMFS-6Z", "W-RMFS-6Z (20 seeds)", "AdaptiveDwell-PhaseCap"),
        ("T4", "W-RMFS-12Z", "W-RMFS-12Z (360 AMRs)", "GeoBank-AdaptiveDwell-PhaseCap"),
        ("T5", "W-Kiva-Asym", "W-Kiva-Asym (20 seeds)", "GeoBank-AdaptiveDwell-PhaseCap"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=figsize_mm(164.0, 102.0), sharex=True, sharey=True)
    plt.subplots_adjust(left=0.085, right=0.985, top=0.91, bottom=0.205, wspace=0.13, hspace=0.18)

    panel_i = 0
    for ri, pl in enumerate(planners):
        is_hollow = (pl == "TG-PIBT")
        for ci, (suite, lay, title, ad_meth) in enumerate(layouts):
            ax = axes[ri, ci]
            clean_axes(ax, grid_axis="both")
            ax.axhline(0, color=ZERO, lw=0.6, ls="--", zorder=1)
            ax.axvline(0, color=ZERO, lw=0.6, ls="--", zorder=1)

            sub = st_tab[(st_tab["suite"] == suite) & (st_tab["layout"] == lay) &
                         (st_tab["planner"] == pl) & (st_tab["regime"] == "L2-StationDegradation")].set_index("method")
            ot_sub = ot_tab[(ot_tab["suite"] == suite) & (ot_tab["layout"] == lay) &
                            (ot_tab["planner"] == pl) & (ot_tab["regime"] == "L2-StationDegradation")].set_index("method")

            plot_meths = ["CONWIP", "ZoneCap", ad_meth, "FlowGate-ResMP", "Elastic2-ResMP"]
            if lay == "W-RMFS-6Z":
                plot_meths.insert(1, "WLC-Norm")

            coords = {}
            for m in plot_meths:
                if m not in sub.index:
                    continue
                x = float(sub.loc[m, "l2_bank0_net_delay"])
                y = float(sub.loc[m, "l2_healthy_contagion"])
                coords[m] = (x, y)
                ms = METHOD_STYLE[m]
                mfc = "white" if is_hollow else ms["color"]
                mec = ms["color"] if is_hollow else "white"
                mew = 1.15 if is_hollow else 0.55
                sz = 46 if m in (ad_meth, "Elastic2-ResMP") else 34
                ax.scatter([x], [y], color=ms["color"], facecolor=mfc, edgecolor=mec,
                           marker=ms["marker"], s=sz, linewidths=mew, zorder=4 if m != ad_meth else 3)

            # Directed transition arrows: ZoneCap -> ResMP -> E2R
            for src, dst, col in [("ZoneCap", "FlowGate-ResMP", "#475569"), ("FlowGate-ResMP", "Elastic2-ResMP", "#193A56")]:
                if src in coords and dst in coords:
                    ax.annotate("", xy=coords[dst], xytext=coords[src],
                                arrowprops=dict(arrowstyle="-|>", lw=0.95, color=col,
                                                shrinkA=4.5, shrinkB=5.0, connectionstyle="arc3,rad=0.05"),
                                zorder=2)

            # Clean non-overlapping micro labels for each point
            short_tag = {
                "CONWIP": "C", "WLC-Norm": "W", "ZoneCap": "Z",
                ad_meth: "A", "FlowGate-ResMP": "R", "Elastic2-ResMP": "E",
            }
            # Careful per-panel offsets with subtle leader lines where points cluster near zero
            for m, (x, y) in coords.items():
                dx, dy = 6, 4
                use_leader = False
                if m == "CONWIP":
                    dx, dy = (-15, -4) if lay == "W-Kiva-Asym" else (7, 5)
                elif m == "ZoneCap":
                    dx, dy = 7, -9
                elif m == "WLC-Norm":
                    dx, dy = (-14, 5) if y > 40 else (-16, 16)
                    use_leader = (y <= 40)
                elif m == "FlowGate-ResMP":
                    dx, dy = (7, 10) if y < 35 else (7, 5)
                    use_leader = (y < 35)
                elif m == ad_meth:
                    if lay == "W-RMFS-12Z" and pl == "PIBT":
                        dx, dy = 7, -10
                        use_leader = False
                    else:
                        dx, dy = (-16, 14) if y < 30 else (-12, 6)
                        use_leader = (y < 30)
                elif m == "Elastic2-ResMP":
                    dx, dy = 7, 6
                kw = dict(arrowprops=dict(arrowstyle="-", lw=0.45, color=METHOD_STYLE[m]["color"], shrinkA=1, shrinkB=2.5)) if use_leader else {}
                ax.annotate(short_tag[m], xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7.2, fontweight="bold", color=METHOD_STYLE[m]["color"], **kw)

            # Top-right compact OTDR@450 readout strip (Z / R / E)
            def fmt_ot(m):
                v = 100.0 * float(ot_sub.loc[m, "otdr_450"])
                if v >= 99.995:
                    return "100%"
                if v >= 99.0:
                    return f"{v:.2f}%"
                return f"{v:.1f}%"
            ot_txt = f"OTDR@450  Z:{fmt_ot('ZoneCap')}  R:{fmt_ot('FlowGate-ResMP')}  E:{fmt_ot('Elastic2-ResMP')}"
            ax.text(0.02, 0.96, ot_txt, transform=ax.transAxes, fontsize=6.8,
                    va="top", ha="left", color=INK,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.94))

            tag = chr(ord("a") + panel_i)
            panel_i += 1
            if ri == 0:
                ax.set_title(f"({tag}) {title}", loc="left", fontsize=8.3, fontweight="bold")
            else:
                ax.set_title(f"({tag})", loc="left", fontsize=8.3, fontweight="bold", pad=2.5)
            if ci == 0:
                ax.set_ylabel(f"{pl}\nHealthy contagion $\\Delta_{{\\mathrm{{H}}}}$ (ticks)")
            if ri == 1:
                ax.set_xlabel("Bank-0 net delay $\\Delta_0$ (ticks)")

            ax.set_xlim(-12, 328)
            ax.set_ylim(-18, 338)

    handles = [
        Line2D([0], [0], color="none", marker=METHOD_STYLE["CONWIP"]["marker"], ms=5.0, mfc=METHOD_STYLE["CONWIP"]["color"], mec="white", label="C: CONWIP"),
        Line2D([0], [0], color="none", marker=METHOD_STYLE["WLC-Norm"]["marker"], ms=5.2, mfc=METHOD_STYLE["WLC-Norm"]["color"], mec="white", label="W: WLC-Norm (6Z)"),
        Line2D([0], [0], color="none", marker=METHOD_STYLE["ZoneCap"]["marker"], ms=5.0, mfc=METHOD_STYLE["ZoneCap"]["color"], mec="white", label="Z: ZoneCap"),
        Line2D([0], [0], color="none", marker=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["marker"], ms=5.2, mfc=METHOD_STYLE["AdaptiveDwell-PhaseCap"]["color"], mec="white", label="A: AD / GeoBank-AD"),
        Line2D([0], [0], color="none", marker=METHOD_STYLE["FlowGate-ResMP"]["marker"], ms=5.0, mfc=METHOD_STYLE["FlowGate-ResMP"]["color"], mec="white", label="R: FlowGate-ResMP"),
        Line2D([0], [0], color="none", marker=METHOD_STYLE["Elastic2-ResMP"]["marker"], ms=5.4, mfc=METHOD_STYLE["Elastic2-ResMP"]["color"], mec="white", label="E: Elastic2-ResMP"),
        Line2D([0], [0], color="none", marker="o", ms=5.0, mfc=INK, mec=INK, label="Filled: PIBT  |  Open: TG-PIBT"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.005),
               ncol=4, fontsize=7.2, columnspacing=1.0, handletextpad=0.35, frameon=False)

    save_figure(fig, "fig5_resilience_plane", save_svg=True)


if __name__ == "__main__":
    main()
