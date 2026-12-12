"""Unified visual style system and export/proof helper for Two-Phase Order Release in RMFS."""
from pathlib import Path
import subprocess
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

import os
ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "data"
FIG_SRC = ROOT / "figures" / "src"
FIG_DIR = Path(os.environ.get("RMFS_FIG_OUT", str(ROOT / "outputs" / "figures")))
FIG_DIR.mkdir(parents=True, exist_ok=True)
COLOR_DIR = FIG_DIR / "proof_color"
GRAY_DIR = FIG_DIR / "proof_gray"

MM_TO_IN = 1.0 / 25.4
TEXT_W_MM = 164.0
INK = "#25323D"
MUTED = "#64748B"
GRID = "#E2E8F0"
ZERO = "#475569"

METHOD_STYLE = {
    "Imm+FlowTA": {
        "short": "Imm", "label": "Immediate",
        "color": "#566573", "marker": "x", "ls": (0, (1.2, 1.8)), "lw": 1.05, "ms": 4.4,
    },
    "Wave-Batch": {
        "short": "Wave", "label": "Wave-Batch",
        "color": "#78578D", "marker": "v", "ls": (0, (5.0, 1.8, 1.8, 1.8)), "lw": 1.05, "ms": 4.2,
    },
    "CONWIP": {
        "short": "CONWIP", "label": "CONWIP",
        "color": "#AF7300", "marker": "D", "ls": (0, (5.5, 2.0)), "lw": 1.10, "ms": 3.9,
    },
    "WLC-Norm": {
        "short": "WLC", "label": "WLC-Norm",
        "color": "#577B95", "marker": "p", "ls": (0, (1.2, 1.5, 3.0, 1.5, 3.0, 1.5)), "lw": 1.10, "ms": 4.4,
    },
    "ZoneCap": {
        "short": "Zone", "label": "ZoneCap",
        "color": "#D55E00", "marker": "s", "ls": (0, (3.2, 1.8)), "lw": 1.15, "ms": 4.1,
    },
    "AdaptiveDwell-PhaseCap": {
        "short": "AD", "label": "AdaptiveDwell",
        "color": "#007F70", "marker": "^", "ls": (0, (5.0, 1.8, 1.2, 1.8)), "lw": 1.25, "ms": 4.4,
    },
    "GeoBank-AdaptiveDwell-PhaseCap": {
        "short": "Geo", "label": "GeoBank-AD",
        "color": "#007F70", "marker": "^", "ls": (0, (5.0, 1.8, 1.2, 1.8)), "lw": 1.25, "ms": 4.4,
    },
    "FlowGate-ResMP": {
        "short": "ResMP", "label": "FlowGate-ResMP",
        "color": "#0072B2", "marker": "o", "ls": "-", "lw": 1.30, "ms": 4.3,
    },
    "Elastic2-ResMP": {
        "short": "E2R", "label": "Elastic2-ResMP",
        "color": "#193A56", "marker": "h", "ls": "-", "lw": 1.50, "ms": 4.7,
    },
    "Elastic2-AdaptiveDwell": {
        "short": "E2-AD", "label": "Elastic2-AD",
        "color": "#0F5E57", "marker": "^", "ls": "-", "lw": 1.30, "ms": 4.4,
    },
    "Elastic3-AdaptiveDwell": {
        "short": "E3-AD", "label": "Elastic3-AD",
        "color": "#577B95", "marker": "D", "ls": "--", "lw": 1.15, "ms": 4.0,
    },
    "ElasticAll-AdaptiveDwell": {
        "short": "All-AD", "label": "ElasticAll-AD",
        "color": "#25323D", "marker": "o", "ls": ":", "lw": 1.20, "ms": 4.1,
    },
}


def apply_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.65,
        "axes.labelcolor": INK,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "axes.titlepad": 4.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    })


def figsize_mm(w_mm: float, h_mm: float):
    return (w_mm * MM_TO_IN, h_mm * MM_TO_IN)


def clean_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.4, zorder=0)
        ax.set_axisbelow(True)


def render_proofs(pdf_path: Path, stem: str, dpi: int = 300):
    COLOR_DIR.mkdir(parents=True, exist_ok=True)
    GRAY_DIR.mkdir(parents=True, exist_ok=True)
    color_prefix = COLOR_DIR / stem
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(color_prefix)],
        check=True,
    )
    color_png = COLOR_DIR / f"{stem}.png"
    gray_png = GRAY_DIR / f"{stem}.png"
    Image.open(color_png).convert("L").save(gray_png)
    return color_png, gray_png


def save_figure(fig, stem: str, save_svg: bool = True, pad_inches: float = 0.02, dpi: int = 500):
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    if save_svg:
        svg_path = FIG_DIR / f"{stem}.svg"
        fig.savefig(svg_path, format="svg", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    c_png, g_png = render_proofs(pdf_path, stem)
    print(f"[SAVED] {pdf_path.name} -> color={c_png.name}, gray={g_png.name}")
    return pdf_path, c_png, g_png
