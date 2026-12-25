"""Shared print geometry. Figure coordinates are in typographic points."""
from pathlib import Path
import json
import os
import sys
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch, Polygon
from matplotlib.colors import to_rgb, LinearSegmentedColormap
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"figures/src"
OUT=Path(os.getenv("RMFS_FIG_OUT",ROOT/"outputs/figures")).resolve()
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT/"scripts"))
from paired_decisions import AD, FAULT, HEALTHY
from order_phases import PLANNERS, PHASES
WAVE="L1-ContinuousWaves"
BASE="W-RMFS-6Z"
KIVA="W-Kiva-Asym"
GROUPS=["Bank 0","Other"]
STAT="PhaseCap"
RES="FlowGate-ResMP"
RES2="Elastic2-ResMP"
W=160/25.4*72
INK="#203849"
GRAY="#547083"
HAIR="#BCCBD3"
GRID="#E0E8ED"
BLUE="#296797"
ORANGE="#C24C22"
TEAL="#057E78"
PURPLE="#735D99"
GOLD="#C29740"
PANEL="#EEF4F6"
WHITE="#FFFFFF"
PHASE_COLORS=["#C6D5DF","#AA93CD","#518EB9","#056861"]
RULE_COLORS=[BLUE,TEAL,PURPLE,ORANGE]
RULE_NAMES=["Fixed","Two","Three","All"]
RULE_STYLES=["--","-",(0,(2,1.6)),(0,(5,1.5,1.5,1.5))]
markers=["o","^","s"]
pc=[BLUE,ORANGE,PURPLE]
if "RMFS_FONT_DIR" in os.environ:
    for f in Path(os.environ["RMFS_FONT_DIR"]).glob("*.ttf"):
        fm.fontManager.addfont(f)
fonts={f.name for f in fm.fontManager.ttflist}
family=next(x for x in ("Arial","Liberation Sans","DejaVu Sans") if x in fonts)
plt.rcParams.update({
    "font.family":family,"font.size":8.6,"font.weight":"normal","axes.labelsize":8.7,
    "axes.titlesize":9.1,"axes.titleweight":"bold","axes.linewidth":.62,
    "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":GRAY,
    "axes.labelcolor":INK,"axes.axisbelow":True,"axes.titlecolor":INK,"axes.labelpad":2.,
    "axes.formatter.useoffset":False,"text.color":INK,"text.parse_math":False,
    "xtick.labelsize":8.0,"ytick.labelsize":8.0,"xtick.color":INK,"ytick.color":INK,
    "xtick.major.size":2.5,"ytick.major.size":2.5,"xtick.major.width":.6,"ytick.major.width":.6,
    "xtick.major.pad":2.5,"ytick.major.pad":2.5,
    "legend.fontsize":8.45,"legend.frameon":False,"legend.borderaxespad":0,
    "legend.handlelength":1.9,"legend.handletextpad":.45,"legend.columnspacing":1.8,
    "grid.linewidth":.45,"grid.color":GRID,"axes.unicode_minus":True,
    "lines.solid_capstyle":"round","lines.dash_capstyle":"butt","lines.linewidth":1.35,
    "figure.facecolor":WHITE,"savefig.facecolor":WHITE,"pdf.fonttype":42,"ps.fonttype":42,
    "hatch.linewidth":.48,"svg.fonttype":"path","svg.hashsalt":"rmfs-figures",
    "path.simplify":False,"figure.max_open_warning":0,
})


def read(file,folder="locked"):
    return pd.read_csv(ROOT/"data"/folder/(file+".csv"))


def derived(file):
    return pd.read_csv(ROOT/"outputs/decisions"/(file+".csv"))


def shade(c,frac=.20):
    return tuple(1-frac*(1-a) for a in to_rgb(c))


def point(label,j,ms=5):
    return Line2D([],[],color=pc[j],ls="none",marker=markers[j],mec=pc[j],mew=.9,
                  mfc=pc[j] if not j else WHITE,ms=ms,label=label)


def dot_range(ax,x,y,lo,hi,j):
    assert lo<=x<=hi
    ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=markers[j],color=pc[j],lw=1.07,capthick=.8,
                capsize=2.3,ms=4.15,mew=.85,mec=pc[j],mfc=pc[j] if not j else WHITE,zorder=4)


class Canvas:
    def __init__(self,h):
        self.h=h
        self.fig=plt.figure(figsize=(W/72,h/72),dpi=144)
    def ax(self,x,y,w,h,grid=None):
        a=self.fig.add_axes([x/W,1-(y+h)/self.h,w/W,h/self.h])
        if grid:
            a.grid(axis=grid)
        return a
    def lab(self,x,y,s,sz=8.65,col=INK,b=False,ha="left",**kw):
        return self.fig.text(x/W,1-y/self.h,s,ha=ha,va="center",color=col,
                             fontsize=sz,weight="bold" if b else "normal",**kw)
    def letter(self,x,y,s):
        return self.lab(x,y,s,11,b=True)
    def title(self,x,y,s):
        return self.lab(x,y,s,9.05,b=True,ha="center")
    def legend(self,hs,y,x=W/2,n=None,**kw):
        self.fig.legend(handles=hs,ncols=n or len(hs),loc="center",
                        bbox_to_anchor=(x/W,1-y/self.h),borderpad=0,**kw)
    def save(self,name):
        # Check all visible text ink boxes, independent of the later PDF checks.
        self.fig.canvas.draw()
        r=self.fig.canvas.get_renderer()
        outer=self.fig.bbox
        for obj in self.fig.findobj(matplotlib.text.Text):
            if not obj.get_visible() or not obj.get_text() or obj.get_alpha()==0:
                continue
            box=obj.get_window_extent(r)
            if not box.width or not box.height or not obj.get_visible():
                continue
            if box.x0<-.5 or box.x1>outer.x1+.5 or box.y0<-.5 or box.y1>outer.y1+.5:
                raise RuntimeError(f"{name} text exceeds canvas: {obj.get_text()!r} at {box.extents/2}")
        self.fig.savefig(OUT/f"{name}.pdf",dpi=720,metadata={"Creator":"Matplotlib",
                         "CreationDate":None,"ModDate":None})
        self.fig.savefig(OUT/f"{name}.svg",dpi=720,metadata={"Date":None})
        plt.close(self.fig)
        print(name,round(self.h/72*25.4,1),"mm high,",family,flush=True)
