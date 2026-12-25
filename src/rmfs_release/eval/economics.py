"""Fixed-versus-two-choice switching price in O2D ticks per rebind."""
import numpy as np
import pandas as pd
from registry import DWELL,E2DW,RES,E2RES,LONG

def add_switching_price(frame,dimensions):
    result=frame.copy()
    result["rho_sw_star"]=np.nan
    for fixed,alt in ((DWELL,E2DW),(RES,E2RES)):
        f=result[(result.method==fixed)&result.regime.isin(LONG)].set_index(dimensions)
        which=(result.method==alt)&result.regime.isin(LONG)
        a=result[which].set_index(dimensions)
        if a.empty:continue
        avg=f.mean_o2d.reindex(a.index)
        rate=a.rebind_pct/100
        result.loc[which,"rho_sw_star"]=((avg-a.mean_o2d)/rate.where(rate>0)).to_numpy()
    return result

