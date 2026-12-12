"""Read-only replay of the registered paired tests from distributed run records."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src/rmfs_release/eval'))
import statistics_locked as st

def verify():
    print("numpy", np.__version__, "pandas", pd.__version__, "scipy",scipy.__version__)
    if (st.OUT/'per_run.csv').exists():
        raise RuntimeError("Use a clean release directory without a local per_run.csv")
    raw,frame=st.seed_frames()
    assert len(raw)==24767
    tests,pairs=st.test_all(frame)
    for rows,name,keys,fields in [
        (pairs,'paired_differences',['id','test_seed'],['candidate_value','baseline_value','delta']),
        (tests,'stats_tables',['id'],['n','mean_diff','wins','ties','losses','bca_low','bca_high',
            'permutation_p','wilcoxon_p','holm_perm_p','holm_wilcoxon_p'])]:
        computed=pd.DataFrame(rows).set_index(keys).sort_index()
        saved=pd.read_csv(st.OUT/(name+'.csv')).set_index(keys).sort_index()
        assert computed.index.is_unique and saved.index.equals(computed.index)
        for col in fields:
            np.testing.assert_allclose(computed[col],saved[col],rtol=1e-10,atol=1e-12,err_msg=col)
        print('Reproduced',len(saved),name,'rows')
    significant=computed[['holm_perm_p','holm_wilcoxon_p']].max(axis=1)<.05
    counts=((significant&(computed.mean_diff<0)).sum(),(significant&(computed.mean_diff>0)).sum(),(~significant).sum())
    assert counts==(146,4,14)
    print("Favorable, reversed, inconclusive:",*counts)

if __name__=='__main__':
    if not __debug__:sys.exit("Run without -O")
    verify()
