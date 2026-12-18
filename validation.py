import numpy as np
import pandas as pd
from bootstrap import compute

def run(data,c):
    base,serial,parallel=[compute(data,c,m) for m in ('baseline','serial','parallel')]
    ok=np.isclose(base,serial,atol=c['atol'],rtol=c['rtol']) & np.isclose(base,parallel,atol=c['atol'],rtol=c['rtol'])
    df=pd.DataFrame(dict(statistic=['mean','lower_ci','upper_ci'],baseline=base,serial=serial,parallel=parallel,serial_error=abs(base-serial),parallel_error=abs(base-parallel),consistent=ok))
    return df,bool(ok.all())
