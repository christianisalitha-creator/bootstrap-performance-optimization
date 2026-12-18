import time
import numpy as np
import pandas as pd
from bootstrap import compute

def run(data,c,out):
    methods=['baseline','serial','parallel']
    times={m:[] for m in methods}
    for m in methods: compute(data,c,m)
    for i in range(c['n_runs']):
        for m in (methods if i%2==0 else methods[::-1]):
            start=time.perf_counter()
            compute(data,c,m)
            times[m].append(time.perf_counter()-start)
    df=pd.DataFrame([dict(method=m,workers=c['n_jobs'] if m=='parallel' else 1,mean_s=np.mean(t),median_s=np.median(t),std_s=np.std(t,ddof=1) if len(t)>1 else 0) for m,t in times.items()])
    df['speedup_vs_baseline']=df.median_s.iloc[0]/df.median_s
    pd.DataFrame(times).to_csv(out/'raw_timings.csv',index=False)
    return df
