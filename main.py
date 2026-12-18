import json
import platform
from pathlib import Path
import numpy as np
import joblib
import pandas as pd
import matplotlib
from bootstrap import dataset
from profiling import run as profile
from benchmark import run as benchmark
from validation import run as validate
from save_results import save_results

ROOT=Path(__file__).resolve().parent

def main():
    config=json.loads((ROOT/'experiments/config.json').read_text(encoding='utf-8'))
    for exp in config['experiments']:
        print('Running:',exp['experiment_id'],flush=True)
        out=ROOT/'results'/exp['experiment_id']
        out.mkdir(parents=True,exist_ok=True)
        data=dataset(exp)
        profile(data,exp,out)
        df_benchmark=benchmark(data,exp,out)
        df_validation,consistent=validate(data,exp)
        baseline,serial,parallel=map(float,df_benchmark.median_s)
        speedup=serial/parallel
        summary=dict(baseline_runtime=baseline,serial_runtime=serial,parallel_runtime=parallel,speedup=speedup,parallel_efficiency=100*speedup/exp['n_jobs'],runtime_reduction=100*(1-parallel/serial),numerical_consistency=consistent)
        save_results(exp,df_benchmark,df_validation,summary,out)
        (out/'environment.txt').write_text(f'Python: {platform.python_version()}\nPlatform: {platform.platform()}\nNumPy: {np.__version__}\nJoblib: {joblib.__version__}\nPandas: {pd.__version__}\nMatplotlib: {matplotlib.__version__}\nAvailable CPUs: {joblib.cpu_count()}\n')
        print(df_benchmark.to_string(index=False))
        print('Numerical consistency:',consistent,flush=True)
        if not consistent: raise AssertionError('Numerical validation failed')
    print('Done. See results/ folder.')

if __name__=='__main__':
    main()
