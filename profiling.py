import cProfile
import pstats
from bootstrap import compute

def run(data,c,out):
    p=cProfile.Profile()
    p.runcall(compute,data,c,'baseline')
    with (out/'profiling_results.txt').open('w') as f:
        pstats.Stats(p,stream=f).strip_dirs().sort_stats('cumulative').print_stats(10)
