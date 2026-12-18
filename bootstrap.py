import numpy as np
from joblib import Parallel, delayed

def dataset(c):
    return np.random.default_rng(c['master_seed']).normal(c['distribution_mean'], c['distribution_std'], c['n_samples'])

def worker(data, size, seed, vectorized):
    rng = np.random.default_rng(seed)
    if vectorized:
        return rng.choice(data, size=(size,len(data))).mean(axis=1)
    return np.array([rng.choice(data,size=len(data)).mean() for _ in range(size)])

def compute(data, c, method='serial'):
    b, n = c['n_batches'], c['n_bootstrap']
    seeds = np.random.SeedSequence(c['master_seed']).spawn(b)
    sizes = [n//b + int(i<n%b) for i in range(b)]
    parts = Parallel(n_jobs=c['n_jobs'] if method=='parallel' else 1, backend='loky')(delayed(worker)(data,s,seed,method!='baseline') for s,seed in zip(sizes,seeds))
    means = np.concatenate(parts)
    alpha = (1-c['confidence_level'])*50
    return np.array([means.mean(), *np.percentile(means,[alpha,100-alpha])])
