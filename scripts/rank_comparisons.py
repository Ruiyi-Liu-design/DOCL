"""Dataset-blocked Friedman and Nemenyi comparisons for the DOCL paper."""
from itertools import combinations

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range


def displayed(value):
    """Match percentage means written to the two-decimal main tables."""
    return float(f'{float(value):.2f}')


def comparisons(rows, datasets, methods):
    lookup = {(r['dataset'], r['method']): r for r in rows}
    records = {}
    n, k = len(datasets), len(methods)
    alpha = 0.10
    scale = np.sqrt(k * (k + 1) / (12 * n))
    cd = float(studentized_range.ppf(1 - alpha, k, np.inf) * scale)
    for metric in ('ROC', 'PR'):
        raw = np.array([[float(lookup[d, m][metric]) for m in methods] for d in datasets])
        table = np.array([[displayed(x) for x in row] for row in raw])
        ranks = rankdata(-table, axis=1, method='average')
        means = ranks.mean(axis=0)
        chi, p = friedmanchisquare(*table.T)
        pairs = []
        for i, j in combinations(range(k), 2):
            gap = float(means[i] - means[j])
            adj = float(studentized_range.sf(abs(gap) / scale, k, np.inf))
            assert (abs(gap) > cd) == (adj < alpha)
            pairs.append(dict(first=methods[i], second=methods[j], rank_difference=gap,
                              p_adjusted=adj, significant=bool(adj < alpha)))
        result = dict(methods=list(methods), datasets=list(datasets), display_decimals=2,
                      alpha=alpha, dataset_ranks=ranks.tolist(), mean_ranks=means.tolist(),
                      friedman_chi2=float(chi), friedman_df=k-1, friedman_p=float(p),
                      kendall_W=float(chi / (n*(k-1))), nemenyi_CD=cd, all_pairs=pairs)
        records[metric] = result
    return records
