import numpy as np

from .compare import check
from .fitting import fit_window
from .laws import CASES, exact_risk, oracle_cutoff, past_order, quantile, sample

W, K, N = 80, 8, 960


def base_policies(fit):
    return {
        'reset': ('reset', np.asarray(fit['reset']), 0.0, 0.0),
        'guard': ('rolling', np.asarray(fit['guard']), 0.0, 0.0),
        'count': ('rolling', np.asarray(fit['count']), 0.0, 0.0),
        'aci': ('aci', None, 0.10, 0.005),
    }


def replay(data, policies, seed):
    """Outcomes provide feedback for later rounds."""
    scores = data['score']
    n = len(scores)
    assert n == N
    rng = np.random.default_rng(seed)
    tie, coin = rng.random(n), rng.random(n)
    lookup, rank = past_order(scores, tie, data['case'] == 'discrete_weak')
    risk = exact_risk(data, tie)
    radii = np.r_[scores, 0.0, 1.0]
    method = np.array([v[0] for v in policies.values()])
    length = len(method)
    is_reset = method == 'reset'
    reset = np.flatnonzero(is_reset)
    countlike = np.flatnonzero(np.isin(method, ['rolling', 'oracle']))
    aci = np.flatnonzero(method == 'aci')
    oracle = np.flatnonzero(method == 'oracle')
    cycle = np.flatnonzero(method == 'cycle')
    rtable = np.zeros((length, W + 1, K + 1))
    qtable = np.zeros((length, K + 1))
    target, step = np.zeros(length), np.zeros(length)
    for j, (kind, rule, target[j], step[j]) in enumerate(policies.values()):
        if kind == 'reset':
            rtable[j] = rule
        if kind in ('rolling', 'oracle'):
            qtable[j] = rule
    virtual = target.copy()
    live, aligned = np.zeros(length, dtype=int), np.zeros(length, dtype=int)
    fields = {key: np.zeros((n, length), dtype=np.int8) for key in ('miss', 'live', 'full')}
    fields.update({key: np.zeros((n, length)) for key in ('width', 'request', 'avg_risk')})
    q = np.zeros(length)
    for t in range(n):
        if t >= W:
            live -= fields['miss'][t - W]
        pos = t % W
        if pos == 0:
            aligned[:] = 0
        stop = live == K
        stop[reset] = aligned[reset] == K
        q[reset] = rtable[reset, W - pos, K - aligned[reset]]
        q[countlike] = qtable[countlike, live[countlike]]
        q[cycle] = float(pos < K)
        q[aci] = np.clip(virtual[aci], 0.0, 1.0)
        proposed = (t + 1) * (1.0 - q[aci])
        p_low = proposed.astype(int)
        p_chosen = p_low + (coin[t] < proposed - p_low)
        virtual[aci] += step[aci] * (target[aci] - (rank[t] > p_chosen))
        assert np.all(q[stop & (method != 'aci')] == 0.0)
        q[stop] = 0.0
        scaled = (t + 1) * (1.0 - q)
        lo = scaled.astype(int)
        frac = scaled - lo
        hi = np.minimum(lo + 1, t + 1)
        actual = lo + (coin[t] < frac)
        past_idx = lookup[t, actual]
        fields['width'][t] = radii[past_idx]
        fields['miss'][t] = rank[t] > actual
        fields['full'][t] = past_idx == n + 1
        risk_row = risk if risk.ndim == 1 else risk[t]
        fields['avg_risk'][t] = (1.0 - frac) * risk_row[lookup[t, lo]] + frac * risk_row[
            lookup[t, hi]
        ]
        if oracle.size:
            width = oracle_cutoff(data, t, q[oracle])
            fields['width'][t, oracle] = width
            fields['miss'][t, oracle] = scores[t] > width
            fields['avg_risk'][t, oracle] = q[oracle]
            fields['full'][t, oracle] = q[oracle] == 0.0
        fields['request'][t] = q
        live += fields['miss'][t]
        aligned += fields['miss'][t]
        fields['live'][t] = live
        assert np.all(live[~is_reset] <= K) and np.all(aligned[reset] <= K)
        if pos == W - 1:
            assert np.all(aligned[reset] == K)
    return fields


def run(output):

    grid = np.linspace(0, 1, 2001)
    fits = {c: fit_window(W, K, grid, quantile(1 - grid, c)) for c in (0.0, 0.25, 0.7)}
    innovations = np.random.default_rng(260205301).standard_normal((48, N))
    rows = []
    for case in CASES:
        fit = fits[{'linear': 0.0, 'strong': 0.7}.get(case, 0.25)]
        policies = base_policies(fit)
        if not case.startswith('discrete'):
            policies['count_oracle'] = ('oracle', fit['count'], 0.0, 0.0)
        if case == 'linear':
            policies['periodic'] = ('cycle', None, 0.0, 0.0)
        for stream, noise in enumerate(innovations):
            data = sample(case, noise)
            seed = np.random.SeedSequence([260205302, stream])
            fields = replay(data, policies, seed)
            bias = fields['avg_risk'] - fields['request']
            for j, method in enumerate(policies):
                rows.append(
                    {
                        'case': case,
                        'stream': stream,
                        'method': method,
                        'width': fields['width'][:, j].mean(),
                        'miss_rate': fields['miss'][:, j].mean(),
                        'full': fields['full'][:, j].mean(),
                        'peak': fields['live'][:, j].max(),
                        'bias': bias[:, j].mean(),
                    }
                )
        print(case, flush=True)
    check(rows, 'stress', ['case', 'stream', 'method'], output)


if __name__ == '__main__':
    run('out/rebuilt')
