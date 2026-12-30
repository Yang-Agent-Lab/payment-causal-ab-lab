import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def srm(treatment):
    counts = np.bincount(np.asarray(treatment, dtype=int), minlength=2)
    return float(stats.chisquare(counts).pvalue)


def ratio_delta(success, attempts):
    """Delta-method standard error, using independent users as clusters."""
    success, attempts = np.asarray(success), np.asarray(attempts)
    rate = success.sum() / attempts.sum()
    influence = (success - rate * attempts) / attempts.mean()
    return rate, float(influence.std(ddof=1) / np.sqrt(len(success)))


def cuped(y, x):
    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - np.mean(x)), theta


def normal_mixture_p(z_sum, n, prior_variance=0.1):
    """Normal mixture likelihood ratio for independent N(0,1) null increments."""
    e = np.exp(np.minimum(700, prior_variance*z_sum*z_sum/(2*(1+n*prior_variance)))) / np.sqrt(1+n*prior_variance)
    return np.minimum(1, 1/e)


def ratio_aa(seed=71,reps=1000,users_per_arm=500):
    """Null simulation with user-level beta-binomial correlation and 1-8 orders."""
    rng=np.random.default_rng(seed); false_delta=0; false_naive=0
    delta_ses=[]; naive_ses=[]
    for _ in range(reps):
        attempts=rng.integers(1,9,size=(2,users_per_arm))
        p=rng.beta(3,2,size=attempts.shape)
        success=rng.binomial(attempts,p)
        pairs=[ratio_delta(success[g],attempts[g]) for g in (0,1)]
        effect=pairs[1][0]-pairs[0][0]
        se=np.hypot(pairs[0][1],pairs[1][1])
        naive=np.sqrt(sum(r*(1-r)/attempts[g].sum() for g,(r,_) in enumerate(pairs)))
        false_delta+=abs(effect/se)>stats.norm.ppf(.975)
        false_naive+=abs(effect/naive)>stats.norm.ppf(.975)
        delta_ses.append(se); naive_ses.append(naive)
    return {'reps':reps,'users_per_arm':users_per_arm,'delta_false_positive':false_delta/reps,
            'naive_false_positive':false_naive/reps,'delta_mean_se':float(np.mean(delta_ses)),
            'naive_mean_se':float(np.mean(naive_ses))}


def simulate(seed=2026, reps=1000, n=1000):
    rng = np.random.default_rng(seed)
    srm_p = np.array([srm(rng.binomial(1, .5, n)) for _ in range(reps)])
    x = rng.normal(size=(reps, n))
    y = .8*x + rng.normal(size=(reps, n))
    raw = y[:, n//2:].mean(axis=1)-y[:, :n//2].mean(axis=1)
    adjusted = np.array([cuped(y[i], x[i])[0] for i in range(reps)])
    adj = adjusted[:, n//2:].mean(axis=1)-adjusted[:, :n//2].mean(axis=1)
    # Independent N(0,1) paired differences; continuous monitoring of a valid e-process.
    increments = rng.normal(size=(reps, 200))
    sums = np.cumsum(increments, axis=1)
    looks = np.arange(10, 201, 10)
    naive = (2*stats.norm.sf(np.abs(sums[:, looks-1]/np.sqrt(looks))) < .05).any(axis=1)
    valid = (normal_mixture_p(sums[:, looks-1], looks) < .05).any(axis=1)
    fixed = 2*stats.norm.sf(np.abs(sums[:, -1]/np.sqrt(200))) < .05
    reduction = 1-np.var(adj, ddof=1)/np.var(raw, ddof=1)
    return {'srm_false_positive':float((srm_p<.05).mean()), 'cuped_reduction':float(reduction),
            'naive_peeking':float(naive.mean()), 'valid_peeking':float(valid.mean()),
            'fixed_sample':float(fixed.mean()), 'aa_reps':reps,
            'bh_example':multipletests([.01,.03,.04,.20], method='fdr_bh')[1].tolist(),
            'holm_example':multipletests([.01,.03,.04,.20], method='holm')[1].tolist()}
