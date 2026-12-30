import numpy as np
from payment_causal_ab.experiment import ratio_delta, srm, normal_mixture_p, cuped
from payment_causal_ab.causal import generate, estimate
from payment_causal_ab.uplift import data


def test_srm_detects_imbalance():
    assert srm([0]*80+[1]*20)<.001


def test_delta_matches_user_level_mean_for_unit_denominator():
    y=np.array([0,1,1,0,1]); rate,se=ratio_delta(y,np.ones(5))
    assert rate==.6 and np.isclose(se,np.std(y,ddof=1)/np.sqrt(5))


def test_cuped_reduces_variance():
    rng=np.random.default_rng(1); x=rng.normal(size=1000); y=2*x+rng.normal(size=1000)
    adjusted,_=cuped(y,x)
    assert np.var(adjusted)<.3*np.var(y)


def test_mixture_null_at_zero():
    assert normal_mixture_p(0,100)==1


def test_causal_estimates_are_finite():
    x,t,y,tau,p=generate(42,600)
    values,before,after=estimate(x,t,y,p)
    assert all(np.isfinite(v[0]) for v in values.values())
    assert np.max(np.abs(after))<np.max(np.abs(before))


def test_known_potential_outcomes():
    x,t,y,y0,y1=data(n=100)
    assert np.allclose(y,np.where(t,y1,y0))
