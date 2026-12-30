import numpy as np
from payment_causal_ab.experiment import ratio_delta, srm, normal_mixture_p, cuped
from payment_causal_ab.causal import generate, estimate
from payment_causal_ab.uplift import data
from payment_causal_ab.causal import matching_ai_2006
from payment_causal_ab.experiment import ratio_aa
from payment_causal_ab.uplift import split_indices,choose_threshold
from payment_causal_ab.public_data import analyze_ieee,analyze_criteo
import pandas as pd
import pytest
import duckdb
from pathlib import Path
import subprocess
import sys
import json
import payment_causal_ab.uplift as uplift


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


def test_matching_reuse_and_ai_variance():
    s=np.array([0.,1.,2.,3., .1,1.1,2.1,3.1]); t=np.r_[np.zeros(4),np.ones(4)]
    y=2*s+2*t
    estimate,se,k=matching_ai_2006(s,t,y,j=1)
    assert np.isclose(estimate,2.2) and np.isclose(se,np.sqrt(.5))
    assert np.array_equal(k,np.ones(8))


def test_matching_rejects_small_groups():
    with pytest.raises(ValueError): matching_ai_2006([0,1,2,3],[0,0,1,1],[1,2,3,4],j=3)


def test_aipw_close_to_known_truth():
    x,t,y,tau,p=generate(9,4000)
    values,_,_=estimate(x,t,y,p)
    assert abs(values['AIPW'][0]-tau.mean())<.15 and values['AIPW'][1]>0


def test_did_close_to_known_treated_effect():
    x,t,y,tau,p=generate(14,3000)
    values,_,_=estimate(x,t,y,p)
    assert abs(values['DID'][0]-tau[t==1].mean())<.12


def test_three_way_split_is_disjoint_and_complete():
    t=np.tile([0,1],500); train,val,test=split_indices(t)
    assert len(set(train)&set(val))==len(set(val)&set(test))==len(set(train)&set(test))==0
    assert len(set(np.r_[train,val,test]))==len(t)


def test_validation_threshold_maximizes_randomized_gain():
    score=np.array([1,2,3,4]); t=np.array([1,0,1,0]); y=np.array([0,1,1,0])
    c=choose_threshold(score,t,y)
    assert np.mean((score>c)*(t*y/.5-(1-t)*y/.5))==.5


def test_ratio_calibration_detects_clustering():
    result=ratio_aa(reps=300,users_per_arm=300)
    assert result['naive_false_positive']>result['delta_false_positive']+.02
    assert .015<result['delta_false_positive']<.10


def test_sql_files_execute_with_duckdb():
    df=pd.DataFrame({'transaction_id':[1,2,3,4],'user_id':[1,1,2,2],'treatment':[0,0,1,1],
                     'risk':[.1,.1,.2,.2],'pre_success':[1,1,0,0],
                     'event_date':pd.to_datetime(['2025-01-01','2025-01-03','2025-01-01','2025-01-04']),
                     'amount':[10.,20.,30.,40.],'success':[1,0,1,1],'fraud':[0,0,1,1],'chargeback':[0,0,1,0]})
    db=duckdb.connect(); db.register('transactions',df)
    root=Path(__file__).resolve().parents[1]/'sql'
    funnel=db.execute((root/'01_payment_funnel_metrics.sql').read_text()).df()
    balance=db.execute((root/'02_srm_and_covariate_balance.sql').read_text()).df()
    risk=db.execute((root/'03_risk_tradeoff_features.sql').read_text()).df()
    assert list(funnel.successes)==[1,2] and list(balance.users)==[1,1]
    assert risk.loc[risk.transaction_id==2,'attempts_previous_7d'].iloc[0]==1


def test_ieee_fixture_to_statistics(tmp_path):
    path=tmp_path/'ieee.csv'; pd.DataFrame({'TransactionID':[1,2,3],'TransactionAmt':[20,30,40],
                                            'isFraud':[0,1,0]}).to_csv(path,index=False)
    result=analyze_ieee(path)
    assert result['rows']==3 and result['fraud_rate']==pytest.approx(1/3)


def test_criteo_fixture_to_heldout_uplift(tmp_path):
    n=120; rng=np.random.default_rng(4); t=np.tile([0,1],n//2)
    frame=pd.DataFrame({'treatment':t,'conversion':rng.binomial(1,.2,n),'exposure':t,
                        **{f'f{i}':rng.normal(size=n) for i in range(12)}})
    path=tmp_path/'criteo.csv'; frame.to_csv(path,index=False)
    result=analyze_criteo(path,.5)
    assert result['train_rows']+result['test_rows']==n and np.isfinite(result['test_qini'])
    assert 'exposure' not in result['feature_columns']
    output=subprocess.check_output([sys.executable,'-m','payment_causal_ab.public_data',
                                    'criteo',str(path),'--assignment-probability','.5'],text=True)
    assert json.loads(output)['test_rows']==result['test_rows']


def test_uplift_run_has_independent_test_and_qini(monkeypatch):
    def fake_fit(x,t,y,xt,seed=1):
        return {name:xt[:,0]+xt[:,1] for name in ('T-Learner','X-Learner','DR-Learner')}
    monkeypatch.setattr(uplift,'fit_predict',fake_fit)
    policy,curves,scores,sweep,split=uplift.run(n=2000)
    assert len(policy)==4 and split['train']==1200 and split['validation']==split['test']==400
    assert np.isfinite(scores['DR-Learner']['qini']) and len(curves['DR-Learner'][0])==401
    assert len(sweep)==51
