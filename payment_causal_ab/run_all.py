import json
from pathlib import Path
import duckdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from .experiment import simulate,ratio_delta,ratio_aa
from .causal import generate,estimate,benchmark
from .uplift import run as uplift_run

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/assets'


def sql_pipeline():
    rng=np.random.default_rng(42); n=3500
    counts=rng.integers(1,7,size=n); uid=np.repeat(np.arange(n),counts); m=len(uid)
    tr=rng.integers(0,2,size=n); risk=rng.normal(size=n); pre=rng.binomial(1,.65,size=n)
    dates=pd.Timestamp('2025-01-01')+pd.to_timedelta(rng.integers(0,25,size=m),unit='D')
    fraud=rng.binomial(1,1/(1+np.exp(-risk[uid]+2)))
    success=rng.binomial(1,np.clip(.75-.1*risk[uid],.1,.95)); amount=rng.lognormal(4,.5,m)
    df=pd.DataFrame(dict(transaction_id=np.arange(m),user_id=uid,treatment=tr[uid],risk=risk[uid],pre_success=pre[uid],event_date=dates,amount=amount,success=success,fraud=fraud,chargeback=fraud*success))
    db=duckdb.connect(); db.register('transactions',df)
    results=[]
    for name in ['01_payment_funnel_metrics','02_srm_and_covariate_balance','03_risk_tradeoff_features']:
        result=db.execute((ROOT/'sql'/f'{name}.sql').read_text()).df()
        result.to_csv(OUT/f'{name}.csv',index=False); results.append(result)
    agg=df.groupby(['treatment','user_id']).agg(success=('success','sum'),attempts=('success','size'))
    delta={}
    for group in [0,1]:
        part=agg.loc[group]; r,se=ratio_delta(part.success,part.attempts)
        naive=np.sqrt(r*(1-r)/part.attempts.sum())
        delta[str(group)]={'ratio':r,'cluster_se':se,'naive_se':naive}
    risk_table=results[2].groupby('treatment').agg(block_rate=('blocked','mean'),false_declines=('false_decline','sum'),legitimate=('fraud',lambda a:(a==0).sum()),net_gmv=('realized_net_gmv','sum'))
    risk_table['false_decline_rate']=risk_table.false_declines/risk_table.legitimate
    risk_table.to_csv(OUT/'sql_risk_summary.csv')
    return delta


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    delta=sql_pipeline(); ratio_calibration=ratio_aa(); ab=simulate(); bench,raw=benchmark()
    bench.to_csv(OUT/'causal_benchmark.csv',index=False)
    raw.to_csv(OUT/'causal_replicates.csv',index=False)
    x,t,y,tau,panel=generate(987,2500); estimates,before,after=estimate(x,t,y,panel)
    pre=panel[:,2]; diffs=[]; ses=[]
    for j in range(6):
        z=panel[:,j]-pre
        diffs.append(z[t==1].mean()-z[t==0].mean())
        ses.append(np.sqrt(z[t==1].var(ddof=1)/(t==1).sum()+z[t==0].var(ddof=1)/(t==0).sum()))
    # Pre-period placebo: time -2 versus -3. Group placebo: shuffled group labels.
    rng=np.random.default_rng(77); perm=rng.permutation(t)
    z=panel[:,4]-panel[:,2]; placebo_group=z[perm==1].mean()-z[perm==0].mean()
    pre_slope=(panel[:,2]-panel[:,0])/2
    pretrend_p=stats.ttest_ind(pre_slope[t==1],pre_slope[t==0],equal_var=False).pvalue
    time_z=panel[:,1]-panel[:,0]
    placebo_time=time_z[t==1].mean()-time_z[t==0].mean()
    time_p=stats.ttest_ind(time_z[t==1],time_z[t==0],equal_var=False).pvalue
    group_p=stats.ttest_ind(z[perm==1],z[perm==0],equal_var=False).pvalue
    policy,curves,scores,sweep,split=uplift_run(); policy.to_csv(OUT/'policy_comparison.csv',index=False)
    sweep.to_csv(OUT/'threshold_sweep.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    ax[0].bar(['Before CUPED','After CUPED'],[1,1-ab['cuped_reduction']],color=['#8697a5','#168b9b']); ax[0].set_ylabel('Relative variance of treatment estimate'); ax[0].set_title('Variance reduction: %.1f%%'%(100*ab['cuped_reduction']))
    ax[1].bar(['Fixed sample','Repeated peeking','Always-valid'],[ab['fixed_sample'],ab['naive_peeking'],ab['valid_peeking']],color=['#8697a5','#e17c62','#168b9b']); ax[1].axhline(.05,color='black',ls='--',lw=1); ax[1].set_ylabel('False positive rate'); ax[1].set_title('1,000 A/A simulations')
    fig.savefig(OUT/'01_cuped_variance_and_peeking.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    periods=np.arange(-3,3); ax[0].errorbar(periods,diffs,yerr=1.96*np.array(ses),fmt='o-',capsize=3); ax[0].axhline(0,color='grey',lw=.8); ax[0].axvline(-.5,color='grey',ls='--'); ax[0].set_title('Event study: reference period -1'); ax[0].set_xlabel('Period relative to adoption'); ax[0].set_ylabel('Difference versus reference')
    ax[1].scatter(abs(before),range(3),label='Before'); ax[1].scatter(abs(after),range(3),label='After'); ax[1].axvline(.1,color='grey',ls='--'); ax[1].set_yticks(range(3),['Risk','Order value','Other']); ax[1].set_xlabel('Absolute standardized difference'); ax[1].set_title('Matching balance (ATT diagnostic)'); ax[1].legend()
    fig.savefig(OUT/'02_did_event_study_and_smd.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained'); ax.bar(bench.method,bench.bias,color='#238b94'); ax.axhline(0,color='grey',lw=1); ax.set_ylabel('Mean estimate minus target'); ax.set_title('Bias across 80 independent synthetic datasets')
    fig.savefig(OUT/'03_causal_estimator_benchmark.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name,(fraction,gain) in curves.items(): ax[0].plot(fraction,gain,label=name)
    gain=next(iter(curves.values()))[1]; ax[0].plot([0,1],[0,gain[-1]],'k--',label='Random'); ax[0].set_xlabel('Fraction targeted'); ax[0].set_ylabel('Incremental net value per user'); ax[0].set_title('Held-out uplift curves'); ax[0].legend(fontsize=8)
    ordered=sweep.sort_values('false_decline_rate')
    frontier=ordered[ordered.net_value_per_user >= ordered.net_value_per_user.cummax()]
    ax[1].plot(frontier.false_decline_rate,frontier.net_value_per_user,color='#8b9094',lw=1,label='Validation frontier')
    offsets={'No intervention':(5,6),'Treat all':(5,-14),'Rule threshold':(5,-18),'Uplift targeting':(-90,12)}
    for _,r in policy.iterrows(): ax[1].scatter(r.false_decline_rate,r.net_value_per_user,s=55); ax[1].annotate(r.policy,(r.false_decline_rate,r.net_value_per_user),xytext=offsets[r.policy],textcoords='offset points',fontsize=8)
    ax[1].margins(x=.3,y=.3); ax[1].set_xlabel('False decline rate among legitimate users'); ax[1].set_ylabel('Net value per user'); ax[1].set_title('Test policies; validation frontier'); ax[1].legend(fontsize=7,loc='lower right')
    fig.savefig(OUT/'04_risk_uplift_qini_pareto.png',dpi=300); plt.close(fig)
    result={'ab':ab,'delta':delta,'ratio_calibration':ratio_calibration,'benchmark':bench.to_dict(orient='records'),'policy':policy.to_dict(orient='records'),'uplift':scores,'split':split,'placebo_time':float(placebo_time),'placebo_time_p':float(time_p),'placebo_group':float(placebo_group),'placebo_group_p':float(group_p),'pretrend_slope_p':float(pretrend_p),'event_study':{'estimate':diffs,'se':ses}}
    serialized=json.dumps(result,indent=2).replace('NaN','null')
    (OUT/'metrics.json').write_text(serialized)
    print(serialized)

if __name__=='__main__': main()
