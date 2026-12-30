import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors


def generate(seed, n=1600):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    p = expit(-.15 + .9*x[:,0] + .55*x[:,1] - .35*x[:,2])
    t = rng.binomial(1,p)
    tau = 1 + .45*x[:,0]
    base = 2 + 1.1*x[:,0] + .7*x[:,1] + .4*x[:,2]
    y = base + tau*t + rng.normal(size=n)
    # Parallel trends hold by construction, while levels differ by treatment.
    individual = rng.normal(size=n)
    times = np.arange(-3, 3)
    panel = np.column_stack([base + individual + .25*k + (k>=0)*t*tau + rng.normal(scale=.8,size=n) for k in times])
    return x,t,y,tau,panel


def smd(x,t):
    a,b=x[t==1],x[t==0]
    return (a.mean(axis=0)-b.mean(axis=0))/np.sqrt((a.var(axis=0,ddof=1)+b.var(axis=0,ddof=1))/2)


def estimate(x,t,y,panel, seed=1):
    n=len(t); treated=t==1; control=~treated
    ps=LogisticRegression(max_iter=1000).fit(x,t).predict_proba(x)[:,1]
    # Two-way nearest-neighbor matching with replacement estimates the ATE.
    i0=NearestNeighbors(n_neighbors=1).fit(ps[control,None]).kneighbors(ps[treated,None],return_distance=False)[:,0]
    i1=NearestNeighbors(n_neighbors=1).fit(ps[treated,None]).kneighbors(ps[control,None],return_distance=False)[:,0]
    yt,yc=y[treated],y[control]
    psm=(np.sum(yt-yc[i0])+np.sum(yt[i1]-yc))/n
    # Matched control sample for ATT balance diagnostic.
    matched=np.vstack([x[treated],x[control][i0]])
    matched_t=np.r_[np.ones(treated.sum()),np.zeros(treated.sum())]
    folds=StratifiedKFold(3,shuffle=True,random_state=seed)
    e=np.clip(cross_val_predict(LogisticRegression(max_iter=1000),x,t,cv=folds,method='predict_proba')[:,1],.02,.98)
    m0=np.empty(n); m1=np.empty(n)
    for train,test in folds.split(x,t):
        for group,out in [(0,m0),(1,m1)]:
            sub=train[t[train]==group]
            out[test]=LinearRegression().fit(x[sub],y[sub]).predict(x[test])
    ipw=t*y/e-(1-t)*y/(1-e)
    aipw=m1-m0+t*(y-m1)/e-(1-t)*(y-m0)/(1-e)
    did_i=(panel[:,3:].mean(axis=1)-panel[:,:3].mean(axis=1))
    did=did_i[treated].mean()-did_i[control].mean()
    naive=y[treated].mean()-y[control].mean()
    naive_se=np.sqrt(y[treated].var(ddof=1)/treated.sum()+y[control].var(ddof=1)/control.sum())
    did_se=np.sqrt(did_i[treated].var(ddof=1)/treated.sum()+did_i[control].var(ddof=1)/control.sum())
    values={'Naive':(naive,naive_se),'PSM':(psm,np.nan),'IPW':(ipw.mean(),ipw.std(ddof=1)/np.sqrt(n)),
            'AIPW':(aipw.mean(),aipw.std(ddof=1)/np.sqrt(n)),'DID':(did,did_se)}
    return values, smd(x,t), smd(matched,matched_t)


def benchmark(reps=80, n=1200):
    rows=[]
    for i in range(reps):
        x,t,y,tau,panel=generate(1000+i,n)
        estimates,_,_=estimate(x,t,y,panel,seed=i)
        for name,(est,se) in estimates.items():
            # DID targets the ATT, the remaining methods target ATE.
            truth=tau[t==1].mean() if name=='DID' else tau.mean()
            rows.append(dict(method=name,estimate=est,truth=truth,error=est-truth,se=se,
                             covered=np.nan if np.isnan(se) else float(abs(est-truth)<=1.96*se)))
    df=pd.DataFrame(rows)
    out=df.groupby('method').agg(bias=('error','mean'),rmse=('error',lambda a:np.sqrt(np.mean(a*a))),coverage=('covered','mean')).reset_index()
    return out,df
