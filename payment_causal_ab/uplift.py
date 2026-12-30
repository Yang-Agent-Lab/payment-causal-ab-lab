import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict


def data(seed=22,n=10000):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,4))
    # Net value in currency units: intervention reduces expected fraud loss at high risk,
    # but imposes friction on legitimate customers. Potential outcomes are known.
    fraud_prob=1/(1+np.exp(-x[:,0]-x[:,1]+2.2))
    # Expected net payment value: fraudulent orders lose 3x amount; the rule
    # prevents 75% of those losses, but declines 10% of legitimate orders.
    amount=100*np.exp(.2*x[:,2])
    y0=amount*(1-3*fraud_prob)
    y1=amount*(1-.1*(1-fraud_prob)-.75*fraud_prob)
    noise=rng.normal(scale=6,size=n)
    y0=y0+noise; y1=y1+noise
    t=rng.binomial(1,.5,n)
    return x,t,np.where(t,y1,y0),y0,y1


def fit_predict(x,t,y,xt,seed=1):
    def reg(): return RandomForestRegressor(n_estimators=80,min_samples_leaf=25,random_state=seed,n_jobs=-1)
    m0=reg().fit(x[t==0],y[t==0]); m1=reg().fit(x[t==1],y[t==1])
    tl=m1.predict(xt)-m0.predict(xt)
    d1=y[t==1]-m0.predict(x[t==1]); d0=m1.predict(x[t==0])-y[t==0]
    g1=reg().fit(x[t==1],d1); g0=reg().fit(x[t==0],d0)
    xl=.5*g0.predict(xt)+.5*g1.predict(xt)
    folds=StratifiedKFold(3,shuffle=True,random_state=seed)
    pred0=np.empty(len(t)); pred1=np.empty(len(t))
    for a,b in folds.split(x,t):
        pred0[b]=reg().fit(x[a][t[a]==0],y[a][t[a]==0]).predict(x[b])
        pred1[b]=reg().fit(x[a][t[a]==1],y[a][t[a]==1]).predict(x[b])
    pseudo=pred1-pred0+t*(y-pred1)/.5-(1-t)*(y-pred0)/.5
    dr=reg().fit(x,pseudo).predict(xt)
    return {'T-Learner':tl,'X-Learner':xl,'DR-Learner':dr}


def split_indices(t,seed=42):
    train,remaining=train_test_split(np.arange(len(t)),test_size=.4,random_state=seed,stratify=t)
    validation,test=train_test_split(remaining,test_size=.5,random_state=seed+1,stratify=t[remaining])
    return train,validation,test


def choose_threshold(score,t,y):
    """Choose on validation only, using randomized transformed outcomes, not oracle effects."""
    pseudo=t*y/.5-(1-t)*y/.5
    thresholds=np.r_[-np.inf,np.quantile(score,np.linspace(0,1,51)),np.inf]
    values=np.array([np.mean((score>c)*pseudo) for c in thresholds])
    return float(thresholds[np.argmax(values)])


def run(n=10000):
    x,t,y,y0,y1=data(n=n)
    train,validation,test=split_indices(t)
    eval_idx=np.r_[validation,test]
    all_pred=fit_predict(x[train],t[train],y[train],x[eval_idx])
    pred_val={name:p[:len(validation)] for name,p in all_pred.items()}
    pred={name:p[len(validation):] for name,p in all_pred.items()}
    threshold=choose_threshold(pred_val['DR-Learner'],t[validation],y[validation])
    # The validation frontier uses only validation outcomes; it does not select on test.
    rng=np.random.default_rng(55)
    fraud_all=rng.random(len(t)) < 1/(1+np.exp(-x[:,0]-x[:,1]+2.2))
    decline_all=rng.random(len(t)) < .1
    vfraud=fraud_all[validation]; vdecline=decline_all[validation]
    v_y=y[validation]; v_t=t[validation]; vpseudo=v_t*v_y/.5-(1-v_t)*v_y/.5
    base=np.mean((1-v_t)*v_y/.5)
    sweep=[]
    for c in np.quantile(pred_val['DR-Learner'],np.linspace(0,1,51)):
        block=pred_val['DR-Learner']>c
        sweep.append({'threshold':c,'intervention_rate':block.mean(),
                      'false_decline_rate':(block & vdecline)[~vfraud].mean(),
                      'net_value_per_user':base+np.mean(block*vpseudo)})
    # Randomized held-out outcome: transformed outcome is unbiased for CATE.
    t,y,y0,y1,x=t[test],y[test],y0[test],y1[test],x[test]
    pseudo=t*y/.5-(1-t)*y/.5
    curves={}; scores={}
    for name,score in pred.items():
        order=np.argsort(-score); gain=np.r_[0,np.cumsum(pseudo[order])/len(t)]
        frac=np.linspace(0,1,len(gain)); auuc=np.trapezoid(gain,frac)
        qini=auuc-gain[-1]/2
        curves[name]=(frac,gain)
        scores[name]={'auuc':float(auuc),'qini':float(qini),'cate_rmse':float(np.sqrt(np.mean((score-(y1-y0))**2)))}
    # Latent legitimate/decline draws follow the same probabilities as the expected-value model.
    fraud=fraud_all[test]; declined=decline_all[test]
    policies={'No intervention':np.zeros(len(t),dtype=bool),
              'Treat all':np.ones(len(t),dtype=bool),'Rule threshold':x[:,0]+x[:,1]>.8,
              'Uplift targeting':pred['DR-Learner']>threshold}
    rows=[]
    for name,block in policies.items():
        rows.append({'policy':name,'intervention_rate':block.mean(),
                     'false_decline_rate':(block & declined)[~fraud].mean(),
                     'net_value_per_user':np.where(block,y1,y0).mean()})
    meta={'train':len(train),'validation':len(validation),'test':len(test),
          'validation_threshold':threshold}
    return pd.DataFrame(rows),curves,scores,pd.DataFrame(sweep),meta
