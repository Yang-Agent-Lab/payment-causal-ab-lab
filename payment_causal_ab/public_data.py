"""Conservative adapters: public labels are not causal treatment assignments."""
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split


def ieee_cis(path):
    df=pd.read_csv(path)
    required={'TransactionID','TransactionAmt','isFraud'}
    if not required.issubset(df): raise ValueError(f'Missing columns: {required-set(df)}')
    return df.rename(columns={'TransactionID':'transaction_id','TransactionAmt':'amount','isFraud':'fraud'})


def criteo(path):
    df=pd.read_csv(path)
    required={'treatment','conversion','exposure'}
    if not required.issubset(df): raise ValueError(f'Missing columns: {required-set(df)}')
    return df.rename(columns={'conversion':'outcome'})


def analyze_ieee(path):
    """Descriptive fraud statistics only: IEEE has no intervention assignment."""
    df=ieee_cis(path)
    if not df['fraud'].isin([0,1]).all(): raise ValueError('fraud must be binary')
    return {'rows':len(df),'fraud_rate':float(df.fraud.mean()),
            'amount_mean':float(df.amount.mean())}


def analyze_criteo(path,assignment_probability,seed=13):
    """Held-out transformed-outcome uplift demonstration; uses pre-treatment f columns only."""
    df=criteo(path)
    p=float(assignment_probability)
    if not 0<p<1: raise ValueError('assignment_probability must be strictly between 0 and 1')
    if not df.treatment.isin([0,1]).all() or not df.outcome.isin([0,1]).all():
        raise ValueError('treatment and conversion must be binary')
    columns=[f'f{i}' for i in range(12) if f'f{i}' in df.columns]
    if not columns: raise ValueError('at least one pre-treatment feature f0...f11 is required')
    x=df[columns].fillna(0).to_numpy(dtype=float); t=df.treatment.to_numpy(); y=df.outcome.to_numpy()
    train,test=train_test_split(np.arange(len(df)),test_size=.3,random_state=seed,stratify=t)
    z=t*y/p-(1-t)*y/(1-p)
    score=Ridge(alpha=1).fit(x[train],z[train]).predict(x[test])
    gain=np.r_[0,np.cumsum(z[test][np.argsort(-score)])/len(test)]
    area=np.trapezoid(gain,np.linspace(0,1,len(gain)))
    return {'rows':len(df),'train_rows':len(train),'test_rows':len(test),
            'assignment_probability':p,'test_auuc':float(area),
            'test_qini':float(area-gain[-1]/2),'feature_columns':columns}


def main():
    import argparse, json
    parser=argparse.ArgumentParser(description='Public dataset descriptive or randomized uplift analysis')
    parser.add_argument('dataset',choices=['ieee','criteo']); parser.add_argument('path')
    parser.add_argument('--assignment-probability',type=float)
    args=parser.parse_args()
    if args.dataset=='criteo' and args.assignment_probability is None:
        parser.error('Criteo requires the known treatment assignment probability')
    result=analyze_ieee(args.path) if args.dataset=='ieee' else analyze_criteo(args.path,args.assignment_probability)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
