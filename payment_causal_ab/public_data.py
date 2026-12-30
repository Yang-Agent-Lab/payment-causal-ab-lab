"""Conservative adapters: public labels are not causal treatment assignments."""
import pandas as pd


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
