import pandas as pd

def read_csv (url= r'data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv'):
    df_bruto = pd.read_csv(url, na_values= [' ', '', 'NA'])
    df_bruto.columns = df_bruto.columns.str.strip()
    df_bruto.columns = df_bruto.columns.str.lower()
    return df_bruto
