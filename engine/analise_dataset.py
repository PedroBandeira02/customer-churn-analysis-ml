from engine.load_data import read_csv
import pandas as pd

def analise_csv (df: pd.DataFrame):
    analises = {}

    shape = df.shape
    tipos = df.dtypes
    descricao = df.describe()
    valores_nulos = df.isna().sum()
    duplicatas = df.duplicated().sum()
    taxa_churn = df['churn'].value_counts(normalize= True)

    analises['shape'] = shape
    analises['tipos'] = tipos
    analises['descricao'] = descricao
    analises['valores_nulos'] = valores_nulos
    analises['duplicatas'] = duplicatas
    analises['taxa_churn'] = taxa_churn

    return analises

