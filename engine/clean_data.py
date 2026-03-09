import pandas as pd

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    
    df_limpo = df.copy()
    
    # Remover colunas irrelevantes
    df_limpo = df_limpo.drop(columns=['customerid', 'gender'])
    
    # Remover linhas com nulo (11 linhas)
    df_limpo = df_limpo.dropna(subset=['totalcharges'])
    
    return df_limpo

