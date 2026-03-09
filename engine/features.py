from engine.load_data import read_csv
from engine.clean_data import clean_df
import pandas as pd

def build_features(df_limpo: pd.DataFrame) -> pd.DataFrame:
    
    df_processed = df_limpo.copy()

    # 1️⃣ Tenure normalizado
    df_processed['tenure_ratio'] = (
        df_processed['tenure'] / df_processed['tenure'].max()
    )

    # 2️⃣ Receita média real (proteger contra divisão por zero)
    df_processed['avg_month_real'] = (
        df_processed['totalcharges'] /
        df_processed['tenure'].replace(0, 1)
    )

    # 3️⃣ Converter serviços para binário (Yes = 1, resto = 0)
    service_cols = [
        'onlinesecurity',
        'onlinebackup',
        'deviceprotection',
        'techsupport',
        'streamingtv',
        'streamingmovies'
    ]

    for col in service_cols:
        df_processed[col] = df_processed[col].apply(
            lambda x: 1 if x == 'Yes' else 0
        )

    # 4️⃣ Número de serviços ativos
    df_processed['num_active_services'] = df_processed[service_cols].sum(axis=1)

    return df_processed

def save_processed (df_processed: pd.DataFrame):
    df_processed.to_csv("data/processed/arquivo.csv", index= False)

