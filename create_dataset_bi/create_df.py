from engine.clean_data import clean_df
from engine.features import build_features

def create_df (df_bruto, model, enc):

    df_bi = df_bruto.copy()

    df_limpo = clean_df(df_bi)

    df_processed = build_features(df_limpo)
        
    x_scoring = df_processed.drop(columns = 'churn')

    x_scoring_enc = enc.transform(x_scoring)

    df_processed["prob_churn"] = model.predict_proba(x_scoring_enc)[:,1]

    return df_processed