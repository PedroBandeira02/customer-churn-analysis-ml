import sqlite3

def conect_sqlite (df_final):

    conn = sqlite3.connect(r'db/churn.db')

    df_final.to_sql(
    "clientes_score",
    conn,
    if_exists="replace",
    index=False
    )

