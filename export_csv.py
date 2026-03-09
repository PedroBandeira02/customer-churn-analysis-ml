import sqlite3
import pandas as pd

conn = sqlite3.connect("db/churn.db")

df = pd.read_sql("SELECT * FROM clientes_score", conn)

df.to_csv("dataset_bi.csv", index=False)

print("CSV exportado com sucesso")