import pandas as pd
from sklearn.model_selection import train_test_split

def split_dataset (df: pd.DataFrame):
    
    x = df.drop(columns= 'churn')
    y = df['churn']

    x, x_test, y, y_test = train_test_split(x, y, stratify= y, 
                                            test_size= 0.15, random_state= 0)
    x_train, x_val, y_train, y_val = train_test_split(x, y, stratify= y, 
                                            test_size= 0.15, random_state= 0)
    
    return x_train, x_val, x_test, y_train, y_val, y_test