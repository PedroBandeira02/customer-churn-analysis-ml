from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def encoding (x_train, x_val, x_test, y_train, y_val, y_test):
    colunas_categoricas = ['partner', 'dependents', 'phoneservice', 
                           'multiplelines', 'internetservice', 'contract', 
                           'paperlessbilling', 'paymentmethod']

    enc = make_column_transformer((OneHotEncoder(drop= 'if_binary',
                                handle_unknown= 'ignore'), colunas_categoricas),
                                remainder= 'passthrough')

    x_train_enc = enc.fit_transform(x_train)
    x_val_enc = enc.transform(x_val)
    x_test_enc = enc.transform(x_test)

    y_train_enc = y_train.map({"No": 0, "Yes": 1})
    y_val_enc = y_val.map({"No": 0, "Yes": 1})
    y_test_enc = y_test.map({"No": 0, "Yes": 1})

    return x_train_enc, x_val_enc, x_test_enc, y_train_enc, y_val_enc, y_test_enc, enc

def train_models (x_train, y_train, x_val):
    pipe_lr = Pipeline(steps= [('scaler', StandardScaler()),
                            ('model', LogisticRegression(max_iter= 1000,
                                                        class_weight="balanced",
                                                        random_state= 0))])
    pipe_lr.fit(x_train, y_train)
    y_pred_lr = pipe_lr.predict(x_val)
    y_proba_lr = pipe_lr.predict_proba(x_val)[:, 1]

    rfc = RandomForestClassifier(max_depth= 7, n_estimators= 300,
                                random_state= 0, class_weight="balanced")
    rfc.fit(x_train, y_train)
    y_pred_rfc = rfc.predict(x_val)
    y_proba_rfc = rfc.predict_proba(x_val)[:, 1]

    n_pos = sum(y_train == 1)
    n_neg = sum(y_train == 0)
    scale = n_neg / n_pos
    pipe_xgb = Pipeline(steps=[("scaler", StandardScaler(with_mean=False)),  
                            ("classifier", XGBClassifier(
                                            random_state= 0,
                                            eval_metric="logloss",
                                            use_label_encoder=False,
                                            scale_pos_weight=scale))])
    pipe_xgb.fit(x_train, y_train)
    y_pred_xgb = pipe_xgb.predict(x_val)
    y_proba_xgb = pipe_xgb.predict_proba(x_val)[:, 1]

    return pipe_lr, rfc, pipe_xgb, y_pred_lr, y_pred_rfc, y_pred_xgb, y_proba_lr, y_proba_rfc, y_proba_xgb
