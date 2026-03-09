from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
import joblib
from pathlib import Path

def ramdonsearch (model, x_train, y_train, x_val):

    param_dist = {
    "n_estimators": [200, 300, 400, 500, 600],
    "max_depth": [None, 6, 8, 10, 12],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 6],
    "max_features": ["sqrt", "log2", None],
    "bootstrap": [True, False]
    }
    
    random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=30,                
    scoring="roc_auc",        
    cv=5,
    verbose=1,
    random_state=42,
    n_jobs=-1
    )

    random_search.fit(x_train, y_train)
    best_model = random_search.best_estimator_
    y_proba_val = best_model.predict_proba(x_val)[:, 1]

    return best_model, y_proba_val

def evaluate_best_model(y_val, y_proba, threshold=0.5):

    y_pred = (y_proba >= threshold).astype(int)

    results = {}
    results['recall'] = recall_score(y_val, y_pred)
    results['precision'] = precision_score(y_val, y_pred)
    results['f1'] = f1_score(y_val, y_pred)
    results['roc'] = roc_auc_score(y_val, y_proba)

    return results

def save_model(model, path="models/best_random_forest.pkl"):
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(model, path)
    
    print(f"Modelo salvo em: {path}")


