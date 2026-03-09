import joblib
from pathlib import Path
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import pandas as pd

def load_model(path="models/best_random_forest.pkl"):
    
    model = joblib.load(path)
    
    print("Modelo carregado com sucesso.")
    
    return model

def evaluate_test(model, x_test, y_test, threshold=0.5):

    metrics_best_model = {}

    y_proba = model.predict_proba(x_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics_best_model['recall'] = recall_score(y_test, y_pred)
    metrics_best_model['precision'] = precision_score(y_test, y_pred)
    metrics_best_model['f1'] = f1_score(y_test, y_pred)
    metrics_best_model['roc'] = roc_auc_score(y_test, y_proba)

    return metrics_best_model, y_pred, y_proba

def confusion_matrix_best_model(y_test, y_pred):

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()

    plt.show()
    plt.close()


