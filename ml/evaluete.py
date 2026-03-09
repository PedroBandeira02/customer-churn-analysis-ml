from sklearn.metrics import recall_score, precision_score, f1_score

def metrics (y_val, y_pred_lr, y_pred_rfc, y_pred_xgb):

    metrics_lr = {}
    metrics_rfc = {}
    metrics_xgb = {}

    recall_lr = recall_score(y_val, y_pred_lr)
    precision_lr = precision_score(y_val, y_pred_lr)
    f1_lr = f1_score(y_val, y_pred_lr)

    recall_rfc = recall_score(y_val, y_pred_rfc)
    precision_rfc = precision_score(y_val, y_pred_rfc)
    f1_rfc = f1_score(y_val, y_pred_rfc)

    recall_xgb = recall_score(y_val, y_pred_xgb)
    precision_xgb = precision_score(y_val, y_pred_xgb)
    f1_xgb = f1_score(y_val, y_pred_xgb)

    metrics_lr['recall_lr'] = recall_lr
    metrics_lr['precision_lr'] = precision_lr
    metrics_lr['f1_lr'] = f1_lr

    metrics_xgb['recall_xgb'] = recall_xgb
    metrics_xgb['precision_xgb'] = precision_xgb
    metrics_xgb['f1_xgb'] = f1_xgb

    metrics_rfc['recall_rfc'] = recall_rfc
    metrics_rfc['precision_rfc'] = precision_rfc
    metrics_rfc['f1_rfc'] = f1_rfc

    return metrics_lr, metrics_rfc, metrics_xgb


