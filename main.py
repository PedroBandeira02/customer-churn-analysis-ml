from engine.load_data import read_csv
from engine.analise_dataset import analise_csv
from engine.clean_data import clean_df
from engine.features import build_features, save_processed
from ml.split import split_dataset
from ml.test_models import encoding, train_models
from ml.evaluete import metrics
from ml.tunning import ramdonsearch, evaluate_best_model, save_model
from ml.test_model import load_model, evaluate_test, confusion_matrix
from create_dataset_bi.create_df import create_df
from db.connect import conect_sqlite

def main ():
    
    print('==================== LENDO ARQUIVO =======================')
    df_bruto = read_csv()

    analises = analise_csv(df_bruto)
    print('==================== ANÁLISE DO ARQUIVO BRUTO =======================')
    for i, j in analises.items():
        print(f'{i}')
        print(f'{j}\n')

    print('==================== LIMPANDO DADOS =======================')
    df_limpo = clean_df(df_bruto)

    print('==================== CRIANDO FEATURES ADICIONAIS =======================')
    df_processed = build_features(df_limpo)

    print('==================== SALVANDO ARQUIVO PROCESSADO =======================')
    save_processed(df_processed)

    print('==================== DIVIDINDO VARIÁVEIS =======================')
    x_train, x_val, x_test, y_train, y_val, y_test = split_dataset(df_processed)

    print('==================== TRATANDO VARIÁVEIS CATEGÓRICAS =======================')
    x_train_enc, x_val_enc, x_test_enc, y_train_enc, y_val_enc, y_test_enc, enc = encoding(x_train, x_val, x_test, y_train, y_val, y_test)

    print('==================== TREINANDO MODELOS =======================')
    pipe_lr, rfc, pipe_xgb, y_pred_lr, y_pred_rfc, y_pred_xgb, y_proba_lr, y_proba_rfc, y_proba_xgb = train_models(x_train_enc, y_train_enc, x_val_enc)

    print('==================== AVALIANDO MODELOS =======================')
    metrics_lr, metrics_rfc, metrics_xgb = metrics(y_val_enc, y_pred_lr, y_pred_rfc, y_pred_xgb) 

    print('=============== ANÁLISE MÉTRICAS LR ==================')
    for i, j in metrics_lr.items():
        print(f'{i}')
        print(f'{j}\n')

    print('=============== ANÁLISE MÉTRICAS RFC ==================')
    for i, j in metrics_rfc.items():
        print(f'{i}')
        print(f'{j}\n')

    print('=============== ANÁLISE MÉTRICAS XGBoost ==================')
    for i, j in metrics_xgb.items():
        print(f'{i}')
        print(f'{j}\n')

    print('==================== TUNANDO MELHOR MODELO =======================')
    best_model, y_proba_val = ramdonsearch(rfc, x_train_enc, y_train_enc, x_val_enc)

    print('==================== AVALIANDO MODELO FINAL RCF =======================')
    results = evaluate_best_model(y_val_enc, y_proba_val)

    print('=========== RESULTADOS MELHOR MODELO NA VALIDAÇÂO ===============')
    for i, j in results.items():
        print(f'{i}')
        print(f'{j}')

    print('==================== SALVANDO MELHOR MODELO =======================')
    save_model(best_model)

    print('==================== CARREGANDO MELHOR MODELO =======================')
    final_model = load_model()

    print('==================== AVALIANDO MELHOR MODELO NOS TESTES =======================')
    metrics_best_model, y_pred, y_proba = evaluate_test(final_model, x_test_enc, y_test_enc)

    print('============== RESULTADOS MODELO RFC NO TESTE =================')
    for i, j in metrics_best_model.items():
        print(f'{i}')
        print(f'{j}')

    print('==================== MATRIX DE CONFUSÃO MODELO RFC =======================')
    confusion_matrix(y_test_enc, y_pred)

    print('==================== CRIANDO DATASET PARA POWER BI =======================')
    df_bi = create_df(df_bruto, final_model, enc)

    print('==================== CONECTANDO DATASET AO BANCO SQLITE =======================')
    conect_sqlite(df_bi)

    print('===================== CONVERSÃO DO DF FINAL PARA CSV ======================')
    df_bi.to_csv("dataset_bi.csv", index=False)

if __name__ == '__main__':
    main()

    