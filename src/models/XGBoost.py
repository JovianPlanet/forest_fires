from sklearn.model_selection import GridSearchCV
import xgboost as xgb
import joblib
import os

# Importar la función de carga de datos
from src.Sinteticos.Data_Augmentation import Data_Augmentation
from src.utils.Evalua_reportes import calculate_metrics, save_reports

MODELS_DIR = '../../models/XGboost'
REPORTS_DIR = '../../reports/XGboost'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def train_xgboost():
    while True:
        data = input("Introdusca 1 si desea entrenar con Argelia o 0 para portugal: ")
        if data in ['1', '0']:
            x_train, y_train, x_val, y_val, x_test, y_test = Data_Augmentation(data)
            break
        else:
            print("Entrada inválida. Por favor, ingrese '1' o '0'.")

    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    }

    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )

    print("🧠 Iniciando búsqueda de hiperparámetros...")
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        verbose=2,
        n_jobs=-1
    )
    grid_search.fit(x_train, y_train)
    best_xgb_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    print(f"\nMejores parámetros encontrados: {best_params}")

    # ---------- VALIDACIÓN ----------
    y_val_pred = best_xgb_model.predict(x_val)
    y_val_proba = best_xgb_model.predict_proba(x_val)[:, 1]
    metrics_val = calculate_metrics(y_val, y_val_pred, y_val_proba)

    print("\n📊 Resultados en VALIDACIÓN:")
    for k, v in metrics_val.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

    # ---------- TEST ----------
    y_test_pred = best_xgb_model.predict(x_test)
    y_test_proba = best_xgb_model.predict_proba(x_test)[:, 1]
    metrics_test = calculate_metrics(y_test, y_test_pred, y_test_proba)

    print("\n📊 Resultados en TEST:")
    for k, v in metrics_test.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (TEST):\n", metrics_test['cm'])

    # ---------- Guardar modelo ----------
    model_filename = os.path.join(MODELS_DIR, 'xgboost_classifier_tuned.joblib')
    joblib.dump(best_xgb_model, model_filename)
    print(f"Modelo guardado en: {model_filename}")

    # ---------- Guardar métricas ----------
    # Copiar las métricas para no romper el formateo
    metrics_val_save = metrics_val.copy()
    metrics_val_save["y_true"] = y_val
    metrics_val_save["y_proba"] = y_val_proba

    metrics_test_save = metrics_test.copy()
    metrics_test_save["y_true"] = y_test
    metrics_test_save["y_proba"] = y_test_proba


    save_reports(
        metrics_val_save,
        metrics_test_save,
        REPORTS_DIR,
        best_params,
        data,
        'xgboost_metrics_tuned.txt',
        "\nResultados del modelo XGBoost (Clasificación Binaria)\n",
        'XGBoost')

if __name__ == "__main__":
    train_xgboost()
