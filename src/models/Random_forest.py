from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    confusion_matrix, precision_score, recall_score
)
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Importar la función de carga de datos
from src.Sinteticos.Data_Augmentation import Data_Augmentation
from src.utils.Evalua_reportes import calculate_metrics, save_reports


# --- Directorios para guardar el modelo y los reportes ---
MODELS_DIR = '../../models/RandomForest'
REPORTS_DIR = '../../reports/RandomForest'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def train_random_forest():
    # --- 1. Carga de Datos ---
    while True:
        Data = input("Introdusca 1 si desea entrenar con Argelia o 0 para portugal: ")
        if Data in ['1', '0']:
            x_train, y_train, x_val, y_val, x_test, y_test = Data_Augmentation(Data)
            break
        else:
            print("Entrada inválida. Por favor, ingrese '1' o '0'.")

    # --- 2. Búsqueda de Hiperparámetros ---
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }

    rf_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )

    print("🧠 Iniciando búsqueda de hiperparámetros para Random Forest...")
    grid_search = GridSearchCV(
        estimator=rf_model,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        verbose=2,
        n_jobs=-1
    )
    grid_search.fit(x_train, y_train)
    best_rf_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    print(f"\nMejores parámetros encontrados: {best_params}")

    # --- 3. Evaluación del Modelo ---
    # ---------- VALIDACIÓN ----------
    y_val_pred = best_rf_model.predict(x_val)
    y_val_proba = best_rf_model.predict_proba(x_val)[:, 1]
    metrics_val = calculate_metrics(y_val, y_val_pred, y_val_proba)

    print("\n📊 Resultados en VALIDACIÓN:")
    for k, v in metrics_val.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

    # ---------- TEST ----------
    y_test_pred = best_rf_model.predict(x_test)
    y_test_proba = best_rf_model.predict_proba(x_test)[:, 1]
    metrics_test = calculate_metrics(y_test, y_test_pred, y_test_proba)

    print("\n📊 Resultados en TEST:")
    for k, v in metrics_test.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (TEST):\n", metrics_test['cm'])

    # --- 4. Guardar Modelo y Reportes ---
    model_filename = os.path.join(MODELS_DIR, 'random_forest_classifier_tuned.joblib')
    joblib.dump(best_rf_model, model_filename)
    print(f"\nModelo guardado en: {model_filename}")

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
        Data,
        'random_forest_metrics_tuned.txt',
        "\nResultados del modelo Random Forest (Clasificación Binaria)\n",
        'Random forest')



if __name__ == "__main__":
    train_random_forest()
