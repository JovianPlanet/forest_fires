from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    confusion_matrix, precision_score, recall_score
)
import xgboost as xgb
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Importar la función de carga de datos
from src.Sinteticos.Data_Augmentation import Data_Augmentation

MODELS_DIR = '../../models/XGboost'
REPORTS_DIR = '../../reports/XGboost'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def calculate_metrics(y_true, y_pred, y_proba):
    """Calcula métricas: accuracy, f1, AUC, precision, recall, especificidad"""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    # Calcular especificidad = TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0

    return {
        "accuracy": acc,
        "f1": f1,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "cm": cm,
        "report": classification_report(y_true, y_pred)
    }
"""

---------------Modelo---------------

"""

def train_xgboost():
    while True:
        Data = input("Introdusca 1 si desea entrenar con Argelia o 0 para portugal: ")
        if Data in ['1', '0']:
            x_train, y_train, x_val, y_val, x_test, y_test = Data_Augmentation(Data)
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
    print(f"\nMejores parámetros encontrados: {grid_search.best_params_}")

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
    metrics_filename = os.path.join(REPORTS_DIR, 'xgboost_metrics_tuned.txt')
    with open(metrics_filename, 'w') as f:
        f.write("Resultados del modelo XGBoost (Clasificación Binaria)\n")
        f.write("\n--- VALIDACIÓN ---\n")
        for k, v in metrics_val.items():
            if k not in ['cm', 'report']:
                f.write(f"{k.capitalize()}: {v:.4f}\n")
        f.write("\nReporte de clasificación (VALIDACIÓN):\n")
        f.write(metrics_val['report'])
        f.write("\nMatriz de confusión (VALIDACIÓN):\n")
        f.write(np.array2string(metrics_val['cm']))

        f.write("\n\n--- TEST ---\n")
        for k, v in metrics_test.items():
            if k not in ['cm', 'report']:
                f.write(f"{k.capitalize()}: {v:.4f}\n")
        f.write("\nReporte de clasificación (TEST):\n")
        f.write(metrics_test['report'])
        f.write("\nMatriz de confusión (TEST):\n")
        f.write(np.array2string(metrics_test['cm']))
    print(f"Métricas guardadas en: {metrics_filename}")

    # ---------- Graficar solo validación ----------
    plt.figure(figsize=(6, 5))
    sns.heatmap(metrics_val['cm'], annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Fire", "Fire"],
                yticklabels=["No Fire", "Fire"])
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.title("Matriz de confusión (VALIDACIÓN) - XGBoost")
    cm_plot = os.path.join(REPORTS_DIR, "xgboost_confusion_matrix_val.png")
    plt.savefig(cm_plot)
    plt.close()

    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr, tpr, _ = roc_curve(y_val, y_val_proba)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {metrics_val['auc']:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Curva ROC (VALIDACIÓN) - XGBoost")
    plt.legend()
    roc_plot = os.path.join(REPORTS_DIR, "xgboost_roc_curve_val.png")
    plt.savefig(roc_plot)
    plt.close()

    prec, rec, _ = precision_recall_curve(y_val, y_val_proba)
    plt.figure(figsize=(7, 6))
    plt.plot(rec, prec, label="Precision-Recall curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Curva Precisión-Recall (VALIDACIÓN) - XGBoost")
    pr_plot = os.path.join(REPORTS_DIR, "xgboost_pr_curve_val.png")
    plt.savefig(pr_plot)
    plt.close()

    print(f"Reportes gráficos (VALIDACIÓN) guardados en: {REPORTS_DIR}")


if __name__ == "__main__":
    train_xgboost()
