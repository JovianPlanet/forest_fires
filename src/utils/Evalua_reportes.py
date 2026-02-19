import torch
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    confusion_matrix, precision_score, recall_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import roc_curve, precision_recall_curve
import json

# --- Funciones de Métricas y Evaluación ---
def calculate_metrics(y_true, y_pred, y_proba):
    """Calcula métricas: accuracy, f1, AUC, precision, recall, especificidad"""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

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
        "report": classification_report(y_true, y_pred),
        "y_proba": y_proba
    }


def evaluate_model(model, dataloader, device):
    """Evalúa el modelo en un conjunto de datos y devuelve predicciones y etiquetas."""
    model.eval()
    all_preds = []
    all_probas = []
    all_labels = []
    with torch.no_grad():
        for data, labels in dataloader:
            data, labels = data.to(device), labels.to(device)

            outputs = model(data)

            # Guardar probabilidades y predicciones
            probas = outputs.squeeze().cpu().numpy()
            preds = (probas > 0.5).astype(int)

            all_probas.extend(probas)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probas)


def save_reports(metrics_val, metrics_test, reports_dir, config, data, NombreTXT,
                 title, model_name,Clases=None):
    if data == '0':
        data = 'Portugal'
    elif data == '1':
        data = 'Argelia'
    elif data== '2':
        data = 'Portugal + Argelia'
    else: data=''

    os.makedirs(reports_dir, exist_ok=True)
    metrics_filename = os.path.join(reports_dir, NombreTXT)

    def _format_value(v):
        if v is None:
            return 'None'
        if isinstance(v, (np.integer, np.floating)):
            return f"{float(v):.4f}"
        if isinstance(v, (int, float)):
            return f"{v:.4f}"
        if isinstance(v, np.ndarray):
            return np.array2string(v, precision=4)
        try:
            return f"{float(v):.4f}"
        except Exception:
            try:
                return str(v)
            except Exception:
                return repr(v)

    with open(metrics_filename, 'w', encoding='utf-8') as f:
        f.write(title)
        f.write(f"Base de datos utilizada: {data}\n\n")
        if Clases == '0':
            f.write(f"Clases utilizadas: 'temperature', 'rh', 'ws', 'rain'\n\n")
        try:
            f.write("Hiperparámetros: " + json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n")
        except Exception:
            f.write(f"Hiperparámetros: {str(config)}\n")

        # ----- VALIDACIÓN -----
        f.write("\n--- VALIDACIÓN ---\n")
        for k, v in metrics_val.items():
            if k in ['cm', 'report', 'y_true', 'y_proba']:
                continue
            f.write(f"{k.capitalize()}: {_format_value(v)}\n")
        f.write("\nReporte de clasificación (VALIDACIÓN):\n")
        f.write(str(metrics_val.get('report', '')) + "\n")
        f.write("\nMatriz de confusión (VALIDACIÓN):\n")
        f.write(np.array2string(metrics_val.get('cm', np.array([]))))

        # ----- TEST -----
        f.write("\n\n--- TEST ---\n")
        for k, v in metrics_test.items():
            if k in ['cm', 'report', 'y_true', 'y_proba']:
                continue
            f.write(f"{k.capitalize()}: {_format_value(v)}\n")
        f.write("\nReporte de clasificación (TEST):\n")
        f.write(str(metrics_test.get('report', '')) + "\n")
        f.write("\nMatriz de confusión (TEST):\n")
        f.write(np.array2string(metrics_test.get('cm', np.array([]))))

    print(f"\nMétricas guardadas en: {metrics_filename}")

    # === VALIDACIÓN ===
    cm = metrics_val.get('cm')
    if cm is not None:
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No Fire", "Fire"], yticklabels=["No Fire", "Fire"])
        plt.xlabel("Predicción")
        plt.ylabel("Real")
        plt.title(f"Matriz de confusión (VALIDACIÓN) - {model_name}")
        plt.savefig(os.path.join(reports_dir, f"{model_name.lower()}_confusion_matrix_val.png"))
        plt.close()

    y_true = metrics_val.get('y_true')
    y_proba = metrics_val.get('y_proba')
    if y_true is not None and y_proba is not None:
        y_true = np.array(y_true)
        y_proba = np.array(y_proba)
        try:
            auc = float(metrics_val.get('auc', roc_auc_score(y_true, y_proba)))
        except Exception:
            auc = None

        fpr, tpr, _ = roc_curve(y_true, y_proba)
        plt.figure(figsize=(7, 6))
        label = f"ROC curve (AUC = {auc:.4f})" if auc is not None else "ROC curve"
        plt.plot(fpr, tpr, label=label)
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"Curva ROC (VALIDACIÓN) - {model_name}")
        plt.legend()
        plt.savefig(os.path.join(reports_dir, f"{model_name.lower()}_roc_curve_val.png"))
        plt.close()

        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        plt.figure(figsize=(7, 6))
        plt.plot(rec, prec, label="Precision-Recall curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Curva Precisión-Recall (VALIDACIÓN) - {model_name}")
        plt.savefig(os.path.join(reports_dir, f"{model_name.lower()}_pr_curve_val.png"))
        plt.close()

    # === TEST ===
    cm_test = metrics_test.get('cm')
    if cm_test is not None:
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm_test, annot=True, fmt="d", cmap="Greens",
                    xticklabels=["No Fire", "Fire"], yticklabels=["No Fire", "Fire"])
        plt.xlabel("Predicción")
        plt.ylabel("Real")
        plt.title(f"Matriz de confusión (TEST) - {model_name}")
        plt.savefig(os.path.join(reports_dir, f"{model_name.lower()}_confusion_matrix_test.png"))
        plt.close()

    y_true_t = metrics_test.get('y_true')
    y_proba_t = metrics_test.get('y_proba')
    if y_true_t is not None and y_proba_t is not None:
        y_true_t = np.array(y_true_t)
        y_proba_t = np.array(y_proba_t)
        try:
            auc_t = float(metrics_test.get('auc', roc_auc_score(y_true_t, y_proba_t)))
        except Exception:
            auc_t = None

        fpr_t, tpr_t, _ = roc_curve(y_true_t, y_proba_t)
        plt.figure(figsize=(7, 6))
        label = f"ROC curve (AUC = {auc_t:.4f})" if auc_t is not None else "ROC curve"
        plt.plot(fpr_t, tpr_t, label=label, color="green")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"Curva ROC (TEST) - {model_name}")
        plt.legend()
        plt.savefig(os.path.join(reports_dir, f"{model_name.lower()}_roc_curve_test.png"))
        plt.close()

        prec_t, rec_t, _ = precision_recall_curve(y_true_t, y_proba_t)
        plt.figure(figsize=(7, 6))
        plt.plot(rec_t, prec_t, label="Precision-Recall curve", color="green")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Curva Precisión-Recall (TEST) - {model_name}")
        plt.savefig(os.path.join(reports_dir, f"{model_name.lower()}_pr_curve_test.png"))
        plt.close()

    print(f"Reportes gráficos (VALIDACIÓN y TEST) guardados en: {reports_dir}")