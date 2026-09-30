import torch
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    confusion_matrix, precision_score, recall_score
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import roc_curve, precision_recall_curve
import json

# --- Funciones de Métricas y Evaluación ---
def calculate_metrics(y_true, y_pred, y_proba):
    """
    Calcula métricas: accuracy, f1, AUC, precision, recall, especificidad.

    CORRECCIÓN: ahora incluye y_true en el dict de retorno para que
    save_reports() siempre pueda generar las curvas ROC y PR,
    independientemente de desde dónde se llame (train_mlp o
    run_synthetic_analysis).
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_proba)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)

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
        "report": classification_report(y_true, y_pred, zero_division=0),
        "y_true": y_true,  # ← CORRECCIÓN: siempre presente
        "y_proba": y_proba,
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
                 title, model_name, Clases=None):

    if data == '0':
        data = 'Portugal'
    elif data == '1':
        data = 'Argelia'
    elif data == '2':
        data = 'Portugal + Argelia'
    else:
        data = ''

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

    # ── TXT de métricas ──────────────────────────────────────────────────────
    with open(metrics_filename, 'w', encoding='utf-8') as f:
        f.write(title)
        f.write(f"Base de datos utilizada: {data}\n\n")
        if Clases == '0':
            f.write("Clases utilizadas: 'temperature', 'rh', 'ws', 'rain'\n\n")
        try:
            f.write("Hiperparámetros: " + json.dumps(
                config, ensure_ascii=False, indent=2, default=str) + "\n")
        except Exception:
            f.write(f"Hiperparámetros: {str(config)}\n")

        # VALIDACIÓN
        f.write("\n--- VALIDACIÓN ---\n")
        for k, v in metrics_val.items():
            if k in ('cm', 'report', 'y_true', 'y_proba'):
                continue
            f.write(f"{k.capitalize()}: {_format_value(v)}\n")
        f.write("\nReporte de clasificación (VALIDACIÓN):\n")
        f.write(str(metrics_val.get('report', '')) + "\n")
        f.write("\nMatriz de confusión (VALIDACIÓN):\n")
        f.write(np.array2string(metrics_val.get('cm', np.array([]))))

        # TEST
        f.write("\n\n--- TEST ---\n")
        for k, v in metrics_test.items():
            if k in ('cm', 'report', 'y_true', 'y_proba'):
                continue
            f.write(f"{k.capitalize()}: {_format_value(v)}\n")
        f.write("\nReporte de clasificación (TEST):\n")
        f.write(str(metrics_test.get('report', '')) + "\n")
        f.write("\nMatriz de confusión (TEST):\n")
        f.write(np.array2string(metrics_test.get('cm', np.array([]))))

    print(f"\nMétricas guardadas en: {metrics_filename}")

    # ── Helper interno ───────────────────────────────────────────────────────
    def _save_fig(fig_path):
        """Guarda SVG y PNG (300 dpi) de la figura activa."""
        fig_path = str(fig_path)
        png_path = fig_path.replace('.svg', '.png')
        try:
            plt.savefig(fig_path)
            plt.savefig(png_path, dpi=300, bbox_inches='tight')
            print(f"  ✅ Gráfica guardada: {fig_path}")
        except Exception as e:
            print(f"  ❌ Error al guardar {fig_path}: {e}")
        finally:
            plt.close()

    # ── VALIDACIÓN — Matriz de confusión ────────────────────────────────────
    try:
        cm = metrics_val.get('cm')
        if cm is None:
            print("⚠️  [VAL] cm es None — se omite matriz de confusión")
        else:
            cm = np.array(cm)
            print(f"  DEBUG [VAL] cm shape: {cm.shape}, dtype: {cm.dtype}")
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["No Fire", "Fire"],
                        yticklabels=["No Fire", "Fire"])
            plt.xlabel("Predicción")
            plt.ylabel("Real")
            plt.title(f"Matriz de confusión (VALIDACIÓN) - {model_name}")
            _save_fig(os.path.join(reports_dir,
                                   f"{model_name.lower()}_confusion_matrix_val.svg"))
    except Exception as e:
        print(f"❌ Error en CM VAL: {e}")

    # ── VALIDACIÓN — Curvas ROC y PR ─────────────────────────────────────────
    try:
        y_true  = metrics_val.get('y_true')
        y_proba = metrics_val.get('y_proba')

        print(f"  DEBUG [VAL] y_true  type={type(y_true)},  "
              f"value={None if y_true  is None else y_true[:5]}")
        print(f"  DEBUG [VAL] y_proba type={type(y_proba)}, "
              f"value={None if y_proba is None else y_proba[:5]}")

        if y_true is None or y_proba is None:
            print("⚠️  [VAL] y_true o y_proba es None — se omiten curvas ROC/PR")
        else:
            y_true  = np.array(y_true).ravel()
            y_proba = np.array(y_proba).ravel()

            auc = float(metrics_val.get('auc', roc_auc_score(y_true, y_proba)))

            # ROC
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            plt.figure(figsize=(7, 6))
            plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.4f})")
            plt.plot([0, 1], [0, 1], "k--")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"Curva ROC (VALIDACIÓN) - {model_name}")
            plt.legend()
            _save_fig(os.path.join(reports_dir,
                                   f"{model_name.lower()}_roc_curve_val.svg"))

            # PR
            prec, rec, _ = precision_recall_curve(y_true, y_proba)
            plt.figure(figsize=(7, 6))
            plt.plot(rec, prec, label="Precision-Recall curve")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"Curva Precisión-Recall (VALIDACIÓN) - {model_name}")
            plt.legend()
            _save_fig(os.path.join(reports_dir,
                                   f"{model_name.lower()}_pr_curve_val.svg"))

    except Exception as e:
        print(f"❌ Error en curvas VAL: {e}")

    # ── TEST — Matriz de confusión ───────────────────────────────────────────
    try:
        cm_test = metrics_test.get('cm')
        if cm_test is None:
            print("⚠️  [TEST] cm es None — se omite matriz de confusión")
        else:
            cm_test = np.array(cm_test)
            print(f"  DEBUG [TEST] cm shape: {cm_test.shape}, dtype: {cm_test.dtype}")
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm_test, annot=True, fmt="d", cmap="Greens",
                        xticklabels=["No Fire", "Fire"],
                        yticklabels=["No Fire", "Fire"])
            plt.xlabel("Predicción")
            plt.ylabel("Real")
            plt.title(f"Matriz de confusión (TEST) - {model_name}")
            _save_fig(os.path.join(reports_dir,
                                   f"{model_name.lower()}_confusion_matrix_test.svg"))
    except Exception as e:
        print(f"❌ Error en CM TEST: {e}")

    # ── TEST — Curvas ROC y PR ───────────────────────────────────────────────
    try:
        y_true_t  = metrics_test.get('y_true')
        y_proba_t = metrics_test.get('y_proba')

        print(f"  DEBUG [TEST] y_true  type={type(y_true_t)},  "
              f"value={None if y_true_t  is None else y_true_t[:5]}")
        print(f"  DEBUG [TEST] y_proba type={type(y_proba_t)}, "
              f"value={None if y_proba_t is None else y_proba_t[:5]}")

        if y_true_t is None or y_proba_t is None:
            print("⚠️  [TEST] y_true o y_proba es None — se omiten curvas ROC/PR")
        else:
            y_true_t  = np.array(y_true_t).ravel()
            y_proba_t = np.array(y_proba_t).ravel()

            auc_t = float(metrics_test.get('auc', roc_auc_score(y_true_t, y_proba_t)))

            # ROC
            fpr_t, tpr_t, _ = roc_curve(y_true_t, y_proba_t)
            plt.figure(figsize=(7, 6))
            plt.plot(fpr_t, tpr_t,
                     label=f"ROC curve (AUC = {auc_t:.4f})", color="green")
            plt.plot([0, 1], [0, 1], "k--")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"Curva ROC (TEST) - {model_name}")
            plt.legend()
            _save_fig(os.path.join(reports_dir,
                                   f"{model_name.lower()}_roc_curve_test.svg"))

            # PR
            prec_t, rec_t, _ = precision_recall_curve(y_true_t, y_proba_t)
            plt.figure(figsize=(7, 6))
            plt.plot(rec_t, prec_t,
                     label="Precision-Recall curve", color="green")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"Curva Precisión-Recall (TEST) - {model_name}")
            plt.legend()
            _save_fig(os.path.join(reports_dir,
                                   f"{model_name.lower()}_pr_curve_test.svg"))

    except Exception as e:
        print(f"❌ Error en curvas TEST: {e}")

    print(f"Reportes gráficos (VALIDACIÓN y TEST) guardados en: {reports_dir}")