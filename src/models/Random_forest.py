import os
import joblib
import optuna
import shap
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.utils.Evalua_reportes import calculate_metrics, save_reports
from src.utils.utils import init_Data

# --- Configuración de rutas ---
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "../../models/RandomForest"
REPORTS_DIR = BASE_DIR / "../../reports/RandomForest"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# --- Configuración de métrica para "mejor modelo" (fácil de cambiar) ---
BEST_MODEL_METRIC = 'f1'  # Cambiar aquí: 'f1', 'auc', 'accuracy', 'precision', 'recall'


def get_feature_names(x_train):
    if hasattr(x_train, 'columns'):
        return list(x_train.columns)
    return [f'feature_{i}' for i in range(x_train.shape[1])]


def save_feature_index_txt(feature_names, path):
    with open(path, 'w', encoding='utf-8') as f:
        for idx, name in enumerate(feature_names):
            f.write(f'{idx}: {name}\n')

def run_synthetic_analysis_rf(x_train, y_train, x_val, y_val, x_test, y_test, best_params):
    """
    Entrena varios modelos Random Forest aumentando gradualmente el número de datos sintéticos.
    Encuentra el mejor modelo basado en la métrica configurada y guarda solo ese.
    """
    print("\n📈 Iniciando análisis progresivo con datos sintéticos (Random Forest)...")
    print(f"🎯 Métrica para mejor modelo: {BEST_MODEL_METRIC.upper()}")
    
    # Separar por clase
    synth_class_0 = x_train[np.array(y_train) == 0]
    synth_class_1 = x_train[np.array(y_train) == 1]
    n_synth_per_class = min(len(synth_class_0), len(synth_class_1))

    step = 25
    subset_sizes = list(range(0, n_synth_per_class + step, step))
    results_val, results_test = [], []
    
    # Variables para trackear el mejor modelo
    best_score = -1
    best_model = None
    best_model_info = None

    print(f"Rango de tamaños sintéticos por clase: {subset_sizes}")

    for n in subset_sizes:
        # Subconjuntos balanceados
        sub_0 = synth_class_0[:n]
        sub_1 = synth_class_1[:n]

        if len(sub_0) == 0 and len(sub_1) == 0:
            continue

        x_train_sub = np.vstack((sub_0, sub_1))
        y_train_sub = np.array([0] * len(sub_0) + [1] * len(sub_1))

        # Crear modelo con mejores hiperparámetros
        model = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **best_params
        )

        # Entrenamiento directo sin validación cruzada para este análisis
        model.fit(x_train_sub, y_train_sub)

        # Evaluación en validación y test
        y_val_pred = model.predict(x_val)
        y_val_proba = model.predict_proba(x_val)[:, 1] if hasattr(model, 'predict_proba') else y_val_pred
        y_test_pred = model.predict(x_test)
        y_test_proba = model.predict_proba(x_test)[:, 1] if hasattr(model, 'predict_proba') else y_test_pred

        mv = calculate_metrics(y_val, y_val_pred, y_val_proba)
        mt = calculate_metrics(y_test, y_test_pred, y_test_proba)

        results_val.append({**mv, "n_synth": n * 2})
        results_test.append({**mt, "n_synth": n * 2})

        # Verificar si es el mejor modelo
        current_score = mv[BEST_MODEL_METRIC]
        if current_score > best_score:
            best_score = current_score
            best_model = model
            best_model_info = {
                'n_synth': n * 2,
                'val_metrics': mv,
                'test_metrics': mt,
                'x_train_sub': x_train_sub,
                'y_train_sub': y_train_sub
            }

        print(f"✔ {n*2} sintéticos → Val F1: {mv['f1']:.3f}, Test F1: {mt['f1']:.3f} (Mejor {BEST_MODEL_METRIC}: {current_score:.3f})")

    # Guardar el mejor modelo
    if best_model is not None:
        model_filename = MODELS_DIR / 'random_forest_classifier_tuned.joblib'
        joblib.dump(best_model, model_filename)
        print(f"\n🏆 Mejor modelo guardado ({BEST_MODEL_METRIC}={best_score:.3f}) con {best_model_info['n_synth']} sintéticos")
        print(f"📁 Guardado en: {model_filename}")
        
        # Generar SHAP solo para el mejor modelo
        print("🔍 Generando análisis SHAP para el mejor modelo...")
        generate_shap_analysis(best_model, best_model_info['x_train_sub'], x_val)

    # Generar gráficas y guardar CSVs
    save_analysis_results(results_val, results_test)
    
    return best_model, best_model_info


def generate_shap_analysis(model, x_train_sub, x_val):
    """Genera análisis SHAP solo para el mejor modelo"""
    feature_names = get_feature_names(x_train_sub)
    
    # Importancia de características
    importances = model.feature_importances_
    plt.figure(figsize=(8, 5))
    plt.barh(feature_names, importances)
    plt.xlabel('Importancia')
    plt.title('Importancia de características (Random Forest - Mejor Modelo)')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'random_forest_feature_importance.png')
    plt.close()
    
    # SHAP análisis
    explainer = shap.Explainer(model, x_train_sub)
    shap_values = explainer(x_val)
    shap.summary_plot(shap_values, x_val, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'random_forest_shap_summary.png')
    plt.close()
    
    # Guardar índice de características
    save_feature_index_txt(feature_names, MODELS_DIR / 'random_forest_features_index.txt')


def save_analysis_results(results_val, results_test):
    """Guarda gráficas y CSVs del análisis sintético"""
    metrics = ["accuracy", "f1", "auc", "precision", "recall", "specificity"]
    
    for results, tag in [(results_val, "val"), (results_test, "test")]:
        # Gráficas
        x_values = [r["n_synth"] for r in results]
        n_ticks = max(1, len(x_values))
        width_per_tick = 0.6
        min_width, max_width = 8, 24
        fig_width = min(max_width, max(min_width, n_ticks * width_per_tick))
        
        plt.figure(figsize=(fig_width, 6))
        for m in metrics:
            plt.plot(x_values, [r[m] for r in results], marker='o', label=m.capitalize())
        plt.xlabel("Número total de datos sintéticos (por clase * 2)")
        plt.ylabel("Valor de la métrica")
        plt.title(f"Rendimiento del Random Forest vs número de datos sintéticos ({tag.upper()})")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.xticks(x_values, rotation=90)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / f"random_forest_synthetic_vs_metrics_{tag}.svg")
        plt.close()

        # CSVs
        csv_file = REPORTS_DIR / f"random_forest_synthetic_results_{tag}.csv"
        fieldnames = ["n_synth"] + metrics + ["confusion_matrix"]
        with open(csv_file, 'w', newline='', encoding='utf-8') as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                cm = r.get('cm')
                cm_str = ''
                try:
                    if cm is not None:
                        cm_arr = np.array(cm)
                        cm_str = np.array2string(cm_arr, separator=',')
                except Exception:
                    cm_str = str(cm)

                row = {k: (r.get(k) if k in r else '') for k in fieldnames}
                row['n_synth'] = r.get('n_synth', '')
                row['confusion_matrix'] = cm_str
                writer.writerow(row)

        print(f"📊 CSV guardado: {csv_file}")

    print(f"📈 Gráficas guardadas en: {REPORTS_DIR}")


def objective(trial, x_train, y_train):
    param = {
        'random_state': 42,
        'n_jobs': -1,
        'n_estimators': trial.suggest_int('n_estimators', 100, 300),
        'max_depth': trial.suggest_int('max_depth', 10, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 4),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2'])
    }
    model = RandomForestClassifier(**param)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(model, x_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
    return np.mean(score)

def train_random_forest():
    # --- 1. Carga de Datos ---
    data, x_train, y_train, x_val, y_val, x_test, y_test = init_Data()
    
    # Pregunta de análisis sintético
    gen_synth_plot = input(
        "\n¿Deseas generar las gráficas de rendimiento según el número de datos sintéticos? (s/n): ").strip().lower()
    if gen_synth_plot == "s":
        print("🔁 Se generarán los experimentos incrementales con datos sintéticos tras la optimización...")

    # --- 2. Optimización de hiperparámetros con Optuna ---
    print("🔎 Optimizando hiperparámetros con Optuna...")
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, x_train, y_train), n_trials=30)
    best_params = study.best_params
    print(f"Mejores hiperparámetros encontrados: {best_params}")

    if gen_synth_plot == "s":
        # --- 3. Análisis sintético y guardado del mejor modelo ---
        best_model, best_model_info = run_synthetic_analysis_rf(
            x_train, y_train, x_val, y_val, x_test, y_test, best_params
        )
        
        # Usar las métricas del mejor modelo para los reportes
        metrics_val = best_model_info['val_metrics']
        metrics_test = best_model_info['test_metrics']
        
        # Extraer probabilidades de las métricas para los reportes
        y_val_proba = metrics_val.get('y_proba', [])
        y_test_proba = metrics_test.get('y_proba', [])
        
        print(f"\n📊 Resultados del MEJOR MODELO ({best_model_info['n_synth']} sintéticos):")
        print("\n📊 Resultados en VALIDACIÓN:")
        for k, v in metrics_val.items():
            if k not in ['cm', 'report', 'y_proba']:
                print(f"  {k.capitalize()}: {v:.4f}")
        print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

        print("\n📊 Resultados en TEST:")
        for k, v in metrics_test.items():
            if k not in ['cm', 'report', 'y_proba']:
                print(f"  {k.capitalize()}: {v:.4f}")
        print("Matriz de confusión (TEST):\n", metrics_test['cm'])
        
    else:
        # --- 3. Entrenamiento tradicional (sin análisis sintético) ---
        best_rf_model = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **best_params
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(best_rf_model, x_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
        print(f"F1 promedio (5-fold CV): {np.mean(cv_scores):.4f}")
        best_rf_model.fit(x_train, y_train)

        # Guardar modelo tradicional
        model_filename = MODELS_DIR / 'random_forest_classifier_tuned.joblib'
        joblib.dump(best_rf_model, model_filename)
        print(f"\nModelo guardado en: {model_filename}")

        # Generar SHAP para modelo tradicional
        print("🔍 Generando análisis SHAP...")
        generate_shap_analysis(best_rf_model, x_train, x_val)

        # Evaluaciones tradicionales
        y_val_pred = best_rf_model.predict(x_val)
        y_val_proba = best_rf_model.predict_proba(x_val)[:, 1]
        metrics_val = calculate_metrics(y_val, y_val_pred, y_val_proba)

        y_test_pred = best_rf_model.predict(x_test)
        y_test_proba = best_rf_model.predict_proba(x_test)[:, 1]
        metrics_test = calculate_metrics(y_test, y_test_pred, y_test_proba)

        print("\n📊 Resultados en VALIDACIÓN:")
        for k, v in metrics_val.items():
            if k not in ['cm', 'report']:
                print(f"  {k.capitalize()}: {v:.4f}")
        print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

        print("\n📊 Resultados en TEST:")
        for k, v in metrics_test.items():
            if k not in ['cm', 'report']:
                print(f"  {k.capitalize()}: {v:.4f}")
        print("Matriz de confusión (TEST):\n", metrics_test['cm'])

    # --- 4. Guardar Reportes ---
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
        'random_forest_metrics_tuned.txt',
        "\nResultados del modelo Random Forest (Clasificación Binaria)\n",
        'Random forest')

if __name__ == "__main__":
    train_random_forest()