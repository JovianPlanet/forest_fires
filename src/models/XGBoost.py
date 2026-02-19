import os
import joblib
import optuna
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
from pathlib import Path
from src.utils.Evalua_reportes import calculate_metrics, save_reports
from src.utils.utils import init_Data, add_synthetic_to_training

# Configuraciones globales
BEST_MODEL_METRIC = 'f1'  # Configurable: 'f1', 'accuracy', 'precision', 'recall', 'auc'
OBJECTIVE = 'binary:logistic'
MODELS_DIR = Path('../../models/XGBoost')
REPORTS_DIR = Path('../../reports/XGBoost')
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def get_feature_names(x_train):
    # Obtener los nombres de las características usadas en el entrenamiento
    # Se obtiene de la función init_Data
    # Se asume que x_train es un numpy array, pero se puede modificar si es DataFrame
    # Aquí se fuerza a pedir los datos con todas las características
    # Si x_train es DataFrame
    if hasattr(x_train, 'columns'):
        return list(x_train.columns)
    # Si es numpy array, devolver nombres estándar
    return [f'feature_{i}' for i in range(x_train.shape[1])]

def save_feature_index_txt(feature_names, path):
    with open(path, 'w', encoding='utf-8') as f:
        for idx, name in enumerate(feature_names):
            f.write(f'{idx}: {name}\n')

def objective(trial, x_train, y_train):
    param = {
        'objective': OBJECTIVE,
        'eval_metric': 'logloss',
        'random_state': 42,
        'n_jobs': -1,
        'n_estimators': trial.suggest_int('n_estimators', 100, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 7),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
        'subsample': trial.suggest_float('subsample', 0.7, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9)
    }
    model = xgb.XGBClassifier(**param)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(model, x_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
    return np.mean(score)

def run_synthetic_analysis_xgb(x_train, y_train, x_val, y_val, x_test, y_test, best_params):
    """
    Entrena varios modelos XGBoost aumentando gradualmente el número de datos sintéticos.
    Encuentra el mejor modelo basado en la métrica configurada y guarda solo ese.
    Sigue exactamente la misma lógica que Random Forest.
    """
    print("\n📈 Iniciando análisis progresivo con datos sintéticos (XGBoost)...")
    print(f"🎯 Métrica para mejor modelo: {BEST_MODEL_METRIC.upper()}")
    
    # Separar por clase (igual que Random Forest)
    synth_class_0 = x_train[np.array(y_train) == 0]
    synth_class_1 = x_train[np.array(y_train) == 1]
    n_synth_per_class = min(len(synth_class_0), len(synth_class_1))

    step = 25
    subset_sizes = list(range(0, n_synth_per_class + step, step))
    print(f"Rango de tamaños sintéticos por clase: {subset_sizes}")

    results_val = []
    results_test = []
    best_model = None
    best_score = -np.inf
    best_model_info = None

    for n in subset_sizes:
        # Subconjuntos balanceados (igual que Random Forest)
        sub_0 = synth_class_0[:n]
        sub_1 = synth_class_1[:n]

        if len(sub_0) == 0 and len(sub_1) == 0:
            continue

        x_train_sub = np.vstack((sub_0, sub_1))
        y_train_sub = np.array([0] * len(sub_0) + [1] * len(sub_1))

        # Crear modelo con mejores hiperparámetros
        model = xgb.XGBClassifier(
            objective=OBJECTIVE,
            eval_metric='logloss',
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
                'score': current_score
            }

        print(f"✔ {n * 2} sintéticos → Val {BEST_MODEL_METRIC.upper()}: {mv[BEST_MODEL_METRIC]:.3f}, "
              f"Test {BEST_MODEL_METRIC.upper()}: {mt[BEST_MODEL_METRIC]:.3f} "
              f"(Mejor {BEST_MODEL_METRIC}: {best_score:.3f})")

    # Guardar el mejor modelo
    model_filename = MODELS_DIR / 'xgboost_classifier_tuned.joblib'
    joblib.dump(best_model, model_filename)
    print(f"\n🏆 Mejor modelo guardado ({BEST_MODEL_METRIC}={best_score:.3f}) con {best_model_info['n_synth']} sintéticos")
    print(f"📁 Guardado en: {model_filename}")

    # Generar análisis SHAP para el mejor modelo
    print("🔍 Generando análisis SHAP para el mejor modelo...")
    generate_shap_analysis_xgb(best_model, x_train, x_val)

    # Guardar resultados en CSV y generar gráficas
    save_analysis_results_xgb(results_val, results_test)

    return best_model, best_model_info

def generate_shap_analysis_xgb(model, x_train, x_val):
    """Genera análisis SHAP para el modelo XGBoost"""
    try:
        feature_names = get_feature_names(x_train)
        
        # Importancias de variables
        importances = model.feature_importances_
        plt.figure(figsize=(10, 8))
        plt.barh(feature_names, importances)
        plt.xlabel('Importancia')
        plt.title('Importancia de características (XGBoost)')
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / 'xgboost_feature_importance.svg', format='svg', bbox_inches='tight')
        plt.close()
        
        # Análisis SHAP
        explainer = shap.Explainer(model, x_train, seed=42)
        shap_values = explainer(x_val)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, x_val, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / 'xgboost_shap_summary.svg', format='svg', bbox_inches='tight')
        plt.close()
        
        # Guardar índice de features
        save_feature_index_txt(feature_names, MODELS_DIR / 'xgboost_features_index.txt')
        
    except Exception as e:
        print(f"⚠️ Error generando SHAP: {e}")

def save_analysis_results_xgb(results_val, results_test):
    """Guarda CSVs con orden y formato requerido y genera gráficas separadas (val/test) + combinada."""
    metrics = ['accuracy', 'f1', 'auc', 'precision', 'recall', 'specificity']

    def _prepare_dataframe(results_list):
        df = pd.DataFrame(results_list)
        # Renombrar matriz de confusión a 'confusion_matrix'
        if 'cm' in df.columns:
            df['confusion_matrix'] = df['cm'].apply(lambda cm: f"[[{cm[0,0]}, {cm[0,1]}],\n [{cm[1,0]}, {cm[1,1]}]]" if cm is not None else '')
            df.drop(columns=['cm', 'report', 'y_proba'], errors='ignore', inplace=True)
        # Asegurar columna n_synth al inicio y orden explícito
        ordered_cols = ['n_synth'] + metrics + ['confusion_matrix']
        # Añadir columnas faltantes si no existen aún
        for col in ordered_cols:
            if col not in df.columns:
                df[col] = ''
        df = df[ordered_cols]
        return df

    df_val = _prepare_dataframe(results_val)
    df_test = _prepare_dataframe(results_test)

    # Guardar CSVs con el formato solicitado
    csv_val_path = REPORTS_DIR / 'xgboost_synthetic_results_val.csv'
    csv_test_path = REPORTS_DIR / 'xgboost_synthetic_results_test.csv'
    df_val.to_csv(csv_val_path, index=False)
    df_test.to_csv(csv_test_path, index=False)
    print(f"📊 CSV guardado: {csv_val_path}")
    print(f"📊 CSV guardado: {csv_test_path}")

    # Gráficas separadas (similar a Random Forest)
    for df, tag in [(df_val, 'val'), (df_test, 'test')]:
        x_values = df['n_synth'].tolist()
        n_ticks = max(1, len(x_values))
        width_per_tick = 0.6
        min_width, max_width = 8, 24
        fig_width = min(max_width, max(min_width, n_ticks * width_per_tick))
        plt.figure(figsize=(fig_width, 6))
        for m in metrics:
            plt.plot(x_values, df[m], marker='o', label=m.capitalize())
        plt.xlabel("Número total de datos sintéticos (por clase * 2)")
        plt.ylabel("Valor de la métrica")
        plt.title(f"Rendimiento XGBoost vs número de datos sintéticos ({tag.upper()})")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.xticks(x_values, rotation=90)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / f"xgboost_synthetic_vs_metrics_{tag}.svg", format='svg', bbox_inches='tight')
        plt.close()

    # Gráfica combinada (mantener la existente para compatibilidad)
    _, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    for i, metric in enumerate(metrics):
        axes[i].plot(df_val['n_synth'], df_val[metric], 'o-', label='Validación', linewidth=2)
        axes[i].plot(df_test['n_synth'], df_test[metric], 's-', label='Test', linewidth=2)
        axes[i].set_xlabel('Número de muestras sintéticas')
        axes[i].set_ylabel(metric.capitalize())
        axes[i].set_title(f'{metric.upper()} vs Datos Sintéticos')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'xgboost_synthetic_analysis.svg', format='svg', bbox_inches='tight')
    plt.close()
    print(f"📈 Gráficas (val/test y combinada) guardadas en: {REPORTS_DIR}")

def find_best_n_trees(model, x_val, y_val):
    """Encuentra el número óptimo de árboles usando validación"""
    val_scores = []
    for n in range(10, model.n_estimators + 1, 10):
        try:
            y_val_proba = model.predict_proba(x_val, iteration_range=(0, n))[:, 1]
            y_val_pred = (y_val_proba > 0.5).astype(int)
            f1 = calculate_metrics(y_val, y_val_pred, y_val_proba)['f1']
            val_scores.append((n, f1))
        except (AttributeError, ValueError, IndexError) as e:
            print(f"⚠️ Error en iteración {n}: {e}")
            break
    
    if val_scores:
        return max(val_scores, key=lambda x: x[1])[0]
    return model.n_estimators

def train_xgboost():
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
        _, best_model_info = run_synthetic_analysis_xgb(
            x_train, y_train, x_val, y_val, x_test, y_test, best_params
        )
        
        # Usar las métricas del mejor modelo para los reportes
        metrics_val = best_model_info['val_metrics']
        metrics_test = best_model_info['test_metrics']
        
        print(f"\n📊 Resultados del MEJOR MODELO ({best_model_info['n_synth']} sintéticos):")
        print("\n📊 Resultados en VALIDACIÓN:")
        for k, v in metrics_val.items():
            if k not in ['cm', 'report', 'y_proba']:
                try:
                    print(f"  {k.capitalize()}: {v:.4f}")
                except (TypeError, ValueError):
                    print(f"  {k.capitalize()}: {v}")
        print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

        print("\n📊 Resultados en TEST:")
        for k, v in metrics_test.items():
            if k not in ['cm', 'report', 'y_proba']:
                try:
                    print(f"  {k.capitalize()}: {v:.4f}")
                except (TypeError, ValueError):
                    print(f"  {k.capitalize()}: {v}")
        print("Matriz de confusión (TEST):\n", metrics_test['cm'])
        
    else:
        # --- 3. Entrenamiento tradicional (sin análisis sintético) ---
        best_xgb_model = xgb.XGBClassifier(
            objective=OBJECTIVE,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
            **best_params
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(best_xgb_model, x_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
        print(f"F1 promedio (5-fold CV): {np.mean(cv_scores):.4f}")
        
        # Entrenamiento con early stopping manual
        best_xgb_model.fit(x_train, y_train, verbose=False)
        best_n = find_best_n_trees(best_xgb_model, x_val, y_val)
        print(f"Mejor número de árboles según validación: {best_n}")

        # Guardar modelo tradicional
        model_filename = MODELS_DIR / 'xgboost_classifier_tuned.joblib'
        joblib.dump(best_xgb_model, model_filename)
        print(f"\nModelo guardado en: {model_filename}")

        # Generar SHAP para modelo tradicional
        print("🔍 Generando análisis SHAP...")
        generate_shap_analysis_xgb(best_xgb_model, x_train, x_val)

        # Evaluaciones tradicionales con best_n
        y_val_proba = best_xgb_model.predict_proba(x_val, iteration_range=(0, best_n))[:, 1]
        y_val_pred = (y_val_proba > 0.5).astype(int)
        metrics_val = calculate_metrics(y_val, y_val_pred, y_val_proba)

        y_test_proba = best_xgb_model.predict_proba(x_test, iteration_range=(0, best_n))[:, 1]
        y_test_pred = (y_test_proba > 0.5).astype(int)
        metrics_test = calculate_metrics(y_test, y_test_pred, y_test_proba)

        print("\n📊 Resultados en VALIDACIÓN:")
        for k, v in metrics_val.items():
            if k not in ['cm', 'report', 'y_proba']:
                try:
                    print(f"  {k.capitalize()}: {v:.4f}")
                except (TypeError, ValueError):
                    print(f"  {k.capitalize()}: {v}")
        print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

        print("\n📊 Resultados en TEST:")
        for k, v in metrics_test.items():
            if k not in ['cm', 'report', 'y_proba']:
                try:
                    print(f"  {k.capitalize()}: {v:.4f}")
                except (TypeError, ValueError):
                    print(f"  {k.capitalize()}: {v}")
        print("Matriz de confusión (TEST):\n", metrics_test['cm'])

    # --- 4. Guardar Reportes ---
    # Extraer probabilidades de las métricas si están disponibles
    y_val_proba = metrics_val.get('y_proba', [])
    y_test_proba = metrics_test.get('y_proba', [])
    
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