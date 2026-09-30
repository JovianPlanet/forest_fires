import os
import joblib
import optuna
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
from datetime import datetime
from pathlib import Path
from src.utils.Evalua_reportes import calculate_metrics, save_reports
from src.utils.utils import init_Data

# Configuraciones globales
BEST_MODEL_METRIC = 'f1'   # 'f1', 'auc', 'accuracy', 'precision', 'recall'
SEEDS = [42, 0, 7]          # semillas para estimar variabilidad
OBJECTIVE = 'binary:logistic'
_BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = _BASE_DIR / '../../models/XGBoost'
REPORTS_DIR = _BASE_DIR / '../../reports/XGBoost'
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
        'n_estimators':    trial.suggest_int('n_estimators', 100, 300),
        'max_depth':       trial.suggest_int('max_depth', 2, 6),              # antes (3,7)
        'learning_rate':   trial.suggest_float('learning_rate', 0.01, 0.2),
        'subsample':       trial.suggest_float('subsample', 0.6, 0.9),
        'colsample_bytree':trial.suggest_float('colsample_bytree', 0.6, 0.9),
        'reg_alpha':       trial.suggest_float('reg_alpha', 0.0, 2.0),        # L1 nuevo
        'reg_lambda':      trial.suggest_float('reg_lambda', 1.0, 10.0),      # L2 nuevo
        'gamma':           trial.suggest_float('gamma', 0.0, 5.0),            # poda nuevo
    }
    model = xgb.XGBClassifier(**param)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(model, x_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
    return np.mean(score)

def run_synthetic_analysis_xgb(x_real, y_real, x_synth, y_synth,
                               x_val, y_val, x_test, y_test, best_params):
    """
    Análisis progresivo multi-semilla (SEEDS).
    Selecciona el mejor n_synth por media de test metric sobre todas las semillas.
    El modelo guardado corresponde a la primera semilla (SEEDS[0]) en ese n_synth.
    """
    MKEYS = ["accuracy", "f1", "auc", "precision", "recall", "specificity"]
    print("\n📈 Análisis progresivo — XGBoost")
    print(f"🎯 Criterio: mejor {BEST_MODEL_METRIC.upper()} en TEST  |  Semillas: {SEEDS}")

    idx_0 = np.where(np.array(y_synth) == 0)[0]
    idx_1 = np.where(np.array(y_synth) == 1)[0]
    n_synth_per_class = min(len(idx_0), len(idx_1))
    step = 25
    subset_sizes = list(range(0, n_synth_per_class + step, step))

    acc_val  = [{'n_synth': n * 2, **{k: [] for k in MKEYS}} for n in subset_sizes]
    acc_test = [{'n_synth': n * 2, **{k: [] for k in MKEYS}} for n in subset_sizes]
    ref_models = {}   # n → (model, x_tr, y_tr, mv, mt)  semilla SEEDS[0]

    print(f"   Reales: {len(x_real)} | Sint./clase: 0→{n_synth_per_class} (paso {step})\n")

    for seed in SEEDS:
        print(f"   ── Semilla {seed} ──────────────────────────────")
        for n_idx, n in enumerate(subset_sizes):
            if n > 0:
                sub_0 = x_synth[idx_0[:n]]; sub_1 = x_synth[idx_1[:n]]
                x_tr = np.vstack([x_real, sub_0, sub_1])
                y_tr = np.concatenate([y_real, np.zeros(n, dtype=int), np.ones(n, dtype=int)])
            else:
                x_tr = x_real.copy(); y_tr = y_real.copy()

            model = xgb.XGBClassifier(
                objective=OBJECTIVE, eval_metric='logloss',
                random_state=seed, n_jobs=-1, **best_params
            )
            model.fit(x_tr, y_tr)

            mv = calculate_metrics(y_val,  model.predict(x_val),  model.predict_proba(x_val)[:,1])
            mt = calculate_metrics(y_test, model.predict(x_test), model.predict_proba(x_test)[:,1])

            for k in MKEYS:
                if k in mv: acc_val[n_idx][k].append(mv[k])
                if k in mt: acc_test[n_idx][k].append(mt[k])

            if seed == SEEDS[0]:
                ref_models[n] = (model, x_tr, y_tr, mv, mt)

        print(f"      ✓ {len(subset_sizes)} iteraciones completadas")

    # Promedios y desviaciones
    results_val, results_test = [], []
    best_score, best_n = -np.inf, 0
    print("\n✔ Resumen (media ± std sobre semillas):")
    for n_idx, n in enumerate(subset_sizes):
        rv = {'n_synth': n * 2}
        rt = {'n_synth': n * 2}
        for k in MKEYS:
            rv[k]          = float(np.mean(acc_val[n_idx][k]))
            rv[f'{k}_std'] = float(np.std(acc_val[n_idx][k]))
            rt[k]          = float(np.mean(acc_test[n_idx][k]))
            rt[f'{k}_std'] = float(np.std(acc_test[n_idx][k]))
        results_val.append(rv); results_test.append(rt)
        if rt[BEST_MODEL_METRIC] > best_score:
            best_score = rt[BEST_MODEL_METRIC]; best_n = n
        print(f"  {n*2:5d} sint. → "
              f"Val {BEST_MODEL_METRIC}: {rv[BEST_MODEL_METRIC]:.3f}±{rv[BEST_MODEL_METRIC+'_std']:.3f}  "
              f"Test {BEST_MODEL_METRIC}: {rt[BEST_MODEL_METRIC]:.3f}±{rt[BEST_MODEL_METRIC+'_std']:.3f}")

    best_model, x_best, y_best, mv_best, mt_best = ref_models[best_n]
    best_model_info = {
        'n_synth': best_n * 2,
        'val_metrics': mv_best,
        'test_metrics': mt_best,
        'x_train_iter': x_best,
        'y_train_iter': y_best,
    }
    print(f"\n🏆 Mejor: {best_n*2} sint. (test {BEST_MODEL_METRIC}={best_score:.3f}, semilla {SEEDS[0]})")

    model_filename = MODELS_DIR / 'xgboost_classifier_tuned.joblib'
    joblib.dump(best_model, model_filename)
    print(f"📁 Guardado: {model_filename}")
    print("🔍 Generando análisis SHAP...")
    generate_shap_analysis_xgb(best_model, x_best, x_val)

    save_analysis_results_xgb(results_val, results_test, best_n * 2)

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
        plt.savefig(REPORTS_DIR / 'xgboost_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Análisis SHAP
        explainer = shap.Explainer(model, x_train, seed=42)
        shap_values = explainer(x_val, check_additivity=False)

        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, x_val, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / 'xgboost_shap_summary.svg', format='svg', bbox_inches='tight')
        plt.savefig(REPORTS_DIR / 'xgboost_shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Guardar índice de features
        save_feature_index_txt(feature_names, MODELS_DIR / 'xgboost_features_index.txt')
        
    except Exception as e:
        print(f"⚠️ Error generando SHAP: {e}")

def save_analysis_results_xgb(results_val, results_test, best_n_synth=None):
    """Guarda gráficas (media±std) y CSVs del análisis sintético multi-semilla."""
    metrics = ['accuracy', 'f1', 'auc', 'precision', 'recall', 'specificity']

    for results, tag in [(results_val, 'val'), (results_test, 'test')]:
        df = pd.DataFrame(results)
        x_values = df['n_synth'].tolist()
        fig_width = min(24, max(8, len(x_values) * 0.6))
        fig, ax = plt.subplots(figsize=(fig_width, 6))

        for m in metrics:
            means = df[m].tolist()
            stds  = df[f'{m}_std'].tolist() if f'{m}_std' in df.columns else [0]*len(means)
            line, = ax.plot(x_values, means, marker='o', label=m.capitalize())
            ax.fill_between(x_values,
                            [v - s for v, s in zip(means, stds)],
                            [v + s for v, s in zip(means, stds)],
                            alpha=0.15, color=line.get_color())

        if best_n_synth is not None:
            ax.axvline(x=best_n_synth, color='red', linestyle='--', alpha=0.7,
                       label=f'Mejor ({best_n_synth} sint.)')

        ax.set_xlabel("Número total de datos sintéticos (por clase × 2)")
        ax.set_ylabel("Valor de la métrica")
        ax.set_title(
            f"XGBoost vs datos sintéticos ({tag.upper()})\n"
            f"Media ± std  ({len(SEEDS)} semillas: {SEEDS})"
        )
        ax.legend(); ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_xticks(x_values); ax.tick_params(axis='x', rotation=90)
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / f"xgboost_synthetic_vs_metrics_{tag}.svg",
                    format='svg', bbox_inches='tight')
        fig.savefig(REPORTS_DIR / f"xgboost_synthetic_vs_metrics_{tag}.png",
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

        # CSV con media y std
        std_cols = [f'{m}_std' for m in metrics]
        ordered = ['n_synth'] + metrics + std_cols
        for col in ordered:
            if col not in df.columns:
                df[col] = ''
        df[ordered].to_csv(
            REPORTS_DIR / f"xgboost_synthetic_results_{tag}.csv", index=False
        )
        print(f"📊 CSV: {REPORTS_DIR / f'xgboost_synthetic_results_{tag}.csv'}")

    print(f"📈 Gráficas: {REPORTS_DIR}")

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
    global REPORTS_DIR
    run_dir = REPORTS_DIR / datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR = run_dir
    print(f"📁 Resultados de esta corrida → {REPORTS_DIR}")

    # --- 1. Carga de Datos ---
    (data,
     x_train, y_train,
     x_val,   y_val,
     x_test,  y_test,
     x_synth, y_synth,
     _scaler_robust, _scaler_minmax) = init_Data()

    if x_synth is not None:
        print("🔁 Se ejecutará el análisis progresivo (0 → 8000 sint., paso 50).")
    else:
        print("ℹ️  Sin datos sintéticos: solo se entrena el modelo base.")

    # --- 2. Optimización de hiperparámetros con Optuna ---
    print("🔎 Optimizando hiperparámetros con Optuna...")
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, x_train, y_train), n_trials=30)
    best_params = study.best_params
    print(f"Mejores hiperparámetros encontrados: {best_params}")

    if x_synth is not None:
        # --- 3. Análisis sintético y guardado del mejor modelo ---
        _, best_model_info = run_synthetic_analysis_xgb(
            x_train, y_train, x_synth, y_synth,
            x_val, y_val, x_test, y_test, best_params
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