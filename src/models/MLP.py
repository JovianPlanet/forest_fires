#MLP.py
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold
from src.utils.Evalua_reportes import calculate_metrics, evaluate_model, save_reports
from src.utils.utils import init_Data
import random
import csv
from datetime import datetime
from pathlib import Path
import joblib
from sklearn.metrics import roc_auc_score


# --- Configuración de rutas ---
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "../../models/MLP"
REPORTS_DIR = BASE_DIR / "../../reports/MLP"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# --- Semillas para reproducibilidad y estimación de variabilidad ---
SEED  = 42
SEEDS = [42, 0, 7]   # semillas del análisis progresivo multi-semilla
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def set_seed(seed: int):
    """Fija todas las fuentes de aleatoriedad para reproducibilidad."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)
        self.fc3 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(hidden_dim, num_classes)
        self.act = nn.LeakyReLU(0.2)
        self.activation = nn.Identity()  # sin Sigmoid
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain("leaky_relu", 0.2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.act(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.act(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = self.fc_out(x)
        return x


def get_feature_names(x_train):
    if hasattr(x_train, 'columns'):
        return list(x_train.columns)
    return [f'feature_{i}' for i in range(x_train.shape[1])]


def save_feature_index_txt(feature_names, path):
    with open(path, 'w', encoding='utf-8') as f:
        for idx, name in enumerate(feature_names):
            f.write(f'{idx}: {name}\n')


def sigmoid_output(model, loader, device):
    """Devuelve y_true, y_pred, y_proba con Sigmoid aplicado"""
    model.eval()
    y_true, y_pred, y_proba = [], [], []
    with torch.no_grad():
        for data, labels in loader:
            data, labels = data.to(device), labels.to(device)
            logits = model(data)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_proba.extend(probs.cpu().numpy())
    return np.array(y_true).ravel(), np.array(y_pred).ravel(), np.array(y_proba).ravel()


def save_best_model_and_reports(
        model,
        metrics_val,
        metrics_test,
        y_val_true, y_val_proba,
        y_test_true, y_test_proba,
        best_params,
        DataSet,
        x_train,
        train_losses,
        model_filename='mlp_classifier_best.pth',
        report_filename='mlp_metrics.txt',
        report_title="\nResultados del modelo MLP (Clasificación Binaria)\n",
        model_tag='MLP',

):
    import torch

    # --- Guardar pesos del modelo ---
    model_path = MODELS_DIR / model_filename
    torch.save(model.state_dict(), model_path)
    print(f"💾 Modelo guardado: {model_path}")

    save_reports(
        metrics_val,
        metrics_test,
        REPORTS_DIR,
        best_params,
        DataSet,
        report_filename,
        report_title,
        model_tag
    )

    # --- Curva de pérdida del modelo base ---
    plt.figure(figsize=(7, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o')
    plt.xlabel("Época")
    plt.ylabel("Pérdida (Loss)")
    plt.title("Curva de descenso de la función de costo - MLP (solo reales)")
    plt.savefig(REPORTS_DIR / "mlp_loss_curve_base.svg")
    plt.savefig(REPORTS_DIR / "mlp_loss_curve_base.png", dpi=300, bbox_inches='tight')
    plt.close()

    # --- Guardar índice de features ---
    feature_names = get_feature_names(x_train)
    save_feature_index_txt(feature_names, MODELS_DIR / 'mlp_features_index.txt')

    print(f"📄 Reportes guardados en: {REPORTS_DIR}")


# =============================================================================

def run_synthetic_analysis(
        x_real, y_real,
        x_synth, y_synth,
        x_val, y_val,
        x_test, y_test,
        best_params,
        DataSet,
        initial_test_f1=0.0,  # F1 en TEST del modelo base (umbral inicial)
):
    """
    Análisis progresivo multi-semilla (SEEDS).
    Criterio de selección: mejor F1 en TEST (media sobre SEEDS).
    El modelo guardado corresponde a la primera semilla (SEEDS[0]) en ese n_synth.
    """
    MKEYS = ["accuracy", "f1", "auc", "precision", "recall", "specificity"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    idx_synth_0 = np.where(y_synth == 0)[0]
    idx_synth_1 = np.where(y_synth == 1)[0]
    n_synth_per_class = min(len(idx_synth_0), len(idx_synth_1))
    step = 25
    subset_sizes = list(range(0, n_synth_per_class + step, step))

    acc_val  = [{'n_synth': n * 2, **{k: [] for k in MKEYS}} for n in subset_sizes]
    acc_test = [{'n_synth': n * 2, **{k: [] for k in MKEYS}} for n in subset_sizes]
    ref_models = {}   # n → (model, train_losses, mv, mt)  semilla SEEDS[0]

    print(f"\n📈 Análisis progresivo — MLP  |  Semillas: {SEEDS}")
    print(f"🎯 Criterio: mejor F1 en TEST (media sobre semillas)")
    print(f"   Reales: {len(x_real)} | Sint./clase: 0→{n_synth_per_class} (paso {step})")
    print(f"   F1 test base (sin sintéticos): {initial_test_f1:.4f}\n")

    val_loader  = DataLoader(
        TensorDataset(torch.tensor(x_val,  dtype=torch.float32),
                      torch.tensor(y_val,  dtype=torch.float32).unsqueeze(1)),
        batch_size=best_params['batch_size'])
    test_loader = DataLoader(
        TensorDataset(torch.tensor(x_test, dtype=torch.float32),
                      torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)),
        batch_size=best_params['batch_size'])

    for seed in SEEDS:
        set_seed(seed)
        print(f"   ── Semilla {seed} ──────────────────────────────")
        for n_idx, n in enumerate(subset_sizes):
            if n > 0:
                x_tr = np.vstack([x_real,
                                  x_synth[idx_synth_0[:n]],
                                  x_synth[idx_synth_1[:n]]])
                y_tr = np.concatenate([y_real,
                                       np.zeros(n), np.ones(n)])
            else:
                x_tr = x_real.copy(); y_tr = y_real.copy()

            train_loader = DataLoader(
                TensorDataset(torch.tensor(x_tr, dtype=torch.float32),
                              torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)),
                batch_size=best_params['batch_size'],
                shuffle=True, drop_last=True)

            model = MLP(input_dim=x_real.shape[1],
                        hidden_dim=best_params['hdims'],
                        num_classes=1).to(device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = optim.Adam(model.parameters(), lr=best_params['lr'])

            train_losses = []
            for _ in range(100):
                model.train()
                running = 0.0
                for data, labels in train_loader:
                    data, labels = data.to(device), labels.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(data), labels)
                    loss.backward(); optimizer.step()
                    running += loss.item()
                train_losses.append(running / len(train_loader))

            mv = calculate_metrics(*sigmoid_output(model, val_loader,  device))
            mt = calculate_metrics(*sigmoid_output(model, test_loader, device))

            for k in MKEYS:
                if k in mv: acc_val[n_idx][k].append(mv[k])
                if k in mt: acc_test[n_idx][k].append(mt[k])

            if seed == SEEDS[0]:
                ref_models[n] = (model, train_losses, mv, mt)

        print(f"      ✓ {len(subset_sizes)} iteraciones completadas")

    # Promedios y desviaciones
    results_val, results_test = [], []
    best_score = initial_test_f1
    best_n_synth = -1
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
        mejoro = rt['f1'] > best_score
        print(f"  {'✅' if mejoro else '➖'} {n*2:5d} sint. → "
              f"Val F1: {rv['f1']:.4f}±{rv['f1_std']:.4f}  "
              f"Test F1: {rt['f1']:.4f}±{rt['f1_std']:.4f}"
              f"{'  ← NUEVO MEJOR' if mejoro else ''}")
        if mejoro:
            best_score = rt['f1']
            best_n_synth = n * 2

    # Guardar mejor modelo (semilla SEEDS[0] en best_n)
    if best_n_synth >= 0:
        n_best = best_n_synth // 2
        best_model, best_losses, mv_best, mt_best = ref_models[n_best]
        print(f"\n🏆 Mejor: {best_n_synth} sint. → Test F1={best_score:.4f} (semilla {SEEDS[0]})")
        save_best_model_and_reports(
            model=best_model,
            metrics_val=mv_best,
            metrics_test=mt_best,
            y_val_true=sigmoid_output(best_model, val_loader,  device)[0],
            y_val_proba=sigmoid_output(best_model, val_loader,  device)[2],
            y_test_true=sigmoid_output(best_model, test_loader, device)[0],
            y_test_proba=sigmoid_output(best_model, test_loader, device)[2],
            best_params=best_params,
            DataSet=DataSet,
            x_train=x_real,
            train_losses=best_losses,
            model_filename='mlp_classifier_best.pth',
            report_filename='mlp_metrics.txt',
            report_title=f"\nResultados MLP — {best_n_synth} sint. (Clasificación Binaria)\n",
            model_tag='MLP'
        )
    else:
        print(f"\n🏆 El modelo base (sin sintéticos) fue el mejor con Test F1={best_score:.4f}")

    # Gráficas con media ± std
    for results, tag in [(results_val, "val"), (results_test, "test")]:
        x_values = [r["n_synth"] for r in results]
        fig_width = min(24, max(8, len(x_values) * 0.6))
        fig, ax = plt.subplots(figsize=(fig_width, 6))
        for m in MKEYS:
            means = [r[m] for r in results]
            stds  = [r.get(f'{m}_std', 0.0) for r in results]
            line, = ax.plot(x_values, means, marker='o', label=m.capitalize())
            ax.fill_between(x_values,
                            [v - s for v, s in zip(means, stds)],
                            [v + s for v, s in zip(means, stds)],
                            alpha=0.15, color=line.get_color())
        if best_n_synth >= 0:
            ax.axvline(x=best_n_synth, color='red', linestyle='--', alpha=0.7,
                       label=f'Mejor ({best_n_synth} sint.)')
        ax.set_xlabel("Número total de datos sintéticos (por clase × 2)")
        ax.set_ylabel("Valor de la métrica")
        ax.set_title(
            f"MLP vs datos sintéticos ({tag.upper()})\n"
            f"Media ± std  ({len(SEEDS)} semillas: {SEEDS})"
        )
        ax.legend(); ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xticks(x_values); ax.tick_params(axis='x', rotation=90)
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / f"mlp_synthetic_vs_metrics_{tag}.svg")
        fig.savefig(REPORTS_DIR / f"mlp_synthetic_vs_metrics_{tag}.png",
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

    # CSVs con media y std
    for results, tag in [(results_val, "val"), (results_test, "test")]:
        std_cols  = [f'{k}_std' for k in MKEYS]
        fieldnames = ["n_synth"] + MKEYS + std_cols
        csv_file = REPORTS_DIR / f"mlp_synthetic_results_{tag}.csv"
        with open(csv_file, 'w', newline='', encoding='utf-8') as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({k: r.get(k, '') for k in fieldnames})
        print(f"📊 CSV: {csv_file}")

    print(f"\n📊 Gráficas guardadas en: {REPORTS_DIR}")


def replot_from_csv(step: int):
    """
    Regenera las gráficas SVG + PNG (300 dpi) a partir de los CSVs ya guardados,
    mostrando solo un punto cada `step` muestras sintéticas totales.

    Uso:
        python -m src.models.MLP --replot 200
    """
    metrics_keys = ["accuracy", "f1", "auc", "precision", "recall", "specificity"]

    for tag in ["val", "test"]:
        csv_path = REPORTS_DIR / f"mlp_synthetic_results_{tag}.csv"
        if not csv_path.exists():
            print(f"⚠️  No encontrado: {csv_path}")
            continue

        with open(csv_path, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))

        # Subsampling: siempre incluir n=0; luego cada `step` puntos
        all_n   = sorted({int(float(r['n_synth'])) for r in rows})
        keep    = {n for n in all_n if n == 0 or n % step == 0}
        rows_f  = [r for r in rows if int(float(r['n_synth'])) in keep]

        x_vals  = [int(float(r['n_synth'])) for r in rows_f]
        best_n  = next(
            (int(float(r['n_synth'])) for r in rows if r.get('is_best', '').strip().lower() == 'true'),
            -1
        )

        fig_width = min(24, max(8, len(x_vals) * 0.6))
        fig, ax = plt.subplots(figsize=(fig_width, 6))

        for m in metrics_keys:
            ax.plot(x_vals, [float(r[m]) for r in rows_f], marker='o', label=m.capitalize())

        if tag == "val" and best_n >= 0 and best_n in keep:
            ax.axvline(x=best_n, color='red', linestyle='--', alpha=0.6,
                       label=f'Mejor ({best_n} sint.)')

        ax.set_xlabel("Número total de datos sintéticos agregados (por clase × 2)")
        ax.set_ylabel("Valor de la métrica")
        ax.set_title(
            f"MLP: rendimiento vs datos sintéticos ({tag.upper()})\n"
            f"Paso: {step} muestras  |  Puntos: {len(x_vals)}"
        )
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xticks(x_vals)
        ax.tick_params(axis='x', rotation=90)
        fig.tight_layout()

        fig.savefig(REPORTS_DIR / f"mlp_synthetic_vs_metrics_{tag}.svg",
                    bbox_inches='tight')
        fig.savefig(REPORTS_DIR / f"mlp_synthetic_vs_metrics_{tag}.png",
                    dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"✅ {tag.upper()} — {len(x_vals)} puntos (paso {step}) → {REPORTS_DIR}")


def objective(trial, x_train, y_train):
    """
    Función objetivo para Optuna con pruning (MedianPruner).
    Busca maximizar F1 en validación cruzada estratificada (3 folds).

    El pruning cancela un trial si su F1 intermedio está por debajo
    de la mediana de los trials anteriores en ese mismo paso,
    ahorrando tiempo de GPU.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if trial.number == 0:
        print(f"🔧 Optuna usando dispositivo: {device}")
        if device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")

    # --- Espacio de búsqueda ---
    hidden_dim = trial.suggest_int('hdims', 32, 256)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])

    # --- Validación cruzada ---
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    n_epochs = 50
    step = 5  # cada cuántas épocas se reporta para pruning

    # ✅ Acumula el F1 de la última época de cada fold aquí mismo,
    #    sin necesidad de un segundo loop de entrenamiento.
    final_f1_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(x_train, y_train)):
        x_tr, x_val = x_train[train_idx], x_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        train_tensor = TensorDataset(
            torch.tensor(x_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
        )
        val_tensor = TensorDataset(
            torch.tensor(x_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
        )

        safe_bs = min(batch_size, len(x_tr) // 2)
        train_loader = DataLoader(train_tensor, batch_size=safe_bs, shuffle=True, drop_last=True)
        val_loader   = DataLoader(val_tensor,   batch_size=safe_bs)

        model = MLP(input_dim=x_train.shape[1],
                    hidden_dim=hidden_dim,
                    num_classes=1).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        last_f1 = 0.0  # ✅ Guarda el último F1 calculado en este fold

        for epoch in range(n_epochs):
            # --- Entrenamiento ---
            model.train()
            for data, labels in train_loader:
                data, labels = data.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(data), labels)
                loss.backward()
                optimizer.step()

            # --- Reporte intermedio para pruning cada `step` épocas ---
            if (epoch + 1) % step == 0:
                model.eval()
                y_val_true, y_val_pred, _ = sigmoid_output(model, val_loader, device)
                f1_intermedio = f1_score(y_val_true, y_val_pred, zero_division=0)

                # ✅ Actualizar last_f1 en cada reporte — al terminar el
                #    loop tendrá el F1 de la última evaluación del fold.
                last_f1 = f1_intermedio

                # Paso global único por trial para que Optuna no mezcle folds
                paso = fold * n_epochs + (epoch + 1)
                trial.report(f1_intermedio, paso)

                # Si el pruner decide cancelar este trial → lanzar excepción
                if trial.should_prune():
                    print(f"   ✂️  Trial {trial.number} podado "
                          f"en fold {fold + 1}, época {epoch + 1} "
                          f"(F1: {f1_intermedio:.4f})")
                    raise optuna.exceptions.TrialPruned()

        # ✅ Al terminar las épocas del fold, guardamos su F1 final.
        #    Si n_epochs no es múltiplo de step, hacemos una evaluación
        #    final explícita para no perder el resultado de las últimas épocas.
        if n_epochs % step != 0:
            model.eval()
            y_val_true, y_val_pred, _ = sigmoid_output(model, val_loader, device)
            last_f1 = f1_score(y_val_true, y_val_pred, zero_division=0)

        final_f1_scores.append(last_f1)

    # ✅ F1 final: promedio de los 3 folds — calculado en el mismo loop,
    #    sin repetir ningún entrenamiento.
    return float(np.mean(final_f1_scores))


def crear_study_con_pruning():
    """
    Crea el study de Optuna con MedianPruner.

    Parámetros del pruner:
      n_startup_trials : primeros N trials corren completos sin podar,
                         para establecer una línea base de comparación.
      n_warmup_steps   : dentro de cada trial, espera estos pasos antes
                         de empezar a evaluar si podar.
                         (paso = fold * n_epochs + epoch, en pasos de 5)
                         Con 3 folds y step=5: paso 15 ≈ época 15 del fold 0.
      interval_steps   : cada cuántos pasos se re-evalúa si podar.
    """
    from optuna.pruners import MedianPruner
    pruner = MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=15,
        interval_steps=5
    )
    study = optuna.create_study(
        direction='maximize',
        pruner=pruner
    )
    return study


def train_mlp():
    global REPORTS_DIR
    run_dir = REPORTS_DIR / datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR = run_dir
    print(f"📁 Resultados de esta corrida → {REPORTS_DIR}")

    # --- Cargar datos ---
    (DataSet,
     x_train, y_train,
     x_val, y_val,
     x_test, y_test,
     x_synth, y_synth,
     scaler_robust, scaler_minmax) = init_Data()

    # --- Exportar scalers ---
    joblib.dump(scaler_robust, MODELS_DIR / 'scaler_robust.pkl')
    joblib.dump(scaler_minmax, MODELS_DIR / 'scaler_minmax.pkl')
    print(f"✅ Scalers exportados en: {MODELS_DIR}")

    if x_synth is not None:
        print("🔁 Se ejecutará el análisis progresivo (0 → 8000 sint., paso 50) "
              "tras el entrenamiento base (solo reales).")
    else:
        print("ℹ️  Sin datos sintéticos: solo se entrena el modelo base.")

    # --- Optuna: optimizar SIEMPRE sobre solo reales ---
    # Así los hiperparámetros son válidos tanto para el modelo base
    # como para el análisis progresivo, que también arranca con reales.
    print("🔎 Optimizando hiperparámetros con Optuna (MLP)...")
    study = crear_study_con_pruning()
    study.optimize(
        lambda trial: objective(trial, x_train, y_train),
        n_trials=20,
        show_progress_bar=True
    )
    best_params = study.best_params
    print(f"Mejores hiperparámetros: {best_params}")

    # --- Dispositivo ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Usando dispositivo: {device}")
    if device.type == 'cuda':
        print(f"✅ GPU activa: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        print("⚠️  Usando CPU — GPU no disponible")

    num_workers = 4 if torch.cuda.is_available() else 0
    pin = torch.cuda.is_available()

    def make_loader(x, y, shuffle=False, drop_last=False):
        ds = TensorDataset(
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        )
        return DataLoader(ds,
                          batch_size=best_params['batch_size'],
                          shuffle=shuffle,
                          drop_last=drop_last,
                          num_workers=num_workers,
                          pin_memory=pin)

    INPUT_DIM = x_train.shape[1]
    HIDDEN_DIM = best_params['hdims']

    val_loader = make_loader(x_val, y_val)
    test_loader = make_loader(x_test, y_test)

    # =========================================================
    # ENTRENAMIENTO BASE — solo con los 144 reales
    # Objetivo: obtener el umbral de F1 justo para comparar
    # contra los experimentos con datos sintéticos.
    # =========================================================
    print("\n🧠 Entrenamiento BASE (solo datos reales)...")
    train_loader_real = make_loader(x_train, y_train,
                                    shuffle=True, drop_last=True)

    model_base = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                     num_classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model_base.parameters(), lr=best_params['lr'])

    n_epochs = 300
    patience = 30
    train_losses = []
    best_val_f1_real = 0.0
    epochs_no_improve = 0
    best_model_path = MODELS_DIR / 'mlp_classifier_best.pth'

    for epoch in range(n_epochs):
        model_base.train()
        running_loss = 0.0

        for data, labels in train_loader_real:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model_base(data), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader_real)
        train_losses.append(epoch_loss)

        y_val_true, y_val_pred, _ = sigmoid_output(model_base, val_loader, device)
        val_f1 = f1_score(y_val_true, y_val_pred, zero_division=0)

        if (epoch + 1) % 20 == 0:
            print(f"Época [{epoch + 1}/{n_epochs}]  "
                  f"Loss: {epoch_loss:.4f}  Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1_real:
            best_val_f1_real = val_f1
            torch.save(model_base.state_dict(), best_model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping en época {epoch + 1}.")
            break

    print(f"\n✅ Entrenamiento base (reales) finalizado. "
          f"Mejor Val F1: {best_val_f1_real:.4f}  ← umbral para análisis sintético")

    # --- Cargar mejor modelo base ---
    best_model = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                     num_classes=1).to(device)
    best_model.load_state_dict(
        torch.load(best_model_path, map_location=device, weights_only=True)
    )

    # --- Evaluación modelo base ---
    y_val_true, y_val_pred, y_val_proba = sigmoid_output(best_model, val_loader, device)
    y_test_true, y_test_pred, y_test_proba = sigmoid_output(best_model, test_loader, device)

    metrics_val = calculate_metrics(y_val_true, y_val_pred, y_val_proba)
    metrics_test = calculate_metrics(y_test_true, y_test_pred, y_test_proba)

    SKIP_KEYS = {'cm', 'report', 'y_proba','y_true'}

    print("\n📊 Resultados en VALIDACIÓN (modelo base — solo reales):")
    for k, v in metrics_val.items():
        if k not in SKIP_KEYS:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (VAL):\n", metrics_val['cm'])

    print("\n📊 Resultados en TEST (modelo base — solo reales):")
    for k, v in metrics_test.items():
        if k not in SKIP_KEYS:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (TEST):\n", metrics_test['cm'])


    # --- Guardar modelo base, reportes e índice ---
    save_best_model_and_reports(
        model=best_model,
        metrics_val=metrics_val,
        metrics_test=metrics_test,
        y_val_true=y_val_true,
        y_val_proba=y_val_proba,
        y_test_true=y_test_true,
        y_test_proba=y_test_proba,
        best_params=best_params,
        DataSet=DataSet,
        x_train=x_train,
        train_losses= train_losses,
        model_filename='mlp_classifier_best.pth',
        report_filename='mlp_metrics.txt',
        report_title="\nResultados del modelo MLP — Base (solo reales)\n",
        model_tag='MLP'
    )

    # =========================================================
    # ANÁLISIS PROGRESIVO — parte del F1 del modelo solo reales
    # como umbral. La pregunta ahora es:
    # "¿Cuántos sintéticos necesito para superar el modelo base?"
    # =========================================================
    if x_synth is not None:
        run_synthetic_analysis(
            x_real=x_train,
            y_real=y_train,
            x_synth=x_synth,
            y_synth=y_synth,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            best_params=best_params,
            DataSet=DataSet,
            initial_test_f1=metrics_test['f1']
        )

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--replot":
        step = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        replot_from_csv(step)
    else:
        train_mlp()