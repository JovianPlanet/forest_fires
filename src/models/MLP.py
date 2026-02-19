import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
import os
import matplotlib.pyplot as plt
import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold
from src.utils.Evalua_reportes import calculate_metrics, evaluate_model, save_reports
from src.utils.utils import init_Data
import random
import csv
from pathlib import Path
from sklearn.metrics import roc_auc_score


# --- Configuración de rutas ---
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "../../models/MLP"
REPORTS_DIR = BASE_DIR / "../../reports/MLP"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# --- Semillas para reproducibilidad ---
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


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


def run_synthetic_analysis(x_train, y_train, x_val, y_val, x_test, y_test, best_params):
    """
    Entrena varios modelos aumentando gradualmente el número de datos sintéticos por clase.
    Genera dos gráficas con las métricas de validación y test.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Separar por clase
    synth_class_0 = x_train[np.array(y_train) == 0]
    synth_class_1 = x_train[np.array(y_train) == 1]
    n_synth_per_class = min(len(synth_class_0), len(synth_class_1))

    step = 25
    subset_sizes = list(range(0, n_synth_per_class + step, step))
    results_val, results_test = [], []

    print(f"\n📈 Iniciando análisis progresivo con datos sintéticos...")
    print(f"Rango de tamaños sintéticos por clase: {subset_sizes}")

    for n in subset_sizes:
        # Subconjuntos balanceados
        sub_0 = synth_class_0[:n]
        sub_1 = synth_class_1[:n]

        if len(sub_0) == 0 and len(sub_1) == 0:
            continue

        x_train_sub = np.vstack((sub_0, sub_1))
        y_train_sub = np.array([0] * len(sub_0) + [1] * len(sub_1))

        # --- División 70/15/15 ---
        idx = np.arange(len(x_train_sub))
        np.random.shuffle(idx)
        n_train = int(0.7 * len(idx))
        x_tr = x_train_sub[idx[:n_train]]
        y_tr = y_train_sub[idx[:n_train]]

        # Crear datasets y loaders
        train_tensor = TensorDataset(torch.tensor(x_tr, dtype=torch.float32),
                                     torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1))
        val_tensor = TensorDataset(torch.tensor(x_val, dtype=torch.float32),
                                   torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))
        test_tensor = TensorDataset(torch.tensor(x_test, dtype=torch.float32),
                                    torch.tensor(y_test, dtype=torch.float32).unsqueeze(1))

        train_loader = DataLoader(train_tensor, batch_size=best_params['batch_size'], shuffle=True, drop_last=True)
        val_loader = DataLoader(val_tensor, batch_size=best_params['batch_size'], drop_last=True)
        test_loader = DataLoader(test_tensor, batch_size=best_params['batch_size'])

        # Modelo
        model = MLP(input_dim=x_train.shape[1],
                    hidden_dim=best_params['hdims'],
                    num_classes=1).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=best_params['lr'])

        n_epochs = 100
        for epoch in range(n_epochs):
            model.train()
            for data, labels in train_loader:
                data, labels = data.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(data), labels)
                loss.backward()
                optimizer.step()

        # Evaluación
        yv_true, yv_pred, yv_proba = sigmoid_output(model, val_loader, device)
        yt_true, yt_pred, yt_proba = sigmoid_output(model, test_loader, device)

        mv = calculate_metrics(yv_true, yv_pred, yv_proba)
        mt = calculate_metrics(yt_true, yt_pred, yt_proba)

        results_val.append({**mv, "n_synth": n * 2})
        results_test.append({**mt, "n_synth": n * 2})

        print(f"✔ {n*2} sintéticos → Val F1: {mv['f1']:.3f}, Test F1: {mt['f1']:.3f}")

    # --- Graficar resultados ---
    metrics = ["accuracy", "f1", "auc", "precision", "recall", "specificity"]
    for results, tag in [(results_val, "val"), (results_test, "test")]:
        # Ajustar tamaño de figura dinámicamente según la cantidad de puntos en X
        x_values = [r["n_synth"] for r in results]
        n_ticks = max(1, len(x_values))
        # Anchura por tick (en pulgadas). Ajustable; límite mínimo y máximo.
        width_per_tick = 0.6
        min_width = 8
        max_width = 24
        fig_width = min(max_width, max(min_width, n_ticks * width_per_tick))
        fig_height = 6

        plt.figure(figsize=(fig_width, fig_height))
        for m in metrics:
            plt.plot(x_values, [r[m] for r in results], marker='o', label=m.capitalize())
        plt.xlabel("Número total de datos sintéticos (por clase * 2)")
        plt.ylabel("Valor de la métrica")
        plt.title(f"Rendimiento del MLP vs número de datos sintéticos ({tag.upper()})")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        # Rotar etiquetas del eje X 90 grados
        plt.xticks(x_values,rotation=90)
        plt.tight_layout()
        # Guardar en SVG
        plt.savefig(REPORTS_DIR / f"mlp_synthetic_vs_metrics_{tag}.svg")
        plt.close()

        # --- Guardar resultados en CSV ---
        if len(results) > 0:
            csv_file = REPORTS_DIR / f"mlp_synthetic_results_{tag}.csv"
            # Determinar encabezados (métricas + n_synth + confusion_matrix)
            fieldnames = ["n_synth"] + metrics + ["confusion_matrix"]
            with open(csv_file, 'w', newline='', encoding='utf-8') as cf:
                writer = csv.DictWriter(cf, fieldnames=fieldnames)
                writer.writeheader()
                for r in results:
                    # Serializar matriz de confusión si existe
                    cm = r.get('cm')
                    cm_str = ''
                    try:
                        if cm is not None:
                            cm_arr = np.array(cm)
                            cm_str = np.array2string(cm_arr, separator=',')
                    except Exception:
                        cm_str = str(cm)

                    row = {k: (r.get(k) if k in r else '') for k in fieldnames}
                    # Asegurar n_synth presente
                    row['n_synth'] = r.get('n_synth', '')
                    row['confusion_matrix'] = cm_str
                    writer.writerow(row)

            print(f"CSV guardado: {csv_file}")

    print(f"\n📊 Gráficas guardadas en: {REPORTS_DIR}")

def objective(trial, x_train, y_train):
    """Función objetivo para Optuna: busca maximizar F1 en validación."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Mostrar dispositivo solo en el primer trial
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
    f1_scores = []

    for train_idx, val_idx in skf.split(x_train, y_train):
        x_tr, x_val = x_train[train_idx], x_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        train_tensor = TensorDataset(torch.tensor(x_tr, dtype=torch.float32),
                                     torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1))
        val_tensor = TensorDataset(torch.tensor(x_val, dtype=torch.float32),
                                   torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))

        train_loader = DataLoader(train_tensor, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_tensor, batch_size=batch_size)

        model = MLP(input_dim=x_train.shape[1], hidden_dim=hidden_dim, num_classes=1).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        # --- Entrenamiento corto ---
        for epoch in range(50):
            model.train()
            for data, labels in train_loader:
                data, labels = data.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(data), labels)
                loss.backward()
                optimizer.step()

        # --- Evaluación ---
        y_val_true, y_val_pred, y_val_proba = sigmoid_output(model, val_loader, device)
        f1 = f1_score(y_val_true, y_val_pred, zero_division=0)
        f1_scores.append(f1)

    return np.mean(f1_scores)


def train_mlp():
    DataSet, x_train, y_train, x_val, y_val, x_test, y_test = init_Data()

    # Pregunta de análisis sintético
    gen_synth_plot = input(
        "\n¿Deseas generar las gráficas de rendimiento según el número de datos sintéticos? (s/n): ").strip().lower()
    if gen_synth_plot == "s":
        print("🔁 Se generarán los experimentos incrementales con datos sintéticos tras la optimización...")

    print("🔎 Optimizando hiperparámetros con Optuna (MLP)...")
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, x_train, y_train), n_trials=20)
    best_params = study.best_params
    print(f"Mejores hiperparámetros encontrados: {best_params}")

    # Tensores
    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    x_val_tensor = torch.tensor(x_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(x_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(x_test_tensor, y_test_tensor)

    # Configurar num_workers para GPU
    num_workers = 4 if torch.cuda.is_available() else 0
    
    train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], 
                             shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=best_params['batch_size'],
                           num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=best_params['batch_size'],
                            num_workers=num_workers, pin_memory=torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Usando dispositivo: {device}")
    
    # Verificar que realmente estemos usando GPU
    if device.type == 'cuda':
        print(f"✅ GPU activa: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()  # Limpiar cache de GPU
    else:
        print("⚠️ Usando CPU - GPU no disponible")

    INPUT_DIM = x_train.shape[1]
    HIDDEN_DIM = best_params['hdims']
    NUM_CLASSES = 1

    model = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=best_params['lr'])
    n_epochs = 300
    patience = 30

    train_losses = []
    best_val_f1 = 0.0
    best_model_path = MODELS_DIR / 'mlp_classifier_best.pth'
    epochs_no_improve = 0

    print("🧠 Iniciando entrenamiento del MLP...")

    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0

        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)

        y_val_true, y_val_pred, y_val_proba = sigmoid_output(model, val_loader, device)
        val_f1 = f1_score(y_val_true, y_val_pred, zero_division=0)

        if (epoch + 1) % 20 == 0:
            print(f"Época [{epoch + 1}/{n_epochs}], Loss: {epoch_loss:.4f}, Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping en la época {epoch + 1}. No hubo mejora en las últimas {patience} épocas.")
            break

    print("\n✅ Entrenamiento finalizado.")
    print(f"Mejor F1 en validación: {best_val_f1:.4f}")

    best_model = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))
    print(f"Mejor modelo cargado desde: {best_model_path}")

    # --- Evaluación coherente con BCEWithLogitsLoss ---
    y_val_true, y_val_pred, y_val_proba = sigmoid_output(best_model, val_loader, device)
    metrics_val = calculate_metrics(y_val_true, y_val_pred, y_val_proba)

    print("\n📊 Resultados en VALIDACIÓN:")
    for k, v in metrics_val.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

    y_test_true, y_test_pred, y_test_proba = sigmoid_output(best_model, test_loader, device)
    metrics_test = calculate_metrics(y_test_true, y_test_pred, y_test_proba)

    print("\n📊 Resultados en TEST:")
    for k, v in metrics_test.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (TEST):\n", metrics_test['cm'])

    # --- Gráfico de pérdida ---
    plt.figure(figsize=(7, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o')
    plt.xlabel("Época")
    plt.ylabel("Pérdida (Loss)")
    plt.title("Curva de descenso de la función de costo - MLP")
    # Guardar curva de pérdida en SVG
    plt.savefig(REPORTS_DIR / "mlp_loss_curve.svg")
    plt.close()

    # --- Guardado de reportes ---
    metrics_val_save = metrics_val.copy()
    metrics_val_save["y_true"] = y_val_true
    metrics_val_save["y_proba"] = y_val_proba
    metrics_test_save = metrics_test.copy()
    metrics_test_save["y_true"] = y_test_true
    metrics_test_save["y_proba"] = y_test_proba

    save_reports(
        metrics_val_save,
        metrics_test_save,
        REPORTS_DIR,
        best_params,
        DataSet,
        'mlp_metrics.txt',
        "\nResultados del modelo MLP (Clasificación Binaria)\n",
        'MLP'
    )

    # Guardar índice de features
    feature_names = get_feature_names(x_train)
    save_feature_index_txt(feature_names, MODELS_DIR / 'mlp_features_index.txt')

    # --- Análisis sintético (si aplica) ---
    if gen_synth_plot == "s":
        run_synthetic_analysis(x_train, y_train, x_val, y_val, x_test, y_test, best_params)


if __name__ == "__main__":
    train_mlp()