import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    confusion_matrix, precision_score, recall_score
)
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


from src.Sinteticos.Data_Augmentation import Data_Augmentation

# --- Directorios para guardar el modelo y los reportes ---
MODELS_DIR = '../../models/MLP'
REPORTS_DIR = '../../reports/MLP'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# --- Definición del Modelo MLP  ---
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
        self.activation = nn.Sigmoid() if num_classes == 1 else nn.Identity()

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain("leaky_relu"))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = nn.LeakyReLU(0.2)(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = nn.LeakyReLU(0.2)(x)
        x = self.dropout(x)

        x = self.fc3(x)
        x = self.bn3(x)
        x = nn.LeakyReLU(0.2)(x)
        x = self.dropout(x)

        x = self.fc_out(x)
        x = self.activation(x)
        return x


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
        "report": classification_report(y_true, y_pred)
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


# --- Función Principal de Entrenamiento ---
def train_mlp():
    # --- 1. Carga de Datos ---
    while True:
        Data = input("Introdusca 1 si desea entrenar con Argelia o 0 para portugal: ")
        if Data in ['1', '0']:
            x_train, y_train, x_val, y_val, x_test, y_test = Data_Augmentation(Data)
            break
        else:
            print("Entrada inválida. Por favor, ingrese '1' o '0'.")

    # --- 2. Preparación de Datos para PyTorch ---
    # Convertir a tensores de PyTorch
    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    x_val_tensor = torch.tensor(x_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    # Crear DataLoaders
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(x_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(x_test_tensor, y_test_tensor)

    # --- 3. Configuración del Modelo e Hiperparámetros ---
    # Puedes ajustar estos hiperparámetros
    config = {
        'hdims': 64,
        'n_epochs': 300,
        'batch_size': 128,
        'lr': 0.001
    }

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'])
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Usando dispositivo: {device}")

    INPUT_DIM = x_train.shape[1]
    HIDDEN_DIM = config['hdims']
    NUM_CLASSES = 1  # Para clasificación binaria

    model = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])

    # --- 4. Bucle de Entrenamiento y Validación ---
    best_val_f1 = -1
    best_model_path = os.path.join(MODELS_DIR, 'mlp_classifier_best.pth')

    print("🧠 Iniciando entrenamiento del MLP...")
    for epoch in range(config['n_epochs']):
        model.train()
        running_loss = 0.0
        for i, (data, labels) in enumerate(train_loader):
            data, labels = data.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # --- Validación al final de cada época ---
        y_val_true, y_val_pred, y_val_proba = evaluate_model(model, val_loader, device)
        val_f1 = f1_score(y_val_true, y_val_pred)

        if (epoch + 1) % 20 == 0:
            print(
                f"Época [{epoch + 1}/{config['n_epochs']}], Loss: {running_loss / len(train_loader):.4f}, Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            # print(f"Nuevo mejor F1 en validación: {best_val_f1:.4f}. Modelo guardado.")

    print("\n✅ Entrenamiento finalizado.")
    print(f"Mejor F1 en validación: {best_val_f1:.4f}")

    # --- 5. Cargar el mejor modelo y Evaluar ---
    best_model = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES).to(device)
    best_model.load_state_dict(torch.load(best_model_path))
    print(f"Mejor modelo cargado desde: {best_model_path}")

    # ---------- VALIDACIÓN ----------
    y_val_true, y_val_pred, y_val_proba = evaluate_model(best_model, val_loader, device)
    metrics_val = calculate_metrics(y_val_true, y_val_pred, y_val_proba)

    print("\n📊 Resultados en VALIDACIÓN:")
    for k, v in metrics_val.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (VALIDACIÓN):\n", metrics_val['cm'])

    # ---------- TEST ----------
    y_test_true, y_test_pred, y_test_proba = evaluate_model(best_model, test_loader, device)
    metrics_test = calculate_metrics(y_test_true, y_test_pred, y_test_proba)

    print("\n📊 Resultados en TEST:")
    for k, v in metrics_test.items():
        if k not in ['cm', 'report']:
            print(f"  {k.capitalize()}: {v:.4f}")
    print("Matriz de confusión (TEST):\n", metrics_test['cm'])

    # --- 6. Guardar Reportes y Gráficos ---
    metrics_filename = os.path.join(REPORTS_DIR, 'mlp_metrics.txt')
    with open(metrics_filename, 'w') as f:
        f.write("Resultados del modelo MLP (Clasificación Binaria)\n")
        f.write(f"Hiperparámetros: {config}\n")
        f.write("\n--- VALIDACIÓN ---")
        for k, v in metrics_val.items():
            if k not in ['cm', 'report']:
                f.write(f"{k.capitalize()}: {v:.4f}\n")
        f.write("\nReporte de clasificación (VALIDACIÓN):\n")
        f.write(metrics_val['report'])
        f.write("\nMatriz de confusión (VALIDACIÓN):\n")
        f.write(np.array2string(metrics_val['cm']))

        f.write("\n\n--- TEST ---")
        for k, v in metrics_test.items():
            if k not in ['cm', 'report']:
                f.write(f"{k.capitalize()}: {v:.4f}\n")
        f.write("\nReporte de clasificación (TEST):\n")
        f.write(metrics_test['report'])
        f.write("\nMatriz de confusión (TEST):\n")
        f.write(np.array2string(metrics_test['cm']))
    print(f"\nMétricas guardadas en: {metrics_filename}")

    # Graficar solo validación
    plt.figure(figsize=(6, 5))
    sns.heatmap(metrics_val['cm'], annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Fire", "Fire"], yticklabels=["No Fire", "Fire"])
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.title("Matriz de confusión (VALIDACIÓN) - MLP")
    plt.savefig(os.path.join(REPORTS_DIR, "mlp_confusion_matrix_val.png"))
    plt.close()

    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr, tpr, _ = roc_curve(y_val_true, y_val_proba)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {metrics_val['auc']:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Curva ROC (VALIDACIÓN) - MLP")
    plt.legend()
    plt.savefig(os.path.join(REPORTS_DIR, "mlp_roc_curve_val.png"))
    plt.close()

    prec, rec, _ = precision_recall_curve(y_val_true, y_val_proba)
    plt.figure(figsize=(7, 6))
    plt.plot(rec, prec, label="Precision-Recall curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Curva Precisión-Recall (VALIDACIÓN) - MLP")
    plt.savefig(os.path.join(REPORTS_DIR, "mlp_pr_curve_val.png"))
    plt.close()

    print(f"Reportes gráficos (VALIDACIÓN) guardados en: {REPORTS_DIR}")


if __name__ == "__main__":
    train_mlp()
