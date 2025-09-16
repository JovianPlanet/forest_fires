import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import  f1_score
import os
import matplotlib.pyplot as plt


from src.Sinteticos.Data_Augmentation import Data_Augmentation
from src.utils.Evalua_reportes import calculate_metrics, evaluate_model,save_reports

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
    train_losses = []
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

        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)  # <-- Guarda la pérdida por época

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

    # Curva de descenso de la función de costo
    plt.figure(figsize=(7, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o', color='purple')
    plt.xlabel("Época")
    plt.ylabel("Pérdida (Loss)")
    plt.title("Curva de descenso de la función de costo - MLP")
    plt.savefig(os.path.join(REPORTS_DIR, "mlp_loss_curve.png"))
    plt.close()

    # y_true y y_proba para que save_mlp_reports pueda graficar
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
        config,
        Data,
        'mlp_metrics.txt',
        "\nResultados del modelo MLP (Clasificación Binaria)\n",
        'MLP')


if __name__ == "__main__":
    train_mlp()
