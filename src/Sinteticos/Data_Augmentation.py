import random
from sklearn.preprocessing import MinMaxScaler
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np

# reproducibilidad
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

"""
Cargar y sanear datos

Supongamos que: df_algeria contiene todo (incluye 'Classes')
O bien: x (DataFrame) y y (Series) ya existen en memoria.
"""
def prepare_dataframe(df_algeria=None, x=None, y=None, class_col='Classes', drop_unknown_labels=True):
    """
    Prepara y limpia el DataFrame de entrada.
    - Convierte columnas object -> numeric (excepto class_col).
    - Acepta clases en formato texto ('fire', 'not fire') o '0'/'1' como string, o directamente int/float.
    - Elimina o avisa sobre etiquetas desconocidas/NaN.
    """
    if df_algeria is not None:
        df = df_algeria.copy()
    else:
        if x is None or y is None:
            raise ValueError("Proporciona df o x e y.")
        df = x.copy()
        df[class_col] = y.values

    # 1) Convertir features que son object a numérico
    for col in df.columns:
        if col == class_col:
            continue
        if df[col].dtype == object:
            df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors='coerce')

    # 2) Normalizar la columna de clases
    raw_classes = df[class_col].astype(str).str.strip().str.lower()

    mapping = {
        'fire': 1, 'not fire': 0,
        '1': 1, '0': 0
    }
    mapped = raw_classes.map(mapping)

    # Si la columna ya es numérica, usamos directamente
    if mapped.isna().all() and pd.api.types.is_numeric_dtype(df[class_col].dtype):
        mapped = df[class_col]

    n_unmapped = int(mapped.isna().sum())
    if n_unmapped > 0:
        print(f"⚠️ Atención: {n_unmapped} filas con etiqueta desconocida o NaN en '{class_col}'.")
        print("Valores no mapeados (muestra):", df.loc[mapped.isna(), class_col].unique()[:10])
        if drop_unknown_labels:
            df = df[mapped.notna()].copy()
            mapped = mapped[mapped.notna()]

    df[class_col] = mapped.astype(int)

    # 3) Imputar NaNs en features numéricas (mediana)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if class_col in num_cols:
        num_cols.remove(class_col)
    if len(num_cols) > 0 and df[num_cols].isna().any().any():
        print("Imputando NaNs en features numéricas con la mediana.")
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    return df.reset_index(drop=True)


"""
Crear validación real balanceada (20% ≈ 10% fire + 10% not fire)

validación compuesta solo por datos reales y balanceada (10% de la muestra = fire, 10% = not fire)
"""
def train_val_split_balanced_real(df, class_col='Classes', val_frac=0.2, seed=42):
    # tamaño val total aproximado
    n_total = len(df)
    n_val_total = int(round(val_frac * n_total))
    n_each = n_val_total // 2  # número por clase (balanceado 50/50 en la validación)
    df_fire = df[df[class_col]==1]
    df_not = df[df[class_col]==0]
    # Si no hay suficientes muestras, tomamos lo máximo posible
    n_each = min(n_each, len(df_fire), len(df_not))
    val_fire = df_fire.sample(n=n_each, random_state=seed)
    val_not = df_not.sample(n=n_each, random_state=seed+1)
    val = pd.concat([val_fire, val_not]).sample(frac=1, random_state=seed+2).reset_index(drop=True)
    train = df.drop(val.index).reset_index(drop=True)
    return train, val

# Ejemplo:
# train_real, val_real = train_val_split_balanced_real(df, val_frac=0.2)
# print(len(train_real), len(val_real))
# val_real[ 'Classes' ].value_counts()

"""
Escalado (MinMax) basado solo en train_real

Muy importante: fitar el MinMaxScaler solo con train_real. Luego transformas train, val y se usara el mismo scaler para desnormalizar los sintéticos.
"""
def fit_scaler_on_train(train_df, feature_cols):
    scaler = MinMaxScaler()
    scaler.fit(train_df[feature_cols].values)
    return scaler

# feature_cols = list of your feature names in order
# Ejemplo:
# feature_cols = ['day','month','Temperature','RH','Ws','Rain','FFMC','DMC','DC','ISI','BUI','FWI']

"""
Construir DataLoaders (PyTorch tensors)
"""
def make_dataloaders(train_df, val_df, feature_cols, class_col='Classes', batch_size=32):
    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df[class_col].values.astype(np.float32).reshape(-1,1)
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df[class_col].values.astype(np.float32).reshape(-1,1)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

"""
Definir el CVAE en PyTorch

Arquitectura sugerida (MLP): encoder recibe x_concat = [x, y], produce mu y logvar.
Decoder recibe [z, y] y reconstruye x. Usa sigmoid en salida porque los datos están en [0,1].
"""
class CVAE(nn.Module):
    def __init__(self, x_dim, cond_dim=1, hidden_dims=[64,32], latent_dim=4):
        super().__init__()
        self.x_dim = x_dim
        self.cond_dim = cond_dim
        enc_input = x_dim + cond_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(enc_input, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dims[1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[1], latent_dim)

        # Decoder
        dec_input = latent_dim + cond_dim
        self.decoder = nn.Sequential(
            nn.Linear(dec_input, hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], x_dim),
            nn.Sigmoid(),   # produce valores en [0,1]
        )

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu  # durante inference podríamos usar mu

    def forward(self, x, c):
        # x: [B, x_dim], c: [B, 1]
        xc = torch.cat([x, c], dim=1)
        h = self.encoder(xc)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        zc = torch.cat([z, c], dim=1)
        x_recon = self.decoder(zc)
        return x_recon, mu, logvar

    def sample(self, n_samples, c):
        # c: tensor [n_samples,1] with class conditions (0 or 1)
        z = torch.randn(n_samples, self.fc_mu.out_features).to(c.device)
        zc = torch.cat([z, c], dim=1)
        samples = self.decoder(zc)
        return samples

"""
Loop de entrenamiento con validación y early stopping
"""
def loss_function(recon_x, x, mu, logvar):
    """
    Calcula la pérdida total del CVAE: reconstrucción + KL Divergence.

    Args:
        recon_x (Tensor): Salida reconstruida del decodificador.
        x (Tensor): Entrada original.
        mu (Tensor): Media de la distribución latente.
        logvar (Tensor): Log-varianza de la distribución latente.

    Returns:
        recon_loss (Tensor): pérdida de reconstrucción.
        kld (Tensor): divergencia KL.
    """
    import torch.nn.functional as F

    # Pérdida de reconstrucción (MSE porque los features son continuos normalizados)
    recon_loss = F.mse_loss(recon_x, x, reduction="sum")

    # Divergencia KL
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss, kld

def train_cvae(model, train_loader, val_loader, lr=1e-3, epochs=100, kl_weight=1.0, patience=20, device="cpu"):
    """
    Entrena el CVAE con early stopping.

    Args:
        model (nn.Module): modelo CVAE.
        train_loader (DataLoader): datos de entrenamiento.
        val_loader (DataLoader): datos de validación.
        lr (float): learning rate.
        epochs (int): número máximo de épocas.
        kl_weight (float): peso de la KL Divergence.
        patience (int): paciencia para early stopping.
        device (str): cpu o cuda.

    Returns:
        model: modelo entrenado.
        history: historial de pérdidas.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            x_recon, mu, logvar = model(xb, yb)

            # pérdidas
            recon_loss, kld = loss_function(x_recon, xb, mu, logvar)
            loss = (recon_loss + kl_weight * kld) / xb.size(0)  # normalizado por batch

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * xb.size(0)

        avg_train_loss = train_loss / len(train_loader.dataset)
        history["train_loss"].append(avg_train_loss)

        # Validación
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                x_recon, mu, logvar = model(xb, yb)

                recon_loss, kld = loss_function(x_recon, xb, mu, logvar)
                loss = (recon_loss + kl_weight * kld) / xb.size(0)

                val_loss += loss.item() * xb.size(0)

        avg_val_loss = val_loss / len(val_loader.dataset)
        history["val_loss"].append(avg_val_loss)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f}")

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("⏹️ Early stopping")
                model.load_state_dict(best_state)
                break

    return model, history

"""
Generar datos sintéticos balanceados (250 fire, 250 not fire)
"""
def generate_synthetic(model, scaler, feature_cols, n_per_class=250):
    model.to(device)
    model.eval()
    gen_list = []
    for cls in [0,1]:
        c = torch.tensor(np.full((n_per_class,1), fill_value=cls, dtype=np.float32)).to(device)
        with torch.no_grad():
            samples = model.sample(n_per_class, c)  # returns tensor in [0,1]
        samples = samples.cpu().numpy()
        # desnormalizar
        samples_orig = scaler.inverse_transform(samples)
        df_synth = pd.DataFrame(samples_orig, columns=feature_cols)
        df_synth['Classes'] = cls
        gen_list.append(df_synth)
    df_gen = pd.concat(gen_list).reset_index(drop=True)
    return df_gen

# Ejemplo:
# df_synth = generate_synthetic(trained_model, scaler, feature_cols, n_per_class=250)

"""
 Postprocesamiento de sintéticos (redondeo, clipping)

Para acercar los valores a la realidad (e.g., día, mes, temperaturas enteras),
redondeamos las columnas que originalmente eran int y hacemos clip entre los rangos observados
en train_real.
"""

def postprocess_synthetics(df_synth, train_real, feature_cols):
    df = df_synth.copy()
    # identificar columnas originalmente enteras según train_real dtypes
    int_cols = train_real[feature_cols].select_dtypes(include=['int','int64','int32']).columns.tolist()
    # obtener rangos observados
    min_vals = train_real[feature_cols].min()
    max_vals = train_real[feature_cols].max()
    # round int columns and clip all to observed ranges
    for col in feature_cols:
        df[col] = df[col].clip(min_vals[col], max_vals[col])
        if col in int_cols:
            df[col] = df[col].round().astype(int)
    # 🔹 Clases en numérico (0/1 en vez de 'fire'/'not fire')
    df['Classes'] = df['Classes'].astype(int)
    return df

#-------------------------------------------------
#-------------------------------------------------
import warnings

def _stratified_sample_by_class(df, n, class_col='Classes', seed=42):
    """
    Muestrea n filas de df de forma aproximadamente estratificada por class_col.
    Si no es posible repartir exactamente, reparte el resto por las mayores fracciones.
    Si alguna clase no tiene capacidad suficiente, ajusta automáticamente.
    Retorna DataFrame con n filas (o menos si no es posible).
    """
    if n <= 0:
        return df.iloc[0:0].copy()

    total = len(df)
    if n >= total:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)

    counts = df[class_col].value_counts().sort_index()
    desired = counts / total * n
    n_per_class = desired.astype(int)

    remainder = int(n - n_per_class.sum())
    fracs = (desired - desired.floor()).sort_values(ascending=False)
    for cls in fracs.index:
        if remainder <= 0:
            break
        n_per_class.loc[cls] += 1
        remainder -= 1

    # no pedir más de lo disponible por clase
    for cls in n_per_class.index:
        if n_per_class.loc[cls] > counts.loc[cls]:
            n_per_class.loc[cls] = counts.loc[cls]

    # repartir si falta por redondeo
    while n_per_class.sum() < n:
        remaining_capacity = counts - n_per_class
        if (remaining_capacity <= 0).all():
            break
        cls = remaining_capacity.idxmax()
        n_per_class.loc[cls] += 1

    parts = []
    for cls, k in n_per_class.items():
        if k > 0:
            seed_cls = seed + (abs(hash(str(cls))) % 10**6)
            part = df[df[class_col] == cls].sample(n=int(k), random_state=seed_cls)
            parts.append(part)

    if not parts:
        return df.iloc[0:0].copy()

    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def create_train_val_test_splits(df_real, df_synth,
                                 feature_cols,
                                 class_col='Classes',
                                 train_frac=0.7, val_frac=0.15, test_frac=0.15,
                                 seed=42,
                                 stratify_val_test=True):
    """
    Crea splits (train/val/test) con las reglas:
      - Los porcentajes se calculan sobre el TOTAL = len(df_real) + len(df_synth)
      - val y test contienen SOLO datos reales (se ajustan si no hay suficientes reales)
      - train = TODOS los sintéticos + los reales sobrantes.
    Retorna: df_train, df_val, df_test
    """
    import numpy as np
    import pandas as pd

    total_frac = train_frac + val_frac + test_frac
    if not np.isclose(total_frac, 1.0):
        val_frac /= total_frac
        test_frac /= total_frac
        train_frac = 1.0 - val_frac - test_frac
        warnings.warn("Las fracciones train/val/test no sumaban 1, se normalizaron automáticamente.")

    df_real = df_real.reset_index(drop=True)
    df_synth = df_synth.reset_index(drop=True)

    n_real = len(df_real)
    n_total = n_real + len(df_synth)

    n_val = int(round(val_frac * n_total))
    n_test = int(round(test_frac * n_total))

    # Ajuste si no hay suficientes reales para cubrir val+test
    if (n_val + n_test) > n_real:
        if n_real == 0:
            raise ValueError("No hay ejemplos reales para validación/test.")
        warnings.warn(
            f"No hay suficientes reales ({n_real}) para cubrir val+test. "
            "Se ajustarán proporcionalmente para usar todos los reales disponibles."
        )
        share_val = val_frac / (val_frac + test_frac)
        n_val = int(round(share_val * n_real))
        n_test = n_real - n_val

    # Muestreo de val/test
    if stratify_val_test:
        try:
            df_val = _stratified_sample_by_class(df_real, n_val, class_col=class_col, seed=seed)
            df_remaining = df_real.drop(df_val.index)
            df_test = _stratified_sample_by_class(df_remaining, n_test, class_col=class_col, seed=seed+1)
        except Exception as e:
            warnings.warn(f"Error en muestreo estratificado ({e}), usando muestreo simple.")
            df_val = df_real.sample(n=n_val, random_state=seed)
            df_remaining = df_real.drop(df_val.index)
            df_test = df_remaining.sample(n=n_test, random_state=seed+1)
    else:
        df_val = df_real.sample(n=n_val, random_state=seed)
        df_remaining = df_real.drop(df_val.index)
        df_test = df_remaining.sample(n=n_test, random_state=seed+1)

    # Train = todos los sintéticos + reales sobrantes
    df_real_left = df_real.drop(df_val.index).drop(df_test.index)
    df_train = pd.concat([df_real_left, df_synth], ignore_index=True).reset_index(drop=True)

    assert set(df_val.index).isdisjoint(df_test.index), "Solapamiento entre val y test."

    return df_train, df_val.reset_index(drop=True), df_test.reset_index(drop=True)


"""
Verificacion de datos sinteticos y exporta reporte en pdf

"""

import os
import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics.pairwise import rbf_kernel
from scipy.stats import ks_2samp


def compute_mmd(X, Y, gamma=None):
    """
    Calcula la métrica MMD (Maximum Mean Discrepancy) entre dos conjuntos de datos X e Y.
    Usa un kernel RBF (Radial Basis Function).
    - X, Y: Arrays numpy de forma (n_muestras, n_features).
    - gamma: ancho del kernel (si None se usa la heurística de la mediana).
    Retorna: valor MMD (float).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    XY = np.vstack([X, Y])

    if gamma is None:
        from sklearn.metrics import pairwise_distances
        sample = XY
        if XY.shape[0] > 5000:
            rng = np.random.default_rng(0)
            idx = rng.choice(XY.shape[0], size=5000, replace=False)
            sample = XY[idx]
        dists = pairwise_distances(sample, metric='euclidean', n_jobs=1)
        med = np.median(dists[dists > 0])
        if med == 0 or np.isnan(med):
            med = 1.0
        gamma = 1.0 / (2 * (med ** 2))

    K_XX = rbf_kernel(X, X, gamma=gamma)
    K_YY = rbf_kernel(Y, Y, gamma=gamma)
    K_XY = rbf_kernel(X, Y, gamma=gamma)
    mmd = K_XX.mean() + K_YY.mean() - 2 * K_XY.mean()
    return float(mmd)


def analyze_and_report(train_real, df_synth, feature_cols,
                       output_root='../../data/processed/argelia/reports',
                       filename_prefix='reporte_sinteticos'):
    """
    Genera un reporte en PDF que compara los datos reales vs. los sintéticos.
    Incluye:
      - Portada explicativa del proyecto.
      - Estadísticas descriptivas (separadas en dos tablas).
      - Resultados del KS-test.
      - MMD global.
      - Histogramas y boxplots.
    Guarda el PDF en una carpeta con la fecha de ejecución. Si la carpeta ya existe, no se sobrescribe.
    """
    # Validación de columnas
    for c in feature_cols:
        if c not in train_real.columns or c not in df_synth.columns:
            raise ValueError(f"Columna '{c}' no está en ambos DataFrames")

    # Crear carpeta con fecha y hora
    now = datetime.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H-%M-%S")
    os.makedirs(output_root, exist_ok=True)

    pdf_path = os.path.join(output_root, f"{filename_prefix}_{date_str}_{time_str}.pdf")

    # === Estadísticas descriptivas ===
    stats_real = train_real[feature_cols].describe().T.round(4)
    stats_synth = df_synth[feature_cols].describe().T.round(4)

    # === KS-test ===
    ks_results = []
    for col in feature_cols:
        stat, pval = ks_2samp(train_real[col].dropna(), df_synth[col].dropna())
        ks_results.append((col, stat, pval))
    ks_df = pd.DataFrame(ks_results, columns=['Variable', 'KS-Statistic', 'p-Valor']).round(4)

    # === MMD ===
    mmd_value = compute_mmd(train_real[feature_cols].values, df_synth[feature_cols].values)

    # === Generar PDF ===
    with PdfPages(pdf_path) as pdf:
        # Portada
        fig = plt.figure(figsize=(8.27, 11.69))
        plt.axis('off')
        plt.title("Análisis Exploratorio de Datos Sintéticos", fontsize=16, pad=20)
        plt.text(
            0.05, 0.9,
            "Proyecto: Estimación de ocurrencia de incendios forestales de tipo natural\n"
            "mediante análisis predictivo y análisis de variables meteorológicas.\n\n"
            "Este reporte presenta un análisis exploratorio de los datos sintéticos generados\n"
            "para aumentar el conjunto de datos de entrenamiento.\n"
            "Incluye estadísticas descriptivas, pruebas KS para comparar distribuciones,\n"
            "MMD como métrica global de similitud y visualizaciones gráficas.\n",
            fontsize=11, va='top', wrap=True
        )
        plt.text(
            0.05, 0.2,
            f"Fecha y hora de ejecución: {now.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Muestras reales: {len(train_real)} | Sintéticas: {len(df_synth)}\n"
            f"MMD global: {mmd_value:.6f}\n",
            fontsize=10, va='top', wrap=True
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Tabla de estadísticas reales
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.axis('off')
        ax.set_title("Estadísticas Descriptivas - Datos Reales", fontsize=14)
        ax.table(cellText=stats_real.reset_index().values,
                 colLabels=["Variable"] + list(stats_real.columns),
                 loc='center', cellLoc='center')
        pdf.savefig(fig);
        plt.close(fig)

        # Tabla de estadísticas sintéticas
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.axis('off')
        ax.set_title("Estadísticas Descriptivas - Datos Sintéticos", fontsize=14)
        ax.table(cellText=stats_synth.reset_index().values,
                 colLabels=["Variable"] + list(stats_synth.columns),
                 loc='center', cellLoc='center')
        pdf.savefig(fig);
        plt.close(fig)

        # Tabla KS-test
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.axis('off')
        ax.set_title("Resultados KS-Test", fontsize=14)
        ax.table(cellText=ks_df.values,
                 colLabels=ks_df.columns,
                 loc='center', cellLoc='center')
        pdf.savefig(fig);
        plt.close(fig)

        # Histogramas y boxplots
        for col in feature_cols:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(train_real[col], bins=30, alpha=0.6, label='Reales', density=True)
            ax.hist(df_synth[col], bins=30, alpha=0.6, label='Sintéticos', density=True)
            ax.set_title(f'Histograma: {col}')
            ax.legend()
            pdf.savefig(fig);
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.boxplot([train_real[col], df_synth[col]], labels=['Reales', 'Sintéticos'])
            ax.set_title(f'Boxplot: {col}')
            pdf.savefig(fig);
            plt.close(fig)

    return pdf_path


"""
Pipeline completo: desde df -> modelo -> sintéticos
"""

def Data_Augmentation(data='1'):

    import src.utils.utils as utils
    #------------Import df or x,y----------
    if data == '1': #consta de 195 datos utilizables
        x,y=utils.load_algeria()
        x,y=utils.edit_data_algeria(x,y)
        df = pd.concat([x,y], axis=1)
        print(f"--------\n\n{df.info()}")
        print(df['Classes'].value_counts())
        feature_cols = ['temperature', 'rh', 'ws', 'rain', 'FFMC', 'DMC', 'DC', 'ISI', 'BUI', 'FWI']
    elif data == '0': #consta de 415 datos utilizables
        df = utils.load_portugal()
        x,y =utils.edit_data_portugal(df)
        df = pd.concat([x, y], axis=1)
        print(f"--------\n\n{df.info()}")
        print(df['Classes'].value_counts())
        feature_cols = ['temperature', 'rh', 'ws', 'rain', 'FFMC', 'DMC', 'DC', 'ISI']
    # --------------- Config params ---------------
    class_col = 'Classes'
    latent_dim = 4
    batch_size = 32
    epochs = 200
    n_per_class = 250    # 325 fire + 325 not fire = 650 sintéticos
    # ----------------------------------------------

    # 1) preparar df
    df =  prepare_dataframe(df_algeria=df) #prepare_dataframe(x=x,y=y) #
    print("Total reales:", len(df))
    print(df['Classes'].value_counts())

    # 2) split train_real / val_real (val_real será solo real y balanceada)
    train_real, val_real = train_val_split_balanced_real(df, class_col=class_col, val_frac=0.2, seed=42)
    print("Train reales:", len(train_real), "Val reales:", len(val_real))
    print(val_real[class_col].value_counts())

    # 3) fit scaler SOLO con train_real (evitar data leakage)
    scaler = fit_scaler_on_train(train_real, feature_cols)

    # 4) normalizar y crear loaders
    X_train_scaled = scaler.transform(train_real[feature_cols])
    X_val_scaled = scaler.transform(val_real[feature_cols])
    train_real_scaled = train_real.copy()
    val_real_scaled = val_real.copy()
    train_real_scaled[feature_cols] = X_train_scaled
    val_real_scaled[feature_cols] = X_val_scaled

    train_loader, val_loader = make_dataloaders(train_real_scaled, val_real_scaled, feature_cols, class_col, batch_size=batch_size)

    # 5) instanciar y entrenar CVAE
    model = CVAE(x_dim=len(feature_cols), cond_dim=1, latent_dim=latent_dim)
    model, history = train_cvae(model, train_loader, val_loader, lr=1e-3, epochs=epochs, kl_weight=1.0, patience=25)

    # 6) generar sintéticos balanceados y postprocesarlos
    df_synth_raw = generate_synthetic(model, scaler, feature_cols, n_per_class=n_per_class)
    df_synth_post = postprocess_synthetics(df_synth_raw, train_real, feature_cols)
    print("Sintéticos generados (post):", len(df_synth_post))
    print(df_synth_post['Classes'].value_counts())

    # 7) Crear splits finales (70% train / 15% val / 15% test) CONDICION: val/test SOLO reales
    # df contiene TODOS los reales originales (train + val en tu flujo antiguo). Usamos df (pre-split) como df_real.
    df_train_final, df_val_final, df_test_final = create_train_val_test_splits(
        df_real=df,
        df_synth=df_synth_post,
        feature_cols=feature_cols,
        class_col=class_col,
        train_frac=0.70, val_frac=0.15, test_frac=0.15,
        seed=42,
        stratify_val_test=True
    )

    print("Tamaños finales -> Train:", len(df_train_final), "Val:", len(df_val_final), "Test:", len(df_test_final))
    print("Train clases:\n", df_train_final['Classes'].value_counts())
    print("Val clases (solo reales):\n", df_val_final['Classes'].value_counts())
    print("Test clases (solo reales):\n", df_test_final['Classes'].value_counts())

    # 8) Preparar X,y para el entrenamiento del modelo final
    X_train_final = df_train_final[feature_cols].values
    y_train_final = df_train_final[class_col].values
    X_val_final = df_val_final[feature_cols].values
    y_val_final = df_val_final[class_col].values
    X_test_final = df_test_final[feature_cols].values
    y_test_final = df_test_final[class_col].values

    """
    # 8) Generar reporte PDF y CSV de los datos sinteticos
    
    from datetime import datetime

    # === Configuración de tiempo ===
    fecha_hoy = datetime.now().strftime("%Y-%m-%d")
    hora_actual = datetime.now().strftime("%H-%M-%S")

    # === Selección de base path según 'data' ===
    if data == '1':
        base_path = "../../data/processed/argelia"
    elif data == '0':
        base_path = "../../data/processed/portugal"
    else:
        raise ValueError("El valor de 'data' debe ser '0' o '1'.")

    # === Carpeta única de salida (fecha + hora) ===
    output_root = os.path.join(base_path, fecha_hoy, hora_actual)
    os.makedirs(output_root, exist_ok=True)

    # === Guardar Reporte PDF en la misma carpeta que los CSVs ===
    pdf_filename = "analisis_sinteticos"
    pdf_path = analyze_and_report(
        train_real, df_synth_post, feature_cols,
        output_root=output_root,
        filename_prefix=pdf_filename
    )
    pdf_path = os.path.normpath(pdf_path)
    print(f"✅ Reporte PDF generado: {pdf_path}")

    # === Guardar CSVs en la misma carpeta ===
    df_train_final.to_csv(os.path.join(output_root, "dataset_train_final.csv"), index=False)
    df_val_final.to_csv(os.path.join(output_root, "dataset_val_real.csv"), index=False)
    df_test_final.to_csv(os.path.join(output_root, "dataset_test_real.csv"), index=False)

    print("✅ CSVs guardados (train/val/test).")
    print(f"📂 Carpeta de salida: {os.path.normpath(output_root)}")
    
    """

    return X_train_final, y_train_final, X_val_final, y_val_final, X_test_final, y_test_final


if __name__ == "__main__":
    Data_Augmentation()
