import pandas as pd
import numpy as np
import warnings

"""
def load_algeria():
    from ucimlrepo import fetch_ucirepo
    # fetch dataset
    algerian_forest_fires_data = fetch_ucirepo(id=547)
    # Combinar features y targets en un solo DataFrame
    df_algeria = pd.concat([
        algerian_forest_fires_data.data.features,
        algerian_forest_fires_data.data.targets
    ], axis=1)

    # limpiar espacios del nombres de las columnas
    df_algeria.columns = df_algeria.columns.str.strip()

    # Eliminar espacios al inicio, final y múltiples espacios internos
    for col in df_algeria.select_dtypes(include=['object']).columns:
        if df_algeria[col].dtype == 'object':
            df_algeria[col] = df_algeria[col].astype(str).str.strip().str.replace(r'\s+', ' ', regex=True)

    # Eliminar las filas donde la columna 'Classes' sea "nan"
    df_algeria = df_algeria[df_algeria['Classes'] != 'nan']
    df_algeria = df_algeria[df_algeria['Classes'] != np.nan]

    x_algeria = df_algeria.drop('Classes', axis=1)
    y_algeria = df_algeria['Classes']

    return x_algeria, y_algeria


def load_portugal():
    ds_portugal = pd.read_csv('../../data/raw/Portugal/forestfiresportugal.csv')
    return ds_portugal


def edit_data_algeria(x: 'features', y: 'labels'):
    '''Funcion para estandarizar y editar las columnas y filas que presentan valores indeseados '''

    x = x.rename(columns={'Temperature': 'temperature', 'RH': 'rh', 'Ws': 'ws',
                         'Rain': 'rain'})  # estandarizar nombres de columnas a minusculas
    x = x.drop(columns=['region', 'year'])  # Eliminar las columnas 'year' y 'region' que aportan poca informacion

    # Convertir 'FWI' y 'DC' de tipo categorico a numerico:
    x['FWI'] = pd.to_numeric(x['FWI'])
    x['DC'] = pd.to_numeric(x['DC'])

    # Estandarizar los valores de las etiquetas y convertir el dato a booleano
    y = np.where(y == "not fire", 0, y)
    y = np.where(y == "fire", 1, y)
    y = pd.DataFrame(y)
    y.columns = ['Classes']
    y.value_counts()

    return x, y


def edit_data_portugal(ds_portugal):
    ds_portugal = ds_portugal.drop(columns=['X', 'Y', 'month', 'day'])
    ds_portugal = ds_portugal[['temp', 'RH', 'wind', 'rain', 'FFMC', 'DMC', 'DC', 'ISI', 'area']]
    ds_portugal = ds_portugal.rename(columns={'temp': 'temperature', 'RH': 'rh', 'wind': 'ws', 'area': 'y'})
    #
    print(ds_portugal.info())
    ds_portugal['y'] = np.where(ds_portugal['y'] > 0.0, 1, 0)
    x_portugal = ds_portugal.drop(columns=['y'])
    y_portugal = ds_portugal['y'].astype('int')
    y = pd.DataFrame(y_portugal)
    y.columns = ['Classes']

    return x_portugal, y
"""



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


def add_synthetic_to_training(df_train_real, df_synth=None, 
                             class_col='Classes', 
                             seed=42):
    """
    Combina datos sintéticos con el dataset de entrenamiento existente.
    
    Args:
        df_train_real: DataFrame con datos reales de entrenamiento ya separados
        df_synth: DataFrame con datos sintéticos (opcional)
        class_col: Nombre de la columna de clases
        seed: Semilla para aleatorización
    
    Returns:
        df_train_final: DataFrame combinado con datos reales + sintéticos
    """
    import pandas as pd
    
    # Resetear índices
    df_train_real = df_train_real.reset_index(drop=True)
    
    # Si no hay datos sintéticos, retornar solo los reales
    if df_synth is None or len(df_synth) == 0:
        return df_train_real.copy()
    
    df_synth = df_synth.reset_index(drop=True)
    
    # Combinar datos reales de entrenamiento con sintéticos
    df_train_final = pd.concat([df_train_real, df_synth], ignore_index=True)
    
    # Mezclar aleatoriamente y resetear índices
    #df_train_final = df_train_final.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    print("Dataset de entrenamiento final:")
    print(f"  - Datos reales: {len(df_train_real)}")
    print(f"  - Datos sintéticos: {len(df_synth)}")
    print(f"  - Total: {len(df_train_final)}")
    
    return df_train_final

def standardize(x, *features, method="standardscaler"):
    from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
    features = [item for item in features]
    scaled_X = []
    match method:
        case "standardscaler":
            scaler = StandardScaler()
            scaled_X = scaler.fit_transform(x.copy())
        case "minmaxscaler":
            scaler = MinMaxScaler()
            scaled_X = scaler.fit_transform(x.copy())
        case "maxabsscaler": # no utilizar
            scaler = MaxAbsScaler()
            scaled_X = scaler.fit_transform(x.copy())
        case "robustscaler":
            scaler = RobustScaler()
            scaled_X = scaler.fit_transform(x.copy())
    return scaled_X

def cargar_datos_csv():
    # Cargar datasets ya separados
    df_train = pd.read_csv('../../data/raw/Argelia/dataset_train_argelia.csv')
    df_val = pd.read_csv('../../data/raw/Argelia/dataset_val_argelia.csv')
    df_test = pd.read_csv('../../data/raw/dataset_test_combined.csv')

    # Preparar y limpiar los datasets
    df_train = prepare_dataframe(df_algeria=df_train)
    df_val = prepare_dataframe(df_algeria=df_val)
    df_test = prepare_dataframe(df_algeria=df_test)

    return df_train, df_val, df_test


def Entrenar_Normal(data,feature_cols):
    """
    Función para entrenamiento normal usando datasets ya separados.
    Los datasets de train, val y test ya están separados en archivos CSV.
    """
    # Cargar datasets ya separados
    df_train, df_val, df_test = cargar_datos_csv()

    class_col = 'Classes'

    print("Tamaños finales -> Train:", len(df_train), "Val:", len(df_val), "Test:", len(df_test))
    print("Train clases:\n", df_train['Classes'].value_counts())
    print("Val clases:\n", df_val['Classes'].value_counts())
    print("Test clases:\n", df_test['Classes'].value_counts())

    # Extraer features y labels
    x_train = df_train[feature_cols].values
    y_train = df_train[class_col].values
    x_val = df_val[feature_cols].values
    y_val = df_val[class_col].values
    x_test = df_test[feature_cols].values
    y_test = df_test[class_col].values

    # Aplicar escalamiento
    # Primero robustscaler
    method="robustscaler"
    x_train = standardize(x=x_train, method=method)
    x_val = standardize(x=x_val, method=method)
    x_test = standardize(x=x_test, method=method)

    # Luego minmaxscaler
    method="minmaxscaler"
    x_train = standardize(x=x_train, method=method)
    x_val = standardize(x=x_val, method=method)
    x_test = standardize(x=x_test, method=method)

    return x_train, y_train, x_val, y_val, x_test, y_test

def init_Data():
    from src.Sinteticos.Data_Augmentation import Data_Augmentation
    data = '1'
    feature_cols=['temperature', 'rh', 'ws', 'rain', 'FFMC', 'DMC', 'DC', 'ISI', 'BUI', 'FWI']
    #feature_cols=['temperature', 'rh', 'ws', 'rain', 'FFMC', 'DMC', 'DC', 'ISI']

    while True:
        Sinteticos = input("¿Desa entrenar con datos sinteticos? S o N: ")

        if Sinteticos.lower() == 's':
            x_train, y_train, x_val, y_val, x_test, y_test = Data_Augmentation(data,feature_cols)
            break
        if Sinteticos.lower() == 'n':
            x_train, y_train, x_val, y_val, x_test, y_test = Entrenar_Normal(data, feature_cols)
            break
        else:
            print("Entrada inválida. Por favor, ingrese 'S' o 'N'.")
            continue


    return data, x_train, y_train, x_val, y_val, x_test, y_test

"""
##################################################################
##################################################################
##################################################################
"""

"""
def join_ds(X_algeria, X_portugal, y_algeria, y_portugal):
    X = pd.concat([X_algeria, X_portugal], axis=0, ignore_index=True)
    y = pd.concat([y_algeria, y_portugal], axis=0, ignore_index=True)
    return X, y


def drop_columns(X, *features):
    print(features)
    print(type(features))
    X = X.drop(columns=[item for item in features])  #
    return X


def rescale_outliers(X, *features):
    features = [item for item in features]
    Q1 = X[features].quantile(0.25)
    Q3 = X[features].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit = Q3 + 1.5 * IQR
    lower_limit = Q1 - 1.5 * IQR

    new_ds_trim = X.copy()
    new_ds_trim[features] = np.where(
        new_ds_trim[features] > upper_limit[features],
        upper_limit[features],
        np.where(
            new_ds_trim[features] < lower_limit[features],
            lower_limit[features],
            new_ds_trim[features]
        )
    )
    return new_ds_trim





def partition_ds(X, y, encode=False, test_size=.2):
    from sklearn.model_selection import train_test_split
    if encode:
        from sklearn import preprocessing
        lab_enc = preprocessing.LabelEncoder()
        y_encoded = lab_enc.fit_transform(y.values.ravel())
        return train_test_split(X, y_encoded, test_size=test_size)
    return train_test_split(X, y.astype('bool'), test_size=test_size)


def encode_labels(y):
    from sklearn.preprocessing import LabelEncoder
    # Output vectorizer
    label_encoder = LabelEncoder()
    # Fit on train data
    label_encoder = label_encoder.fit(y.values.ravel())
    return label_encoder


def partition_torch(X, y, train_size):
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
#    Split dataset into data splits.
    label_encoder = LabelEncoder()
    # Fit on train data
    y_encoded = label_encoder.fit_transform(y.values.ravel())
    X_train, X_, y_train, y_ = train_test_split(X, y_encoded, train_size=train_size, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_, y_, train_size=0.5, stratify=y_)
    return X_train, X_val, X_test, y_train, y_val, y_test


def vae_partition_torch(X, y, train_size):
    # from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
#    Split dataset into data splits.
    # label_encoder = LabelEncoder()
    # Fit on train data
    y_encoded = encode_labels(y)  # label_encoder.fit_transform(y)#.values.ravel())
    X_train, X_, y_train, y_ = train_test_split(X, y_encoded, train_size=train_size, stratify=y, random_state=50)
    return X_train, y_train


def save_weights(model: "modelobject", fn: str):
    from pickle import dump
    with open(fn, "wb") as f:
        dump(model, f, protocol=5)


def encode_labels(y):
    from sklearn.preprocessing import LabelEncoder
#    Split dataset into data splits.
    label_encoder = LabelEncoder()
    # Fit on train data
    y_encoded = label_encoder.fit_transform(y)  # .values.ravel())
    return y_encoded

    """