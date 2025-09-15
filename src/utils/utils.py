import pandas as pd
import numpy as np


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


def standardize(X, *features, method="standardscaler"):
    from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
    features = [item for item in features]
    scaled_X = []
    match method:
        case "standardscaler":
            scaler = StandardScaler()
            scaled_X = scaler.fit_transform(X.copy())
        case "minmaxscaler":
            scaler = MinMaxScaler()
            scaled_X = scaler.fit_transform(X.copy())
        case "maxabsscaler":
            scaler = MaxAbsScaler()
            scaled_X = scaler.fit_transform(X.copy())
        case "robustscaler":
            scaler = RobustScaler()
            scaled_X = scaler.fit_transform(X.copy())
    return scaled_X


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
    """Split dataset into data splits."""
    label_encoder = LabelEncoder()
    # Fit on train data
    y_encoded = label_encoder.fit_transform(y.values.ravel())
    X_train, X_, y_train, y_ = train_test_split(X, y_encoded, train_size=train_size, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_, y_, train_size=0.5, stratify=y_)
    return X_train, X_val, X_test, y_train, y_val, y_test


def vae_partition_torch(X, y, train_size):
    # from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    """Split dataset into data splits."""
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
    """Split dataset into data splits."""
    label_encoder = LabelEncoder()
    # Fit on train data
    y_encoded = label_encoder.fit_transform(y)  # .values.ravel())
    return y_encoded