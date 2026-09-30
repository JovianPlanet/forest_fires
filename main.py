import random
import numpy as np
import torch
from eda import eda, vae_eda
from train import train
from test_model import predict
from train_vae import train_vae
from utils import encode_labels
from config import vae_config
from ml_models import xgbst, rndmfrst
from sklearn.metrics import accuracy_score

SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    set_seed(SEED)
    X_train, X_val, X_test, y_train, y_val, y_test = eda()

    # Particion de datos para entrenar VAE para aumento de datos
    X_true = vae_eda(X_train, y_train, mode=True)
    X_false = vae_eda(X_train, y_train, mode=False)

    # Entrenamiento de VAE para generacion de datos sinteticos
    X_vae_true = train_vae(X_true, label='fire')
    X_vae_false = train_vae(X_false, label='no_fire')

    # Creacion y codificiacion de etiquetas de datos sinteticos generados
    y_sint = np.vstack((np.expand_dims(np.ones(vae_config['n_samples']), axis=1), 
                        np.expand_dims(np.zeros(vae_config['n_samples']), axis=1)))

    y_sint = encode_labels(y_sint.ravel())

    #train(X_train, X_val, y_train.squeeze(), y_val)

    # Apilamiento de datos sinteticos en la BD original
    X_train = np.vstack((X_train, X_vae_true, X_vae_false))
    """y_train = np.vstack((np.expand_dims(y_train, axis=1), 
                         np.expand_dims(y_true, axis=1), 
                         np.expand_dims(y_false, axis=1)))"""
    y_train = np.vstack((np.expand_dims(y_train, axis=1), 
                         np.expand_dims(y_sint, axis=1)))
    train(X_train, X_val, y_train.squeeze(), y_val)
    predict(X_test, y_test)
    print(np.unique_counts(y_sint), np.unique_counts(y_train))
    print(f"{X_train.shape}, {y_train.ravel().shape}")

    # Entrenamiento de modelo xgboost con datos sinteticos:
    xbst = xgbst(X_train, y_train)
    xbst_preds = xbst.predict(X_test.copy())
    
    acc_xgb_test = accuracy_score(y_test.copy(), xbst_preds.copy())
    score_xgb = xbst.score(X_test.copy(), y_test.copy())
    print(f"Resultado Xgboost: {acc_xgb_test}, {score_xgb}")

    # Entrenamiento de clasificador Random Forest
    rfrst = rndmfrst(X_train, y_train.ravel())
    score_rndmfrst = rfrst.score(X_test.copy(), y_test.copy())
    print(f"Resultado Random Forest: {score_rndmfrst}")

if __name__ == "__main__":
    main()